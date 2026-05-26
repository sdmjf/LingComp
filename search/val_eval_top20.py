"""Post-hoc validation evaluation of the top-20 archive on held-out QA.

For each program in <top20-dir>/programs/*.py runs the full dual-path
multi-receiver evaluation on the val QA set, then writes a JSONL of per-program
metrics and a summary table matching the pilot_v2 format
(<output-dir>/val_top20_summary.md).

USAGE
    python val_eval_top20.py \
        --top20-dir /path/to/v3_pilot_35/top20 \
        --val-csv  /path/to/datasets/pilot_val_v2.csv \
        --output-dir /path/to/v3_pilot_35

Env: OPENROUTER_API_KEY, PROXY_API_KEY (defaults baked into run_experiment_mb).
"""
from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import sys
import tempfile
import time
from dataclasses import replace as _dc_replace
from typing import Callable

# Force OpenRouter binary path (no GPU logprob attempt).
os.environ.setdefault("USE_LOCAL_GPU", "0")

# Repo root (this file lives in v3_package/)
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import numpy as np  # noqa: E402

import run_experiment_mb as rexp  # noqa: E402
from evolve_compressor_mb.config import Config, TaskConfig  # noqa: E402
from evolve_compressor_mb.evaluation import multi_receiver_evaluate_async  # noqa: E402
from evolve_compressor_mb.scoring import rouge_l_f1, score_bertscore_f1_batch  # noqa: E402


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------

def _load_compress_fn(code_path: str) -> Callable[[str], str]:
    """Import a compressor .py file and return its `compress` function."""
    name = f"prog_{abs(hash(code_path)) % 10**9}"
    spec = importlib.util.spec_from_file_location(name, code_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.compress


def _load_top20_index(top20_dir: str) -> list[dict]:
    idx_path = os.path.join(top20_dir, "index.jsonl")
    rows: list[dict] = []
    with open(idx_path) as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def _identity_compress(text: str) -> str:
    return text


# ---------------------------------------------------------------------------
# Per-program eval
# ---------------------------------------------------------------------------

async def eval_one_program(
    label: str,
    compress_fn: Callable[[str], str],
    val_samples,
    config: Config,
    sample_concurrency: int = 6,
) -> dict:
    """Run multi_receiver dual-path eval over all val samples. Returns aggregated dict."""
    sem = asyncio.Semaphore(sample_concurrency)

    async def _one(sample):
        async with sem:
            return await multi_receiver_evaluate_async(compress_fn, sample, config)

    print(f"[val] {label}: launching {len(val_samples)} samples × {len(config.receiver_models)} receivers…",
          flush=True)
    t0 = time.time()
    results = await asyncio.gather(*[_one(s) for s in val_samples])
    elapsed = time.time() - t0

    # Pull per-sample direct/recon from result.meta (multi_receiver aggregator
    # propagates these as MEAN over receivers).
    direct_accs: list[float] = []
    recon_accs: list[float] = []
    min_accs: list[float] = []
    comp_ratios: list[float] = []
    for r in results:
        meta = r.meta or {}
        if meta.get("_dual_path"):
            direct_accs.append(float(meta.get("direct_qa_acc", 0.0) or 0.0))
            recon_accs.append(float(meta.get("reconstruct_qa_acc", 0.0) or 0.0))
            min_accs.append(float(meta.get("min_qa_acc", 0.0) or 0.0))
        else:
            # Fallback (shouldn't happen with enable_dual_path=True)
            direct_accs.append(float(r.s_acc_full or 0.0))
            recon_accs.append(float(r.s_acc or 0.0))
            min_accs.append(float(r.s_acc or 0.0))
        comp_ratios.append(float(r.s_len or 0.0))

    # Compress + ROUGE-L for paper post-hoc metrics.
    rouges: list[float] = []
    pairs: list[tuple[str, str]] = []
    for s in val_samples:
        try:
            c = compress_fn(s.text)
            if c and c.strip():
                pairs.append((c, s.text))
                rouges.append(rouge_l_f1(c, s.text))
            else:
                rouges.append(0.0)
        except Exception:
            rouges.append(0.0)
    rouge_mean = float(np.mean(rouges)) if rouges else 0.0

    bert_mean = 0.0
    if pairs:
        try:
            preds = [p for p, _ in pairs]
            refs = [o for _, o in pairs]
            scores = score_bertscore_f1_batch(preds, refs)
            bert_mean = float(np.mean(scores)) if scores else 0.0
        except Exception as e:
            print(f"[val]   {label}: BERTScore skipped: {e}")

    print(f"[val] {label}: done in {elapsed:.1f}s — "
          f"direct={np.mean(direct_accs):.3f} recon={np.mean(recon_accs):.3f} "
          f"comp={np.mean(comp_ratios):.2f}x rouge={rouge_mean:.3f} bert={bert_mean:.3f}",
          flush=True)

    return {
        "direct_qa_acc": float(np.mean(direct_accs)),
        "reconstruct_qa_acc": float(np.mean(recon_accs)),
        "min_qa_acc": float(np.mean(min_accs)),
        "direct_qa_acc_std": float(np.std(direct_accs, ddof=1)) if len(direct_accs) > 1 else 0.0,
        "reconstruct_qa_acc_std": float(np.std(recon_accs, ddof=1)) if len(recon_accs) > 1 else 0.0,
        "comp_ratio": float(np.mean(comp_ratios)),
        "rouge_l": rouge_mean,
        "bertscore_f1": bert_mean,
        "n_samples": len(val_samples),
        "elapsed_s": elapsed,
    }


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

async def main_async(args: argparse.Namespace) -> None:
    # 1. Bootstrap clients + backend
    rexp._init_clients()
    from evolve_compressor_mb.llm_interface import register_llm_backend
    register_llm_backend(rexp.routing_backend, logprob_fn=rexp.routing_logprob_backend)
    print(f"[setup] OpenRouter receivers={list(rexp.RECEIVER_REGISTRY.keys())}  "
          f"PROXY_MODEL_MAP keys={list(rexp.PROXY_MODEL_MAP.keys())}", flush=True)

    # 2. Load val (qa-only)
    val_samples = rexp.load_samples(args.val_csv, max_samples=10_000, seed=args.seed)
    val_samples = [s for s in val_samples if s.task == "qa"]
    if args.max_val_samples and args.max_val_samples < len(val_samples):
        val_samples = val_samples[: args.max_val_samples]
    print(f"[setup] val QA samples: {len(val_samples)}", flush=True)

    # 3. Build Config (mirror openevolve_based/run.py:735 with eval_repeats=1)
    receivers = list(rexp.RECEIVER_REGISTRY.keys())
    weights = [1.0 / len(receivers)] * len(receivers)
    config = Config(
        use_real_llm=True,
        use_real_mutator=False,
        proxy_model=receivers[0],
        comprehension_model=receivers[1] if len(receivers) > 1 else receivers[0],
        judge_model="judge",
        enable_multi_receiver=True,
        receiver_models=receivers,
        receiver_weights=weights,
        multi_receiver_aggregation="mean",
        multi_receiver_shared_decoder=True,
        enable_logprob_scoring=False,
        enable_event_scoring=False,
        enable_llm_judge=False,
        enable_composite=False,
        enable_dual_comprehension=False,
        enable_bertscore=False,           # bert computed separately, batched
        enable_entity_halluc=False,
        enable_dual_path=True,
        reconstruct_temperature=0.0,
        eval_repeats=1,
        max_concurrent_evals=12,
        task_configs={
            "summary": TaskConfig(
                enable_llm_judge=False,
                cascade_acc_threshold=0.20,
            ),
        },
    )

    # 4. Pick programs from index
    index = _load_top20_index(args.top20_dir)
    if not args.include_seed_only:
        before = len(index)
        index = [r for r in index if r.get("filter_status") != "seed_ratio_only"
                                    and float(r.get("combined_score", 0.0)) > 0.0]
        print(f"[setup] excluded {before - len(index)} seed_ratio_only / combined=0 entries "
              f"(left {len(index)})", flush=True)
    print(f"[setup] evaluating {len(index)} programs", flush=True)

    # 5. Baseline (uncompressed)
    out_dir = args.output_dir
    os.makedirs(out_dir, exist_ok=True)
    baseline_cache = os.path.join(out_dir, "val_baseline.json")
    if os.path.exists(baseline_cache) and not args.remeasure_baseline:
        with open(baseline_cache) as f:
            baseline = json.load(f)
        print(f"[setup] baseline loaded from cache: "
              f"direct={baseline['direct_qa_acc']:.4f}  "
              f"reconstruct={baseline['reconstruct_qa_acc']:.4f}", flush=True)
    else:
        baseline = await eval_one_program(
            "baseline(uncompressed)", _identity_compress, val_samples, config,
            sample_concurrency=args.sample_concurrency,
        )
        with open(baseline_cache, "w") as f:
            json.dump(baseline, f, indent=2)
        print(f"[setup] baseline cached to {baseline_cache}", flush=True)

    base_direct = float(baseline["direct_qa_acc"])
    base_recon = float(baseline["reconstruct_qa_acc"])

    # 6. Eval each program
    out_jsonl = os.path.join(out_dir, "val_top20_eval.jsonl")
    done_ids: set[str] = set()
    rows: list[dict] = []
    if args.skip_done and os.path.exists(out_jsonl):
        # Resume mode: load existing rows, skip already-done ids in the loop below.
        with open(out_jsonl) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done_ids.add(r["id"])
                    rows.append(r)
                except (json.JSONDecodeError, KeyError):
                    continue
        print(f"[setup] --skip-done: found {len(done_ids)} already-done programs in "
              f"{out_jsonl}; will skip those", flush=True)
    elif os.path.exists(out_jsonl):
        # Fresh run: clear stale results.
        os.remove(out_jsonl)
    for entry in index:
        rank = entry["rank"]
        if entry["id"] in done_ids:
            print(f"[val] rank {rank} ({entry['id'][:8]}): already in JSONL, skipping", flush=True)
            continue
        prog_path = os.path.join(args.top20_dir, entry["code_path"].split("top20/", 1)[-1]) \
            if entry["code_path"].startswith("top20/") \
            else os.path.join(args.top20_dir, "..", entry["code_path"])
        # Resolve relative to top20-dir/programs/
        prog_path = os.path.join(args.top20_dir, "programs", os.path.basename(entry["code_path"]))
        if not os.path.exists(prog_path):
            print(f"[val] rank {rank}: program file missing at {prog_path}, skipped")
            continue

        try:
            compress_fn = _load_compress_fn(prog_path)
        except Exception as e:
            print(f"[val] rank {rank}: load failed: {e}")
            continue

        try:
            metrics = await eval_one_program(
                f"rank {rank} ({entry['id'][:8]})", compress_fn, val_samples, config,
                sample_concurrency=args.sample_concurrency,
            )
        except Exception as e:
            print(f"[val] rank {rank}: eval crashed: {type(e).__name__}: {e}")
            continue

        row = {
            "rank": rank,
            "id": entry["id"],
            "comp_bin": entry.get("comp_bin"),
            "train_comp": float(entry.get("comp_ratio", 0.0)),
            "train_combined": float(entry.get("combined_score", 0.0)),
            "train_accuracy": float(entry.get("accuracy", 0.0)),
            "val_comp": metrics["comp_ratio"],
            "val_direct": metrics["direct_qa_acc"],
            "val_recon": metrics["reconstruct_qa_acc"],
            "val_min": metrics["min_qa_acc"],
            "delta_direct": metrics["direct_qa_acc"] - base_direct,
            "delta_recon": metrics["reconstruct_qa_acc"] - base_recon,
            "rouge_l": metrics["rouge_l"],
            "bertscore_f1": metrics["bertscore_f1"],
            "val_direct_std": metrics["direct_qa_acc_std"],
            "val_recon_std": metrics["reconstruct_qa_acc_std"],
            "n_samples": metrics["n_samples"],
        }
        rows.append(row)
        with open(out_jsonl, "a") as f:
            f.write(json.dumps(row) + "\n")

    # 7. Summary markdown
    rows.sort(key=lambda r: r["rank"])
    md_path = os.path.join(out_dir, "val_top20_summary.md")
    with open(md_path, "w") as f:
        f.write(f"# Top-20 val evaluation (v3_pilot_35 archive on "
                f"{len(val_samples)} held-out QA)\n\n")
        f.write(f"**Val baseline (uncompressed):** "
                f"direct={base_direct:.4f}, reconstruct={base_recon:.4f}\n\n")
        f.write("| rank | bin | train_comp | val_comp | val_direct | Δ_direct | "
                "val_recon | Δ_recon | val_min | rouge | bert |\n")
        f.write("|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for r in rows:
            f.write(
                f"| {r['rank']} | b{r['comp_bin']} | "
                f"{r['train_comp']:.2f}x | {r['val_comp']:.2f}x | "
                f"{r['val_direct']:.3f} | {r['delta_direct']:+.3f} | "
                f"{r['val_recon']:.3f} | {r['delta_recon']:+.3f} | "
                f"{r['val_min']:.3f} | {r['rouge_l']:.3f} | "
                f"{r['bertscore_f1']:.3f} |\n"
            )
    print(f"[done] wrote {md_path}  + {out_jsonl}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--top20-dir", required=True,
                   help="Path to v3_pilot_*/top20 (contains index.jsonl + programs/)")
    p.add_argument("--val-csv", required=True,
                   help="Path to pilot_val_v2.csv")
    p.add_argument("--output-dir", required=True,
                   help="Where to write val_top20_eval.jsonl + val_top20_summary.md "
                        "+ val_baseline.json")
    p.add_argument("--max-val-samples", type=int, default=50,
                   help="Cap val samples (default 50, all QA)")
    p.add_argument("--include-seed-only", action="store_true",
                   help="Also evaluate combined=0 / seed_ratio_only programs (default skip)")
    p.add_argument("--sample-concurrency", type=int, default=6,
                   help="Async concurrent samples per program (default 6)")
    p.add_argument("--remeasure-baseline", action="store_true",
                   help="Force re-measure even if val_baseline.json exists")
    p.add_argument("--skip-done", action="store_true",
                   help="Resume mode: keep existing val_top20_eval.jsonl, skip programs "
                        "whose id is already in it. Without this flag the existing JSONL "
                        "is deleted on start (fresh run).")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))
