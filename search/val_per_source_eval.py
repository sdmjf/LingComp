"""Per-source val accuracy for selected top20 programs.

Evaluates direct_qa_acc and reconstruct_qa_acc per data source (A/B/C/E)
for a user-specified list of top20 ranks. Skips BERTScore + ROUGE
(not needed; only QA acc) so it runs ~2x faster than val_eval_top20.py.

USAGE
    python val_per_source_eval.py \
        --top20-dir ../runs/evolutions/pilot_v2/top20 \
        --val-csv ../data/merged_v2/val.csv \
        --output-dir ../runs/evolutions/pilot_v2/val_eval_top20_results \
        --ranks 1,6 \
        --max-val-samples 400 \
        --sample-concurrency 6
"""
from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import sys
import time
from collections import defaultdict
from typing import Callable

os.environ.setdefault("USE_LOCAL_GPU", "0")

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import numpy as np  # noqa: E402

import run_experiment_mb as rexp  # noqa: E402
from evolve_compressor_mb.config import Config, TaskConfig  # noqa: E402
from evolve_compressor_mb.evaluation import multi_receiver_evaluate_async  # noqa: E402


SOURCE_PREFIXES = {
    "A_race":         "A_race",
    "B_qasper":       "B_qasper",
    "C_multidoc":     "C_",
    "D_ultralong":    "D_",
    "E_longmemeval":  "E_",
}


def _infer_source(sample_id: str) -> str:
    for src, prefix in SOURCE_PREFIXES.items():
        if sample_id.startswith(prefix):
            return src
    return "unknown"


def _load_compress_fn(code_path: str) -> Callable[[str], str]:
    name = f"prog_{abs(hash(code_path)) % 10**9}"
    spec = importlib.util.spec_from_file_location(name, code_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.compress


async def eval_program_per_source(
    label: str,
    compress_fn: Callable[[str], str],
    val_samples,
    config: Config,
    sample_concurrency: int = 6,
) -> dict:
    sem = asyncio.Semaphore(sample_concurrency)

    async def _one(sample):
        async with sem:
            r = await multi_receiver_evaluate_async(compress_fn, sample, config)
            return sample, r

    print(f"[psrc] {label}: launching {len(val_samples)} samples × "
          f"{len(config.receiver_models)} receivers…", flush=True)
    t0 = time.time()
    results = await asyncio.gather(*[_one(s) for s in val_samples])
    elapsed = time.time() - t0

    # Bucket per source
    by_src_direct: dict[str, list[float]] = defaultdict(list)
    by_src_recon:  dict[str, list[float]] = defaultdict(list)
    by_src_comp:   dict[str, list[float]] = defaultdict(list)
    for sample, r in results:
        src = _infer_source(sample.sample_id)
        meta = r.meta or {}
        if meta.get("_dual_path"):
            by_src_direct[src].append(float(meta.get("direct_qa_acc", 0.0) or 0.0))
            by_src_recon[src].append(float(meta.get("reconstruct_qa_acc", 0.0) or 0.0))
        else:
            by_src_direct[src].append(float(r.s_acc_full or 0.0))
            by_src_recon[src].append(float(r.s_acc or 0.0))
        by_src_comp[src].append(float(r.s_len or 0.0))

    per_source = {}
    for src in sorted(by_src_direct):
        per_source[src] = {
            "n":             len(by_src_direct[src]),
            "direct_qa_acc": float(np.mean(by_src_direct[src])),
            "reconstruct_qa_acc": float(np.mean(by_src_recon[src])),
            "min_qa_acc":    float(np.mean([min(d, r) for d, r in
                                           zip(by_src_direct[src], by_src_recon[src])])),
            "comp_ratio":    float(np.mean(by_src_comp[src])),
        }

    overall = {
        "n":             sum(p["n"] for p in per_source.values()),
        "direct_qa_acc": float(np.mean([v for vs in by_src_direct.values() for v in vs])),
        "reconstruct_qa_acc": float(np.mean([v for vs in by_src_recon.values() for v in vs])),
        "comp_ratio":    float(np.mean([v for vs in by_src_comp.values() for v in vs])),
    }

    print(f"[psrc] {label}: done in {elapsed:.1f}s — "
          f"overall direct={overall['direct_qa_acc']:.3f} "
          f"recon={overall['reconstruct_qa_acc']:.3f} "
          f"comp={overall['comp_ratio']:.2f}x", flush=True)
    for src, p in per_source.items():
        print(f"  {src:<18} n={p['n']:>3}  "
              f"direct={p['direct_qa_acc']:.3f}  "
              f"recon={p['reconstruct_qa_acc']:.3f}  "
              f"comp={p['comp_ratio']:.2f}x", flush=True)

    return {
        "label":      label,
        "overall":    overall,
        "per_source": per_source,
        "elapsed_s":  elapsed,
    }


async def main_async(args):
    rexp._init_clients()
    from evolve_compressor_mb.llm_interface import register_llm_backend
    register_llm_backend(rexp.routing_backend, logprob_fn=rexp.routing_logprob_backend)

    val_samples = rexp.load_samples(args.val_csv, max_samples=10_000, seed=args.seed)
    val_samples = [s for s in val_samples if s.task == "qa"]
    if args.max_val_samples and args.max_val_samples < len(val_samples):
        val_samples = val_samples[: args.max_val_samples]
    print(f"[setup] val QA samples: {len(val_samples)}", flush=True)

    # Source distribution sanity
    src_dist = defaultdict(int)
    for s in val_samples:
        src_dist[_infer_source(s.sample_id)] += 1
    print(f"[setup] per-source: {dict(src_dist)}", flush=True)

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
        enable_bertscore=False,
        enable_entity_halluc=False,
        enable_dual_path=True,
        reconstruct_temperature=0.0,
        eval_repeats=1,
        max_concurrent_evals=12,
        task_configs={"summary": TaskConfig(enable_llm_judge=False, cascade_acc_threshold=0.20)},
    )

    # Resolve program files
    ranks_to_eval = [int(r) for r in args.ranks.split(",")]
    index_path = os.path.join(args.top20_dir, "index.jsonl")
    rank_to_id: dict[int, str] = {}
    with open(index_path) as f:
        for line in f:
            d = json.loads(line)
            rank_to_id[int(d["rank"])] = d["id"]

    out_dir = args.output_dir
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "val_per_source.jsonl")

    all_results = []
    for rank in ranks_to_eval:
        if rank not in rank_to_id:
            print(f"[skip] rank {rank} not in index.jsonl")
            continue
        pid_full = rank_to_id[rank]
        pid_short = pid_full[:8]
        prog_file = None
        for fn in os.listdir(os.path.join(args.top20_dir, "programs")):
            if fn.startswith(f"rank_{rank:02d}_") and pid_short in fn:
                prog_file = fn
                break
        if not prog_file:
            print(f"[skip] rank {rank}: no program file matched")
            continue
        prog_path = os.path.join(args.top20_dir, "programs", prog_file)
        compress_fn = _load_compress_fn(prog_path)
        result = await eval_program_per_source(
            f"rank {rank} ({pid_short})", compress_fn, val_samples, config,
            sample_concurrency=args.sample_concurrency,
        )
        result["rank"] = rank
        result["id"] = pid_full
        all_results.append(result)
        with open(out_path, "a") as f:
            f.write(json.dumps(result) + "\n")

    # Summary markdown
    md_path = os.path.join(out_dir, "val_per_source_summary.md")
    with open(md_path, "w") as f:
        f.write("# Per-source val accuracy (selected top20 programs)\n\n")
        for r in all_results:
            rank = r["rank"]
            pid = r["id"][:8]
            f.write(f"## rank {rank} ({pid})  comp={r['overall']['comp_ratio']:.2f}x\n\n")
            f.write("| source | n | direct | recon | min |\n")
            f.write("|---|---:|---:|---:|---:|\n")
            for src, p in r["per_source"].items():
                f.write(f"| {src} | {p['n']} | "
                        f"{p['direct_qa_acc']:.3f} | {p['reconstruct_qa_acc']:.3f} | "
                        f"{p['min_qa_acc']:.3f} |\n")
            f.write(f"| **overall** | {r['overall']['n']} | "
                    f"**{r['overall']['direct_qa_acc']:.3f}** | "
                    f"**{r['overall']['reconstruct_qa_acc']:.3f}** | — |\n\n")
    print(f"[done] wrote {md_path} + {out_path}", flush=True)


def parse_args():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--top20-dir", required=True)
    p.add_argument("--val-csv", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--ranks", required=True,
                   help="Comma-separated rank numbers, e.g. '1,6'")
    p.add_argument("--max-val-samples", type=int, default=400)
    p.add_argument("--sample-concurrency", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))
