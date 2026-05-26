"""Periodic validation-set evaluation during pilot runs.

Every N iterations (default 5), pull top-K programs from the openevolve
archive (ranked by combined_score), evaluate each on the held-out
validation set (pilot_val_v2.csv QA-only), and log mean+std of:
  - direct_qa_acc, reconstruct_qa_acc, min_qa_acc
  - comp_ratio
  - ROUGE-L F1 (compressed vs original)
  - BERTScore F1 (compressed vs original)

Writes a JSONL file at ``{save_dir}/val_progress.jsonl`` with one entry per
checkpoint iteration. Used to monitor pilot progress and decide whether to
extend iterations beyond the planned 35.
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import statistics
import sys
import tempfile
from typing import Any, Callable

import numpy as np


async def _eval_one_program_on_val(
    compress_fn: Callable[[str], str],
    val_samples,
    config,
    cascade_cfg,
    comp_model_key: str,
) -> dict[str, float]:
    """Run dual-path cascade + ROUGE/BERTScore on one program × val samples.

    Returns dict with direct_qa_acc, reconstruct_qa_acc, min_qa_acc, comp_ratio,
    rouge_l, bertscore_f1.
    """
    from evolve_compressor_mb.evaluation import cascade_evaluate_async
    from evolve_compressor_mb.scoring import rouge_l_f1

    # Run the dual-path cascade on val samples
    status, avg, _ = await cascade_evaluate_async(
        compress_fn=compress_fn,
        samples=val_samples,
        config=config,
        cascade_cfg=cascade_cfg,
        iteration=0,
        total_iterations=1,
    )
    if avg is None:
        return {
            "status": status, "direct_qa_acc": 0.0, "reconstruct_qa_acc": 0.0,
            "min_qa_acc": 0.0, "comp_ratio": 0.0, "rouge_l": 0.0, "bertscore_f1": 0.0,
        }

    # Compute ROUGE-L between compressed and original for each val sample
    rouges = []
    compressed_pairs = []  # (compressed, original) for BERTScore batch
    for s in val_samples:
        try:
            compressed = compress_fn(s.text)
            if not compressed or not compressed.strip():
                rouges.append(0.0)
                continue
            rouges.append(rouge_l_f1(compressed, s.text))
            compressed_pairs.append((compressed, s.text))
        except Exception:
            rouges.append(0.0)
    rouge_l = float(np.mean(rouges)) if rouges else 0.0

    # BERTScore F1 via compression_helpers batch scorer (MPS-accelerated)
    bertscore_f1 = 0.0
    if compressed_pairs:
        try:
            from evolve_compressor_mb.scoring import score_bertscore_f1_batch
            preds = [c for c, _ in compressed_pairs]
            refs  = [o for _, o in compressed_pairs]
            scores = score_bertscore_f1_batch(preds, refs)
            bertscore_f1 = float(np.mean(scores)) if scores else 0.0
        except Exception as e:
            print(f"[val-watch] BERTScore skipped: {e}")

    return {
        "status": status,
        "direct_qa_acc": float(avg.get("direct_qa_acc", avg.get("s_acc_full", 0.0))),
        "reconstruct_qa_acc": float(avg.get("reconstruct_qa_acc", avg.get("s_acc", 0.0))),
        "min_qa_acc": float(avg.get("min_qa_acc", avg.get("s_acc", 0.0))),
        "comp_ratio": float(avg.get("s_len", 0.0)),
        "rouge_l": rouge_l,
        "bertscore_f1": bertscore_f1,
    }


def _load_compress_fn_from_code(code: str):
    """Import a compressor module from its code string, return compress()."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(code)
        fpath = f.name
    try:
        name = f"prog_{abs(hash(code)) % 10**9}"
        spec = importlib.util.spec_from_file_location(name, fpath)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.compress
    finally:
        try:
            os.unlink(fpath)
        except OSError:
            pass


async def run_val_progress_report(
    controller,
    val_samples,
    config,
    cascade_cfg,
    save_dir: str,
    iter_num: int,
    top_k: int = 10,
    comp_model_key: str = "llama31",
) -> dict[str, float]:
    """Run val eval on top-K programs from archive; log mean+std.

    Writes entry to {save_dir}/val_progress.jsonl and returns the aggregated dict.
    """
    # Pick top-K by combined_score
    all_programs = [
        p for p in controller.database.programs.values()
        if p.metrics.get("combined_score", 0.0) > 0.0
        and p.metrics.get("validity", 0.0) >= 0.5
    ]
    all_programs.sort(
        key=lambda p: p.metrics.get("combined_score", 0.0), reverse=True,
    )
    top_k_progs = all_programs[:top_k]
    if not top_k_progs:
        entry = {
            "iteration": iter_num, "n_programs": 0,
            "note": "no programs with combined_score>0",
        }
        _append_jsonl(save_dir, entry)
        return entry

    print(f"[val-watch] iter {iter_num}: evaluating top-{len(top_k_progs)} on {len(val_samples)} val samples…",
          flush=True)

    # Evaluate each program on val
    per_prog = []
    for rank, prog in enumerate(top_k_progs):
        try:
            compress_fn = _load_compress_fn_from_code(prog.code)
        except Exception as e:
            print(f"[val-watch]   rank {rank+1}: compile failed: {e}")
            continue
        try:
            m = await _eval_one_program_on_val(
                compress_fn, val_samples, config, cascade_cfg, comp_model_key,
            )
            m["program_id"] = prog.id
            m["train_combined"] = float(prog.metrics.get("combined_score", 0.0))
            m["train_comp"] = float(prog.metrics.get("comp_ratio", 0.0))
            per_prog.append(m)
        except Exception as e:
            print(f"[val-watch]   rank {rank+1}: eval failed: {type(e).__name__}: {e}")

    if not per_prog:
        entry = {"iteration": iter_num, "n_programs": 0, "note": "all evals failed"}
        _append_jsonl(save_dir, entry)
        return entry

    # Aggregate mean + std across top-K
    keys = ["direct_qa_acc", "reconstruct_qa_acc", "min_qa_acc",
            "comp_ratio", "rouge_l", "bertscore_f1"]
    agg = {"iteration": iter_num, "n_programs": len(per_prog)}
    for k in keys:
        vals = [p[k] for p in per_prog if k in p]
        if vals:
            agg[f"{k}_mean"] = float(np.mean(vals))
            agg[f"{k}_std"]  = float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
    agg["per_program"] = per_prog
    _append_jsonl(save_dir, agg)

    # Print summary line
    print(
        f"[val-watch] iter {iter_num:3d}: "
        f"direct={agg.get('direct_qa_acc_mean', 0):.3f}±{agg.get('direct_qa_acc_std', 0):.3f}  "
        f"recon={agg.get('reconstruct_qa_acc_mean', 0):.3f}±{agg.get('reconstruct_qa_acc_std', 0):.3f}  "
        f"comp={agg.get('comp_ratio_mean', 0):.2f}±{agg.get('comp_ratio_std', 0):.2f}x  "
        f"rouge_l={agg.get('rouge_l_mean', 0):.3f}  "
        f"bert_f1={agg.get('bertscore_f1_mean', 0):.3f}",
        flush=True,
    )
    return agg


def _append_jsonl(save_dir: str, entry: dict) -> None:
    path = os.path.join(save_dir, "val_progress.jsonl")
    with open(path, "a") as f:
        f.write(json.dumps(entry) + "\n")


async def val_watcher_loop(
    controller,
    val_samples,
    config,
    cascade_cfg,
    save_dir: str,
    iter_target: int,
    check_interval_iters: int = 5,
    poll_seconds: int = 45,
    top_k: int = 10,
) -> None:
    """Background coroutine that triggers val eval at multiples of
    check_interval_iters.

    Polls controller.database every `poll_seconds`; when the max observed
    iteration crosses a new multiple of `check_interval_iters`, fires a val
    eval. Terminates once iter_target is reached.
    """
    fired: set[int] = set()
    while True:
        try:
            max_iter = max(
                (int(p.iteration_found) for p in controller.database.programs.values()
                 if hasattr(p, "iteration_found") and p.iteration_found is not None),
                default=0,
            )
        except Exception:
            max_iter = 0
        milestone = (max_iter // check_interval_iters) * check_interval_iters
        if milestone >= check_interval_iters and milestone not in fired:
            fired.add(milestone)
            try:
                await run_val_progress_report(
                    controller, val_samples, config, cascade_cfg,
                    save_dir, milestone, top_k=top_k,
                )
            except Exception as e:
                print(f"[val-watch] iter {milestone} eval crashed: {type(e).__name__}: {e}")
        if max_iter >= iter_target:
            break
        await asyncio.sleep(poll_seconds)
