"""V2 shadow benchmark: fixed-manifest evaluation that gates HoF / best-pick.

Decoupled from the search layer: shadow eval measures generalization on a
manifest that never changes, so trends across iterations are comparable. Does
NOT feed back into fitness — only populates `Program.benchmark_status`,
`Program.shadow_*_delta`, and `Program.shadow_summary_{rouge,bert}` fields
and informs the controller layer.

Scope note (R2.7, 2026-04-18): summary shadow is now wired — cheap
text-level fidelity (ROUGE-L + BERTScore of compressor output vs source).
No receiver call, so cost is negligible vs the QA leg. `benchmark_status`
classification stays QA-only because ROUGE/BERT are continuous fidelity
signals (not pass/fail gates); summary metrics are reported separately for
trend monitoring.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from evolve_compressor_mb.config import Config
from evolve_compressor_mb.data_types import EvalSample


@dataclass
class ShadowManifest:
    """A frozen sample subset for periodic benchmark evaluation."""

    qa_samples: list[EvalSample] = field(default_factory=list)
    qa_bucket_by_id: dict[str, str] = field(default_factory=dict)
    # so run_shadow_eval can compress + score them without a second lookup.
    summary_samples: list[EvalSample] = field(default_factory=list)

    @property
    def size(self) -> int:
        return len(self.qa_samples)

    @property
    def summary_size(self) -> int:
        return len(self.summary_samples)

    def to_persistable_dict(self) -> dict:
        return {
            "qa_sample_ids": [s.sample_id for s in self.qa_samples],
            "qa_bucket_by_id": dict(self.qa_bucket_by_id),
            "summary_sample_ids": [s.sample_id for s in self.summary_samples],
        }


def build_shadow_manifest(
    config: Config,
    qa_pool: list[EvalSample],
    qa_bucket_by_id: dict[str, str],
    summary_samples: Optional[list[EvalSample]] = None,
) -> ShadowManifest:
    """Sample a fixed, bucket-balanced subset of the QA pool.

    Uses `random_seed + shadow_seed_offset` so this RNG stream is independent
    from both the per-iter resample pool and the admission gate subset (whose
    offset is +101). Falls back to whatever is available when a bucket is
    thin; never raises on an empty or imbalanced source pool.
    """
    per_bucket = max(1, config.shadow_qa_per_bucket)
    buckets = ("bucket_3of3", "bucket_2of3", "bucket_1of3", "bucket_0of3")
    by_bucket: dict[str, list[EvalSample]] = {b: [] for b in buckets}
    for s in qa_pool:
        b = qa_bucket_by_id.get(s.sample_id)
        if b in by_bucket:
            by_bucket[b].append(s)

    rng = random.Random(config.random_seed + config.shadow_seed_offset)
    picked: list[EvalSample] = []
    for b in buckets:
        pool = by_bucket[b]
        if not pool:
            continue
        k = min(per_bucket, len(pool))
        picked.extend(rng.sample(pool, k))

    # R2.7: cap summary side at shadow_summary_n so cost stays bounded.
    summary_pick: list[EvalSample] = []
    if summary_samples:
        n_sum = max(0, int(getattr(config, "shadow_summary_n", 30)))
        if n_sum > 0:
            if len(summary_samples) > n_sum:
                summary_pick = rng.sample(summary_samples, n_sum)
            else:
                summary_pick = list(summary_samples)

    return ShadowManifest(
        qa_samples=picked,
        qa_bucket_by_id=dict(qa_bucket_by_id),
        summary_samples=summary_pick,
    )


async def run_shadow_eval(
    compress_fn: Callable[[str], str],
    manifest: ShadowManifest,
    config: Config,
    baseline_cache: dict,
) -> dict:
    """Run the benchmark on the frozen manifest. Returns a flat metrics dict.

    Reuses `_evaluate_unfiltered_qa_utility` (the same evaluator the admission
    gate uses) to guarantee the metric definitions match. Keys in the returned
    dict are renamed with a `shadow_` prefix so they don't collide with
    per-iter utility fields in history/logs.

    On total failure (manifest empty, evaluator exception propagated by
    caller) returns an empty dict so the caller can skip persistence.
    """
    if not manifest.qa_samples and not manifest.summary_samples:
        return {}
    # Lazy import to avoid shadow <-> engine circular dependency at module load.
    from evolve_compressor_mb.engine import (
        _evaluate_unfiltered_qa_utility,
        _evaluate_unfiltered_summary_utility,
    )

    out: dict = {}
    if manifest.qa_samples:
        raw = await _evaluate_unfiltered_qa_utility(
            compress_fn,
            manifest.qa_samples,
            config,
            baseline_cache,
            manifest.qa_bucket_by_id,
            seed_offset=config.shadow_seed_offset,
        )
        if raw:
            out.update({
                "shadow_qa_count": raw.get("qa_eval_count", 0),
                "shadow_overall_delta": raw.get("qa_delta_acc"),
                "shadow_fulltext_acc": raw.get("qa_fulltext_acc"),
                "shadow_compressed_acc": raw.get("qa_compressed_acc"),
            })
            for b in ("3of3", "2of3", "1of3", "0of3"):
                out[f"shadow_{b}_delta"] = raw.get(f"qa_{b}_delta")
                out[f"shadow_{b}_count"] = raw.get(f"qa_{b}_count", 0)

    # R2.7: summary-side fidelity eval. Cheap text-level metrics (no receiver
    # call) so we can run them alongside QA without blowing the budget.
    if manifest.summary_samples:
        try:
            sum_raw = await _evaluate_unfiltered_summary_utility(
                compress_fn, manifest.summary_samples, config,
                seed_offset=config.shadow_seed_offset,
            )
        except Exception:
            sum_raw = {}
        if sum_raw:
            out["shadow_summary_count"] = sum_raw.get("summary_count", 0)
            out["shadow_summary_rouge"] = sum_raw.get("summary_rouge_mean")
            out["shadow_summary_bert"] = sum_raw.get("summary_bert_mean")
            out["shadow_summary_compression_ratio"] = (
                sum_raw.get("summary_compression_ratio_mean")
            )
    return out


def classify_benchmark_status(metrics: dict, config: Config) -> str:
    """Map shadow metrics to `pass` | `warn` | `fail` | `unknown`.

    SCOPE — QA ONLY. The shadow manifest contains only QA samples, so the
    returned status reflects QA generalization and says nothing about summary
    fidelity. Despite the generic name (`benchmark_status`), consumers should
    treat a `pass` as "QA did not regress on the frozen manifest" only. Summary
    fidelity is covered separately by cascade S4 + periodic UtilityEval.

    V10.2 pilot_2 (2026-04-19): returns WORST of three guards — overall delta,
    3of3 (hardest-bucket) delta, and absolute compressed_acc floor. Without
    the per-bucket guard, a candidate whose overall delta is -0.04 (pass) but
    whose 3of3 delta is -0.20 (receiver-utility collapsed on hard QA) slips
    through. Absolute floor catches runs where baseline itself is mediocre —
    delta alone would call 0.55 compressed vs 0.60 baseline "pass" even
    though the compressor is absolute-unusable.

    Thresholds from config:
        overall:  pass >= shadow_pass_threshold (−0.05 default)
                  warn >= shadow_warn_threshold (−0.10)
        3of3:     pass >= shadow_3of3_warn_threshold (−0.08)
                  warn >= shadow_3of3_fail_threshold (−0.15)
        absolute: pass if compressed_acc >= shadow_absolute_acc_floor (0.60)

    `unknown` is returned only when the overall delta is None; missing
    bucket/absolute metrics are treated as pass (no information → no veto)
    so legacy runs without the new fields don't regress status downward.
    """
    d = metrics.get("shadow_overall_delta")
    if d is None:
        return "unknown"

    overall_status = (
        "pass" if d >= config.shadow_pass_threshold
        else "warn" if d >= config.shadow_warn_threshold
        else "fail"
    )

    d3 = metrics.get("shadow_3of3_delta")
    bucket_status = "pass"
    if d3 is not None:
        bucket_status = (
            "pass" if d3 >= config.shadow_3of3_warn_threshold
            else "warn" if d3 >= config.shadow_3of3_fail_threshold
            else "fail"
        )

    abs_acc = metrics.get("shadow_compressed_acc")
    abs_status = "pass"
    if abs_acc is not None and abs_acc < config.shadow_absolute_acc_floor:
        abs_status = "fail"

    order = {"pass": 0, "warn": 1, "fail": 2}
    return max(
        (overall_status, bucket_status, abs_status),
        key=lambda s: order[s],
    )


def apply_shadow_to_program(program, metrics: dict, iteration: int) -> None:
    """Write shadow metrics back onto a Program (in place)."""
    if not metrics:
        return
    program.shadow_overall_delta = metrics.get("shadow_overall_delta")
    program.shadow_3of3_delta = metrics.get("shadow_3of3_delta")
    program.shadow_2of3_delta = metrics.get("shadow_2of3_delta")
    program.shadow_1of3_delta = metrics.get("shadow_1of3_delta")
    program.shadow_0of3_delta = metrics.get("shadow_0of3_delta")
    # R2.7: summary-side fidelity metrics (only set when summary was evaluated;
    # leave prior values if this snapshot only covered QA).
    if metrics.get("shadow_summary_rouge") is not None:
        program.shadow_summary_rouge = metrics.get("shadow_summary_rouge")
    if metrics.get("shadow_summary_bert") is not None:
        program.shadow_summary_bert = metrics.get("shadow_summary_bert")
    program.shadow_iter = iteration
