"""Pure-accuracy fitness for the openevolve adapter (Plan A, 2026-04-20).

Design: fitness = accuracy only. Compression diversity is carried by the
MAP-Elites `comp_ratio` feature axis (8 bins, pre-seeded min=1.0, max=10.0
in run.py). Each (complexity × comp_ratio) cell stores the single best-acc
candidate, so scanning the occupied grid gives a sample of the Pareto
frontier (best accuracy attained at each compression regime).

Rationale: the earlier V11 3-zone fitness combined acc and comp into a
single max-min + aggregate scalar, which let compression gains compensate
for acc drops — incoherent with "best acc at any given comp" as the goal.
4_20_pilot1 confirmed it empirically: HoF landed in 3.7–6.4x with sparse
coverage in 1.5–3x. Pure-acc fitness + grid-carried diversity removes that
entire class of failure mode.

Hard bounds: s_len outside [1.3, 10.0] returns 0.0 so the engine cannot
cheat via near-identity compression (1.0x) nor by runaway compression.

Tie-breaker: fitness += 1e-6 * log(s_len). Breaks exact-tie stalemates
(same acc, different compression) in favour of the more-compressed
candidate without biasing the ranking at any meaningful acc difference.

NO explicit "acc > baseline" bonus (asked 2026-04-21). The user wondered
whether fitness should add a term rewarding candidates whose acc beats the
seed's anchor acc — i.e. "compression sometimes improves acc, reward that
explicitly". Reasoning for NOT adding it:

  * Within a MAP-Elites cell, candidates compete on ABSOLUTE acc. A
    candidate with acc > parent_acc already wins its cell — that IS the
    "reward" for breakthrough, intrinsic to the archive.
  * Adding `bonus = max(0, acc - anchor) * α` is a CONSTANT offset per run
    (anchor is fixed at preflight), so it rescales all scores by the same
    amount within the same cell. Cell-internal ordering is unchanged; the
    bonus contributes nothing.
  * A *cross-cell* bonus would violate MAP-Elites' invariant that cells are
    compared only to themselves. The whole point of the grid is to let
    high-comp low-acc candidates survive on their own terms.

If future pilots still over-crowd low-comp bins, the lever is diversity
(more diverse seeds, prompt hints, higher `num_diverse_programs`), NOT a
fitness bonus.
"""
from __future__ import annotations

import math
from typing import Any, Optional


# Hard bounds — matches evaluator.evaluate_stage1 and cascade stage1_min_ratio.
# fail both floors (direct_acc=0.58 < floor 0.67). Focus evolution on the
# achievable Pareto frontier [1.3, 3.0]x; re-widen later if floors are relaxed.
COMP_FLOOR = 1.3
COMP_CEILING = 3.0

# Summary-task quality decomposition (γ·rouge + δ·bert − ε·halluc).
# Weights pulled from FitnessConfig defaults so smoke keeps parity with
# the older pipeline's summary head while everything else simplifies.
GAMMA_ROUGE = 0.4
DELTA_BERT = 0.4
EPSILON_HALLUC = 0.2

# QA / summary mixing when both tasks contribute to one avg_result.
W_QA = 0.75
W_SUM = 0.25

TIE_BREAKER_EPS = 1e-6

# baseline pass; 0.0 means "no floor enforced". Applied in score() as a
# hard reject (returns 0.0 if either path's acc falls below its floor).
# Convention: both floors refer to ABSOLUTE acc, not delta-to-baseline.
DIRECT_QA_FLOOR = 0.0
RECONSTRUCT_QA_FLOOR = 0.0

# actually pick gold letter on ≥ X% of baseline samples", not just have high
# p_gold while picking wrong. Stage 1 = these gates; Stage 2 = logprob ranking.
# Set by run.py from baseline argmax measurement. 0.0 = gate disabled.
DIRECT_ARGMAX_FLOOR = 0.0
RECONSTRUCT_ARGMAX_FLOOR = 0.0

# gap exceeds this value. Catches the "one path 0.95, other path 0.50" pathology
# that mean-based fitness alone would tolerate. Set by run.py preflight as
# max(--gap-ceiling-floor, --gap-ceiling-mult × baseline_argmax_gap). 0.0 = disabled.
GAP_CEILING_ARGMAX = 0.0


def set_dual_path_floors(direct_floor: float, reconstruct_floor: float) -> None:
    """Set module-level dual-path logprob floors from run.py preflight."""
    global DIRECT_QA_FLOOR, RECONSTRUCT_QA_FLOOR
    DIRECT_QA_FLOOR = float(direct_floor)
    RECONSTRUCT_QA_FLOOR = float(reconstruct_floor)


def set_dual_path_argmax_floors(direct_floor: float, reconstruct_floor: float) -> None:
    """Set module-level dual-path ARGMAX floors (Stage 1 hard gate).

    Called by run.py preflight after measuring baseline argmax rates. Candidates
    whose mean argmax correctness falls below these floors are hard-rejected
    (score=0), bypassing Stage 2 logprob ranking entirely.
    """
    global DIRECT_ARGMAX_FLOOR, RECONSTRUCT_ARGMAX_FLOOR
    DIRECT_ARGMAX_FLOOR = float(direct_floor)
    RECONSTRUCT_ARGMAX_FLOOR = float(reconstruct_floor)


def set_gap_ceiling(ceiling: float) -> None:
    """Set the |D-R| argmax gap ceiling. 0.0 = disabled (no rejection)."""
    global GAP_CEILING_ARGMAX
    GAP_CEILING_ARGMAX = float(ceiling)


# --- V3 admissibility box (Skalse 2022 reward-hacking defense) ---
# Hard filters applied BEFORE computing fitness. Reject candidates that:
# 1. Compress ratio outside [1.3, 3.0] (already enforced by COMP_FLOOR/CEILING)
# 2. N-gram overlap with source outside [0.15, 0.75] — too low = fabricating
#    unrelated text (hallucination), too high = near-identity (not compressing).
# The overlap check is a cheap pre-fitness gate that blocks trivial hacks
# without needing any LM-based metric.
ADMISSIBILITY_NGRAM_MIN = 0.0   # disabled by default; set by run.py if GPU mode
ADMISSIBILITY_NGRAM_MAX = 1.0


def set_admissibility_box(ngram_min: float, ngram_max: float) -> None:
    """Enable/adjust n-gram overlap admissibility (v3 S1)."""
    global ADMISSIBILITY_NGRAM_MIN, ADMISSIBILITY_NGRAM_MAX
    ADMISSIBILITY_NGRAM_MIN = float(ngram_min)
    ADMISSIBILITY_NGRAM_MAX = float(ngram_max)


def make_bank_overrides(
    seed_acc_anchor: Optional[float] = None,
    seed_comp_anchor: Optional[float] = None,
) -> dict[str, Any]:
    """Compat shim — returns a dict the evaluator treats as opaque.

    Plan A doesn't use seed anchors (acc is absolute, not relative). The
    signature is kept so run.py's existing preflight call site doesn't have
    to change. The anchors are stashed only for diagnostics / logging.
    """
    return {
        "seed_acc_anchor": seed_acc_anchor,
        "seed_comp_anchor": seed_comp_anchor,
    }


def _summary_quality(avg: dict) -> float:
    """Weighted summary quality from rouge + bert − halluc components."""
    if not avg:
        return 0.0
    rouge = float(avg.get("normalized_acc") or avg.get("s_acc") or 0.0)
    bert = float(avg.get("bertscore_f1") or 0.0)
    halluc = float(avg.get("hallucination_score") or 0.0)
    return GAMMA_ROUGE * rouge + DELTA_BERT * bert - EPSILON_HALLUC * halluc


def _acc_for_task(avg_result: dict) -> float:
    """Extract the per-task acc metric(s) and collapse to one scalar.

    cascade_evaluate_async populates `_task_type` (single-task batch) or
    both `_qa_avg` and `_summary_avg` (mixed batch). Fall back to
    `normalized_acc` for older outputs.
    """
    task = avg_result.get("_task_type")
    qa_avg = avg_result.get("_qa_avg")
    sum_avg = avg_result.get("_summary_avg")

    if task == "qa":
        return float(avg_result.get("normalized_acc", 0.0) or 0.0)
    if task == "summary":
        return _summary_quality(avg_result)
    # Mixed batch
    if qa_avg is not None or sum_avg is not None:
        qa_fit = float((qa_avg or {}).get("normalized_acc", 0.0) or 0.0)
        sum_fit = _summary_quality(sum_avg or {})
        return W_QA * qa_fit + W_SUM * sum_fit
    return float(avg_result.get("normalized_acc", 0.0) or 0.0)


def score(avg_result: dict, overrides: Any = None) -> float:
    """Map a cascade S3 avg_result → single acc-only scalar.

    Returns 0.0 for candidates outside [1.3, 10.0] compression range.

    Dual-path mode (2026-04-21): when avg_result contains direct_qa_acc and
    reconstruct_qa_acc (populated by evaluate_dual_path_async), enforce
    per-path floors (hard reject → 0.0 if either fails) and use
    min(direct, reconstruct) as the fitness acc. This prevents compressors
    that ace one path but fail the other from entering the archive.
    """
    s_len = float(avg_result.get("s_len", 0.0) or 0.0)
    if not (COMP_FLOOR <= s_len <= COMP_CEILING):
        return 0.0

    # V3 admissibility box: reject compressors whose output has unreasonable
    # n-gram overlap with the source (only active when set_admissibility_box
    # has been called by run.py — opt-in).
    if ADMISSIBILITY_NGRAM_MIN > 0.0 or ADMISSIBILITY_NGRAM_MAX < 1.0:
        overlap = float(avg_result.get("ngram_overlap", -1.0))
        if overlap >= 0.0 and not (ADMISSIBILITY_NGRAM_MIN <= overlap <= ADMISSIBILITY_NGRAM_MAX):
            return 0.0

    # Dual-path gate: both paths must clear their respective floor.
    if avg_result.get("_dual_path"):
        direct = float(avg_result.get("direct_qa_acc", 0.0) or 0.0)
        recon  = float(avg_result.get("reconstruct_qa_acc", 0.0) or 0.0)
        # V3 STAGE 1 (hard gate): argmax-correct must be ≥ 80% × baseline
        # argmax. Rejects candidates where p_gold is "close" but receiver
        # actually picks wrong letter (partial-credit exploit defense).
        direct_argmax = float(avg_result.get("direct_argmax_correct", 0.0) or 0.0)
        recon_argmax  = float(avg_result.get("reconstruct_argmax_correct", 0.0) or 0.0)
        # Gap ceiling — rejects pathologically asymmetric candidates that
        # mean-based fitness alone would tolerate (e.g., D=0.95 R=0.50).
        if GAP_CEILING_ARGMAX > 0.0 and abs(direct_argmax - recon_argmax) > GAP_CEILING_ARGMAX:
            return 0.0
        if DIRECT_ARGMAX_FLOOR > 0.0 and direct_argmax < DIRECT_ARGMAX_FLOOR:
            return 0.0
        if RECONSTRUCT_ARGMAX_FLOOR > 0.0 and recon_argmax < RECONSTRUCT_ARGMAX_FLOOR:
            return 0.0
        # V3 STAGE 1 (soft gate): logprob floor (kept for backward compat with
        # pilot_v2 semantics; can be set to 0.0 to disable).
        if DIRECT_QA_FLOOR > 0.0 and direct < DIRECT_QA_FLOOR:
            return 0.0
        if RECONSTRUCT_QA_FLOOR > 0.0 and recon < RECONSTRUCT_QA_FLOOR:
            return 0.0
        #   Layer 1 — acc_primary = MIN(direct_argmax, recon_argmax)
        #             "Min ensures neither path collapses; mean tolerates
        #             pathological asymmetric candidates that ace one path
        #             and fail the other." Previous comment (kept below)
        #             argued for MEAN — that decision is now superseded.
        #             OLD: acc_primary = 0.5 * (direct + recon)  # mean
        #   Layer 2 — gap_term = -(direct_argmax - recon_argmax)**2 × 0.05
        #             Still useful even with MIN as the primary: keeps the
        #             gap penalty meaningful for tie-breaking among
        #             candidates with the same min.
        #   Layer 3 — lp_signal = mean(direct_lp, recon_lp)
        #             Continuous tie-break inside the same (min, gap) bucket.
        #   Layer 4 — log(comp_ratio) micro tie-break.
        #
        # Weight ladder (1.0 : 0.05 : 1e-4 : 1e-6): min dominates gap which
        # dominates logprob. No coefficient needs tuning — the layering exists
        # to resolve ties, not to balance objectives.
        acc_primary = min(direct_argmax, recon_argmax)
        gap_term = -((direct_argmax - recon_argmax) ** 2) * 0.05
        lp_signal = 0.5 * (direct + recon)
        tie = TIE_BREAKER_EPS * math.log(max(s_len, 1.0))
        return float(acc_primary + gap_term + 1e-4 * lp_signal + tie)

    acc = _acc_for_task(avg_result)
    tie = TIE_BREAKER_EPS * math.log(max(s_len, 1.0))
    return float(acc + tie)
