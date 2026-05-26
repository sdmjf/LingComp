"""Core data structures used throughout the framework."""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional

import numpy as np


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class ScoringMethod(Enum):
    EXACT_MATCH = "exact_match"
    ROUGE_L = "rouge_l"
    TOKEN_F1 = "token_f1"
    LLM_JUDGE = "llm_judge"
    LOG_PROB = "log_prob"
    EVENT_EXTRACTION = "event_extraction"
    COMPOSITE = "composite"


# ---------------------------------------------------------------------------
# Artifact — feedback passed between evolution iterations
# ---------------------------------------------------------------------------

@dataclass
class Artifact:
    """Evaluation feedback injected into the next mutation prompt."""

    stderr: str = ""
    stdout: str = ""
    traceback: str = ""
    compressed_samples: list = field(default_factory=list)
    metrics_summary: dict = field(default_factory=dict)
    improvement_hint: str = ""
    # Failure cases for reflection-based mutation: list of dicts with keys
    # "sample_id", "original", "compressed", "question", "answer",
    # "receiver_response", "task"
    failure_cases: list = field(default_factory=list)
    # LLM-generated reflection analysis (populated by generate_reflection)
    reflection: str = ""
    # Structured failure localization (populated by failure_localizer on shadow
    # regressions). Each entry: {sample_id, missing_facts, distorted_facts,
    # hallucinated_facts, answer_support_missing, compression_failure_type,
    # receiver_disagreement}. See evolve_compressor/failure_localizer.py.
    failure_summary: list = field(default_factory=list)

    def to_prompt_str(self) -> str:
        parts: list[str] = []
        if self.stderr:
            parts.append(f"RUNTIME ERROR:\n{self.stderr[:500]}")
        if self.traceback:
            parts.append(f"TRACEBACK:\n{self.traceback[:500]}")
        if self.compressed_samples:
            parts.append("COMPRESSION EXAMPLES:")
            for orig, comp in self.compressed_samples[:3]:
                parts.append(f"  Original ({len(orig.split())}w): {orig[:150]}...")
                parts.append(f"  Compressed ({len(comp.split())}w): {comp[:150]}...")
                parts.append("")
        if self.metrics_summary:
            m = self.metrics_summary
            parts.append(
                f"METRICS: accuracy={m.get('s_acc', 0):.2f}, "
                f"fidelity={m.get('normalized_acc', 0):.2f}, "
                f"compression_ratio={m.get('s_len', 0):.1f}x, "
                f"event_retention={m.get('event_retention', 0):.2f}"
            )
        if self.improvement_hint:
            parts.append(f"IMPROVEMENT NEEDED: {self.improvement_hint}")
        if self.reflection:
            parts.append(f"FAILURE ANALYSIS:\n{self.reflection}")
        return "\n".join(parts) if parts else ""


# ---------------------------------------------------------------------------
# EvalSample / EvalResult
# ---------------------------------------------------------------------------

@dataclass
class EvalSample:
    sample_id: str
    task: str
    text: str
    question: str
    answer: str
    options: Optional[list[str]] = None
    meta: Optional[dict[str, Any]] = None
    key_events: Optional[list[str]] = None


@dataclass
class EvalResult:
    sample_id: str
    receiver: str
    task: str
    compressed_text: str
    raw_response: str
    raw_response_full: str
    s_acc: float
    s_acc_full: float
    s_len: float
    comp_token_frac: float
    normalized_acc: float
    delta_to_full: float
    log_prob_score: float = 0.0
    log_prob_score_full: float = 0.0
    event_retention: float = 1.0
    entity_retention: float = 1.0
    numeric_retention: float = 1.0
    relation_retention: float = 1.0
    temporal_retention: float = 1.0
    structural_retention_detail: Optional[dict] = None
    embedding_similarity: float = 0.0
    hallucination_score: float = 0.0
    omission_score: float = 0.0
    llm_judge_score: float = 0.0
    composite_score: float = 0.0
    # Summary-task metrics (computed at cascade S3+):
    bertscore_f1: float = 0.0            # BERTScore F1(decoded, gold_summary), in [0, 1]
    bertscore_f1_full: float = 0.0       # Same against full-text receiver baseline, for norm
    entity_halluc_rate: float = 0.0      # |ent(decoded) − ent(original)| / |ent(decoded)|
    artifact: Optional[Artifact] = None
    meta: Optional[dict[str, Any]] = None


# ---------------------------------------------------------------------------
# Program — an evolved compressor
# ---------------------------------------------------------------------------

@dataclass
class Program:
    """A compressor program (aligned with OpenEvolve's Program concept).

    V2 layer separation:
      - `fitness` drives search (candidate ranking, parent sampling, admission).
        Alias as `search_score` for readability at call sites.
      - `benchmark_status` + `shadow_*` fields record the shadow-manifest eval;
        they do NOT feed back into `fitness`, only gate HoF/best-pick.
    """

    id: str
    code: str
    metrics: dict
    fitness: float = 0.0
    behavior: tuple = (0, 0, 0)
    parent_id: Optional[str] = None
    generation: int = 0
    artifact: Optional[Artifact] = None
    timestamp: float = 0.0
    island_id: int = 0  # which island this program belongs to
    # V2 benchmark layer fields (populated by shadow eval; None until first snap)
    # ONLY. The field name is legacy — it does not include summary fidelity.
    # Treat a `pass` as "QA did not regress on the frozen shadow manifest".
    benchmark_status: Optional[str] = None  # "pass" | "warn" | "fail" | None
    shadow_overall_delta: Optional[float] = None
    shadow_3of3_delta: Optional[float] = None
    shadow_2of3_delta: Optional[float] = None
    shadow_1of3_delta: Optional[float] = None
    shadow_0of3_delta: Optional[float] = None
    shadow_summary_rouge: Optional[float] = None
    shadow_summary_bert: Optional[float] = None
    shadow_iter: Optional[int] = None  # iter at which shadow snapshot was taken
    # in. Values: "qa_safe" | "balanced" | "high_comp". Set by _route_to_bank
    # on admission; defaults to balanced for legacy checkpoints.
    bank_id: str = "balanced"
    # bank-scored value (bank's own FitnessConfig). `raw_fitness` preserves
    # the engine-computed "balanced-style" score for comparison / logs.
    # None when per-bank scoring is disabled or the program predates it.
    raw_fitness: Optional[float] = None
    # Rolling fitness smoothing to damp per-iter resample noise. The live
    # `fitness` field holds the most recent raw score (back-compat for every
    # caller that already reads it); `smoothed_fitness` is the k-iter mean and
    # is what parent sampling / HoF should prefer once populated. Both fields
    # are written on admission.
    fitness_history: list = field(default_factory=list)
    smoothed_fitness: Optional[float] = None

    @property
    def search_score(self) -> float:
        # Prefer the smoothed score once we have >=2 evaluations; fall back to
        # raw `fitness` for first-time admissions / legacy programs.
        if self.smoothed_fitness is not None and len(self.fitness_history) >= 2:
            return self.smoothed_fitness
        return self.fitness

    def to_dict(self) -> dict:
        d = {
            "id": self.id,
            "code": self.code,
            "metrics": self.metrics,
            "fitness": self.fitness,
            "behavior": list(self.behavior),
            "parent_id": self.parent_id,
            "generation": self.generation,
            "timestamp": self.timestamp,
            "island_id": self.island_id,
            "benchmark_status": self.benchmark_status,
            "shadow_overall_delta": self.shadow_overall_delta,
            "shadow_3of3_delta": self.shadow_3of3_delta,
            "shadow_2of3_delta": self.shadow_2of3_delta,
            "shadow_1of3_delta": self.shadow_1of3_delta,
            "shadow_0of3_delta": self.shadow_0of3_delta,
            "shadow_summary_rouge": self.shadow_summary_rouge,
            "shadow_summary_bert": self.shadow_summary_bert,
            "shadow_iter": self.shadow_iter,
            "bank_id": self.bank_id,
            "fitness_history": list(self.fitness_history),
            "smoothed_fitness": self.smoothed_fitness,
            "raw_fitness": self.raw_fitness,
        }
        # Serialize artifact for checkpoint continuity
        if self.artifact is not None:
            d["artifact"] = {
                "stderr": self.artifact.stderr,
                "traceback": self.artifact.traceback,
                "compressed_samples": self.artifact.compressed_samples[:3],
                "metrics_summary": self.artifact.metrics_summary,
                "improvement_hint": self.artifact.improvement_hint,
                "failure_cases": self.artifact.failure_cases[:3],
                "reflection": self.artifact.reflection,
                "failure_summary": getattr(self.artifact, "failure_summary", []),
            }
        return d

    @staticmethod
    def from_dict(d: dict) -> Program:
        artifact = None
        if "artifact" in d and d["artifact"]:
            a = d["artifact"]
            artifact = Artifact(
                stderr=a.get("stderr", ""),
                traceback=a.get("traceback", ""),
                compressed_samples=a.get("compressed_samples", []),
                metrics_summary=a.get("metrics_summary", {}),
                improvement_hint=a.get("improvement_hint", ""),
                failure_cases=a.get("failure_cases", []),
                reflection=a.get("reflection", ""),
                failure_summary=a.get("failure_summary", []),
            )
        return Program(
            id=d["id"], code=d["code"], metrics=d["metrics"],
            fitness=d.get("fitness", 0),
            behavior=tuple(d.get("behavior", (0, 0, 0))),
            parent_id=d.get("parent_id"),
            generation=d.get("generation", 0),
            timestamp=d.get("timestamp", 0),
            island_id=d.get("island_id", 0),
            artifact=artifact,
            benchmark_status=d.get("benchmark_status"),
            shadow_overall_delta=d.get("shadow_overall_delta"),
            shadow_3of3_delta=d.get("shadow_3of3_delta"),
            shadow_2of3_delta=d.get("shadow_2of3_delta"),
            shadow_1of3_delta=d.get("shadow_1of3_delta"),
            shadow_0of3_delta=d.get("shadow_0of3_delta"),
            shadow_summary_rouge=d.get("shadow_summary_rouge"),
            shadow_summary_bert=d.get("shadow_summary_bert"),
            shadow_iter=d.get("shadow_iter"),
            bank_id=d.get("bank_id", "balanced"),
            fitness_history=list(d.get("fitness_history", [])),
            smoothed_fitness=d.get("smoothed_fitness"),
            raw_fitness=d.get("raw_fitness"),
        )


# ---------------------------------------------------------------------------
# Fitness configuration
# ---------------------------------------------------------------------------

@dataclass
class FitnessConfig:
    """V10 HM-core dual-task fitness (2026-04-18).

    Prior versions (Plan-Y multiplicative `base·gate·delta_penalty·comp_mult`)
    exhibited antagonism between acc and compression — the capped compression
    multiplier saturated at s_len≈6x, while the cubic feasibility gate amplified
    even small acc drops into runaway penalties. 15-iter pilot plateaued at
    fit≈0.86 with s_len drifting back to 1.70x because no formulation in that
    family rewarded "both dims go up together".

    V10 core: harmonic mean of two normalized dims —

        an = clip((s_acc - T_MIN) / (1 - T_MIN), 0, +∞)    # acc axis
        cn = log(max(s_len, 1)) / log(compression_ref)      # comp axis (no cap)
        hm = 2·an·cn / (an + cn)                             # harmonic mean
        fit = hm + joint_bonus·max(0, s_acc - ACC_ITER0)·cn
              - delta_hinge_lambda·max(0, -delta)^2          # soft penalties
              - halluc_weight·halluc  + event_weight·(evt-0.5)

    HM structurally forbids the "trade one dim for the other" path — if either
    an or cn is near zero, HM ≈ 0 regardless of how strong the other dim is.
    Joint bonus adds a small convex pull toward the top-right quadrant (both
    acc > iter0 seed AND real compression gain). No compression cap: log scale
    + HM edge-weighting provides natural marginal decay past compression_ref,
    so extreme compression still earns monotone (but diminishing) gradient.

    Hard gate: `s_acc < T_MIN` returns sub-zero continuous value so the engine's
    admission/ranking still differentiates among failed candidates.

    Dual-task:
        fit_qa  = HM(s_acc, s_len)                 + bonuses/penalties
        fit_sum = HM(quality_sum, s_len)           where quality_sum = γ·rouge + δ·bert − ε·halluc
        fit     = w_qa·fit_qa + w_sum·fit_sum      (both-must-pass floor via min_task_pass)
    """

    # --- Task weights (must sum to 1.0) ---
    # directly quantifiable signal — summary signal (ROUGE/BERT) is noisier
    # and easier to game with hallucination-heavy compressions.
    w_qa: float = 0.75
    w_sum: float = 0.25

    # --- Summary quality sub-weights (quality = γ·rouge + δ·bert − ε·halluc) ---
    gamma_rouge: float = 0.4
    delta_bert: float = 0.4
    epsilon_halluc: float = 0.2

    # Both axes are anchored to the SEED's measured (acc, comp). Fitness=0
    # at the seed; positive only when BOTH axes exceed the anchor margin.
    # Rationale: the previous T_MIN=0.56 / compression_ref=3.0 baseline-anchored
    # formulation let the HM trade acc for comp — iter-8 candidate at
    # (acc=0.673, comp=1.69x) scored fit=0.483 while the seed (0.718, 1.47x)
    # scored 0.351 because cn's normalization (log(s_len)/log(3.0)) let comp
    # growth outscale an's loss. Seed-anchoring makes seed the fitness zero
    # and forces Pareto improvement (acc↑ AND comp↑) to earn any positive
    # reward. The engine MUST set these after seed evaluation; the legacy
    # defaults are kept only to let unit tests and pickled configs load.
    seed_acc_anchor: Optional[float] = None     # set by engine from seed.mix_acc
    seed_comp_anchor: Optional[float] = None    # set by engine from seed.mix_comp
    # Margin below the anchor the formula tolerates as noise — acc/comp above
    # (anchor - margin) still produces a continuous ramp; below it, an/cn=0.
    anchor_acc_margin: float = 0.03             # hard-reject gate beyond this
    anchor_comp_margin: float = 0.03            # hard-reject gate (comp below)
    # Noise dead-zone: within ±noise the axis is treated as "flat" (u=0) so a
    # genuine compression-frontier push with acc jittering ~-0.005 (below per-
    # iter sampling noise on 60 QA) still earns comp credit. Outside the dead-
    # zone, u is signed and the Pareto gate suppresses the aggregate bonus —
    # so drop-of-similar-magnitude-as-gain gets no reward.
    anchor_acc_noise: float = 0.01
    anchor_comp_noise: float = 0.02
    # Span above the anchor that maps to u = 1.0 (unit-of-improvement). u is
    # NOT capped past 1.0 — a +2.0 u still produces linear reward, just with
    # the usual span as its scale.
    anchor_acc_span: float = 0.10               # acc = anchor + 0.10 → u_acc=1
    anchor_comp_span: float = 0.50              # s_len = anchor + 0.50x → u_comp=1
    # --- Max-min scalarization aggregate weight ---
    # J = min(u_acc, u_comp) + λ·(u_acc + u_comp)   (codex max-min design)
    # λ=0 is pure max-min (single-axis gain yields 0); too restrictive for
    # the user's stated goal ("acc up, comp unchanged is also welcome"). λ=0.25 means a single
    # axis +1.0 earns 0.25 while a dual +1.0 earns 1.25 — single-axis still
    # rewarded linearly, dual strictly dominates. Keep small (≤0.5) so
    # dominance stays the primary signal, aggregate is secondary.
    maxmin_aggregate_weight: float = 0.25
    # When `target_comp` is set (per-bank override via BankFitnessOverrides),
    # u_comp is computed as a 3-zone piecewise:
    #   Zone 1  s_len in [anchor, target_comp)          : linear ramp 0 → 1
    #   Zone 2  s_len in [target_comp, target + taper]  : linear taper 1 → 0
    #   Zone 3  s_len >= target + taper                 : squared-hinge penalty
    #                                                     u = −λ · overshoot²
    # Rationale: prior V10 u_comp was unbounded above target, so each +1x
    # compression always kept rewarding and max-min aggregate pushed evolution
    # toward ever-higher compression. The 4_20_pilot1 run produced HoF entries
    # entirely in the 3.7–6.4x range with very sparse coverage in the useful
    # 1.5–3x band. With target_comp set, the fitness creates 3 local optima
    # (one per bank target) and Zone 3 actively repels runaway compression.
    # None = legacy V10 path (seed-anchored log ratio) — default for back-compat.
    target_comp: Optional[float] = None
    taper_width: float = 0.75
    overshoot_penalty_lambda: float = 10.0
    # Legacy defaults (unused once seed_*_anchor is set; preserved for callers
    # that still read T_MIN/compression_ref).
    T_MIN: float = 0.56
    ACC_ITER0: float = 0.70
    compression_ref: float = 3.0

    # --- V10 bonus / penalty coefficients ---
    # joint_bonus_weight: pull toward top-right quadrant — fires only when
    #   s_acc > ACC_ITER0 (beating seed) AND cn > 0 (real compression).
    # delta_hinge_lambda: squared-hinge penalty on ABSOLUTE acc drop from
    #   full-text. penalty = λ·max(0,-delta)^2 → delta=-0.05 costs 0.025·λ,
    #   delta=-0.1 costs 0.1·λ. Scale of 10 gives meaningful but bounded bite.
    # halluc_weight: subtractive penalty on avg_result["hallucination_score"].
    # event_weight: small bonus for event_retention > 0.5 (centering).
    joint_bonus_weight: float = 0.5
    delta_hinge_lambda: float = 10.0
    halluc_weight: float = 0.3
    event_weight: float = 0.1

    # --- Summary-side soft gate ---
    # T_summary: floor on quality_sum = γ·rouge + δ·bert − ε·halluc. When
    # quality_sum < T_summary, fitness shrinks linearly — no hard zero since
    # summary metrics are noisier than QA and we don't want to reject on
    # measurement variance alone. Keeping the name for cfg back-compat.
    T_summary: float = 0.30

    # --- Both-tasks-must-pass floor (combined dispatch only) ---
    # If either fit_qa or fit_sum falls below this, combined fitness = 0.
    # showed the old tight floor zeroed 87% of admits. Negative values are
    # valid — the max-min anchor formula scores "slightly below seed" as a
    # small negative, which is still useful gradient for the mutator; only
    # a catastrophic ≥20% drop on one axis should zero the candidate now.
    min_task_pass: float = -0.20

    # --- QA delta_to_full guard ---
    # When avg s_acc_full < delta_penalty_min_anchor the batch's baseline is
    # unreliable and the delta hinge is skipped (no penalty applied).
    delta_penalty_min_anchor: float = 0.50

    # Hard gate: if s_len < min_s_len, compute_fitness returns 0.0 immediately.
    # Used to force the high_comp bank to only admit candidates at s_len ≥ 1.8.
    # Default 0.0 = disabled (balanced and qa_safe banks don't enforce this).
    min_s_len: float = 0.0

    # --- Legacy Plan-Y fields (kept for back-compat; UNUSED by V10 core) ---
    # Retained so existing BankFitnessOverrides / pickled configs still load.
    # V10 ignores these — the HM core replaces gate/multiplier/enhancement.
    T_qa: float = 0.75                    # legacy; V10 uses T_MIN
    feasibility_exponent: float = 3.0     # legacy
    enhancement_bonus: float = 0.3        # legacy
    compression_anchor: float = 1.5       # legacy; V10 uses compression_ref
    compression_slope: float = 0.35       # legacy
    compression_floor: float = 0.9        # legacy
    compression_ceiling: float = 1.5      # legacy
    delta_penalty_t1: float = -0.05       # legacy (stepwise); V10 uses hinge
    delta_penalty_t2: float = -0.10       # legacy

    def __post_init__(self):
        errors = []
        if abs(self.w_qa + self.w_sum - 1.0) > 1e-6:
            errors.append(
                f"w_qa + w_sum must sum to 1.0, got {self.w_qa + self.w_sum:.4f}"
            )
        for name, v in [("w_qa", self.w_qa), ("w_sum", self.w_sum)]:
            if v < 0 or v > 1:
                errors.append(f"{name} must be in [0, 1], got {v}")
        for name, v in [
            ("gamma_rouge", self.gamma_rouge),
            ("delta_bert", self.delta_bert),
            ("epsilon_halluc", self.epsilon_halluc),
        ]:
            if v < 0:
                errors.append(f"{name} must be >= 0, got {v}")
        if not (-1.0 <= self.min_task_pass <= 1.0):
            errors.append(f"min_task_pass must be in [-1, 1], got {self.min_task_pass}")
        if errors:
            raise ValueError("Invalid FitnessConfig: " + "; ".join(errors))


@dataclass
class BankFitnessOverrides:
    """V2.5 per-bank fitness presets (2026-04-18).

    Each bank evaluates candidates under its own FitnessConfig. The default
    (`balanced`) is the same formula the engine uses for mid-run logs and the
    HoF's scalar. `qa_safe` tightens the QA gate and weakens the compression
    reward; `high_comp` inverts the tradeoff — it REQUIRES s_len ≥ 1.8 via
    `min_s_len` (hard zero below that), loosens T_qa, and raises the
    compression ceiling so aggressive candidates get real gradient.

    Motivation: in V2.0 all three banks shared one FitnessConfig, so the
    mutator had no incentive to produce high-compression candidates — doing
    so only lowered its `fitness` score. Multi-bank routing was necessary
    but not sufficient; per-bank scoring is the missing half.
    """
    # piecewise. Bank spacing 0.75x with taper_width 0.75 ensures each bank
    # has a non-overlapping reward zone around its target.
    qa_safe: "FitnessConfig" = field(default_factory=lambda: FitnessConfig(
        target_comp=1.5,
        taper_width=0.75,
        overshoot_penalty_lambda=10.0,
        min_s_len=0.0,
    ))
    balanced: "FitnessConfig" = field(default_factory=lambda: FitnessConfig(
        target_comp=2.25,
        taper_width=0.75,
        overshoot_penalty_lambda=10.0,
        min_s_len=0.0,
    ))
    high_comp: "FitnessConfig" = field(default_factory=lambda: FitnessConfig(
        target_comp=3.0,
        taper_width=0.75,
        overshoot_penalty_lambda=10.0,
        min_s_len=2.5,              # admission floor keeps the bank distinct
    ))

    def get(self, bank_name: str) -> "FitnessConfig":
        """Return the FitnessConfig for a bank, falling back to balanced."""
        return {
            "qa_safe": self.qa_safe,
            "balanced": self.balanced,
            "high_comp": self.high_comp,
        }.get(bank_name, self.balanced)


def _logprob_delta_norm(lp_comp: float, lp_full: float) -> float:
    """Map the (compressed - full) logprob delta into [0, 1].

    Both inputs are already normalized in [0, 1] by normalize_logprob().
    The delta therefore lies in [-1, 1]; in practice it is usually slightly
    negative (compressed text strips supporting context). We rescale via
    clip(delta + 0.5, 0, 1) so that:
        delta = 0    → 0.5 (parity with full text)
        delta = +0.5 → 1.0 (compressed beats full)
        delta = -0.5 → 0.0 (compressed clearly worse)
    """
    delta = lp_comp - lp_full
    return float(np.clip(delta + 0.5, 0.0, 1.0))


def _compression_multiplier(s_len: float, cfg: FitnessConfig) -> float:
    """LEGACY Plan-Y compression multiplier. Kept for back-compat/tests only —
    V10 HM core uses `_compression_norm_log` instead.

        multiplier = clip(1 + slope * log(s_len / anchor), floor, ceiling)
    """
    if s_len <= 0:
        return cfg.compression_floor
    raw = 1.0 + cfg.compression_slope * math.log(s_len / cfg.compression_anchor)
    return float(np.clip(raw, cfg.compression_floor, cfg.compression_ceiling))


def _compression_norm_log(s_len: float, cfg: FitnessConfig) -> float:
    """V10.1 seed-anchored log-scaled compression norm (2026-04-19).

    When `seed_comp_anchor` is set (post-seed-eval):
        floor = seed_comp - anchor_comp_margin          # noise tolerance
        top   = seed_comp + anchor_comp_span            # saturation target
        cn = 0                                   at s_len <= floor
        cn = log(s_len/floor) / log(top/floor)   otherwise, uncapped past 1.0

    V11 (2026-04-21): when `cfg.target_comp` is set, the 3-zone piecewise
    takes priority — same shape as _fitness_qa_maxmin so QA and summary
    fitness share the same u_comp definition and compression incentive.

    Legacy fallback (pre-seed or unit tests): `cn = log(s_len)/log(compression_ref)`
    so anything already depending on the old anchor keeps running.
    """
    if cfg.target_comp is not None and cfg.seed_comp_anchor is not None:
        return _compression_util_3zone(s_len, cfg.seed_comp_anchor, cfg)

    anchor = cfg.seed_comp_anchor
    if anchor is None:
        if s_len <= 1.0:
            return 0.0
        ref = max(cfg.compression_ref, 1.1)
        return math.log(s_len) / math.log(ref)

    floor = max(1.0, anchor - cfg.anchor_comp_margin)
    top = max(floor + 1e-3, anchor + cfg.anchor_comp_span)
    if s_len <= floor:
        return 0.0
    return math.log(s_len / floor) / math.log(top / floor)


def _compression_util_3zone(s_len: float, seed_comp: float, cfg: FitnessConfig) -> float:
    """V11 3-zone per-bank target compression utility (2026-04-21).

    Zone 1  [seed_comp, target)            : linear ramp 0 → 1
    Zone 2  [target, target+taper)         : linear taper 1 → 0
    Zone 3  [target+taper, ∞)              : u = −λ·(s_len − target − taper)²

    Below seed_comp: negative (clipped at −1.0) so the aggregate still
    rewards staying close to the seed's native comp; far below floor gets
    handled by the hard-reject gate upstream in compute_fitness.
    """
    target = cfg.target_comp
    if target is None:
        return 0.0
    # Ramp denominator: (target - seed_comp), but never narrower than taper_width
    # so the Zone 1 slope stays sane when seeds land near target.
    ramp_denom = max(target - seed_comp, cfg.taper_width)
    if s_len < target:
        u = (s_len - seed_comp) / ramp_denom
        return max(u, -1.0)
    if s_len < target + cfg.taper_width:
        return 1.0 - (s_len - target) / cfg.taper_width
    overshoot = s_len - (target + cfg.taper_width)
    return float(-cfg.overshoot_penalty_lambda * overshoot * overshoot)


def _harmonic_mean(a: float, c: float) -> float:
    """HM(a, c) = 2·a·c / (a + c). 0 when either input is 0."""
    denom = a + c
    if denom <= 1e-9:
        return 0.0
    return 2.0 * a * c / denom


def _hard_feasibility_gate(acc: float, T: float, k: float = 3.0) -> float:
    """Hard polynomial feasibility gate.

        gate(acc) = (min(acc, T) / T) ** k       for acc < T
        gate(acc) = 1.0                           for acc >= T

    Multiplied directly into fitness so that any candidate falling below the
    feasibility threshold is *aggressively* shrunk regardless of how strong
    its quality or compression signals look. Replaces a soft sigmoid penalty
    that was too gentle (Codex review #1: a 6× / acc=0.75 candidate was
    beating a 1.5× / acc=1.0 candidate).

    With k=3 and T=0.75 (Plan Y):
        acc = 0.75 → 1.000   acc = 0.70 → 0.813   acc = 0.65 → 0.651
        acc = 0.55 → 0.395   acc = 0.45 → 0.216   acc = 0.30 → 0.064
    """
    if T <= 0:
        return 1.0
    ratio = max(acc, 0.0) / T
    return float(min(ratio, 1.0) ** k)


def _qa_delta_penalty(avg_result: dict[str, float], cfg: FitnessConfig) -> float:
    """Soft penalty on fit_qa based on absolute accuracy drop from full-text.

    Ratio-based normalized_acc hides degradation when the anchor itself is
    low (s_acc_full=0.58, s_acc=0.55 → ratio 0.95 but delta=-0.03 is real).
    This gate uses the *absolute* delta:

        delta ≥ 0             → 1.0  (no penalty, parity or better)
        t1 ≤ delta < 0        → 0.6  (mild drop)
        t2 ≤ delta < t1       → 0.2  (significant drop — heavy penalty)
        delta < t2            → 0.0  (cull — meaningful QA damage)

    Guarded by avg baseline: when s_acc_full < delta_penalty_min_anchor the
    batch's anchors are too unreliable for delta to be meaningful, so the
    penalty is skipped (multiplier=1.0).
    """
    s_acc_full = float(avg_result.get("s_acc_full", 0.0))
    if s_acc_full < cfg.delta_penalty_min_anchor:
        return 1.0
    delta = float(avg_result.get("delta_to_full", 0.0))
    if delta < cfg.delta_penalty_t2:
        return 0.0
    if delta < cfg.delta_penalty_t1:
        return 0.2
    if delta < 0.0:
        return 0.6
    return 1.0


def _fitness_qa(avg_result: dict[str, float], cfg: FitnessConfig) -> float:
    """V10.2 seed-anchored max-min QA fitness (2026-04-19).

    Replaces the prior HM formulation (2026-04-18) after a unit test
    exposed a "single-axis compensation" loophole: HM let a candidate at
    (acc=seed, comp>seed) score 0.33 because `an` had non-zero mass inside
    the anchor margin. Max-min eliminates this — see codex's max-min
    scalarization note.

    User-stated acceptance rule (2026-04-19):
        (acc ≥ seed) AND (comp ≥ seed), with at least one strict inequality
        = weak Pareto improvement.  Both flat also acceptable (= seed).
        Either axis dropping beyond its noise margin → hard reject (-∞).

    Formula (V10.2-dz, 2026-04-19):
        floor_acc  = seed_acc  - anchor_acc_margin        # hard-reject gate
        floor_comp = seed_comp - anchor_comp_margin

        if s_acc  < floor_acc  → return large negative   (margin-out drop)
        if s_len  < floor_comp → return large negative

        # Signed u with noise dead-zone
        u_acc  = 0                                if |Δacc| ≤ anchor_acc_noise
        u_acc  = (Δacc − sign·noise) / span_acc   otherwise  (signed)
        u_comp = 0 / signed log-ratio symmetric around seed_comp±comp_noise

        J = min(u_acc, u_comp)
        if u_acc ≥ 0 AND u_comp ≥ 0:
            J += λ · (u_acc + u_comp)              # Pareto-gated aggregate
        fit = J + evt_bonus − delta_pen − halluc_pen

    Why the dead-zone + Pareto gate combination:
      - Dead-zone: per-iter 60-sample QA noise ≈ ±0.01-0.02. Treating |Δacc|
        ≤ 0.01 as "flat" lets a real compression breakout (e.g. +0.50x comp
        with -0.005 acc jitter) earn u_comp credit. Without this, every
        noise-level acc reading would couple into min() and block admission.
      - Pareto gate on the aggregate: once either axis is truly negative
        (outside dead-zone), the λ·sum bonus is REMOVED — so "acc drops,
        comp rises by comparable magnitude" cannot paper over via aggregate;
        the min() term alone governs j_core and it's negative.

    Fallback (cfg.seed_acc_anchor is None, pre-seed-eval or legacy tests):
      falls back to the prior T_MIN-based sub-zero gate + an=(acc-T_MIN)/
      (1-T_MIN), with HM. Keeps unit tests and pickled configs loading.
    """
    s_acc = float(avg_result.get("s_acc", 0.0))
    s_len = float(avg_result.get("s_len", 1.0) or 1.0)

    # Legacy fallback: no seed anchor yet, use old T_MIN gate + HM
    if cfg.seed_acc_anchor is None or cfg.seed_comp_anchor is None:
        if s_acc < cfg.T_MIN:
            return -1.0 + (s_acc - cfg.T_MIN) * 2.0
        denom = max(1.0 - cfg.T_MIN, 1e-6)
        an = max(s_acc - cfg.T_MIN, 0.0) / denom
        cn = _compression_norm_log(s_len, cfg)
        hm = _harmonic_mean(an, cn)
        j_core = hm
    else:
        seed_acc = cfg.seed_acc_anchor
        seed_comp = cfg.seed_comp_anchor

        # Hard reject: acc dropped beyond noise margin
        floor_acc = seed_acc - cfg.anchor_acc_margin
        if s_acc < floor_acc:
            return -1.0 + (s_acc - floor_acc) * 2.0
        # Hard reject: comp dropped beyond noise margin (or below 1x)
        floor_comp = max(1.0, seed_comp - cfg.anchor_comp_margin)
        if s_len < floor_comp:
            return -0.5 + (s_len - floor_comp) * 0.5

        # Dead-zone: within ±anchor_acc_noise of seed we call acc "flat" so a
        # genuine comp breakout with ~-0.005 noise-level acc jitter still
        # earns reward. Outside the dead-zone u_acc is signed — a real drop
        # couples into min() and the aggregate is gated off, so comp gain
        # cannot compensate a drop of similar (or larger) magnitude.
        span_acc = max(cfg.anchor_acc_span, 1e-6)
        d_acc = s_acc - seed_acc
        noise_acc = cfg.anchor_acc_noise
        if abs(d_acc) <= noise_acc:
            u_acc = 0.0
        elif d_acc > 0:
            u_acc = (d_acc - noise_acc) / span_acc
        else:
            u_acc = (d_acc + noise_acc) / span_acc

        # V11 3-zone (per-bank target_comp set) OR V10 log-scale symmetric.
        if cfg.target_comp is not None:
            # 3-zone piecewise — rewards the bank-specific target, tapers past
            # it, penalizes runaway overshoot. See _compression_util_3zone.
            u_comp = _compression_util_3zone(s_len, seed_comp, cfg)
        elif seed_comp > 1.0:
            # Legacy V10 log-scale symmetric around seed with dead-zone.
            top_comp = seed_comp + cfg.anchor_comp_span
            log_span = math.log(top_comp / seed_comp)
            noise_ratio = 1.0 + cfg.anchor_comp_noise / seed_comp
            s_safe = max(s_len, 1e-3)
            ratio = s_safe / seed_comp
            if (1.0 / noise_ratio) <= ratio <= noise_ratio:
                u_comp = 0.0
            elif ratio > noise_ratio:
                u_comp = math.log(ratio / noise_ratio) / log_span
            else:
                u_comp = math.log(ratio * noise_ratio) / log_span  # negative
        else:
            u_comp = 0.0

        # Max-min scalarization with Pareto-gated aggregate. The lambda·sum
        # bonus is ONLY applied when both axes are non-negative (weak Pareto
        # satisfied). If either axis drops below seed, only min() drives
        # j_core — so an acc drop of any size cannot be compensated by a
        # comp gain (user rule: "acc down, comp up" = not progress = not
        # rewarded, it's just wandering around the ceiling).
        j_core = min(u_acc, u_comp)
        if u_acc >= 0.0 and u_comp >= 0.0:
            j_core += cfg.maxmin_aggregate_weight * (u_acc + u_comp)

    delta = float(avg_result.get("delta_to_full", 0.0))
    s_acc_full = float(avg_result.get("s_acc_full", 0.0))
    if s_acc_full >= cfg.delta_penalty_min_anchor and delta < 0.0:
        delta_pen = cfg.delta_hinge_lambda * (-delta) ** 2
    else:
        delta_pen = 0.0

    halluc = float(avg_result.get("hallucination_score", 0.0))
    halluc_pen = cfg.halluc_weight * halluc

    # event_retention defaults to NEUTRAL 0.5, not 1.0. A 1.0 default would
    # silently grant every candidate the full event_weight·0.5 bonus when
    # event scoring is disabled or the extractor returns no events.
    evt = float(avg_result.get("event_retention", 0.5))
    evt_bonus = cfg.event_weight * max(0.0, evt - 0.5)

    return float(j_core + evt_bonus - delta_pen - halluc_pen)


def _fitness_summary(avg_result: dict[str, float], cfg: FitnessConfig) -> float:
    """V10.2 seed-anchored max-min recoverability-probe fitness (2026-04-19).

    Summary task (recoverability): comprehensive model decodes compressed text;
    rouge/bert score decoded-vs-source. Compression is measured by s_len, which
    shares the seed_comp_anchor with QA — anchor-based normalization keeps
    comp utility comparable across tasks.

    u_qual = max(0, (quality - T_summary) / (1 - T_summary))
    u_comp = seed-anchored log compression utility (clipped at 0)
    j_core = min(u_qual, u_comp) + λ · (u_qual + u_comp)

    Soft floor below T_summary is kept (recoverability scores are noisier than
    QA and a single-batch crash shouldn't permanently reject). Max-min replaces
    HM so single-axis dominance doesn't paper over the other axis going flat.
    """
    rouge = float(avg_result.get("s_acc", avg_result.get("normalized_acc", 0.0)) or 0.0)
    rouge = float(np.clip(rouge, 0.0, 1.0))
    bert_raw = float(np.clip(avg_result.get("bertscore_f1", 0.0), -1.0, 1.0))
    bert = bert_raw if bert_raw >= 0.0 else bert_raw * 0.1
    halluc = float(avg_result.get("entity_halluc_rate", 0.0))
    s_len = float(avg_result.get("s_len", 1.0) or 1.0)

    quality = cfg.gamma_rouge * rouge + cfg.delta_bert * bert
    quality = max(quality, -0.1)

    cn = _compression_norm_log(s_len, cfg)

    if quality < cfg.T_summary:
        return float((quality + 0.1 * cn) * 0.1)

    an_den = max(1.0 - cfg.T_summary, 1e-6)
    u_qual = (quality - cfg.T_summary) / an_den
    u_comp = cn
    j_core = min(u_qual, u_comp)
    if u_qual >= 0.0 and u_comp >= 0.0:
        j_core += cfg.maxmin_aggregate_weight * (u_qual + u_comp)

    evt = float(avg_result.get("event_retention", 0.5))
    evt_bonus = cfg.event_weight * max(0.0, evt - 0.5)

    halluc_pen = cfg.halluc_weight * halluc

    return float(j_core + evt_bonus - halluc_pen)


def _compute_fitness_single(avg_result: dict[str, float], cfg: FitnessConfig,
                            is_summary: bool = False) -> float:
    """Dispatch to per-task fitness."""
    if is_summary:
        return _fitness_summary(avg_result, cfg)
    return _fitness_qa(avg_result, cfg)


def compute_fitness(avg_result: dict[str, float], cfg: FitnessConfig) -> float:
    """Compute fitness with task-aware dispatch.

    For homogeneous batches (all QA or all summary), avg_result contains
    "_task_type" and we apply the appropriate per-task fitness directly.

    For mixed batches, avg_result has no "_task_type" but instead carries
    per-task sub-averages ("_qa_avg" and "_summary_avg") populated by
    average_results_by_task(). We compute fitness separately for each task
    group and combine by sample-count weight.

    Codex review #4: a missing task type is no longer silently treated as
    QA — the legacy fallback masked plumbing bugs. Raise loudly instead.
    """
    task_type = avg_result.get("_task_type")

    # V2.5 gate on compression ratio — the high_comp bank still prefers s_len
    # ≥ min_s_len, but a hard zero here was destroying mutation signal for
    # compute the task fitness normally, then scale by a soft ramp so
    # sub-threshold candidates survive with a docked score (still rankable)
    # instead of being identically zero and pruned en masse at the archive gate.
    _s_len_ramp = 1.0
    if cfg.min_s_len > 0.0:
        _s_len = float(avg_result.get("s_len", 1.0) or 1.0)
        if _s_len < cfg.min_s_len:
            _s_len_ramp = 0.3 * max(_s_len / cfg.min_s_len, 0.0)

    # Case 1: Homogeneous batch — task type is known
    if task_type is not None:
        return _s_len_ramp * _compute_fitness_single(avg_result, cfg, is_summary=(task_type == "summary"))

    # Case 2: Mixed batch with per-task sub-averages
    qa_avg = avg_result.get("_qa_avg")
    sum_avg = avg_result.get("_summary_avg")
    if qa_avg is not None and sum_avg is not None:
        f_qa = _compute_fitness_single(qa_avg, cfg, is_summary=False)
        f_sum = _compute_fitness_single(sum_avg, cfg, is_summary=True)
        # Both-must-pass with loosened floor: only zero the candidate when
        # EITHER axis collapses far below seed (default min_task_pass=-0.20 = a
        # score 20% below the seed-anchored zero). A child that dips slightly
        # on one axis while gaining on the other still earns a weighted-sum
        # score so the mutator gets gradient instead of a cliff.
        if f_qa < cfg.min_task_pass or f_sum < cfg.min_task_pass:
            return 0.0
        return _s_len_ramp * float(cfg.w_qa * f_qa + cfg.w_sum * f_sum)
    if qa_avg is not None:
        return _s_len_ramp * _compute_fitness_single(qa_avg, cfg, is_summary=False)
    if sum_avg is not None:
        return _s_len_ramp * _compute_fitness_single(sum_avg, cfg, is_summary=True)

    raise ValueError(
        "compute_fitness: avg_result missing both '_task_type' and per-task "
        "sub-averages ('_qa_avg' / '_summary_avg'). Task plumbing in the "
        "evaluation pipeline is broken — refusing to silently fall back to QA."
    )


# ---------------------------------------------------------------------------
# Cascade configuration with ADAPTIVE thresholds
# ---------------------------------------------------------------------------

@dataclass
class CascadeConfig:
    """Cascade evaluation with adaptive thresholds + dual-task splits.

    Sizes below are PER TASK (QA or summary) — actual samples per stage is
    2× (one half QA, one half summary). So stage2_sample_size=5 means
    5 QA + 5 summary = 10 receiver calls at S2.
    """

    stage1_min_ratio: float = 1.1
    stage1_max_ratio: float = 30.0     # align with hard constraint [1.1, 30]
    stage1_sample_size: int = 2        # per task: 2 QA + 2 summary

    stage2_sample_size: int = 5        # per task: 5 QA + 5 summary
    stage2_base_acc_threshold: float = 0.5
    stage2_base_event_threshold: float = 0.3

    stage3_sample_size: int = 15       # per task: 15 QA + 15 summary
    stage4_sample_size: int = 30       # per task: 30 QA + 30 summary

    # When > 1, the S3 extras pool is multiplied by this factor so the final
    # aggregated avg is computed over (stage3_sample_size × s3_num_seeds) fresh
    # samples (on top of the shared S2 survivors). Effective n goes from 45 to
    # 45 + 15·(K-1); std reduction is √((S2_n + K·extras_n) / (S2_n + extras_n)).
    # Only the extras block multiplies — S2 is reused unchanged, so per-candidate
    # cost scales by roughly 1 + 0.5·(K-1) for S2-passers.
    # K=2 is the v4 default (cheap ~10% global cost bump, std down ~15%).
    # v3 pilot otherwise reproduces v2 behavior end-to-end.
    s3_num_seeds: int = 1

    # --- S4 dynamic threshold (replaces static stage4_threshold=0.90) ---
    # S4 triggers only when stage-3 acc exceeds max(rolling_pop_best × pct, floor).
    # This makes S4 self-adapting: early (pop_best low) → easy trigger;
    # late (pop_best high) → only genuine improvements trigger.
    stage4_rel_pct: float = 0.98       # at least 98% of rolling pop best
    stage4_abs_floor: float = 0.40     # absolute minimum (bootstrap phase)
    stage4_rolling_window: int = 20    # use best acc over last N iterations

    # Adaptive parameters
    adaptive: bool = True
    warmup_fraction: float = 0.15   # first 15% of iterations: relaxed thresholds
    tighten_factor: float = 0.3     # how much thresholds tighten (added to base)

    # When ``baseline_per_sample`` is populated (preflight has measured
    # uncompressed direct+recon accuracy per sample), S2/S3/S4 gates compute
    # their threshold as:
    #     threshold = mean(baseline_per_sample[sid] for sid in samples_at_stage)
    #                 / target_ratio
    # S2 multiplies by ``stage2_threshold_multiplier`` (default 0.7) to allow
    # noisy 5-sample estimates through. S3 uses the bare value. S4's abs_floor
    # becomes the S3-derived dynamic value (passed as parameter to stage4_gate).
    # If the dict is empty, falls back to the legacy static thresholds above.
    baseline_per_sample: dict = field(default_factory=dict)
    target_ratio: float = 1.0           # set from --target-ratio CLI arg
    stage2_threshold_multiplier: float = 0.7

    def dynamic_threshold(self, sample_ids: list[str]) -> Optional[float]:
        """Compute baseline-relative threshold for the given sample subset.

        Returns ``baseline_avg / target_ratio`` where ``baseline_avg`` is the
        mean of ``baseline_per_sample[sid]`` over the supplied ids. Returns
        ``None`` if ``baseline_per_sample`` is empty or no sample_id matches
        (caller should fall back to the static stage thresholds).

        Prints a one-line warning when only a subset of sample_ids match the
        dict (silent partial-coverage is dangerous: if the sample pool drifts
        from the preflight pool the threshold quietly mixes signal with noise).
        """
        if not self.baseline_per_sample:
            return None
        vals = [self.baseline_per_sample[sid] for sid in sample_ids
                if sid in self.baseline_per_sample]
        if not vals:
            return None
        if len(vals) < len(sample_ids):
            missing = len(sample_ids) - len(vals)
            print(f"  [cascade.dyn_threshold] WARNING: "
                  f"{missing}/{len(sample_ids)} samples missing from "
                  f"baseline dict; using subset of {len(vals)}",
                  flush=True)
        baseline_avg = sum(vals) / len(vals)
        return baseline_avg / max(self.target_ratio, 1.0)

    def stage4_gate(self, rolling_pop_best_acc: float,
                    abs_floor: Optional[float] = None) -> float:
        """Return the accuracy threshold a stage-3 result must clear to trigger S4.

        2026-05-15: ``abs_floor`` may be passed explicitly (e.g., the dynamic
        S3 threshold) to override the static ``stage4_abs_floor`` field.
        """
        floor = abs_floor if abs_floor is not None else self.stage4_abs_floor
        return max(rolling_pop_best_acc * self.stage4_rel_pct, floor)

    def get_stage2_thresholds(
        self, iteration: int, total_iterations: int,
        population_best_acc: float = 0.0,
    ) -> tuple[float, float]:
        """Return (acc_threshold, event_threshold) adapted to evolution progress.

        Early: thresholds are lower (let more candidates through).
        Late: thresholds rise toward base + tighten_factor, guided by population quality.
        """
        if not self.adaptive or total_iterations <= 1:
            return self.stage2_base_acc_threshold, self.stage2_base_event_threshold

        progress = iteration / (total_iterations - 1)

        if progress < self.warmup_fraction:
            # Warmup: use 60% of base threshold
            scale = 0.6
        else:
            # Ramp from base toward (base + tighten_factor), also considering pop quality.
            # codex #17: cap the per-iteration tighten contribution at half of
            # tighten_factor so a sudden jump in population_best_acc cannot
            # immediately slam the gate shut on the next generation. Combined
            # with the rolling-median input from db.population_best_acc(), this
            # gives a smooth, lag-aware adaptive threshold.
            ramp = (progress - self.warmup_fraction) / (1.0 - self.warmup_fraction)
            pop_bonus = min(population_best_acc * 0.1, self.tighten_factor * 0.5)
            scale = 1.0 + ramp * pop_bonus / max(self.stage2_base_acc_threshold, 0.01)

        acc_th = self.stage2_base_acc_threshold * scale
        evt_th = self.stage2_base_event_threshold * scale

        # Clamp to reasonable range. The acc lower bound is intentionally
        # 0.35 (not 0.2): below that, candidates with near-noise fidelity
        # were slipping into the archive in real_experiment1 and polluting
        # the parent pool.
        acc_th = float(np.clip(acc_th, 0.35, 0.85))
        evt_th = float(np.clip(evt_th, 0.20, 0.7))

        return acc_th, evt_th


# ---------------------------------------------------------------------------
# Structure extraction types
# ---------------------------------------------------------------------------

@dataclass
class ExtractedStructure:
    entities: list = field(default_factory=list)
    numerics: list = field(default_factory=list)
    relations: list = field(default_factory=list)
    temporals: list = field(default_factory=list)
    key_phrases: list = field(default_factory=list)

    def total_elements(self) -> int:
        return (len(self.entities) + len(self.numerics) + len(self.relations)
                + len(self.temporals) + len(self.key_phrases))

    def all_surface_forms(self) -> list[str]:
        forms: list[str] = []
        for text, _ in self.entities:
            forms.append(text)
        for text, _ in self.numerics:
            forms.append(text)
        for verb, subj, obj in self.relations:
            forms.extend([verb, subj, obj])
        for text, _ in self.temporals:
            forms.append(text)
        for text in self.key_phrases:
            forms.append(text)
        return [f for f in forms if f]


@dataclass
class RetentionWeights:
    w_entity: float = 0.30
    w_numeric: float = 0.25
    w_relation: float = 0.25
    w_temporal: float = 0.10
    w_keyphrase: float = 0.10


@dataclass
class CompositeWeights:
    w_accuracy: float = 0.35
    w_logprob: float = 0.20
    w_event: float = 0.25
    w_judge: float = 0.20


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def safe_token_len(text: str) -> int:
    return max(len(text.split()), 1)
