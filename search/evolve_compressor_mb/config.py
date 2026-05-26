"""Global configuration for the evolution framework."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from evolve_compressor_mb.data_types import BankFitnessOverrides


@dataclass
class TaskConfig:
    """Per-task evaluation overrides.

    Allows QA and summary (and other task types) to have different evaluation
    settings without changing global Config values.

    Suggested defaults:
      qa:      TaskConfig()  — global defaults are already tuned for EXACT_MATCH
      summary: TaskConfig(
                   enable_llm_judge=True,
                   min_reliable_anchor=0.25,  # ROUGE-L 0.25 is a reasonable floor
               )
    """
    # Enable LLM-as-judge for this task type (stacks on top of global enable_llm_judge)
    enable_llm_judge: bool = False
    # Minimum full-text baseline score to consider the anchor reliable.
    # Below this, normalized_acc falls back to raw s_acc to avoid noise amplification.
    # Lower for QA (EXACT_MATCH can yield 0.25 by chance); higher for summary (ROUGE-L).
    min_reliable_anchor: float = 0.15
    # Minimum full-text score to consider the baseline "correct" for failure-case
    # collection (reflection-based mutation). Below this, the sample is too noisy
    # to learn from. Default 0.5 suits EXACT_MATCH (QA); set lower for ROUGE-L.
    # None = use default (0.5).
    min_full_correct: Optional[float] = None
    # Override cascade Stage 2/3 acc gate for this task type.
    # None = use CascadeConfig.stage2_base_acc_threshold (adaptive).
    # Useful for summary (ROUGE-L normalized_acc naturally noisier in early evolution).
    cascade_acc_threshold: Optional[float] = None
    # Override cascade Stage 2/3 event retention gate for this task type.
    # None = use CascadeConfig.stage2_base_event_threshold (adaptive).
    cascade_event_threshold: Optional[float] = None

    def __post_init__(self):
        errors = []
        if not (0.0 <= self.min_reliable_anchor <= 1.0):
            errors.append(
                f"min_reliable_anchor must be in [0, 1], got {self.min_reliable_anchor}"
            )
        if self.min_full_correct is not None and not (0.0 <= self.min_full_correct <= 1.0):
            errors.append(
                f"min_full_correct must be in [0, 1], got {self.min_full_correct}"
            )
        if errors:
            raise ValueError("Invalid TaskConfig: " + "; ".join(errors))


@dataclass
class Config:
    """Central configuration object — replaces scattered global variables."""

    # --- Experiment switches ---
    use_real_llm: bool = False
    use_real_mutator: bool = False
    enable_proxy_stage: bool = True
    enable_full_stage: bool = False

    # --- Model names ---
    proxy_model: str = "proxy"
    full_model: str = "full"

    # --- Ensembled mutation models (3-tier) ---
    # Three tiers with temperature-driven selection:
    #   Early (high temp): weak dominates → cheap broad exploration
    #   Mid:               medium dominates → balanced cost/quality
    #   Late (low temp):   strong dominates → deep refinement
    strong_mutator: str = "strong"    # e.g., claude-opus-4-6
    medium_mutator: str = "medium"    # e.g., gpt-5.4
    weak_mutator: str = "weak"        # e.g., gpt-5.4-mini
    # Temperature boundaries for 3-tier selection
    ensemble_temp_high: float = 0.65   # above → weak-dominated phase
    ensemble_temp_low: float = 0.35    # below → strong-dominated phase
    # Selection probabilities per phase: (P_weak, P_medium, P_strong)
    # codex #9: lower weak in high-temp (0.6→0.35) so even early exploration
    # gets a meaningful share of medium/strong refinements; the weak model's
    # broken diffs were dominating early generations and starving the islands.
    # produces mostly "ok" near-copies that never admit — lowering its share
    # further at high temp so the early exploration budget buys meaningful
    # edits from medium (gpt-5.4) and strong (opus) instead of padding.
    ensemble_probs_high_temp: List[float] = field(default_factory=lambda: [0.10, 0.55, 0.35])
    ensemble_probs_mid_temp: List[float] = field(default_factory=lambda: [0.15, 0.55, 0.3])
    ensemble_probs_low_temp: List[float] = field(default_factory=lambda: [0.05, 0.25, 0.7])

    # --- Compression guardrails ---
    # Adaptive: compressed output must be >= min_compression_frac of original length.
    # For short inputs (< min_words_for_check words), the check is skipped entirely.
    min_compression_frac: float = 0.02   # at least 2% of original word count
    min_words_for_check: int = 10        # skip length check if original < 10 words
    fallback_words: int = 50
    max_compress_runtime_sec: int = 3

    # --- Evolution ---
    n_iterations: int = 50
    proxy_batch_size: int = 8
    full_batch_size: int = 32
    random_seed: int = 42

    # --- Multi-evaluation for noise reduction ---
    eval_repeats: int = 10  # evaluate each candidate N times, average results

    # --- Multi-island ---
    n_islands: int = 3
    migration_interval: int = 10  # migrate every N iterations (ceiling)
    migration_stall_trigger: int = 3  # fire early when a bank stalls this long
    migration_cooldown: int = 2  # min iters between two migration rounds
    migration_size: int = 1       # number of programs to migrate per event

    # --- Island admission policy ---
    # Static fitness floor — used as both (a) the absolute minimum any program
    # must clear to enter ANY island archive, and (b) the floor returned during
    # the bootstrap phase before the population is large enough for a
    # meaningful quantile. Set to None or <=0 to disable.
    # roughly [0.3, 1.2] (harmonic mean of normalized acc and compression plus
    # small bonuses). The legacy 0.85 floor was calibrated for the Plan-Y
    # weighted-sum fitness.
    # puts seed at j_core≈0 (not 0.35 as under HM). Weak Pareto improvements
    # like u=(0, 0.5) land at j_core=0.125; floor=0.20 would reject them.
    # 0.05 preserves a tiny positive-only floor during bootstrap; dynamic
    # p10 takes over at ≥10 admissions.
    admission_fitness_floor: Optional[float] = 0.05
    # Dynamic floor: once the union archive holds at least
    # admission_floor_min_population programs, the effective admission floor
    # becomes max(admission_fitness_floor, p_quantile(archive_fitnesses)),
    # where the quantile is admission_floor_quantile. This makes the gate
    # population-aware: early iterations use the static floor (so weak-tier
    # exploration can seed the archive), late iterations tighten as the
    # population matures.
    admission_floor_dynamic: bool = True
    admission_floor_quantile: float = 0.10  # p10 of live archive fitnesses
    admission_floor_min_population: int = 10
    # Relative floor: when admitting into an EMPTY cell, the candidate must
    # also beat the island's current fitness quantile (0..1). 0.25 = must beat
    # the island's bottom 25%. Set to 0 to disable.
    admission_relative_quantile: float = 0.25

    # --- Island isolation / stall-triggered cross-island ---
    # When True, sample() draws inspirations from the LOCAL island only,
    # so islands evolve independently. The exception is "stalled" islands
    # (see below), which temporarily pull from other islands as a rescue.
    island_local_sampling: bool = True
    # An island is "stalled" when BOTH counters reach this many iterations:
    #   iters_since_last_admission and iters_since_last_best_improvement.
    # When stalled, the island's next sample() pulls top inspirations from
    # the union of OTHER islands' top-10% fitness programs. Counters reset
    # the moment a new admission is recorded for that island.
    island_stall_window: int = 10
    # Fraction of other islands' archive used as the cross-island rescue pool.
    cross_island_top_fraction: float = 0.10

    # --- Hall-of-Fame ---
    # Independent elite list updated on every successful admission. Persists
    # historical peaks even when MAP-Elites cell competition would evict them.
    # Restored as protected (non-evictable) seeds on resume.
    hall_of_fame_size: int = 10

    # --- Parent-aware mutation intensity (codex #8 / bug-5 follow-up) ---
    # Quantile of the live archive above which a parent is considered
    # "precious" and gets refined conservatively (strong/medium model + low
    # temperature) instead of the temperature-driven default. 0.5 = top half.
    # This is intentionally DECOUPLED from admission_fitness_floor: with mixed
    # QA/summary tasks the absolute floor was either never crossed or crossed
    # by everyone, making the precious-parent path mostly inert.
    precious_parent_quantile: float = 0.5

    # --- Mutation temperature (adaptive) ---
    mutation_temp_start: float = 1.0   # high = bold mutations early
    mutation_temp_end: float = 0.2     # low = fine-tuning later
    mutation_temp_schedule: str = "linear"  # "linear" | "cosine" | "step"

    # --- Async / parallelism ---
    max_concurrent_evals: int = 8   # max parallel evaluate() calls
    max_concurrent_mutations: int = 4  # max parallel mutation workers

    # --- Scoring switches ---
    enable_logprob_scoring: bool = True
    enable_event_scoring: bool = True
    enable_llm_judge: bool = False
    enable_composite: bool = True
    min_reliable_anchor: float = 0.15  # full-text baseline below this → use raw accuracy

    # --- Comprehension-based evaluation (new 3-layer architecture) ---
    # Layer 1: Task accuracy (always on)
    # Layer 2: LLM comprehension → spaCy analysis (replaces direct spaCy on compressed)
    # Layer 3: Confidence via log-prob (controlled by enable_logprob_scoring)
    enable_comprehension_eval: bool = True  # Layer 2: LLM decode → spaCy
    comprehension_model: str = "proxy"      # which model does the comprehension decode
    enable_embedding_similarity: bool = True  # Layer 2 supplement: embedding cosine sim
    enable_dual_comprehension: bool = True    # Use 2 different decode prompts, take min

    # --- Hallucination / Omission detection ---
    enable_hallucination_detection: bool = True  # Detect fabricated info in decoded output

    # --- Summary-task fidelity metrics (computed in evaluate_async for task=='summary') ---
    # BERTScore F1 of decoded vs gold summary. Requires `bert_score` package.
    # False, `_fitness_summary` silently falls back to 0.0 for every candidate,
    # making quality = 0.4·rouge and T_summary=0.30 unreachable. Callers that
    # need to skip BERTScore (e.g. CPU-only ablations) must flip this off
    # explicitly rather than relying on the default.
    enable_bertscore: bool = True
    # Entity hallucination rate via spaCy NER (compression_helpers.entities()).
    # Nearly free since spaCy docs are precomputed for originals.
    enable_entity_halluc: bool = True

    # --- Per-iteration re-sampling (dual-task pool) ---
    # Each iteration the engine draws a fresh 30-QA + 30-summary pool from the
    # global train set and passes it to cascade_evaluate_async. The cascade
    # then subsets this pool per stage via stratified sampling.
    # 200-QA / 150-sum train pool, a 60/60 slice re-exposed the same cases
    # every iter and the evolved compressors learned train-set quirks instead
    # of generalising. 15/15 rotates faster, noisier per-iter signal, but the
    # shadow benchmark (fixed 80 QA + 30 summary) remains the stable judge
    # and is what HoF / best-pick filter against.
    # val overfit (1 pass / 4 warn / 5 fail) — per-iter slice was so thin
    # (7.5% / 10% of train pool) that LLM mutation could memorise small set.
    # Bumped to 12.5% / 13.3% coverage per iter without expanding train pool
    # (preserves wall-time budget). Pairs with 24-seed pipeline expansion +
    # n_islands 3→12 to attack overfit from both data + structural sides.
    # fitness is sensitive to single-sample failures; 40-sample slice (10% of
    # pool) cuts per-iter σ ≈ 20% vs 25 (1/√n) and pushes pool coverage to
    # 95.7% across 30 iters. Cost ~1.6× per iter vs 25. Pairs with
    # `--max-samples 400` in run_pilot_v2.sh / run_continue_local.sh.
    per_iter_qa_samples: int = 40
    per_iter_sum_samples: int = 20
    # anchored QA (bucket_2of3). This concentrates training on samples where
    # losing a bit of information would flip the receiver's answer, which is
    # more informative than re-training on easy (3of3) QA every iteration.
    # Set to an empty set/None to disable (graceful: falls back to uniform).
    qa_near_boundary_ids: set = field(default_factory=set)
    # 3of3 bucket regressed (-0.154) while 1of3/0of3 gained — near-boundary
    # priority sampling was implicitly trading easy-case accuracy for hard-case
    # gains. Admission gate (below) replaces it as the generalisation safety
    # net. Flip back to 0.5 only if a future ablation shows regressions come
    # from sampling variance rather than objective misalignment.
    qa_near_boundary_fraction: float = 0.0

    # --- Train/validation split ---
    validation_fraction: float = 0.2  # fraction of samples held out for overfitting check
    validation_interval: int = 10     # validate every N iterations

    # --- Early stopping ---
    early_stopping_patience: int = 0   # 0 = disabled; N > 0 = stop if no improvement for N iterations
    early_stopping_min_delta: float = 0.001  # minimum fitness improvement to count as "improvement"

    # --- Multi-receiver evaluation ---
    # Enable to evaluate each candidate on multiple receiver models simultaneously.
    # The fitness is aggregated across all receivers, making evolved compressors
    # more universally effective (not overfitted to a single model's quirks).
    enable_multi_receiver: bool = False
    # List of receiver model names. Empty list → falls back to [proxy_model].
    # Example: ["gpt-4o-mini", "gpt-3.5-turbo", "claude-haiku"]
    receiver_models: List[str] = field(default_factory=list)
    # Per-model weights for aggregation. None → uniform weights.
    # If provided, must match len(receiver_models), all non-negative, sum > 0.
    receiver_weights: Optional[List[float]] = None
    # Aggregation strategy: "mean" (weighted average) | "min" (worst-case)
    multi_receiver_aggregation: str = "mean"
    # When True (default), comprehension_model and judge stay fixed at the original
    # config value regardless of which receiver is being evaluated. Only proxy_model
    # is swapped per receiver. This decouples "which model answers the task" from
    # "which model decodes compressed text for retention scoring / judging", giving a
    # consistent comprehension and judge signal across all receivers.
    # Set to False if you want each receiver to also act as its own comprehension
    # decoder and judge (useful for ablation studies).
    multi_receiver_shared_decoder: bool = True

    # When True, each sample is evaluated via two paths:
    #   1. direct: receiver answers from compressed text
    #   2. reconstruct: comprehension_model expands compressed text → receiver answers
    # Fitness = min(direct_qa_acc, reconstruct_qa_acc); both must pass per-path floors.
    # Summary samples are assumed dropped (QA-only mode). BERTScore / ROUGE / retention
    # still computed but only as diagnostic metrics, not fitness.
    enable_dual_path: bool = False
    reconstruct_temperature: float = 0.0
    # Hard floors — a candidate with acc below these gets combined_score=0.
    # Set by run.py preflight based on baseline measurements.
    direct_qa_floor: float = 0.0
    reconstruct_qa_floor: float = 0.0
    # Model used for LLM judge scoring (score_llm_judge). None → falls back to
    # proxy_model. Explicitly set this (e.g. to a stronger model) when
    # enable_llm_judge=True so the judge stays consistent in multi-receiver runs.
    judge_model: Optional[str] = None

    # --- Per-task evaluation overrides ---
    # Map from task name (e.g. "qa", "summary") to TaskConfig.
    # Missing entries fall back to global Config settings.
    # Example:
    #   task_configs={
    #       "summary": TaskConfig(enable_llm_judge=True,
    #                             min_reliable_anchor=0.25),
    #   }
    task_configs: dict = field(default_factory=dict)

    # --- Evolution feedback (meta-level critic) ---
    # Strong model periodically analyzes evolution trajectory and produces
    # strategic guidance injected into future mutation prompts.
    # 0 = disabled; recommended: 10-20 (triggers every N iterations).
    feedback_interval: int = 10
    # Model key used by EvolutionFeedback.update() to critique the trajectory.
    # Empty string ("") falls back to strong_mutator for backward compat.
    # reasoning about bottleneck diagnosis and novel strategy proposal.
    feedback_model: str = ""
    # Adaptive strategy hints from archive analysis (zero-cost, pattern matching)
    enable_adaptive_hints: bool = True
    # feedback cycle when the best fitness has been stuck for N consecutive
    # iterations (no improvement above feedback_plateau_min_delta). This
    # catches stalls between the regular cadence. A cooldown prevents
    # back-to-back plateau fires from burning the feedback budget.
    feedback_plateau_patience: int = 4      # stuck-iter count that triggers
    feedback_plateau_min_delta: float = 0.005  # improvement threshold
    feedback_cooldown: int = 3              # min iters between any two fires
    # When the plateau trigger fires, the next mutation prompt for every
    # worker in that iteration receives plateau_hint=True, pushing the
    # mutator toward cross-sentence / proposition-level compression.
    enable_plateau_mutation_hint: bool = True

    # --- Checkpoint ---
    checkpoint_interval: int = 10  # save every N iterations
    save_dir: Optional[str] = None

    # External evaluation that answers: "does compression actually help /
    # hurt real QA?" It runs the current global best compressor on ALL QA
    # samples (including 1of3 and 0of3 buckets) and reports delta vs full
    # text — bucket-wise, not aggregated into fitness. 0 disables.
    unfiltered_eval_interval: int = 10        # run every N iters; 0=off
    unfiltered_eval_sample_cap: int = 200     # cap per run (cost guard)
    # Path to the full-text baseline cache (baseline_checkpoint.json). When
    # set, the full-text QA accuracy is read from the cache instead of being
    # recomputed, halving the per-run cost.
    baseline_cache_path: Optional[str] = None
    # Per-sample manifest (qa_eval_manifest.json): used to bucket samples
    # for the utility evaluator. When None, every QA sample is treated as
    # one anonymous bucket.
    qa_eval_manifest_path: Optional[str] = None

    # After a candidate passes cascade S4, run an unfiltered-QA sanity check
    # before admitting it to the archive. The gate uses the same infrastructure
    # as the periodic UtilityEval (manifest + baseline cache) but on a smaller
    # fixed subset, picked deterministically so every candidate is compared on
    # identical QA. Any candidate whose overall compressed-vs-full Δ falls
    # below admission_gate_delta_threshold is rejected (status=
    # "rejected_utility_gate"). Lenient threshold by default so micro-noise
    # isn't treated as regression. Requires the UtilityEval pool + cache —
    # degrades gracefully to no-op when they are unavailable.
    # an external-distribution QA subset that overlaps the shadow manifest,
    # which collapses the search/benchmark split the V2 architecture is
    # supposed to maintain. Keep available as an opt-in for V1.5-style runs.
    admission_gate_enabled: bool = False
    admission_gate_delta_threshold: float = -0.02
    admission_gate_sample_cap: int = 60

    # Layered architecture: fitness drives search; shadow eval measures
    # generalization on a FIXED manifest and populates `benchmark_status`.
    # Shadow never feeds search; it only gates HoF/best-pick and drives the
    # controller mode / operator phase decisions.
    shadow_eval_interval: int = 5              # run every N iters; 0=off
    shadow_qa_per_bucket: int = 20             # 4 bucket x N = shadow QA pool
    shadow_summary_n: int = 30                 # summary samples held out of train
    shadow_pass_threshold: float = -0.05       # status=pass if delta >= this
    shadow_warn_threshold: float = -0.10       # warn if delta in [warn, pass)
    # classify_benchmark_status returns worst-of {overall_delta guard,
    # 3of3 guard, absolute acc floor}. Previously only overall_delta was
    # checked, so a candidate with overall=-0.04 (pass) but 3of3=-0.20
    # (catastrophic on hard QA) slipped through unflagged, and a candidate
    # where baseline itself is 0.60 and compressed 0.55 earned pass despite
    # recommendation — keep train search seed-relative, tighten shadow to
    # be the absolute safety line.
    shadow_3of3_warn_threshold: float = -0.08   # hard-QA regression warn line
    shadow_3of3_fail_threshold: float = -0.15   # hard-QA regression fail line
    shadow_absolute_acc_floor: float = 0.60     # compressed_acc below this → fail
    # Also fire shadow whenever ANY admitted candidate scores > seed_fit +
    # this threshold, not only on a new db.best_program. Catches strong
    # mutants that land in a non-best bank (e.g. high_comp) where cross-bank
    # best-pick may miss them.
    shadow_strong_admit_threshold: float = 0.05
    # RNG offset so shadow manifest sampling is independent from admission gate
    shadow_seed_offset: int = 201

    # Shadow-driven discrete switch across {SAFE_QA, BALANCED, BOLD_COMP}.
    # Each mode hot-reloads a preset FitnessConfig. Decisions evaluated every
    # N iter, never faster.
    controller_decision_interval: int = 5
    initial_controller_mode: str = "BALANCED"
    # a time-varying objective — candidates scored under one mode become
    # incomparable to those scored under the next mode, and the archive's
    # Pareto front becomes incoherent across mode switches. Every previous
    # pilot that tried this either thrashed modes or had its HoF corrupted by
    # cross-mode comparisons. Leave OFF for V2.5 pilots; only flip on after
    # adding (a) per-mode archive partitioning and (b) re-scoring of the
    # archive whenever the mode changes.
    controller_mode_switching_enabled: bool = False
    # When disabled, failure_localizer still writes to
    # failure_localization.jsonl (observational) but does NOT feed diagnostics
    # the localizer picks a fixed-seed sample batch from the shadow manifest —
    # not the samples that actually regressed this iter — and judges with a
    # single proxy_model rather than the real multi-receiver benchmark, so
    # injecting it into the mutator amounts to feeding QA-only proxy noise
    # back into the search. Keep jsonl persistence so diagnostics stay
    # auditable when the user wants to inspect them offline.
    failure_summary_inject_to_mutator: bool = False

    # When enabled, ProgramDatabase.add() re-scores each candidate under the
    # FitnessConfig of the bank it routes to, replacing program.fitness (and
    # preserving the engine's raw value as program.raw_fitness). This is the
    # fix for the V2 bug where all three banks shared one FitnessConfig, so
    # mutator had no incentive to produce high-compression candidates.
    # sharing one FitnessConfig leaves the mutator with no incentive to
    # produce high-compression candidates — flipped after the V2 pilot
    # stalled at seed fitness for 17+ iters.
    # candidates monotonically across 1–30x (log scale + joint_bonus term),
    # so per-bank score-rewriting is no longer the missing incentive. Keeping
    # it on would overlay two incentive systems — the V10 single score and
    # three bank-specific variants — and reintroduce cross-bank incomparability
    # exactly where the multi-bank archive wants uniform ordering. Disabled
    # until the HM formulation is ablated; re-enable only after updating
    # BankFitnessOverrides to speak in V10 anchors (T_MIN / compression_ref).
    # target_comp=1.5/2.25/3.0 per bank, driving the 3-zone compute_fitness
    # piecewise. Per-bank scoring is the ONLY way to get 3 distinct Pareto
    # targets from one archive — otherwise every bank chases the same optimum.
    per_bank_fitness_enabled: bool = True
    # Bank-specific FitnessConfig presets (see data_types.BankFitnessOverrides
    # for the defaults — strict qa_safe, current-engine balanced, and a
    # high_comp variant that requires s_len ≥ 1.8 via min_s_len).
    bank_fitness_overrides: BankFitnessOverrides = field(
        default_factory=BankFitnessOverrides
    )

    def __post_init__(self):
        """Validate configuration values to catch misconfigurations early."""
        errors = []
        if self.n_iterations < 1:
            errors.append(f"n_iterations must be >= 1, got {self.n_iterations}")
        if self.n_islands < 1:
            errors.append(f"n_islands must be >= 1, got {self.n_islands}")
        if self.eval_repeats < 1:
            errors.append(f"eval_repeats must be >= 1, got {self.eval_repeats}")
        if self.max_concurrent_evals < 1:
            errors.append(f"max_concurrent_evals must be >= 1, got {self.max_concurrent_evals}")
        if self.max_concurrent_mutations < 1:
            errors.append(f"max_concurrent_mutations must be >= 1, got {self.max_concurrent_mutations}")
        if self.max_compress_runtime_sec < 1:
            errors.append(f"max_compress_runtime_sec must be >= 1, got {self.max_compress_runtime_sec}")
        if self.mutation_temp_start < 0:
            errors.append(f"mutation_temp_start must be >= 0, got {self.mutation_temp_start}")
        if self.mutation_temp_end < 0:
            errors.append(f"mutation_temp_end must be >= 0, got {self.mutation_temp_end}")
        if self.migration_interval < 1:
            errors.append(f"migration_interval must be >= 1, got {self.migration_interval}")
        if self.migration_stall_trigger < 0:
            errors.append(
                f"migration_stall_trigger must be >= 0 (0 disables), "
                f"got {self.migration_stall_trigger}"
            )
        if self.migration_cooldown < 0:
            errors.append(
                f"migration_cooldown must be >= 0, got {self.migration_cooldown}"
            )
        if self.admission_fitness_floor is not None and self.admission_fitness_floor < 0:
            errors.append(
                f"admission_fitness_floor must be >= 0 or None, got {self.admission_fitness_floor}"
            )
        if not (0.0 <= self.admission_relative_quantile < 1.0):
            errors.append(
                f"admission_relative_quantile must be in [0, 1), got {self.admission_relative_quantile}"
            )
        if not (0.0 <= self.admission_floor_quantile < 1.0):
            errors.append(
                f"admission_floor_quantile must be in [0, 1), got {self.admission_floor_quantile}"
            )
        if self.admission_floor_min_population < 1:
            errors.append(
                f"admission_floor_min_population must be >= 1, got {self.admission_floor_min_population}"
            )
        if self.island_stall_window < 1:
            errors.append(f"island_stall_window must be >= 1, got {self.island_stall_window}")
        if not (0.0 < self.cross_island_top_fraction <= 1.0):
            errors.append(
                f"cross_island_top_fraction must be in (0, 1], got {self.cross_island_top_fraction}"
            )
        if self.hall_of_fame_size < 1:
            errors.append(f"hall_of_fame_size must be >= 1, got {self.hall_of_fame_size}")
        if not (0.0 <= self.precious_parent_quantile < 1.0):
            errors.append(
                f"precious_parent_quantile must be in [0, 1), got {self.precious_parent_quantile}"
            )
        if self.checkpoint_interval < 1:
            errors.append(f"checkpoint_interval must be >= 1, got {self.checkpoint_interval}")
        if self.admission_gate_sample_cap < 1:
            errors.append(
                f"admission_gate_sample_cap must be >= 1, got {self.admission_gate_sample_cap}"
            )
        if not (0.0 < self.min_compression_frac < 1.0):
            errors.append(f"min_compression_frac must be in (0, 1), got {self.min_compression_frac}")
        if not (0.0 <= self.min_reliable_anchor <= 1.0):
            errors.append(
                f"min_reliable_anchor must be in [0, 1], got {self.min_reliable_anchor}"
            )
        if self.multi_receiver_aggregation not in ("mean", "min"):
            errors.append(
                f"multi_receiver_aggregation must be 'mean' or 'min', "
                f"got '{self.multi_receiver_aggregation}'"
            )
        if self.receiver_weights is not None:
            if self.receiver_models and len(self.receiver_weights) != len(self.receiver_models):
                errors.append(
                    f"receiver_weights length ({len(self.receiver_weights)}) must match "
                    f"receiver_models length ({len(self.receiver_models)})"
                )
            if any(w < 0 for w in self.receiver_weights):
                errors.append("receiver_weights must all be non-negative")
            if sum(self.receiver_weights) <= 0:
                errors.append("receiver_weights must sum to a positive value")
        # Ensemble temperature boundaries
        if self.ensemble_temp_low >= self.ensemble_temp_high:
            errors.append(
                f"ensemble_temp_low ({self.ensemble_temp_low}) must be < "
                f"ensemble_temp_high ({self.ensemble_temp_high})"
            )
        # Ensemble probability vectors
        for name, probs in [
            ("ensemble_probs_high_temp", self.ensemble_probs_high_temp),
            ("ensemble_probs_mid_temp", self.ensemble_probs_mid_temp),
            ("ensemble_probs_low_temp", self.ensemble_probs_low_temp),
        ]:
            if len(probs) != 3:
                errors.append(f"{name} must have exactly 3 elements (weak, medium, strong), got {len(probs)}")
            elif any(p < 0 for p in probs):
                errors.append(f"{name} must all be non-negative, got {probs}")
            elif abs(sum(probs) - 1.0) > 0.01:
                errors.append(f"{name} must sum to ~1.0, got {sum(probs):.3f}")
        for task_name, raw_cfg in self.task_configs.items():
            try:
                if isinstance(raw_cfg, TaskConfig):
                    raw_cfg.__post_init__()
                else:
                    TaskConfig(**raw_cfg)
            except Exception as exc:
                errors.append(f"task_configs[{task_name!r}] invalid: {exc}")
        if errors:
            raise ValueError("Invalid Config:\n  " + "\n  ".join(errors))

    def get_mutation_temperature(self, iteration: int, total_iterations: Optional[int] = None) -> float:
        """Compute adaptive mutation temperature.

        Args:
            iteration: current iteration number (0-based, cumulative across resumes)
            total_iterations: override for total iterations. When resuming from
                iteration 50 with n_iterations=200, pass 200 here so that
                progress = 50/199 ≈ 25% (not 50/49 = 100%).
        """
        total = total_iterations if total_iterations is not None else self.n_iterations
        if total <= 1:
            return self.mutation_temp_start
        progress = min(iteration / (total - 1), 1.0)  # clamp to [0, 1]

        if self.mutation_temp_schedule == "cosine":
            import math
            temp = self.mutation_temp_end + 0.5 * (
                self.mutation_temp_start - self.mutation_temp_end
            ) * (1 + math.cos(math.pi * progress))
        elif self.mutation_temp_schedule == "step":
            if progress < 0.33:
                temp = self.mutation_temp_start
            elif progress < 0.66:
                temp = (self.mutation_temp_start + self.mutation_temp_end) / 2
            else:
                temp = self.mutation_temp_end
        else:
            # linear decay (default)
            temp = self.mutation_temp_start + progress * (
                self.mutation_temp_end - self.mutation_temp_start
            )
        return temp

    def select_mutation_model(self, temperature: float) -> str:
        """Select mutation model based on temperature (3-tier ensemble).

        High temp (early, exploration) → weak dominates (cheap, broad search)
        Mid temp                       → medium dominates (balanced)
        Low temp (late, exploitation)  → strong dominates (deep refinement)
        """
        import random as _rnd
        if temperature > self.ensemble_temp_high:
            probs = self.ensemble_probs_high_temp
        elif temperature < self.ensemble_temp_low:
            probs = self.ensemble_probs_low_temp
        else:
            probs = self.ensemble_probs_mid_temp

        r = _rnd.random()
        if r < probs[0]:
            return self.weak_mutator
        elif r < probs[0] + probs[1]:
            return self.medium_mutator
        else:
            return self.strong_mutator

    def min_compressed_words(self, original_word_count: int) -> int:
        """Adaptive minimum compressed word count based on original text length.

        Short inputs (< min_words_for_check): no minimum (return 0).
        Otherwise: at least min_compression_frac of original, but at least 1.
        """
        if original_word_count < self.min_words_for_check:
            return 0
        return max(1, int(original_word_count * self.min_compression_frac))

    def get_task_config(self, task: str) -> "TaskConfig":
        """Return the TaskConfig for a given task type.

        Accepts both TaskConfig instances and plain dicts (for easier inline
        construction in notebooks or CLI configs).
        Falls back to a default TaskConfig if the task is not registered.
        """
        raw = self.task_configs.get(task)
        if raw is None:
            return TaskConfig()
        if isinstance(raw, TaskConfig):
            return raw
        # Support plain dict: e.g. {"enable_llm_judge": True, "min_reliable_anchor": 0.25}
        return TaskConfig(**raw)

    def get_judge_model(self) -> str:
        """Return the model to use for LLM judge scoring.

        Falls back to proxy_model when judge_model is not explicitly set.
        """
        return self.judge_model if self.judge_model is not None else self.proxy_model

    def get_active_receivers(self) -> List[str]:
        """Return the list of receiver models used for evaluation.

        When multi-receiver is enabled and receiver_models is non-empty,
        returns those models. Otherwise falls back to [proxy_model].
        """
        if self.enable_multi_receiver and self.receiver_models:
            return list(self.receiver_models)
        return [self.proxy_model]

    def get_receiver_weights_normalized(self) -> List[float]:
        """Return normalized weights for each active receiver.

        Always returns a list aligned with get_active_receivers().
        """
        receivers = self.get_active_receivers()
        n = len(receivers)
        if not self.enable_multi_receiver or not self.receiver_weights:
            return [1.0 / n] * n
        total = sum(self.receiver_weights)
        return [w / max(total, 1e-9) for w in self.receiver_weights]
