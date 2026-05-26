"""Main evolution engine: async, multi-island, with all improvements."""

from __future__ import annotations

import asyncio
import random
import time
import uuid
from typing import Any, Optional

import numpy as np
import pandas as pd

from evolve_compressor_mb.config import Config
from evolve_compressor_mb.data_types import (
    Artifact, CascadeConfig, EvalSample, FitnessConfig, Program,
    compute_fitness,
)
from evolve_compressor_mb.database import ProgramDatabase
from evolve_compressor_mb.checkpoint import Checkpoint
from evolve_compressor_mb.evaluation import (
    cascade_evaluate_async, precompute_anchors_async,
)
from evolve_compressor_mb.llm_interface import call_llm_async
from evolve_compressor_mb.scoring import (
    build_prompt, infer_scoring_method, score_response,
)
from evolve_compressor_mb.mutation import (
    SEED_COMPRESSOR_CODE, EvolutionFeedback, MutationGuard,
    compile_compressor, llm_mutate,
)
from evolve_compressor_mb.seeds import get_seed_codes


def _resample_per_iter(
    train_samples: list[EvalSample],
    iteration: int,
    config: Config,
) -> tuple[list[EvalSample], dict]:
    """Draw a uniform-random (n_qa + n_sum) pool for one evolution iteration.

    Seeded by config.random_seed + iteration so the same iteration number
    always yields the same pool (reproducibility across reruns / resumes),
    but different iterations see different samples (prevents overfitting).

    R2.4 (2026-04-18): removed the near-boundary (bucket_2of3) priority that
    Plan Y v2 introduced. Now that R2.2 admits all QA buckets to the train
    pool, the per-iter sample already reflects the natural bucket distribution,
    and the 2of3 bias was double-counting the signal + skewing T_MIN.

    If the train pool is smaller than the target for either task, returns
    all available samples of that task (graceful degradation).
    """
    n_qa = config.per_iter_qa_samples
    n_sum = config.per_iter_sum_samples
    qa_pool = [s for s in train_samples if s.task == "qa"]
    sum_pool = [s for s in train_samples if s.task == "summary"]
    rng = random.Random(config.random_seed + iteration)

    qa_pick = rng.sample(qa_pool, min(n_qa, len(qa_pool))) if qa_pool else []
    sum_pick = rng.sample(sum_pool, min(n_sum, len(sum_pool))) if sum_pool else []

    return qa_pick + sum_pick, {
        "sampled_qa_count": len(qa_pick),
        "sampled_sum_count": len(sum_pick),
    }


async def _evaluate_unfiltered_qa_utility(
    compress_fn,
    qa_samples: list[EvalSample],
    config: Config,
    baseline_cache: dict,
    qa_bucket_by_id: dict[str, str],
    seed_offset: int = 0,
) -> dict:
    """Run the current compressor on unfiltered QA, reusing the cached full-text
    baseline from `baseline_cache` so only the compressed-text pass hits the API.

    `seed_offset` isolates the subsample RNG from the training stream when this
    helper is called from the shadow/validation layer — pass
    `config.shadow_seed_offset` so the cap path stays deterministic without
    colliding with per-iter resample (+0) or admission gate (+101).

    Returns a flat dict of metrics:
        qa_fulltext_acc, qa_compressed_acc, qa_delta_acc, qa_eval_count,
        and per-bucket:
        qa_{3of3,2of3,1of3,0of3}_{full,comp,delta,count}.
    Never raises; on total failure returns an empty dict.
    """
    if not qa_samples:
        return {}
    receivers = config.get_active_receivers()
    weights = config.get_receiver_weights_normalized()

    # Cap per-run cost.
    cap = max(1, config.unfiltered_eval_sample_cap)
    if len(qa_samples) > cap:
        # Deterministic subset so reruns compare apples to apples.
        rng = random.Random(config.random_seed + seed_offset)
        qa_samples = rng.sample(qa_samples, cap)

    async def _compressed_acc_for(sample: EvalSample) -> float:
        try:
            compressed = compress_fn(sample.text) or ""
            if not compressed.strip():
                compressed = " ".join(sample.text.split()[:config.fallback_words])
        except Exception:
            compressed = " ".join(sample.text.split()[:config.fallback_words])
        method = infer_scoring_method(sample)
        prompt = build_prompt(compressed, sample)
        accs: list[float] = []
        for m in receivers:
            try:
                resp = await call_llm_async(prompt, model=m, config=config)
                accs.append(float(score_response(resp, sample.answer, method, config)))
            except Exception:
                accs.append(0.0)
        if not accs:
            return 0.0
        if config.multi_receiver_aggregation == "min":
            return min(accs)
        return sum(w * a for w, a in zip(weights, accs))

    def _fulltext_acc_for(sid: str) -> Optional[float]:
        cached = baseline_cache.get(sid)
        if not isinstance(cached, list) or not cached:
            return None
        if config.multi_receiver_aggregation == "min":
            return float(min(cached))
        return float(sum(w * a for w, a in zip(weights, cached)))

    sem = asyncio.Semaphore(config.max_concurrent_evals)

    async def _one(sample):
        async with sem:
            comp = await _compressed_acc_for(sample)
        full = _fulltext_acc_for(sample.sample_id)
        return sample.sample_id, full, comp

    results = await asyncio.gather(*[_one(s) for s in qa_samples])

    # Aggregate overall + per-bucket.
    buckets = ("bucket_3of3", "bucket_2of3", "bucket_1of3", "bucket_0of3")
    totals = {"full": 0.0, "comp": 0.0, "n": 0}
    per_bucket = {b: {"full": 0.0, "comp": 0.0, "n": 0} for b in buckets}
    for sid, full, comp in results:
        if full is None:
            continue
        totals["full"] += full
        totals["comp"] += comp
        totals["n"] += 1
        b = qa_bucket_by_id.get(sid)
        if b in per_bucket:
            per_bucket[b]["full"] += full
            per_bucket[b]["comp"] += comp
            per_bucket[b]["n"] += 1

    def _safe_div(a, n):
        return (a / n) if n else None

    out = {
        "qa_eval_count":      totals["n"],
        "qa_fulltext_acc":    _safe_div(totals["full"], totals["n"]),
        "qa_compressed_acc":  _safe_div(totals["comp"], totals["n"]),
    }
    if out["qa_fulltext_acc"] is not None and out["qa_compressed_acc"] is not None:
        out["qa_delta_acc"] = out["qa_compressed_acc"] - out["qa_fulltext_acc"]
    else:
        out["qa_delta_acc"] = None

    for b in buckets:
        p = per_bucket[b]
        short = b.replace("bucket_", "qa_")
        out[f"{short}_count"] = p["n"]
        out[f"{short}_full"]  = _safe_div(p["full"], p["n"])
        out[f"{short}_comp"]  = _safe_div(p["comp"], p["n"])
        if out[f"{short}_full"] is not None and out[f"{short}_comp"] is not None:
            out[f"{short}_delta"] = out[f"{short}_comp"] - out[f"{short}_full"]
        else:
            out[f"{short}_delta"] = None
    return out


async def _evaluate_unfiltered_summary_utility(
    compress_fn,
    summary_samples: list[EvalSample],
    config: Config,
    seed_offset: int = 0,
) -> dict:
    """R2.7: cheap summary-side fidelity eval for the shadow/validation layer.

    For each summary sample, compress the source and compute ROUGE-L + BERTScore
    of the compressor output against the source text. No receiver call is
    involved — this is a pure text-overlap + semantic-similarity fidelity
    proxy, so cost is dominated by the compress_fn pass plus one batched
    BERTScore forward.

    Rationale: unlike QA (where receiver acc is a discrete pass/fail signal),
    summary quality is continuous. A compressor that keeps semantic content
    should keep BERTScore high even as ROUGE drops (paraphrase / fusion), while
    a compressor that drops information shows both metrics drop together. The
    shadow layer tracks these trends without gating — classify_benchmark_status
    stays QA-only.

    Returns a flat dict with keys:
        summary_count, summary_rouge_mean, summary_bert_mean,
        summary_compression_ratio_mean.
    Empty dict on empty input; never raises.
    """
    if not summary_samples:
        return {}
    from evolve_compressor_mb.scoring import (
        rouge_l_f1 as _rouge_l_f1,
        score_bertscore_f1_batch as _bertscore_batch,
    )

    # Cost cap: reuse the same cap as QA utility so budgets stay predictable.
    # `seed_offset` isolates RNG from the training resample stream when called
    # from the shadow layer (pass config.shadow_seed_offset).
    cap = max(1, getattr(config, "unfiltered_eval_sample_cap", len(summary_samples)))
    if len(summary_samples) > cap:
        rng = random.Random(config.random_seed + seed_offset)
        summary_samples = rng.sample(summary_samples, cap)

    preds: list[str] = []
    refs: list[str] = []
    comp_ratios: list[float] = []
    for s in summary_samples:
        try:
            compressed = compress_fn(s.text) or ""
            if not compressed.strip():
                compressed = " ".join(s.text.split()[:config.fallback_words])
        except Exception:
            compressed = " ".join(s.text.split()[:config.fallback_words])
        preds.append(compressed)
        refs.append(s.text)
        if compressed:
            comp_ratios.append(len(s.text) / max(1, len(compressed)))

    rouges = [_rouge_l_f1(p, r) for p, r in zip(preds, refs)]
    if getattr(config, "enable_bertscore", False):
        try:
            berts = _bertscore_batch(preds, refs)
        except Exception:
            berts = [0.0] * len(preds)
    else:
        berts = [0.0] * len(preds)

    n = len(rouges)
    return {
        "summary_count": n,
        "summary_rouge_mean": (sum(rouges) / n) if n else None,
        "summary_bert_mean": (sum(berts) / n) if n else None,
        "summary_compression_ratio_mean": (
            (sum(comp_ratios) / len(comp_ratios)) if comp_ratios else None
        ),
    }


async def evolve_async(
    samples: list[EvalSample],
    config: Config,
    fitness_cfg: FitnessConfig = FitnessConfig(),
    cascade_cfg: CascadeConfig = CascadeConfig(),
    resume: bool = True,
    unfiltered_samples: Optional[list[EvalSample]] = None,
    validation_samples: Optional[list[EvalSample]] = None,
) -> tuple[ProgramDatabase, pd.DataFrame]:
    """Async evolution loop with all improvements.

    Features:
    - Multi-island MAP-Elites with periodic migration
    - Fitness-weighted parent selection
    - Adaptive cascade thresholds
    - Mutation temperature control (exploration → exploitation)
    - Multi-evaluation noise reduction (N repeats)
    - Parallel mutation + evaluation via asyncio
    - Checkpoint/resume for crash recovery
    """
    # Initialize
    random.seed(config.random_seed)
    np.random.seed(config.random_seed)

    # Train/validation split to detect overfitting
    val_samples: list[EvalSample] = []
    train_samples = samples
    if config.validation_fraction > 0 and len(samples) > 4:
        n_val = max(1, int(len(samples) * config.validation_fraction))
        shuffled = samples.copy()
        random.shuffle(shuffled)
        val_samples = shuffled[:n_val]
        train_samples = shuffled[n_val:]
        print(f"[Evolve] Split: {len(train_samples)} train, {len(val_samples)} validation")

    db = ProgramDatabase(config)
    guard = MutationGuard(config)
    guard_inputs = [s.text[:500] for s in train_samples[:min(5, len(train_samples))]]
    ckpt = Checkpoint(config)


    # Resume from checkpoint if available
    start_iteration = 0
    history: list[dict] = []
    _restored_guidance = ""
    if resume and ckpt.exists():
        start_iteration, history, _restored_guidance = ckpt.load(db)

    # Precompute anchors for both train and validation (parallel)
    all_samples_for_anchor = train_samples + val_samples
    await precompute_anchors_async(all_samples_for_anchor, config)

    n_iter = config.n_iterations
    print(f"[Evolve] Starting from iteration {start_iteration}, "
          f"total {n_iter}, {len(train_samples)} train samples, "
          f"{config.n_islands} islands, {config.eval_repeats}x eval repeats")

    # --- Seed bootstrap (two-phase) ---
    # judge signal, but avoids slamming the judge channel with 4 concurrent
    # seed evals at cold start.
    #
    # Phase 1 — light prefilter (no judge):
    #   * bootstrap_light_config: eval_repeats=1, enable_llm_judge=False (both
    #     globally and per-task so summary TaskConfig OR-logic doesn't re-enable it)
    #   * bootstrap_light_cascade_cfg: stage2_sample_size=2, stage3_sample_size=4
    #   * small concurrency (2 seeds in flight)
    #   * pass gate: cascade status=="ok" AND fitness>0 AND normalized_acc>0.35
    #     AND s_len>1.1 AND hallucination_score<=0.5
    # Phase 2 — judge top-up on phase-1 passers:
    #   * bootstrap_judge_config: clone the FORMAL config (judge + eval_repeats
    #     intact), only skip optional stage-4 full-model verification.
    #   * uses the FORMAL cascade_cfg (stage2/stage3 sample sizes) so protected
    #     anchors enter the archive at the same evaluation budget as real
    #     candidates. This matters because formal candidates later compete
    #     against the anchors — if bootstrap used a noisier estimate, the
    #     anchors would be unfairly hard (or easy) to beat.
    #   * sequential execution (1 seed at a time) so the judge semaphore is
    #     never swamped at cold start.
    #   * pass gate: status=="ok" AND fitness>0
    # Every seed that passes phase 2 is injected into its island with
    # protected=True, bypassing admission_fitness_floor, and then registered
    # with hall-of-fame so it appears in end-of-run historical-best reports.
    # The formal evolution loop below keeps using the original full-weight
    # config / cascade_cfg — only the seed-bootstrap stage is reordered.
    #
    # Skipped when resuming (archive already populated from checkpoint).
    if not db.all_programs:
        import dataclasses as _dc

        _seed_pool = get_seed_codes() or [SEED_COMPRESSOR_CODE]
        print("[Seed Bootstrap] phase1 light prefilter enabled", flush=True)
        print(
            f"[Seed Bootstrap] Evaluating {config.n_islands} seed(s) in two phases "
            f"(phase1: judge=off, eval_repeats=1, stage2=2/stage3=4, concurrency=2; "
            f"phase2: judge=on, formal cascade_cfg, sequential)...",
            flush=True,
        )

        # Phase-1 lightweight config: rebuild task_configs to force per-task
        # judge OFF, then set global judge OFF + eval_repeats=1. We do NOT
        # touch the caller's `config`.
        _bs_light_task_configs: dict = {}
        for _tname, _tcfg in (config.task_configs or {}).items():
            try:
                _bs_light_task_configs[_tname] = _dc.replace(_tcfg, enable_llm_judge=False)
            except TypeError:
                if isinstance(_tcfg, dict):
                    _patched = dict(_tcfg)
                    _patched["enable_llm_judge"] = False
                    _bs_light_task_configs[_tname] = _patched
                else:
                    _bs_light_task_configs[_tname] = _tcfg
        bootstrap_light_config = _dc.replace(
            config,
            eval_repeats=1,
            enable_llm_judge=False,
            enable_full_stage=False,
            task_configs=_bs_light_task_configs,
        )
        # Phase-2 judge-on config: clone formal config so task-level judge
        # settings are preserved (summary judge stays on). Only skip the
        # optional stage-4 full-model verification. eval_repeats stays at the
        # formal value so the protected anchor enters the archive with the
        # SAME evaluation budget as real candidates (addresses noise concern:
        # a bootstrap seed with 1-repeat x 2/4 samples would otherwise sit in
        # the archive competing against 2-repeat x 4/8-sample candidates).
        bootstrap_judge_config = _dc.replace(
            config,
            enable_full_stage=False,
        )
        # Bootstrap seeds are intentionally rough. Using the formal mixed-task
        # "both must pass" floor here can zero out viable anchors before the
        # archive is even initialized, which leaves evolution dead on arrival.
        # Relax this rule only during seed bootstrap; the formal loop still
        # uses the caller's original fitness_cfg.
        bootstrap_fitness_cfg = _dc.replace(
            fitness_cfg,
            min_task_pass=0.0,
        )
        # Phase-1 uses smaller cascade sizes for cheap prefilter. Phase-2 uses
        # the formal cascade_cfg so the judge top-up eval is scale-matched to
        # real candidates.
        bootstrap_light_cascade_cfg = _dc.replace(
            cascade_cfg,
            stage2_sample_size=2,
            stage3_sample_size=4,
        )

        # ===== Phase 1: light prefilter (concurrency=2) =====
        _p1_sem = asyncio.Semaphore(2)

        async def _bs_phase1(_isl: int, _seed_code: str):
            async with _p1_sem:
                try:
                    _seed_fn = compile_compressor(_seed_code)
                except Exception as _e:
                    return _isl, _seed_code, None, ("compile_fail", repr(_e))
                try:
                    _res = await cascade_evaluate_async(
                        _seed_fn, train_samples,
                        bootstrap_light_config, bootstrap_light_cascade_cfg,
                        iteration=0, total_iterations=n_iter,
                        population_best_acc=0.0,
                    )
                except Exception as _e:
                    return _isl, _seed_code, _seed_fn, ("eval_exc", repr(_e))
                return _isl, _seed_code, _seed_fn, _res

        _p1_tasks = [
            _bs_phase1(_isl, _seed_pool[_isl % len(_seed_pool)])
            for _isl in range(config.n_islands)
        ]
        _p1_results = await asyncio.gather(*_p1_tasks, return_exceptions=False)

        _failed_islands: list[tuple[int, str]] = []
        _phase2_queue: list[tuple[int, str, object]] = []  # (isl, code, seed_fn)

        for _isl, _seed_code, _seed_fn, _res in _p1_results:
            _kind = _res[0] if isinstance(_res, tuple) else "unknown"
            if _seed_fn is None or _kind in ("compile_fail", "eval_exc"):
                _detail = _res[1] if isinstance(_res, tuple) and len(_res) > 1 else "?"
                print(
                    f"  [Seed Bootstrap] phase1 island={_isl} {_kind}: {str(_detail)[:120]}",
                    flush=True,
                )
                _failed_islands.append((_isl, f"p1_{_kind}"))
                continue
            _status, _avg, _artifact = _res
            _acc = (_avg or {}).get("normalized_acc", 0.0)
            _evt = (_avg or {}).get("event_retention", 0.0)
            _slen = (_avg or {}).get("s_len", 0.0)
            _hall = (_avg or {}).get("hallucination_score", 0.0)
            # delta_to_full: (compressed_text accuracy) - (full-text baseline
            # accuracy). Negative = compression hurts; positive = compression
            # helps. Gives a direct "how far from the original baseline" read.
            _delta = (_avg or {}).get("delta_to_full", 0.0)
            if _status != "ok":
                _hint = ""
                if _artifact is not None and getattr(_artifact, "improvement_hint", None):
                    _hint = _artifact.improvement_hint[:80]
                print(
                    f"  [Seed Bootstrap] phase1 island={_isl} status={_status} "
                    f"acc={_acc:.3f} delta={_delta:+.3f} evt={_evt:.3f} "
                    f"s_len={_slen:.2f}x hint={_hint}",
                    flush=True,
                )
                _failed_islands.append((_isl, f"p1_{_status}"))
                continue
            _p1_fit = compute_fitness(_avg, bootstrap_fitness_cfg)
            # Previously rejected seeds on fit<=0 / acc<=0.35 / slen<=1.1 /
            # hall>0.5, which caused 3/4 seeds to drop in pilot_1 and left 3
            # islands empty → search collapse. Now we log the metrics but
            # pass every compile-clean phase1-status==ok seed to phase2.
            _p1_tag = "pass" if (_p1_fit > 0 and _acc > 0.35 and _slen > 1.1 and _hall <= 0.5) else "weak-admit"
            print(
                f"  [Seed Bootstrap] phase1 {_p1_tag}: island={_isl} "
                f"fit={_p1_fit:.3f} acc={_acc:.3f} delta={_delta:+.3f} "
                f"evt={_evt:.3f} s_len={_slen:.2f}x hall={_hall:.2f}",
                flush=True,
            )
            _phase2_queue.append((_isl, _seed_code, _seed_fn))

        print(
            f"[Seed Bootstrap] phase1 done: {len(_phase2_queue)}/{config.n_islands} "
            f"seed(s) advance to phase2 (judge top-up)",
            flush=True,
        )

        # ===== Phase 2: judge top-up (sequential) =====
        _n_seeded = 0
        _injected_islands: list[int] = []

        for _isl, _seed_code, _seed_fn in _phase2_queue:
            try:
                _status, _avg, _artifact = await cascade_evaluate_async(
                    _seed_fn, train_samples,
                    bootstrap_judge_config, cascade_cfg,
                    iteration=0, total_iterations=n_iter,
                    population_best_acc=0.0,
                )
            except Exception as _e:
                print(
                    f"  [Seed Bootstrap] phase2 island={_isl} eval_exc: {repr(_e)[:120]}",
                    flush=True,
                )
                _failed_islands.append((_isl, "p2_eval_exc"))
                continue

            _acc = (_avg or {}).get("normalized_acc", 0.0)
            _evt = (_avg or {}).get("event_retention", 0.0)
            _slen = (_avg or {}).get("s_len", 0.0)
            _judge = (_avg or {}).get("llm_judge_score", 0.0)
            _delta = (_avg or {}).get("delta_to_full", 0.0)

            if _status != "ok":
                _hint = ""
                if _artifact is not None and getattr(_artifact, "improvement_hint", None):
                    _hint = _artifact.improvement_hint[:80]
                print(
                    f"  [Seed Bootstrap] phase2 island={_isl} status={_status} "
                    f"acc={_acc:.3f} delta={_delta:+.3f} evt={_evt:.3f} "
                    f"s_len={_slen:.2f}x judge={_judge:.3f} hint={_hint}",
                    flush=True,
                )
                _failed_islands.append((_isl, f"p2_{_status}"))
                continue

            _fit = compute_fitness(_avg, bootstrap_fitness_cfg)
            # A seed with fit<=0 still occupies the island so mutation operators
            # have a parent to recombine; the anchor logic below picks the
            # best-available metrics across all admitted seeds.
            _p2_tag = "pass" if _fit > 0 else "weak-admit"
            print(
                f"  [Seed Bootstrap] phase2 {_p2_tag}: island={_isl} "
                f"fit={_fit:.3f} acc={_acc:.3f} delta={_delta:+.3f} "
                f"evt={_evt:.3f} s_len={_slen:.2f}x judge={_judge:.3f}",
                flush=True,
            )

            _test_text = train_samples[0].text
            try:
                _test_comp = _seed_fn(_test_text)
            except Exception:
                _test_comp = ""
            _behavior = ProgramDatabase.get_behavior(_avg, _test_text, _test_comp)
            # banks instead of metric-driven routing. Seed anchors are not
            # set yet during bootstrap, so metric routing falls back to the
            # absolute thresholds which would force every seed into
            # "balanced" — leaving qa_safe and high_comp empty and starving
            # cross-bank search. Round-robin guarantees each bank gets ≥1
            # parent so mutations can explore bank-local neighborhoods from
            # iter 0.
            from evolve_compressor_mb.database import BANK_NAMES as _BANK_NAMES, BANK_INDEX as _BANK_INDEX
            _seed_prog = Program(
                id=str(uuid.uuid4())[:12],
                code=_seed_code,
                metrics=_avg,
                fitness=_fit,
                behavior=_behavior,
                parent_id="seed_bootstrap",
                generation=0,
                artifact=_artifact,
                timestamp=time.time(),
                island_id=0,  # patched below after routing
                bank_id="balanced",  # patched below after routing
            )
            _bank_name = _BANK_NAMES[_isl % len(_BANK_NAMES)]
            _target_isl = _BANK_INDEX[_bank_name]
            _seed_prog.bank_id = _bank_name
            _seed_prog.island_id = _target_isl
            # Per-bank fitness: re-score under the target bank's FitnessConfig
            # so seed anchors compete on the same scale as future additions to
            # that bank (mirrors ProgramDatabase.add() behavior).
            if getattr(config, "per_bank_fitness_enabled", False):
                _overrides = getattr(config, "bank_fitness_overrides", None)
                if _overrides is not None and _seed_prog.metrics:
                    _bank_cfg = _overrides.get(_bank_name)
                    if _seed_prog.raw_fitness is None:
                        _seed_prog.raw_fitness = _seed_prog.fitness
                    try:
                        _seed_prog.fitness = compute_fitness(_seed_prog.metrics, _bank_cfg)
                        _fit = _seed_prog.fitness
                    except Exception:
                        pass
            # protected=True bypasses admission_fitness_floor / relative
            # quantile inside Island.add.
            _accepted, _evicted, _reason = db.islands[_target_isl].add(
                _seed_prog,
                admission_floor=None,
                relative_quantile=0.0,
                protected=True,
            )
            if _accepted:
                db.all_programs[_seed_prog.id] = _seed_prog
                # Hall-of-fame bookkeeping: Island.add() does NOT touch HoF,
                # so we replicate the update that ProgramDatabase.add() would
                # have run. Without this, a bootstrap seed that happens to be
                # the historical peak never shows up in hall_of_fame.json and
                # disappears from end-of-run "historical best" reporting.
                db._update_hall_of_fame(_seed_prog)
                if _fit > db._global_best_fitness:
                    db._global_best_fitness = _fit
                _n_seeded += 1
                _injected_islands.append(_target_isl)
                print(
                    f"  [Seed Bootstrap] seed#{_isl}→bank={_bank_name} island={_target_isl} INJECTED "
                    f"fit={_fit:.3f} acc={_acc:.3f} delta={_delta:+.3f} "
                    f"judge={_judge:.3f} s_len={_slen:.2f}x behavior={_behavior}",
                    flush=True,
                )
            else:
                print(
                    f"  [Seed Bootstrap] seed#{_isl}→bank={_bank_name} island={_target_isl} add REJECTED "
                    f"reason={_reason} fit={_fit:.3f} acc={_acc:.3f}",
                    flush=True,
                )
                _failed_islands.append((_isl, f"add_{_reason}"))

        print(
            f"[Seed Bootstrap] Injected {_n_seeded}/{len(_phase2_queue)} seed anchors. "
            f"injected_islands={_injected_islands} failed={_failed_islands}",
            flush=True,
        )

    # Write the seed's measured (acc, comp) into FitnessConfig so future
    # candidates are scored with seed-as-zero normalization. Without this
    # the HM formula falls back to the legacy T_MIN/compression_ref anchors,
    # which allow acc-for-comp trades — exactly what the refactor is meant
    # to prevent. Anchor is written ONLY when not already set (so --resume
    # restores from checkpointed config instead of re-anchoring mid-run to
    # a possibly-different seed).
    # User rule: candidate should at least beat the baseline first-round manual compression. If we anchor
    # on the best seed (e.g. 0.72 acc), any child scoring 0.68 gets hard-
    # rejected by _fitness_qa's floor even though it beats the DELETION or
    # SYMBOLIC seed. Using min across seeds makes the floor reflect the
    # simplest hand-written baseline, as the user intended.
    if (db.best_program is not None
            and fitness_cfg.seed_acc_anchor is None):
        _gen0_progs = [p for p in db.grid.values() if (p.generation or 0) == 0]
        if _gen0_progs:
            _accs = [float((p.metrics or {}).get("normalized_acc") or
                           (p.metrics or {}).get("s_acc") or 0.0) for p in _gen0_progs]
            _comps = [float((p.metrics or {}).get("s_len") or 1.0) for p in _gen0_progs]
            _sa = min(a for a in _accs if a > 0) if any(a > 0 for a in _accs) else 0.0
            _sc = min(c for c in _comps if c >= 1.0) if any(c >= 1.0 for c in _comps) else 1.0
        else:
            _sm = db.best_program.metrics or {}
            _sa = float(_sm.get("normalized_acc") or _sm.get("s_acc") or 0.0)
            _sc = float(_sm.get("s_len") or 1.0)
        if _sa > 0 and _sc >= 1.0:
            fitness_cfg.seed_acc_anchor = _sa
            fitness_cfg.seed_comp_anchor = _sc
            # Also propagate to per-bank overrides so bank-scored fitness picks
            # up the same anchor (per_bank_fitness_enabled path).
            _overrides = getattr(config, "bank_fitness_overrides", None)
            if _overrides is not None:
                for _bname in ("qa_safe", "balanced", "high_comp"):
                    _bcfg = getattr(_overrides, _bname, None)
                    if _bcfg is not None and _bcfg.seed_acc_anchor is None:
                        _bcfg.seed_acc_anchor = _sa
                        _bcfg.seed_comp_anchor = _sc
            print(
                f"[FitnessAnchor] seed_acc={_sa:.3f} seed_comp={_sc:.2f}x  "
                f"acc_margin=±{fitness_cfg.anchor_acc_margin:.2f} "
                f"comp_margin=±{fitness_cfg.anchor_comp_margin:.2f}  "
                f"acc_span+{fitness_cfg.anchor_acc_span:.2f} "
                f"comp_span+{fitness_cfg.anchor_comp_span:.2f}x",
                flush=True,
            )

    # --- Evolution feedback (meta-critic) ---
    feedback = EvolutionFeedback(config)
    if _restored_guidance:
        feedback.cached_guidance = _restored_guidance

    # --- Early stopping state ---
    _best_fitness_so_far = db.best_program.fitness if db.best_program else float("-inf")
    _patience_counter = 0

    # V11 per-bank val baselines (diagnostic only; fitness never sees val).
    # First validation tick records iter-0 baseline per bank; subsequent ticks
    # log val_delta_vs_iter0 so we can separate "bank actually improved"
    # from "seed already near val ceiling".
    _val_iter0_baseline: dict[str, float] = {}

    # trigger. Frozen right after seed bootstrap so future admissions are
    # compared against a stable anchor, not the running best (which would make
    # the trigger degenerate back to best-updated once the global best climbs).
    _seed_fit_snapshot: float = (
        db.best_program.fitness if db.best_program else 0.0
    )
    _strong_admit_pending: bool = False

    # Independent of early-stopping state: tracks whether best fitness has
    # stalled long enough to warrant an extra (off-cadence) feedback cycle and
    # a structural-compression mutation hint. A cooldown prevents back-to-back
    # plateau fires from burning the feedback budget.
    _plateau_best_fit = _best_fitness_so_far
    _plateau_stuck_iters = 0
    _last_feedback_iter_global = -10**6  # for cooldown bookkeeping

    # Build a per-sample bucket lookup once so the utility evaluator can
    # aggregate bucket-wise without re-reading the manifest every call.
    import json as _uq_json
    import os as _uq_os
    _qa_bucket_by_id: dict[str, str] = {}
    _unfiltered_qa_pool: list[EvalSample] = []
    _baseline_cache_for_util: dict = {}
    if config.unfiltered_eval_interval > 0:
        if config.qa_eval_manifest_path and _uq_os.path.exists(config.qa_eval_manifest_path):
            try:
                with open(config.qa_eval_manifest_path) as _f:
                    for rec in _uq_json.load(_f) or []:
                        sid = rec.get("sample_id")
                        b = rec.get("bucket")
                        if sid and b:
                            _qa_bucket_by_id[sid] = b
            except Exception as _e:
                print(f"[UtilityEval] Failed to load manifest: {_e}", flush=True)
        if config.baseline_cache_path and _uq_os.path.exists(config.baseline_cache_path):
            try:
                with open(config.baseline_cache_path) as _f:
                    _baseline_cache_for_util = _uq_json.load(_f) or {}
            except Exception as _e:
                print(f"[UtilityEval] Failed to load baseline cache: {_e}", flush=True)
        # QA (including 1of3 and 0of3 that were dropped from the train pool).
        # If the caller passed an unfiltered_samples list, use it as the source
        # pool; otherwise fall back to samples (preserves pre-fix behavior).
        _unfiltered_source = unfiltered_samples if unfiltered_samples else samples
        _unfiltered_qa_pool = [
            s for s in _unfiltered_source
            if s.task == "qa" and s.sample_id in _qa_bucket_by_id
        ]
        if _unfiltered_qa_pool and _baseline_cache_for_util:
            print(
                f"[UtilityEval] Ready: {len(_unfiltered_qa_pool)} unfiltered QA "
                f"(cap={config.unfiltered_eval_sample_cap}), baseline cache "
                f"has {len(_baseline_cache_for_util)-1} entries",
                flush=True,
            )
        else:
            print(
                f"[UtilityEval] Disabled: pool={len(_unfiltered_qa_pool)}, "
                f"cache={len(_baseline_cache_for_util)}, manifest_path="
                f"{config.qa_eval_manifest_path}",
                flush=True,
            )

    _last_unfiltered_eval_iter = -10**6
    # EvolutionFeedback so the critic prompt sees real generalisation numbers.
    _last_utility_metrics: dict = {}

    # Deterministic subset of the unfiltered QA pool used by the per-candidate
    # admission gate. Reused across the whole run so every candidate is scored
    # on the same QA, making Δ thresholds meaningful. Falls back to no-op when
    # the UtilityEval pool/cache are missing.
    _admission_gate_subset: list[EvalSample] = []
    if (
        config.admission_gate_enabled
        and _unfiltered_qa_pool
        and _baseline_cache_for_util
    ):
        _gate_cap = max(1, config.admission_gate_sample_cap)
        if len(_unfiltered_qa_pool) <= _gate_cap:
            _admission_gate_subset = list(_unfiltered_qa_pool)
        else:
            _gate_rng = random.Random(config.random_seed + 101)
            _admission_gate_subset = _gate_rng.sample(_unfiltered_qa_pool, _gate_cap)
        print(
            f"[AdmissionGate] Ready: n={len(_admission_gate_subset)} "
            f"QA, Δ threshold={config.admission_gate_delta_threshold:+.3f}",
            flush=True,
        )
    elif config.admission_gate_enabled:
        print(
            f"[AdmissionGate] Disabled: pool={len(_unfiltered_qa_pool)}, "
            f"cache={len(_baseline_cache_for_util)} — gate requires both.",
            flush=True,
        )

    # Fixed manifest, decoupled from search. Measures generalization delta on
    # a frozen QA subset every `shadow_eval_interval` iters and whenever the
    # global best is updated. Results populate Program.benchmark_status, which
    # in turn gates HoF/best-pick and drives the controller layer.
    from evolve_compressor_mb.shadow import (
        ShadowManifest as _ShadowManifest,
        build_shadow_manifest as _build_shadow_manifest,
        run_shadow_eval as _run_shadow_eval,
        classify_benchmark_status as _classify_shadow_status,
        apply_shadow_to_program as _apply_shadow_to_program,
    )
    # train) when one is supplied. Falls back to the train-side unfiltered
    # pool for back-compat when callers haven't wired validation_samples yet.
    # Display is labelled "Validation" externally; internal identifiers keep
    # the `shadow_*` names to avoid touching 40+ call sites.
    if validation_samples:
        _val_qa_pool = [s for s in validation_samples if s.task == "qa"]
        _val_summary_pool = [
            s for s in validation_samples if s.task == "summary"
        ]
        _val_pool_source = "held-out validation"
    else:
        _val_qa_pool = _unfiltered_qa_pool
        _val_summary_pool = []
        _val_pool_source = "train (no held-out validation passed)"

    _shadow_manifest = _ShadowManifest()
    if (
        config.shadow_eval_interval > 0
        and _val_qa_pool
        and _baseline_cache_for_util
    ):
        _shadow_manifest = _build_shadow_manifest(
            config, _val_qa_pool, _qa_bucket_by_id,
            summary_samples=_val_summary_pool,
        )
        if _shadow_manifest.size:
            # Persist manifest sample IDs once so a resume can verify the
            # validation set hasn't drifted silently between runs.
            if config.save_dir:
                try:
                    _uq_os.makedirs(config.save_dir, exist_ok=True)
                    with open(
                        _uq_os.path.join(config.save_dir, "validation_manifest.json"),
                        "w",
                    ) as _f:
                        _uq_json.dump(
                            _shadow_manifest.to_persistable_dict(), _f,
                            ensure_ascii=False, indent=2,
                        )
                except Exception as _e:
                    print(f"[Validation] manifest persist failed: {_e}", flush=True)
            print(
                f"[Validation] Ready: n={_shadow_manifest.size} QA "
                f"+ {_shadow_manifest.summary_size} summary "
                f"(source={_val_pool_source}, "
                f"per_bucket={config.shadow_qa_per_bucket}, interval="
                f"{config.shadow_eval_interval} iters), QA thresholds: "
                f"pass>={config.shadow_pass_threshold:+.2f}, "
                f"warn>={config.shadow_warn_threshold:+.2f}; "
                f"summary reports ROUGE+BERT (no gate)",
                flush=True,
            )
        else:
            print(
                "[Validation] Disabled: manifest came up empty — check bucket "
                "coverage in qa_eval_manifest.",
                flush=True,
            )
    elif config.shadow_eval_interval > 0:
        print(
            f"[Validation] Disabled: pool={len(_val_qa_pool)}, "
            f"cache={len(_baseline_cache_for_util)} — validation needs both.",
            flush=True,
        )

    _last_shadow_iter = -10**6
    _last_shadow_search_score: float = float("-inf")
    _shadow_history: list[dict] = []

    # On --resume, rehydrate _shadow_history from validation_eval.jsonl so the
    # controller's plateau detector, the regression localizer (Δ vs previous
    # snapshot), and the feedback trajectory table all survive restart.
    # Without this they start cold and the first post-resume shadow fires a
    # spurious "best_updated" trigger. Silent on missing file (legacy runs).
    if resume and config.save_dir:
        _val_path = _uq_os.path.join(config.save_dir, "validation_eval.jsonl")
        if _uq_os.path.exists(_val_path):
            try:
                with open(_val_path) as _vf:
                    for _line in _vf:
                        _line = _line.strip()
                        if not _line:
                            continue
                        _rec = _uq_json.loads(_line)
                        _shadow_history.append(_rec)
                        _last_shadow_iter = max(
                            _last_shadow_iter, int(_rec.get("iteration", -10**6))
                        )
                        _ss = _rec.get("search_score")
                        if isinstance(_ss, (int, float)):
                            _last_shadow_search_score = max(
                                _last_shadow_search_score, float(_ss)
                            )
                if _shadow_history:
                    print(
                        f"[Resume] Rehydrated _shadow_history: "
                        f"{len(_shadow_history)} snapshots, "
                        f"last_iter={_last_shadow_iter}",
                        flush=True,
                    )
            except Exception as _e:
                print(f"[Resume] shadow history reload failed: {_e}", flush=True)
    # Controller mode: hot-reloads fitness_cfg. Decisions fire every
    # controller_decision_interval iters, shadow-driven. Apply the initial
    # preset immediately so the first iter uses the intended knobs.
    from evolve_compressor_mb.controller import (
        Controller as _Controller,
        ControllerMode as _ControllerMode,
        apply_mode as _apply_mode,
    )
    _controller = _Controller(config)
    # V2-pilot compat: when switching is disabled, do NOT call apply_mode at
    # init — it would clobber the baseline-aware T_qa that run_experiment.py
    # already computed from the dataset. The controller becomes observational.
    if config.controller_mode_switching_enabled:
        _apply_mode(_controller.current, fitness_cfg)
    _search_history_for_controller: list[dict] = []
    print(
        f"[Controller] start={_controller.current.value} "
        f"switching={'on' if config.controller_mode_switching_enabled else 'observational'} "
        f"interval={config.controller_decision_interval} iters "
        f"(T_qa={fitness_cfg.T_qa:.2f}, slope={fitness_cfg.compression_slope:.2f})",
        flush=True,
    )

    async def _maybe_run_shadow_eval(iteration: int) -> None:
        """Fire validation eval when cadence or global-best update demands it.

        Writes results back onto db.best_program (in place), appends to
        validation_eval.jsonl, and adds a status row to history. Degrades to
        a no-op when the manifest is empty or the best program fails to
        compile. Internal identifiers keep `shadow_*` names for back-compat.
        """
        nonlocal _last_shadow_iter, _last_shadow_search_score, _strong_admit_pending
        if config.shadow_eval_interval <= 0 or not _shadow_manifest.qa_samples:
            return
        best = db.best_program
        if best is None:
            return
        # Trigger (any-of):
        #  - cadence (every shadow_eval_interval iters)
        #  - global-best search_score strictly improved (epsilon aligned with
        #    Controller.PLATEAU_EPSILON so per-iter resample noise doesn't
        #    thrash shadow every iteration)
        #  - strong-admit pending: a non-best admission this iter scored
        #    > seed_fit + shadow_strong_admit_threshold. Catches high-comp or
        #    qa_safe breakthroughs whose fitness trails behind the balanced
        #    best but still deserves validation before breeding.
        cadence_due = (iteration - _last_shadow_iter) >= config.shadow_eval_interval
        best_updated = best.fitness > _last_shadow_search_score + 1e-3
        strong_admit = _strong_admit_pending
        if not (cadence_due or best_updated or strong_admit):
            return
        try:
            best_fn = compile_compressor(best.code)
        except Exception as _e:
            print(f"[Validation] compile failed: {_e}", flush=True)
            return
        _update_status("validation_eval")
        try:
            metrics = await _run_shadow_eval(
                best_fn, _shadow_manifest, config, _baseline_cache_for_util,
            )
        except Exception as _e:
            print(f"[Validation] run failed: {_e}", flush=True)
            return
        if not metrics:
            return
        status = _classify_shadow_status(metrics, config)
        best.benchmark_status = status
        _apply_shadow_to_program(best, metrics, iteration)
        _last_shadow_iter = iteration
        _last_shadow_search_score = float(best.fitness)
        _strong_admit_pending = False
        if cadence_due:
            _trigger = "cadence"
        elif best_updated:
            _trigger = "best_updated"
        else:
            _trigger = "strong_admit"
        snapshot = {
            "iteration": iteration,
            "program_id": best.id,
            "search_score": float(best.fitness),
            "benchmark_status": status,
            "trigger": _trigger,
            **{k: v for k, v in metrics.items() if v is not None},
        }
        _shadow_history.append(snapshot)
        if config.save_dir:
            try:
                path = _uq_os.path.join(config.save_dir, "validation_eval.jsonl")
                with open(path, "a") as _f:
                    _f.write(_uq_json.dumps(snapshot, ensure_ascii=False) + "\n")
            except Exception as _e:
                print(f"[Validation] jsonl write failed: {_e}", flush=True)
        history.append({
            "iteration": iteration, "island": -2,
            "status": "validation_eval",
            "temperature": 0.0,
            "mutation_model": "validation_eval",
            **{k: v for k, v in snapshot.items() if k != "program_id"},
        })
        d = metrics.get("shadow_overall_delta")
        s_rouge = metrics.get("shadow_summary_rouge")
        s_bert = metrics.get("shadow_summary_bert")
        s_count = metrics.get("shadow_summary_count", 0) or 0
        _sum_frag = (
            f" | summary n={s_count} "
            f"rouge={s_rouge:.3f} bert={s_bert:.3f}"
            if s_rouge is not None and s_bert is not None
            else ""
        )
        print(
            f"[Validation] iter={iteration} status={status} "
            f"QA delta={(d if d is not None else 0.0):+.3f} "
            f"n={metrics.get('shadow_qa_count', 0)}{_sum_frag}",
            flush=True,
        )

        # Failure localization (V2 delivery 4): fire when shadow regresses by
        # >= 0.02 vs the previous snapshot. Results are injected into
        # best.artifact.failure_summary so the next mutator prompt sees them.
        if len(_shadow_history) >= 2 and d is not None:
            prev_d = _shadow_history[-2].get("shadow_overall_delta")
            if prev_d is not None and (d - prev_d) <= -0.02:
                try:
                    from evolve_compressor_mb.failure_localizer import (
                        localize_regression as _localize_regression,
                    )
                    reports = await _localize_regression(
                        best_fn, _shadow_manifest.qa_samples, config,
                        _baseline_cache_for_util, max_samples=5,
                    )
                except Exception as _e:
                    print(f"[FailureLocalizer] run failed: {_e}", flush=True)
                    reports = []
                if reports:
                    # V2-pilot compat (codex feedback): always persist to jsonl
                    # for observability, but only inject into the mutator
                    # artifact when explicitly enabled — prevents QA-only
                    # proxy-noise diagnostics from driving the search.
                    if config.failure_summary_inject_to_mutator:
                        if best.artifact is None:
                            from evolve_compressor_mb.data_types import Artifact as _Artifact
                            best.artifact = _Artifact()
                        best.artifact.failure_summary = reports
                    if config.save_dir:
                        try:
                            path = _uq_os.path.join(
                                config.save_dir, "failure_localization.jsonl",
                            )
                            with open(path, "a") as _f:
                                _f.write(_uq_json.dumps({
                                    "iteration": iteration,
                                    "program_id": best.id,
                                    "regression": float(d - prev_d),
                                    "reports": reports,
                                }, ensure_ascii=False) + "\n")
                        except Exception as _e:
                            print(f"[FailureLocalizer] write failed: {_e}", flush=True)
                    print(
                        f"[FailureLocalizer] iter={iteration} "
                        f"regression={d - prev_d:+.3f} localized "
                        f"{len(reports)} samples",
                        flush=True,
                    )

    async def _admission_gate_check(compress_fn) -> tuple[bool, Optional[float], int]:
        """Return (passed, delta, n_scored). When gate is disabled or the
        subset is empty, always pass. On unexpected failure, fail-open so a
        transient error doesn't silently block all admissions."""
        if not config.admission_gate_enabled or not _admission_gate_subset:
            return True, None, 0
        try:
            metrics = await _evaluate_unfiltered_qa_utility(
                compress_fn, _admission_gate_subset, config,
                _baseline_cache_for_util, _qa_bucket_by_id,
            )
        except Exception as _e:
            print(f"[AdmissionGate] eval failed, admitting: {_e}", flush=True)
            return True, None, 0
        delta = metrics.get("qa_delta_acc")
        n = metrics.get("qa_eval_count", 0) or 0
        if delta is None or n == 0:
            return True, delta, n
        passed = delta >= config.admission_gate_delta_threshold
        return passed, float(delta), int(n)

    async def _maybe_run_unfiltered_eval(iteration: int, is_final: bool = False) -> None:
        """Run + persist unfiltered QA utility eval when cadence says so."""
        nonlocal _last_unfiltered_eval_iter, _last_utility_metrics
        if config.unfiltered_eval_interval <= 0:
            return
        if not _unfiltered_qa_pool or not _baseline_cache_for_util:
            return
        best = db.best_program
        if best is None:
            return
        if not is_final:
            # Periodic: fire every unfiltered_eval_interval iters, with
            # a small cooldown so we don't double-fire on checkpoint + plateau.
            if (iteration - _last_unfiltered_eval_iter) < config.unfiltered_eval_interval:
                return
        else:
            # call already ran on this same iteration (happens whenever
            # n_iter is a multiple of unfiltered_eval_interval).
            if _last_unfiltered_eval_iter == iteration:
                print(
                    f"[UtilityEval] final skipped — already evaluated at iter={iteration}",
                    flush=True,
                )
                return
        try:
            best_fn = compile_compressor(best.code)
        except Exception as _e:
            print(f"[UtilityEval] compile failed: {_e}", flush=True)
            return
        _update_status("utility_eval")
        try:
            metrics = await _evaluate_unfiltered_qa_utility(
                best_fn, _unfiltered_qa_pool, config,
                _baseline_cache_for_util, _qa_bucket_by_id,
            )
        except Exception as _e:
            print(f"[UtilityEval] run failed: {_e}", flush=True)
            return
        if not metrics:
            return
        _last_unfiltered_eval_iter = iteration
        _last_utility_metrics = dict(metrics)
        # Persist to jsonl
        if config.save_dir:
            util_path = _uq_os.path.join(config.save_dir, "qa_utility_eval.jsonl")
            try:
                _uq_os.makedirs(config.save_dir, exist_ok=True)
                record = {
                    "iteration": iteration,
                    "is_final": is_final,
                    "best_fitness": float(best.fitness),
                    **metrics,
                }
                with open(util_path, "a") as _f:
                    _f.write(_uq_json.dumps(record, ensure_ascii=False) + "\n")
            except Exception as _e:
                print(f"[UtilityEval] jsonl write failed: {_e}", flush=True)
        # Also append to history for the main csv
        history.append({
            "iteration": iteration,
            "island": -1,
            "status": "utility_eval",
            "is_final": is_final,
            "temperature": 0.0,
            "mutation_model": "utility_eval",
            **{k: v for k, v in metrics.items()},
        })
        # Console summary
        full = metrics.get("qa_fulltext_acc")
        comp = metrics.get("qa_compressed_acc")
        dlt = metrics.get("qa_delta_acc")
        line = f"[UtilityEval] iter={iteration} n={metrics.get('qa_eval_count', 0)} "
        if full is not None and comp is not None and dlt is not None:
            line += f"full={full:.3f} comp={comp:.3f} delta={dlt:+.3f}"
        for b in ("3of3", "2of3", "1of3", "0of3"):
            n = metrics.get(f"qa_{b}_count", 0)
            d = metrics.get(f"qa_{b}_delta")
            if n and d is not None:
                line += f" | {b}:n={n} d={d:+.3f}"
        print(line, flush=True)

    # --- Main evolution loop ---
    try:
        from tqdm.auto import tqdm as _tqdm
    except ImportError:
        _tqdm = None

    _iter_range = range(start_iteration, n_iter)
    _has_pbar = _tqdm is not None
    if _has_pbar:
        _pbar = _tqdm(_iter_range, desc="Evolution", unit="iter",
                      initial=start_iteration, total=n_iter)
    else:
        _pbar = _iter_range

    def _update_status(phase: str, **extra):
        """Update progress bar with current phase and key metrics."""
        if not _has_pbar:
            return
        bp = db.best_program
        if bp and bp.metrics:
            m = bp.metrics
            info = dict(
                phase=phase,
                best=f"{bp.fitness:.3f}",
                acc=f"{m.get('normalized_acc', 0):.3f}",
                comp=f"{m.get('s_len', 1):.1f}x",
                evt=f"{m.get('event_retention', 0):.2f}",
                delta=f"{m.get('delta_to_full', 0):+.2f}",
                hall=f"{m.get('hallucination_score', 0):.2f}",
                arch=len(db.grid),
                **extra,
            )
        else:
            info = dict(phase=phase, best="0.000", arch=0, **extra)
        _pbar.set_postfix(info)

    for iteration in _pbar:
        # Mutation temperature: use n_iter (not config.n_iterations) so that
        # after resume (e.g., 50→200) the temperature schedule is based on
        # the full target run length, not the original config value.
        progress_pct = iteration / max(n_iter - 1, 1) * 100
        temperature = config.get_mutation_temperature(iteration, total_iterations=n_iter)

        # Per-iteration uniform-random pool: 60 QA + 60 summary, re-drawn every
        # iteration (seed = random_seed + iteration for reproducibility).
        # R2.4: dropped the 2of3 boundary bias; the full-bucket natural
        # distribution is now the signal.
        iter_samples, _sample_meta = _resample_per_iter(train_samples, iteration, config)
        if iteration == 0:
            print(
                f"[Resample] iter={iteration} "
                f"qa={_sample_meta['sampled_qa_count']} "
                f"sum={_sample_meta['sampled_sum_count']}",
                flush=True,
            )

        # Phase 0: Stall counter bump (drives island_local sample rescue)
        db.bump_stall_counters()

        # Phase 1: Migration
        _update_status("migrate")
        db.maybe_migrate(iteration)

        # Phase 1.5: Evolution feedback — strong model analyzes trajectory.
        # trigger. Cooldown is enforced against BOTH triggers combined so that
        # a periodic fire and a plateau fire don't stack on the same iteration.
        _periodic_due = feedback.should_update(iteration)
        _cooldown_ok = (iteration - _last_feedback_iter_global) >= config.feedback_cooldown
        _plateau_due = (
            _plateau_stuck_iters >= config.feedback_plateau_patience
            and _cooldown_ok
            and iteration > 0
        )
        _feedback_reason = ""
        if _periodic_due and _cooldown_ok:
            _feedback_reason = "periodic"
        elif _plateau_due:
            _feedback_reason = "plateau"

        if _feedback_reason:
            _update_status("feedback", reason=_feedback_reason)
            all_archive = [p for island in db.islands for p in island.grid.values()]
            # Pass last ~20 history entries for trend analysis
            recent_history = history[-20:] if len(history) >= 20 else history[:]
            loop = asyncio.get_event_loop()
            _reason_for_exec = _feedback_reason  # capture for lambda
            _utility_snapshot = dict(_last_utility_metrics) if _last_utility_metrics else None
            # Per-bank best snapshot for the critic (qa_safe / balanced /
            # high_comp). Lets the critic see archive distribution across
            # regimes, not just the single global best.
            _per_bank_best: dict = {}
            for _bname, _isl in db.banks.items():
                _progs = list(_isl.grid.values())
                if _progs:
                    _per_bank_best[_bname] = max(_progs, key=lambda p: p.fitness)
            await loop.run_in_executor(
                None,
                lambda: feedback.update(
                    iteration=iteration,
                    total_iterations=n_iter,
                    top_programs=db.top_programs(5),
                    all_programs=all_archive,
                    history_recent=recent_history,
                    trigger_reason=_reason_for_exec,
                    utility_eval=_utility_snapshot,
                    shadow_history=_shadow_history,
                    per_bank_best=_per_bank_best,
                ),
            )
            _last_feedback_iter_global = iteration
            print(
                f"[Feedback] iter={iteration} trigger={_feedback_reason} "
                f"stuck_iters={_plateau_stuck_iters} best_fit={_plateau_best_fit:.3f}",
                flush=True,
            )

        # Plan Y: plateau hint is active for THIS iteration's mutation phase
        # whenever the plateau condition is currently satisfied — regardless
        # of whether the feedback.update() itself fired (the hint is cheap
        # prompt text, while the feedback call costs a strong-model round).
        _plateau_hint_active = (
            config.enable_plateau_mutation_hint
            and _plateau_stuck_iters >= config.feedback_plateau_patience
        )

        # Phase 2: Generate mutations for each island (parallel, semaphore-bounded)
        # Per-island temperature differentiation: spread islands across
        # the temperature spectrum so they explore at different intensities.
        # Island 0 gets +offset (more exploratory), last island gets -offset.
        _evolution_guidance = feedback.get_guidance()
        _mutation_sem = asyncio.Semaphore(config.max_concurrent_mutations)
        _island_temp_offset = 0.1 if config.n_islands > 1 else 0.0
        island_temps = []
        for i in range(config.n_islands):
            offset = _island_temp_offset * (1.0 - 2.0 * i / max(config.n_islands - 1, 1))
            island_temps.append(max(0.05, min(temperature + offset, 1.2)))
        mutation_tasks = []
        # Pre-select model per island based on its temperature
        island_models = [config.select_mutation_model(t) for t in island_temps]
        _update_status("mutate", models="/".join(sorted(set(island_models))))
        for island_id in range(config.n_islands):
            mutation_tasks.append(
                _generate_candidate(
                    db, island_id, guard, guard_inputs, config,
                    island_temps[island_id], iteration,
                    evolution_guidance=_evolution_guidance,
                    mutation_model=island_models[island_id],
                    semaphore=_mutation_sem,
                    plateau_hint=_plateau_hint_active,
                )
            )

        candidates = await asyncio.gather(*mutation_tasks)

        # codex #8: capture per-island effective model + temperature so history
        # records the *actual* model used after parent-aware override, not the
        # pre-selected default from island_models.
        island_effective_models: dict[int, str] = {}
        island_effective_temps: dict[int, float] = {}
        for _iid, (_c, _p, _si) in enumerate(candidates):
            island_effective_models[_iid] = _si.get("effective_model", island_models[_iid])
            island_effective_temps[_iid] = _si.get("effective_temperature", island_temps[_iid])

        # Phase 3: Compile and prepare candidates
        _update_status("compile")
        eval_tasks = []
        for island_id, (code, parent, status_info) in enumerate(candidates):
            if code is None:
                history.append({
                    "iteration": iteration, "island": island_id,
                    "progress_pct": round(progress_pct, 1),
                    "status": status_info["status"],
                    "reason": status_info.get("reason", ""),
                    "cascade_stage": 0,
                    "temperature": island_effective_temps[island_id],
                    "mutation_model": island_effective_models[island_id],
                })
                continue

            try:
                compress_fn = compile_compressor(code)
            except Exception as e:
                history.append({
                    "iteration": iteration, "island": island_id,
                    "progress_pct": round(progress_pct, 1),
                    "status": "compile_failed",
                    "reason": str(e), "cascade_stage": 0,
                    "temperature": island_effective_temps[island_id],
                    "mutation_model": island_effective_models[island_id],
                })
                continue

            eval_tasks.append((
                island_id, code, parent, compress_fn,
                cascade_evaluate_async(
                    compress_fn, iter_samples, config, cascade_cfg,
                    iteration=iteration,
                    total_iterations=n_iter,
                    population_best_acc=db.population_best_acc(),
                ),
            ))

        # Phase 4: Cascade evaluation (parallel, the slow part)
        _update_status("evaluate", candidates=len(eval_tasks))
        if eval_tasks:
            eval_results = await asyncio.gather(
                *[t[4] for t in eval_tasks], return_exceptions=True
            )

            for (island_id, code, parent, compress_fn), eval_result in zip(
                [(t[0], t[1], t[2], t[3]) for t in eval_tasks], eval_results
            ):
                if isinstance(eval_result, Exception):
                    history.append({
                        "iteration": iteration, "island": island_id,
                        "progress_pct": round(progress_pct, 1),
                        "status": "eval_error",
                        "reason": str(eval_result),
                        "cascade_stage": 0,
                        "temperature": island_effective_temps[island_id],
                        "mutation_model": island_effective_models[island_id],
                    })
                    continue

                status, avg_result, artifact = eval_result

                if status != "ok":
                    history.append({
                        "iteration": iteration, "island": island_id,
                        "progress_pct": round(progress_pct, 1),
                        "status": status,
                        "reason": artifact.improvement_hint if artifact else "",
                        "cascade_stage": int(status[-1]) if status[-1].isdigit() else 0,
                        "temperature": island_effective_temps[island_id],
                        "mutation_model": island_effective_models[island_id],
                    })
                    if parent and artifact:
                        parent.artifact = artifact
                    continue

                # Fitness
                fitness = compute_fitness(avg_result, fitness_cfg)

                # Behavior
                test_text = train_samples[0].text
                try:
                    test_compressed = compress_fn(test_text)
                except Exception:
                    test_compressed = ""
                behavior = ProgramDatabase.get_behavior(avg_result, test_text, test_compressed)

                # reaches the archive, score it on the unfiltered QA subset
                # and reject regressions beyond the lenient Δ threshold. The
                # gate runs even for summary-dominant candidates so we catch
                # "summary gains paid for by 3of3 QA drops." No-op when gate
                # is disabled or subset missing.
                _gate_passed, _gate_delta, _gate_n = await _admission_gate_check(compress_fn)
                if not _gate_passed:
                    history.append({
                        "iteration": iteration, "island": island_id,
                        "progress_pct": round(progress_pct, 1),
                        "status": "rejected_utility_gate",
                        "reason": (
                            f"qa_delta_acc={_gate_delta:+.3f} < "
                            f"{config.admission_gate_delta_threshold:+.3f} "
                            f"on n={_gate_n}"
                        ),
                        "cascade_stage": 4,
                        "temperature": island_effective_temps[island_id],
                        "mutation_model": island_effective_models[island_id],
                    })
                    continue

                # Insert into island
                program = Program(
                    id=str(uuid.uuid4())[:12],
                    code=code,
                    metrics=avg_result,
                    fitness=fitness,
                    behavior=behavior,
                    parent_id=parent.id if parent else "seed",
                    generation=(parent.generation + 1) if parent else 0,
                    artifact=artifact,
                    timestamp=time.time(),
                    island_id=island_id,
                )
                inserted = db.add(program, island_id=island_id)

                # trigger. program.fitness may have been re-scored per-bank by
                # db.add(), which is the score we want to compare.
                if (
                    inserted
                    and program.fitness
                    > _seed_fit_snapshot + config.shadow_strong_admit_threshold
                ):
                    _strong_admit_pending = True

                # Only include scalar metrics in history (exclude nested
                # per-task sub-averages like _qa_avg, _summary_avg).
                _scalar_metrics = {
                    k: v for k, v in avg_result.items()
                    if isinstance(v, (int, float, str, bool))
                }
                # Prefixed aliases so downstream analysis can unambiguously
                # split mix / qa_train / summary without key collisions.
                _mix_aliases = {
                    "mix_acc": avg_result.get("normalized_acc", 0.0),
                    "mix_comp": avg_result.get("s_len", 1.0),
                    "mix_delta": avg_result.get("delta_to_full", 0.0),
                    "mix_evt": avg_result.get("event_retention", 0.0),
                }
                _qa_row = avg_result.get("_qa_avg") or {}
                _sum_row = avg_result.get("_summary_avg") or {}
                _qa_aliases = {
                    f"qa_train_{_k}": _v
                    for _k, _v in (
                        ("acc", _qa_row.get("normalized_acc")),
                        ("comp", _qa_row.get("s_len")),
                        ("delta", _qa_row.get("delta_to_full")),
                    )
                    if _v is not None
                }
                _sum_aliases = {
                    f"summary_{_k}": _v
                    for _k, _v in (
                        ("rouge", _sum_row.get("normalized_acc")),
                        ("bert", _sum_row.get("bertscore_f1")),
                        ("bert_full", _sum_row.get("bertscore_f1_full")),
                        ("halluc", _sum_row.get("entity_halluc_rate")),
                        ("comp", _sum_row.get("s_len")),
                    )
                    if _v is not None
                }
                history.append({
                    "iteration": iteration, "island": island_id,
                    "progress_pct": round(progress_pct, 1),
                    "status": "ok", "inserted": inserted,
                    "fitness": fitness,
                    "search_score": fitness,  # V2 alias: fitness drives search only
                    "bank_id": program.bank_id,
                    "benchmark_status": program.benchmark_status,
                    "shadow_overall_delta": program.shadow_overall_delta,
                    "shadow_iter": program.shadow_iter,
                    "coverage": db.coverage(),
                    "generation": program.generation,
                    "temperature": island_effective_temps[island_id],
                    "mutation_model": island_effective_models[island_id],
                    **_scalar_metrics,
                    **_mix_aliases,
                    **_qa_aliases,
                    **_sum_aliases,
                })

        # Phase 5: update status after all candidates processed
        _update_status("done")

        # Per-iteration summary — printed every 5 iterations (+ first/last)
        # to keep logs readable on long runs. Shows per-task breakdown when
        # the batch is mixed (dual-task).
        bp = db.best_program
        _is_print_iter = (
            iteration == 0
            or iteration == n_iter - 1
            or (iteration + 1) % 5 == 0
        )
        if _is_print_iter and bp and bp.metrics:
            m = bp.metrics
            # Per-receiver accuracy breakdown
            _recv_accs = []
            for _rk in config.receiver_models if config.enable_multi_receiver else [config.proxy_model]:
                _rk_acc = m.get(f"receiver_{_rk}_acc", None)
                if _rk_acc is not None:
                    _recv_accs.append(f"{_rk}={_rk_acc:.2f}")
            _recv_str = f" recv=[{','.join(_recv_accs)}]" if _recv_accs else ""
            # Per-task sub-averages (populated for mixed QA+summary batches)
            _qa_avg = m.get("_qa_avg")
            _sum_avg = m.get("_summary_avg")
            print(f"  [iter {iteration}] fit={bp.fitness:.3f} mix_acc={m.get('normalized_acc',0):.3f} "
                  f"mix_comp={m.get('s_len',1):.1f}x mix_evt={m.get('event_retention',0):.2f} "
                  f"mix_delta={m.get('delta_to_full',0):+.2f} hall={m.get('hallucination_score',0):.2f} "
                  f"arch={len(db.grid)}{_recv_str}")
            if _qa_avg is not None:
                print(f"    qa_train : acc={_qa_avg.get('normalized_acc',0):.3f} "
                      f"comp={_qa_avg.get('s_len',1):.1f}x "
                      f"delta={_qa_avg.get('delta_to_full',0):+.2f}")
            if _sum_avg is not None:
                print(f"    summary  : rouge={_sum_avg.get('normalized_acc',0):.3f} "
                      f"bert={_sum_avg.get('bertscore_f1',0):.3f} "
                      f"halluc={_sum_avg.get('entity_halluc_rate',0):.2f} "
                      f"comp={_sum_avg.get('s_len',1):.1f}x "
                      f"bert_full={_sum_avg.get('bertscore_f1_full',0):.3f}")

        # V2 controller: record search progress, then check whether the mode
        # should switch. apply_mode mutates fitness_cfg in place so the next
        # iter's evaluation uses the new knobs.
        _search_history_for_controller.append({
            "iteration": iteration,
            "best_fitness": float(db.best_program.fitness) if db.best_program else None,
        })
        _switch = (
            _controller.decide(
                iteration, _shadow_history, _search_history_for_controller,
            )
            if config.controller_mode_switching_enabled
            else None
        )
        if _switch is not None:
            _old_mode, _new_mode, _reason = _switch
            _preset = _apply_mode(_new_mode, fitness_cfg)
            print(
                f"[Controller] iter={iteration} switch {_old_mode.value}"
                f"→{_new_mode.value} (T_qa={_preset.T_qa:.2f}, "
                f"slope={_preset.compression_slope:.2f}) reason={_reason}",
                flush=True,
            )
            history.append({
                "iteration": iteration, "island": -4,
                "status": "mode_switch",
                "from": _old_mode.value, "to": _new_mode.value,
                "reason": _reason,
                "T_qa": _preset.T_qa,
                "compression_slope": _preset.compression_slope,
                "temperature": 0.0,
                "mutation_model": "controller",
            })

        # trigger. Independent of early-stopping — always on when feedback is
        # enabled. Reset when feedback fired this iteration so patience counts
        # from the LAST intervention, not from the last improvement.
        _plateau_current_best = db.best_program.fitness if db.best_program else float("-inf")
        if _plateau_current_best > _plateau_best_fit + config.feedback_plateau_min_delta:
            _plateau_best_fit = _plateau_current_best
            _plateau_stuck_iters = 0
        else:
            _plateau_stuck_iters += 1
        if _feedback_reason == "plateau":
            # We just fired a plateau feedback this iter — let the new
            # guidance take effect before accruing patience again.
            _plateau_stuck_iters = 0

        # Early stopping check
        if config.early_stopping_patience > 0:
            current_best = db.best_program.fitness if db.best_program else float("-inf")
            if current_best > _best_fitness_so_far + config.early_stopping_min_delta:
                _best_fitness_so_far = current_best
                _patience_counter = 0
            else:
                _patience_counter += 1
            if _patience_counter >= config.early_stopping_patience:
                print(f"[Evolve] Early stopping at iter={iteration} ({progress_pct:.0f}%) — "
                      f"no improvement for {_patience_counter} iterations "
                      f"(best fitness={_best_fitness_so_far:.4f})")
                if config.save_dir:
                    ckpt.save(iteration, db, history, evolution_guidance=feedback.get_guidance())
                break

        # Periodic validation on held-out set (detect overfitting)
        if (val_samples and config.validation_interval > 0
                and (iteration + 1) % config.validation_interval == 0):
            _update_status("validate")

            # V11 per-bank validation. When per_bank_fitness_enabled, validate
            # each bank's current best so we can see which bank (if any) is
            # overfitting. Falls back to global best for V10.
            _per_bank = bool(getattr(config, "per_bank_fitness_enabled", False))
            _val_targets: list[tuple[str, Any]] = []
            if _per_bank and hasattr(db, "banks"):
                for _bank_name, _bank in db.banks.items():
                    if _bank.best_program is not None:
                        _val_targets.append((_bank_name, _bank.best_program))
                if not _val_targets and db.best_program is not None:
                    _val_targets.append(("best", db.best_program))
            elif db.best_program is not None:
                _val_targets.append(("best", db.best_program))

            for _label, best in _val_targets:
                try:
                    val_fn = compile_compressor(best.code)
                    _, val_avg, _ = await cascade_evaluate_async(
                        val_fn, val_samples, config, cascade_cfg,
                        iteration=iteration, total_iterations=n_iter,
                        population_best_acc=db.population_best_acc(),
                    )
                    if val_avg:
                        train_acc = best.metrics.get("normalized_acc", 0)
                        val_acc = val_avg.get("normalized_acc", 0)
                        gap = train_acc - val_acc
                        # Record iter-0 baseline once per bank/target.
                        if _label not in _val_iter0_baseline:
                            _val_iter0_baseline[_label] = val_acc
                        val_delta0 = val_acc - _val_iter0_baseline[_label]
                        print(f"[Validation:{_label}] iter={iteration} "
                              f"({progress_pct:.0f}%) "
                              f"train_acc={train_acc:.3f} val_acc={val_acc:.3f} "
                              f"gap={gap:+.3f} "
                              f"val_delta_vs_iter0={val_delta0:+.3f}"
                              f"{' ⚠ OVERFITTING' if gap > 0.15 else ''}")
                        history.append({
                            "iteration": iteration, "island": -1,
                            "progress_pct": round(progress_pct, 1),
                            "status": "validation",
                            "bank": _label,
                            "val_normalized_acc": val_acc,
                            "val_event_retention": val_avg.get("event_retention", 0),
                            "val_embedding_sim": val_avg.get("embedding_similarity", 0),
                            "train_val_gap": gap,
                            "val_delta_vs_iter0": val_delta0,
                            "temperature": temperature,
                            "mutation_model": "validation",
                        })
                except Exception as e:
                    print(f"[Validation:{_label}] Failed: {e}")

        # Checkpoint
        if config.save_dir and (iteration + 1) % config.checkpoint_interval == 0:
            _update_status("checkpoint")
            ckpt.save(iteration, db, history, evolution_guidance=feedback.get_guidance())

        # Plan Y v2: unfiltered QA utility eval at its own cadence.
        if (config.unfiltered_eval_interval > 0
                and (iteration + 1) % config.unfiltered_eval_interval == 0):
            await _maybe_run_unfiltered_eval(iteration)

        # V2 shadow benchmark: fixed-manifest eval on cadence or best-update.
        await _maybe_run_shadow_eval(iteration)

    # Final save + final utility eval on the best compressor.
    if config.save_dir:
        ckpt.save(n_iter - 1, db, history, evolution_guidance=feedback.get_guidance())
    await _maybe_run_unfiltered_eval(n_iter - 1, is_final=True)
    # Force a final shadow snapshot so save_best_compressors has a fresh
    # benchmark_status to filter on — cadence may have left the best
    # unevaluated if the global-best was updated on the very last iter.
    await _maybe_run_shadow_eval(n_iter - 1)

    best = db.best_program
    if best:
        print(f"\n[Evolve] Best program: fitness={best.fitness:.3f}, metrics={best.metrics}")

    return db, pd.DataFrame(history)


async def _generate_candidate(
    db: ProgramDatabase,
    island_id: int,
    guard: MutationGuard,
    guard_inputs: list[str],
    config: Config,
    temperature: float,
    iteration: int,
    evolution_guidance: str = "",
    mutation_model: str = "weak",
    semaphore: Optional[asyncio.Semaphore] = None,
    plateau_hint: bool = False,
) -> tuple[Optional[str], Optional[Program], dict]:
    """Generate and validate a single mutation candidate for an island.

    Returns: (mutated_code_or_None, parent_or_None, status_info)
    """
    parent, top_inspirations, diverse_inspirations = db.sample(
        island_id=island_id, num_inspirations=2, num_diverse=2,
    )
    # Use diverse seeds: each island starts from a different strategy
    _seed_codes = get_seed_codes()
    if parent:
        parent_code = parent.code
    elif _seed_codes:
        parent_code = _seed_codes[island_id % len(_seed_codes)]
    else:
        parent_code = SEED_COMPRESSOR_CODE
    # Parent metrics + shadow snapshot: pull the frozen-manifest numbers off
    # the Program into a `_shadow` sub-dict so build_diff_prompt can show the
    # Validation Snapshot block. Without this the block silently empties.
    parent_metrics = dict(parent.metrics) if parent and parent.metrics else None
    if parent is not None and parent_metrics is not None:
        _shadow_fields = {
            "shadow_overall_delta": parent.shadow_overall_delta,
            "shadow_3of3_delta": parent.shadow_3of3_delta,
            "shadow_2of3_delta": parent.shadow_2of3_delta,
            "shadow_1of3_delta": parent.shadow_1of3_delta,
            "shadow_0of3_delta": parent.shadow_0of3_delta,
            "shadow_summary_rouge": parent.shadow_summary_rouge,
            "shadow_summary_bert": parent.shadow_summary_bert,
            "shadow_iter": parent.shadow_iter,
            "benchmark_status": parent.benchmark_status,
        }
        if any(v is not None for v in _shadow_fields.values()):
            parent_metrics["_shadow"] = _shadow_fields
    parent_artifact = parent.artifact if parent else None

    # Collect all programs from the archive for adaptive strategy hints
    all_archive_programs = [p for island in db.islands for p in island.grid.values()]

    # codex #8: parent-aware mutation intensity.
    # A precious high-fitness parent should be refined conservatively
    # (strong/medium model, low temperature) while a mediocre parent can
    # absorb cheaper exploratory weak-model edits.
    #
    # codex bug #5: the threshold is computed by db.precious_parent_threshold(),
    # which derives it from a quantile of the live archive — NOT from the
    # static admission_fitness_floor. This decouples archive admission policy
    # from parent-aware mutation intensity, so mixed QA/summary fitness scales
    # don't break the precious-parent path.
    effective_temperature = temperature
    effective_model = mutation_model
    if parent is not None:
        precious_threshold = db.precious_parent_threshold()
        if parent.fitness >= precious_threshold:
            # Cap temperature so the prompt asks for a refinement, not a rewrite.
            effective_temperature = min(temperature, 0.30)
            # Force strong/medium (skip weak entirely). Strong wins 60% of the time.
            effective_model = (
                config.strong_mutator if random.random() < 0.6
                else config.medium_mutator
            )

    # Run mutation (may involve LLM call, so run in executor to not block)
    # Semaphore bounds concurrent API calls to config.max_concurrent_mutations
    async def _do_mutate():
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            lambda: llm_mutate(
                parent_code=parent_code,
                parent_metrics=parent_metrics,
                artifact=parent_artifact,
                top_programs=top_inspirations or (db.top_programs(3) if db.grid else None),
                diverse_programs=diverse_inspirations or None,
                all_programs=all_archive_programs or None,
                config=config,
                temperature=effective_temperature,
                evolution_guidance=evolution_guidance,
                mutation_model=effective_model,
                plateau_hint=plateau_hint,
            ),
        )

    if semaphore is not None:
        async with semaphore:
            mutated_code = await _do_mutate()
    else:
        mutated_code = await _do_mutate()

    status_info: dict = {
        "status": "ok",
        "effective_model": effective_model,
        "effective_temperature": effective_temperature,
    }
    # Validate
    valid, reason = guard.validate(mutated_code, guard_inputs)
    if not valid:
        status_info.update({"status": "rejected", "reason": f"guard: {reason}"})
        return None, parent, status_info

    return mutated_code, parent, status_info


# ---------------------------------------------------------------------------
# Sync wrapper
# ---------------------------------------------------------------------------

def evolve(
    samples: list[EvalSample],
    config: Optional[Config] = None,
    fitness_cfg: FitnessConfig = FitnessConfig(),
    cascade_cfg: CascadeConfig = CascadeConfig(),
    resume: bool = True,
    unfiltered_samples: Optional[list[EvalSample]] = None,
    validation_samples: Optional[list[EvalSample]] = None,
) -> tuple[ProgramDatabase, pd.DataFrame]:
    """Synchronous wrapper for the async evolution loop."""
    cfg = config or Config()
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(
                asyncio.run,
                evolve_async(
                    samples, cfg, fitness_cfg, cascade_cfg, resume,
                    unfiltered_samples=unfiltered_samples,
                    validation_samples=validation_samples,
                ),
            ).result()
    return asyncio.run(evolve_async(
        samples, cfg, fitness_cfg, cascade_cfg, resume,
        unfiltered_samples=unfiltered_samples,
        validation_samples=validation_samples,
    ))
