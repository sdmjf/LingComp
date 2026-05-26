"""Evaluation pipeline: 3-layer architecture with comprehension-based retention.

Layer 1 — Task Accuracy:  Can the Receiver LLM answer correctly from compressed text?
Layer 2 — Comprehension:  LLM decodes compressed text → spaCy analyzes the decoded output
                          → compare against original structure → information retention
Layer 3 — Confidence:     Log-probability of the Receiver's answer → calibrated confidence

Why Layer 2 uses "LLM decode then spaCy" instead of "spaCy on compressed directly":
  - Compressed text may contain symbols (∵, ↑, M) that spaCy cannot parse
  - Evolution may invent new abbreviations that no fuzzy-match dict can cover
  - What matters is not "can a regex find 'budget' in the compressed text" but
    "does the LLM understand that budget information is present"
  - By asking the LLM to decode first, we measure what the LLM *actually understood*,
    which is the true objective of compression
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import random
import re
import subprocess
import sys
import traceback as tb
from typing import Callable, Optional

import numpy as np

from evolve_compressor_mb.config import Config
from evolve_compressor_mb.data_types import (
    Artifact, CascadeConfig, EvalResult, EvalSample,
    safe_token_len, CompositeWeights,
)
from evolve_compressor_mb.llm_interface import (
    call_llm_async, call_llm_with_logprobs_async,
)
from evolve_compressor_mb.scoring import (
    build_prompt, build_comprehension_prompt, build_comprehension_prompt_v2,
    infer_scoring_method, score_response,
    normalize_logprob, compute_composite_score, score_llm_judge,
    DEFAULT_COMPOSITE_WEIGHTS,
)
from evolve_compressor_mb.structure_extraction import (
    extract_structure, score_event_retention,
)
from evolve_compressor_mb.embedding import semantic_similarity, compute_baseline

# Alias for dual comprehension prompt
_build_comprehension_prompt_v2 = build_comprehension_prompt_v2


# ---------------------------------------------------------------------------
# Anchor cache: full-text baseline + full-text structure (thread-safe)
# ---------------------------------------------------------------------------
_anchor_cache: dict[str, tuple[float, str]] = {}
_structure_cache: dict[str, object] = {}  # sample_id → ExtractedStructure
_cache_lock: Optional[asyncio.Lock] = None  # lazily initialized
_hint_sentence_splitter = None


def _sample_text_fingerprint(sample: EvalSample) -> str:
    """Stable fingerprint so cache entries don't leak across datasets/runs."""
    return hashlib.md5(sample.text.encode("utf-8")).hexdigest()[:12]


def _anchor_cache_key(sample: EvalSample, model: str) -> str:
    return f"{sample.sample_id}@{_sample_text_fingerprint(sample)}@{model}"


def _logprob_cache_key(sample: EvalSample, model: str) -> str:
    return f"_logprob_{sample.sample_id}@{_sample_text_fingerprint(sample)}@{model}"


def _structure_cache_key(sample: EvalSample) -> str:
    return f"{sample.sample_id}@{_sample_text_fingerprint(sample)}"


def _split_hint_sentences(text: str) -> list[str]:
    """Split hint text into sentences using spaCy sentencizer.

    If spaCy is not installed, attempt to install it automatically so we avoid
    regex-based sentence splitting for diagnostic hints.
    """
    if not text or not text.strip():
        return []

    global _hint_sentence_splitter
    if _hint_sentence_splitter is None:
        try:
            import spacy
        except Exception:
            try:
                subprocess.check_call([sys.executable, "-m", "pip", "install", "spacy"])
                import spacy
            except Exception as e:
                raise RuntimeError(
                    "spaCy is required for hint sentence splitting and auto-install failed"
                ) from e

        nlp = spacy.blank("en")
        if "sentencizer" not in nlp.pipe_names:
            nlp.add_pipe("sentencizer")
        _hint_sentence_splitter = nlp

    doc = _hint_sentence_splitter(text.strip())
    return [sent.text.strip() for sent in doc.sents if sent.text.strip()]


def _get_cache_lock() -> asyncio.Lock:
    """Get or create the cache lock (must be called inside a running event loop)."""
    global _cache_lock
    if _cache_lock is None:
        _cache_lock = asyncio.Lock()
    return _cache_lock


async def precompute_anchors_async(
    samples: list[EvalSample],
    config: Config,
):
    """Pre-compute full-text baselines and structure extraction (parallel, thread-safe).

    When multi-receiver is enabled, precomputes anchors for all active receiver models
    so that each receiver's full-text baseline is cached before the evolution loop.
    """
    lock = _get_cache_lock()

    # Precompute anchors for every active receiver model
    active_receivers = config.get_active_receivers()

    async def _compute_one_for_model(sample: EvalSample, model: str):
        method = infer_scoring_method(sample)
        prompt_full = build_prompt(sample.text, sample)
        response_full = await call_llm_async(prompt_full, model=model, config=config)
        # Summary task: ref is the source text (we measure compression fidelity
        # to the source, not summarization quality vs a gold summary).
        _ref = sample.text if sample.task == "summary" else sample.answer
        s_acc_full = score_response(response_full, _ref, method, config)

        async with lock:
            _anchor_cache[_anchor_cache_key(sample, model)] = (float(s_acc_full), response_full)
            structure_key = _structure_cache_key(sample)
            if structure_key not in _structure_cache:
                _structure_cache[structure_key] = extract_structure(sample.text)

    sem = asyncio.Semaphore(config.max_concurrent_evals)

    async def _limited(sample, model):
        async with sem:
            key = _anchor_cache_key(sample, model)
            async with lock:
                already_cached = key in _anchor_cache
            if not already_cached:
                await _compute_one_for_model(sample, model)

    tasks = [
        _limited(s, m)
        for s in samples
        for m in active_receivers
    ]
    await asyncio.gather(*tasks)

    # Compute embedding baseline from random sample pairs (once)
    if config.enable_embedding_similarity:
        all_texts = [s.text for s in samples]
        baseline = compute_baseline(all_texts, n_pairs=min(50, len(all_texts) * 2))
        print(f"[Embedding Baseline] {baseline:.3f} (random pair similarity)")

    receiver_label = (
        f"receivers=[{', '.join(active_receivers)}]"
        if config.enable_multi_receiver and len(active_receivers) > 1
        else f"receiver={active_receivers[0]}"
    )
    print(f"[Anchor Cache] {len(_anchor_cache)} entries cached, "
          f"{len(_structure_cache)} structures extracted. ({receiver_label})")


def precompute_anchors(samples: list[EvalSample], config: Optional[Config] = None):
    """Sync wrapper for anchor precomputation."""
    cfg = config or Config()
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop and loop.is_running():
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(asyncio.run, precompute_anchors_async(samples, cfg)).result()
    else:
        asyncio.run(precompute_anchors_async(samples, cfg))


# ---------------------------------------------------------------------------
# Single evaluation (async) — 3-layer architecture
# ---------------------------------------------------------------------------

def _build_eval_meta(task: str, task_cfg) -> dict | None:
    """Build the meta dict for EvalResult.

    Currently only tags the task type so compute_fitness can dispatch to
    _fitness_qa / _fitness_summary in data_types.py. (Per-task fitness
    thresholds now live on FitnessConfig directly — see T_qa / T_summary —
    so there's nothing else to propagate here.)
    """
    return {"_task_type": task}


async def evaluate_dual_path_async(
    compress_fn: Callable[[str], str],
    sample: EvalSample,
    config: Config,
    comp_model_key: str,
) -> EvalResult:
    """Dual-path QA evaluation (2026-04-21).

    Measures information preservation via TWO paths on a single sample:
      - direct: receiver (config.proxy_model) answers from compressed text.
      - reconstruct: reconstruct_async (comp_model_key) expands compressed →
        receiver answers from reconstructed text.

    Fitness signal = min(direct_qa_acc, reconstruct_qa_acc) (stored in s_acc).
    Both raw accs are stashed in meta for downstream consumers.

    This function deliberately skips layer 2/3 (retention, logprobs) — those
    remain available via `evaluate_async` for legacy paths. BERTScore / ROUGE
    retention on `reconstructed vs original` can be added to meta by the
    cascade layer if desired.

    Summary-specific logic is skipped; caller should filter to QA samples.
    """
    from run_experiment_mb import reconstruct_async  # late import: avoids cycle

    method = infer_scoring_method(sample)
    artifact = Artifact()

    # ---- compression ----
    orig_word_count = len(sample.text.split())
    min_words = config.min_compressed_words(orig_word_count)
    try:
        compressed = compress_fn(sample.text)
        if not compressed or (min_words > 0 and len(compressed.split()) < min_words):
            compressed = " ".join(sample.text.split()[:config.fallback_words])
            artifact.stderr += f"Compression too short (< {min_words} words), used fallback.\n"
    except Exception as e:
        compressed = " ".join(sample.text.split()[:config.fallback_words])
        artifact.stderr += f"Compression failed: {e}\n"
        artifact.traceback = tb.format_exc()
    artifact.compressed_samples.append((sample.text[:200], compressed[:200]))

    orig_tokens = safe_token_len(sample.text)
    comp_tokens = safe_token_len(compressed)
    s_len = orig_tokens / max(comp_tokens, 1)

    # ---- Path A: direct QA on compressed ----
    prompt_direct = build_prompt(compressed, sample)
    # v3 two-stage scoring: logprob (p_gold) for ranking, argmax_correct for gate.
    direct_acc = None
    direct_argmax = None
    resp_direct = ""
    if sample.task == "qa" and os.environ.get("ENABLE_LOGPROB_SCORING", "0") == "1":
        try:
            from openevolve_based_gpu.logprob_scoring import score_qa_any_backend
            direct_acc, direct_argmax = await score_qa_any_backend(
                sample, compressed, config.proxy_model, prefer_logprob=True
            )
            resp_direct = f"[logprob:{direct_acc:.3f} argmax:{int(direct_argmax)}]"
        except Exception:
            direct_acc = None  # fall through to legacy
    if direct_acc is None:
        resp_direct = await call_llm_async(
            prompt_direct, model=config.proxy_model, config=config
        )
        direct_acc = score_response(resp_direct, sample.answer, method, config)
        # Binary fallback: argmax correctness == binary score (both 0 or 1)
        direct_argmax = float(direct_acc)
    # (current `direct_acc`) becomes the parallel REFERENCE metric. Skip
    # judge for MC samples (judge ≡ EM for 4-choice letters) and for the
    # legacy logprob path (resp_direct there is a pseudo-string
    # "[logprob:X argmax:Y]" not a real answer — judge would always say no).
    # (not USE_LOCAL_GPU=1). Default off — judge runs on every ext-QA call.
    direct_acc_f1 = float(direct_acc)
    if (sample.task == "qa" and not sample.options
            and os.environ.get("ENABLE_LOGPROB_SCORING", "0") != "1"):
        from evolve_compressor_mb.scoring import score_llm_judge_binary_async
        try:
            direct_judge = await score_llm_judge_binary_async(
                candidate=resp_direct,
                reference=str(sample.answer),
                question=sample.question,
                config=config,
            )
        except Exception as exc:
            # Judge endpoint failed — fall back to F1 so a transient outage
            # does not zero out fitness for the whole batch.
            print(
                f"  [llm-judge] direct failed ({type(exc).__name__}: {exc}); "
                f"falling back to F1={direct_acc_f1:.3f}",
                flush=True,
            )
            direct_judge = direct_acc_f1
        direct_acc = direct_judge          # primary fitness signal switches to judge
        direct_argmax = direct_judge       # gate signal also uses judge

    # ---- Path B: reconstruct → QA on reconstructed ----
    reconstructed = await reconstruct_async(
        compressed,
        comp_model_key=comp_model_key,
        temperature=config.reconstruct_temperature,
    )
    if not reconstructed or not reconstructed.strip():
        reconstructed = compressed  # degrade gracefully
    # Build prompt with reconstructed text AS IF it were the context
    recon_sample = EvalSample(
        sample_id=sample.sample_id, text=reconstructed, question=sample.question,
        answer=sample.answer, task=sample.task, options=sample.options,
    )
    prompt_recon = build_prompt(reconstructed, recon_sample)
    # v3 two-stage scoring: same routing for reconstruction path
    recon_acc = None
    recon_argmax = None
    resp_recon = ""
    if sample.task == "qa" and os.environ.get("ENABLE_LOGPROB_SCORING", "0") == "1":
        try:
            from openevolve_based_gpu.logprob_scoring import score_qa_any_backend
            recon_acc, recon_argmax = await score_qa_any_backend(
                recon_sample, reconstructed, config.proxy_model, prefer_logprob=True
            )
            resp_recon = f"[logprob:{recon_acc:.3f} argmax:{int(recon_argmax)}]"
        except Exception:
            recon_acc = None
    if recon_acc is None:
        resp_recon = await call_llm_async(
            prompt_recon, model=config.proxy_model, config=config
        )
        recon_acc = score_response(resp_recon, sample.answer, method, config)
        recon_argmax = float(recon_acc)
    # Same dual-metric handling for the reconstruct path: judge as primary,
    # F1 as parallel reference. Same guards as direct path (skip on MC + GPU).
    recon_acc_f1 = float(recon_acc)
    if (sample.task == "qa" and not sample.options
            and os.environ.get("ENABLE_LOGPROB_SCORING", "0") != "1"):
        from evolve_compressor_mb.scoring import score_llm_judge_binary_async
        try:
            recon_judge = await score_llm_judge_binary_async(
                candidate=resp_recon,
                reference=str(sample.answer),
                question=sample.question,
                config=config,
            )
        except Exception as exc:
            print(
                f"  [llm-judge] recon failed ({type(exc).__name__}: {exc}); "
                f"falling back to F1={recon_acc_f1:.3f}",
                flush=True,
            )
            recon_judge = recon_acc_f1
        recon_acc = recon_judge
        recon_argmax = recon_judge

    min_acc = min(direct_acc, recon_acc)

    return EvalResult(
        sample_id=sample.sample_id,
        receiver=config.proxy_model,
        task=sample.task,
        compressed_text=compressed,
        raw_response=resp_direct,
        raw_response_full=resp_recon,
        s_acc=min_acc,
        s_acc_full=direct_acc,
        s_len=float(s_len),
        comp_token_frac=float(comp_tokens / max(orig_tokens, 1)),
        normalized_acc=min_acc,
        delta_to_full=0.0,
        artifact=artifact,
        meta={
            "_dual_path": True,
            "direct_qa_acc": float(direct_acc),               # PRIMARY metric (judge for ext, EM for MC)
            "reconstruct_qa_acc": float(recon_acc),
            "min_qa_acc": float(min_acc),
            # v3 two-stage: argmax correctness per sample (0.0 or 1.0), used
            # as the Stage 1 gate signal in fitness_hook.score() after
            # averaging across samples + receivers.
            "direct_argmax_correct": float(direct_argmax or 0.0),
            "reconstruct_argmax_correct": float(recon_argmax or 0.0),
            # SQuAD/LongBench token-F1; for MC it's the same as direct_qa_acc.
            "direct_qa_acc_f1": float(direct_acc_f1),
            "reconstruct_qa_acc_f1": float(recon_acc_f1),
            "comp_model_used": comp_model_key,
            "compressed_preview": compressed[:200],
            "reconstructed_preview": reconstructed[:200],
        },
    )


async def evaluate_async(
    compress_fn: Callable[[str], str],
    sample: EvalSample,
    config: Config,
) -> EvalResult:
    """Evaluate a compressor on a single sample using the 3-layer architecture.

    Layer 1: Task accuracy (Receiver answers question from compressed text)
    Layer 2: Comprehension retention (LLM decodes → spaCy compares to original)
    Layer 3: Confidence (log-probability of the answer)
    """
    method = infer_scoring_method(sample)
    task_cfg = config.get_task_config(sample.task)
    artifact = Artifact()

    # ========== COMPRESSION ==========
    orig_word_count = len(sample.text.split())
    min_words = config.min_compressed_words(orig_word_count)
    try:
        compressed = compress_fn(sample.text)
        if not compressed or (min_words > 0 and len(compressed.split()) < min_words):
            compressed = " ".join(sample.text.split()[:config.fallback_words])
            artifact.stderr += f"Compression too short (< {min_words} words), used fallback.\n"
    except Exception as e:
        compressed = " ".join(sample.text.split()[:config.fallback_words])
        artifact.stderr += f"Compression failed: {e}\n"
        artifact.traceback = tb.format_exc()

    artifact.compressed_samples.append((sample.text[:200], compressed[:200]))

    # Compression ratio
    orig_tokens = safe_token_len(sample.text)
    comp_tokens = safe_token_len(compressed)
    s_len = orig_tokens / max(comp_tokens, 1)
    comp_token_frac = comp_tokens / max(orig_tokens, 1)

    # Embedding similarity — computed later on decoded text, not raw compressed
    embedding_sim = 0.0

    # ========== LAYER 1: TASK ACCURACY ==========
    # Summary task: score against source (sample.text) instead of gold summary
    # (sample.answer). We're measuring compression fidelity, not summarization
    # quality. QA still scores against the gold answer letter.
    _layer1_ref = sample.text if sample.task == "summary" else sample.answer

    prompt_compressed = build_prompt(compressed, sample)
    response_compressed = await call_llm_async(
        prompt_compressed, model=config.proxy_model, config=config
    )
    s_acc = score_response(response_compressed, _layer1_ref, method, config)

    # Full-text anchor (from cache, with lock)
    # Cache key includes model name so proxy and full baselines don't collide
    lock = _get_cache_lock()
    _anchor_key = _anchor_cache_key(sample, config.proxy_model)
    async with lock:
        cached = _anchor_cache.get(_anchor_key)
    if cached is not None:
        s_acc_full, response_full = cached
    else:
        prompt_full = build_prompt(sample.text, sample)
        response_full = await call_llm_async(
            prompt_full, model=config.proxy_model, config=config
        )
        s_acc_full = float(score_response(response_full, _layer1_ref, method, config))
        async with lock:
            _anchor_cache[_anchor_key] = (s_acc_full, response_full)

    # Normalized accuracy: compressed / full-text baseline
    # Guard against low-quality anchors: if full-text baseline itself is too low
    # (hard sample or noisy LLM), normalization amplifies noise.
    # In that case, fall back to raw accuracy to avoid rewarding noise.
    # Use per-task anchor threshold (summary typically needs a higher floor than QA)
    #
    # Upper bound is 2.0 (not 1.0): compression may *improve* downstream accuracy
    # by removing distracting or irrelevant content, so normalized_acc > 1.0 is
    # meaningful and should be rewarded rather than clipped away.
    # Cap at 2.0 to prevent extreme outliers from dominating fitness.
    _min_anchor = task_cfg.min_reliable_anchor
    if sample.task == "summary":
        # Summary: no anchor normalization. s_acc is raw ROUGE(decoded, source)
        # after Layer 2 decode below; until then it's ROUGE(receiver_summary_of_
        # compressed, source). response_full / s_acc_full are kept for logging
        # (they reveal the receiver's direct-summarization baseline vs source).
        normalized_acc = float(np.clip(s_acc, 0.0, 1.0))
    elif s_acc_full >= _min_anchor:
        normalized_acc = float(np.clip(s_acc / s_acc_full, 0.0, 2.0))
    else:
        # Anchor unreliable — use raw accuracy directly (no amplification)
        normalized_acc = float(np.clip(s_acc, 0.0, 1.0))
    delta_to_full = float(s_acc - s_acc_full)

    # ========== LAYER 3: CONFIDENCE (log-prob) ==========
    log_prob_score, log_prob_score_full = 0.0, 0.0
    if config.enable_logprob_scoring:
        _, lp_comp = await call_llm_with_logprobs_async(
            prompt_compressed, model=config.proxy_model, config=config
        )
        log_prob_score = normalize_logprob(lp_comp)

        # Full-text logprob baseline (from cache or computed, model-aware)
        lock_lp = _get_cache_lock()
        _lp_cache_key = _logprob_cache_key(sample, config.proxy_model)
        async with lock_lp:
            cached_lp = _anchor_cache.get(_lp_cache_key)
        if cached_lp is not None:
            log_prob_score_full = cached_lp[0]
        else:
            prompt_full_for_lp = build_prompt(sample.text, sample)
            _, lp_full = await call_llm_with_logprobs_async(
                prompt_full_for_lp, model=config.proxy_model, config=config
            )
            log_prob_score_full = normalize_logprob(lp_full)
            async with lock_lp:
                _anchor_cache[_lp_cache_key] = (log_prob_score_full, "")

    # ========== LAYER 2: COMPREHENSION-BASED RETENTION ==========
    event_retention, entity_retention = 1.0, 1.0
    numeric_retention, relation_retention, temporal_retention = 1.0, 1.0, 1.0
    hallucination_score, omission_score = 0.0, 0.0
    # Summary-task fidelity metrics (populated for task=="summary" only)
    bertscore_f1, bertscore_f1_full, entity_halluc_rate = 0.0, 0.0, 0.0
    # BERTScore inputs deferred to cascade-level batch (see _bs_pending below).
    _bs_pending_entry: Optional[dict] = None
    structural_detail = None

    if config.enable_event_scoring:
        # Get pre-extracted structure of the original text (with lock)
        structure_key = _structure_cache_key(sample)
        async with lock:
            orig_structure = _structure_cache.get(structure_key)
        if orig_structure is None:
            orig_structure = extract_structure(sample.text)

        if config.enable_comprehension_eval:
            # ------ LLM comprehension decode → spaCy ------
            # Step 1: Ask LLM to decode/interpret the compressed text
            # Dual prompt: use 2 different phrasings, take the conservative (lower) score
            # This prevents the compressor from gaming a specific prompt pattern
            comprehension_prompt_1 = build_comprehension_prompt(compressed)
            decode_tasks = [
                call_llm_async(comprehension_prompt_1, model=config.comprehension_model, config=config),
            ]
            if config.enable_dual_comprehension:
                comprehension_prompt_2 = _build_comprehension_prompt_v2(compressed)
                decode_tasks.append(
                    call_llm_async(comprehension_prompt_2, model=config.comprehension_model, config=config),
                )

            decode_results = await asyncio.gather(*decode_tasks)

            # Step 1.5: Validate comprehension outputs
            _MIN_DECODE_WORDS = 3
            _REFUSAL_PATTERNS = [
                "cannot understand", "unable to", "doesn't make sense",
                "not enough information", "cannot interpret",
            ]

            def _validate_decode(text):
                if not text or len(text.split()) < _MIN_DECODE_WORDS:
                    return False
                if any(p in text.lower() for p in _REFUSAL_PATTERNS):
                    return False
                return True

            valid_decodes = [d for d in decode_results if _validate_decode(d)]

            if not valid_decodes:
                # All decodes failed
                event_retention = 0.0
                structural_detail = {
                    "method": "comprehension_decode_failed",
                    "entity": {"total": 0, "retained": 0, "rate": 0.0, "missed": []},
                    "numeric": {"total": 0, "retained": 0, "rate": 0.0, "missed": []},
                    "relation": {"total": 0, "retained": 0, "rate": 0.0, "missed": []},
                    "temporal": {"total": 0, "retained": 0, "rate": 0.0, "missed": []},
                    "keyphrase": {"total": 0, "retained": 0, "rate": 0.0, "missed": []},
                    "composite_rate": 0.0,
                }
                artifact.stderr += "Comprehension decode failed (all prompts).\n"
                artifact.improvement_hint += " LLM could not decode compressed text — too aggressive or garbled."
            else:
                # Compare each valid decode against original, take minimum (conservative
                # for retention scoring). Codex review #2: this loop picks the
                # *worst*-retention decode by design — that is what we want for
                # event_retention / hallucination scoring (penalize the weakest
                # interpretation) but the same text is also fed into ROUGE / embedding
                # / judge below. With dual_comprehension off there is only ever one
                # decode so the two roles collapse; the variable is named explicitly
                # ("conservative") so the latent issue is impossible to miss if
                # multiple decodes are turned back on later.
                best_retention = float("inf")
                best_detail = None
                conservative_decoded_structure = None
                _conservative_decoded_text = valid_decodes[0]

                for decoded_text in valid_decodes:
                    decoded_structure = extract_structure(decoded_text)
                    ret, detail = _compare_structures(
                        orig_structure, decoded_structure, sample, compressed
                    )
                    if ret < best_retention:
                        best_retention = ret
                        best_detail = detail
                        conservative_decoded_structure = decoded_structure
                        _conservative_decoded_text = decoded_text

                event_retention = best_retention
                structural_detail = best_detail

                # ---- Hallucination / Omission detection ----
                if config.enable_hallucination_detection and conservative_decoded_structure:
                    h_score, o_score = _detect_hallucination_omission(
                        orig_structure, conservative_decoded_structure
                    )
                    hallucination_score = h_score
                    omission_score = o_score
                    if h_score > 0.3:
                        artifact.improvement_hint += f" Hallucination detected ({h_score:.2f})."
                    if o_score > 0.5:
                        artifact.improvement_hint += f" High omission rate ({o_score:.2f})."

                # ---- Summary: re-score using decoded text ----
                # For summary tasks, ROUGE-L compares the comprehension-decoded
                # text (natural language) against the SOURCE text (sample.text),
                # NOT the gold summary. This measures compression fidelity —
                # "did the compressed text preserve enough source info that the
                # decoded rewrite still matches the source?" — rather than
                # summarization quality. Raw, no anchor normalization.
                if sample.task == "summary" and _conservative_decoded_text:
                    decoded_acc = score_response(_conservative_decoded_text, sample.text, method, config)
                    s_acc = float(decoded_acc)
                    normalized_acc = float(np.clip(s_acc, 0.0, 1.0))
                    delta_to_full = float(s_acc - s_acc_full)

                # ---- Embedding similarity ----
                # Per-task target:
                #   QA      → embedding(decoded, original)  : measures comprehension
                #             preservation of the source text.
                #   Summary → embedding(decoded, source)    : measures whether the
                #             decoded comprehension matches the source — same
                #             fidelity framing as ROUGE/BERTScore (vs source, not
                #             vs gold summary).
                if config.enable_embedding_similarity:
                    if sample.task == "summary":
                        embedding_sim = semantic_similarity(_conservative_decoded_text, sample.text)
                    else:
                        embedding_sim = semantic_similarity(sample.text, _conservative_decoded_text)

                # ---- Summary-task fidelity: entity hallucination (local spaCy) ----
                # BERTScore is deferred: inputs are stashed in meta["_bs_pending"]
                # and computed per-stage in cascade_evaluate_async via
                # score_bertscore_f1_batch (~8x speedup vs per-sample calls).
                # entity_halluc_rate uses spaCy NER locally (not batchable in
                # any useful way), so it stays per-sample.
                if sample.task == "summary" and _conservative_decoded_text:
                    if config.enable_bertscore:
                        _bs_pending_entry = {
                            "decoded": _conservative_decoded_text,
                            "ref": sample.text,
                            "full_resp": response_full,
                        }
                    if config.enable_entity_halluc:
                        # NO try/except: propagate spaCy failures loudly.
                        from evolve_compressor_mb.scoring import score_entity_halluc_rate
                        entity_halluc_rate = score_entity_halluc_rate(
                            _conservative_decoded_text, sample.text
                        )
        else:
            # Fallback: old approach (direct fuzzy match on compressed text)
            event_retention, structural_detail = score_event_retention(
                sample.text, compressed,
                key_events=getattr(sample, "key_events", None),
                structure=orig_structure,
            )
            # Fallback embedding: original vs compressed (less reliable with symbols)
            if config.enable_embedding_similarity:
                embedding_sim = semantic_similarity(sample.text, compressed)

        if structural_detail and "entity" in structural_detail:
            entity_retention = structural_detail["entity"]["rate"]
            numeric_retention = structural_detail["numeric"]["rate"]
            relation_retention = structural_detail["relation"]["rate"]
            temporal_retention = structural_detail["temporal"]["rate"]

    # Embedding similarity fallback: if event scoring is off but embedding is on
    if config.enable_embedding_similarity and embedding_sim == 0.0 and not config.enable_event_scoring:
        embedding_sim = semantic_similarity(sample.text, compressed)

    # ========== LLM JUDGE (optional) ==========
    # Active when globally enabled OR when this task type has it enabled.
    # Example: enable globally for all tasks, or only for "summary" via TaskConfig.
    _use_judge = config.enable_llm_judge or task_cfg.enable_llm_judge
    llm_judge = 0.0
    if _use_judge:
        # For summary tasks, judge the comprehension-decoded text rather than
        # the receiver's raw response. The receiver may emit symbols (∵, →, ↑)
        # that the judge can't fairly score; the decoded text is the natural
        # language version that the comprehension model produced.
        if sample.task == "summary":
            try:
                _judge_response = _conservative_decoded_text or response_compressed
            except NameError:
                _judge_response = response_compressed
        else:
            _judge_response = response_compressed
        llm_judge = score_llm_judge(
            _judge_response, sample.answer,
            sample.question, compressed, sample.text, config=config,
        )

    # ========== COMPOSITE SCORE ==========
    # When LLM judge is disabled, redistribute its weight to other components
    # instead of double-counting accuracy.
    composite = 0.0
    if config.enable_composite:
        if _use_judge:
            composite = compute_composite_score(
                accuracy=s_acc,
                log_prob_normalized=log_prob_score,
                event_retention=event_retention,
                judge_score=llm_judge,
                weights=DEFAULT_COMPOSITE_WEIGHTS,
            )
        else:
            # No judge → use 3-component composite (accuracy, logprob, retention)
            # Redistribute judge weight proportionally to the other 3 components
            w = DEFAULT_COMPOSITE_WEIGHTS
            total_3 = w.w_accuracy + w.w_logprob + w.w_event
            if total_3 > 0:
                composite = float(np.clip(
                    (w.w_accuracy / total_3) * s_acc
                    + (w.w_logprob / total_3) * log_prob_score
                    + (w.w_event / total_3) * event_retention,
                    0.0, 1.0,
                ))

    # ========== IMPROVEMENT HINTS ==========
    # Collect metric-based hints (append to existing hints from comprehension/hallucination)
    hints = []
    if normalized_acc < 0.8:
        hints.append(f"Fidelity too low ({normalized_acc:.2f}).")
    if entity_retention < 0.5:
        missed = structural_detail.get("entity", {}).get("missed", []) if structural_detail else []
        hints.append(f"Entity retention low ({entity_retention:.2f}). Missing: {missed[:3]}")
    if numeric_retention < 0.5:
        hints.append(f"Numeric retention low ({numeric_retention:.2f}).")
    if relation_retention < 0.5:
        missed = structural_detail.get("relation", {}).get("missed", []) if structural_detail else []
        hints.append(f"Relation retention low ({relation_retention:.2f}). Missing: {missed[:3]}")
    if temporal_retention < 0.5:
        hints.append(f"Temporal retention low ({temporal_retention:.2f}).")
    if s_len < 1.5:
        hints.append(f"Compression ratio low ({s_len:.1f}x).")
    if s_len > 20:
        hints.append(f"Over-compressed ({s_len:.1f}x).")
    if embedding_sim < 0.0:
        hints.append(f"Semantic similarity below baseline ({embedding_sim:.2f}).")
    # Preserve earlier hints (from hallucination/omission/decode-failed) and append new ones
    existing = artifact.improvement_hint.strip()
    new_hints = " ".join(hints)
    artifact.improvement_hint = f"{existing} {new_hints}".strip() if existing else new_hints
    artifact.metrics_summary = {
        "s_acc": float(s_acc), "s_acc_full": float(s_acc_full),
        "normalized_acc": float(normalized_acc), "s_len": float(s_len),
        "event_retention": float(event_retention), "composite": float(composite),
    }

    # Collect failure case for reflection-based mutation.
    # Only record when the full-text baseline is reliable (anchor >= threshold)
    # AND the full text actually answered correctly, AND compressed clearly
    # underperformed. The "correct" threshold comes from TaskConfig so that
    # different scoring methods (EXACT_MATCH vs ROUGE-L vs TOKEN_F1) can each
    # set an appropriate floor. Default is 0.5 (suitable for QA exact match).
    _failure_anchor_ok = s_acc_full >= _min_anchor
    _min_full_correct = task_cfg.min_full_correct if task_cfg.min_full_correct is not None else 0.5
    _failure_full_correct = s_acc_full >= _min_full_correct
    _failure_gap = s_acc_full - s_acc
    if _failure_anchor_ok and _failure_full_correct and _failure_gap > 0.1:
        # For summary tasks, use the decoded text (which was actually scored)
        # instead of raw response_compressed (which may contain symbols).
        _failure_response = response_compressed[:100]
        if sample.task == "summary" and config.enable_comprehension_eval:
            # _conservative_decoded_text is defined in the comprehension eval
            # block above; if it exists and was used for re-scoring, record
            # that instead.
            try:
                if _conservative_decoded_text:
                    _failure_response = _conservative_decoded_text[:100]
            except NameError:
                pass  # comprehension eval was off or decode failed
        artifact.failure_cases.append({
            "sample_id": sample.sample_id,
            "task": sample.task,
            "original": sample.text[:300],
            "compressed": compressed[:300],
            "question": sample.question[:200],
            "answer": sample.answer[:100],
            "receiver_response": _failure_response,
            "s_acc": float(s_acc),
            "s_acc_full": float(s_acc_full),
        })

    _meta = _build_eval_meta(sample.task, task_cfg) or {}
    if _bs_pending_entry is not None:
        # One entry from this single evaluate_async call — one receiver,
        # one repeat. Multi-receiver / multi-repeat aggregation will extend
        # this list with proper group_id / weight. See cascade backfill.
        _meta["_bs_pending"] = [
            {**_bs_pending_entry, "group_id": 0, "weight": 1.0}
        ]
        _meta["_bs_agg_mode"] = "mean"

    return EvalResult(
        sample_id=sample.sample_id, receiver=config.proxy_model, task=sample.task,
        compressed_text=compressed, raw_response=response_compressed,
        raw_response_full=response_full,
        s_acc=float(s_acc), s_acc_full=float(s_acc_full),
        s_len=float(s_len), comp_token_frac=float(comp_token_frac),
        normalized_acc=float(normalized_acc), delta_to_full=delta_to_full,
        log_prob_score=float(log_prob_score),
        log_prob_score_full=float(log_prob_score_full),
        event_retention=float(event_retention),
        entity_retention=float(entity_retention),
        numeric_retention=float(numeric_retention),
        relation_retention=float(relation_retention),
        temporal_retention=float(temporal_retention),
        structural_retention_detail=structural_detail,
        embedding_similarity=float(embedding_sim),
        hallucination_score=float(hallucination_score),
        omission_score=float(omission_score),
        llm_judge_score=float(llm_judge),
        composite_score=float(composite),
        bertscore_f1=float(bertscore_f1),
        bertscore_f1_full=float(bertscore_f1_full),
        entity_halluc_rate=float(entity_halluc_rate),
        artifact=artifact,
        meta=_meta,
    )


# ---------------------------------------------------------------------------
# Multi-receiver evaluation: aggregate across a pool of receiver models
# ---------------------------------------------------------------------------

async def multi_receiver_evaluate_async(
    compress_fn: Callable[[str], str],
    sample: EvalSample,
    config: Config,
) -> "EvalResult":
    """Evaluate a compressor against multiple receiver models and aggregate.

    When Config.enable_multi_receiver is True, this runs evaluate_async once per
    active receiver model (in parallel), then merges the results.

    Aggregation strategies
    ----------------------
    "mean"  — weighted average of all receiver scores (default, uniform if no
              explicit weights given). Optimises for average-case performance.
    "min"   — true worst-case: for quality metrics (accuracy, retention,
              confidence, embedding), takes the minimum across all receivers;
              for penalty metrics (hallucination, omission), takes the maximum.
              Neutral metrics (compression ratio) use weighted mean.
              This ensures a candidate only passes if *every* receiver in the
              pool can handle it — directly matching "universal compressor" intent.

    Decoder sharing
    ---------------
    When Config.multi_receiver_shared_decoder is True (default), only
    proxy_model changes per receiver; comprehension_model stays as the original
    config value. This gives a consistent comprehension signal across all
    receivers and avoids confounding receiver ability with decoder ability.
    Set to False to let each receiver also act as its own comprehension decoder
    (useful when receivers have very different tokenisation/symbol handling).

    Falls back to a single evaluate_async call when multi-receiver is disabled or
    no receiver_models are configured, so callers don't need to branch.
    """
    active_receivers = config.get_active_receivers()
    if not config.enable_multi_receiver or len(active_receivers) <= 1:
        return await evaluate_async(compress_fn, sample, config)

    from dataclasses import replace as _dc_replace

    norm_weights = config.get_receiver_weights_normalized()

    # Resolve original judge model once, before any receiver substitution.
    # This ensures judge_model stays pinned even when proxy_model is overwritten.
    _original_judge_model = config.get_judge_model()

    async def _eval_one(model: str) -> "EvalResult":
        if config.multi_receiver_shared_decoder:
            # Comprehension model = random pick from OTHER receivers (not self).
            # This avoids the confound where the same model that answers the task
            # also decodes the compressed text for structural retention scoring.
            # With 4 receivers, each gets a different comprehension partner.
            other_receivers = [r for r in active_receivers if r != model]
            comp_model = random.choice(other_receivers) if other_receivers else model
            receiver_config = _dc_replace(
                config,
                proxy_model=model,
                comprehension_model=comp_model,
                judge_model=_original_judge_model,
            )
        else:
            # Receiver, comprehension decoder, and judge all follow the model.
            receiver_config = _dc_replace(
                config,
                proxy_model=model,
                comprehension_model=model,
                judge_model=model,
            )
        # Dual-path mode: route through evaluate_dual_path_async.
        # comp_model for reconstruction = a DIFFERENT receiver (not self).
        if config.enable_dual_path:
            other_receivers = [r for r in active_receivers if r != model]
            comp_model = random.choice(other_receivers) if other_receivers else model
            return await evaluate_dual_path_async(
                compress_fn, sample, receiver_config, comp_model_key=comp_model,
            )
        return await evaluate_async(compress_fn, sample, receiver_config)

    # Evaluate on all receivers in parallel
    receiver_results = await asyncio.gather(*[_eval_one(m) for m in active_receivers])

    # --- Numeric field aggregation ---
    # Fields where lower = worse (quality signals): take min for worst-case, mean otherwise.
    # NOTE: bertscore_f1 / bertscore_f1_full are NOT aggregated here — their
    # per-receiver inputs are collected into base.meta["_bs_pending"] below
    # and the cascade runs one batched BERTScore pass per stage. See
    # _fill_summary_bertscore_batch() in cascade_evaluate_async.
    _quality_fields = {
        "s_acc", "s_acc_full", "normalized_acc",
        "log_prob_score", "log_prob_score_full", "llm_judge_score",
        "event_retention", "entity_retention", "numeric_retention",
        "relation_retention", "temporal_retention",
        "embedding_similarity", "composite_score",
    }
    # Fields where higher = worse (penalty signals): take max for worst-case.
    _penalty_fields = {"hallucination_score", "omission_score", "entity_halluc_rate"}
    # Neutral fields: weighted mean in both strategies (compression ratio, delta).
    _neutral_fields = {
        "s_len", "comp_token_frac", "delta_to_full",
    }

    base = receiver_results[0]
    all_numeric = _quality_fields | _penalty_fields | _neutral_fields
    for f in all_numeric:
        vals = [getattr(r, f) for r in receiver_results]
        if config.multi_receiver_aggregation == "min":
            if f in _quality_fields:
                setattr(base, f, float(min(vals)))
            elif f in _penalty_fields:
                setattr(base, f, float(max(vals)))
            else:
                setattr(base, f, float(sum(w * v for w, v in zip(norm_weights, vals))))
        else:
            # "mean": weighted average for all fields
            setattr(base, f, float(sum(w * v for w, v in zip(norm_weights, vals))))

    # --- Merge BERTScore pending inputs across receivers into base.meta ---
    # Each receiver's evaluate_async produced one entry (group_id=0, weight=1.0).
    # Reweight them by norm_weights and tag them with agg_mode so the cascade
    # backfill knows whether to mean-aggregate or min-aggregate within this
    # multi-receiver group. All receivers share group_id=0 here (one repeat).
    _bs_merged: list[dict] = []
    for w, r in zip(norm_weights, receiver_results):
        if r.meta and r.meta.get("_bs_pending"):
            for entry in r.meta["_bs_pending"]:
                _bs_merged.append({
                    "decoded": entry["decoded"],
                    "ref": entry["ref"],
                    "full_resp": entry["full_resp"],
                    "group_id": 0,
                    "weight": float(w),
                })
    if _bs_merged:
        if base.meta is None:
            base.meta = {}
        base.meta["_bs_pending"] = _bs_merged
        base.meta["_bs_agg_mode"] = config.multi_receiver_aggregation

    if config.enable_dual_path and any(
        r.meta and r.meta.get("_dual_path") for r in receiver_results
    ):
        direct_accs = [r.meta.get("direct_qa_acc", 0.0) for r in receiver_results if r.meta]
        recon_accs  = [r.meta.get("reconstruct_qa_acc", 0.0) for r in receiver_results if r.meta]
        direct_argmax = [r.meta.get("direct_argmax_correct", 0.0) for r in receiver_results if r.meta]
        recon_argmax  = [r.meta.get("reconstruct_argmax_correct", 0.0) for r in receiver_results if r.meta]
        direct_f1s  = [r.meta.get("direct_qa_acc_f1",  r.meta.get("direct_qa_acc", 0.0))
                       for r in receiver_results if r.meta]
        recon_f1s   = [r.meta.get("reconstruct_qa_acc_f1", r.meta.get("reconstruct_qa_acc", 0.0))
                       for r in receiver_results if r.meta]
        if base.meta is None:
            base.meta = {}
        base.meta["_dual_path"] = True
        base.meta["direct_qa_acc"] = float(sum(w * v for w, v in zip(norm_weights, direct_accs)))
        base.meta["reconstruct_qa_acc"] = float(sum(w * v for w, v in zip(norm_weights, recon_accs)))
        base.meta["min_qa_acc"] = float(sum(w * min(d, r) for w, d, r in zip(norm_weights, direct_accs, recon_accs)))
        base.meta["direct_argmax_correct"] = float(sum(w * v for w, v in zip(norm_weights, direct_argmax)))
        base.meta["reconstruct_argmax_correct"] = float(sum(w * v for w, v in zip(norm_weights, recon_argmax)))
        base.meta["direct_qa_acc_f1"] = float(sum(w * v for w, v in zip(norm_weights, direct_f1s)))
        base.meta["reconstruct_qa_acc_f1"] = float(sum(w * v for w, v in zip(norm_weights, recon_f1s)))

    # --- Merge artifacts across all receivers (Fix: don't silently discard non-first) ---
    merged_artifact = Artifact()
    all_failure_cases = []
    for model, r in zip(active_receivers, receiver_results):
        art = r.artifact
        if art is None:
            continue
        if art.stderr:
            merged_artifact.stderr += f"[{model}] {art.stderr}"
        if art.traceback and not merged_artifact.traceback:
            merged_artifact.traceback = f"[{model}] {art.traceback}"
        # One representative compressed sample per receiver
        if art.compressed_samples:
            merged_artifact.compressed_samples.extend(art.compressed_samples[:1])
        if art.improvement_hint:
            merged_artifact.improvement_hint += f"[{model}] {art.improvement_hint} "
        # Collect failure cases from all receivers
        if art.failure_cases:
            all_failure_cases.extend(art.failure_cases)
    # Deduplicate failure cases: multi-receiver evaluates the same sample with
    # different models, producing near-identical cases. Keep the worst gap per
    # sample to maximize diversity in the reflection analysis.
    if all_failure_cases:
        worst_by_sample: dict[str, dict] = {}
        for case in all_failure_cases:
            key = case.get("sample_id") or case.get("question", "")[:80]
            gap = case.get("s_acc", 0) - case.get("s_acc_full", 0)
            prev_gap = (
                worst_by_sample[key].get("s_acc", 0) - worst_by_sample[key].get("s_acc_full", 0)
                if key in worst_by_sample else float("inf")
            )
            if gap < prev_gap:
                worst_by_sample[key] = case
        deduped = sorted(
            worst_by_sample.values(),
            key=lambda c: c.get("s_acc", 0) - c.get("s_acc_full", 0),
        )
        merged_artifact.failure_cases = deduped[:3]
    # Use aggregated numeric metrics for the merged summary
    merged_artifact.metrics_summary = {
        f: getattr(base, f)
        for f in ["s_acc", "normalized_acc", "s_len", "event_retention", "composite_score"]
    }
    base.artifact = merged_artifact

    # Tag the receiver field to indicate multi-model origin
    base.receiver = f"multi({','.join(active_receivers)})"
    return base


# ---------------------------------------------------------------------------
# Structure comparison: original vs LLM-decoded
# ---------------------------------------------------------------------------

def _compare_structures(
    orig_structure,
    decoded_structure,
    sample: EvalSample,
    compressed: str,
) -> tuple[float, dict]:
    """Compare the structure extracted from original text against structure
    extracted from the LLM's comprehension of the compressed text.

    This is the core of Layer 2: if the LLM decoded "Alice met Bob in London"
    from compressed "Alice met Bob Ldn Tue", then spaCy will find (Alice, PERSON),
    (Bob, PERSON), (London, GPE) in the decoded output — proving the LLM
    understood these entities even though "Ldn" wasn't directly matchable.

    Matching logic:
    - For entities/numerics/temporals: check if each original element appears
      in the decoded structure (by normalized text match)
    - For relations: check if the verb lemma appears in decoded relations
    - Weighted fusion same as before
    """
    from evolve_compressor_mb.data_types import RetentionWeights
    weights = RetentionWeights()

    def _normalize(text: str) -> str:
        return text.lower().strip()

    def _texts_from_tuples(items: list) -> set[str]:
        """Extract normalized text from [(text, label), ...] or [(v, s, o), ...]"""
        result = set()
        for item in items:
            if isinstance(item, tuple):
                if len(item) == 2:
                    result.add(_normalize(item[0]))
                elif len(item) == 3:
                    # relation: add all non-empty components
                    for part in item:
                        if part:
                            result.add(_normalize(part))
            elif isinstance(item, str):
                result.add(_normalize(item))
        return result

    def _layer_compare(orig_items, decoded_items, extract_fn):
        """Compare a layer: how many original items are found in decoded output."""
        if not orig_items:
            return 0, 0, [], []

        orig_texts = [extract_fn(item) for item in orig_items]
        decoded_texts = _texts_from_tuples(decoded_items)

        # Also build a flat string of all decoded text for substring matching
        decoded_flat = " ".join(decoded_texts)

        retained, missed = [], []
        for text, item in zip(orig_texts, orig_items):
            norm = _normalize(text)
            # Exact match in decoded set, or substring match in decoded text
            if norm in decoded_texts or norm in decoded_flat:
                retained.append(item)
            else:
                # Partial match: check if any decoded text contains this or vice versa
                found = False
                for dt in decoded_texts:
                    if norm in dt or dt in norm:
                        found = True
                        break
                    # Number match: extract digits
                    import re
                    orig_digits = set(re.findall(r"\d+", norm))
                    dec_digits = set(re.findall(r"\d+", dt))
                    if orig_digits and orig_digits & dec_digits:
                        found = True
                        break
                if found:
                    retained.append(item)
                else:
                    missed.append(item)

        return len(orig_items), len(retained), retained, missed

    def _relation_match_score(orig_rel: tuple, decoded_rels: list) -> float:
        """Match a relation (verb, subj, obj) against decoded relations.

        Returns a score [0, 1]:
        - 1.0: all 3 components matched
        - 0.67: verb + one of subj/obj matched
        - 0.33: only verb matched
        - 0.0: verb not found
        """
        verb, subj, obj = orig_rel
        verb_n = _normalize(verb)
        subj_n = _normalize(subj) if subj else ""
        obj_n = _normalize(obj) if obj else ""

        best_score = 0.0
        for dec_rel in decoded_rels:
            if not isinstance(dec_rel, tuple) or len(dec_rel) != 3:
                continue
            dv, ds, do = _normalize(dec_rel[0]), _normalize(dec_rel[1]), _normalize(dec_rel[2])

            # Verb must match (exact or substring)
            if verb_n not in dv and dv not in verb_n:
                continue

            score = 0.33  # verb matched
            subj_match = subj_n and (subj_n in ds or ds in subj_n) if subj_n and ds else False
            obj_match = obj_n and (obj_n in do or do in obj_n) if obj_n and do else False

            if subj_match and obj_match:
                score = 1.0
            elif subj_match or obj_match:
                score = 0.67

            best_score = max(best_score, score)

        return best_score

    # Compare each layer
    e_total, e_ret, e_kept, e_missed = _layer_compare(
        orig_structure.entities, decoded_structure.entities, lambda x: x[0]
    )
    n_total, n_ret, n_kept, n_missed = _layer_compare(
        orig_structure.numerics, decoded_structure.numerics, lambda x: x[0]
    )
    t_total, t_ret, t_kept, t_missed = _layer_compare(
        orig_structure.temporals, decoded_structure.temporals, lambda x: x[0]
    )
    k_total, k_ret, k_kept, k_missed = _layer_compare(
        orig_structure.key_phrases, decoded_structure.key_phrases, lambda x: x
    )

    # Relations: use fine-grained matching (verb + subj + obj)
    r_total = len(orig_structure.relations)
    r_scores = []
    r_kept, r_missed = [], []
    for rel in orig_structure.relations:
        score = _relation_match_score(rel, decoded_structure.relations)
        r_scores.append(score)
        if score >= 0.33:
            r_kept.append(rel)
        else:
            r_missed.append(rel)
    # Weighted retention: partial matches count proportionally
    r_ret = sum(r_scores) if r_scores else 0

    entity_rate = e_ret / max(e_total, 1)
    numeric_rate = n_ret / max(n_total, 1)
    relation_rate = r_ret / max(r_total, 1)  # r_ret is float (sum of partial scores)
    temporal_rate = t_ret / max(t_total, 1)
    keyphrase_rate = k_ret / max(k_total, 1)

    total_weight, weighted_sum = 0.0, 0.0
    for rate, count, w in [
        (entity_rate, e_total, weights.w_entity),
        (numeric_rate, n_total, weights.w_numeric),
        (relation_rate, r_total, weights.w_relation),
        (temporal_rate, t_total, weights.w_temporal),
        (keyphrase_rate, k_total, weights.w_keyphrase),
    ]:
        if count > 0:
            weighted_sum += w * rate
            total_weight += w

    composite_rate = weighted_sum / max(total_weight, 1e-8)

    detail = {
        "method": "comprehension_decode",
        "entity": {
            "total": e_total, "retained": e_ret, "rate": round(entity_rate, 3),
            "missed": [item[0] if isinstance(item, tuple) else item for item in e_missed[:5]],
        },
        "numeric": {
            "total": n_total, "retained": n_ret, "rate": round(numeric_rate, 3),
            "missed": [item[0] if isinstance(item, tuple) else item for item in n_missed[:5]],
        },
        "relation": {
            "total": r_total, "retained": round(r_ret, 2), "rate": round(relation_rate, 3),
            "missed": [f"{item[0]}({item[1]},{item[2]})" if isinstance(item, tuple) else item
                       for item in r_missed[:5]],
        },
        "temporal": {
            "total": t_total, "retained": t_ret, "rate": round(temporal_rate, 3),
            "missed": [item[0] if isinstance(item, tuple) else item for item in t_missed[:5]],
        },
        "keyphrase": {
            "total": k_total, "retained": k_ret, "rate": round(keyphrase_rate, 3),
            "missed": [item if isinstance(item, str) else item[0] for item in k_missed[:5]],
        },
        "composite_rate": round(composite_rate, 3),
    }

    return float(composite_rate), detail


# ---------------------------------------------------------------------------
# Hallucination / Omission detection
# ---------------------------------------------------------------------------

def _detect_hallucination_omission(
    orig_structure,
    decoded_structure,
) -> tuple[float, float]:
    """Detect hallucinated info (in decoded but not in original) and
    omitted info (in original but not in decoded).

    Returns: (hallucination_rate, omission_rate) both in [0, 1].

    Hallucination = decoded entities/numerics that don't appear in original.
      A high score means the LLM fabricated information.
    Omission = original entities/numerics that don't appear in decoded.
      A high score means important information was lost.
    """
    def _normalize(text: str) -> str:
        return text.lower().strip()

    def _extract_texts(items: list) -> set[str]:
        result = set()
        for item in items:
            if isinstance(item, tuple):
                result.add(_normalize(item[0]))
            elif isinstance(item, str):
                result.add(_normalize(item))
        return result

    # Combine entities + numerics (the most factual, hallucination-prone elements)
    orig_facts = _extract_texts(orig_structure.entities) | _extract_texts(orig_structure.numerics)
    decoded_facts = _extract_texts(decoded_structure.entities) | _extract_texts(decoded_structure.numerics)

    if not orig_facts and not decoded_facts:
        return 0.0, 0.0

    # Hallucination: facts in decoded that are NOT in original
    hallucinated = set()
    for df in decoded_facts:
        # Check if it's in original (exact or substring)
        found = False
        for of in orig_facts:
            if df in of or of in df:
                found = True
                break
        if not found:
            hallucinated.add(df)

    # Omission: facts in original that are NOT in decoded
    omitted = set()
    for of in orig_facts:
        found = False
        for df in decoded_facts:
            if of in df or df in of:
                found = True
                break
        if not found:
            omitted.add(of)

    hallucination_rate = len(hallucinated) / max(len(decoded_facts), 1)
    omission_rate = len(omitted) / max(len(orig_facts), 1)

    return float(hallucination_rate), float(omission_rate)


# ---------------------------------------------------------------------------
# Multi-repeat evaluation for noise reduction
# ---------------------------------------------------------------------------

async def evaluate_with_repeats_async(
    compress_fn: Callable[[str], str],
    sample: EvalSample,
    config: Config,
    n_repeats: int = 10,
) -> EvalResult:
    """Evaluate a compressor N times on the same sample and average the results.

    The compression itself is deterministic (same fn + text), but:
    - LLM task answer may vary (Layer 1 noise)
    - LLM comprehension decode may vary (Layer 2 noise)
    - Log-prob may vary (Layer 3 noise)
    Averaging across N repeats gives a more stable fitness signal.
    """
    if n_repeats <= 1:
        return await multi_receiver_evaluate_async(compress_fn, sample, config)

    sem = asyncio.Semaphore(config.max_concurrent_evals)

    async def _one_eval():
        async with sem:
            return await multi_receiver_evaluate_async(compress_fn, sample, config)

    results = await asyncio.gather(*[_one_eval() for _ in range(n_repeats)])

    # Aggregate: mean for accuracy/compression metrics, median for retention metrics.
    # Rationale: accuracy is a rate (mean = expected value), but retention across
    # different LLM decode runs varies semantically — median is more robust to
    # outlier decodes where the LLM hallucinates or refuses.
    base = results[0]

    # NOTE: bertscore_f1 / bertscore_f1_full are NOT averaged here. Per-repeat
    # _bs_pending entries are collected into base.meta below and the cascade
    # computes them as a single batched call per stage. entity_halluc_rate
    # stays in mean_fields because it's a cheap local spaCy call.
    mean_fields = [
        "s_acc", "s_acc_full", "s_len", "comp_token_frac", "normalized_acc",
        "delta_to_full", "log_prob_score", "log_prob_score_full",
        "embedding_similarity", "hallucination_score", "omission_score",
        "llm_judge_score", "composite_score",
        "entity_halluc_rate",
    ]
    median_fields = [
        "event_retention", "entity_retention", "numeric_retention",
        "relation_retention", "temporal_retention",
    ]
    for field_name in mean_fields:
        setattr(base, field_name, float(np.mean([getattr(r, field_name) for r in results])))
    for field_name in median_fields:
        setattr(base, field_name, float(np.median([getattr(r, field_name) for r in results])))

    # --- Merge BERTScore pending inputs across repeats into base.meta ---
    # Each repeat produced a (possibly multi-receiver) _bs_pending list with
    # group_id=0. Re-tag the r-th repeat's entries with group_id=r so the
    # cascade backfill can aggregate per-repeat (within group: mean/min;
    # across groups: mean) to match the original semantics.
    _bs_all: list[dict] = []
    agg_mode = "mean"
    for g_idx, r in enumerate(results):
        if r.meta and r.meta.get("_bs_pending"):
            for entry in r.meta["_bs_pending"]:
                _bs_all.append({
                    "decoded": entry["decoded"],
                    "ref": entry["ref"],
                    "full_resp": entry["full_resp"],
                    "group_id": g_idx,
                    "weight": float(entry.get("weight", 1.0)),
                })
            # All repeats share the same agg_mode (config-wide); last wins.
            agg_mode = r.meta.get("_bs_agg_mode", "mean")
    if _bs_all:
        if base.meta is None:
            base.meta = {}
        base.meta["_bs_pending"] = _bs_all
        base.meta["_bs_agg_mode"] = agg_mode

    # Merge artifacts from all repeats into base, not just failure_cases.
    # Without this, diagnostic signals (stderr, traceback, improvement_hint,
    # compressed_samples) from repeats 2..N are silently discarded.
    merged_art = Artifact()
    all_failure_cases = []
    seen_hints: set[str] = set()
    for r in results:
        art = r.artifact
        if art is None:
            continue
        # stderr / traceback: keep first non-empty occurrence
        if art.stderr and not merged_art.stderr:
            merged_art.stderr = art.stderr
        if art.traceback and not merged_art.traceback:
            merged_art.traceback = art.traceback
        # compressed_samples: keep one representative (all repeats compress
        # the same text identically, so first is sufficient)
        if art.compressed_samples and not merged_art.compressed_samples:
            merged_art.compressed_samples = art.compressed_samples[:1]
        # improvement_hint: collect unique diagnostic sentences across repeats
        if art.improvement_hint:
            for sentence in _split_hint_sentences(art.improvement_hint):
                s = sentence.strip()
                if s and s not in seen_hints:
                    seen_hints.add(s)
        # failure_cases
        all_failure_cases.extend(art.failure_cases)
    # Reconstruct improvement_hint from unique sentences
    if seen_hints:
        merged_art.improvement_hint = ". ".join(sorted(seen_hints)) + "."
    # Deduplicate failure cases by sample_id (same sample across repeats),
    # keep the one with the worst gap per sample.
    if all_failure_cases:
        worst_by_sample: dict[str, dict] = {}
        for case in all_failure_cases:
            key = case.get("sample_id") or case.get("question", "")[:80]
            gap = case.get("s_acc", 0) - case.get("s_acc_full", 0)
            if key not in worst_by_sample or gap < (worst_by_sample[key].get("s_acc", 0) - worst_by_sample[key].get("s_acc_full", 0)):
                worst_by_sample[key] = case
        deduped = sorted(worst_by_sample.values(), key=lambda c: c.get("s_acc", 0) - c.get("s_acc_full", 0))
        merged_art.failure_cases = deduped[:3]
    # metrics_summary will be set by merge_artifacts at the cascade level;
    # here just propagate the base's (already aggregated) summary.
    if base.artifact and base.artifact.metrics_summary:
        merged_art.metrics_summary = base.artifact.metrics_summary
    base.artifact = merged_art

    return base


# ---------------------------------------------------------------------------
# Averaging & merging
# ---------------------------------------------------------------------------

def _propagate_task_type(results: list[EvalResult]) -> dict:
    """Tag the averaged result with its task type for single-task batches.

    Mixed-task batches return {} so compute_fitness falls through to the
    per-task sub-average dispatch path.
    """
    tasks = {r.task for r in results}
    if len(tasks) != 1:
        return {}
    task_types = [
        r.meta["_task_type"]
        for r in results
        if r.meta and "_task_type" in r.meta
    ]
    return {"_task_type": task_types[0]} if task_types else {}


def _average_fields(results: list[EvalResult]) -> dict[str, float]:
    """Average numeric metric fields from a list of EvalResults."""
    # reconstruct_qa_acc, min_qa_acc averaged across samples. Emitted at the
    # cascade avg_result level so fitness_hook / evaluator can consume them.
    _dual_direct, _dual_recon, _dual_min = [], [], []
    _dual_direct_argmax, _dual_recon_argmax = [], []
    _dual_direct_f1, _dual_recon_f1 = [], []  # 2026-05-14: parallel F1 reference
    for r in results:
        if r.meta and r.meta.get("_dual_path"):
            _dual_direct.append(float(r.meta.get("direct_qa_acc", 0.0)))
            _dual_recon.append(float(r.meta.get("reconstruct_qa_acc", 0.0)))
            _dual_min.append(float(r.meta.get("min_qa_acc", r.s_acc)))
            _dual_direct_argmax.append(float(r.meta.get("direct_argmax_correct", 0.0)))
            _dual_recon_argmax.append(float(r.meta.get("reconstruct_argmax_correct", 0.0)))
            _dual_direct_f1.append(float(r.meta.get("direct_qa_acc_f1",
                                                     r.meta.get("direct_qa_acc", 0.0))))
            _dual_recon_f1.append(float(r.meta.get("reconstruct_qa_acc_f1",
                                                    r.meta.get("reconstruct_qa_acc", 0.0))))
    dual_extra: dict[str, float] = {}
    if _dual_direct:
        dual_extra = {
            "direct_qa_acc": float(np.mean(_dual_direct)),
            "reconstruct_qa_acc": float(np.mean(_dual_recon)),
            "min_qa_acc": float(np.mean(_dual_min)),
            "direct_argmax_correct": float(np.mean(_dual_direct_argmax)),
            "reconstruct_argmax_correct": float(np.mean(_dual_recon_argmax)),
            "direct_qa_acc_f1": float(np.mean(_dual_direct_f1)),
            "reconstruct_qa_acc_f1": float(np.mean(_dual_recon_f1)),
            "_dual_path": 1.0,
        }
    return {
        "n": len(results),
        "s_acc": float(np.mean([r.s_acc for r in results])),
        **dual_extra,
        "s_acc_full": float(np.mean([r.s_acc_full for r in results])),
        "s_len": float(np.mean([r.s_len for r in results])),
        "comp_token_frac": float(np.mean([r.comp_token_frac for r in results])),
        "normalized_acc": float(np.mean([r.normalized_acc for r in results])),
        "delta_to_full": float(np.mean([r.delta_to_full for r in results])),
        "log_prob_score": float(np.mean([r.log_prob_score for r in results])),
        "log_prob_score_full": float(np.mean([r.log_prob_score_full for r in results])),
        "event_retention": float(np.mean([r.event_retention for r in results])),
        "entity_retention": float(np.mean([r.entity_retention for r in results])),
        "numeric_retention": float(np.mean([r.numeric_retention for r in results])),
        "relation_retention": float(np.mean([r.relation_retention for r in results])),
        "temporal_retention": float(np.mean([r.temporal_retention for r in results])),
        "embedding_similarity": float(np.mean([r.embedding_similarity for r in results])),
        "hallucination_score": float(np.mean([r.hallucination_score for r in results])),
        "omission_score": float(np.mean([r.omission_score for r in results])),
        "llm_judge_score": float(np.mean([r.llm_judge_score for r in results])),
        "composite_score": float(np.mean([r.composite_score for r in results])),
        "bertscore_f1": float(np.mean([r.bertscore_f1 for r in results])),
        "bertscore_f1_full": float(np.mean([r.bertscore_f1_full for r in results])),
        "entity_halluc_rate": float(np.mean([r.entity_halluc_rate for r in results])),
    }


def average_results(results: list[EvalResult]) -> dict[str, float]:
    """Average metrics across results, with per-task sub-averages for mixed batches.

    For mixed batches (QA + summary), the overall average is still computed for
    backward compatibility (cascade gates, logging, etc.), but per-task sub-averages
    are embedded as "_qa_avg" and "_summary_avg" so that compute_fitness can apply
    task-specific weights to each group independently.
    """
    if not results:
        raise ValueError("results is empty")

    avg = _average_fields(results)
    avg.update(_propagate_task_type(results))

    # Split by task type and embed per-task sub-averages for compute_fitness.
    # Only done when there are multiple task types (mixed batch).
    tasks = {r.task for r in results}
    if len(tasks) > 1:
        by_task: dict[str, list[EvalResult]] = {}
        for r in results:
            by_task.setdefault(r.task, []).append(r)
        for task_name, task_results in by_task.items():
            sub_avg = _average_fields(task_results)
            sub_avg.update(_propagate_task_type(task_results))
            avg[f"_{task_name}_avg"] = sub_avg

    return avg


def merge_artifacts(results: list[EvalResult]) -> Artifact:
    merged = Artifact()
    # Collect per-sample DIAGNOSTIC hints only (hallucination, decode-failed, etc.)
    # NOT metric-based hints — those are regenerated from aggregate to avoid duplication.
    _DIAGNOSTIC_KEYWORDS = ["Hallucination", "omission", "could not decode", "garbled"]
    diagnostic_hints: set[str] = set()
    for r in results:
        if r.artifact:
            if r.artifact.stderr:
                merged.stderr += r.artifact.stderr
            if r.artifact.traceback:
                merged.traceback = r.artifact.traceback
            merged.compressed_samples.extend(r.artifact.compressed_samples[:1])
            # Collect failure cases (keep worst 3 by largest accuracy gap)
            merged.failure_cases.extend(r.artifact.failure_cases)
            # Extract only diagnostic fragments from per-sample hints
            if r.artifact.improvement_hint:
                for sentence in _split_hint_sentences(r.artifact.improvement_hint):
                    s = sentence.strip()
                    if s and any(kw.lower() in s.lower() for kw in _DIAGNOSTIC_KEYWORDS):
                        diagnostic_hints.add(s)
    # Deduplicate and keep worst 3 failure cases across all samples.
    # Upstream (evaluate_with_repeats, multi_receiver) already deduplicates
    # per-sample, but cascade merges across samples — still guard against
    # duplicates before selecting the worst cases.
    if merged.failure_cases:
        worst_by_sample: dict[str, dict] = {}
        for case in merged.failure_cases:
            key = case.get("sample_id") or case.get("question", "")[:80]
            gap = case.get("s_acc", 0) - case.get("s_acc_full", 0)
            prev_gap = (
                worst_by_sample[key].get("s_acc", 0) - worst_by_sample[key].get("s_acc_full", 0)
                if key in worst_by_sample else float("inf")
            )
            if gap < prev_gap:
                worst_by_sample[key] = case
        deduped = sorted(
            worst_by_sample.values(),
            key=lambda c: c.get("s_acc", 0) - c.get("s_acc_full", 0),
        )
        merged.failure_cases = deduped[:3]
    if results:
        avg = average_results(results)
        merged.metrics_summary = avg
        #   QA fitness      → normalized_acc
        #   Summary fitness → normalized_acc (ROUGE), bertscore_f1, entity_halluc_rate
        # Old Layer-2 signals (hallucination_score / omission_score / event_retention)
        # are NOT in the fitness formula, so emitting them as hints would steer the
        # mutation prompt to fix metrics that the search doesn't optimise — the
        # misalignment codex-round-2 #2 flagged. They're still computed and logged
        # for diagnostic visibility but they don't drive hints anymore.
        agg_hints = []
        if avg["normalized_acc"] < 0.8:
            agg_hints.append(f"Fidelity={avg['normalized_acc']:.2f} < 0.8.")
        if avg["s_len"] < 1.5:
            agg_hints.append(f"Compression={avg['s_len']:.1f}x too low.")
        if avg["s_len"] > 20:
            agg_hints.append(f"Compression={avg['s_len']:.1f}x too high.")
        # Summary-specific fitness signals — only emit if the batch contained
        # summary samples (bertscore_f1 / entity_halluc_rate default to 0.0 for
        # QA-only batches, which would produce misleading hints if unscoped).
        _has_summary = any(r.task == "summary" for r in results)
        if _has_summary:
            if avg.get("bertscore_f1", 0.0) < 0.6:
                agg_hints.append(f"BERTScore={avg['bertscore_f1']:.2f} < 0.6.")
            if avg.get("entity_halluc_rate", 0.0) > 0.3:
                agg_hints.append(
                    f"Entity hallucination={avg['entity_halluc_rate']:.2f}; "
                    f"decoded summary contains entities not in the source."
                )

        # Combine: aggregate metrics + deduplicated diagnostic hints (max 2)
        all_hints = agg_hints + sorted(diagnostic_hints)[:2]
        merged.improvement_hint = " ".join(all_hints) if all_hints else "Performance is good. Try novel strategies."
    return merged


# ---------------------------------------------------------------------------
# Batched BERTScore backfill (called once per cascade stage for summary)
# ---------------------------------------------------------------------------

def _fill_summary_bertscore_batch(results: list[EvalResult]) -> None:
    """Run one batched BERTScore pass across all summary results in *results*
    and write bertscore_f1 / bertscore_f1_full back onto each EvalResult.

    Each summary result's meta["_bs_pending"] holds one entry per
    (repeat, receiver) contribution, tagged with group_id and weight.
    Aggregation:
      - within a group_id  → weighted mean (if agg_mode="mean") or min
      - across group_ids   → plain mean
    This matches the semantics of the original per-call path where
    multi_receiver aggregated first and multi-repeat averaged after.

    Errors (bert_score import / model load / OOM) propagate — no silent
    zeroing. The cascade's outer gather(return_exceptions=True) in engine.py
    captures them as eval_error.
    """
    # Collect every (decoded, ref, full_resp) triple across all summary
    # results that have deferred BERTScore inputs.
    flat_decoded: list[str] = []
    flat_full: list[str] = []
    flat_refs: list[str] = []
    # Per-result slice bounds so we can re-partition the batch output.
    # slices[i] = (start_idx, end_idx) — inclusive-exclusive in the flat lists.
    slices: list[tuple[int, int]] = []
    targets: list[EvalResult] = []  # results in the same order as `slices`

    for r in results:
        if r.task != "summary":
            continue
        meta = r.meta or {}
        pending = meta.get("_bs_pending")
        if not pending:
            continue
        start = len(flat_decoded)
        for entry in pending:
            flat_decoded.append(entry["decoded"])
            flat_full.append(entry["full_resp"])
            flat_refs.append(entry["ref"])
        slices.append((start, len(flat_decoded)))
        targets.append(r)

    if not flat_decoded:
        return  # nothing to do (no summary results or feature disabled)

    from evolve_compressor_mb.scoring import score_bertscore_f1_batch
    # Two batched forward passes (decoded vs ref, full vs ref). Empty strings
    # yield 0.0 inside score_bertscore_f1_batch per its contract.
    decoded_scores = score_bertscore_f1_batch(flat_decoded, flat_refs)
    full_scores = score_bertscore_f1_batch(flat_full, flat_refs)

    # Aggregate per-result.
    for (start, end), r in zip(slices, targets):
        pending = r.meta["_bs_pending"]
        agg_mode = r.meta.get("_bs_agg_mode", "mean")
        # Group entries by group_id; each group contributes one "per-repeat" score
        # after within-group aggregation.
        groups_dec: dict[int, list[tuple[float, float]]] = {}
        groups_full: dict[int, list[tuple[float, float]]] = {}
        for k, entry in enumerate(pending):
            gid = entry["group_id"]
            w = float(entry.get("weight", 1.0))
            groups_dec.setdefault(gid, []).append((decoded_scores[start + k], w))
            groups_full.setdefault(gid, []).append((full_scores[start + k], w))

        def _agg(group: list[tuple[float, float]]) -> float:
            if agg_mode == "min":
                return float(min(s for s, _ in group))
            # Weighted mean, normalised by sum of weights.
            total_w = sum(w for _, w in group)
            if total_w <= 0:
                return 0.0
            return float(sum(s * w for s, w in group) / total_w)

        per_group_dec = [_agg(g) for g in groups_dec.values()]
        per_group_full = [_agg(g) for g in groups_full.values()]
        r.bertscore_f1 = float(np.mean(per_group_dec)) if per_group_dec else 0.0
        r.bertscore_f1_full = float(np.mean(per_group_full)) if per_group_full else 0.0

        # Strip the deferred inputs — they're bulky and we're done with them.
        r.meta.pop("_bs_pending", None)
        r.meta.pop("_bs_agg_mode", None)


# ---------------------------------------------------------------------------
# Cascade evaluation (async, with adaptive thresholds)
# ---------------------------------------------------------------------------

def _stratified_sample(
    qa_pool: list[EvalSample],
    sum_pool: list[EvalSample],
    n_per_task: int,
    exclude_ids: Optional[set] = None,
) -> list[EvalSample]:
    """Sample up to n_per_task from each task pool; return concatenated list.

    If exclude_ids is given, skip samples already evaluated (used for S3 top-up).
    Missing pools gracefully degrade (e.g. all-QA batch returns n_per_task samples).
    """
    exclude = exclude_ids or set()
    qa_avail = [s for s in qa_pool if s.sample_id not in exclude]
    sum_avail = [s for s in sum_pool if s.sample_id not in exclude]
    qa_pick = random.sample(qa_avail, min(n_per_task, len(qa_avail)))
    sum_pick = random.sample(sum_avail, min(n_per_task, len(sum_avail)))
    return qa_pick + sum_pick


async def cascade_evaluate_async(
    compress_fn: Callable[[str], str],
    samples: list[EvalSample],
    config: Config,
    cascade_cfg: CascadeConfig = CascadeConfig(),
    iteration: int = 0,
    total_iterations: int = 50,
    population_best_acc: float = 0.0,
) -> tuple[str, Optional[dict], Optional[Artifact]]:
    """Multi-stage dual-task cascade with stratified sampling.

    Each stage's sample_size is PER TASK — S1=2 means 2 QA + 2 summary, etc.
    Per-task gates at S2 and S3: any single task failure eliminates the candidate.
    S4 dynamic trigger: stage3_acc ≥ max(pop_best × 0.98, 0.4).
    """
    # ---- Split samples by task for stratified sampling ----
    qa_pool = [s for s in samples if s.task == "qa"]
    sum_pool = [s for s in samples if s.task == "summary"]

    # ---- Stage 1: compression-ratio pre-filter (0 LLM calls) ----
    s1_samples = _stratified_sample(qa_pool, sum_pool, cascade_cfg.stage1_sample_size)
    ratios = []
    for s in s1_samples:
        try:
            compressed = compress_fn(s.text)
            if not compressed or not compressed.strip():
                return "filtered_s1", None, Artifact(stderr="Empty output")
            ratios.append(safe_token_len(s.text) / safe_token_len(compressed))
        except Exception as e:
            return "filtered_s1", None, Artifact(stderr=str(e))

    avg_ratio = float(np.mean(ratios)) if ratios else 0.0
    if avg_ratio < cascade_cfg.stage1_min_ratio:
        return "filtered_s1", None, Artifact(
            improvement_hint=f"Compression ratio {avg_ratio:.1f}x too low.")
    if avg_ratio > cascade_cfg.stage1_max_ratio:
        return "filtered_s1", None, Artifact(
            improvement_hint=f"Compression ratio {avg_ratio:.1f}x too extreme.")

    # ---- Adaptive per-task thresholds for S2/S3 ----
    acc_threshold, event_threshold = cascade_cfg.get_stage2_thresholds(
        iteration, total_iterations, population_best_acc
    )
    _task_thresholds: dict[str, tuple[float, float]] = {}
    for _t in {s.task for s in samples}:
        _tcfg = config.get_task_config(_t)
        _t_acc = _tcfg.cascade_acc_threshold if _tcfg.cascade_acc_threshold is not None else acc_threshold
        _t_evt = _tcfg.cascade_event_threshold if _tcfg.cascade_event_threshold is not None else event_threshold
        _task_thresholds[_t] = (_t_acc, _t_evt)

    # ---- Stage 2: 5 QA + 5 summary (stratified, parallel) ----
    s2_samples = _stratified_sample(qa_pool, sum_pool, cascade_cfg.stage2_sample_size)
    sem = asyncio.Semaphore(config.max_concurrent_evals)

    async def _eval_limited(sample):
        async with sem:
            return await evaluate_with_repeats_async(
                compress_fn, sample, config, n_repeats=config.eval_repeats
            )

    # Was 600s, bumped to 1200s because a single judge full-retry chain
    # (250s × 3 retries inside _proxy_generate, × 3 attempts inside
    # score_llm_judge_binary_async) can exceed 600s under sustained 429,
    # which would cause false s2_timeout filtering of otherwise-good
    # candidates. The OpenEvolve outer evaluator.timeout (2700s in
    # config.yaml) still bounds the whole cascade.
    try:
        s2_results = await asyncio.wait_for(
            asyncio.gather(*[_eval_limited(s) for s in s2_samples]),
            timeout=1200.0,
        )
    except asyncio.TimeoutError:
        return "filtered_s2", None, Artifact(
            stderr="S2 timeout (>600s) — likely API outage or local-GPU stall",
            improvement_hint="[s2_timeout]",
        )
    s2_avg = average_results(s2_results)
    s2_artifact = merge_artifacts(s2_results)

    # actually drawn at S2. When cascade_cfg.baseline_per_sample is empty,
    # dynamic_threshold returns None and we fall back to the per-task static
    # thresholds (legacy behavior).
    _s2_sample_ids = [r.sample_id for r in s2_results]
    _s2_dyn_base = cascade_cfg.dynamic_threshold(_s2_sample_ids)
    _s2_global_threshold = None
    if _s2_dyn_base is not None:
        _s2_global_threshold = _s2_dyn_base * cascade_cfg.stage2_threshold_multiplier
        s2_artifact.improvement_hint += (
            f" [s2_dyn_threshold={_s2_global_threshold:.3f} "
            f"(={_s2_dyn_base:.3f}×{cascade_cfg.stage2_threshold_multiplier:.2f}, "
            f"n_samples={len(_s2_sample_ids)})]"
        )

    # Per-task gate: any single task failure eliminates the candidate.
    #   _fitness_qa        → uses normalized_acc only
    #   _fitness_summary   → uses normalized_acc (ROUGE), bertscore_f1,
    #                        entity_halluc_rate
    # Neither uses event_retention or the Layer-2 hallucination_score, so we no
    # longer gate S2 on those. They'd systematically shape the search against
    # candidates that score well on the real fitness signals — codex-round-2 #1.
    # The event_retention gate is still available as an opt-in for anyone who
    # sets TaskConfig.cascade_event_threshold explicitly.
    for _t, _t_results in _group_by_task(s2_results).items():
        _t_acc_th, _t_evt_th = _task_thresholds.get(_t, (acc_threshold, event_threshold))
        if _s2_global_threshold is not None:
            _t_acc_th = _s2_global_threshold
        _t_avg = _average_fields(_t_results)
        # MIN(MEAN) = min(direct_overall_acc, recon_overall_acc) instead of
        # MEAN(MIN) = mean over samples of per-sample min. MIN(MEAN) is
        # "the weaker path's overall accuracy" — strictly larger than
        # MEAN(MIN). The trade-off is that MEAN(MIN) measures "both paths
        # succeed on same sample" which aligns more with dual-path probing
        # claim, but is too strict for evolution (few candidates pass).
        _fit_acc = min(_t_avg.get("direct_qa_acc", 0.0),
                       _t_avg.get("reconstruct_qa_acc", 0.0))
        if _fit_acc < _t_acc_th:
            s2_artifact.improvement_hint += f" [{_t} fit(min-of-means)={_fit_acc:.2f} < {_t_acc_th:.2f} (d={_t_avg.get('direct_qa_acc',0):.2f}, r={_t_avg.get('reconstruct_qa_acc',0):.2f})]"
            return "filtered_s2", s2_avg, s2_artifact
        _explicit_evt = config.get_task_config(_t).cascade_event_threshold is not None
        if _explicit_evt and config.enable_event_scoring and _t_avg["event_retention"] < _t_evt_th:
            s2_artifact.improvement_hint += f" [{_t} evt={_t_avg['event_retention']:.2f} < {_t_evt_th:.2f}]"
            return "filtered_s2", s2_avg, s2_artifact

    # ---- Stage 3: top up to 15 QA + 15 summary; expensive metrics land here ----
    evaluated_ids = {r.sample_id for r in s2_results}

    # Count survivors per task to know how many more we need
    s2_by_task = _group_by_task(s2_results)
    # v4: S3 multi-seed noise reduction. K=cascade_cfg.s3_num_seeds multiplies
    # the extras target so final averaging is over more samples. S2 survivors
    # are reused (shared across seeds) to keep cost low — actual effective n
    # is S2_n + K × (stage3_sample_size - S2_survivors_per_task).
    _s3_k = max(1, int(getattr(cascade_cfg, "s3_num_seeds", 1)))
    _s3_target = cascade_cfg.stage3_sample_size * _s3_k
    extra_qa_n = max(0, _s3_target - len(s2_by_task.get("qa", [])))
    extra_sum_n = max(0, _s3_target - len(s2_by_task.get("summary", [])))

    qa_extra = random.sample(
        [s for s in qa_pool if s.sample_id not in evaluated_ids],
        min(extra_qa_n, len([s for s in qa_pool if s.sample_id not in evaluated_ids])),
    )
    sum_extra = random.sample(
        [s for s in sum_pool if s.sample_id not in evaluated_ids],
        min(extra_sum_n, len([s for s in sum_pool if s.sample_id not in evaluated_ids])),
    )
    s3_new = qa_extra + sum_extra
    if s3_new:
        try:
            extra_results = await asyncio.wait_for(
                asyncio.gather(*[_eval_limited(s) for s in s3_new]),
                timeout=900.0,
            )
        except asyncio.TimeoutError:
            return "filtered_s3", s2_avg, merge_artifacts([
                s2_artifact,
                Artifact(stderr="S3 timeout (>900s)", improvement_hint="[s3_timeout]"),
            ])
        all_results = list(s2_results) + list(extra_results)
    else:
        all_results = list(s2_results)

    # S3 batched BERTScore backfill: one forward pass across all summary
    # results (including the S2 ones that were deferred). Must run BEFORE
    # average_results / merge_artifacts so avg_result["bertscore_f1"] reflects
    # the real values.
    if config.enable_bertscore:
        _fill_summary_bertscore_batch(all_results)

    avg_result = average_results(all_results)
    merged_artifact = merge_artifacts(all_results)

    # (= S2 survivors + S3 top-ups). No × multiplier this time — S3 sample
    # size (15/task by default) is large enough that the unmultiplied bar is
    # the right "real signal" check.
    _s3_sample_ids = [r.sample_id for r in all_results]
    _s3_dyn_base = cascade_cfg.dynamic_threshold(_s3_sample_ids)
    _s3_global_threshold = _s3_dyn_base   # may be None → fallback to static
    if _s3_global_threshold is not None:
        merged_artifact.improvement_hint += (
            f" [s3_dyn_threshold={_s3_global_threshold:.3f} "
            f"(n_samples={len(_s3_sample_ids)})]"
        )

    # S3 per-task gate (same fidelity checks as S2, on the larger sample)
    for _t, _t_results in _group_by_task(all_results).items():
        _t_acc_th, _t_evt_th = _task_thresholds.get(_t, (acc_threshold, event_threshold))
        if _s3_global_threshold is not None:
            _t_acc_th = _s3_global_threshold
        _t_avg = _average_fields(_t_results)
        _fit_acc = min(_t_avg.get("direct_qa_acc", 0.0),
                       _t_avg.get("reconstruct_qa_acc", 0.0))
        if _fit_acc < _t_acc_th:
            merged_artifact.improvement_hint += f" [s3 {_t} fit(min-of-means)={_fit_acc:.2f} < {_t_acc_th:.2f} (d={_t_avg.get('direct_qa_acc',0):.2f}, r={_t_avg.get('reconstruct_qa_acc',0):.2f})]"
            return "filtered_s3", avg_result, merged_artifact
    if config.enable_hallucination_detection and avg_result.get("hallucination_score", 0) > 0.5:
        merged_artifact.improvement_hint += f" [s3 hallucination={avg_result['hallucination_score']:.2f} > 0.5]"
        return "filtered_s3", avg_result, merged_artifact

    # ---- Stage 4: dynamic trigger on acc > max(pop_best × 0.98, abs_floor) ----
    # value as abs_floor (the same number that S3 itself just passed); else
    # fall back to the static stage4_abs_floor (=0.40) from CascadeConfig.
    s4_gate = cascade_cfg.stage4_gate(population_best_acc, abs_floor=_s3_global_threshold)
    _avg_fit_acc = min(avg_result.get("direct_qa_acc", 0.0),
                       avg_result.get("reconstruct_qa_acc", 0.0))
    if config.enable_full_stage and _avg_fit_acc >= s4_gate:
        from dataclasses import replace as _dc_replace
        full_config = _dc_replace(
            config,
            proxy_model=config.full_model,
            comprehension_model=config.full_model,
        )
        s4_samples = _stratified_sample(qa_pool, sum_pool, cascade_cfg.stage4_sample_size)

        async def _eval_full(sample):
            async with sem:
                return await evaluate_async(compress_fn, sample, full_config)

        # full-fidelity evals per task with full_model — typically the
        # strongest receiver). 1200s budget to allow long-ctx prefill.
        try:
            full_results = await asyncio.wait_for(
                asyncio.gather(*[_eval_full(s) for s in s4_samples]),
                timeout=1200.0,
            )
        except asyncio.TimeoutError:
            # S4 timeout — return what we have from S3 and mark untriggered.
            avg_result["s4_triggered"] = False
            avg_result["s4_gate"] = s4_gate
            avg_result["s4_timeout"] = True
            return "ok", avg_result, merged_artifact
        # S4 batched BERTScore backfill too — full-model summary samples also
        # carry deferred _bs_pending entries via evaluate_async.
        if config.enable_bertscore:
            _fill_summary_bertscore_batch(full_results)
        full_avg = average_results(full_results)
        avg_result["full_normalized_acc"] = full_avg["normalized_acc"]
        avg_result["full_event_retention"] = full_avg["event_retention"]
        avg_result["s4_triggered"] = True
        avg_result["s4_gate"] = s4_gate
    else:
        avg_result["s4_triggered"] = False
        avg_result["s4_gate"] = s4_gate

    return "ok", avg_result, merged_artifact


def _group_by_task(results: list[EvalResult]) -> dict[str, list[EvalResult]]:
    """Group EvalResults by sample.task for per-task gating."""
    out: dict[str, list[EvalResult]] = {}
    for r in results:
        out.setdefault(r.task, []).append(r)
    return out
