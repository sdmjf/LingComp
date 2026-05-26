"""V2 structured failure localization (2026-04-18).

Triggered when shadow overall_delta regresses by >= 0.02 vs the previous
snapshot. For up to N randomly-selected samples from the shadow manifest,
ask the proxy LLM to diagnose what the compressor dropped, distorted, or
hallucinated. Results are written onto `Program.artifact.failure_summary`
and into `failure_localization.jsonl` for offline inspection.

Schema is deliberately small so the LLM can produce valid JSON reliably.
When parsing fails, we fall back to storing the raw text — the localizer
never raises into the evolution loop.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
from typing import Any, Callable, Optional

from evolve_compressor_mb.config import Config
from evolve_compressor_mb.data_types import EvalSample
from evolve_compressor_mb.llm_interface import call_llm_async


SYSTEM_PROMPT = """You are an expert at analysing text-compression failures.
You will be shown ORIGINAL text, its COMPRESSED form, and a QA question the
compressed text should still support. Diagnose the compression in a small,
structured JSON object.

Respond with ONE JSON object, no prose. Schema (all fields required):
{
  "missing_facts":        [string, ...],   // facts present in original, absent in compressed (<=5, terse)
  "distorted_facts":      [ {"original": str, "distorted": str}, ... ],  // meaning shifts (<=3)
  "hallucinated_facts":   [string, ...],   // claims in compressed not in original (<=3)
  "answer_support_missing": true|false,    // did compression drop the fact needed to answer the question?
  "compression_failure_type": "entity_loss" | "relation_loss" | "temporal_collapse" | "hallucination" | "answer_support_loss" | "other",
  "receiver_disagreement": true|false      // did the receiver answer differently on compressed vs full text?
}
Keep each list short. Terse strings are fine. No markdown, no commentary."""


ALLOWED_FAILURE_TYPES = {
    "entity_loss", "relation_loss", "temporal_collapse",
    "hallucination", "answer_support_loss", "other",
}


def _build_user_prompt(
    original: str,
    compressed: str,
    question: str,
    gold_answer: str,
    full_answer: str,
    compressed_answer: str,
) -> str:
    return (
        f"ORIGINAL:\n{original[:1200]}\n\n"
        f"COMPRESSED:\n{compressed[:1200]}\n\n"
        f"QUESTION: {question}\n"
        f"GOLD ANSWER: {gold_answer}\n"
        f"FULL-TEXT RECEIVER ANSWER: {full_answer}\n"
        f"COMPRESSED-TEXT RECEIVER ANSWER: {compressed_answer}\n\n"
        "Return the diagnostic JSON now."
    )


def _parse_response(raw: str) -> dict:
    """Best-effort JSON extraction. Returns a sanitized dict or raw fallback."""
    # Strip common code-fence wrappers.
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```\s*$", "", text)
    # Find the first {...} block; LLMs sometimes add a stray sentence.
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    payload = m.group(0) if m else text
    try:
        obj = json.loads(payload)
    except Exception:
        return {"raw": raw[:500], "parse_error": True}
    if not isinstance(obj, dict):
        return {"raw": raw[:500], "parse_error": True}
    # Sanitize: clamp list sizes + enforce enum.
    out: dict = {
        "missing_facts": list(obj.get("missing_facts", []))[:5],
        "distorted_facts": list(obj.get("distorted_facts", []))[:3],
        "hallucinated_facts": list(obj.get("hallucinated_facts", []))[:3],
        "answer_support_missing": bool(obj.get("answer_support_missing", False)),
        "receiver_disagreement": bool(obj.get("receiver_disagreement", False)),
    }
    ft = str(obj.get("compression_failure_type", "other") or "other").lower()
    if ft not in ALLOWED_FAILURE_TYPES:
        ft = "other"
    out["compression_failure_type"] = ft
    return out


async def localize_one(
    sample: EvalSample,
    compressed: str,
    full_answer: str,
    compressed_answer: str,
    config: Config,
) -> dict:
    """Run one diagnostic LLM call. Never raises; returns a (possibly empty) dict."""
    prompt = (
        SYSTEM_PROMPT + "\n\n"
        + _build_user_prompt(
            original=sample.text,
            compressed=compressed,
            question=sample.question,
            gold_answer=sample.answer,
            full_answer=full_answer,
            compressed_answer=compressed_answer,
        )
    )
    try:
        raw = await call_llm_async(prompt, model=config.proxy_model, config=config)
    except Exception as e:
        return {"sample_id": sample.sample_id, "error": f"{type(e).__name__}: {e}"}
    parsed = _parse_response(raw)
    parsed["sample_id"] = sample.sample_id
    return parsed


async def localize_regression(
    compress_fn: Callable[[str], str],
    shadow_samples: list[EvalSample],
    config: Config,
    baseline_cache: dict,
    max_samples: int = 5,
) -> list[dict]:
    """Pick up to `max_samples` samples from the manifest, compute the two
    receiver answers (full vs compressed) and produce structured diagnostics.

    Uses proxy_model for all calls. Relies on baseline_cache for full-text
    receiver answers when available; otherwise calls through. Per-sample
    failures are caught so one bad sample doesn't drop the batch.
    """
    if not shadow_samples or max_samples <= 0:
        return []
    # Lazy imports to avoid circular dependencies at module load.
    from evolve_compressor_mb.scoring import build_prompt

    rng = random.Random(config.random_seed + 301)
    picks = rng.sample(shadow_samples, min(max_samples, len(shadow_samples)))
    sem = asyncio.Semaphore(max(1, config.max_concurrent_evals))

    async def _one(sample: EvalSample) -> Optional[dict]:
        async with sem:
            try:
                compressed = compress_fn(sample.text) or ""
                if not compressed.strip():
                    compressed = " ".join(sample.text.split()[:config.fallback_words])
            except Exception:
                compressed = " ".join(sample.text.split()[:config.fallback_words])
            prompt_comp = build_prompt(compressed, sample)
            try:
                comp_ans = await call_llm_async(
                    prompt_comp, model=config.proxy_model, config=config,
                )
            except Exception:
                comp_ans = ""
            # Pull full-text answer from cache when possible — cheaper than
            # another LLM call. Shape of `baseline_cache` for proxy is a
            # list of accs, not the raw answer text — so we still hit the
            # LLM for the raw receiver answer, but the localizer is only
            # called a handful of times per regression.
            try:
                full_ans = await call_llm_async(
                    build_prompt(sample.text, sample),
                    model=config.proxy_model, config=config,
                )
            except Exception:
                full_ans = ""
            return await localize_one(
                sample, compressed, full_ans, comp_ans, config,
            )

    results = await asyncio.gather(*[_one(s) for s in picks], return_exceptions=True)
    out: list[dict] = []
    for r in results:
        if isinstance(r, Exception):
            out.append({"error": f"{type(r).__name__}: {r}"})
        elif r is not None:
            out.append(r)
    return out
