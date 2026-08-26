#!/usr/bin/env python3
"""Run the LLM semantic compression evolution experiment.

All receiver models use OpenRouter API (parallel).
Judge + mutator use a separate API proxy.

Usage:
    # Full run with baseline filter + evolution:
    python run_experiment.py

    # Resume from checkpoint:
    python run_experiment.py --resume

    # Custom settings:
    python run_experiment.py --iterations 200 --eval-repeats 2 --max-evals 5
"""

from __future__ import annotations

import argparse
import asyncio
import ast
import json
import os
import random
import re
import sys
import time

from typing import Optional

import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from evolve_compressor_mb.config import Config, TaskConfig
from evolve_compressor_mb.data_types import FitnessConfig, CascadeConfig, EvalSample
from evolve_compressor_mb.engine import evolve
from evolve_compressor_mb.evaluation import evaluate_async
from evolve_compressor_mb.llm_interface import register_llm_backend

# =========================================================================
# API Configuration
# =========================================================================

# OpenRouter — receiver models (parallel API calls)
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_API_KEY = os.environ.get(
    "OPENROUTER_API_KEY",
    "REDACTED_OPENROUTER_KEY_2",
)

# Proxy — weak / medium / strong mutator + judge, routed through a unified
# OpenAI-compatible endpoint. Both URL and key are configurable via env vars
# so we can swap providers without code changes.
#   PROXY_BASE_URL: full chat-completions base (default: proxy v1)
#   PROXY_API_KEY:  bearer token for the proxy provider
# was rotated. Both providers expose the same OpenAI-compatible schema, so the
# rest of the code is untouched.
# Stream-mode quirk observed on proxy may not apply here; _proxy_generate
# still forces stream=True for every model_key as a safe default.
PROXY_BASE_URL = os.environ.get("PROXY_BASE_URL", "")
PROXY_API_KEY = os.environ.get(
    "PROXY_API_KEY",
    "",   # must be supplied via env; no hardcoded default
)
# fires dozens of concurrent calls (cascade B/C semantic-equivalence scoring);
# some proxies (e.g. packyapi gpt-5.4-mini) 400 under that concurrency while
# the serial mutator on the same proxy is fine. Set JUDGE_BASE_URL +
# JUDGE_API_KEY to route the judge tier to a concurrency-stable endpoint while
# the mutator keeps PROXY_BASE_URL. Empty → judge shares PROXY_BASE_URL.
JUDGE_BASE_URL = os.environ.get("JUDGE_BASE_URL", "")
JUDGE_API_KEY = os.environ.get("JUDGE_API_KEY", "")

# vip_4_ds_pro = deepseek-v4-pro, vip_4_ds_flash = deepseek-v4-flash, claude
# group = anthropic). Each group needs its own key. Per-tier env vars below
# override the global PROXY_API_KEY for that tier. If a tier-specific var is
# unset, falls back to PROXY_API_KEY (legacy single-key path).
PROXY_KEYS_BY_TIER = {
    # when set, spreading load off the shared GPT key. Falls back to GPT key.
    "weak":     os.environ.get("PROXY_API_KEY_GPT_MINI",
                os.environ.get("PROXY_API_KEY_GPT",      PROXY_API_KEY)),
    "medium":   os.environ.get("PROXY_API_KEY_DS_PRO",   PROXY_API_KEY),
    "strong":   os.environ.get("PROXY_API_KEY_GPT",      PROXY_API_KEY),
    "feedback": os.environ.get("PROXY_API_KEY_CLAUDE",   PROXY_API_KEY),
    "judge":    os.environ.get("PROXY_API_KEY_GPT_MINI",
                os.environ.get("PROXY_API_KEY_GPT",      PROXY_API_KEY)),
}

# Strong/judge channel kept for backward compat — judge is currently disabled
# via TaskConfig, so this client is initialized but never called. Same
# endpoint as PROXY_* (single key).
STRONG_BASE_URL = PROXY_BASE_URL
STRONG_API_KEY = PROXY_API_KEY

# =========================================================================
# Model registries
# =========================================================================

RECEIVER_REGISTRY = {
    # returning 400s for qwen25; pin qwen25 to Together's fp8 endpoint. Keep
    # llama31 off friendli + cloudflare (any other provider is fine). gemma3
    # unrestricted. `provider` is forwarded as extra_body at the call site.
    "qwen25":  {"model_id": "qwen/qwen-2.5-7b-instruct",        "type": "standard",
                "provider": {"only": ["together"], "quantizations": ["fp8"]}},
    "llama31": {"model_id": "meta-llama/llama-3.1-8b-instruct",  "type": "standard",
                "provider": {"ignore": ["friendli", "cloudflare"]}},
    "gemma3":  {"model_id": "google/gemma-3-12b-it",            "type": "standard"},
    # on google/gemma-3-12b-it, so we throttle it via _RECEIVER_SEM_LIMITS below
    # (gemma3=1 inflight, qwen25/llama31=6 inflight).
    # receivers. For each receiver R, comprehension_model rotates into the
    # OTHER 2 receivers so no receiver ever judges its own decoded output
    # (see multi_receiver_evaluate_async → _eval_one).
}

# OpenRouter plan handles gemma3 at this level (earlier 786-429 storm in smoke
# was with NO sem at all, not sem=6). If 429s reappear during 400-sample run,
# revert gemma3 to 1.
# A pilot running in PARALLEL with another sets =3 so the two pilots' combined
# receiver concurrency stays under the shared OpenRouter provider's threshold.
_RECEIVER_SEM_DEFAULT: int = int(os.environ.get("RECEIVER_SEM_LIMIT", "6"))
_RECEIVER_SEM_LIMITS: dict[str, int] = {
    "gemma3":  _RECEIVER_SEM_DEFAULT,
    "qwen25":  _RECEIVER_SEM_DEFAULT,
    "llama31": _RECEIVER_SEM_DEFAULT,
}

# (gemini-3-flash → gemini-3-flash-preview; claude-opus-4-6-20260201 →
# claude-opus-4-6). All tiers still force stream=True.
PROXY_MODEL_MAP = {
    "weak":     "gpt-5.4-mini",
    "medium":   "deepseek-v4-pro",
    "strong":   "gpt-5.5",
    # Feedback / prompt-enhance critic — reasoning-heavy trajectory analysis.
    "feedback": "claude-opus-4-7",
    # deepseek emits reasoning_content even with enable_thinking=False, which
    # eats max_tokens before any visible content reaches us (137 EMPTY retries
    # per smoke). gpt-5.4-mini has NO reasoning mode, just answers — cheap,
    # fast, available on the same GPT key as weak/strong tiers.
    "judge":    "gpt-5.4-mini",
}

# "judge" → claude-opus-4-7 which made routing_backend divert judge calls
# through _strong_generate (using the global STRONG_API_KEY = GPT-tier key in
# our multi-key setup) → 503 "vip_2 claude-opus-4-7 no available channel" then slow
# fallback to F1. Judge now routes exclusively through _proxy_generate via
# PROXY_MODEL_MAP["judge"] (deepseek-v4-flash + DS_FLASH key).
# _strong_generate function kept for dead-code, no callers.
STRONG_MODEL_MAP: dict[str, str] = {}

# Combined for backward compat
API_MODEL_MAP = {**PROXY_MODEL_MAP, **STRONG_MODEL_MAP}

# =========================================================================
# API clients + generation functions
# =========================================================================

import openai as _openai

_receiver_client: _openai.AsyncOpenAI | None = None
_proxy_client: _openai.AsyncOpenAI | None = None
_strong_client: _openai.AsyncOpenAI | None = None
_PROXY_CLIENTS_BY_TIER: dict[str, _openai.AsyncOpenAI] = {}

# Concurrency cap for the proxy/judge channel.
# because proxy queues incoming judge calls account-side. Letting ~30 calls
# in flight at once made the queue tail wait minutes → 90s timeouts → retry
# storm. Capping in-flight to 4 keeps the server-side queue short enough
# that the 240s timeout almost never trips.
_JUDGE_SEM: asyncio.Semaphore | None = None
_JUDGE_MAX_INFLIGHT = 4

# Per-model receiver semaphores, built lazily inside _init_clients (semaphores
# must be created on the event loop they will run on).
_RECEIVER_SEMS: dict[str, asyncio.Semaphore] = {}


def _init_clients():
    global _receiver_client, _proxy_client, _strong_client, _JUDGE_SEM, _RECEIVER_SEMS
    global _PROXY_CLIENTS_BY_TIER
    _receiver_client = _openai.AsyncOpenAI(
        api_key=OPENROUTER_API_KEY, base_url=OPENROUTER_BASE_URL,
    )
    _proxy_client = _openai.AsyncOpenAI(
        api_key=PROXY_API_KEY, base_url=PROXY_BASE_URL,
    )
    _strong_client = _openai.AsyncOpenAI(
        api_key=STRONG_API_KEY, base_url=STRONG_BASE_URL,
    )
    # may have its own API key (different proxy group); base_url is shared.
    # _proxy_generate picks the client based on model_key.
    _PROXY_CLIENTS_BY_TIER = {
        tier: _openai.AsyncOpenAI(api_key=key, base_url=PROXY_BASE_URL)
        for tier, key in PROXY_KEYS_BY_TIER.items() if key
    }
    # so the mutator can stay on a proxy that the concurrent judge load breaks.
    if JUDGE_BASE_URL and JUDGE_API_KEY:
        _PROXY_CLIENTS_BY_TIER["judge"] = _openai.AsyncOpenAI(
            api_key=JUDGE_API_KEY, base_url=JUDGE_BASE_URL,
        )
        print(f"  [proxy] judge tier → separate endpoint {JUDGE_BASE_URL}", flush=True)
    print(f"  [proxy] base_url={PROXY_BASE_URL}", flush=True)
    print(f"  [proxy] tier keys configured: "
          f"{[t for t, k in PROXY_KEYS_BY_TIER.items() if k]}", flush=True)
    # Must construct inside a function — asyncio.Semaphore binds to the
    # running event loop at construction time.
    _JUDGE_SEM = asyncio.Semaphore(_JUDGE_MAX_INFLIGHT)
    # Per-model receiver semaphores (gemma3 throttled to 1 inflight)
    _RECEIVER_SEMS = {
        m: asyncio.Semaphore(_RECEIVER_SEM_LIMITS.get(m, 4))
        for m in RECEIVER_REGISTRY
    }


def _strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


_QWEN25_API_TOKEN_LIMIT = 32_000  # OpenRouter's qwen-2.5-7b-instruct hard ceiling
_QWEN25_SAFE_TOKEN_LIMIT = 28_000  # leave headroom for question + output
# Rough char→token ratio (Qwen tokenizer ≈ 4 chars/token on English prose)
_QWEN25_CHARS_PER_TOKEN = 4.0

# Recognized values of the QWEN25_BACKEND env var. See _receiver_generate.
_QWEN25_BACKENDS = ("api", "hybrid", "remote", "local")


def _resolve_qwen25_backend() -> str:
    """Return one of: api | hybrid | remote | local.

    Priority: QWEN25_BACKEND env > QWEN25_FORCE_LOCAL=1 (legacy) > 'hybrid' default.
    Unrecognized values silently fall back to 'hybrid'.
    """
    raw = os.environ.get("QWEN25_BACKEND", "").lower().strip()
    if raw in _QWEN25_BACKENDS:
        return raw
    if os.environ.get("QWEN25_FORCE_LOCAL", "0") == "1":
        return "local"
    return "hybrid"


def _truncate_prompt_for_qwen25(prompt: str) -> tuple[str, bool]:
    """If prompt exceeds OpenRouter's qwen-2.5-7b 32K limit, truncate the TEXT
    body (between 'TEXT:' and 'QUESTION:') to fit, preserving the question +
    options + answer instructions intact.

    Returns (possibly_truncated_prompt, was_truncated).
    """
    # Cheap char-count check first
    if len(prompt) <= _QWEN25_SAFE_TOKEN_LIMIT * _QWEN25_CHARS_PER_TOKEN:
        return prompt, False
    # The build_prompt format puts "TEXT:\n{ctx}\n\nQUESTION:" — so we cut the
    # TEXT body. Find the markers.
    text_marker = "TEXT:\n"
    q_marker = "\n\nQUESTION:"
    t_start = prompt.find(text_marker)
    q_start = prompt.find(q_marker)
    if t_start < 0 or q_start < 0 or q_start <= t_start:
        # Format we don't recognize — just truncate from the end of the prompt,
        # keeping the start (which usually has the instructions).
        budget = int(_QWEN25_SAFE_TOKEN_LIMIT * _QWEN25_CHARS_PER_TOKEN)
        return prompt[:budget], True
    text_body_start = t_start + len(text_marker)
    text_body_end = q_start
    # Total overhead = everything outside the TEXT body
    overhead = len(prompt) - (text_body_end - text_body_start)
    text_budget = int(_QWEN25_SAFE_TOKEN_LIMIT * _QWEN25_CHARS_PER_TOKEN) - overhead
    if text_budget <= 0:
        # Pathological: question + options alone exceed budget. Truncate from end.
        budget = int(_QWEN25_SAFE_TOKEN_LIMIT * _QWEN25_CHARS_PER_TOKEN)
        return prompt[:budget], True
    truncated_body = prompt[text_body_start:text_body_start + text_budget]
    new_prompt = prompt[:text_body_start] + truncated_body + prompt[text_body_end:]
    return new_prompt, True


async def _receiver_generate(
    model_key: str, prompt: str, max_tokens: int = 256, temperature: float = 0,
    _max_retries: int = 5,
) -> str:
    # them deterministically instead of OpenRouter. Controlled by USE_LOCAL_GPU.
    try:
        from openevolve_based_gpu import local_models as _lm
        if _lm.is_local_gpu_enabled():
            return await _lm.generate(prompt, model_key, max_tokens=max_tokens,
                                       temperature=temperature)
    except ImportError:
        pass  # openevolve_based_gpu not available → fall through to OpenRouter
    cfg = RECEIVER_REGISTRY[model_key]
    constrained = (
        "IMPORTANT: Output ONLY the requested answer. "
        "No explanations, no preamble, no reasoning.\n\n" + prompt
    )
    #   api     : always OpenRouter; long prompts get truncated (lossy).
    #   hybrid  : short → OpenRouter; long → remote server (if QWEN25_REMOTE_URL
    #             set) else local llama.cpp in-process. Final fallback truncates.
    #   remote  : always route to remote llama.cpp server via QWEN25_REMOTE_URL.
    #             No fallback (returns "" on server failure).
    #   local   : always local in-process llama.cpp (legacy QWEN25_FORCE_LOCAL=1).
    # Legacy compat: QWEN25_FORCE_LOCAL=1 maps to backend='local' if QWEN25_BACKEND
    # is unset. Default backend is 'hybrid'.
    if model_key == "qwen25":
        est_tokens = len(constrained) / _QWEN25_CHARS_PER_TOKEN
        backend = _resolve_qwen25_backend()
        too_long = est_tokens > _QWEN25_SAFE_TOKEN_LIMIT
        use_heavy = (backend in ("local", "remote")) or (backend == "hybrid" and too_long)

        if use_heavy:
            # Tier 2: cache lookup
            try:
                import _qwen25_prompt_cache as _cache
                cached = _cache.get(constrained)
                if cached is not None:
                    return cached
            except ImportError:
                _cache = None  # type: ignore

            import local_qwen25_1m as _local
            remote_url = os.environ.get("QWEN25_REMOTE_URL", "").strip()

            # Tier 3a: remote server (preferred when configured)
            if backend in ("remote", "hybrid") and remote_url:
                try:
                    print(
                        f"  [qwen25-remote] routing {est_tokens:.0f} est. tokens → "
                        f"{remote_url}",
                        flush=True,
                    )
                    raw = await _local.generate_via_remote_url(
                        constrained,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        server_url=remote_url,
                    )
                    if _cache is not None:
                        try:
                            _cache.put(constrained, raw)
                        except Exception:
                            pass
                    return raw
                except Exception as e:
                    print(
                        f"  [qwen25-remote] failed ({type(e).__name__}: {e})",
                        flush=True,
                    )
                    if backend == "remote":
                        # Strict remote mode: no fallback. Return empty so the
                        # caller scores 0 and the run surfaces the problem.
                        return ""

            # Tier 3b: local in-process (only when explicitly local, OR hybrid
            # without a remote URL configured)
            if backend == "local" or (backend == "hybrid" and not remote_url):
                try:
                    if _local.is_available():
                        print(
                            f"  [qwen25-local] routing {est_tokens:.0f} est. tokens "
                            f"to local Qwen2.5-7B-Instruct-1M…",
                            flush=True,
                        )
                        raw = await _local.generate(
                            constrained, max_tokens=max_tokens, temperature=temperature
                        )
                        if _cache is not None:
                            try:
                                _cache.put(constrained, raw)
                            except Exception:
                                pass
                        return raw
                except Exception as e:
                    print(
                        f"  [qwen25-local] failed ({type(e).__name__}: {e})",
                        flush=True,
                    )
                if backend == "local":
                    # Strict local mode: no truncate fallback.
                    return ""

            # Tier 4: truncate + OpenRouter (hybrid fallback only)
            if backend == "hybrid":
                constrained, was_truncated = _truncate_prompt_for_qwen25(constrained)
                if was_truncated:
                    print(
                        f"  [qwen25-truncate] prompt cut to ~{_QWEN25_SAFE_TOKEN_LIMIT} "
                        f"tokens (was {est_tokens:.0f})",
                        flush=True,
                    )
            # Strict-mode fail-closed guard: prevent silent leak to OpenRouter
            # when backend is 'remote' but no URL was configured, or when
            # 'local' was requested but the GGUF / llama_cpp wasn't available.
            # Without this guard, the caller would unexpectedly burn API quota.
            elif backend == "remote":
                print(
                    f"  [qwen25-remote] no QWEN25_REMOTE_URL configured "
                    f"(backend=remote is strict, returning empty)",
                    flush=True,
                )
                return ""
            elif backend == "local":
                print(
                    f"  [qwen25-local] local llama.cpp unavailable "
                    f"(backend=local is strict, returning empty)",
                    flush=True,
                )
                return ""
        elif backend == "api" and too_long:
            # api mode: truncate when too long; never use local/remote.
            constrained, was_truncated = _truncate_prompt_for_qwen25(constrained)
            if was_truncated:
                print(
                    f"  [qwen25-truncate] api mode, prompt cut to "
                    f"~{_QWEN25_SAFE_TOKEN_LIMIT} tokens (was {est_tokens:.0f})",
                    flush=True,
                )
    # Per-model concurrency cap. For gemma3 (sem=1) this serializes calls so
    # we never exceed OpenRouter's free-tier rate limit. qwen25/llama31 get
    # sem=6 so they run concurrent. Falls back to no-cap if sem dict missing
    # (e.g., legacy callers that didn't go through _init_clients).
    # asyncio.wait_for. Default SDK timeout is None, which lets a stuck
    # OpenRouter socket hold a semaphore slot forever and silently stall
    # cascade gathers. 120s is well above 99th-percentile receiver call time
    # (long-ctx via local Q4 is on a separate code path).
    _RECEIVER_CALL_TIMEOUT = 120.0

    async def _call_receiver() -> str:
        resp = await _receiver_client.chat.completions.create(
            model=cfg["model_id"],
            messages=[{"role": "user", "content": constrained}],
            max_tokens=max_tokens,
            temperature=temperature,
            extra_body={"provider": cfg["provider"]} if cfg.get("provider") else None,
        )
        raw = resp.choices[0].message.content
        return raw.strip() if raw else ""

    sem = _RECEIVER_SEMS.get(model_key)
    for attempt in range(_max_retries):
        try:
            if sem is not None:
                async with sem:
                    text = await asyncio.wait_for(
                        _call_receiver(), timeout=_RECEIVER_CALL_TIMEOUT
                    )
            else:
                text = await asyncio.wait_for(
                    _call_receiver(), timeout=_RECEIVER_CALL_TIMEOUT
                )
            if cfg["type"] == "qwen3":
                text = _strip_think(text)
            return text
        except asyncio.TimeoutError:
            wait = 2 ** attempt * 3
            print(f"  [TIMEOUT] {model_key}: >{_RECEIVER_CALL_TIMEOUT}s, retry in {wait}s ({attempt+1}/{_max_retries})")
            await asyncio.sleep(wait)
        except _openai.RateLimitError:
            wait = 2 ** attempt * 5
            print(f"  [429] {model_key}: rate limited, retry in {wait}s ({attempt+1}/{_max_retries})")
            await asyncio.sleep(wait)
        except (_openai.InternalServerError, _openai.APIStatusError) as e:
            wait = 2 ** attempt * 3
            print(f"  [{e.status_code}] {model_key}: {e}, retry in {wait}s ({attempt+1}/{_max_retries})")
            await asyncio.sleep(wait)
        except Exception as e:
            if attempt < _max_retries - 1:
                print(f"  [ERROR] {model_key}: {e}, retry {attempt+1}/{_max_retries}")
                await asyncio.sleep(3)
            else:
                print(f"  [FATAL] {model_key}: {e}, all {_max_retries} retries exhausted")
                return ""
    return ""


_RECONSTRUCT_PROMPT = (
    "You are a reconstruction model. The compressed input may be in ANY of these "
    "formats: (a) prose text, (b) AMR in PENMAN notation with parentheses and "
    "roles like :ARG0 :ARG1 :location, (c) OpenIE triples formatted 'subj|verb|obj' "
    "separated by '||' or newlines, (d) a bullet list or '- ' fragments, or "
    "(e) telegraphic tokens with connective words dropped. Identify the format, "
    "parse it, and expand into coherent English prose that preserves ALL entities, "
    "numbers, and relationships. Do not add information not in the input. "
    "Output ONLY the reconstructed text, no preamble.\n\n"
    "Compressed: {compressed}\n\n"
    "Reconstructed:"
)


async def reconstruct_async(
    compressed: str,
    comp_model_key: str,
    max_tokens: int = 768,
    temperature: float = 0.0,
) -> str:
    """Expand a compressed fragment back into coherent prose.

    Used in dual-path evaluation: compressed → reconstructed → receiver QA.
    The comprehension/reconstruction model is one of the receivers (qwen25 /
    llama31 / gemma3), rotated by the caller to be different from the sample's
    QA receiver (avoids self-confounding). Temperature fixed to 0 for
    deterministic output.

    Backend routing (2026-04-22): if USE_LOCAL_GPU is set and local HF models
    are loaded, routes through them directly (fully deterministic). Otherwise
    routes through ``_receiver_generate`` so qwen25 long-context reconstructs
    correctly fall back to the local Q4 GGUF under QWEN25_BACKEND=hybrid
    (2026-05-14 fix — previously hit OpenRouter directly and 400'd at >32K).
    """
    prompt = _RECONSTRUCT_PROMPT.format(compressed=compressed)
    try:
        from openevolve_based_gpu import local_models as _lm
        if _lm.is_local_gpu_enabled():
            text = await _lm.generate(prompt, comp_model_key,
                                       max_tokens=max_tokens, temperature=temperature)
            return text or compressed  # degrade to compressed on empty
    except ImportError:
        pass
    # long-ctx → local Q4 GGUF routing. Falls back to compressed text if
    # the call returns empty (degrade gracefully).
    try:
        text = await _receiver_generate(
            comp_model_key, prompt,
            max_tokens=max_tokens, temperature=temperature,
        )
        return text or compressed
    except Exception as e:
        print(f"  [reconstruct] failed via _receiver_generate "
              f"({type(e).__name__}: {e}); degrading to compressed text",
              flush=True)
        return compressed


async def _receiver_generate_with_logprob(
    model_key: str, prompt: str, max_tokens: int = 256,
) -> tuple[str, float]:
    """Generate with logprobs via OpenRouter.

    OpenRouter supports logprobs for many models using the standard OpenAI format:
      logprobs=True, top_logprobs=N (1-20)
    See: https://openrouter.ai/docs/api/reference/parameters
    Falls back to neutral -0.5 if the model/provider doesn't support logprobs.
    """
    cfg = RECEIVER_REGISTRY[model_key]
    constrained = (
        "IMPORTANT: Output ONLY the requested answer. "
        "No explanations, no preamble, no reasoning.\n\n" + prompt
    )
    # Same per-model semaphore (gemma3 free-tier rate-limited)
    sem = _RECEIVER_SEMS.get(model_key)
    try:
        if sem is not None:
            async with sem:
                resp = await _receiver_client.chat.completions.create(
                    model=cfg["model_id"],
                    messages=[{"role": "user", "content": constrained}],
                    max_tokens=max_tokens, temperature=0,
                    logprobs=True, top_logprobs=1,
                    extra_body={"provider": cfg["provider"]} if cfg.get("provider") else None,
                )
        else:
            resp = await _receiver_client.chat.completions.create(
                model=cfg["model_id"],
                messages=[{"role": "user", "content": constrained}],
                max_tokens=max_tokens, temperature=0,
                logprobs=True, top_logprobs=1,
                extra_body={"provider": cfg["provider"]} if cfg.get("provider") else None,
            )
        raw = resp.choices[0].message.content
        text = raw.strip() if raw else ""
        if cfg["type"] == "qwen3":
            text = _strip_think(text)

        # Extract avg log-prob from OpenRouter response
        avg_lp = -0.5
        choice = resp.choices[0]
        if hasattr(choice, "logprobs") and choice.logprobs:
            lp_obj = choice.logprobs
            # Standard OpenAI format: logprobs.content is a list of token logprobs
            if hasattr(lp_obj, "content") and lp_obj.content:
                lps = [t.logprob for t in lp_obj.content if hasattr(t, "logprob") and t.logprob is not None]
                avg_lp = sum(lps) / len(lps) if lps else -0.5
            # Some providers return token_logprobs directly (legacy format)
            elif hasattr(lp_obj, "token_logprobs") and lp_obj.token_logprobs:
                lps = [lp for lp in lp_obj.token_logprobs if lp is not None]
                avg_lp = sum(lps) / len(lps) if lps else -0.5
        return text, avg_lp

    except Exception as e:
        # Model doesn't support logprobs — fall back to generation without
        try:
            text = await _receiver_generate(model_key, prompt, max_tokens)
        except Exception:
            text = ""
        return text, -0.5


async def _proxy_generate(
    prompt: str, model_key: str, temperature: float = 0,
    _max_retries: int | None = None, _timeout: float | None = None,
) -> str:
    """Proxy generation via OpenAI-compatible proxy.

    Per-key retry/timeout budgets (V11 2026-04-21):
      - weak    : 250s timeout, 3 retries (gpt-5.4-mini, stream)
      - medium  : 250s timeout, 3 retries (deepseek-v3.2, stream)
      - strong  : 500s timeout, 3 retries (claude-sonnet-4-6, stream)
      - feedback: 500s timeout, 3 retries (claude-opus-4-6, stream)

    proxy returns content=None on non-stream for some providers, so all
    tiers force stream=True and accumulate deltas.
    """
    if _max_retries is None:
        _max_retries = 3
    if _timeout is None:
        _timeout = 500.0 if model_key in ("strong", "feedback") else 250.0
    real_model = PROXY_MODEL_MAP.get(model_key, "gpt-5.4")

    # the legacy single _proxy_client if no tier-specific client was built.
    _client = _PROXY_CLIENTS_BY_TIER.get(model_key, _proxy_client) if _PROXY_CLIENTS_BY_TIER else _proxy_client

    # Force stream for all proxy tiers.
    _stream = True
    _max_tokens = 1024 if model_key in ("strong", "feedback") else 512

    # consumes max_tokens before any visible content appears (we observed
    # baseline runs hitting EMPTY content 137× in a single 4-iter cascade
    # because the 512-tok budget was burned on internal reasoning tokens).
    # `enable_thinking: false` disables reasoning → ~40% token reduction +
    # stable content. Probed empirically — gpt/claude models ignore unknown
    # params so this is safe to pass for all tiers via extra_body.
    _extra_body: dict = {}
    if real_model.startswith("deepseek-"):
        _extra_body["enable_thinking"] = False

    async def _non_stream() -> str:
        resp = await _client.chat.completions.create(
            model=real_model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=_max_tokens, temperature=temperature,
            extra_body=_extra_body if _extra_body else None,
        )
        raw = resp.choices[0].message.content
        return raw.strip() if raw else ""

    async def _stream_collect() -> str:
        stream = await _client.chat.completions.create(
            model=real_model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=_max_tokens, temperature=temperature,
            stream=True,
            extra_body=_extra_body if _extra_body else None,
        )
        chunks: list[str] = []
        async for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta and delta.content:
                chunks.append(delta.content)
        out = "".join(chunks).strip()
        return out

    # concurrent BLTCY judge calls don't fan out unbounded. cascade S2/S3 can
    # generate 60+ in-flight judge calls per candidate; without the cap they
    # trigger 429 storms and retry-backoff churn. Receiver-tier calls are
    # already throttled in `_receiver_generate` via `_RECEIVER_SEMS`.
    _judge_sem_ctx = _JUDGE_SEM if (model_key == "judge" and _JUDGE_SEM is not None) else None

    async def _do_one_attempt(attempt: int) -> tuple[bool, str]:
        """Returns (done, value). done=True means return value to caller."""
        try:
            if _stream:
                out = await asyncio.wait_for(_stream_collect(), timeout=_timeout)
            else:
                out = await asyncio.wait_for(_non_stream(), timeout=_timeout)
            if out:
                return True, out
            if attempt < _max_retries - 1:
                print(f"  [EMPTY] proxy {model_key} returned empty, retry {attempt+1}/{_max_retries}")
                await asyncio.sleep(3)
                return False, ""
            return True, ""
        except asyncio.TimeoutError:
            print(f"  [TIMEOUT] proxy {model_key} timed out ({_timeout}s), retry {attempt+1}/{_max_retries}")
        except _openai.RateLimitError:
            wait = 2 ** attempt * 5
            print(f"  [429] proxy {model_key} rate limited, retry in {wait}s...")
            await asyncio.sleep(wait)
        except (_openai.InternalServerError, _openai.APIStatusError) as e:
            wait = 2 ** attempt * 3
            print(f"  [{e.status_code}] proxy {model_key}: {e}, retry in {wait}s ({attempt+1}/{_max_retries})")
            await asyncio.sleep(wait)
        except Exception as e:
            if attempt < _max_retries - 1:
                print(f"  [ERROR] proxy {model_key}: {e}, retry {attempt+1}/{_max_retries}")
                await asyncio.sleep(3)
            else:
                print(f"  [FATAL] proxy {model_key}: {e}, all {_max_retries} retries exhausted")
                return True, ""
        return False, ""

    if _judge_sem_ctx is not None:
        async with _judge_sem_ctx:
            for attempt in range(_max_retries):
                done, value = await _do_one_attempt(attempt)
                if done:
                    return value
            return ""
    else:
        for attempt in range(_max_retries):
            done, value = await _do_one_attempt(attempt)
            if done:
                return value
        return ""


# Aipro-channel circuit breaker state (originally "strong" tier, now serves
# judge via proxy's claude-sonnet-4-6). After `threshold` consecutive
# empty/failed returns from _strong_generate, the breaker trips and all
# subsequent calls on this channel are auto-degraded to ``_proxy_generate``
# on the medium tier — this prevents a silently-broken provider from burning
# the entire formal-experiment budget on retries. The `tripped` flag is
# reported in the end-of-run summary.
_STRONG_CB = {
    "consecutive_empty": 0,
    "total_empty": 0,
    "total_ok": 0,
    "tripped": False,
    "threshold": 3,
}


async def _strong_generate(
    prompt: str, model_key: str = "judge", temperature: float = 0,
    _max_retries: int = 2, _timeout: float = 240.0,
) -> str:
    """Generate via the proxy channel (proxy, claude-sonnet-4-6).

    Historically this function served the "strong" tier (claude-opus-4-6 via
    proxy), but proxy's opus route silently hangs long prompts. As of
    2026-04-10 it serves JUDGE using claude-sonnet-4-6 on the same proxy
    endpoint — sonnet's long-prompt path is healthy (ping-verified).

    NOTE: proxy silently strips ``message.content`` on non-stream
    responses (tokens billed but body empty), so we always use ``stream=True``
    and accumulate deltas.

    Circuit breaker: tracks consecutive empty/failed returns. Once the
    threshold is hit, subsequent calls auto-degrade to ``_proxy_generate`` on
    the medium tier (gpt-5.4) — with a loud warning so post-hoc analysis
    can filter the affected iterations.
    """
    # Short-circuit: breaker already tripped → degrade immediately
    if _STRONG_CB["tripped"]:
        return await _proxy_generate(prompt, "medium", temperature=temperature)

    real_model = STRONG_MODEL_MAP.get(model_key, "claude-sonnet-4-6")

    async def _stream_collect() -> str:
        # Bound concurrent in-flight calls so the proxy server-side queue
        # stays short. Without this, ~30 simultaneous evaluate-phase judges
        # all queue up and the tail waits minutes — causing 90s timeouts.
        async with _JUDGE_SEM:
            stream = await _strong_client.chat.completions.create(
                model=real_model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=1024, temperature=temperature,
                stream=True,
            )
            chunks: list[str] = []
            async for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta and delta.content:
                    chunks.append(delta.content)
            return "".join(chunks)

    result = ""
    for attempt in range(_max_retries):
        try:
            raw = await asyncio.wait_for(_stream_collect(), timeout=_timeout)
            result = raw.strip() if raw else ""
            if result:
                break
            # Empty-on-success is proxy's characteristic failure mode.
            # Treat it as a retryable error so the 5-retry budget actually applies.
            if attempt < _max_retries - 1:
                print(f"  [EMPTY] strong {model_key} returned empty content, retry {attempt+1}/{_max_retries}")
                await asyncio.sleep(5)
                continue
            print(f"  [FATAL] strong {model_key} empty content after all {_max_retries} retries")
            break
        except asyncio.TimeoutError:
            print(f"  [TIMEOUT] strong {model_key} timed out ({_timeout}s), retry {attempt+1}/{_max_retries}")
            # Let the proxy server-side queue drain before re-queueing.
            # Immediate retry would just re-add the dropped slot to the same
            # queue tail, making things worse.
            if attempt < _max_retries - 1:
                await asyncio.sleep(30)
        except _openai.RateLimitError:
            wait = 2 ** attempt * 10
            print(f"  [429] strong {model_key} rate limited, retry in {wait}s...")
            await asyncio.sleep(wait)
        except (_openai.InternalServerError, _openai.APIStatusError) as e:
            wait = 2 ** attempt * 5
            print(f"  [{e.status_code}] strong {model_key}: {e}, retry in {wait}s ({attempt+1}/{_max_retries})")
            await asyncio.sleep(wait)
        except Exception as e:
            if attempt < _max_retries - 1:
                print(f"  [ERROR] strong {model_key}: {e}, retry {attempt+1}/{_max_retries}")
                await asyncio.sleep(5)
            else:
                print(f"  [FATAL] strong {model_key}: {e}, all {_max_retries} retries exhausted")
                result = ""

    # Update circuit breaker state based on the outcome
    if result:
        _STRONG_CB["consecutive_empty"] = 0
        _STRONG_CB["total_ok"] += 1
        return result

    _STRONG_CB["consecutive_empty"] += 1
    _STRONG_CB["total_empty"] += 1
    if (_STRONG_CB["consecutive_empty"] >= _STRONG_CB["threshold"]
            and not _STRONG_CB["tripped"]):
        _STRONG_CB["tripped"] = True
        print(
            f"\n  {'='*60}\n"
            f"  [CIRCUIT-BREAKER] Strong tier tripped after "
            f"{_STRONG_CB['consecutive_empty']} consecutive empty returns.\n"
            f"  Auto-degrading all subsequent strong calls to proxy medium.\n"
            f"  Total: ok={_STRONG_CB['total_ok']} empty={_STRONG_CB['total_empty']}\n"
            f"  {'='*60}\n",
            flush=True,
        )
        # Service this request from medium too, since strong already failed.
        return await _proxy_generate(prompt, "medium", temperature=temperature)
    return result


# =========================================================================
# Routing backend
# =========================================================================

_RECEIVER_KEYS = set(RECEIVER_REGISTRY.keys())
_PROXY_KEYS = set(PROXY_MODEL_MAP.keys())
_STRONG_KEYS = set(STRONG_MODEL_MAP.keys())


async def routing_backend(prompt: str, model: str, **kwargs) -> str:
    if model in _RECEIVER_KEYS:
        return await _receiver_generate(model, prompt, temperature=kwargs.get("temperature", 0))
    elif model in _STRONG_KEYS:
        return await _strong_generate(prompt, model, temperature=kwargs.get("temperature", 0))
    elif model in _PROXY_KEYS:
        return await _proxy_generate(prompt, model, temperature=kwargs.get("temperature", 0))
    else:
        return await _proxy_generate(prompt, "weak")


async def routing_logprob_backend(prompt: str, model: str, **kwargs) -> tuple[str, float]:
    if model in _RECEIVER_KEYS:
        return await _receiver_generate_with_logprob(model, prompt)
    elif model in _STRONG_KEYS:
        text = await _strong_generate(prompt, model, temperature=kwargs.get("temperature", 0))
        return text, -0.5
    elif model in _PROXY_KEYS:
        text = await _proxy_generate(prompt, model, temperature=kwargs.get("temperature", 0))
        return text, -0.5
    else:
        text = await _proxy_generate(prompt, "weak")
        return text, -0.5


# =========================================================================
# Data loading
# =========================================================================

def load_samples(
    csv_path: str,
    max_samples: int = 100,
    seed: int = 42,
    max_qa: Optional[int] = None,
    max_summary: Optional[int] = None,
    exclude_sources: Optional[list[str]] = None,
) -> list[EvalSample]:
    df = pd.read_csv(csv_path)
    # exclude_sources. Used to hold out D_ultralong from training so the
    # pool fits in OpenRouter's 32K-token context (D stays for OOD eval).
    if exclude_sources and "_source" in df.columns:
        _before = len(df)
        df = df[~df["_source"].isin(exclude_sources)].reset_index(drop=True)
        print(f"[Data] exclude_sources={exclude_sources}: {_before} → {len(df)} rows", flush=True)
    all_samples = []
    for _, row in df.iterrows():
        options = None
        if row["task"] == "qa" and pd.notna(row.get("options")) and row["options"]:
            options = ast.literal_eval(row["options"])
        all_samples.append(EvalSample(
            sample_id=str(row["id"]),
            task=row["task"],
            text=row["context"],
            question=row["question"],
            answer=str(row["answer"]),
            options=options,
        ))
    # Deduplicate by sample_id (keep first occurrence)
    seen_ids = set()
    unique_samples = []
    for s in all_samples:
        if s.sample_id not in seen_ids:
            seen_ids.add(s.sample_id)
            unique_samples.append(s)
    if len(unique_samples) < len(all_samples):
        print(f"[Data] WARNING: {len(all_samples) - len(unique_samples)} duplicate sample_ids removed")
    all_samples = unique_samples

    rng = random.Random(seed)
    # Per-task caps take precedence over the global max_samples cap.
    if max_qa is not None or max_summary is not None:
        qa_pool = [s for s in all_samples if s.task == "qa"]
        sum_pool = [s for s in all_samples if s.task == "summary"]
        qa_take = min(max_qa, len(qa_pool)) if max_qa is not None else len(qa_pool)
        sum_take = min(max_summary, len(sum_pool)) if max_summary is not None else len(sum_pool)
        if max_qa is not None and qa_take < max_qa:
            print(f"[Data] WARNING: --max-qa={max_qa} requested but only {len(qa_pool)} available")
        if max_summary is not None and sum_take < max_summary:
            print(f"[Data] WARNING: --max-summary={max_summary} requested but only {len(sum_pool)} available")
        samples = rng.sample(qa_pool, qa_take) + rng.sample(sum_pool, sum_take)
        rng.shuffle(samples)
    else:
        samples = rng.sample(all_samples, min(max_samples, len(all_samples)))
    print(f"[Data] Loaded {len(all_samples)} unique, sampled {len(samples)}")
    task_dist = pd.Series([s.task for s in samples]).value_counts().to_dict()
    print(f"[Data] Distribution: {task_dist}")
    return samples


# =========================================================================
# Baseline filter + dynamic config
# =========================================================================

BASELINE_CKPT_PATH = "baseline_checkpoint.json"


def _save_baseline_ckpt(results: dict, path: str):
    with open(path, "w") as f:
        json.dump(results, f)


def _load_baseline_ckpt(path: str) -> dict:
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


async def baseline_filter(
    samples: list[EvalSample],
    config: Config,
    min_correct_receivers: int = 2,
    ckpt_path: str = BASELINE_CKPT_PATH,
) -> tuple[list[EvalSample], list[EvalSample], dict, dict[str, list[float]]]:
    """Classify QA samples by baseline correctness; keep all summary samples.

    Plan Y (2026-04-17), refined 2026-04-17 (codex v2): every QA sample is
    bucketed by n_correct across receivers into four buckets, matching the
    canonical "unfiltered utility eval" protocol:

        bucket_3of3 : all receivers correct on full text  (easiest)
        bucket_2of3 : exactly 2/3 receivers correct       (near-boundary)
        bucket_1of3 : exactly 1/3 receivers correct       (borderline-hard)
        bucket_0of3 : 0/3 receivers correct               (full-text failure)

    Anchored QA (train pool) = bucket_3of3 ∪ bucket_2of3 (n_correct >= 2).
    Everything else (bucket_1of3, bucket_0of3) is NOT in the train pool but is
    retained in all_samples so the unfiltered QA utility evaluator and the
    split-aware validator can report generalisation to harder QA.

    Returns (train_samples, all_samples, qa_split, baseline_scores_per_task).
        train_samples : list used for evolve()   = anchored_qa + summary
        all_samples   : list used for validation = every baseline-evaluated sample
        qa_split      : {
            "anchored": [ids],              # bucket_3of3 + bucket_2of3 (train)
            "bucket_3of3": [ids],
            "bucket_2of3": [ids],           # near-boundary anchored
            "bucket_1of3": [ids],
            "bucket_0of3": [ids],
            "n_correct_by_id": {id: n},     # 0..3 from receiver_models
            "counts": {...},                # per-bucket counts + "full" + "anchored"
        }
    """
    from dataclasses import replace as _dc_replace

    import hashlib
    identity_fn = lambda text: text

    # Encode receiver config + dataset content into checkpoint so ANY change
    # invalidates cache: models, weights, aggregation, and actual sample content.
    # Hash ALL sample fields that affect evaluation outcome
    _sample_content_hash = hashlib.md5(
        "\n".join(
            f"{s.sample_id}|{s.task}|{hashlib.md5(s.text.encode()).hexdigest()[:8]}"
            f"|{s.question}|{s.answer}|{s.options}"
            for s in samples
        ).encode()
    ).hexdigest()[:8]
    _sig_parts = [
        "|".join(config.receiver_models),
        "|".join(f"{w:.4f}" for w in config.get_receiver_weights_normalized()),
        config.multi_receiver_aggregation,
        _sample_content_hash,  # changes if CSV content or sampling changes
    ]
    receiver_sig = hashlib.md5(":".join(_sig_parts).encode()).hexdigest()[:12]

    ckpt_raw = _load_baseline_ckpt(ckpt_path)
    # Invalidate cache if receiver config changed
    if ckpt_raw.get("_receiver_sig") != receiver_sig:
        if ckpt_raw:
            print(f"  [Baseline] Receiver config changed ({ckpt_raw.get('_receiver_sig','?')} → {receiver_sig}), clearing cache")
        ckpt_raw = {"_receiver_sig": receiver_sig}
        _save_baseline_ckpt(ckpt_raw, ckpt_path)
    ckpt = ckpt_raw

    train_pool: list = []       # anchored_qa + summary
    all_samples: list = []      # every sample (incl. 1of3/0of3 QA)
    # Per-QA bucketing by n_correct (across receivers). Summary never enters.
    qa_bucket_3of3: list[str] = []
    qa_bucket_2of3: list[str] = []   # "near-boundary" anchored
    qa_bucket_1of3: list[str] = []
    qa_bucket_0of3: list[str] = []
    qa_n_correct_by_id: dict[str, int] = {}
    baseline_scores: dict[str, list[float]] = {"qa": [], "summary": []}
    n_cached = 0

    total = len(samples)
    for idx, sample in enumerate(samples):
        tag = f"[{idx+1}/{total}]"

        if sample.sample_id in ckpt and sample.sample_id != "_receiver_sig":
            per_receiver_acc = ckpt[sample.sample_id]
            n_cached += 1
        else:
            per_receiver_acc = []
            for receiver in config.receiver_models:
                solo_cfg = _dc_replace(
                    config,
                    enable_multi_receiver=False,
                    proxy_model=receiver,
                    enable_logprob_scoring=False,
                    enable_event_scoring=False,
                    enable_llm_judge=False,
                    # Clear per-task overrides so task_configs[summary].enable_llm_judge
                    # doesn't re-enable the judge via the OR in evaluation.py.
                    # Baseline only needs per-receiver normalized_acc; no scoring
                    # extras are used here, so dropping task_configs is safe.
                    task_configs={},
                )
                try:
                    r = await evaluate_async(identity_fn, sample, solo_cfg)
                    per_receiver_acc.append(r.normalized_acc)
                except Exception as e:
                    print(f"  {tag} WARN {sample.sample_id} on {receiver}: {e}")
                    per_receiver_acc.append(0.0)

            ckpt[sample.sample_id] = per_receiver_acc
            _save_baseline_ckpt(ckpt, ckpt_path)

        # Use the SAME aggregation as evolution (mean/min), not max.
        # This ensures dynamic thresholds match the actual optimization target.
        if per_receiver_acc:
            weights = config.get_receiver_weights_normalized()
            if config.multi_receiver_aggregation == "min":
                agg_acc = min(per_receiver_acc)
            else:
                agg_acc = sum(w * a for w, a in zip(weights, per_receiver_acc))
        else:
            agg_acc = 0.0
        all_samples.append(sample)

        if sample.task == "summary":
            train_pool.append(sample)
            baseline_scores["summary"].append(agg_acc)
        else:
            n_correct = sum(1 for a in per_receiver_acc if a >= 0.5)
            qa_n_correct_by_id[sample.sample_id] = n_correct
            rr = ", ".join(
                f"{m}={a:.1f}" for m, a in zip(config.receiver_models, per_receiver_acc)
            )
            if n_correct >= 3:
                qa_bucket_3of3.append(sample.sample_id)
            elif n_correct == 2:
                qa_bucket_2of3.append(sample.sample_id)
            elif n_correct == 1:
                qa_bucket_1of3.append(sample.sample_id)
                print(f"  {tag} 1of3 {sample.sample_id}: {n_correct}/{len(config.receiver_models)} ({rr})")
            else:
                qa_bucket_0of3.append(sample.sample_id)
                print(f"  {tag} 0of3 {sample.sample_id}: {n_correct}/{len(config.receiver_models)} ({rr})")

            # and contributes to the baseline mean. Dropping the anchored filter
            # fixes the T_MIN-too-strict bug (0.94→0.79 baseline mean) that
            # hard-gated every exploratory mutant in the 0418_smoke_01 run.
            # Buckets are still tracked for per-bucket diagnostic reporting.
            train_pool.append(sample)
            baseline_scores["qa"].append(agg_acc)

    if n_cached > 0:
        print(f"[Baseline] Resumed: {n_cached} cached, {total - n_cached} evaluated")

    # `anchored` kept as a dict key for back-compat but now equals full QA list.
    anchored_ids = qa_bucket_3of3 + qa_bucket_2of3 + qa_bucket_1of3 + qa_bucket_0of3
    qa_split = {
        "anchored": anchored_ids,
        "bucket_3of3": qa_bucket_3of3,
        "bucket_2of3": qa_bucket_2of3,
        "bucket_1of3": qa_bucket_1of3,
        "bucket_0of3": qa_bucket_0of3,
        "n_correct_by_id": qa_n_correct_by_id,
        "counts": {
            "anchored":    len(anchored_ids),
            "bucket_3of3": len(qa_bucket_3of3),
            "bucket_2of3": len(qa_bucket_2of3),
            "bucket_1of3": len(qa_bucket_1of3),
            "bucket_0of3": len(qa_bucket_0of3),
            "full": (len(qa_bucket_3of3) + len(qa_bucket_2of3)
                     + len(qa_bucket_1of3) + len(qa_bucket_0of3)),
        },
    }
    sum_total = sum(1 for s in samples if s.task == "summary")
    counts = qa_split["counts"]
    print(f"[Baseline] QA full    : {counts['full']} (all buckets in train pool)")
    print(f"[Baseline] QA 3/3     : {counts['bucket_3of3']}")
    print(f"[Baseline] QA 2/3     : {counts['bucket_2of3']}")
    print(f"[Baseline] QA 1/3     : {counts['bucket_1of3']}")
    print(f"[Baseline] QA 0/3     : {counts['bucket_0of3']}")
    print(f"[Baseline] Summary    : {sum_total} (all kept)")
    print(f"[Baseline] Train pool : {len(train_pool)} (full QA + summary)")

    return train_pool, all_samples, qa_split, baseline_scores


def compute_dynamic_config(
    baseline_scores: dict[str, list[float]],
    fitness_cfg: FitnessConfig,
    cascade_cfg: CascadeConfig,
    config: Config,
) -> tuple[FitnessConfig, CascadeConfig, Config]:
    """Auto-tune thresholds based on baseline performance.

    Maps baseline-receiver scores to per-task feasibility thresholds:
        T_qa      ← clipped 0.65 × baseline-QA mean
        T_summary ← clipped 0.60 × baseline-summary mean
    Cascade Stage-2 acc gate is derived from the same numbers. The thresholds
    feed FitnessConfig directly (T_qa / T_summary) — TaskConfig no longer
    carries a fitness threshold.
    """
    from dataclasses import replace as _dc_replace

    qa_base = float(np.mean(baseline_scores["qa"])) if baseline_scores["qa"] else 0.5
    sum_base = float(np.mean(baseline_scores["summary"])) if baseline_scores["summary"] else 0.3

    dynamic_T_qa = max(0.25, min(round(qa_base * 0.65, 2), 0.85))
    # Hard floor: never let stage-2 acc threshold drop below 0.35, otherwise
    # nearly-degenerate variants can pass cascade and pollute the archive.
    dynamic_cascade = max(0.35, round(dynamic_T_qa * 0.50, 2))
    # Summary T is on raw ROUGE-L(decoded, source) now (no anchor division).
    # Identity-compression baselines give ~0.4-0.6; clip to [0.15, 0.50] so
    # we don't over-gate when the baseline is artificially high.
    dynamic_T_sum = max(0.15, min(round(sum_base * 0.60, 2), 0.50))
    dynamic_sum_cascade = max(0.20, round(dynamic_T_sum * 0.50, 2))

    print(f"[DynConfig] qa_baseline={qa_base:.3f}  sum_baseline={sum_base:.3f}")
    print(f"[DynConfig] T_qa={dynamic_T_qa}  cascade_acc={dynamic_cascade}  "
          f"T_summary={dynamic_T_sum}  sum_cascade={dynamic_sum_cascade}")

    # Override per-task feasibility thresholds on FitnessConfig
    new_fitness = _dc_replace(
        fitness_cfg,
        T_qa=dynamic_T_qa,
        T_summary=dynamic_T_sum,
    )
    new_cascade = _dc_replace(cascade_cfg, stage2_base_acc_threshold=dynamic_cascade)

    # Merge summary task_config: only the cascade gate override remains here
    existing_tasks = dict(config.task_configs) if config.task_configs else {}
    existing_sum = config.get_task_config("summary")
    existing_tasks["summary"] = _dc_replace(
        existing_sum,
        cascade_acc_threshold=dynamic_sum_cascade,
    )
    new_config = _dc_replace(config, task_configs=existing_tasks)

    return new_fitness, new_cascade, new_config


# =========================================================================
# Main
# =========================================================================

def parse_args():
    p = argparse.ArgumentParser(description="LLM Semantic Compression — Evolution")
    p.add_argument("--csv", type=str, default="data/evolution_train_data/train.csv", help="Data CSV path")
    p.add_argument("--max-samples", type=int, default=100, help="Max samples to use (ignored if --max-qa/--max-summary are set)")
    p.add_argument("--max-qa", type=int, default=None, help="Per-task cap: max QA samples")
    p.add_argument("--max-summary", type=int, default=None, help="Per-task cap: max summary samples")
    p.add_argument("--iterations", type=int, default=150, help="Evolution iterations")
    p.add_argument("--islands", type=int, default=4, help="MAP-Elites islands")
    p.add_argument("--eval-repeats", type=int, default=1, help="Eval repeats per sample")
    p.add_argument("--max-evals", type=int, default=8, help="Max concurrent candidate evals")
    p.add_argument("--save-dir", type=str, default="evolve_runs/real_experiment1", help="Output directory")
    p.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--skip-baseline", action="store_true", help="Skip baseline filter (use with caution)")
    p.add_argument("--qa-min-correct", type=int, default=2,
                   help="Min receivers that must answer QA correctly to keep sample")
    p.add_argument("--openrouter-key", type=str, default=None, help="OpenRouter API key (or set OPENROUTER_API_KEY)")
    # ── Ablation flags ─────────────────────────────────────────────────────
    p.add_argument("--single-receiver", type=str, default=None,
                   help="Ablation: use only this one receiver (e.g. 'qwen3')")
    p.add_argument("--no-migration", action="store_true",
                   help="Ablation: disable island migration")
    p.add_argument("--no-event-scoring", action="store_true",
                   help="Ablation: disable Layer 2 structural retention")
    p.add_argument("--no-mutation", action="store_true",
                   help="Ablation: evaluate seed strategies only, no evolution")
    p.add_argument("--feedback-interval", type=int, default=10,
                   help="Iterations between periodic feedback fires (plateau trigger is always on)")
    p.add_argument("--no-feedback", action="store_true",
                   help="Ablation: disable evolution feedback meta-critic")
    p.add_argument("--no-adaptive-hints", action="store_true",
                   help="Ablation: disable adaptive strategy hints in mutation prompt")
    p.add_argument("--val-every", type=int, default=None,
                   help="V11 diagnostic: run held-out validation every N iters "
                        "(overrides config.validation_interval). With "
                        "per_bank_fitness_enabled, validates each bank's best "
                        "and logs val_delta vs iter-0 baseline. Fitness never "
                        "sees the val set — pure overfit monitor.")
    return p.parse_args()


async def async_main():
    args = parse_args()

    # Override API keys from CLI if provided
    global OPENROUTER_API_KEY
    if args.openrouter_key:
        OPENROUTER_API_KEY = args.openrouter_key

    # Init API clients
    _init_clients()

    # Register routing backend
    register_llm_backend(routing_backend, logprob_fn=routing_logprob_backend)
    print(f"[Backend] Receivers (OpenRouter): {sorted(_RECEIVER_KEYS)}")
    print(f"[Backend] Proxy (weak/medium/strong via proxy): {PROXY_MODEL_MAP}")

    # Quick API test — receivers + all 3 proxy tiers (weak/medium/strong).
    # Judge is disabled via TaskConfig so no judge ping is required.
    print("\n[Test] Testing API connections...")
    for key in RECEIVER_REGISTRY:
        try:
            resp = await _receiver_generate(key, "Reply with OK.", max_tokens=10)
            print(f"  Receiver {key} ({RECEIVER_REGISTRY[key]['model_id']}): '{resp[:50]}'")
        except Exception as e:
            print(f"  Receiver {key} FAILED: {e}")
    for tier in ["weak", "medium", "strong", "feedback"]:
        try:
            resp = await _proxy_generate("Reply with OK.", tier)
            print(f"  Proxy {tier} ({PROXY_MODEL_MAP[tier]}): '{resp[:50]}'")
        except Exception as e:
            print(f"  Proxy {tier} FAILED: {e}")
    print("[Test] Done\n")

    # Load data
    samples = load_samples(
        args.csv,
        max_samples=args.max_samples,
        seed=args.seed,
        max_qa=args.max_qa,
        max_summary=args.max_summary,
    )

    # Precompute linguistic features (POS / dep / entities / noun-chunks) for
    # every sample so the sandboxed compress() can access them via O(1) cache
    # hits during evaluation.  See evolve_compressor/compression_helpers.py.
    from evolve_compressor_mb import compression_helpers as _ch
    import time as _time
    _t0 = _time.time()
    _n_cached = _ch.precompute(s.text for s in samples)
    print(f"[Linguistic] Precomputed spaCy docs for {_n_cached} samples "
          f"in {_time.time() - _t0:.1f}s (cache size: {_ch.cache_stats()['cached_docs']})")

    # ── Apply ablation flags ─────────────────────────────────────────────
    _receiver_list = list(RECEIVER_REGISTRY.keys())
    _receiver_weights = [1.0 / len(_receiver_list)] * len(_receiver_list)
    _enable_multi = True
    if args.single_receiver:
        assert args.single_receiver in RECEIVER_REGISTRY, \
            f"Unknown receiver '{args.single_receiver}', choose from {list(RECEIVER_REGISTRY.keys())}"
        _receiver_list = [args.single_receiver]
        _receiver_weights = [1.0]
        _enable_multi = False
        # Clamp qa-min-correct to not exceed receiver count
        if args.qa_min_correct > 1:
            args.qa_min_correct = 1
            print(f"[Ablation] Single receiver: {args.single_receiver} (qa-min-correct clamped to 1)")
        else:
            print(f"[Ablation] Single receiver: {args.single_receiver}")
    if args.no_migration:
        print("[Ablation] Migration disabled")
    if args.no_event_scoring:
        print("[Ablation] Layer 2 structural retention disabled")
    if args.no_mutation:
        print("[Ablation] Seeds only — no LLM mutation")
    if args.no_feedback:
        print("[Ablation] Evolution feedback meta-critic disabled")
    if args.no_adaptive_hints:
        print("[Ablation] Adaptive strategy hints disabled")

    # Config
    config = Config(
        use_real_llm=True,
        use_real_mutator=not args.no_mutation,
        proxy_model=_receiver_list[0],
        # comprehension_model is set here as fallback for single-receiver mode.
        # In multi-receiver mode, multi_receiver_evaluate_async overrides it
        # per-receiver to a random OTHER receiver (avoids self-confound).
        comprehension_model=_receiver_list[1] if len(_receiver_list) > 1 else _receiver_list[0],
        judge_model="judge",
        # behavior). strong_mutator now routes to claude-opus-4-6-20260201
        # for precious-parent / feedback-guidance branches.
        strong_mutator="strong",
        medium_mutator="medium",
        weak_mutator="weak",
        # --- 3-tier ensemble (strong column re-enabled) ---
        ensemble_temp_high=0.65,
        ensemble_temp_low=0.35,
        ensemble_probs_high_temp=[0.5, 0.4, 0.1],    # high temp → weak dominates
        ensemble_probs_mid_temp=[0.15, 0.75, 0.1],    # mid temp → medium dominates
        ensemble_probs_low_temp=[0.05, 0.85, 0.1],    # low temp → medium dominates
        # --- Multi-receiver ---
        enable_multi_receiver=_enable_multi,
        receiver_models=_receiver_list,
        receiver_weights=_receiver_weights,
        multi_receiver_aggregation="mean",
        multi_receiver_shared_decoder=True,
        # --- Evolution core ---
        n_iterations=1 if args.no_mutation else args.iterations,
        n_islands=args.islands,
        migration_interval=999999 if args.no_migration else 20,  # was 10 — slowed to delay homogenization
        max_concurrent_evals=args.max_evals,
        max_concurrent_mutations=args.islands,  # match island count
        eval_repeats=args.eval_repeats,
        # --- Admission & island isolation (real_experiment2 fixes) ---
        # Static floor (0.85) is the minimum AND the bootstrap value before
        # the archive has admission_floor_min_population entries. After that
        # the effective floor becomes max(0.85, p10(archive)) — see
        # ProgramDatabase.current_admission_floor().
        # pilot_newfit_35iter. Root cause (codex cross-version analysis):
        #   - old submission's Island.add() had NO hard floor and NO
        #     empty-cell quantile gate — only cell competition + novelty.
        #   - old pilot_4recv_35iter's history.json shows inserted-fitness
        #     median=0.60, min=0.019. Many growth-worthy candidates lived
        #     in the 0.4-0.6 band.
        #   - new feasibility-gate + QA/summary split pushed typical early
        #     fitness into the 0.2-0.7 band, with dynamic T=0.51-0.54.
        #     Under that scale, admission=0.85 was structurally unreachable.
        # 0.45 sits just below the old-pilot median (0.60) and below the
        # current dynamic T (~0.51-0.54), so candidates that pass
        # feasibility are admissible while genuinely-broken ones (fit≈0
        # from judge failure / NaN metrics) are still dropped. Dynamic
        # quantile (p10) ramps the effective floor up automatically once
        # the archive populates.
        admission_fitness_floor=0.45,
        admission_floor_dynamic=True,
        admission_floor_quantile=0.10,
        admission_floor_min_population=10,
        # the absolute floor), 0.0 was too loose (lets evaluation noise
        # squat empty cells). 0.10 keeps a soft safety band for empty-cell
        # admission. Only kicks in when the island has ≥4 programs, so it
        # doesn't affect cold-start after seed bootstrap.
        admission_relative_quantile=0.10,
        island_local_sampling=True,             # default sample() draws only from local island
        island_stall_window=10,                 # stall after 10 iters of no admission AND no improvement
        cross_island_top_fraction=0.10,         # rescue pulls top 10% of other islands
        hall_of_fame_size=10,                   # protect top-10 historical peaks
        # --- Temperature schedule: cosine 0.9→0.15 (codex #10) ---
        # Was 1.0→0.15. Lowered start so the weak-dominated high-temp phase
        # exits earlier and strong-mutator refinement kicks in around the
        # midpoint instead of ~70%. Combined with #9 weak-ratio drop, this
        # halves the duration where weak diffs dominate the islands.
        mutation_temp_schedule="cosine",
        mutation_temp_start=0.9,
        mutation_temp_end=0.15,
        # --- Scoring ---
        # logprob disabled: new QA/summary fitness (_fitness_qa, _fitness_summary
        # in data_types.py) no longer uses log_prob_score, so running it just
        # burns the Layer-3 API call per evaluate (~2×N_samples calls/iter).
        enable_logprob_scoring=False,
        enable_event_scoring=not args.no_event_scoring,
        enable_llm_judge=False,
        enable_composite=False,
        enable_dual_comprehension=False,
        # --- Summary-task fidelity (Phase E) ---
        # BERTScore on decoded-vs-gold summary, entity halluc rate via spaCy NER.
        # Both computed only when task=='summary' at cascade S3+.
        enable_bertscore=True,
        enable_entity_halluc=True,
        # --- Feedback & hints ---
        feedback_interval=0 if args.no_feedback else args.feedback_interval,
        # Use claude-opus-4-6-thinking (via proxy "feedback" tier) for the
        # meta-critic — the thinking variant gives deeper trajectory analysis.
        feedback_model="feedback",
        # adaptive_hints disabled: (a) shallow regex strategy detector produces
        # many false positives; (b) SYSTEM_MESSAGE strategy enumeration was
        # slimmed so the #1..#15 labels no longer have a definition source in
        # the prompt; (c) ~200 tok/call saved, plus full-archive regex scan
        # CPU removed.
        enable_adaptive_hints=False,
        # --- Early stopping: save API budget if stagnating ---
        early_stopping_patience=30,
        early_stopping_min_delta=0.002,
        # --- Checkpoint & validation ---
        save_dir=args.save_dir,
        checkpoint_interval=3,
        validation_fraction=0.15,
        validation_interval=args.val_every if args.val_every else 15,
        task_configs={
            "summary": TaskConfig(
                enable_llm_judge=False,
                min_reliable_anchor=0.25,
                min_full_correct=0.20,
                cascade_acc_threshold=0.20,
                # cascade_event_threshold intentionally left unset (None) —
                # new fitness doesn't use event_retention, so no gate on it.
            ),
        },
    )
    # fulltext_acc (0.747); ACC_ITER0=0.70 is a conservative seed anchor
    # (engine may refresh after seed eval); compression_ref=3.0 is the V9b
    # uncapped log reference — cn=1.0 at 3x, keeps growing past that.
    fitness_cfg = FitnessConfig(
        T_MIN=0.56,
        ACC_ITER0=0.70,
        compression_ref=3.0,
        T_summary=0.30,
        anchor_acc_margin=0.07,
    )
    # Smoke run: hard-cap stage-1 compression at 5x (user: ~1000-token source,
    # 5x = 200-token compressed, beyond that s_len becomes degenerate for this
    # text-length regime). Kept stage2 gate at 0.50 from V2.5 pilot.
    cascade_cfg = CascadeConfig(
        stage1_min_ratio=1.0,
        stage1_max_ratio=5.0,
        stage2_base_acc_threshold=0.50,
        warmup_fraction=0.15,
    )

    os.makedirs(args.save_dir, exist_ok=True)

    # Baseline filter — Plan Y v2: 4-bucket split (3of3/2of3/1of3/0of3)
    all_samples: list = list(samples)  # default when --skip-baseline
    qa_split: dict = {
        "anchored": [],
        "bucket_3of3": [], "bucket_2of3": [],
        "bucket_1of3": [], "bucket_0of3": [],
        "n_correct_by_id": {},
        "counts": {"anchored": 0, "bucket_3of3": 0, "bucket_2of3": 0,
                   "bucket_1of3": 0, "bucket_0of3": 0, "full": 0},
    }
    if not args.skip_baseline:
        ckpt_path = os.path.join(args.save_dir, "baseline_checkpoint.json")
        print(f"\n{'='*60}")
        print(f"BASELINE (4-bucket: 3of3/2of3/1of3/0of3; R2 = all buckets train)")
        print(f"{'='*60}")
        samples, all_samples, qa_split, baseline_scores = await baseline_filter(
            samples, config,
            min_correct_receivers=args.qa_min_correct,
            ckpt_path=ckpt_path,
        )
        if not samples:
            print("ERROR: No samples passed filter!")
            sys.exit(1)

        # Persist split manifest so validation + post-hoc analysis can key off it
        manifest_path = os.path.join(args.save_dir, "qa_split_manifest.json")
        with open(manifest_path, "w") as _f:
            import json as _json
            _json.dump(qa_split, _f, indent=2)
        print(f"[Baseline] Split manifest → {manifest_path}")

        # Per-sample manifest for the unfiltered QA utility evaluator (codex v2)
        eval_manifest_path = os.path.join(args.save_dir, "qa_eval_manifest.json")
        anchored_set = set(qa_split["anchored"])
        eval_records = []
        for s in all_samples:
            if s.task != "summary":
                n = qa_split["n_correct_by_id"].get(s.sample_id)
                if n is None:
                    continue
                bucket = f"bucket_{n}of3" if n <= 3 else "bucket_3of3"
                eval_records.append({
                    "sample_id": s.sample_id,
                    "baseline_correct_count": n,
                    "bucket": bucket,
                    "in_anchored_train": s.sample_id in anchored_set,
                })
        with open(eval_manifest_path, "w") as _f:
            import json as _json
            _json.dump(eval_records, _f, indent=2)
        print(f"[Baseline] Eval manifest  → {eval_manifest_path} "
              f"({len(eval_records)} QA samples)")

        # Baseline stats
        for task, scores in baseline_scores.items():
            if scores:
                arr = np.array(scores)
                print(f"  {task:8}: mean={arr.mean():.3f}  median={np.median(arr):.3f}")

        # Dynamic config — computed over TRAIN only so T_MIN anchors on the
        # training distribution (val is held-out for the validation eval).
        _train_baseline_scores = {"qa": [], "summary": []}
        for s, score in zip(
            [x for x in samples if x.task == "qa"], baseline_scores["qa"]
        ):
            if "_val_" not in s.sample_id:
                _train_baseline_scores["qa"].append(score)
        for s, score in zip(
            [x for x in samples if x.task == "summary"], baseline_scores["summary"]
        ):
            if "_val_" not in s.sample_id:
                _train_baseline_scores["summary"].append(score)
        fitness_cfg, cascade_cfg, config = compute_dynamic_config(
            _train_baseline_scores, fitness_cfg, cascade_cfg, config,
        )
        # Per-iter sampler now draws uniformly from the full-bucket QA pool.
        # Wire the unfiltered QA utility evaluator.
        config.baseline_cache_path     = ckpt_path
        config.qa_eval_manifest_path   = eval_manifest_path
    else:
        print("[Baseline] Skipped (--skip-baseline)")
        # crash-recovery path, but it used to leave baseline_cache_path and
        # qa_eval_manifest_path unset — silently disabling the unfiltered QA
        # utility eval. Re-hydrate from save_dir if the prior run left the
        # manifests there.
        _resume_ckpt = os.path.join(args.save_dir, "baseline_checkpoint.json")
        _resume_manifest = os.path.join(args.save_dir, "qa_eval_manifest.json")
        _resume_split_manifest = os.path.join(args.save_dir, "qa_split_manifest.json")
        if os.path.exists(_resume_ckpt):
            config.baseline_cache_path = _resume_ckpt
            print(f"[Resume] Re-wired baseline cache → {_resume_ckpt}")
        else:
            print(f"[Resume] Baseline cache not found at {_resume_ckpt} — "
                  "unfiltered QA utility eval will be disabled for this run.")
        if os.path.exists(_resume_manifest):
            config.qa_eval_manifest_path = _resume_manifest
            print(f"[Resume] Re-wired eval manifest → {_resume_manifest}")
        _resume_split = {}
        if os.path.exists(_resume_split_manifest):
            try:
                import json as _json_resume
                with open(_resume_split_manifest) as _f:
                    _resume_split = _json_resume.load(_f) or {}
            except Exception as _e:
                print(f"[Resume] Failed to load split manifest: {_e}")

        # the full-bucket pool, matching the fresh-baseline path.

        # gated behind the `not skip_baseline` branch above, so resumed runs
        # stay at static T_qa=0.85 / T_summary=0.3 instead of the baseline-
        # tuned ~0.6 / ~0.15. Reconstruct baseline_scores from the cached
        # baseline_checkpoint.json and re-run the tuner.
        if config.baseline_cache_path and os.path.exists(config.baseline_cache_path):
            try:
                import json as _json_resume
                with open(config.baseline_cache_path) as _f:
                    _bc = _json_resume.load(_f) or {}
                _weights = config.get_receiver_weights_normalized()
                _agg = config.multi_receiver_aggregation
                _resume_scores: dict = {"qa": [], "summary": []}
                for s in samples:
                    if "_val_" in s.sample_id:
                        continue
                    _acc_list = _bc.get(s.sample_id)
                    if not isinstance(_acc_list, list) or not _acc_list:
                        continue
                    if _agg == "min":
                        _score = float(min(_acc_list))
                    else:
                        _score = float(sum(w * a for w, a in zip(_weights, _acc_list)))
                    if s.task == "qa":
                        _resume_scores["qa"].append(_score)
                    elif s.task == "summary":
                        _resume_scores["summary"].append(_score)
                if _resume_scores["qa"] or _resume_scores["summary"]:
                    fitness_cfg, cascade_cfg, config = compute_dynamic_config(
                        _resume_scores, fitness_cfg, cascade_cfg, config,
                    )
                    print(
                        f"[Resume] Re-ran compute_dynamic_config from cached baseline: "
                        f"T_qa={fitness_cfg.T_qa:.3f} T_summary={fitness_cfg.T_summary:.3f} "
                        f"(qa_n={len(_resume_scores['qa'])} "
                        f"summary_n={len(_resume_scores['summary'])})"
                    )
                else:
                    print(
                        "[Resume] Baseline cache found but no overlap with current "
                        "samples — fitness thresholds stay at static defaults."
                    )
            except Exception as _e:
                print(f"[Resume] Dynamic-config rehydrate failed: {_e}")

    # V10 dynamic anchor: T_MIN = 0.80 × 3-receiver full-text QA mean.
    # Overrides the static FitnessConfig(T_MIN=...) default so the hard floor
    # always scales with actual receiver capability on this dataset rather
    # than a hardcoded threshold. ACC_ITER0 = 0.90 × baseline (joint_bonus
    # anchor — slightly above T_MIN so the HM's positive-gradient region
    # starts where compressors approach baseline parity).
    try:
        _bc_path = getattr(config, "baseline_cache_path", None)
        if _bc_path and os.path.exists(_bc_path):
            with open(_bc_path) as _f:
                _bc = json.load(_f)
            _weights = config.get_receiver_weights_normalized()
            _agg = config.multi_receiver_aggregation
            _qa_scores = []
            for s in samples:
                if s.task != "qa":
                    continue
                if "_val_" in s.sample_id:
                    continue
                _acc_list = _bc.get(s.sample_id)
                if not isinstance(_acc_list, list) or not _acc_list:
                    continue
                if _agg == "min":
                    _qa_scores.append(float(min(_acc_list)))
                else:
                    _qa_scores.append(float(sum(w * a for w, a in zip(_weights, _acc_list))))
            if _qa_scores:
                _baseline = sum(_qa_scores) / len(_qa_scores)
                fitness_cfg.T_MIN = 0.80 * _baseline
                fitness_cfg.ACC_ITER0 = 0.90 * _baseline
                print(
                    f"[V10] QA full-text baseline mean={_baseline:.4f} (n={len(_qa_scores)}) "
                    f"→ T_MIN={fitness_cfg.T_MIN:.4f}, ACC_ITER0={fitness_cfg.ACC_ITER0:.4f}"
                )
            else:
                print("[V10] Baseline cache has no QA overlap; T_MIN/ACC_ITER0 stay at defaults.")
        else:
            print("[V10] No baseline cache path; T_MIN/ACC_ITER0 stay at static defaults.")
    except Exception as _e:
        print(f"[V10] Dynamic anchor hydrate failed: {_e} — using static defaults.")

    # Print final config
    _dual = config.enable_dual_comprehension
    _peak = args.max_evals * len(config.receiver_models) * args.eval_repeats * (2 if _dual else 1)
    print(f"\n{'='*60}")
    print("EVOLUTION CONFIG")
    print(f"{'='*60}")
    print(f"  Samples    : {len(samples)}")
    print(f"  Receivers  : {config.receiver_models}")
    print(f"  Iterations : {config.n_iterations}")
    print(f"  Islands    : {config.n_islands}")
    print(f"  Evals={args.max_evals}  Repeats={args.eval_repeats}  Dual={_dual}")
    print(f"  Peak async : {_peak} calls/step")
    print(f"  Temp sched : {config.mutation_temp_schedule} {config.mutation_temp_start}→{config.mutation_temp_end}")
    print(f"  Fitness T  : qa_T_MIN={fitness_cfg.T_MIN:.4f}  ACC_ITER0={fitness_cfg.ACC_ITER0:.4f}  "
          f"comp_ref={fitness_cfg.compression_ref:.1f}  summary_T={fitness_cfg.T_summary}")
    print(f"  Early stop : patience={config.early_stopping_patience}, delta={config.early_stopping_min_delta}")
    print(f"  Checkpoint : every {config.checkpoint_interval} iters")
    print(f"  Feedback   : every {config.feedback_interval} iters")
    print(f"  Save dir   : {args.save_dir}")
    print(f"{'='*60}\n")

    # names IDs with `_tr_` / `_val_` suffixes so we can partition cleanly.
    # Evolution only sees train; validation_samples drives the validation eval
    # (what was called the "shadow" eval pre-R2.5) and stays disjoint.
    _train_only = [s for s in samples if "_val_" not in s.sample_id]
    _val_only   = [s for s in samples if "_val_" in s.sample_id]
    _all_train = [s for s in all_samples if "_val_" not in s.sample_id]
    print(
        f"[Split] train={len(_train_only)} "
        f"(qa={sum(1 for s in _train_only if s.task=='qa')}, "
        f"summary={sum(1 for s in _train_only if s.task=='summary')})  "
        f"validation={len(_val_only)} "
        f"(qa={sum(1 for s in _val_only if s.task=='qa')}, "
        f"summary={sum(1 for s in _val_only if s.task=='summary')})"
    )

    # Run evolution — with crash-safe checkpoint
    t0 = time.time()
    db = None
    history_df = None
    try:
        db, history_df = evolve(
            _train_only,
            config=config,
            fitness_cfg=fitness_cfg,
            cascade_cfg=cascade_cfg,
            resume=args.resume,
            unfiltered_samples=_all_train,
            validation_samples=_val_only,
        )
    except (
        _openai.AuthenticationError,   # 401 — bad key
        _openai.PermissionDeniedError, # 403 — key revoked
        _openai.RateLimitError,        # 429 — rate limit or quota exhausted
    ) as e:
        print(f"\n{'!'*60}")
        print(f"API ERROR: {type(e).__name__}: {e}")
        print(f"{'!'*60}")
        print("Saving emergency checkpoint...")
        # engine.py's checkpoint is auto-saved every checkpoint_interval
        # iterations, but we force-save the latest state here
        from evolve_compressor_mb.checkpoint import Checkpoint
        from evolve_compressor_mb.database import ProgramDatabase
        ckpt = Checkpoint(config)
        # Try to recover db from checkpoint if evolve didn't return it
        if db is None:
            db = ProgramDatabase(config)
            if ckpt.exists():
                _, _, _ = ckpt.load(db)
        print(f"[Emergency] Archive has {len(db.grid)} programs")
        if db.best_program:
            print(f"[Emergency] Best fitness so far: {db.best_program.fitness:.3f}")
        print(f"\nTo resume after fixing API:")
        print(f"  1. Update API key in run_experiment.py (line ~50-55)")
        print(f"  2. Re-run with --resume:")
        print(f"     python3 run_experiment.py --resume --skip-baseline --save-dir {args.save_dir}")
        sys.exit(1)
    except Exception as e:
        print(f"\n{'!'*60}")
        print(f"UNEXPECTED ERROR: {type(e).__name__}: {e}")
        print(f"{'!'*60}")
        print("Evolution checkpoints are auto-saved periodically.")
        print(f"Resume with: python3 run_experiment.py --resume --skip-baseline --save-dir {args.save_dir}")
        raise
    elapsed = time.time() - t0

    # Report
    print(f"\n{'='*60}")
    print("RESULTS")
    print(f"{'='*60}")
    print(f"Time elapsed : {elapsed/60:.1f} min")
    print(f"Archive      : {db.coverage():.1%} ({len(db.grid)} cells)")

    ok_df = history_df[history_df["status"] == "ok"]
    print(f"Accepted     : {len(ok_df)} / {len(history_df)}")
    if not ok_df.empty and "fitness" in ok_df.columns:
        print(f"Mean fitness : {ok_df['fitness'].mean():.3f}")
        print(f"Max fitness  : {ok_df['fitness'].max():.3f}")

    # codex bug #4: report current archive best AND historical (HoF) best.
    # The two can diverge — MAP-Elites cell competition may evict a historical
    # peak, and reporting only db.best_program then hides the regression and
    # ships a worse compressor than what evolution actually discovered.
    cur_best = db.best_program
    hist_best = db.hall_of_fame[0] if db.hall_of_fame else None
    if cur_best:
        print(f"\nCurrent archive best (fitness={cur_best.fitness:.3f}):")
        print("─" * 50)
        print(cur_best.code)
    if hist_best and (cur_best is None or hist_best.id != cur_best.id):
        print(f"\nHistorical best from HoF (fitness={hist_best.fitness:.3f}, "
              f"island={hist_best.island_id}, gen={hist_best.generation}):")
        print("─" * 50)
        print(hist_best.code)
    elif hist_best and cur_best and hist_best.id == cur_best.id:
        print(f"\n[HoF] Current archive best is also the historical peak.")

    # Strong-tier circuit-breaker report
    cb = _STRONG_CB
    print(
        f"\n[Strong-Tier] ok={cb['total_ok']} empty={cb['total_empty']} "
        f"tripped={cb['tripped']}"
        + (" — run was auto-degraded to medium proxy after trip"
           if cb['tripped'] else "")
    )

    # Save
    csv_path = os.path.join(args.save_dir, "history.csv")
    history_df.to_csv(csv_path, index=False)
    print(f"\nHistory → {csv_path}")

    # Per-receiver comparison
    # codex bug #4: run this against BOTH current and historical best so
    # readers see whether the live archive really did regress.
    if db.best_program:
        from dataclasses import replace
        from evolve_compressor_mb.mutation import compile_compressor

        compare_targets = [("current_best", db.best_program)]
        if (db.hall_of_fame
                and db.hall_of_fame[0].id != db.best_program.id):
            compare_targets.append(("historical_best", db.hall_of_fame[0]))

        for label, target in compare_targets:
            print(f"\n{'='*60}")
            print(f"PER-RECEIVER COMPARISON — {label} (fit={target.fitness:.3f})")
            print(f"{'='*60}")
            compress_fn = compile_compressor(target.code)
            print(f"{'Model':12} {'norm_acc':>10} {'event_ret':>10} {'s_len':>8}")
            print("─" * 45)

            accs: list[float] = []
            for receiver in config.receiver_models:
                solo = replace(config, enable_multi_receiver=False, proxy_model=receiver, eval_repeats=1)
                results = []
                for s in samples[:10]:
                    try:
                        r = await evaluate_async(compress_fn, s, solo)
                        results.append(r)
                    except Exception:
                        pass
                if results:
                    acc = sum(r.normalized_acc for r in results) / len(results)
                    evt = sum(r.event_retention for r in results) / len(results)
                    slen = sum(r.s_len for r in results) / len(results)
                    print(f"{receiver:12} {acc:10.3f} {evt:10.3f} {slen:8.1f}x")
                    accs.append(acc)
            if len(accs) >= 2:
                print(f"\nMax acc gap: {max(accs)-min(accs):.3f} (smaller = more universal)")


def main():
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    loop.run_until_complete(async_main())


if __name__ == "__main__":
    main()
