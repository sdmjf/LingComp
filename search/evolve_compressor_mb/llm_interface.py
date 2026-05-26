"""LLM call interface — async-first, with sync wrappers.

Users plug in their real API implementation by setting Config.use_real_llm = True
and overriding `register_llm_backend()`.
"""

from __future__ import annotations

import asyncio
import re
from typing import Callable, Optional, Awaitable

from evolve_compressor_mb.config import Config

# ---------------------------------------------------------------------------
# Backend registry — users register an async callable
# ---------------------------------------------------------------------------

# Signature: async (prompt, model, **kwargs) -> str
_llm_backend: Optional[Callable[..., Awaitable[str]]] = None
_llm_logprob_backend: Optional[Callable[..., Awaitable[tuple[str, float]]]] = None


def register_llm_backend(
    fn: Callable[..., Awaitable[str]],
    logprob_fn: Optional[Callable[..., Awaitable[tuple[str, float]]]] = None,
):
    """Register an async LLM backend.

    Args:
        fn: async (prompt: str, model: str, **kwargs) -> str
        logprob_fn: async (prompt: str, model: str, **kwargs) -> (str, float)
    """
    global _llm_backend, _llm_logprob_backend
    _llm_backend = fn
    _llm_logprob_backend = logprob_fn


# ---------------------------------------------------------------------------
# Core async call
# ---------------------------------------------------------------------------

async def call_llm_async(
    prompt: str,
    model: str = "proxy",
    config: Optional[Config] = None,
    **kwargs,
) -> str:
    """Async LLM call — routes to real backend or mock."""
    cfg = config or Config()

    if cfg.use_real_llm:
        if _llm_backend is None:
            raise NotImplementedError(
                "use_real_llm=True but no backend registered. "
                "Call register_llm_backend(your_async_fn) first."
            )
        return await _llm_backend(prompt, model, **kwargs)

    # ---- Mock implementation ----
    return _mock_llm(prompt)


async def call_llm_with_logprobs_async(
    prompt: str,
    model: str = "proxy",
    config: Optional[Config] = None,
    **kwargs,
) -> tuple[str, float]:
    """Async LLM call that also returns log-probability."""
    cfg = config or Config()

    if cfg.use_real_llm:
        if _llm_logprob_backend is not None:
            return await _llm_logprob_backend(prompt, model, **kwargs)
        # Fallback: call regular backend, return dummy logprob
        text = await call_llm_async(prompt, model, config, **kwargs)
        return text, -0.5

    response = _mock_llm(prompt)
    mock_logprob = -0.3 if "OPTIONS:" in prompt.upper() else -1.0
    return response, mock_logprob


# ---------------------------------------------------------------------------
# Sync wrappers (for notebook / non-async contexts)
# ---------------------------------------------------------------------------

def call_llm(prompt: str, model: str = "proxy", config: Optional[Config] = None, **kwargs) -> str:
    """Synchronous LLM call — wraps the async version."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        # We're inside an event loop (e.g., Jupyter) — use nest_asyncio or thread
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(
                asyncio.run, call_llm_async(prompt, model, config, **kwargs)
            ).result()
    return asyncio.run(call_llm_async(prompt, model, config, **kwargs))


def call_llm_with_logprobs(
    prompt: str, model: str = "proxy", config: Optional[Config] = None, **kwargs
) -> tuple[str, float]:
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(
                asyncio.run,
                call_llm_with_logprobs_async(prompt, model, config, **kwargs),
            ).result()
    return asyncio.run(call_llm_with_logprobs_async(prompt, model, config, **kwargs))


# ---------------------------------------------------------------------------
# Mock
# ---------------------------------------------------------------------------

_mock_call_counter = 0


def _mock_llm(prompt: str) -> str:
    """Mock LLM with varied responses to avoid overfitting to a single answer.

    QA tasks cycle through A/B/C/D with a bias toward A (60% A, rest split)
    to simulate realistic but non-trivial evaluation noise.
    """
    import random as _rnd
    global _mock_call_counter
    _mock_call_counter += 1

    prompt_upper = prompt.upper()
    prompt_lower = prompt.lower()

    if "OPTIONS:" in prompt_upper:
        # Weighted random: A=60%, B=20%, C=10%, D=10%
        return _rnd.choices(["A", "B", "C", "D"], weights=[60, 20, 10, 10])[0]

    # Comprehension decode mock: paraphrase the compressed text
    if "<compressed>" in prompt_lower or "rewrite this into clear" in prompt_lower:
        body_match = re.search(r"<COMPRESSED>\n(.+?)\n</COMPRESSED>", prompt, flags=re.S)
        if not body_match:
            body_match = re.search(r"COMPRESSED TEXT:\n(.+?)(?:\n\n|$)", prompt, flags=re.S)
        if body_match:
            body = body_match.group(1).strip()
            return body  # return the compressed text as-is (mock "decode")
        return "Information was provided about people and events."

    body_match = re.search(r"TEXT:\n(.+?)\n\n(?:QUESTION|TASK):", prompt, flags=re.S)
    if body_match:
        body = body_match.group(1).strip()
        return " ".join(body.split()[:20])

    # Judge mock
    if "rate on a scale" in prompt_lower:
        return str(_rnd.choice([3, 4, 5]))
    if "reply only yes or no" in prompt_lower:
        return _rnd.choice(["YES", "NO"])

    return "OK"
