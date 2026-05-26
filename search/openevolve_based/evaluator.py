"""OpenEvolve → evolve_compressor_mb adapter.

openevolve calls `evaluate(program_path)` (sync). We wrap
`cascade_evaluate_async` via `asyncio.run()` and map the avg_result dict to
metrics openevolve understands (combined_score, accuracy, comp_ratio, validity,
compression_bin).

Runtime state (samples, Config, CascadeConfig, fitness_cfg_list) is loaded
once per process from a pickle written by `run.py` preflight. Path is taken
from env var `OE_RUNTIME_STATE`, with a default next to this file.

Compression-bin mapping (MAP-Elites feature axis):
  bin 0  qa_safe     s_len <  1.9   (target 1.5)
  bin 1  balanced    1.9 <= s_len < 2.65  (target 2.25)
  bin 2  high_comp   s_len >= 2.65  (target 3.0)
"""
from __future__ import annotations

import asyncio
import importlib.util
import os
import pickle
import sys
import traceback
from typing import Any, Optional

# Make evolve_compressor_mb importable
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from openevolve.evaluation_result import EvaluationResult  # vendored

from evolve_compressor_mb.compression_helpers import precompute
from evolve_compressor_mb.config import Config
from evolve_compressor_mb.data_types import CascadeConfig, EvalSample
from evolve_compressor_mb.evaluation import cascade_evaluate_async
from evolve_compressor_mb.llm_interface import register_llm_backend

from openevolve_based.fitness_hook import score as _fitness_score


# ---------------------------------------------------------------------------
# Runtime state (loaded once per process)
# ---------------------------------------------------------------------------

_DEFAULT_STATE_PATH = os.path.join(os.path.dirname(__file__), "_runtime_state.pkl")
_STATE_PATH = os.environ.get("OE_RUNTIME_STATE", _DEFAULT_STATE_PATH)

_STATE: Optional[dict[str, Any]] = None
_WORKER_INITIALISED = False


def _init_worker_once(samples: list[EvalSample]) -> None:
    """Run once per worker process: proxy backend + spaCy warm-up.

    openevolve runs each candidate in a ProcessPoolExecutor worker (spawn on
    macOS), so the module-level `_llm_backend` global and spaCy cache are both
    empty at worker boot. cascade_evaluate_async raises `NotImplementedError`
    without a backend, and re-parsing every sample text cold is slow. We do
    both here the first time `_load_state()` resolves in this process.
    """
    global _WORKER_INITIALISED
    if _WORKER_INITIALISED:
        return

    # --- proxy backend (receiver + judge channel used by cascade) ---
    import run_experiment_mb as rexp
    rexp._init_clients()
    register_llm_backend(rexp.routing_backend, logprob_fn=rexp.routing_logprob_backend)

    # --- spaCy cache ---
    precompute(s.text for s in samples)

    _WORKER_INITIALISED = True


def _load_state() -> dict[str, Any]:
    global _STATE
    if _STATE is not None:
        return _STATE
    if not os.path.exists(_STATE_PATH):
        raise RuntimeError(
            f"Runtime state pickle not found at {_STATE_PATH}. "
            f"run.py preflight must write it before the evolution loop starts. "
            f"Set OE_RUNTIME_STATE=<path> to override."
        )
    with open(_STATE_PATH, "rb") as f:
        _STATE = pickle.load(f)
    required = {"samples", "config", "cascade_cfg"}
    missing = required - set(_STATE)
    if missing:
        raise RuntimeError(f"Runtime state missing keys: {missing}")
    # Propagate dual-path floors into fitness_hook module globals so the
    # subprocess evaluator's fitness calls respect the floor set by the parent
    # (preflight baseline). Without this, subprocess floors stay at 0.
    _d_floor = float(_STATE.get("dual_path_direct_floor", 0.0))
    _r_floor = float(_STATE.get("dual_path_reconstruct_floor", 0.0))
    if _d_floor > 0.0 or _r_floor > 0.0:
        from openevolve_based.fitness_hook import set_dual_path_floors
        set_dual_path_floors(_d_floor, _r_floor)
    # Propagate the comp-ratio window too. openevolve spawns workers (spawn
    # start method), so each worker re-imports fitness_hook fresh and its
    # COMP_FLOOR/CEILING sit at the module defaults [1.3, 3.0] — the parent's
    # _configure_comp_window() mutation does NOT cross the process boundary.
    # Without this, every child of a target_ratio>3.0 run (4x/6x/9x) is
    # rejected at stage1 (ratio outside [1.3, 3.0]) and never reaches QA.
    # cascade_cfg.stage1_min/max_ratio already hold the configured window.
    _cc = _STATE.get("cascade_cfg")
    if _cc is not None:
        from openevolve_based import fitness_hook as _fh
        _fh.COMP_FLOOR = float(_cc.stage1_min_ratio)
        _fh.COMP_CEILING = float(_cc.stage1_max_ratio)
    _init_worker_once(_STATE["samples"])
    return _STATE


# ---------------------------------------------------------------------------
# Program loading
# ---------------------------------------------------------------------------

def _load_compress_fn(program_path: str):
    """Import the candidate module and return its `compress` callable.

    openevolve writes each candidate to a unique file path, so module-cache
    collisions are not a concern. We still use a unique module name to be safe.
    """
    unique_name = f"oe_program_{abs(hash(program_path)) % (10**9)}"
    spec = importlib.util.spec_from_file_location(unique_name, program_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create module spec for {program_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, "compress", None)
    if not callable(fn):
        raise AttributeError("Program module has no callable `compress`")
    return fn


# ---------------------------------------------------------------------------
# Compression-bin tag (observability only — MAP-Elites axis is `comp_ratio`,
# not this bin. run.py pre-seeds feature_stats so comp_ratio minmax stays
# anchored on [1.0, 5.0] with 3 bins ~= [1, 2.33], [2.33, 3.67], [3.67, 5].)
# ---------------------------------------------------------------------------

# 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0. Bin is a debug label only; openevolve
# MAP-Elites uses the minmax-rescaled comp_ratio feature.
_BIN_EDGES = (1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75)
_BIN_NAMES = ("b0", "b1", "b2", "b3", "b4", "b5", "b6", "b7")


def _compression_bin(s_len: float) -> int:
    idx = 0
    for edge in _BIN_EDGES:
        if s_len < edge:
            return idx
        idx += 1
    return idx  # = 7 (last bin)


def _fallback_score(s_len: float, qa_acc: float) -> float:
    """Used only if fitness_overrides isn't wired (shouldn't happen in prod).

    Hard-reject outside the active comp window. Reads from fitness_hook so it
    tracks --target-ratio mutations done in run.py:_configure_comp_window.
    """
    from openevolve_based import fitness_hook as _fh
    if s_len < _fh.COMP_FLOOR or s_len > _fh.COMP_CEILING:
        return 0.0
    return float(qa_acc)


# ---------------------------------------------------------------------------
# Result → metrics mapping
# ---------------------------------------------------------------------------

def _result_to_metrics(
    status: str,
    avg_result: Optional[dict],
    artifact: Any,
) -> tuple[dict, dict]:
    """Translate cascade_evaluate_async output to openevolve's metrics dict."""
    artifacts: dict[str, Any] = {}
    if artifact is not None:
        if getattr(artifact, "improvement_hint", None):
            artifacts["improvement_hint"] = artifact.improvement_hint
        if getattr(artifact, "stderr", None):
            artifacts["stderr"] = artifact.stderr

    # up in the pilot log (artifacts dict is otherwise only stored in-memory).
    if status != "ok":
        import sys as _sys
        print(f"[DEBUG-FILTER] status={status!r}  avg_result_present={avg_result is not None}",
              file=_sys.stdout, flush=True)
        for _k, _v in artifacts.items():
            print(f"[DEBUG-FILTER]   {_k}: {str(_v)[:800]}",
                  file=_sys.stdout, flush=True)

    # Filtered at S1 → no reliable metrics; minimal scalar
    if status == "filtered_s1" or avg_result is None:
        return (
            {
                "combined_score": 0.0,
                "accuracy": 0.0,
                "comp_ratio": 0.0,
                "validity": 0.0,
                "compression_bin": 0,
                "filter_status": status,
            },
            artifacts,
        )

    qa_acc = float(avg_result.get("normalized_acc", 0.0) or 0.0)
    s_len = float(avg_result.get("s_len", 0.0) or 0.0)
    bin_idx = _compression_bin(s_len)

    # Filtered at S2 / S3 → accuracy meaningful but gated; surface partial.
    validity = 1.0 if status == "ok" else 0.5

    overrides = _load_state().get("fitness_overrides")
    if overrides is not None and status == "ok":
        try:
            combined = _fitness_score(avg_result, overrides)
        except Exception:
            combined = _fallback_score(s_len, qa_acc)
    else:
        combined = _fallback_score(s_len, qa_acc)

    metrics = {
        "combined_score": combined,
        "accuracy": qa_acc,
        "comp_ratio": s_len,
        "validity": validity,
        "compression_bin": bin_idx,
        "compression_bin_name": _BIN_NAMES[bin_idx],
        "filter_status": status,
    }

    # Surface summary-task metrics too when present.
    for k in ("bertscore_f1", "event_retention", "hallucination_score"):
        v = avg_result.get(k)
        if v is not None:
            metrics[k] = float(v)

    # + min_qa_acc so openevolve archive programs carry both paths separately
    # for diagnostic inspection. combined_score is already fitness_hook's
    # min-with-floors output.
    if avg_result.get("_dual_path"):
        for k in (
            "direct_qa_acc", "reconstruct_qa_acc", "min_qa_acc",
            # v3 two-stage gate: surface argmax rates for archive + diagnostics
            "direct_argmax_correct", "reconstruct_argmax_correct",
            "direct_qa_acc_f1", "reconstruct_qa_acc_f1",
        ):
            v = avg_result.get(k)
            if v is not None:
                metrics[k] = float(v)

    return metrics, artifacts


# ---------------------------------------------------------------------------
# openevolve entry points
# ---------------------------------------------------------------------------

def _run_cascade(
    compress_fn,
    samples,
    config: Config,
    cascade_cfg: CascadeConfig,
    iteration: int = 0,
    population_best_acc: float = 0.0,
):
    """Run the async cascade from a sync context.

    openevolve's evaluator loop runs each candidate in its own subprocess
    (default), so nested event loops should not collide. If openevolve is
    invoked from inside another running loop we fall back to a new loop.
    """
    try:
        return asyncio.run(
            cascade_evaluate_async(
                compress_fn=compress_fn,
                samples=samples,
                config=config,
                cascade_cfg=cascade_cfg,
                iteration=iteration,
                population_best_acc=population_best_acc,
            )
        )
    except RuntimeError as e:
        if "cannot be called from a running event loop" not in str(e):
            raise
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(
                cascade_evaluate_async(
                    compress_fn=compress_fn,
                    samples=samples,
                    config=config,
                    cascade_cfg=cascade_cfg,
                    iteration=iteration,
                    population_best_acc=population_best_acc,
                )
            )
        finally:
            loop.close()


def _error_result(err_type: str, msg: str, tb: str = "") -> EvaluationResult:
    artifacts = {"error_type": err_type, "error_message": msg}
    if tb:
        artifacts["full_traceback"] = tb
    return EvaluationResult(
        metrics={
            "combined_score": 0.0,
            "accuracy": 0.0,
            "comp_ratio": 0.0,
            "validity": 0.0,
            "compression_bin": 0,
            "error": msg,
        },
        artifacts=artifacts,
    )


def evaluate_stage1(program_path: str) -> EvaluationResult:
    """Cheap first-stage filter: compile + smoke call on a few samples.

    No LLM calls here — just ensures the program compiles, `compress` is
    callable, and produces a non-empty string within the acceptable ratio
    range. openevolve uses this to drop garbage candidates before spending
    receiver-model budget on them.
    """
    try:
        state = _load_state()
    except Exception as e:
        return _error_result("StateLoadError", str(e), traceback.format_exc())

    try:
        compress_fn = _load_compress_fn(program_path)
    except Exception as e:
        return _error_result(type(e).__name__, str(e), traceback.format_exc())

    # v3: behavior-fingerprint dedup — reject clones of already-evaluated
    # programs (same compress output on 8 probe texts).
    if os.environ.get("V3_ENABLE_DEDUP", "0") == "1":
        try:
            from openevolve_based_gpu.dedup import is_clone
            is_dup, fp = is_clone(compress_fn)
            if is_dup:
                return EvaluationResult(
                    metrics={
                        "combined_score": 0.0,
                        "validity": 0.0,
                        "comp_ratio": 0.0,
                        "runs_successfully": 0.0,
                        "compression_bin": 0,
                    },
                    artifacts={
                        "stage": "stage1",
                        "filter_status": "clone",
                        "fingerprint": fp,
                        "error_message": f"duplicate behavior fingerprint {fp}",
                    },
                )
        except Exception as e:
            print(f"[dedup] check skipped: {e}")

    samples = state["samples"][:4]  # a handful is enough to catch crashes
    ratios = []
    try:
        for s in samples:
            out = compress_fn(s.text)
            if not isinstance(out, str) or not out.strip():
                return EvaluationResult(
                    metrics={
                        "combined_score": 0.0,
                        "validity": 0.0,
                        "comp_ratio": 0.0,
                        "runs_successfully": 0.0,
                    },
                    artifacts={"error_message": "compress returned empty output"},
                )
            src_n = max(1, len(s.text.split()))
            out_n = max(1, len(out.split()))
            ratios.append(src_n / out_n)
    except Exception as e:
        return _error_result(type(e).__name__, str(e), traceback.format_exc())

    avg_ratio = sum(ratios) / len(ratios) if ratios else 0.0
    bin_idx = _compression_bin(avg_ratio)
    # Emit 0.51 (barely above cascade_thresholds[0]=0.5 in config.yaml) so
    # stage1 passes gating but cannot beat any real stage2 result. If we
    # returned 1.0 here, a stage2 timeout would leave the candidate at 1.0
    # and it would displace genuine stage2 completions (0.5–0.9). 0.0 past
    # the ratio bounds still hard-rejects.
    # Bounds come from fitness_hook (mutated by run.py:_configure_comp_window
    # in --target-ratio mode, e.g., [6.75, 11.25] at target=9.0).
    from openevolve_based import fitness_hook as _fh
    combined = 0.51 if _fh.COMP_FLOOR <= avg_ratio <= _fh.COMP_CEILING else 0.0
    return EvaluationResult(
        metrics={
            "combined_score": combined,
            "comp_ratio": avg_ratio,
            "validity": 1.0,
            "runs_successfully": 1.0,
            "compression_bin": bin_idx,
        },
        artifacts={"stage": "stage1", "smoke_ratios": ratios},
    )


def evaluate_stage2(program_path: str) -> EvaluationResult:
    """Full cascade — QA accuracy, summary quality, all receivers."""
    return evaluate(program_path)


def evaluate(program_path: str) -> EvaluationResult:
    """Main evaluator entry point called by openevolve's controller."""
    try:
        state = _load_state()
    except Exception as e:
        return _error_result("StateLoadError", str(e), traceback.format_exc())

    try:
        compress_fn = _load_compress_fn(program_path)
    except Exception as e:
        return _error_result(type(e).__name__, str(e), traceback.format_exc())

    config: Config = state["config"]
    cascade_cfg: CascadeConfig = state["cascade_cfg"]
    samples: list[EvalSample] = state["samples"]
    iteration: int = int(state.get("iteration", 0))
    pop_best_acc: float = float(state.get("population_best_acc", 0.0))

    try:
        status, avg_result, artifact = _run_cascade(
            compress_fn=compress_fn,
            samples=samples,
            config=config,
            cascade_cfg=cascade_cfg,
            iteration=iteration,
            population_best_acc=pop_best_acc,
        )
    except Exception as e:
        return _error_result(type(e).__name__, str(e), traceback.format_exc())

    metrics, artifacts = _result_to_metrics(status, avg_result, artifact)

    # can inspect the actual mutator output that produced the failing ratio.
    if status != "ok":
        try:
            import shutil as _shutil
            import time as _time
            _dump_dir = "/tmp/v3_failed_children"
            os.makedirs(_dump_dir, exist_ok=True)
            _tag = f"iter{iteration:03d}_{int(_time.time())}_{status}"
            _dest = os.path.join(_dump_dir, f"{_tag}.py")
            _shutil.copy(program_path, _dest)
            print(f"[DEBUG-DUMP] saved failing child: {_dest}", flush=True)
        except Exception as _e:
            print(f"[DEBUG-DUMP] save failed: {_e}", flush=True)
    return EvaluationResult(metrics=metrics, artifacts=artifacts)
