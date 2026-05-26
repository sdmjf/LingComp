"""Run the openevolve-based compressor evolution.

Preflight (sync):
  1. load samples from CSV
  2. register proxy backend so cascade_evaluate_async's receiver/judge calls
     reach the proxy
  3. build Config + CascadeConfig + fitness_overrides
  4. measure the seed's (acc, comp) once to anchor the 3-zone fitness
  5. write runtime state pickle the evaluator module reads

Evolution (async):
  6. load openevolve config.yaml
  7. inject the strong tier (claude-sonnet-4-6 @ 25%) so the ensemble is
     3-way (40/35/25) instead of the yaml's 2-way (40/35)
  8. instantiate OpenEvolve and await controller.run(iterations=N)
  9. print per-bin best
"""
from __future__ import annotations

import argparse
import asyncio
import os
import pickle
import sys
from typing import Optional

# Line-buffer stdout so preflight/seed-injection prints appear in tail -f
# instead of piling up in an 8KB block buffer (seen during 4_21_smoke_p1fix
# where 30 min of silent work looked like a hang).
try:
    sys.stdout.reconfigure(line_buffering=True)
except AttributeError:
    pass

# Repo root so `evolve_compressor_mb` and `run_experiment_mb` import
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, ".."))
for p in (_REPO_ROOT, _HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from evolve_compressor_mb.compression_helpers import precompute
from evolve_compressor_mb.config import Config, TaskConfig
from evolve_compressor_mb.data_types import CascadeConfig, EvalSample
from evolve_compressor_mb.evaluation import cascade_evaluate_async
from evolve_compressor_mb.llm_interface import register_llm_backend

# `run_experiment_mb` carries the proxy client init + tier routing. We reuse
# its routing_backend so receivers and judges route through the same proxy.
import run_experiment_mb as rexp

from openevolve.config import load_config as load_openevolve_config
from openevolve.config import LLMModelConfig
from openevolve.controller import OpenEvolve

from openevolve_based.fitness_hook import make_bank_overrides


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run openevolve-based compressor evolution.")
    p.add_argument("--csv", type=str, default="datasets/pilot_mixed_v3.csv",
                   help="Path to evaluation CSV with QA + summary samples.")
    p.add_argument("--max-samples", type=int, default=60,
                   help="Sample count per iteration of cascade_evaluate_async.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--iterations", type=int, default=5,
                   help="Evolution iterations (overrides config.yaml).")
    p.add_argument("--save-dir", type=str, default="openevolve_based/evolve_runs/oe_smoke",
                   help="Output dir for programs, logs, checkpoints.")
    p.add_argument("--config", type=str, default="openevolve_based/config.yaml")
    p.add_argument("--initial-program", type=str,
                   default="openevolve_based/initial_program.py")
    p.add_argument("--evaluator", type=str, default="openevolve_based/evaluator.py")
    p.add_argument("--strong-model", type=str, default="gpt-5.5",
                   help="3rd tier model added to the ensemble. "
                        "2026-05-16 proxy: was gpt-5.4-2026-03-05.")
    p.add_argument("--strong-weight", type=float, default=0.25)
    p.add_argument("--skip-anchor", action="store_true",
                   help="Skip seed anchor measurement (faster; fitness uses placeholder).")
    p.add_argument("--resume", type=str, default=None,
                   help="Path to checkpoint to resume from.")
    p.add_argument("--seed-set",
                   choices=["minimal", "v11", "v11+high", "high-only"],
                   default="v11+high",
                   help="Which seed pool to inject before the evolution loop. "
                        "'minimal' = initial_program.py only (matches pre-2026-04-21 "
                        "behavior). 'v11' = 24 V11 pipelines (own per-bin ratios). "
                        "'v11+high' = v11 + high-comp seeds. 'high-only' = ONLY the "
                        "high-comp seeds (recommended for --target-ratio single-ratio "
                        "runs, where v11's hardcoded per-bin ratios would all get "
                        "filtered out anyway).")
    p.add_argument("--qa-only", action="store_true", default=True,
                   help="Filter samples to task=='qa' only at load time.")
    p.add_argument("--no-qa-only", dest="qa_only", action="store_false",
                   help="Disable QA filtering (keep summary samples too).")
    # matches the given value(s). Used to drop D_ultralong from training so
    # the pool fits in OpenRouter's 32K-token context (no local Q4 needed).
    # D_ultralong is then held out as the OOD evaluation set.
    p.add_argument("--exclude-source", action="append", default=[],
                   help="Skip samples whose `_source` column matches. "
                        "Repeatable: --exclude-source D_ultralong --exclude-source ...")
    p.add_argument("--enable-dual-path", action="store_true", default=True,
                   help="Enable dual-path eval: compress → direct QA + reconstruct → QA.")
    p.add_argument("--no-dual-path", dest="enable_dual_path", action="store_false")
    p.add_argument("--direct-floor-pct", type=float, default=0.80,
                   help="direct_qa_floor = X × baseline_direct_qa_acc.")
    p.add_argument("--reconstruct-floor-pct", type=float, default=0.80,
                   help="reconstruct_qa_floor = X × baseline_reconstruct_qa_acc.")
    p.add_argument("--merge-train-mixed", action="store_true", default=True,
                   help="Merge QA entries from pilot_train_v2.csv + pilot_mixed_v3.csv "
                        "deduped by id. Validation csvs are never merged.")
    p.add_argument("--no-merge", dest="merge_train_mixed", action="store_false")
    p.add_argument("--skip-baseline", action="store_true",
                   help="Skip baseline preflight measurement (floors stay 0). Use only for "
                        "plumbing tests — floors are disabled so no candidate is rejected.")
    p.add_argument("--val-csv", type=str, default="datasets/pilot_val_v2.csv",
                   help="Held-out validation CSV for periodic progress reports.")
    p.add_argument("--val-watch-interval", type=int, default=5,
                   help="Run val-progress report every N iterations (default 5).")
    p.add_argument("--skip-val-watch", action="store_true",
                   help="Disable periodic val-progress reports.")
    p.add_argument("--skip-seed-injection", action="store_true",
                   help="Skip seed injection (use when resuming from checkpoint, "
                        "to avoid duplicating seeds already in the loaded archive).")
    p.add_argument("--target-ratio", type=float, default=None,
                   help="Pin evolution to one compression ratio (e.g., 4.0). "
                        "When set, all seeds are emitted at this ratio, COMP_FLOOR/"
                        "CEILING narrow to ratio±--ratio-window, MAP-Elites bins "
                        "are re-spaced inside the window, and seed-injection accepts "
                        "only candidates inside the window. Used to run one evolution "
                        "per tier across {1.5, 2.5, 4.0, 6.0, 9.0}. Default None = "
                        "legacy wide-band [1.3, 3.0]x behavior.")
    p.add_argument("--ratio-window", type=float, default=0.5,
                   help="ABSOLUTE half-width for --target-ratio window. 0.5 means "
                        "the run accepts candidates in [target-0.5, target+0.5]. "
                        "Example: target=4.0 window=0.5 → [3.5, 4.5]. "
                        "Ignored when --target-ratio is unset.")
    p.add_argument("--gap-ceiling-mult", type=float, default=2.0,
                   help="|D-R| ceiling as a multiple of baseline argmax gap. "
                        "Candidates with gap above this are hard-rejected by "
                        "fitness_hook.score(). Final ceiling = max(--gap-ceiling-floor, "
                        "mult × baseline_gap). 0.0 = disable gap ceiling.")
    p.add_argument("--gap-ceiling-floor", type=float, default=0.35,
                   help="Floor for the gap ceiling. Prevents over-rejection when "
                        "baseline is perfectly D=R aligned. Set 0 to disable floor.")
    p.add_argument("--max-context-chars", type=int, default=0,
                   help="If >0, truncate every sample's context to this many "
                        "characters BEFORE spaCy / cascade. Big speedup on "
                        "D_ultralong (200K char docs → 20-30s spaCy each). "
                        "Set 40000 for fast smoke; 0 = no truncation.")
    p.add_argument("--spacy-n-process", type=int, default=4,
                   help="spaCy precompute parallelism. 4 ≈ 3-4x speedup on "
                        "long contexts. Set 1 to disable multiprocessing.")
    return p


def _load_val_samples(val_csv: str, qa_only: bool = True,
                       exclude_sources: Optional[list[str]] = None):
    """Load validation samples via the same loader as training."""
    from run_experiment_mb import load_samples
    samples = load_samples(
        val_csv, max_samples=10_000, seed=42,
        exclude_sources=exclude_sources if exclude_sources else None,
    )
    if qa_only:
        samples = [s for s in samples if s.task == "qa"]
    return samples


# ---------------------------------------------------------------------------
# Preflight helpers
# ---------------------------------------------------------------------------

def _compile_seed(initial_program_path: str):
    """Import the seed program and return its `compress` callable."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("oe_seed", initial_program_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.compress


async def _anchor_seed(
    samples: list[EvalSample],
    config: Config,
    cascade_cfg: CascadeConfig,
    seed_compress_fn,
) -> tuple[float, float]:
    """Run the seed through a tiny cascade pass, return (acc, s_len).

    We use a scaled-down CascadeConfig (6 QA + 6 summary) so this is cheap
    yet representative.
    """
    from dataclasses import replace
    small_cfg = replace(
        cascade_cfg,
        stage1_sample_size=2,
        stage2_sample_size=3,
        stage3_sample_size=6,
        stage4_sample_size=0,
    )
    status, avg, _ = await cascade_evaluate_async(
        compress_fn=seed_compress_fn,
        samples=samples,
        config=config,
        cascade_cfg=small_cfg,
        iteration=0,
        population_best_acc=0.0,
    )
    if status.startswith("filtered") or avg is None:
        print(f"[preflight] seed anchor cascade filtered at {status}; "
              f"falling back to sane defaults.")
        return 0.65, 2.0
    acc = float(avg.get("normalized_acc", 0.65))
    s_len = float(avg.get("s_len", 2.0))
    print(f"[preflight] seed anchor: acc={acc:.3f}  s_len={s_len:.3f}x")
    return acc, s_len


async def _measure_dual_path_baselines(
    samples: list[EvalSample],
    receiver_keys: list[str],
    config: Config,
    reconstruct_temperature: float = 0.0,
) -> tuple[float, float, float, float, dict[str, float], dict[str, float]]:
    """Measure baseline accuracy on training, mirroring candidate scoring.

    2026-05-15 (C1): baseline scoring is now ALIGNED with candidate
    ``evaluate_dual_path_async``:
      - MC samples (RACE, ``sample.options`` present) → EXACT_MATCH (0/1)
      - ext samples (Qasper/MultiDoc/UltraLong) → **LLM-as-judge** (0/1, primary)
    Previously baseline used ``score_qa_any_backend(prefer_logprob=True)``
    which returned token-F1 for ext samples — a different SCALE from the
    binary judge metric used by candidates. The dynamic cascade threshold
    derived from baseline now lives on the same axis as candidate
    ``normalized_acc`` (= mean_sample(mean_recv(min(direct_acc, recon_acc)))).

    Returns 6-tuple:
      (direct_acc_mean, recon_acc_mean, direct_acc_mean, recon_acc_mean,
       per_sample_baseline,        # primary: Judge/EM
       per_sample_f1_baseline)     # reference: token-F1 (for downstream analysis)

    The first four globals are returned as the same number twice (acc_mean for
    direct + same for recon) to preserve the legacy 4-float tuple shape used
    by ``set_dual_path_floors`` and gap-ceiling math; the meaningful payload
    is in the two per-sample dicts.
    """
    import random as _rnd
    from collections import defaultdict
    from run_experiment_mb import reconstruct_async, _receiver_generate
    from evolve_compressor_mb.scoring import (
        build_prompt, score_response, infer_scoring_method,
        score_llm_judge_binary_async,
    )
    from evolve_compressor_mb.data_types import EvalSample as _EvalSample

    direct_acc_all: list[float] = []
    recon_acc_all: list[float] = []
    direct_f1_all: list[float] = []
    recon_f1_all: list[float] = []
    # Per-sample accumulators across receivers.
    per_sample_acc: dict[str, list[tuple[float, float]]] = defaultdict(list)
    per_sample_f1:  dict[str, list[tuple[float, float]]] = defaultdict(list)
    n_total = len(samples) * len(receiver_keys)
    done = 0
    print(f"[preflight] measuring dual-path baselines over {len(samples)} samples "
          f"× {len(receiver_keys)} receivers = {n_total} evals "
          f"(judge for ext + EM for MC; F1 stored for analysis)…", flush=True)

    sem = asyncio.Semaphore(24)

    async def _score_one(resp: str, sample: EvalSample, method) -> tuple[float, float]:
        """Returns (acc, f1) for a single (response, sample) pair.

        f1 = always token F1 via score_response with TOKEN_F1 method.
        acc = EM for MC samples, Judge for ext samples (matches candidate).
        """
        f1 = float(score_response(resp, sample.answer, method, None))
        if method.value == "exact_match":
            acc = f1  # EM == acc for MC, same scale
        else:
            try:
                acc = float(await score_llm_judge_binary_async(
                    candidate=resp, reference=str(sample.answer),
                    question=sample.question, config=config,
                ))
            except Exception as e:
                print(f"  [preflight-baseline] judge failed for "
                      f"{sample.sample_id} ({type(e).__name__}: {e}); "
                      f"falling back to F1={f1:.3f}", flush=True)
                acc = f1
        return acc, f1

    async def _one(sample: EvalSample, receiver_key: str):
        nonlocal done
        method = infer_scoring_method(sample)
        async with sem:
            # ---- direct: receiver answers from ORIGINAL text ----
            prompt_direct = build_prompt(sample.text, sample)
            resp_direct = await _receiver_generate(receiver_key, prompt_direct)
            d_acc, d_f1 = await _score_one(resp_direct, sample, method)

            # ---- reconstruct: comp_model expands; receiver answers from expanded ----
            other = [r for r in receiver_keys if r != receiver_key]
            comp_model = _rnd.choice(other) if other else receiver_key
            reconstructed = await reconstruct_async(
                sample.text, comp_model_key=comp_model,
                temperature=reconstruct_temperature,
            )
            if not reconstructed or not reconstructed.strip():
                reconstructed = sample.text
            recon_sample = _EvalSample(
                sample_id=sample.sample_id, text=reconstructed,
                question=sample.question, answer=sample.answer,
                task=sample.task, options=sample.options,
            )
            prompt_recon = build_prompt(reconstructed, recon_sample)
            resp_recon = await _receiver_generate(receiver_key, prompt_recon)
            r_acc, r_f1 = await _score_one(resp_recon, sample, method)
        done += 1
        if done % 30 == 0:
            print(f"  baseline progress: {done}/{n_total}", flush=True)
        return sample.sample_id, d_acc, r_acc, d_f1, r_f1

    tasks = [_one(s, rk) for s in samples for rk in receiver_keys]
    results = await asyncio.gather(*tasks)
    for sid, d_acc, r_acc, d_f1, r_f1 in results:
        direct_acc_all.append(d_acc)
        recon_acc_all.append(r_acc)
        direct_f1_all.append(d_f1)
        recon_f1_all.append(r_f1)
        per_sample_acc[sid].append((d_acc, r_acc))
        per_sample_f1[sid].append((d_f1, r_f1))

    # Per-sample baseline = receiver-weighted-mean of per-receiver
    # min(direct_acc, recon_acc). Matches candidate normalized_acc semantics
    # (same metric as candidate), not token-F1.
    per_sample_baseline: dict[str, float] = {}
    for sid, dr_pairs in per_sample_acc.items():
        per_receiver_min = [min(d, r) for d, r in dr_pairs]
        per_sample_baseline[sid] = float(
            sum(per_receiver_min) / max(len(per_receiver_min), 1)
        )
    # Parallel F1 dict for downstream analysis (not used for cascade gating).
    per_sample_f1_baseline: dict[str, float] = {}
    for sid, dr_pairs in per_sample_f1.items():
        per_receiver_min = [min(d, r) for d, r in dr_pairs]
        per_sample_f1_baseline[sid] = float(
            sum(per_receiver_min) / max(len(per_receiver_min), 1)
        )

    d_mean = float(sum(direct_acc_all) / max(len(direct_acc_all), 1))
    r_mean = float(sum(recon_acc_all)  / max(len(recon_acc_all),  1))
    # Return shape (6 elements). The first four globals are kept as (d_mean,
    # r_mean, d_mean, r_mean) — legacy callers used to consume (lp, lp, am, am)
    # tuples; now acc is binary so logprob and argmax collapse to the same.
    return (d_mean, r_mean, d_mean, r_mean,
            per_sample_baseline, per_sample_f1_baseline)


def _baseline_cache_path(samples: list[EvalSample], receiver_keys: list[str]) -> str:
    """Compute cache file path from sample IDs + receiver set."""
    import hashlib
    key_str = "|".join(sorted(s.sample_id for s in samples)) + "||" + \
              "|".join(sorted(receiver_keys))
    digest = hashlib.sha256(key_str.encode("utf-8")).hexdigest()[:16]
    cache_dir = os.path.join(_HERE, "_baseline_cache")
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, f"{digest}.json")


async def _get_or_measure_baselines(
    samples: list[EvalSample],
    receiver_keys: list[str],
    config: Config,
    reconstruct_temperature: float = 0.0,
) -> tuple[float, float, float, float, dict[str, float], dict[str, float]]:
    """Load baselines from cache if present, else measure+cache.

    Returns 6-tuple: (direct_acc, recon_acc, direct_acc, recon_acc,
    per_sample_baseline, per_sample_f1_baseline). The two dicts map
    sample_id → mean_recv(min(direct, recon)). `per_sample_baseline` uses
    Judge/EM (matches candidate normalized_acc). `per_sample_f1_baseline`
    uses token-F1, retained for downstream analysis only.

    Cache schema versions:
      v1 (pre-2026-04-22): {direct_baseline, reconstruct_baseline} — logprob only.
      v2 (2026-04-22+):    adds {direct_argmax_baseline, reconstruct_argmax_baseline}.
      v3 (2026-05-15a):    adds {per_sample_baseline} (flat-mean formula).
      v4 (2026-05-15b):    per_sample_baseline formula = mean_recv(min(d, r)).
      v5 (2026-05-15c):    baseline metric switched from F1 to Judge/EM (matches
        candidate normalized_acc). Adds per_sample_f1_baseline for analysis.
        v3/v4 caches invalidated (old per_sample is F1-scaled, not Judge-scaled).
    """
    import json as _json
    path = _baseline_cache_path(samples, receiver_keys)
    if os.path.exists(path):
        try:
            with open(path) as f:
                cache = _json.load(f)
            if cache.get("schema_version", 0) >= 5 and "per_sample_baseline" in cache:
                # v5 cache hit — return all 6 values
                per_sample = {str(k): float(v)
                              for k, v in cache["per_sample_baseline"].items()}
                per_sample_f1 = {str(k): float(v)
                                 for k, v in cache.get("per_sample_f1_baseline", {}).items()}
                print(f"[preflight] dual-path baselines loaded from cache (v5): "
                      f"direct={cache['direct_baseline']:.4f}  "
                      f"recon={cache['reconstruct_baseline']:.4f}  "
                      f"per_sample_n={len(per_sample)}  "
                      f"(metric: Judge[ext]+EM[MC], F1 stored separately)")
                return (
                    float(cache["direct_baseline"]),
                    float(cache["reconstruct_baseline"]),
                    float(cache["direct_argmax_baseline"]),
                    float(cache["reconstruct_argmax_baseline"]),
                    per_sample,
                    per_sample_f1,
                )
            elif "per_sample_baseline" in cache:
                print(f"[preflight] baseline cache is v{cache.get('schema_version', 3)} "
                      f"(F1-scaled per_sample); remeasuring with Judge/EM")
            elif "direct_argmax_baseline" in cache:
                print("[preflight] baseline cache is v2 (no per-sample); remeasuring")
            else:
                print("[preflight] baseline cache is v1 (no argmax); remeasuring")
        except Exception as e:
            print(f"[preflight] baseline cache read failed ({e}); remeasuring")
    (direct_acc, recon_acc, direct_acc_2, recon_acc_2,
     per_sample, per_sample_f1) = await _measure_dual_path_baselines(
        samples, receiver_keys, config, reconstruct_temperature,
    )
    with open(path, "w") as f:
        _json.dump({
            "direct_baseline": direct_acc,
            "reconstruct_baseline": recon_acc,
            "direct_argmax_baseline": direct_acc_2,
            "reconstruct_argmax_baseline": recon_acc_2,
            "per_sample_baseline": per_sample,
            "per_sample_f1_baseline": per_sample_f1,
            "n_samples": len(samples),
            "receivers": receiver_keys,
            "schema_version": 5,
            "metric": "judge_em",  # informational; ext=Judge, MC=EM
        }, f, indent=2)
    print(f"[preflight] dual-path baselines measured & cached → {path}  "
          f"(per_sample_n={len(per_sample)}, f1_n={len(per_sample_f1)})")
    return direct_acc, recon_acc, direct_acc_2, recon_acc_2, per_sample, per_sample_f1


def _write_runtime_state(
    state_path: str,
    samples: list[EvalSample],
    config: Config,
    cascade_cfg: CascadeConfig,
    fitness_overrides,
    dual_path_floors: tuple[float, float] = (0.0, 0.0),
) -> None:
    os.makedirs(os.path.dirname(state_path) or ".", exist_ok=True)
    with open(state_path, "wb") as f:
        pickle.dump({
            "samples": samples,
            "config": config,
            "cascade_cfg": cascade_cfg,
            "fitness_overrides": fitness_overrides,
            "dual_path_direct_floor": float(dual_path_floors[0]),
            "dual_path_reconstruct_floor": float(dual_path_floors[1]),
            "iteration": 0,
            "population_best_acc": 0.0,
        }, f)
    print(f"[preflight] wrote runtime state → {state_path} "
          f"({os.path.getsize(state_path) // 1024} KB)")


# ---------------------------------------------------------------------------
# LLM ensemble — add strong tier
# ---------------------------------------------------------------------------

def _model_api_key(model_name: str, default: str) -> str:
    """Pick the right proxy key for a given model name.

    2026-05-16: proxy splits models across groups (vip_2=GPT, vip_4_ds_*=
    deepseek, claude group=anthropic). One key per group. This function
    matches model name → env var. Returns `default` for unmatched names.

    2026-05-20: gpt-5.4-mini can route to its own sub-account key
    (PROXY_API_KEY_GPT_MINI) to spread the high-volume weak+judge traffic.
    Falls back to PROXY_API_KEY_GPT when GPT_MINI is unset (back-compat).
    """
    if model_name == "gpt-5.4-mini":
        return os.environ.get(
            "PROXY_API_KEY_GPT_MINI",
            os.environ.get("PROXY_API_KEY_GPT", default),
        )
    if model_name.startswith("gpt-"):
        return os.environ.get("PROXY_API_KEY_GPT", default)
    if model_name == "deepseek-v4-pro":
        return os.environ.get("PROXY_API_KEY_DS_PRO", default)
    if model_name == "deepseek-v4-flash":
        return os.environ.get("PROXY_API_KEY_DS_FLASH", default)
    if model_name.startswith("claude-"):
        return os.environ.get("PROXY_API_KEY_CLAUDE", default)
    return default


def _route_models_to_tier_keys(oe_config) -> None:
    """Walk through oe_config.llm.models + evaluator_models and assign each
    its tier-specific api_key. Idempotent — safe to call after every change.
    """
    for m in list(oe_config.llm.models) + list(oe_config.llm.evaluator_models):
        m.api_key = _model_api_key(m.name, oe_config.llm.api_key)


def _inject_strong_tier(oe_config, strong_name: str, strong_weight: float) -> None:
    """Add the strong-tier model to the ensemble so it's 3-way (40/35/25).

    The yaml can only express primary+secondary via the dataclass; the 3rd
    tier is added here so weight can be tuned from CLI.

    2026-05-16: proxy multi-group → set the strong model's api_key from
    PROXY_API_KEY_GPT (default) since strong is typically gpt-5.5.
    """
    shared = {
        "api_base": oe_config.llm.api_base,
        "api_key": _model_api_key(strong_name, oe_config.llm.api_key),
        "temperature": oe_config.llm.temperature,
        "max_tokens": oe_config.llm.max_tokens,
        "timeout": oe_config.llm.timeout,
        "retries": oe_config.llm.retries,
        "retry_delay": oe_config.llm.retry_delay,
    }
    strong = LLMModelConfig(
        name=strong_name,
        weight=strong_weight,
        **{k: v for k, v in shared.items() if v is not None},
    )
    oe_config.llm.models.append(strong)
    oe_config.llm.evaluator_models.append(strong)
    # have their tier-specific api_key set.
    _route_models_to_tier_keys(oe_config)
    total = sum(m.weight for m in oe_config.llm.models)
    print(f"[preflight] ensemble: "
          f"{[(m.name, f'{m.weight:.2f}', m.api_key[:10]+'…' if m.api_key else '∅') for m in oe_config.llm.models]}  "
          f"Σw={total:.2f}")


# ---------------------------------------------------------------------------
# Seed injection
# ---------------------------------------------------------------------------

def _gather_seed_modules(
    seed_set: str,
    target_ratio: float | None = None,
) -> list[tuple[str, str]]:
    """Return [(label, full_module_code)] for the requested seed set.

    'minimal' returns [] (caller falls back to initial_program.py only).

    When ``target_ratio`` is set, high-comp seeds get pinned to that ratio
    (V11 wrapper enforces it). The V11 24-seed pool is NOT re-pinned (their
    original per-bin ratio assignment is intentional diversity); for
    single-ratio mode the v11 pool is typically dropped via --seed-set=high-only
    or via the filter in _inject_seeds.
    """
    if seed_set == "minimal":
        return []
    from openevolve_based.seeds_high_comp import (
        get_high_comp_seed_modules,
        get_v11_seed_modules,
    )
    seeds: list[tuple[str, str]] = []
    if seed_set in ("v11", "v11+high"):
        seeds.extend(get_v11_seed_modules())
    if seed_set in ("v11+high", "high-only"):
        seeds.extend(get_high_comp_seed_modules(target_ratio=target_ratio))
    return seeds


async def _evaluate_seed(
    label: str,
    code: str,
    seeds_dir: str,
    samples: list[EvalSample],
) -> tuple[str, str, dict]:
    """Write the seed to disk, measure its natural compression ratio, return metrics.

    Seeds are injected to populate MAP-Elites bins with diverse parents —
    they do NOT need real accuracy scoring. acc=0 seeds never reach top-K
    (ranked by acc) and get exposed to the mutator only via the diverse
    slot, which is the intended channel. Any child with positive acc wins
    the seed's cell on next admission. So we skip the cascade entirely
    (saves ~30min on a 28-seed batch) and only compute `comp_ratio` to
    land the seed in the correct feature bin.

    Ratio is the mean of N=min(5, |samples|) sample compressions so noisy
    per-sample ratios don't put the seed in the wrong bin.
    """
    import importlib.util
    import uuid as _uuid

    code_path = os.path.join(seeds_dir, f"{label}.py")
    with open(code_path, "w") as fh:
        fh.write(code)

    uniq = f"oe_seed_{label}_{_uuid.uuid4().hex[:6]}"
    spec = importlib.util.spec_from_file_location(uniq, code_path)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
        compress_fn = mod.compress
    except Exception as e:
        print(f"[seed] {label}: import error {type(e).__name__}: {e}", flush=True)
        return label, code_path, {
            "combined_score": 0.0,
            "accuracy": 0.0,
            "comp_ratio": 1.0,
            "validity": 0.0,
            "compression_bin": 0,
            "filter_status": "import_error",
            "is_seed": 1.0,
        }

    n_probe = min(5, len(samples)) if samples else 0
    ratios: list[float] = []
    for i in range(n_probe):
        try:
            out = compress_fn(samples[i].text)
        except Exception:
            continue
        src_n = max(1, len(samples[i].text.split()))
        out_n = max(1, len(out.split())) if out else 1
        ratios.append(src_n / out_n)

    natural_ratio = (sum(ratios) / len(ratios)) if ratios else 1.0

    return label, code_path, {
        "combined_score": 0.0,
        "accuracy": 0.0,
        "comp_ratio": natural_ratio,
        "validity": 1.0 if ratios else 0.0,
        "compression_bin": _bin_idx(natural_ratio),
        "filter_status": "seed_ratio_only",
        "is_seed": 1.0,
    }


_BIN_EDGES: tuple[float, ...] = (1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75)

# Wide-band defaults (legacy). Overridden by _configure_comp_window() in single-
# ratio mode. Used by _inject_seeds to filter incoming seeds and by feature_stats
# anchoring to fix the MAP-Elites grid.
_COMP_BOUNDS_MIN: float = 1.3
_COMP_BOUNDS_MAX: float = 3.0


def _bin_idx(s_len: float) -> int:
    idx = 0
    for edge in _BIN_EDGES:
        if s_len < edge:
            return idx
        idx += 1
    return idx


def _configure_comp_window(target_ratio: float | None, half_width: float) -> None:
    """Narrow the comp-window machinery for single-ratio runs.

    When ``target_ratio`` is set: COMP_FLOOR/CEILING, _BIN_EDGES, _COMP_BOUNDS_*,
    and fitness_hook.COMP_FLOOR/CEILING are pinned to ``[target - half_width,
    target + half_width]``. ADDITIVE (not multiplicative) so the window has
    uniform width across all tiers — e.g. half_width=0.5 yields:
        target=1.5 → [1.0, 2.0]
        target=4.0 → [3.5, 4.5]
        target=9.0 → [8.5, 9.5]
    The MAP-Elites grid then has 8 bins evenly spaced inside the window.

    When ``target_ratio`` is None: no-op; legacy wide-band [1.3, 3.0]x stays.
    """
    global _BIN_EDGES, _COMP_BOUNDS_MIN, _COMP_BOUNDS_MAX
    if target_ratio is None:
        return
    if half_width <= 0.0:
        raise ValueError(f"--ratio-window must be > 0; got {half_width}")
    floor = max(1.0, target_ratio - half_width)  # never go below 1.0 (no compression)
    ceiling = target_ratio + half_width
    if floor >= ceiling:
        raise ValueError(f"resolved window collapses: [{floor}, {ceiling}] at "
                         f"target={target_ratio} half_width={half_width}")
    # 8 bins → 7 internal edges evenly spaced between floor and ceiling
    n_edges = 7
    step = (ceiling - floor) / (n_edges + 1)
    _BIN_EDGES = tuple(floor + step * (k + 1) for k in range(n_edges))
    _COMP_BOUNDS_MIN = floor
    _COMP_BOUNDS_MAX = ceiling
    # Push to fitness_hook
    from openevolve_based import fitness_hook as _fh
    _fh.COMP_FLOOR = floor
    _fh.COMP_CEILING = ceiling
    print(f"[preflight] single-ratio mode: target={target_ratio:.2f}x  "
          f"window=±{half_width:.2f}  → COMP=[{floor:.3f}, {ceiling:.3f}]x  "
          f"bin_edges={tuple(round(e, 3) for e in _BIN_EDGES)}", flush=True)


def _patch_system_message_for_target(
    oe_config, target_ratio: float, half_width: float, save_dir: str,
) -> None:
    """Single-ratio mode: rewrite system_message.txt so the mutator LLM aims
    for ``target_ratio`` instead of the wide-band [1.3, 3.0]x default.

    The static prompt was written for wide-band exploration ("8 bins across
    [1,3]x", "aim for a higher/lower band"). In single-ratio mode that text
    steers the LLM to spread compression — children drift off target and get
    rejected at the S1 ratio gate. We materialise a patched copy into a
    per-run template dir and repoint oe_config at it.
    """
    tdir = oe_config.prompt.template_dir
    if not tdir:
        print("[preflight] WARN: no prompt template_dir — system prompt not patched")
        return
    src = os.path.join(tdir, "system_message.txt")
    if not os.path.isfile(src):
        print(f"[preflight] WARN: {src} missing — system prompt not patched")
        return
    with open(src, encoding="utf-8") as fh:
        text = fh.read()

    floor = max(1.0, target_ratio - half_width)
    ceiling = target_ratio + half_width
    aim_lo = max(1.0, target_ratio - half_width / 2)
    aim_hi = target_ratio + half_width / 2

    old_contract = (
        "- The compression ratio `len(text.split()) / len(compress(text).split())` must\n"
        "  stay in the range 1.3x – 3.0x. Below 1.3x is rejected (no-compression cheat\n"
        "  closed). Above 3.0x is rejected (over-compression destroys QA accuracy on\n"
        "  multi-fact comprehension questions)."
    )
    new_contract = (
        f"- SINGLE-RATIO RUN. Your `compress` MUST hit a compression ratio very close\n"
        f"  to {target_ratio:g}x, measured as len(text.split())/len(compress(text).split()).\n"
        f"  Hard-accepted range: [{floor:g}, {ceiling:g}]x — outside this the candidate is\n"
        f"  rejected (combined_score=0). Aim for {target_ratio:g}x exactly (ideally within\n"
        f"  [{aim_lo:g}, {aim_hi:g}]x). Do NOT target any other ratio: every candidate in\n"
        f"  this run is pinned to the SAME {target_ratio:g}x and competes ONLY on QA accuracy."
    )

    old_diversity = (
        "- Compression DIVERSITY is handled by the MAP-Elites archive: the grid has 8\n"
        "  bins across [1, 3]x, and each (code-length × comp) cell stores the single\n"
        "  best-accuracy candidate in that regime. Your candidates compete against the\n"
        "  existing inhabitants of their own bin, so:\n"
        "    * At a given compression level, you only beat the grid by raising\n"
        "      accuracy. Compression gains move you to a different cell.\n"
        "    * Empty bins are easy wins: any valid candidate landing in an empty cell\n"
        "      is admitted regardless of accuracy (as long as it clears both floors)."
    )
    new_diversity = (
        f"- This is a SINGLE-RATIO run: ALL candidates target {target_ratio:g}x. The\n"
        f"  MAP-Elites archive varies only by code-complexity, NOT by compression\n"
        f"  ratio. You do NOT win by changing the ratio — moving off {target_ratio:g}x\n"
        f"  just gets the candidate rejected. You win by raising QA accuracy while\n"
        f"  holding {target_ratio:g}x compression."
    )

    patched = text
    for old, new, label in (
        (old_contract, new_contract, "ratio-contract"),
        (old_diversity, new_diversity, "diversity-paragraph"),
    ):
        if old in patched:
            patched = patched.replace(old, new, 1)
            print(f"[preflight] system prompt: patched {label} for target={target_ratio:g}x")
        else:
            print(f"[preflight] WARN: system prompt {label} block not found — "
                  f"static text may have drifted; LLM may not see the target ratio")

    runtime_dir = os.path.join(save_dir, "prompt_runtime")
    os.makedirs(runtime_dir, exist_ok=True)
    dst = os.path.join(runtime_dir, "system_message.txt")
    with open(dst, "w", encoding="utf-8") as fh:
        fh.write(patched)
    oe_config.prompt.template_dir = runtime_dir
    print(f"[preflight] system prompt → {dst}")


async def _inject_seeds(
    controller: OpenEvolve,
    seeds: list[tuple[str, str]],
    samples: list[EvalSample],
    save_dir: str,
) -> None:
    """Measure each seed's natural ratio and add as a gen-0 Program.

    Seeds are distributed round-robin across islands so every island sees at
    least one bootstrap parent from every compression regime. Eval is
    ratio-only (no cascade / no LLM), so all 28 finish in seconds.
    """
    from openevolve.database import Program
    import uuid as _uuid

    seeds_dir = os.path.join(save_dir, "seeds")
    os.makedirs(seeds_dir, exist_ok=True)

    print(f"[preflight] measuring ratios for {len(seeds)} seeds...", flush=True)
    results = await asyncio.gather(
        *[_evaluate_seed(label, code, seeds_dir, samples) for label, code in seeds]
    )

    # Filter to the active comp window. In legacy wide-band mode this is
    # [1.3, 3.0]x. In --target-ratio mode it is the narrowed window set by
    # _configure_comp_window(), so v11 seeds at the wrong ratio drop out
    # automatically.
    seed_min, seed_max = _COMP_BOUNDS_MIN, _COMP_BOUNDS_MAX
    before = len(results)
    results = [
        (label, path, m) for (label, path, m) in results
        if seed_min <= float(m.get("comp_ratio", 0.0)) <= seed_max
    ]
    if before != len(results):
        print(f"[preflight] seed filter [{seed_min:.3f}, {seed_max:.3f}]x: "
              f"{before} → {len(results)}", flush=True)
    if not results:
        raise RuntimeError(
            "All seeds filtered out by comp-ratio range. In single-ratio mode, "
            "widen --ratio-window or use --seed-set=high-only (which has seeds "
            "pinned to --target-ratio)."
        )

    code_by_label = {label: code for label, code in seeds}
    num_islands = len(controller.database.islands)
    for i, (label, code_path, metrics) in enumerate(results):
        prog = Program(
            id=str(_uuid.uuid4()),
            code=code_by_label[label],
            language="python",
            generation=0,
            iteration_found=0,
            metrics=metrics,
            metadata={"seed_label": label, "source": "seed_injection"},
        )
        controller.database.add(
            prog, iteration=0, target_island=i % num_islands
        )
        bin_name = _BIN_NAMES[_bin_idx(metrics.get("comp_ratio", 0.0))]
        print(f"  [seed {i+1:02d}/{len(results)}] "
              f"{label:34s}  "
              f"s_len={metrics.get('comp_ratio', 0):.2f}x  "
              f"bin={bin_name}  island={i % num_islands}", flush=True)

    bin_counts = {i: 0 for i in range(8)}
    for _, _, m in results:
        bin_counts[_bin_idx(m.get("comp_ratio", 0.0))] += 1
    summary = "  ".join(f"b{i}={bin_counts[i]}" for i in range(8))
    print(f"[preflight] seed-bin coverage: {summary}", flush=True)


_BIN_NAMES = ("b0", "b1", "b2", "b3", "b4", "b5", "b6", "b7")


# ---------------------------------------------------------------------------
# Top-20 archive export
# ---------------------------------------------------------------------------

def _export_top20(
    controller: "OpenEvolve",
    save_dir: str,
    max_out: int = 20,
    rank_by: str = "combined",
    out_subdir: str | None = None,
) -> None:
    """Dump top-20 archive inhabitants to {save_dir}/<subdir>/ for post-eval.

    Selection: coverage-first — take top 3 by the chosen ranker per occupied
    comp_bin, then if we still have >max_out candidates, truncate by
    ranker score while keeping at least 1 per occupied bin if possible.
    If <max_out, fill with next-best ranker score from the remaining pool.

    Args:
      rank_by: which metric to rank programs by. Three choices:
        - "combined"  → combined_score (fitness, ≈ min(D, R) + tie-breaks)
        - "direct"    → direct_argmax_correct (Direct path accuracy alone)
        - "recon"     → reconstruct_argmax_correct (Recon path accuracy alone)
        Direct/Recon rankings reveal Pareto endpoints — compressors that
        win on ONE path but may sacrifice the other. Useful for
        analyzing mechanism specialization.
      out_subdir: subdirectory name under save_dir. Defaults based on
        rank_by ("top20", "top20_by_direct", "top20_by_recon").
    """
    import json as _json
    from pathlib import Path as _Path

    _RANKER_KEYS = {
        "combined": "combined_score",
        "direct":   "direct_argmax_correct",
        "recon":    "reconstruct_argmax_correct",
    }
    if rank_by not in _RANKER_KEYS:
        raise ValueError(f"rank_by must be one of {list(_RANKER_KEYS)}, got {rank_by!r}")
    metric_key = _RANKER_KEYS[rank_by]
    if out_subdir is None:
        out_subdir = {"combined": "top20", "direct": "top20_by_direct",
                      "recon": "top20_by_recon"}[rank_by]

    db = controller.database
    programs = [p for p in db.programs.values() if getattr(p, "code", "")]
    # Defensive: drop programs whose comp_ratio is outside the active comp
    # window. The evaluator stage1 filter normally prevents these from entering
    # the archive, but a stale checkpoint resumed under a narrowed --target-ratio
    # window can carry old out-of-band programs whose D/R metrics would
    # otherwise pollute the by_direct / by_recon dumps.
    from openevolve_based import fitness_hook as _fh
    _lo, _hi = _fh.COMP_FLOOR, _fh.COMP_CEILING
    programs = [
        p for p in programs
        if _lo <= float(p.metrics.get("comp_ratio", 0.0) or 0.0) <= _hi
    ]
    # cascade stages. filtered_s2 / filtered_s3 programs return partial
    # metrics (5-15 samples) that can statistically look better than ok
    # programs (30 samples) and pollute the ranking.
    #
    # Original I3 used `filter_status == "ok"` but OpenEvolve's
    # process_parallel strips non-numeric metric fields before storing
    # programs in the database (see openevolve/process_parallel.py — the
    # `if isinstance(value, (int, float))` filter). filter_status is a
    # string, so it disappears. Use `validity` instead: 1.0 == ok,
    # 0.5 == filtered_s2/s3, 0.0 == filtered_s1 / error.
    _eligible = [
        p for p in programs
        if float(p.metrics.get("validity", 0.0) or 0.0) >= 1.0
    ]
    if not _eligible:
        print(f"(top-20 export [{rank_by}]: no validity=1.0 programs; "
              f"falling back to ALL {len(programs)} programs)")
    else:
        _n_filtered = len(programs) - len(_eligible)
        if _n_filtered > 0:
            print(f"(top-20 export [{rank_by}]: filtered out {_n_filtered} "
                  f"partial-evaluation programs; ranking from {len(_eligible)} ok)")
        programs = _eligible
    if not programs:
        print(f"(top-20 export [{rank_by}]: no programs in database)")
        return

    def _score(p):
        return float(p.metrics.get(metric_key, 0.0) or 0.0)

    # Stable secondary key: program id (string). Used as tie-breaker so that
    # two programs with identical _score() always order the same way across
    # repeated calls / re-imports (db.programs.values() iteration order can
    # vary depending on how the archive was built / resumed).
    def _sort_key(p):
        return (-_score(p), str(getattr(p, "id", "")))

    def _bin(p):
        v = p.metrics.get("compression_bin")
        if v is not None:
            try:
                return int(v)
            except (TypeError, ValueError):
                pass
        return _bin_idx(float(p.metrics.get("comp_ratio", 0.0) or 0.0))

    # Group by bin, sort each group by combined_score desc.
    by_bin: dict[int, list] = {}
    for p in programs:
        by_bin.setdefault(_bin(p), []).append(p)
    for b in by_bin:
        by_bin[b].sort(key=_sort_key)

    # Step 1: top-3 per bin
    coverage_pool = []
    for b in sorted(by_bin):
        coverage_pool.extend(by_bin[b][:3])

    # Step 2: trim/fill to max_out
    coverage_ids = {p.id for p in coverage_pool}
    if len(coverage_pool) > max_out:
        # Ensure at least one from each occupied bin, then fill by score.
        per_bin_anchor = []
        seen_bins = set()
        for b in sorted(by_bin):
            anchor = by_bin[b][0]
            per_bin_anchor.append(anchor)
            seen_bins.add(b)
        # Rest of coverage_pool sorted by score, skipping anchors.
        rest = sorted(
            [p for p in coverage_pool if p.id not in {a.id for a in per_bin_anchor}],
            key=_sort_key,
        )
        final = per_bin_anchor + rest[: max(0, max_out - len(per_bin_anchor))]
    else:
        # Fill with next-best from programs not yet selected.
        remaining = sorted(
            [p for p in programs if p.id not in coverage_ids],
            key=_sort_key,
        )
        final = coverage_pool + remaining[: max(0, max_out - len(coverage_pool))]

    # Sort final by (bin asc, score desc, id asc) for reader-friendly + deterministic.
    final = sorted(final, key=lambda p: (_bin(p), -_score(p), str(getattr(p, "id", ""))))[:max_out]

    out_root = _Path(save_dir) / out_subdir
    (out_root / "programs").mkdir(parents=True, exist_ok=True)

    index_lines: list[str] = []
    summary_rows: list[str] = []
    for rank, p in enumerate(final, start=1):
        m = p.metrics
        b = _bin(p)
        short = p.id[:8]
        fname = f"rank_{rank:02d}_bin{b}_id{short}.py"
        code_path = out_root / "programs" / fname
        code_path.write_text(p.code)
        # Always surface BOTH path metrics in the entry so the saved index
        # is informative regardless of which ranker selected it.
        d_argmax = float(m.get("direct_argmax_correct", 0.0) or 0.0)
        r_argmax = float(m.get("reconstruct_argmax_correct", 0.0) or 0.0)
        entry = {
            "rank": rank,
            "id": p.id,
            "generation": int(getattr(p, "generation", 0)),
            "island": p.metadata.get("island") if isinstance(p.metadata, dict) else None,
            "seed_label": p.metadata.get("seed_label") if isinstance(p.metadata, dict) else None,
            "comp_bin": b,
            "comp_ratio": float(m.get("comp_ratio", 0.0) or 0.0),
            "combined_score": float(m.get("combined_score", 0.0) or 0.0),
            "direct_argmax_correct": d_argmax,
            "reconstruct_argmax_correct": r_argmax,
            "direct_qa_acc": float(m.get("direct_qa_acc", 0.0) or 0.0),
            "reconstruct_qa_acc": float(m.get("reconstruct_qa_acc", 0.0) or 0.0),
            "min_argmax": min(d_argmax, r_argmax),
            "gap_argmax": abs(d_argmax - r_argmax),
            "ranked_by": rank_by,                       # which metric drove ranking
            "rank_score": _score(p),                    # value of that metric on this program
            "accuracy": float(m.get("accuracy", 0.0) or 0.0),
            "bertscore_f1": float(m.get("bertscore_f1", 0.0) or 0.0),
            "event_retention": float(m.get("event_retention", 0.0) or 0.0),
            "hallucination_score": float(m.get("hallucination_score", 0.0) or 0.0),
            "validity": float(m.get("validity", 0.0) or 0.0),
            "filter_status": m.get("filter_status"),
            "code_path": str(code_path.relative_to(_Path(save_dir))),
        }
        index_lines.append(_json.dumps(entry, ensure_ascii=False))
        summary_rows.append(
            f"| {rank:>2d} | b{b} | {entry['comp_ratio']:.2f}x | "
            f"{entry['rank_score']:.4f} | {d_argmax:.3f} | {r_argmax:.3f} | "
            f"{entry['gap_argmax']:.3f} | gen={entry['generation']} | {fname} |"
        )

    (out_root / "index.jsonl").write_text("\n".join(index_lines) + "\n")

    summary_md = [
        f"# Top-{max_out} archive export — ranked by {rank_by} ({metric_key})",
        "",
        f"Source run: `{save_dir}`  —  {len(final)} candidates across "
        f"{len({_bin(p) for p in final})} comp bins",
        "",
        f"| rank | bin | comp_ratio | {rank_by} | Direct | Recon | |gap| | meta | file |",
        "|-----:|:---:|-----------:|---------:|-------:|------:|-----:|:-----|:-----|",
    ]
    summary_md.extend(summary_rows)
    (out_root / "summary.md").write_text("\n".join(summary_md) + "\n")

    print(f"\n== Top-{max_out} export [{rank_by}] ==  {out_root}")
    print(f"  wrote index.jsonl ({len(final)} entries) + programs/*.py + summary.md")


def _export_topK_val_aware(
    controller: "OpenEvolve", save_dir: str, max_out: int = 20,
) -> None:
    """v4 export: rank by VAL_WATCHER scores (not train) when available.

    Reads {save_dir}/val_progress.jsonl written by val_watcher_loop. Builds
    a per-program `val_min_qa_acc` score from the most recent watcher snapshot,
    falls back to train combined_score for programs the watcher didn't sample.
    Writes to {save_dir}/top20_val/ with a small README note about the
    selection method so downstream test_eval knows which is which.
    """
    import json as _json
    from pathlib import Path as _Path

    progress_path = os.path.join(save_dir, "val_progress.jsonl")
    if not os.path.exists(progress_path):
        print(f"[top20-val] no val_progress.jsonl at {progress_path}; skipping val-aware export")
        return

    # Aggregate: for each program_id, keep the LATEST (highest-iter) val entry
    latest_val: dict[str, dict] = {}
    with open(progress_path) as f:
        for line in f:
            try:
                entry = _json.loads(line)
            except _json.JSONDecodeError:
                continue
            for pp in entry.get("per_program") or []:
                pid = pp.get("program_id")
                if not pid:
                    continue
                if pid not in latest_val or entry.get("iteration", 0) >= latest_val[pid].get("_iter", 0):
                    latest_val[pid] = {**pp, "_iter": entry.get("iteration", 0)}

    if not latest_val:
        print("[top20-val] val_progress.jsonl has no per_program entries; skipping")
        return

    print(f"[top20-val] loaded val metrics for {len(latest_val)} distinct programs")

    db = controller.database
    programs = [p for p in db.programs.values() if getattr(p, "code", "")]
    if not programs:
        return

    def _val_score(p) -> float:
        """val_min_qa_acc if watcher saw this program; else fall back to train
        combined_score × 0.95 penalty (discourages picking unseen candidates)."""
        vm = latest_val.get(p.id)
        if vm and vm.get("min_qa_acc") is not None:
            return float(vm["min_qa_acc"])
        return float(p.metrics.get("combined_score", 0.0) or 0.0) * 0.95

    def _bin(p):
        v = p.metrics.get("compression_bin")
        if v is not None:
            try:
                return int(v)
            except (TypeError, ValueError):
                pass
        return _bin_idx(float(p.metrics.get("comp_ratio", 0.0) or 0.0))

    # Top-1 per bin, then fill by score.
    by_bin: dict[int, list] = {}
    for p in programs:
        by_bin.setdefault(_bin(p), []).append(p)
    for b in by_bin:
        by_bin[b].sort(key=_val_score, reverse=True)
    coverage_pool = [by_bin[b][0] for b in sorted(by_bin)]
    coverage_ids = {p.id for p in coverage_pool}
    rest = sorted(
        [p for p in programs if p.id not in coverage_ids], key=_val_score, reverse=True,
    )
    final = coverage_pool + rest[: max(0, max_out - len(coverage_pool))]
    final = sorted(final, key=lambda p: (_bin(p), -_val_score(p)))[:max_out]

    out_root = _Path(save_dir) / "top20_val"
    (out_root / "programs").mkdir(parents=True, exist_ok=True)

    index_lines, summary_rows = [], []
    for rank, p in enumerate(final, start=1):
        m = p.metrics
        b = _bin(p)
        short = p.id[:8]
        fname = f"rank_{rank:02d}_bin{b}_id{short}.py"
        code_path = out_root / "programs" / fname
        code_path.write_text(p.code)
        vm = latest_val.get(p.id, {})
        val_seen = bool(vm)
        entry = {
            "rank": rank,
            "id": p.id,
            "generation": int(getattr(p, "generation", 0)),
            "seed_label": p.metadata.get("seed_label") if isinstance(p.metadata, dict) else None,
            "comp_bin": b,
            "train_comp": float(m.get("comp_ratio", 0.0) or 0.0),
            "train_combined": float(m.get("combined_score", 0.0) or 0.0),
            "val_seen_by_watcher": val_seen,
            "val_direct_qa_acc": float(vm.get("direct_qa_acc", 0.0)) if val_seen else None,
            "val_reconstruct_qa_acc": float(vm.get("reconstruct_qa_acc", 0.0)) if val_seen else None,
            "val_min_qa_acc": float(vm.get("min_qa_acc", 0.0)) if val_seen else None,
            "val_comp_ratio": float(vm.get("comp_ratio", 0.0)) if val_seen else None,
            "val_watcher_iter": vm.get("_iter") if val_seen else None,
            "selection_score": _val_score(p),
            "code_path": str(code_path.relative_to(_Path(save_dir))),
        }
        index_lines.append(_json.dumps(entry, ensure_ascii=False))
        sv = f"{entry['val_min_qa_acc']:.3f}" if val_seen else "—"
        summary_rows.append(
            f"| {rank:>2d} | b{b} | {entry['train_comp']:.2f}x | "
            f"{entry['train_combined']:.4f} | {sv} | "
            f"{'✓' if val_seen else '✗'} | gen={entry['generation']} | {fname} |"
        )

    (out_root / "index.jsonl").write_text("\n".join(index_lines) + "\n")
    (out_root / "summary.md").write_text(
        "# Top-20 archive export (VAL-aware selection)\n\n"
        f"Source run: `{save_dir}` — selection by val_min_qa_acc where available, "
        "falls back to 0.95 × train combined_score for unsampled candidates.\n\n"
        "| rank | bin | train_comp | train_comb | val_min | watched | meta | file |\n"
        "|-----:|:---:|-----------:|-----------:|--------:|:-------:|:-----|:-----|\n"
        + "\n".join(summary_rows) + "\n"
    )
    print(f"\n== Top-20 export (VAL-aware) ==  {out_root}")
    print(f"  wrote index.jsonl ({len(final)}) + programs/*.py + summary.md")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def _async_main(args: argparse.Namespace) -> None:
    # --- 0a. QWEN25_BACKEND × parallel_evaluations safety check ---
    # parallel_evaluations > 1 means N worker subprocesses each `import
    # local_qwen25_1m`. With backend=local (in-process llama.cpp), each
    # worker loads its own 4.4GB GGUF copy → OOM on most hardware (e.g.
    # M4 Air 32GB chokes at 3 × 4.4GB + KV caches). Refuse early with a
    # clear message rather than letting Colab/SIGKILL/swap hit.
    _qb = os.environ.get("QWEN25_BACKEND", "").lower().strip()
    if _qb == "" and os.environ.get("QWEN25_FORCE_LOCAL", "0") == "1":
        _qb = "local"
    if _qb == "local":
        try:
            import yaml as _yaml  # type: ignore
            with open(args.config) as _f:
                _cfg_raw = _yaml.safe_load(_f) or {}
            _pe = int((_cfg_raw.get("evaluator", {}) or {}).get("parallel_evaluations", 1))
        except Exception:
            _pe = 1
        if _pe > 1:
            raise RuntimeError(
                f"QWEN25_BACKEND=local with parallel_evaluations={_pe} will OOM: "
                f"each of {_pe} worker subprocesses loads its own GGUF copy. "
                f"Fix: set parallel_evaluations=1 in {args.config}, OR switch to "
                f"QWEN25_BACKEND=hybrid|remote with a shared llama.cpp server "
                f"(see scripts/start_local_qwen25_server.sh)."
            )

    # --- 0b. configure comp-ratio window (single-ratio mode pre-arrange) ---
    # Done first so all downstream uses of _BIN_EDGES / _COMP_BOUNDS_* /
    # fitness_hook.COMP_FLOOR/CEILING see the narrowed window. No-op when
    # --target-ratio is not set.
    _configure_comp_window(args.target_ratio, args.ratio_window)

    # --- 1. samples ---
    from run_experiment_mb import load_samples
    _exclude = list(getattr(args, "exclude_source", []) or [])
    samples = load_samples(
        args.csv, max_samples=args.max_samples, seed=args.seed,
        exclude_sources=_exclude if _exclude else None,
    )
    if _exclude:
        print(f"[preflight] excluded sources: {_exclude}")
    print(f"[preflight] loaded {len(samples)} samples from {args.csv}")

    # --- 1a. Merge train_v2 + mixed_v3 QA entries (dual-path dataset build) ---
    if getattr(args, "merge_train_mixed", True):
        _train_path = "datasets/pilot_train_v2.csv"
        if os.path.exists(_train_path) and os.path.abspath(args.csv) != os.path.abspath(_train_path):
            try:
                extra = load_samples(_train_path, max_samples=10_000, seed=args.seed)
                existing_ids = {s.sample_id for s in samples}
                new = [s for s in extra if s.sample_id not in existing_ids]
                samples = samples + new
                print(f"[preflight] merged {len(new)} new samples from {_train_path} "
                      f"(total now {len(samples)})")
            except Exception as e:
                print(f"[preflight] merge_train_mixed skipped: {e}")

    # --- 1b. QA-only filter (dual-path requires QA samples only) ---
    if getattr(args, "qa_only", True):
        before = len(samples)
        samples = [s for s in samples if s.task == "qa"]
        print(f"[preflight] qa-only filter: {before} → {len(samples)} samples")

    # --- 1c. Cap to max_samples AFTER merge+filter, for reproducibility ---
    if len(samples) > args.max_samples:
        import random as _rnd
        _rnd.Random(args.seed).shuffle(samples)
        samples = samples[: args.max_samples]
        print(f"[preflight] capped to max_samples={args.max_samples}")

    # D_ultralong contexts can be 200K+ chars; spaCy single-threaded takes 20-30s
    # per doc. With --max-context-chars 40000 we keep the first 40K (where the
    # receiver typically focuses anyway) and cut preflight from ~10 min to ~1 min.
    if getattr(args, "max_context_chars", 0) > 0:
        from dataclasses import replace as _dc_replace
        n_truncated = 0
        new_samples = []
        for s in samples:
            if len(s.text) > args.max_context_chars:
                new_samples.append(_dc_replace(s, text=s.text[:args.max_context_chars]))
                n_truncated += 1
            else:
                new_samples.append(s)
        samples = new_samples
        print(f"[preflight] truncated {n_truncated}/{len(samples)} samples "
              f"to ≤{args.max_context_chars} chars")

    # --- 2. proxy backend registration ---
    rexp._init_clients()
    register_llm_backend(rexp.routing_backend, logprob_fn=rexp.routing_logprob_backend)
    print(f"[preflight] proxy backend registered  "
          f"proxy_map={list(rexp.PROXY_MODEL_MAP.keys())}")

    # --- 3. Config + CascadeConfig ---
    # Mirror run_experiment_mb.py:943-963 so receivers + judge + comprehension
    # tiers actually hit the proxy. Without use_real_llm=True the cascade
    # calls the mock backend and every candidate scores on fake receiver text.
    _receiver_list = list(rexp.RECEIVER_REGISTRY.keys())
    _receiver_weights = [1.0 / len(_receiver_list)] * len(_receiver_list)
    config = Config(
        use_real_llm=True,
        use_real_mutator=False,  # openevolve owns mutation; we only eval here
        proxy_model=_receiver_list[0],
        comprehension_model=(
            _receiver_list[1] if len(_receiver_list) > 1 else _receiver_list[0]
        ),
        judge_model="judge",
        enable_multi_receiver=True,
        receiver_models=_receiver_list,
        receiver_weights=_receiver_weights,
        multi_receiver_aggregation="mean",
        multi_receiver_shared_decoder=True,
        enable_logprob_scoring=False,
        enable_event_scoring=True,
        enable_llm_judge=False,
        enable_composite=False,
        enable_dual_comprehension=False,
        enable_bertscore=True,
        enable_entity_halluc=True,
        enable_dual_path=getattr(args, "enable_dual_path", True),
        reconstruct_temperature=0.0,
        task_configs={
            "summary": TaskConfig(
                enable_llm_judge=False,
                min_reliable_anchor=0.25,
                min_full_correct=0.20,
                cascade_acc_threshold=0.20,
            ),
        },
    )
    # stage1 ratio range matches the active comp window (legacy [1.3, 3.0] in
    # wide-band mode; narrowed window in --target-ratio mode). Anything outside
    # is rejected before stage2. _COMP_BOUNDS_* were set by _configure_comp_window
    # at the top of _async_main.
    cascade_cfg = CascadeConfig(
        stage1_min_ratio=_COMP_BOUNDS_MIN,
        stage1_max_ratio=_COMP_BOUNDS_MAX,
    )

    # --- 4. spaCy warm-up (one-time) ---
    import time as _time
    _t0 = _time.time()
    n_parsed = precompute(
        (s.text for s in samples),
        n_process=max(1, getattr(args, "spacy_n_process", 4)),
    )
    print(f"[preflight] spaCy cache warmed: {n_parsed} docs in {_time.time()-_t0:.1f}s "
          f"(n_process={getattr(args, 'spacy_n_process', 4)})")

    # --- 4b. dual-path baseline preflight (sets fitness floors + dynamic cascade thresholds) ---
    # subsequent candidates use baseline-relative dynamic thresholds. Previously
    # the anchor ran with static stage2_base_acc_threshold=0.5, which caused
    # filtered_s3 on Judge-based scoring (where typical baseline acc ≈ 0.3).
    d_floor, r_floor = 0.0, 0.0
    if getattr(args, "enable_dual_path", True) and not getattr(args, "skip_baseline", False):
        from openevolve_based.fitness_hook import set_dual_path_floors
        #   cascade thresholds (baseline_avg(samples) / target_ratio).
        #   normalized_acc), F1 retained as per_sample_f1_baseline for analysis.
        (direct_b, recon_b, _direct_argmax_b, _recon_argmax_b,
         per_sample_baseline,
         per_sample_f1_baseline) = await _get_or_measure_baselines(
            samples, _receiver_list, config, reconstruct_temperature=0.0,
        )
        # Persist the F1 dict alongside the run output for downstream analysis
        # notebooks (cache file under _baseline_cache/ also has it, but a copy
        # under save_dir is more discoverable).
        try:
            import json as _json
            os.makedirs(args.save_dir, exist_ok=True)
            _f1_dump = os.path.join(args.save_dir, "per_sample_f1_baseline.json")
            with open(_f1_dump, "w") as _f:
                _json.dump(per_sample_f1_baseline, _f, indent=2)
            print(f"[preflight] per-sample F1 baseline copied → {_f1_dump}")
        except Exception as _e:
            print(f"[preflight] could not write per_sample_f1_baseline.json: {_e}")
        d_floor = float(args.direct_floor_pct) * direct_b
        r_floor = float(args.reconstruct_floor_pct) * recon_b
        set_dual_path_floors(d_floor, r_floor)
        # also write into Config so subprocess evaluators see the values via pickle
        config.direct_qa_floor = d_floor
        config.reconstruct_qa_floor = r_floor
        print(f"[preflight] dual-path floors set: direct={d_floor:.4f} "
              f"({args.direct_floor_pct:.2f}×{direct_b:.4f})  "
              f"reconstruct={r_floor:.4f} "
              f"({args.reconstruct_floor_pct:.2f}×{recon_b:.4f})")

        # Populate cascade_cfg with per-sample baseline + target_ratio so
        # cascade_evaluate_async can compute dynamic per-stage thresholds.
        # Only enabled when --target-ratio is set (otherwise threshold falls
        # back to the legacy static stage2_base_acc_threshold via dynamic_threshold()
        # returning None).
        if args.target_ratio is not None:
            cascade_cfg.baseline_per_sample = per_sample_baseline
            cascade_cfg.target_ratio = float(args.target_ratio)
            # Quick global sanity print so the user can see roughly where the
            # dynamic threshold will land for a stage that draws all samples.
            if per_sample_baseline:
                _global_avg = sum(per_sample_baseline.values()) / len(per_sample_baseline)
                _global_thr = _global_avg / max(args.target_ratio, 1.0)
                print(f"[preflight] dynamic cascade thresholds enabled: "
                      f"baseline_avg(all)={_global_avg:.4f}  "
                      f"target_ratio={args.target_ratio:.2f}x  "
                      f"→ global S3/S4 threshold ≈ {_global_thr:.4f}  "
                      f"(S2 ≈ {_global_thr*cascade_cfg.stage2_threshold_multiplier:.4f}, "
                      f"× {cascade_cfg.stage2_threshold_multiplier} multiplier)")
        else:
            print("[preflight] --target-ratio not set: cascade keeps "
                  "static stage2_base_acc_threshold (legacy mode)")

        # gap > max(--gap-ceiling-floor, --gap-ceiling-mult × baseline_argmax_gap).
        if args.gap_ceiling_mult > 0.0:
            from openevolve_based.fitness_hook import set_gap_ceiling
            baseline_argmax_gap = abs(_direct_argmax_b - _recon_argmax_b)
            gap_ceil = max(args.gap_ceiling_floor,
                           args.gap_ceiling_mult * baseline_argmax_gap)
            set_gap_ceiling(gap_ceil)
            print(f"[preflight] gap ceiling set: |D-R| ≤ {gap_ceil:.4f}  "
                  f"(max of floor={args.gap_ceiling_floor:.2f} and "
                  f"{args.gap_ceiling_mult:.1f}×baseline_gap"
                  f"={args.gap_ceiling_mult*baseline_argmax_gap:.4f})")
    else:
        if getattr(args, "skip_baseline", False):
            print("[preflight] --skip-baseline: dual-path floors stay at 0 "
                  "(no candidates rejected via floor); cascade keeps static thresholds")

    # --- 5. seed anchor (runs AFTER baseline so it benefits from dynamic threshold) ---
    seed_compress = _compile_seed(args.initial_program)
    if args.skip_anchor:
        anchor_acc, anchor_comp = None, None
        print("[preflight] --skip-anchor: fitness will use placeholder scoring")
    else:
        anchor_acc, anchor_comp = await _anchor_seed(
            samples, config, cascade_cfg, seed_compress
        )

    overrides = make_bank_overrides(anchor_acc, anchor_comp)

    # --- 6. write runtime state pickle (evaluator.py reads this) ---
    # file). Two pilots running in parallel clobbered each other's state — the
    # 2.5x run's cascade_cfg overwrote the 1.5x run's, so 1.5x children were
    # gated against the 2.5x S1 floor ("1.5x too low"). save_dir is unique per
    # run, and OE_RUNTIME_STATE is per-process so each pilot's workers inherit
    # the right path.
    os.makedirs(args.save_dir, exist_ok=True)
    state_path = os.path.join(os.path.abspath(args.save_dir), "_runtime_state.pkl")
    os.environ["OE_RUNTIME_STATE"] = state_path
    _write_runtime_state(
        state_path, samples, config, cascade_cfg, overrides,
        dual_path_floors=(d_floor, r_floor),
    )

    # --- 7. load openevolve config + inject strong tier ---
    # openevolve resolves ${BLTCY_API_KEY} at yaml load time; mirror whatever
    # rexp.PROXY_API_KEY resolved to so both clients use the same credential.
    if "BLTCY_API_KEY" not in os.environ:
        os.environ["BLTCY_API_KEY"] = rexp.PROXY_API_KEY
    oe_config = load_openevolve_config(args.config)

    if oe_config.prompt.template_dir:
        print(f"[preflight] prompt template_dir = {oe_config.prompt.template_dir}  "
              f"exists={os.path.isdir(oe_config.prompt.template_dir)}")
    # Single-ratio mode: rewrite the system prompt so the mutator LLM aims for
    # the actual --target-ratio instead of the wide-band [1.3, 3.0]x default.
    if args.target_ratio is not None:
        os.makedirs(args.save_dir, exist_ok=True)
        _patch_system_message_for_target(
            oe_config, args.target_ratio, args.ratio_window, args.save_dir)
    oe_config.max_iterations = args.iterations
    _inject_strong_tier(oe_config, args.strong_model, args.strong_weight)

    # --- 8. instantiate and run ---
    os.makedirs(args.save_dir, exist_ok=True)
    controller = OpenEvolve(
        initial_program_path=args.initial_program,
        evaluation_file=args.evaluator,
        config=oe_config,
        output_dir=args.save_dir,
    )
    # Plan A: anchor the comp_ratio minmax stats so the 8 MAP-Elites bins stay
    # fixed for the entire run. Without this, openevolve rescales on every new
    # observation and early candidates jump bins as min/max expand.
    # Wide-band default: [1.0, 3.0]. Single-ratio mode: narrowed window from
    # _configure_comp_window (set above before this point in main()).
    fs_min = _COMP_BOUNDS_MIN if args.target_ratio is not None else 1.0
    fs_max = _COMP_BOUNDS_MAX if args.target_ratio is not None else 3.0
    controller.database.feature_stats["comp_ratio"] = {
        "min": fs_min,
        "max": fs_max,
        "values": [fs_min, fs_max],
    }
    print(f"[preflight] anchored feature_stats[comp_ratio] = [{fs_min:.3f}, {fs_max:.3f}]")

    # --- 8b. seed injection ---
    if getattr(args, "skip_seed_injection", False) or args.resume:
        print("[preflight] skipping seed injection "
              f"(resume={bool(args.resume)}, skip={getattr(args, 'skip_seed_injection', False)})",
              flush=True)
    else:
        seed_modules = _gather_seed_modules(args.seed_set, target_ratio=args.target_ratio)
        if seed_modules:
            await _inject_seeds(
                controller=controller,
                seeds=seed_modules,
                samples=samples,
                save_dir=args.save_dir,
            )
        else:
            print("[preflight] --seed-set=minimal: using only initial_program.py",
                  flush=True)

    print(f"[run] OpenEvolve initialised  output_dir={args.save_dir}  "
          f"iterations={args.iterations}")

    # --- 8c. val watcher: every 5 iters, report top-10 on held-out val ---
    val_watcher_task = None
    if not getattr(args, "skip_val_watch", False):
        try:
            val_samples = _load_val_samples(
                args.val_csv, qa_only=True,
                exclude_sources=list(getattr(args, "exclude_source", []) or []),
            )
            print(f"[val-watch] loaded {len(val_samples)} held-out samples from {args.val_csv}")
            from openevolve_based.periodic_val_eval import val_watcher_loop
            val_watcher_task = asyncio.create_task(
                val_watcher_loop(
                    controller=controller,
                    val_samples=val_samples,
                    config=config,
                    cascade_cfg=cascade_cfg,
                    save_dir=args.save_dir,
                    iter_target=args.iterations,
                    check_interval_iters=args.val_watch_interval,
                )
            )
        except Exception as e:
            print(f"[val-watch] init failed, skipping: {e}")

    try:
        best = await controller.run(
            iterations=args.iterations,
            checkpoint_path=args.resume,
        )
    finally:
        if val_watcher_task is not None:
            # Let the watcher fire one last time for final iter, then cancel.
            try:
                await asyncio.wait_for(val_watcher_task, timeout=600)
            except asyncio.TimeoutError:
                val_watcher_task.cancel()
            except asyncio.CancelledError:
                pass

    # --- 9. summary ---
    print(f"\n== DONE ==  best_program_id={getattr(best, 'id', None)}")
    if best is not None and getattr(best, "metrics", None):
        print(f"  best metrics: {best.metrics}")

    # Per-bin best from the database
    try:
        db = controller.database
        total_cells = sum(len(m) for m in db.island_feature_maps)
        per_island = [len(m) for m in db.island_feature_maps]
        print(f"\n== MAP-Elites grid ==  total occupied cells: {total_cells}  per-island: {per_island}")
        # Summarize by compression bin (feature dim index 1 in cell key).
        bin_counts = {i: 0 for i in range(8)}
        for island_map in db.island_feature_maps:
            for key in island_map.keys():
                parts = key.split("-") if "-" in key else key.split(",")
                if len(parts) >= 2:
                    try:
                        bin_idx = int(parts[1])
                        if bin_idx in bin_counts:
                            bin_counts[bin_idx] += 1
                    except ValueError:
                        pass
        summary = "  ".join(f"b{i}={bin_counts[i]}" for i in range(8))
        print(f"  comp_ratio bins (low→high): {summary}")

        # Pareto-frontier print: best acc per comp bin, across all islands.
        best_by_bin: dict[int, tuple[float, str, float]] = {}
        for island_map in db.island_feature_maps:
            for key, pid in island_map.items():
                parts = key.split("-") if "-" in key else key.split(",")
                if len(parts) < 2:
                    continue
                try:
                    bin_idx = int(parts[1])
                except ValueError:
                    continue
                prog = db.programs.get(pid)
                if prog is None:
                    continue
                acc = float(prog.metrics.get("accuracy", 0.0) or 0.0)
                sl = float(prog.metrics.get("comp_ratio", 0.0) or 0.0)
                if bin_idx not in best_by_bin or acc > best_by_bin[bin_idx][0]:
                    best_by_bin[bin_idx] = (acc, pid, sl)
        if best_by_bin:
            print("\n== Pareto frontier (best acc per comp bin) ==")
            for b in sorted(best_by_bin):
                acc, pid, sl = best_by_bin[b]
                print(f"  b{b}  acc={acc:.3f}  s_len={sl:.2f}x  id={pid[:12]}")
    except Exception as e:
        print(f"(grid print failed: {type(e).__name__}: {e})")

    # --- 10. top-20 archive export for post-evaluation ---
    # Save 3 separate top-20 views to expose the Pareto frontier:
    #   top20/            — ranked by combined_score (fitness, ≈ min(D,R))
    #   top20_by_direct/  — ranked by direct_argmax_correct (Direct-only champs)
    #   top20_by_recon/   — ranked by reconstruct_argmax_correct (Recon-only champs)
    # A compressor strong on combined often appears in all 3; asymmetric
    # specialists appear only in one — those reveal mechanism specialization.
    for _rank_by in ("combined", "direct", "recon"):
        try:
            _export_top20(controller, args.save_dir, rank_by=_rank_by)
        except Exception as e:
            print(f"(top-20 export [{_rank_by}] failed: {type(e).__name__}: {e})")


def main() -> None:
    args = build_argparser().parse_args()
    asyncio.run(_async_main(args))


if __name__ == "__main__":
    main()
