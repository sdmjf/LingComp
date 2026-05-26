"""Eval best evolved compressor (rank 6 e3081f01, 1.5x) on v1 test set (80/source)
for ABC sources, with LLM-as-judge for ext tasks (B/C). Mirrors the baseline
notebook's 3-call eval pipeline exactly so the numbers are directly comparable
to baselines/result/baseline_results_table.csv at Ratio=1.5.

Calls per sample × N_REPS:
  - receiver_call(R, prompt(compressed, q)) → direct_pred
  - reconstruct_call(C, compressed)         → reconstruction
  - receiver_call(C, prompt(reconstruction, q)) → recon_pred
  - judge_call(q, direct_pred, golds)       [ext only]
  - judge_call(q, recon_pred, golds)        [ext only]

R rotates {qwen25, llama31, gemma3}; C rotates remaining 2. Identical to
notebook's assign_R_C().

Output:
  runs/evolutions/pilot_v2/best_on_v1_results/
    raw_eval.csv              per-sample × per-rep raw rows
    summary_by_source.csv     mean direct/recon/judge per source
    summary_by_source_model.csv  mean per source × receiver (matches baseline format)
    summary.md                markdown table for paste-into-comparison

Usage (from search/ dir):
    python best_on_v1_with_judge.py [--reps N]
"""
from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import re
import ast
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "search"))

import numpy as np
import pandas as pd
from openai import AsyncOpenAI

# ---- Config ----
OPENROUTER_API_KEY = os.environ["OPENROUTER_API_KEY"]
PROXY_API_KEY      = os.environ["PROXY_API_KEY_GPT"]
PROXY_BASE_URL     = os.environ.get("PROXY_BASE_URL", "")

RECEIVERS = {
    "qwen25":  "qwen/qwen-2.5-7b-instruct",
    "llama31": "meta-llama/llama-3.1-8b-instruct",
    "gemma3":  "google/gemma-3-12b-it",
}
RECEIVER_KEYS = list(RECEIVERS.keys())
JUDGE_MODEL = "gpt-5.4-mini"

# Eval targets — mirror baseline notebook TIERS
TIERS = {
    "A_race":     {"task_kind": "mc",  "csv": REPO_ROOT / "data" / "A_race"     / "test.csv"},
    "B_qasper":   {"task_kind": "ext", "csv": REPO_ROOT / "data" / "B_qasper"   / "test.csv"},
    "C_multidoc": {"task_kind": "ext", "csv": REPO_ROOT / "data" / "C_multidoc" / "test.csv"},
}

BEST_PROGRAM_PATH = REPO_ROOT / "runs" / "evolutions" / "pilot_v2" / "best" / "best_program.py"
OUT_DIR = REPO_ROOT / "runs" / "evolutions" / "pilot_v2" / "best_on_v1_results"

# ---- Clients ----
_or_client    = AsyncOpenAI(api_key=OPENROUTER_API_KEY, base_url="https://openrouter.ai/api/v1")
_proxy_client = AsyncOpenAI(api_key=PROXY_API_KEY,      base_url=PROXY_BASE_URL)

# ---- Helpers (mirror notebook) ----

def assign_R_C(idx: int) -> tuple[str, str]:
    R = RECEIVER_KEYS[idx % 3]
    others = [k for k in RECEIVER_KEYS if k != R]
    C = others[(idx // 3) % 2]
    return R, C


def parse_options(raw):
    if isinstance(raw, list): return raw
    if not isinstance(raw, str) or not raw.strip(): return []
    try:    return json.loads(raw)
    except Exception:
        try: return ast.literal_eval(raw)
        except Exception: return []


def parse_all_answers(raw):
    if isinstance(raw, list): return raw
    if not isinstance(raw, str) or not raw.strip(): return []
    try:    return json.loads(raw)
    except Exception:
        try: return ast.literal_eval(raw)
        except Exception: return [raw]


def build_mc_prompt(text, q, opts):
    o = "\n".join(f"{chr(65+i)}. {x}" for i, x in enumerate(opts))
    L = "/".join(chr(65+i) for i in range(len(opts)))
    return (f"Read the following text carefully.\n\nTEXT:\n{text}\n\n"
            f"QUESTION: {q}\nOPTIONS:\n{o}\n\nAnswer with only the letter ({L}).")


def build_ext_prompt(text, q):
    return (f"Read the following passage and answer the question.\n\nPASSAGE:\n{text}"
            f"\n\nQUESTION: {q}\n\nAnswer concisely (one phrase or sentence).")


_RECONSTRUCT_PROMPT = (
    "You are a reconstruction model. The compressed input may be in ANY of these "
    "formats: prose, telegraphic tokens with connective words dropped, bullet "
    "fragments, AMR-style notation, or extractive token spans. Identify the "
    "format, parse it, and expand into coherent English prose that preserves "
    "ALL entities, numbers, and relationships. Do not add information not in "
    "the input. Output ONLY the reconstructed text, no preamble.\n\n"
    "Compressed: {compressed}\n\nReconstructed:"
)


async def receiver_call(model_key: str, prompt: str, max_tokens: int = 64) -> str:
    full = ("IMPORTANT: Output ONLY the requested answer — "
            "no explanations, no chain of thought, no commentary.\n\n" + prompt)
    try:
        r = await _or_client.chat.completions.create(
            model=RECEIVERS[model_key],
            messages=[{"role": "user", "content": full}],
            max_tokens=max_tokens, temperature=0.0,
        )
        return r.choices[0].message.content or ""
    except Exception as e:
        return ""


async def reconstruct_call(model_key: str, compressed: str, max_tokens: int = 768) -> str:
    if not compressed or not compressed.strip(): return compressed
    try:
        r = await _or_client.chat.completions.create(
            model=RECEIVERS[model_key],
            messages=[{"role": "user", "content": _RECONSTRUCT_PROMPT.format(compressed=compressed)}],
            max_tokens=max_tokens, temperature=0.0,
        )
        return r.choices[0].message.content or compressed
    except Exception:
        return compressed


_JUDGE_PROMPT = (
    "You are an expert evaluator. Given a question, a model response, and gold "
    "answer(s), decide whether the response correctly answers the question.\n\n"
    "QUESTION: {question}\n\nMODEL RESPONSE: {response}\n\nGOLD ANSWER(S): {golds}\n\n"
    "Output ONLY \"1\" if the response substantively matches at least one gold "
    "answer (paraphrasing OK), or \"0\" otherwise. No explanation."
)


async def judge_call(question: str, response: str, golds) -> float:
    if not golds or not response or not str(response).strip():
        return 0.0
    if isinstance(golds, list):
        golds_str = " OR ".join(str(g) for g in golds[:5])
    else:
        golds_str = str(golds)
    try:
        r = await _proxy_client.chat.completions.create(
            model=JUDGE_MODEL,
            messages=[{"role": "user", "content": _JUDGE_PROMPT.format(
                question=str(question)[:500],
                response=str(response)[:1000],
                golds=golds_str[:500],
            )}],
            max_tokens=4, temperature=0.0,
        )
        out = (r.choices[0].message.content or "").strip()
        return 1.0 if out.startswith("1") else 0.0
    except Exception:
        return 0.0


# ---- Scoring ----

def score_mc(resp: str, gold_letter: str) -> float:
    m = re.search(r"\b([A-Z])\b", (resp or "").strip().upper())
    pred = m.group(1) if m else ""
    return 1.0 if pred == (gold_letter or "").strip().upper() else 0.0


def _norm(s: str) -> str:
    s = re.sub(r"\b(a|an|the)\b", " ", (s or "").lower())
    s = re.sub(r"[\W_]+", " ", s).strip()
    return s


def score_ext(resp: str, golds: list) -> tuple[float, float]:
    if not golds: return 0.0, 0.0
    pred_norm = _norm(resp)
    pred_toks = pred_norm.split()
    best_f1, best_em = 0.0, 0.0
    for g in golds:
        g_norm = _norm(str(g))
        if not g_norm: continue
        em = 1.0 if pred_norm == g_norm else 0.0
        if em > best_em: best_em = em
        gold_toks = g_norm.split()
        common = set(pred_toks) & set(gold_toks)
        if not pred_toks or not gold_toks or not common: continue
        p = sum(min(pred_toks.count(t), gold_toks.count(t)) for t in common)
        prec = p / len(pred_toks)
        rec  = p / len(gold_toks)
        f1 = 2*prec*rec/(prec+rec) if (prec+rec) else 0.0
        if f1 > best_f1: best_f1 = f1
    return best_f1, best_em


def score_qa(resp: str, gold, task_kind: str, all_answers=None) -> dict:
    if task_kind == "mc":
        em = score_mc(resp, gold)
        return {"correct": em, "em": em}
    f1, em = score_ext(resp, all_answers or [gold])
    return {"correct": f1, "em": em}


# ---- Compressor loader ----

def load_compress_fn() -> Callable[[str], str]:
    spec = importlib.util.spec_from_file_location("best_program", str(BEST_PROGRAM_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.compress


# ---- Main eval loop ----

async def eval_one_sample(
    sem: asyncio.Semaphore, compress_fn, src: str, task_kind: str,
    idx: int, row: dict, rep: int,
) -> dict:
    async with sem:
        R, C = assign_R_C(idx)
        text     = str(row["context"])
        question = str(row["question"])
        gold     = row.get("answer", "")
        options  = parse_options(row.get("options", "")) if task_kind == "mc" else []
        golds_for_judge = parse_all_answers(row.get("_all_answers", "")) if task_kind == "ext" else None
        if not golds_for_judge:
            golds_for_judge = [gold]

        # Compress (local, no API)
        try:
            compressed = compress_fn(text)
            if not compressed or not compressed.strip():
                compressed = text  # fallback
        except Exception:
            compressed = text

        # Direct
        prompt_d = (build_mc_prompt(compressed, question, options) if task_kind == "mc"
                    else build_ext_prompt(compressed, question))
        direct_pred = await receiver_call(R, prompt_d)

        # Reconstruct
        reconstruction = await reconstruct_call(C, compressed)

        # Recon-QA
        prompt_r = (build_mc_prompt(reconstruction, question, options) if task_kind == "mc"
                    else build_ext_prompt(reconstruction, question))
        recon_pred = await receiver_call(C, prompt_r)

        # Score
        sc_d = score_qa(direct_pred, gold, task_kind, golds_for_judge)
        sc_r = score_qa(recon_pred, gold, task_kind, golds_for_judge)

        # Judge (ext only)
        if task_kind == "ext":
            d_judge = await judge_call(question, direct_pred, golds_for_judge)
            r_judge = await judge_call(question, recon_pred, golds_for_judge)
        else:
            d_judge = float(sc_d["em"])
            r_judge = float(sc_r["em"])

        # Compression ratio
        src_words = max(len(text.split()), 1)
        comp_words = max(len(compressed.split()), 1)
        actual_ratio = src_words / comp_words

        return {
            "source": src, "task_kind": task_kind, "id": row["id"],
            "rep": rep, "R": R, "C": C, "actual_ratio": actual_ratio,
            "direct_correct": sc_d["correct"], "direct_em": sc_d["em"],
            "recon_correct":  sc_r["correct"], "recon_em":  sc_r["em"],
            "direct_judge": d_judge, "recon_judge": r_judge,
        }


async def main_async(args):
    print(f"[setup] loading best program: {BEST_PROGRAM_PATH.relative_to(REPO_ROOT)}")
    compress_fn = load_compress_fn()
    print(f"[setup] compressor loaded ✓")
    print(f"[setup] receivers: {RECEIVER_KEYS}  judge: {JUDGE_MODEL}")

    sem = asyncio.Semaphore(args.concurrency)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_tasks = []
    for src, cfg in TIERS.items():
        df = pd.read_csv(cfg["csv"])
        print(f"[setup] {src}: {len(df)} samples (v1 test)")
        for rep in range(1, args.reps + 1):
            for idx, row in df.reset_index(drop=True).iterrows():
                all_tasks.append(eval_one_sample(
                    sem, compress_fn, src, cfg["task_kind"], idx, row.to_dict(), rep,
                ))
    print(f"[setup] total eval tasks: {len(all_tasks)}  (reps={args.reps}, concurrency={args.concurrency})")

    t0 = time.time()
    results = []
    BATCH = 50
    for i in range(0, len(all_tasks), BATCH):
        batch = all_tasks[i:i+BATCH]
        batch_results = await asyncio.gather(*batch)
        results.extend(batch_results)
        done = len(results)
        elapsed = time.time() - t0
        eta = elapsed / done * (len(all_tasks) - done) if done else 0
        print(f"[progress] {done}/{len(all_tasks)} ({100*done/len(all_tasks):.1f}%)  "
              f"elapsed={elapsed:.0f}s  ETA={eta:.0f}s", flush=True)

    df = pd.DataFrame(results)
    raw_path = OUT_DIR / "raw_eval.csv"
    df.to_csv(raw_path, index=False)
    print(f"\n[done] wrote {raw_path.relative_to(REPO_ROOT)}  ({len(df)} rows)")

    # Aggregate per source
    metric_cols = ["direct_correct", "direct_em", "recon_correct", "recon_em",
                   "direct_judge", "recon_judge", "actual_ratio"]
    per_src = df.groupby("source")[metric_cols].mean().round(4)
    per_src["n_sample"] = df.groupby("source")["id"].nunique()
    per_src["n_rows"] = df.groupby("source").size()
    src_path = OUT_DIR / "summary_by_source.csv"
    per_src.to_csv(src_path)
    print(f"[done] wrote {src_path.relative_to(REPO_ROOT)}")

    # Aggregate per source × receiver model (for direct: R; for recon: C)
    per_src_R = df.groupby(["source", "R"])["direct_correct"].mean().reset_index(name="direct_acc_R")
    per_src_R["direct_judge_R"] = df.groupby(["source", "R"])["direct_judge"].mean().values
    per_src_C = df.groupby(["source", "C"])["recon_correct"].mean().reset_index(name="recon_acc_C")
    per_src_C["recon_judge_C"] = df.groupby(["source", "C"])["recon_judge"].mean().values
    merged = pd.merge(per_src_R, per_src_C, left_on=["source", "R"], right_on=["source", "C"], how="outer")
    merged = merged.drop(columns=["C"]).rename(columns={"R": "model"})
    sm_path = OUT_DIR / "summary_by_source_model.csv"
    merged.to_csv(sm_path, index=False)
    print(f"[done] wrote {sm_path.relative_to(REPO_ROOT)}")

    # Print summary
    print("\n" + "=" * 80)
    print("BEST PROGRAM (e3081f01, 1.5x) on v1 test (80/source) — SUMMARY")
    print("=" * 80)
    print(per_src.to_string())
    print("\nPer source × receiver:")
    print(merged.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3,
                    help="N_REPS — match baseline notebook (default 3)")
    ap.add_argument("--concurrency", type=int, default=10,
                    help="Async concurrency cap (default 10)")
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
