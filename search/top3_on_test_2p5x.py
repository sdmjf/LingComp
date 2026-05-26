"""Eval top-3 evolved compressors on test_v3 (200/source × ABCE = 800 samples).

Top 3 selected by val_min from val_eval_top20_results:
  rank 1  d5ecb0ff  (1.35x, val_min=0.457)
  rank 2  e3081f01  (1.50x, val_min=0.457)  ← train champion
  rank 3  a9da9149  (1.35x, val_min=0.449)

Per-sample audit columns (matches baseline notebook + adds origin metadata):
  id, _source, _split_version, _tier, R, C, target_ratio, actual_ratio,
  original_text, compressed_text, reconstruction_text,
  question, answer, all_answers,
  direct_pred, direct_correct (F1/EM), direct_em, direct_judge,
  recon_pred,  recon_correct  (F1/EM), recon_em,  recon_judge,
  program_id, program_rank

Outputs (in runs/evolutions/pilot_v2/top3_on_test_v3/):
  per_sample_detail.csv         all 3 programs × 800 samples × N_REPS rows
  summary_by_program_source.csv aggregate mean per (program, source)
  summary_by_program.csv        aggregate mean per program (overall)

Usage:
    python search/top3_on_test_v3.py --reps 1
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

# RECEIVER_REGISTRY in run_experiment_mb.py). AtlasCloud 400s for qwen25 →
# pin Together/fp8; keep llama31 off friendli + cloudflare. gemma3 unrestricted.
RECEIVER_PROVIDER = {
    "qwen25":  {"only": ["together"], "quantizations": ["fp8"]},
    "llama31": {"ignore": ["friendli", "cloudflare"]},
}

# 685f8937 (0.6667), 3b5330be (0.6443), 95242af0 (0.5096).
TOP3_PROGRAMS = [
    {"rank": 1, "id": "685f8937", "file": "rank_04_bin5_id685f8937.py"},  # 2.50x, combined=0.6667
    {"rank": 2, "id": "3b5330be", "file": "rank_05_bin5_id3b5330be.py"},  # 2.50x, combined=0.6443
    {"rank": 3, "id": "95242af0", "file": "rank_10_bin6_id95242af0.py"},  # 2.50x, combined=0.5096
]
TOP20_DIR = REPO_ROOT / "runs" / "evolutions" / "pilot_v3_2p5x" / "top20" / "programs"

# Test sources (ABCE only — D not in test_v3 by user design)
TEST_SOURCES = ["A_race", "B_qasper", "C_multidoc", "E_longmemeval"]
TEST_DIR = REPO_ROOT / "data"
def test_csv_for(src: str) -> Path:
    return TEST_DIR / src / "test_v3.csv"

TASK_KIND = {
    "A_race":         "mc",
    "B_qasper":       "ext",
    "C_multidoc":     "ext",
    "E_longmemeval":  "ext",
}

OUT_DIR = REPO_ROOT / "runs" / "evolutions" / "pilot_v3_2p5x" / "top3_on_test"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---- Clients ----
_or_client    = AsyncOpenAI(api_key=OPENROUTER_API_KEY, base_url="https://openrouter.ai/api/v1")
_proxy_client = AsyncOpenAI(api_key=PROXY_API_KEY,      base_url=PROXY_BASE_URL)


# ---- Helpers (mirror baseline notebook) ----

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
            extra_body={"provider": RECEIVER_PROVIDER[model_key]} if model_key in RECEIVER_PROVIDER else None,
        )
        return r.choices[0].message.content or ""
    except Exception:
        return ""


async def reconstruct_call(model_key: str, compressed: str, max_tokens: int = 768) -> str:
    if not compressed or not compressed.strip(): return compressed
    try:
        r = await _or_client.chat.completions.create(
            model=RECEIVERS[model_key],
            messages=[{"role": "user", "content": _RECONSTRUCT_PROMPT.format(compressed=compressed)}],
            max_tokens=max_tokens, temperature=0.0,
            extra_body={"provider": RECEIVER_PROVIDER[model_key]} if model_key in RECEIVER_PROVIDER else None,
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


# ---- Program loader ----
def load_compress_fn(file_name: str) -> Callable[[str], str]:
    path = TOP20_DIR / file_name
    spec = importlib.util.spec_from_file_location(f"prog_{path.stem}", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.compress


# ---- Per-sample eval ----
async def eval_one(
    sem: asyncio.Semaphore, compress_fn,
    program_id: str, program_rank: int,
    idx: int, row: dict, source: str, task_kind: str, rep: int,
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

        try:
            compressed = compress_fn(text)
            if not compressed or not compressed.strip():
                compressed = text
        except Exception:
            compressed = text

        prompt_d = (build_mc_prompt(compressed, question, options) if task_kind == "mc"
                    else build_ext_prompt(compressed, question))
        direct_pred = await receiver_call(R, prompt_d)

        reconstruction = await reconstruct_call(C, compressed)

        prompt_r = (build_mc_prompt(reconstruction, question, options) if task_kind == "mc"
                    else build_ext_prompt(reconstruction, question))
        recon_pred = await receiver_call(C, prompt_r)

        sc_d = score_qa(direct_pred, gold, task_kind, golds_for_judge)
        sc_r = score_qa(recon_pred, gold, task_kind, golds_for_judge)

        if task_kind == "ext":
            d_judge = await judge_call(question, direct_pred, golds_for_judge)
            r_judge = await judge_call(question, recon_pred, golds_for_judge)
        else:
            d_judge = float(sc_d["em"])
            r_judge = float(sc_r["em"])

        src_words = max(len(text.split()), 1)
        comp_words = max(len(compressed.split()), 1)
        actual_ratio = src_words / comp_words

        return {
            "program_id":          program_id,
            "program_rank":        program_rank,
            "id":                  row["id"],
            "_source":             source,
            "_split_version":      row.get("_split_version", ""),
            "_tier":               row.get("_tier", ""),
            "rep":                 rep,
            "R":                   R,
            "C":                   C,
            "target_ratio":        2.5,
            "actual_ratio":        actual_ratio,
            "original_text":       text,
            "compressed_text":     compressed,
            "reconstruction_text": reconstruction,
            "question":            question,
            "answer":              gold,
            "all_answers":         json.dumps(golds_for_judge) if task_kind == "ext" else "",
            "direct_pred":         direct_pred,
            "direct_correct":      sc_d["correct"],
            "direct_em":           sc_d["em"],
            "direct_judge":        d_judge,
            "recon_pred":          recon_pred,
            "recon_correct":       sc_r["correct"],
            "recon_em":            sc_r["em"],
            "recon_judge":         r_judge,
        }


async def main_async(args):
    print(f"[setup] OUT_DIR = {OUT_DIR.relative_to(REPO_ROOT)}")
    print(f"[setup] receivers = {RECEIVER_KEYS}  judge = {JUDGE_MODEL}")
    print(f"[setup] test sources = {TEST_SOURCES}")

    # Load test data per source
    test_data = {}
    for src in TEST_SOURCES:
        csv = test_csv_for(src)
        df = pd.read_csv(csv)
        test_data[src] = df
        print(f"  {src:<18} {len(df)} rows (from {csv.name})")

    # Build all eval tasks
    sem = asyncio.Semaphore(args.concurrency)
    all_tasks = []
    for prog_meta in TOP3_PROGRAMS:
        prog_id = prog_meta["id"]
        prog_rank = prog_meta["rank"]
        compress_fn = load_compress_fn(prog_meta["file"])
        print(f"[load] rank {prog_rank}: {prog_id} (file: {prog_meta['file']})")
        for src in TEST_SOURCES:
            df = test_data[src]
            task_kind = TASK_KIND[src]
            for rep in range(1, args.reps + 1):
                for idx, row in df.reset_index(drop=True).iterrows():
                    all_tasks.append(eval_one(
                        sem, compress_fn, prog_id, prog_rank,
                        idx, row.to_dict(), src, task_kind, rep,
                    ))
    print(f"[setup] total eval tasks: {len(all_tasks)}  "
          f"(3 progs × {sum(len(d) for d in test_data.values())} samples × {args.reps} reps)")
    print(f"[setup] concurrency: {args.concurrency}")

    t0 = time.time()
    BATCH = 50
    results = []
    out_path = OUT_DIR / "per_sample_detail.csv"
    # Stream results as we go (write header once, append rows)
    header_written = False
    for i in range(0, len(all_tasks), BATCH):
        batch = all_tasks[i:i+BATCH]
        batch_results = await asyncio.gather(*batch)
        results.extend(batch_results)
        # Append to CSV (idempotency: removed on first iteration if exists)
        df_batch = pd.DataFrame(batch_results)
        if not header_written:
            if out_path.exists():
                out_path.unlink()
            df_batch.to_csv(out_path, index=False, mode="w")
            header_written = True
        else:
            df_batch.to_csv(out_path, index=False, mode="a", header=False)
        done = len(results)
        elapsed = time.time() - t0
        eta = elapsed / done * (len(all_tasks) - done) if done else 0
        print(f"[progress] {done}/{len(all_tasks)} ({100*done/len(all_tasks):.1f}%)  "
              f"elapsed={elapsed:.0f}s  ETA={eta:.0f}s", flush=True)

    print(f"\n[done] wrote {out_path.relative_to(REPO_ROOT)}  ({len(results)} rows)")

    # Summary aggregates
    df = pd.DataFrame(results)
    metric_cols = ["direct_correct", "direct_em", "direct_judge",
                   "recon_correct",  "recon_em",  "recon_judge",
                   "actual_ratio"]

    # Per (program, source)
    g1 = df.groupby(["program_rank", "program_id", "_source"])[metric_cols].mean().round(4)
    g1["n"] = df.groupby(["program_rank", "program_id", "_source"]).size()
    p1 = OUT_DIR / "summary_by_program_source.csv"
    g1.to_csv(p1)
    print(f"[done] wrote {p1.relative_to(REPO_ROOT)}")

    # Per program overall
    g2 = df.groupby(["program_rank", "program_id"])[metric_cols].mean().round(4)
    g2["n"] = df.groupby(["program_rank", "program_id"]).size()
    p2 = OUT_DIR / "summary_by_program.csv"
    g2.to_csv(p2)
    print(f"[done] wrote {p2.relative_to(REPO_ROOT)}")

    print("\n" + "=" * 100)
    print("TOP-3 on test_v3 — SUMMARY")
    print("=" * 100)
    print(g2.to_string())
    print("\nPer (program, source):")
    print(g1.to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=1,
                    help="N_REPS — 1 for audit (default), 3 for stability matching baseline")
    ap.add_argument("--concurrency", type=int, default=10)
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
