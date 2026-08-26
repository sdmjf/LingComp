"""Automatic efficiency benchmark for the released R2C pipeline."""

from __future__ import annotations

import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import psutil
import tiktoken


DATASET_ORDER = [
    "RACE",
    "Qasper",
    "HotpotQA+2WikiMultihopQA",
    "LongMemEval",
]
DATASET_ARGS = {
    "RACE": "custom_a_race",
    "Qasper": "custom_b_qasper",
    "HotpotQA+2WikiMultihopQA": "custom_c_multidoc",
    "LongMemEval": "custom_e_longmemeval",
}
DATASET_SLUGS = {
    "RACE": "race",
    "Qasper": "qasper",
    "HotpotQA+2WikiMultihopQA": "multidoc",
    "LongMemEval": "longmemeval",
}
RATIOS = [1.5, 2.5, 4.0, 6.0]
PROFILE_N_PER_DATASET = 10
PROFILE_REPEATS = 3
SAMPLE_SHA256 = "2d7bef9ea31c5fe9907e53931b0777a74367c00989a49ba83a7e91c5e411e13e"


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _gpu_snapshot() -> tuple[float, float]:
    """Return GPU utilization percent and used MiB for the first visible GPU."""
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip().splitlines()[0]
        utilization, memory = output.split(",")[:2]
        return float(utilization.strip()), float(memory.strip())
    except Exception:
        return float("nan"), float("nan")


def _gpu_name() -> str:
    try:
        return subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name",
                "--format=csv,noheader",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip().splitlines()[0]
    except Exception:
        return "unknown"


def _process_tree_rss_gb(pid: int) -> float:
    try:
        root = psutil.Process(pid)
        processes = [root] + root.children(recursive=True)
        rss = 0
        for process in processes:
            try:
                if process.is_running():
                    rss += process.memory_info().rss
            except psutil.Error:
                continue
        return rss / 1e9
    except (psutil.Error, ProcessLookupError):
        return 0.0


def _run_monitored(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str] | None,
    markers: dict[str, str],
    interval_seconds: float = 0.10,
) -> dict[str, Any]:
    """Run one official command while timestamping log markers and resources."""
    _, baseline_gpu_mib = _gpu_snapshot()
    baseline_gpu_mib = baseline_gpu_mib if np.isfinite(baseline_gpu_mib) else 0.0
    lines: list[str] = []
    marker_seconds: dict[str, float] = {}
    started = time.perf_counter()
    process = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    def read_output() -> None:
        assert process.stdout is not None
        for line in process.stdout:
            lines.append(line.rstrip())
            elapsed = time.perf_counter() - started
            for key, needle in markers.items():
                if key not in marker_seconds and needle in line:
                    marker_seconds[key] = elapsed

    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()
    gpu_util_samples: list[float] = []
    gpu_memory_samples: list[float] = []
    cpu_util_samples: list[float] = []
    cpu_memory_samples: list[float] = []
    psutil.cpu_percent(interval=None)

    while process.poll() is None:
        gpu_util, gpu_memory = _gpu_snapshot()
        if np.isfinite(gpu_util):
            gpu_util_samples.append(gpu_util)
        if np.isfinite(gpu_memory):
            gpu_memory_samples.append(max(0.0, gpu_memory - baseline_gpu_mib))
        cpu_util_samples.append(psutil.cpu_percent(interval=None))
        cpu_memory_samples.append(_process_tree_rss_gb(process.pid))
        time.sleep(interval_seconds)

    return_code = process.wait()
    reader.join(timeout=5)
    wall_seconds = time.perf_counter() - started
    if return_code:
        tail = "\n".join(lines[-80:])
        raise RuntimeError(
            f"Command failed with exit code {return_code}: {' '.join(cmd)}\n{tail}"
        )

    return {
        "wall_seconds": wall_seconds,
        "markers": marker_seconds,
        "stdout": "\n".join(lines),
        "gpu_mem_gb_peak": (
            max(gpu_memory_samples) * (1024**2) / 1e9
            if gpu_memory_samples
            else 0.0
        ),
        "cpu_mem_gb_peak": max(cpu_memory_samples, default=0.0),
        "gpu_util_percent_mean": float(np.mean(gpu_util_samples))
        if gpu_util_samples
        else 0.0,
        "gpu_util_percent_peak": max(gpu_util_samples, default=0.0),
        "cpu_util_percent_mean": float(np.mean(cpu_util_samples))
        if cpu_util_samples
        else 0.0,
        "cpu_util_percent_peak": max(cpu_util_samples, default=0.0),
        "monitor_samples": max(len(cpu_util_samples), 1),
    }


def _weighted_mean(runs: list[dict[str, Any]], key: str) -> float:
    if not runs:
        return 0.0
    weights = [run["monitor_samples"] for run in runs]
    return float(np.average([run[key] for run in runs], weights=weights))


def _prepare_inputs(
    *,
    sample_path: Path,
    output_dir: Path,
    r2c_repo: Path,
    max_chunk_tokens: int,
) -> tuple[dict[str, Path], dict[str, list[dict[str, Any]]]]:
    sys.path.insert(0, str(r2c_repo))
    from convert_longbench_to_fid import process_context

    samples = json.loads(sample_path.read_text(encoding="utf-8"))
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        grouped[str(sample["dataset"])].append(sample)
    assert list(grouped) == DATASET_ORDER, list(grouped)
    assert all(len(grouped[name]) == PROFILE_N_PER_DATASET for name in DATASET_ORDER)

    tokenizer = tiktoken.encoding_for_model("gpt-3.5-turbo")
    chunk_args = SimpleNamespace(
        demoaware=False,
        split_line_uniform=True,
        add_long_to_previous=64,
    )
    paths: dict[str, Path] = {}
    output_dir.mkdir(parents=True, exist_ok=True)
    for dataset in DATASET_ORDER:
        prepared = []
        for sample in grouped[dataset]:
            context = str(sample["context"])
            qas = {
                "question": str(sample["question"]),
                "context": context,
                "answers": ["__efficiency_dummy_answer__"],
                "target": "__efficiency_dummy_answer__",
                "length": len(tokenizer.encode(context)),
                "dataset": DATASET_ARGS[dataset],
                "all_classes": None,
                "_id": str(sample["id"]),
                "_source_id": str(sample["id"]),
                "_source_tier": str(sample["source_key"]),
            }
            process_context(qas, tokenizer, max_chunk_tokens, chunk_args)
            assert qas["ctxs"], sample["id"]
            prepared.append(qas)
        path = output_dir / f"{DATASET_SLUGS[dataset]}_n10.json"
        path.write_text(json.dumps(prepared, ensure_ascii=False), encoding="utf-8")
        paths[dataset] = path
    return paths, grouped


def run_r2c_efficiency_profile(
    *,
    project_dir: str | Path,
    r2c_repo: str | Path,
    runtime_root: str | Path,
    model_path: str,
    fid_text_maxlength: int,
    max_chunk_tokens: int,
    sent_comp_ratio: float,
    score_power: int,
) -> pd.DataFrame:
    """Automatically profile all four datasets and ratios and print table row."""
    project_dir = Path(project_dir)
    r2c_repo = Path(r2c_repo)
    runtime_root = Path(runtime_root)
    results_dir = project_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    profile_root = runtime_root / "r2c_efficiency_profile"
    profile_root.mkdir(parents=True, exist_ok=True)
    sample_path = project_dir / "data" / "efficiency_sample_inputs.json"
    assert sample_path.is_file(), f"Missing fixed efficiency inputs: {sample_path}"
    assert _sha256(sample_path) == SAMPLE_SHA256, "Efficiency input hash mismatch"

    input_paths, grouped = _prepare_inputs(
        sample_path=sample_path,
        output_dir=profile_root / "fid_inputs",
        r2c_repo=r2c_repo,
        max_chunk_tokens=max_chunk_tokens,
    )
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    token_score_paths: dict[str, Path] = {}
    scoring_profiles: dict[str, dict[str, Any]] = {}
    all_runs: list[dict[str, Any]] = []
    fid_init_samples: list[float] = []

    print(
        "R2C efficiency benchmark: 4 datasets x 10 inputs, "
        f"{PROFILE_REPEATS} repetitions, ratios={RATIOS}"
    )
    print(f"GPU: {_gpu_name()}")
    for dataset in DATASET_ORDER:
        slug = DATASET_SLUGS[dataset]
        token_path = profile_root / "token_scores" / f"{slug}.pkl"
        token_path.parent.mkdir(parents=True, exist_ok=True)
        token_score_paths[dataset] = token_path
        runs = []
        eval_seconds = []
        for rep in range(1, PROFILE_REPEATS + 1):
            cmd = [
                sys.executable,
                "eval_fid.py",
                "--model_path",
                model_path,
                "--eval_data",
                str(input_paths[dataset]),
                "--per_gpu_batch_size",
                "1",
                "--write_crossattention_scores",
                "--token_scores_path",
                str(token_path),
                "--text_maxlength",
                str(fid_text_maxlength),
                "--local-rank",
                "-1",
                "--checkpoint_dir",
                str(profile_root / "logs"),
                "--name",
                f"eff_{slug}_rep{rep}",
            ]
            run = _run_monitored(
                cmd,
                cwd=r2c_repo,
                env=env,
                markers={
                    "eval_start": "Start eval",
                    "eval_end": "Total number of example",
                },
            )
            markers = run["markers"]
            assert "eval_start" in markers and "eval_end" in markers, run["stdout"][-2000:]
            fid_init_samples.append(markers["eval_start"])
            eval_seconds.append(markers["eval_end"] - markers["eval_start"])
            runs.append(run)
            all_runs.append(run)
            print(
                f"[{dataset}] FiD rep {rep}/{PROFILE_REPEATS}: "
                f"{eval_seconds[-1] / PROFILE_N_PER_DATASET * 1000:.1f} ms/input"
            )
        scoring_profiles[dataset] = {
            "runs": runs,
            "median_seconds_total": statistics.median(eval_seconds),
        }
        assert token_path.is_file()

    encoder = tiktoken.encoding_for_model("gpt-3.5-turbo")
    detail_rows = []
    compressor_init_samples: list[float] = []
    for dataset in DATASET_ORDER:
        contexts = [str(sample["context"]) for sample in grouped[dataset]]
        mean_original_tokens = float(
            np.mean([max(len(encoder.encode(context)), 1) for context in contexts])
        )
        score_seconds = scoring_profiles[dataset]["median_seconds_total"]
        score_runs = scoring_profiles[dataset]["runs"]
        for ratio in RATIOS:
            target_tokens = max(32, int(round(mean_original_tokens / ratio)))
            compression_seconds = []
            compression_runs = []
            for rep in range(1, PROFILE_REPEATS + 1):
                output_root = (
                    profile_root
                    / "compressed"
                    / f"ratio_{ratio:.2f}x"
                    / f"rep_{rep}"
                )
                cmd = [
                    sys.executable,
                    "compress.py",
                    "--dataset",
                    DATASET_ARGS[dataset],
                    "--input_path",
                    str(input_paths[dataset]),
                    "--output_root",
                    str(output_root),
                    "--use_token_scores",
                    "--token_scores_path",
                    str(token_score_paths[dataset]),
                    "--target_length",
                    str(target_tokens),
                    "--question_mode",
                    "include",
                    "--comp_ctx",
                    "--ctx_score_mode",
                    "mean",
                    "--comp_sent",
                    "--sent_comp_ratio",
                    str(sent_comp_ratio),
                    "--adaptive_sent_comp",
                    "--pow",
                    str(score_power),
                ]
                run = _run_monitored(
                    cmd,
                    cwd=r2c_repo,
                    env=env,
                    markers={"compress_start": "> Start compressing"},
                )
                match = re.search(
                    r"Done compressing\. time taken: ([0-9.]+)s", run["stdout"]
                )
                assert match, run["stdout"][-2000:]
                assert "compress_start" in run["markers"]
                compressor_init_samples.append(run["markers"]["compress_start"])
                compression_seconds.append(float(match.group(1)))
                compression_runs.append(run)
                all_runs.append(run)

            compression_median = statistics.median(compression_seconds)
            combined_runs = score_runs + compression_runs
            latency_ms = (
                score_seconds + compression_median
            ) / PROFILE_N_PER_DATASET * 1000
            detail_rows.append(
                {
                    "dataset": dataset,
                    "n": PROFILE_N_PER_DATASET,
                    "target_ratio": ratio,
                    "target_tokens": target_tokens,
                    "fid_scoring_ms_per_input": score_seconds
                    / PROFILE_N_PER_DATASET
                    * 1000,
                    "hierarchical_compression_ms_per_input": compression_median
                    / PROFILE_N_PER_DATASET
                    * 1000,
                    "latency_ms_per_input": latency_ms,
                    "gpu_mem_gb_peak": max(
                        run["gpu_mem_gb_peak"] for run in combined_runs
                    ),
                    "cpu_mem_gb_peak": max(
                        run["cpu_mem_gb_peak"] for run in combined_runs
                    ),
                    "gpu_util_percent_mean": _weighted_mean(
                        combined_runs, "gpu_util_percent_mean"
                    ),
                    "gpu_util_percent_peak": max(
                        run["gpu_util_percent_peak"] for run in combined_runs
                    ),
                    "cpu_util_percent_mean": _weighted_mean(
                        combined_runs, "cpu_util_percent_mean"
                    ),
                    "cpu_util_percent_peak": max(
                        run["cpu_util_percent_peak"] for run in combined_runs
                    ),
                }
            )
            print(
                f"[{dataset}@{ratio}x] end-to-end local latency: "
                f"{latency_ms:.1f} ms/input"
            )

    details = pd.DataFrame(detail_rows)
    detail_path = results_dir / "r2c_efficiency_per_dataset.csv"
    details.to_csv(detail_path, index=False)

    load_seconds = statistics.median(fid_init_samples) + statistics.median(
        compressor_init_samples
    )
    gpu_peak = max(run["gpu_mem_gb_peak"] for run in all_runs)
    cpu_peak = max(run["cpu_mem_gb_peak"] for run in all_runs)
    table_row: dict[str, Any] = {
        "Method": "R2C",
        "Backbone (params)": "FiD T5-base (220M)",
        "Load (s)": round(load_seconds, 1),
        "GPU (GB)": round(gpu_peak, 2),
        "CPU (GB)": round(cpu_peak, 2),
    }
    for ratio in RATIOS:
        value = details.loc[
            details["target_ratio"].eq(ratio), "latency_ms_per_input"
        ].mean()
        table_row[f"Latency {ratio:g}x (ms)"] = round(float(value), 1)
    table = pd.DataFrame([table_row])
    table_path = results_dir / "r2c_efficiency_table.csv"
    table.to_csv(table_path, index=False)

    raw = {
        "method": "R2C",
        "backbone": "FiD T5-base (220M)",
        "gpu_name": _gpu_name(),
        "sample_sha256": SAMPLE_SHA256,
        "n_per_dataset": PROFILE_N_PER_DATASET,
        "repeats": PROFILE_REPEATS,
        "ratios": RATIOS,
        "protocol": (
            "Official FiD scoring time plus official hierarchical compression "
            "loop time; batch-amortized over 10 inputs per dataset. Each stage "
            "is repeated three times and its batch median is used. API inference "
            "is excluded."
        ),
        "table": table_row,
        "per_dataset": detail_rows,
    }
    raw_path = results_dir / "r2c_efficiency_raw.json"
    raw_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    print("\n=== R2C paper-table row ===")
    print(table.to_string(index=False))
    latency_columns = [f"Latency {ratio:g}x (ms)" for ratio in RATIOS]
    latex_values = " & ".join(str(table_row[column]) for column in latency_columns)
    print(
        "\nLaTeX row:\n"
        f"R2C & FiD T5-base (220M) & {table_row['Load (s)']} & "
        f"{table_row['GPU (GB)']} & {table_row['CPU (GB)']} & "
        f"{latex_values} \\\\"
    )
    print(f"\nTable: {table_path}")
    print(f"Per-dataset audit: {detail_path}")
    print(f"Raw manifest: {raw_path}")
    return table
