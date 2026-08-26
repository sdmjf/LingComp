"""Build the self-contained Colab notebook for the R2C rebuttal baseline."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "eval_r2c.ipynb"


def _lines(source: str) -> list[str]:
    return source.strip("\n").splitlines(keepends=True)


def markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(source)}


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(source),
    }


CELLS = [
    markdown(
        r"""
# R2C baseline: four-dataset rebuttal evaluation

This notebook evaluates the official **Reading to Compressing (R2C)** method
on the same 80 examples from each main test set:

- `A_race` (80)
- `B_qasper` (80)
- `C_multidoc` (80)
- `E_longmemeval` (80)

It uses the official R2C code and NQ-20 FiD checkpoint, caches FiD token scores
once per example, applies the official hierarchical chunk/sentence compressor,
and evaluates the outputs with the same direct/reconstruction receiver protocol.

Important protocol choices:

1. Target ratios are `1.5x`, `2.5x`, `4x`, and `6x`.
2. Official R2C accepts one absolute token budget per dataset. For each dataset
   and ratio, this notebook sets `T = round(mean original context tokens / ratio)`.
3. Both achieved word and token ratios are saved. Claims must use achieved ratios.
4. FiD sees the question but the compressed output contains context only, so the
   downstream evaluation does not add the question twice.
5. R2C compression is deterministic and runs once per example. Receiver repeats
   reuse the same compressed text.
"""
    ),
    markdown(
        r"""
## 1. Locate this experiment folder on Colab or RunPod

On Colab, upload the `R2C` folder to Google Drive. On RunPod, extract
`R2C_runpod.zip` so that the project is located at `/workspace/R2C`.
"""
    ),
    code(
        r"""
import os
import sys
from pathlib import Path

try:
    from google.colab import drive
    drive.mount('/content/drive')
    IS_COLAB = True
except ImportError:
    IS_COLAB = False

if IS_COLAB:
    RUNTIME_ROOT = Path('/content')
    _candidates = [
        Path('/content/drive/MyDrive/Colab_Notebooks/cityu_project_jianfei/rebuttal/R2C'),
        Path('/content/drive/MyDrive/R2C'),
    ]
else:
    RUNTIME_ROOT = Path('/workspace')
    _candidates = [Path('/workspace/R2C'), Path.cwd(), Path.cwd() / 'R2C']

PROJECT_DIR = next((p for p in _candidates if (p / 'data/A_race/test.csv').exists()), None)
assert PROJECT_DIR is not None, (
    'R2C experiment folder not found. Edit _candidates so PROJECT_DIR points to '
    'the uploaded folder containing data/A_race/test.csv.'
)

R2C_REPO = RUNTIME_ROOT / 'R2C_official'
RESULTS_DIR = PROJECT_DIR / 'results'
CACHE_DIR = PROJECT_DIR / 'cache'
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

print('PROJECT_DIR:', PROJECT_DIR)
print('R2C_REPO:', R2C_REPO)
print('Runtime:', 'Colab' if IS_COLAB else 'RunPod/local Jupyter')
print('Data files:', sorted(str(p.relative_to(PROJECT_DIR)) for p in (PROJECT_DIR / 'data').rglob('*.csv')))
"""
    ),
    markdown(
        r"""
## 2. Install the official R2C code and compatible dependencies

The official `requirements.txt` contains a machine-local NumPy path and an old
`vllm` pin that is not needed for compression. This cell installs only the
dependencies used by FiD scoring and `compress.py`.
"""
    ),
    code(
        r"""
import subprocess
import sys

R2C_COMMIT = '1388def3c40088c6d962ac371f5100306e0eea6b'

if not (R2C_REPO / '.git').exists():
    subprocess.run(
        [
            'git', 'clone', '--filter=blob:none', '--no-checkout',
            'https://github.com/eunseongc/R2C.git', str(R2C_REPO),
        ],
        check=True,
    )
subprocess.run(
    ['git', '-C', str(R2C_REPO), 'fetch', '--depth', '1', 'origin', R2C_COMMIT],
    check=True,
)
subprocess.run(
    ['git', '-C', str(R2C_REPO), 'checkout', '--detach', R2C_COMMIT],
    check=True,
)

packages = [
    'numpy<2',
    'pandas>=2.0',
    'psutil>=5.9',
    'tqdm',
    'nltk==3.8.1',
    'transformers==4.29.2',
    'tokenizers>=0.13.3,<0.14',
    'sentencepiece',
    'datasets==3.2.0',
    'tiktoken==0.8.0',
    'xopen==2.0.2',
    'fuzzywuzzy==0.18.0',
    'rouge==1.0.1',
    'rouge-score',
    'sacrebleu',
    'bert-score',
    'openai>=1.55.3',
    'httpx<0.28',
]
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *packages], check=True)

import nltk
nltk.download('punkt', quiet=True)

commit = subprocess.check_output(
    ['git', '-C', str(R2C_REPO), 'rev-parse', 'HEAD'], text=True
).strip()
assert commit == R2C_COMMIT
print('Official R2C commit:', commit)
subprocess.run(['nvidia-smi'], check=True)
"""
    ),
    markdown(
        r"""
## 3. Locate the official NQ-20 FiD checkpoint

Download the checkpoint linked by the official repository and place the
extracted `nq_20_0` directory anywhere under `PROJECT_DIR/checkpoints/`:

https://www.icloud.com/iclouddrive/0ceIMmpr82jmKTXotT18-G_og

The directory must contain both `options.json` and `checkpoint/best_dev`.
Archives (`.zip`, `.tar`, `.tar.gz`, `.tgz`) placed under `checkpoints/` are
automatically extracted to temporary Colab storage and searched as well.
"""
    ),
    code(
        r"""
import shutil
from pathlib import Path

CHECKPOINT_ROOT = PROJECT_DIR / 'checkpoints'
CHECKPOINT_ROOT.mkdir(parents=True, exist_ok=True)

def find_nq20(root: Path):
    if not root.exists():
        return None
    for options_path in root.rglob('options.json'):
        candidate = options_path.parent
        if (candidate / 'checkpoint/best_dev').exists():
            return candidate
    return None

checkpoint_source = find_nq20(CHECKPOINT_ROOT)
if checkpoint_source is None:
    archives = [
        p for p in CHECKPOINT_ROOT.iterdir()
        if p.is_file() and (p.suffix == '.zip' or p.name.endswith(('.tar', '.tar.gz', '.tgz')))
    ]
    if archives:
        unpack_dir = RUNTIME_ROOT / 'r2c_checkpoint_unpack'
        if unpack_dir.exists():
            shutil.rmtree(unpack_dir)
        unpack_dir.mkdir(parents=True)
        print('Extracting checkpoint archive:', archives[0])
        shutil.unpack_archive(str(archives[0]), str(unpack_dir))
        checkpoint_source = find_nq20(unpack_dir)

assert checkpoint_source is not None, (
    'Official checkpoint not found. Download the iCloud checkpoint, extract it '
    'under PROJECT_DIR/checkpoints/, and rerun this cell.'
)

# eval_fid.py assumes the relative path checkpoints_fid/nq_20_0 and reads
# checkpoints_fid/nq_20_0/options.json. A symlink avoids copying model weights.
official_ckpt_parent = R2C_REPO / 'checkpoints_fid'
official_ckpt_parent.mkdir(parents=True, exist_ok=True)
official_ckpt = official_ckpt_parent / 'nq_20_0'
if official_ckpt.exists() or official_ckpt.is_symlink():
    if official_ckpt.is_symlink() or official_ckpt.is_file():
        official_ckpt.unlink()
    else:
        shutil.rmtree(official_ckpt)
official_ckpt.symlink_to(checkpoint_source, target_is_directory=True)

MODEL_PATH = 'checkpoints_fid/nq_20_0/checkpoint/best_dev'
assert (R2C_REPO / MODEL_PATH).exists()
assert (R2C_REPO / 'checkpoints_fid/nq_20_0/options.json').exists()
print('Checkpoint source:', checkpoint_source)
print('Model path used by official code:', MODEL_PATH)
"""
    ),
    markdown("## 4. Experiment configuration and API secrets"),
    code(
        r"""
import os
import random
import numpy as np
import torch

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

RATIOS = [1.5, 2.5, 4.0, 6.0]
N_REPS = 3
SMOKE_N = None             # Set to 2 for a cheap end-to-end smoke run.
OVERWRITE_SCORES = False
OVERWRITE_COMPRESSION = False
OVERWRITE_EVAL = False

# Official R2C settings used in the released LongBench script.
MAX_CHUNK_TOKENS = 128
FID_TEXT_MAXLENGTH = 512
SENT_COMP_RATIO = 0.2      # 80% chunk pruning + 20% sentence pruning.
ADAPTIVE_SENT_COMP = True
SCORE_POWER = 1

API_MAX_WORKERS = 12
RUN_LLM_JUDGE = True
COMPUTE_BERTSCORE = False  # Optional and slow; QA metrics do not need it.

TIERS = {
    'A_race': {
        'task_kind': 'mc',
        'csv': PROJECT_DIR / 'data/A_race/test.csv',
        'dataset_arg': 'custom_a_race',
    },
    'B_qasper': {
        'task_kind': 'ext',
        'csv': PROJECT_DIR / 'data/B_qasper/test_b.csv',
        'dataset_arg': 'custom_b_qasper',
    },
    'C_multidoc': {
        'task_kind': 'ext',
        'csv': PROJECT_DIR / 'data/C_multidoc/test_c.csv',
        'dataset_arg': 'custom_c_multidoc',
    },
    'E_longmemeval': {
        'task_kind': 'ext',
        'csv': PROJECT_DIR / 'data/E_longmemeval/test_e.csv',
        'dataset_arg': 'custom_e_longmemeval',
    },
}

RECEIVERS = {
    'qwen25': 'qwen/qwen-2.5-7b-instruct',
    'llama31': 'meta-llama/llama-3.1-8b-instruct',
    'gemma3': 'google/gemma-3-12b-it',
}
RECEIVER_KEYS = list(RECEIVERS)

try:
    from google.colab import userdata
    OPENROUTER_API_KEY = userdata.get('OPENROUTER_API_KEY') or os.environ.get('OPENROUTER_API_KEY')
    JUDGE_API_KEY = (
        userdata.get('JUDGE_API_KEY')
        or userdata.get('PROXY_API_KEY')
        or os.environ.get('JUDGE_API_KEY')
    )
    JUDGE_BASE_URL = (
        userdata.get('JUDGE_BASE_URL')
        or os.environ.get('JUDGE_BASE_URL')
        or 'https://www.micuapi.ai/v1'
    )
    JUDGE_MODEL = (
        userdata.get('JUDGE_MODEL')
        or os.environ.get('JUDGE_MODEL')
        or 'gpt-5.4-mini'
    )
except Exception:
    OPENROUTER_API_KEY = os.environ.get('OPENROUTER_API_KEY')
    JUDGE_API_KEY = os.environ.get('JUDGE_API_KEY')
    JUDGE_BASE_URL = os.environ.get('JUDGE_BASE_URL', 'https://www.micuapi.ai/v1')
    JUDGE_MODEL = os.environ.get('JUDGE_MODEL', 'gpt-5.4-mini')

if not IS_COLAB and not OPENROUTER_API_KEY:
    from getpass import getpass
    OPENROUTER_API_KEY = getpass('OPENROUTER_API_KEY: ').strip()
if not IS_COLAB and RUN_LLM_JUDGE and not JUDGE_API_KEY:
    from getpass import getpass
    JUDGE_API_KEY = getpass('JUDGE_API_KEY: ').strip()

assert OPENROUTER_API_KEY, 'OPENROUTER_API_KEY is required.'
if RUN_LLM_JUDGE:
    assert JUDGE_API_KEY, 'JUDGE_API_KEY (or PROXY_API_KEY on Colab) is required.'

RUN_TAG = f"n{SMOKE_N}" if SMOKE_N else 'full80'
print('Run tag:', RUN_TAG)
print('Ratios:', RATIOS)
print('N_REPS:', N_REPS)
print('Judge:', JUDGE_MODEL if RUN_LLM_JUDGE else 'disabled')
"""
    ),
    markdown(
        r"""
## 5. Load all four datasets and construct FiD inputs

This uses R2C's official `process_context` function with its released
128-token GPT chunking setup. Custom dataset names make `compress.py` return
context only; FiD still conditions salience on the question through its reader
collator.
"""
    ),
    code(
        r"""
import ast
import csv
import hashlib
import json
import sys
from types import SimpleNamespace

import pandas as pd
import tiktoken

csv.field_size_limit(sys.maxsize)
sys.path.insert(0, str(R2C_REPO))
from convert_longbench_to_fid import process_context

gpt_tokenizer = tiktoken.encoding_for_model('gpt-3.5-turbo')

def parse_list(raw):
    if isinstance(raw, list):
        return raw
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return []
    if not isinstance(raw, str):
        return [str(raw)]
    if not raw.strip():
        return []
    try:
        value = json.loads(raw)
    except Exception:
        try:
            value = ast.literal_eval(raw)
        except Exception:
            return [raw]
    return value if isinstance(value, list) else [value]

DATA = {}
data_manifest = json.loads((PROJECT_DIR / 'DATA_MANIFEST.json').read_text(encoding='utf-8'))
manifest_by_tier = {entry['tier']: entry for entry in data_manifest['datasets']}
assert set(manifest_by_tier) == set(TIERS), 'DATA_MANIFEST.json must list exactly the four configured datasets.'

for tier, cfg in TIERS.items():
    expected = manifest_by_tier[tier]
    assert cfg['csv'].relative_to(PROJECT_DIR).as_posix() == expected['bundle_path']
    actual_hash = hashlib.sha256(cfg['csv'].read_bytes()).hexdigest()
    assert actual_hash == expected['sha256'], (
        f'{tier} SHA-256 mismatch: expected {expected["sha256"]}, got {actual_hash}'
    )
    frame = pd.read_csv(cfg['csv'])
    assert len(frame) == expected['rows'] == 80, f'{tier} must contain exactly 80 rows; found {len(frame)}'
    assert frame['id'].is_unique, f'{tier} contains duplicate IDs'
    if SMOKE_N:
        frame = frame.iloc[:SMOKE_N].copy()
    DATA[tier] = frame.to_dict('records')
    median_words = int(frame['context'].astype(str).str.split().str.len().median())
    print(f'{tier:16s} n={len(frame):3d} median_words={median_words}')

fid_input_dir = CACHE_DIR / 'fid_inputs' / RUN_TAG
fid_input_dir.mkdir(parents=True, exist_ok=True)

chunk_args = SimpleNamespace(
    demoaware=False,
    split_line_uniform=True,
    add_long_to_previous=64,
)

FID_INPUTS = {}
for tier, rows in DATA.items():
    prepared = []
    for row in rows:
        answers = parse_list(row.get('_all_answers')) or [str(row.get('answer', ''))]
        qas = {
            'question': str(row['question']),
            'context': str(row['context']),
            'answers': [str(x) for x in answers],
            'target': str(answers[0]) if answers else '',
            'length': int(row.get('_length') or len(gpt_tokenizer.encode(str(row['context'])))),
            'dataset': TIERS[tier]['dataset_arg'],
            'all_classes': None,
            '_id': str(row['id']),
            '_source_id': str(row['id']),
            '_source_tier': tier,
        }
        process_context(qas, gpt_tokenizer, MAX_CHUNK_TOKENS, chunk_args)
        assert qas['ctxs'], f'No chunks created for {row["id"]}'
        prepared.append(qas)

    out_path = fid_input_dir / f'{tier}_input.json'
    with out_path.open('w', encoding='utf-8') as handle:
        json.dump(prepared, handle, ensure_ascii=False)
    FID_INPUTS[tier] = out_path
    chunk_counts = [len(x['ctxs']) for x in prepared]
    print(
        f'{tier:16s} -> {out_path.name}: '
        f'chunks min/median/max={min(chunk_counts)}/{int(np.median(chunk_counts))}/{max(chunk_counts)}'
    )
"""
    ),
    markdown(
        r"""
## 5b. Automatic paper-table efficiency profile

This cell automatically benchmarks the fixed 40-input efficiency set used by
the paper (10 inputs per dataset), with three repetitions at all four ratios.
It prints the R2C row in the same `Load / GPU / CPU / Latency` layout as the
existing baseline table and writes raw per-dataset measurements for audit.
"""
    ),
    code(
        r"""
sys.path.insert(0, str(PROJECT_DIR))
from resource_profile import run_r2c_efficiency_profile

R2C_EFFICIENCY_TABLE = run_r2c_efficiency_profile(
    project_dir=PROJECT_DIR,
    r2c_repo=R2C_REPO,
    runtime_root=RUNTIME_ROOT,
    model_path=MODEL_PATH,
    fid_text_maxlength=FID_TEXT_MAXLENGTH,
    max_chunk_tokens=MAX_CHUNK_TOKENS,
    sent_comp_ratio=SENT_COMP_RATIO,
    score_power=SCORE_POWER,
)
"""
    ),
    markdown(
        r"""
## 5c. Optional ad-hoc single-dataset profile

Run this cell only when profiling a selected dataset. It measures the released
FiD salience scorer and hierarchical compressor separately. API-based receiver,
reconstruction, and judge calls are intentionally excluded because their local
CPU/GPU utilization is not attributable to R2C.
"""
    ),
    code(
        r"""
RUN_RESOURCE_PROFILE = False
PROFILE_TIER = 'B_qasper'
PROFILE_N = 10
PROFILE_RATIO = 4.0
PROFILE_INTERVAL_SECONDS = 0.25

if RUN_RESOURCE_PROFILE:
    import json
    import os
    import subprocess
    import time

    try:
        import psutil
    except ImportError as exc:
        raise RuntimeError('Install psutil once with: %pip install -q psutil') from exc

    assert PROFILE_TIER in DATA
    assert 1 <= PROFILE_N <= len(DATA[PROFILE_TIER])
    assert PROFILE_RATIO > 1.0

    profile_root = CACHE_DIR / 'resource_profile'
    profile_root.mkdir(parents=True, exist_ok=True)
    profile_input = profile_root / f'{PROFILE_TIER}_n{PROFILE_N}.json'
    profile_scores = profile_root / f'{PROFILE_TIER}_n{PROFILE_N}.pkl'
    profile_output_root = profile_root / f'compressed_{PROFILE_RATIO:.2f}x'

    with FID_INPUTS[PROFILE_TIER].open(encoding='utf-8') as handle:
        profile_items = json.load(handle)[:PROFILE_N]
    with profile_input.open('w', encoding='utf-8') as handle:
        json.dump(profile_items, handle, ensure_ascii=False)
    profile_scores.unlink(missing_ok=True)

    def read_gpu():
        try:
            output = subprocess.check_output(
                [
                    'nvidia-smi',
                    '--query-gpu=utilization.gpu,memory.used',
                    '--format=csv,noheader,nounits',
                ],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip().splitlines()[0]
            utilization, memory = output.split(',')[:2]
            return float(utilization.strip()), float(memory.strip())
        except Exception:
            return float('nan'), float('nan')

    def process_tree_rss_mib(pid):
        try:
            root = psutil.Process(pid)
            processes = [root] + root.children(recursive=True)
            return sum(
                proc.memory_info().rss
                for proc in processes
                if proc.is_running()
            ) / (1024 ** 2)
        except (psutil.Error, ProcessLookupError):
            return 0.0

    def run_profiled(label, cmd, *, cwd, env=None):
        cpu_samples = []
        gpu_samples = []
        gpu_memory_samples = []
        rss_samples = []
        psutil.cpu_percent(interval=None)
        started = time.perf_counter()
        process = subprocess.Popen(cmd, cwd=cwd, env=env)
        while process.poll() is None:
            cpu_samples.append(
                psutil.cpu_percent(interval=PROFILE_INTERVAL_SECONDS)
            )
            gpu_util, gpu_memory = read_gpu()
            gpu_samples.append(gpu_util)
            gpu_memory_samples.append(gpu_memory)
            rss_samples.append(process_tree_rss_mib(process.pid))
        return_code = process.wait()
        wall_seconds = time.perf_counter() - started
        if return_code:
            raise subprocess.CalledProcessError(return_code, cmd)

        def finite(values):
            return [value for value in values if np.isfinite(value)]

        cpu = finite(cpu_samples)
        gpu = finite(gpu_samples)
        active_gpu = [value for value in gpu if value > 0]
        gpu_memory = finite(gpu_memory_samples)
        rss = finite(rss_samples)
        return {
            'stage': label,
            'n_samples': PROFILE_N,
            'wall_seconds_total': wall_seconds,
            'seconds_per_sample': wall_seconds / PROFILE_N,
            'cpu_percent_mean': float(np.mean(cpu)) if cpu else np.nan,
            'cpu_percent_peak': float(np.max(cpu)) if cpu else np.nan,
            'gpu_percent_mean_wall': float(np.mean(gpu)) if gpu else np.nan,
            'gpu_percent_mean_active': (
                float(np.mean(active_gpu)) if active_gpu else 0.0
            ),
            'gpu_percent_peak': float(np.max(gpu)) if gpu else np.nan,
            'gpu_memory_used_mib_peak': (
                float(np.max(gpu_memory)) if gpu_memory else np.nan
            ),
            'process_rss_mib_peak': float(np.max(rss)) if rss else np.nan,
        }

    profile_env = os.environ.copy()
    profile_env['CUDA_VISIBLE_DEVICES'] = '0'
    scoring_cmd = [
        sys.executable,
        'eval_fid.py',
        '--model_path', MODEL_PATH,
        '--eval_data', str(profile_input),
        '--per_gpu_batch_size', '1',
        '--write_crossattention_scores',
        '--token_scores_path', str(profile_scores),
        '--text_maxlength', str(FID_TEXT_MAXLENGTH),
        '--local-rank', '-1',
        '--checkpoint_dir', str(RUNTIME_ROOT / 'r2c_profile_logs'),
        '--name', f'profile_{PROFILE_TIER}_n{PROFILE_N}',
    ]
    print(f'Profiling FiD scoring on {PROFILE_TIER}, n={PROFILE_N} ...')
    scoring_profile = run_profiled(
        'fid_scoring', scoring_cmd, cwd=R2C_REPO, env=profile_env
    )
    assert profile_scores.exists()

    profile_rows = DATA[PROFILE_TIER][:PROFILE_N]
    mean_original_tokens = float(np.mean([
        max(len(gpt_tokenizer.encode(str(row['context']))), 1)
        for row in profile_rows
    ]))
    target_tokens = max(32, int(round(mean_original_tokens / PROFILE_RATIO)))
    compression_cmd = [
        sys.executable,
        'compress.py',
        '--dataset', TIERS[PROFILE_TIER]['dataset_arg'],
        '--input_path', str(profile_input),
        '--output_root', str(profile_output_root),
        '--use_token_scores',
        '--token_scores_path', str(profile_scores),
        '--target_length', str(target_tokens),
        '--question_mode', 'include',
        '--comp_ctx',
        '--ctx_score_mode', 'mean',
        '--comp_sent',
        '--sent_comp_ratio', str(SENT_COMP_RATIO),
        '--adaptive_sent_comp',
        '--pow', str(SCORE_POWER),
    ]
    print(
        f'Profiling hierarchical compression at {PROFILE_RATIO}x '
        f'(target_tokens={target_tokens}) ...'
    )
    compression_profile = run_profiled(
        'hierarchical_compression', compression_cmd, cwd=R2C_REPO
    )

    total_seconds = (
        scoring_profile['wall_seconds_total']
        + compression_profile['wall_seconds_total']
    )
    total_profile = {
        'stage': 'r2c_end_to_end_local',
        'n_samples': PROFILE_N,
        'wall_seconds_total': total_seconds,
        'seconds_per_sample': total_seconds / PROFILE_N,
        'cpu_percent_mean': np.average(
            [
                scoring_profile['cpu_percent_mean'],
                compression_profile['cpu_percent_mean'],
            ],
            weights=[
                scoring_profile['wall_seconds_total'],
                compression_profile['wall_seconds_total'],
            ],
        ),
        'cpu_percent_peak': max(
            scoring_profile['cpu_percent_peak'],
            compression_profile['cpu_percent_peak'],
        ),
        'gpu_percent_mean_wall': np.average(
            [
                scoring_profile['gpu_percent_mean_wall'],
                compression_profile['gpu_percent_mean_wall'],
            ],
            weights=[
                scoring_profile['wall_seconds_total'],
                compression_profile['wall_seconds_total'],
            ],
        ),
        'gpu_percent_mean_active': scoring_profile['gpu_percent_mean_active'],
        'gpu_percent_peak': max(
            scoring_profile['gpu_percent_peak'],
            compression_profile['gpu_percent_peak'],
        ),
        'gpu_memory_used_mib_peak': max(
            scoring_profile['gpu_memory_used_mib_peak'],
            compression_profile['gpu_memory_used_mib_peak'],
        ),
        'process_rss_mib_peak': max(
            scoring_profile['process_rss_mib_peak'],
            compression_profile['process_rss_mib_peak'],
        ),
    }

    profile_frame = pd.DataFrame(
        [scoring_profile, compression_profile, total_profile]
    )
    profile_path = RESULTS_DIR / (
        f'resource_profile_{PROFILE_TIER}_n{PROFILE_N}_'
        f'{PROFILE_RATIO:.2f}x.csv'
    )
    profile_frame.to_csv(profile_path, index=False)
    print(profile_frame.to_string(index=False))
    print('Profile:', profile_path)
else:
    print('Resource profiling skipped. Set RUN_RESOURCE_PROFILE=True to run it.')
"""
    ),
    markdown(
        r"""
## 6. Run FiD scoring once per dataset

The generated `.pkl` files contain official R2C token scores and token IDs.
They are reused for every target ratio.
"""
    ),
    code(
        r"""
import os
import pickle
import subprocess
import time

token_score_dir = CACHE_DIR / 'token_scores' / RUN_TAG
token_score_dir.mkdir(parents=True, exist_ok=True)
TOKEN_SCORE_PATHS = {}
SCORING_SECONDS = {}
SCORE_AUDIT = {}

for tier, input_path in FID_INPUTS.items():
    token_path = token_score_dir / f'{tier}.pkl'
    TOKEN_SCORE_PATHS[tier] = token_path
    if token_path.exists() and not OVERWRITE_SCORES:
        print(f'[{tier}] cached token scores: {token_path}')
        SCORING_SECONDS[tier] = None
    else:
        cmd = [
            sys.executable,
            'eval_fid.py',
            '--model_path', MODEL_PATH,
            '--eval_data', str(input_path),
            '--per_gpu_batch_size', '1',
            '--write_crossattention_scores',
            '--token_scores_path', str(token_path),
            '--text_maxlength', str(FID_TEXT_MAXLENGTH),
            '--local-rank', '-1',
            '--checkpoint_dir', str(RUNTIME_ROOT / 'r2c_eval_logs'),
            '--name', f'rebuttal_{RUN_TAG}_{tier}',
        ]
        started = time.time()
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = '0'
        print(f'[{tier}] running FiD scoring ...')
        subprocess.run(cmd, cwd=R2C_REPO, env=env, check=True)
        SCORING_SECONDS[tier] = time.time() - started
    assert token_path.exists(), f'Expected token-score cache missing: {token_path}'

    with input_path.open(encoding='utf-8') as handle:
        fid_items = json.load(handle)
    with token_path.open('rb') as handle:
        score_items = pickle.load(handle)
    assert len(score_items) == len(fid_items), f'{tier}: token-score/sample count mismatch'
    input_chunks = []
    score_chunks = []
    token_id_chunks = []
    for fid_item, (batch_scores, batch_token_ids) in zip(fid_items, score_items):
        input_chunks.append(len(fid_item['ctxs']))
        score_chunks.append(int(np.asarray(batch_scores).shape[0]))
        token_id_chunks.append(int(batch_token_ids.squeeze(0).shape[0]))
    assert input_chunks == score_chunks == token_id_chunks, (
        f'{tier}: FiD did not score every prepared chunk'
    )
    SCORE_AUDIT[tier] = {
        'samples': len(fid_items),
        'total_chunks': int(sum(input_chunks)),
        'min_chunks': int(min(input_chunks)),
        'max_chunks': int(max(input_chunks)),
        'all_input_chunks_scored': True,
    }
    timing = SCORING_SECONDS[tier]
    timing_text = 'cache' if timing is None else f'{timing:.1f}s'
    print(f'[{tier}] score audit passed: {sum(input_chunks)} chunks ({timing_text})')
"""
    ),
    markdown(
        r"""
## 7. Apply official hierarchical R2C at four target ratios

The official compressor controls a dataset-level absolute token budget, as in
the R2C paper. This cell converts each requested ratio to a per-dataset budget,
runs `compress.py`, extracts context only from the retained chunks/sentences,
and writes one normalized compression CSV per cell.
"""
    ),
    code(
        r"""
import gzip
import math
import time

compressed_cache_root = CACHE_DIR / 'official_compressed' / RUN_TAG
normalized_compressed_root = RESULTS_DIR / 'compressed' / 'r2c' / RUN_TAG
normalized_compressed_root.mkdir(parents=True, exist_ok=True)

COMPRESSED_TABLES = {}
TARGET_TOKEN_BUDGETS = {}
COMPRESSION_SECONDS = {}

def context_token_len(text: str) -> int:
    return max(len(gpt_tokenizer.encode(text or '')), 1)

for tier, rows in DATA.items():
    dataset_arg = TIERS[tier]['dataset_arg']
    mean_original_tokens = float(np.mean([context_token_len(str(r['context'])) for r in rows]))
    tier_out = normalized_compressed_root / tier
    tier_out.mkdir(parents=True, exist_ok=True)

    for ratio in RATIOS:
        target_tokens = max(32, int(round(mean_original_tokens / ratio)))
        TARGET_TOKEN_BUDGETS[(tier, ratio)] = target_tokens
        normalized_path = tier_out / f'ratio_{ratio:.2f}x.csv'
        COMPRESSED_TABLES[(tier, ratio)] = normalized_path
        if normalized_path.exists() and not OVERWRITE_COMPRESSION:
            print(f'[{tier}@{ratio}x] cached normalized compression')
            COMPRESSION_SECONDS[(tier, ratio)] = None
            continue

        output_root = compressed_cache_root / f'ratio_{ratio:.2f}x'
        input_path = FID_INPUTS[tier]
        cmd = [
            sys.executable,
            'compress.py',
            '--dataset', dataset_arg,
            '--input_path', str(input_path),
            '--output_root', str(output_root),
            '--use_token_scores',
            '--token_scores_path', str(TOKEN_SCORE_PATHS[tier]),
            '--target_length', str(target_tokens),
            '--question_mode', 'include',
            '--comp_ctx',
            '--ctx_score_mode', 'mean',
            '--comp_sent',
            '--sent_comp_ratio', str(SENT_COMP_RATIO),
            '--adaptive_sent_comp',
            '--pow', str(SCORE_POWER),
        ]
        started = time.time()
        print(f'[{tier}@{ratio}x] target_tokens={target_tokens}, running official compress.py ...')
        subprocess.run(cmd, cwd=R2C_REPO, check=True)
        elapsed = time.time() - started
        COMPRESSION_SECONDS[(tier, ratio)] = elapsed

        expected = (
            output_root
            / dataset_arg
            / (
                f'{input_path.stem}_fid_{target_tokens}_ctxTrue_sortFalse_'
                f'sentTrue{SENT_COMP_RATIO}_{SCORE_POWER}_tokFalse0.jsonl.gz'
            )
        )
        if not expected.exists():
            matches = list((output_root / dataset_arg).glob(f'*fid_{target_tokens}_*.jsonl.gz'))
            assert len(matches) == 1, f'Cannot locate official R2C output under {output_root}'
            expected = matches[0]

        compressed_items = []
        with gzip.open(expected, 'rt', encoding='utf-8') as handle:
            for line in handle:
                compressed_items.append(json.loads(line))
        assert len(compressed_items) == len(rows)

        originals = {str(r['id']): str(r['context']) for r in rows}
        records = []
        for item in compressed_items:
            sample_id = str(item['_source_id'])
            # compress.py may retain the original ctxs list in the serialized
            # object after selecting a new list. Its compressed_prompt field is
            # the authoritative output assembled from the selected/pruned ctxs.
            # Empty output is a valid result of the released R2C pipeline when
            # both context and sentence selection remove every candidate.
            compressed_context = str(item.get('compressed_prompt') or '').strip()
            original = originals[sample_id]
            original_words = max(len(original.split()), 1)
            compressed_words = max(len(compressed_context.split()), 1)
            original_tokens = context_token_len(original)
            compressed_tokens = context_token_len(compressed_context)
            records.append({
                'id': sample_id,
                'tier': tier,
                'baseline': 'r2c',
                'target_ratio': ratio,
                'target_tokens': target_tokens,
                'original_words': original_words,
                'compressed_words': compressed_words,
                'actual_word_ratio': original_words / compressed_words,
                'original_tokens': original_tokens,
                'compressed_tokens': compressed_tokens,
                'actual_token_ratio': original_tokens / compressed_tokens,
                'empty_compression': float(not bool(compressed_context)),
                'compression_cell_seconds': elapsed,
                'compressed_text': compressed_context,
            })

        frame = pd.DataFrame(records)
        assert frame['id'].nunique() == len(rows)
        frame.to_csv(normalized_path, index=False)
        print(
            f'[{tier}@{ratio}x] wrote {normalized_path.name}; '
            f'mean word ratio={frame.actual_word_ratio.mean():.3f}x, '
            f'mean token ratio={frame.actual_token_ratio.mean():.3f}x'
        )
"""
    ),
    markdown("## 8. Receiver, reconstruction, judge, and scoring helpers"),
    code(
        r"""
import re
import time
from collections import Counter

from openai import OpenAI
from rouge_score import rouge_scorer
import sacrebleu

receiver_client = OpenAI(
    api_key=OPENROUTER_API_KEY,
    base_url='https://openrouter.ai/api/v1',
)
judge_client = (
    OpenAI(api_key=JUDGE_API_KEY, base_url=JUDGE_BASE_URL)
    if RUN_LLM_JUDGE else None
)
rouge = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)

bert_scorer = None
if COMPUTE_BERTSCORE:
    from bert_score import BERTScorer
    bert_scorer = BERTScorer(
        model_type='roberta-large',
        lang='en',
        rescale_with_baseline=True,
        device='cuda' if torch.cuda.is_available() else 'cpu',
    )

def assign_R_C(sample_idx: int) -> tuple[str, str]:
    R = RECEIVER_KEYS[sample_idx % 3]
    others = [key for key in RECEIVER_KEYS if key != R]
    C = others[(sample_idx // 3) % 2]
    return R, C

def build_mc_prompt(text, question, options):
    option_text = '\n'.join(f'{chr(65 + i)}. {x}' for i, x in enumerate(options))
    letters = '/'.join(chr(65 + i) for i in range(len(options)))
    return (
        f'Read the following text carefully.\n\nTEXT:\n{text}\n\n'
        f'QUESTION: {question}\nOPTIONS:\n{option_text}\n\n'
        f'Answer with only the letter ({letters}).'
    )

def build_ext_prompt(text, question):
    return (
        f'Read the following passage and answer the question.\n\nPASSAGE:\n{text}'
        f'\n\nQUESTION: {question}\n\nAnswer concisely (one phrase or sentence).'
    )

RECONSTRUCT_PROMPT = (
    'You are a reconstruction model. The compressed input may contain complete '
    'sentences, document chunks, or extractive fragments. Expand it into coherent '
    'English prose that preserves all entities, numbers, and relationships. Do not '
    'add information not present in the input. Output only the reconstructed text.\n\n'
    'Compressed: {compressed}\n\nReconstructed:'
)

JUDGE_PROMPT = (
    'You are an expert evaluator. Given a question, a model response, and gold '
    'answer(s), decide whether the response correctly answers the question.\n\n'
    'QUESTION: {question}\n\nMODEL RESPONSE: {response}\n\n'
    'GOLD ANSWER(S): {golds}\n\nOutput only 1 if the response substantively '
    'matches at least one gold answer (paraphrasing is acceptable), or 0 otherwise.'
)

def chat_with_retry(client, *, model, prompt, max_tokens, attempts=5):
    last_error = None
    for attempt in range(attempts):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{'role': 'user', 'content': prompt}],
                max_tokens=max_tokens,
                temperature=0.0,
            )
            return response.choices[0].message.content or ''
        except Exception as exc:
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(min(2 ** attempt, 12))
    raise RuntimeError(f'API call failed after {attempts} attempts: {last_error}')

def receiver_call(model_key, prompt, max_tokens=64):
    prefix = 'IMPORTANT: Output only the requested answer; no explanation or commentary.\n\n'
    return chat_with_retry(
        receiver_client,
        model=RECEIVERS[model_key],
        prompt=prefix + prompt,
        max_tokens=max_tokens,
    )

def reconstruct_call(model_key, compressed, max_tokens=768):
    return chat_with_retry(
        receiver_client,
        model=RECEIVERS[model_key],
        prompt=RECONSTRUCT_PROMPT.format(compressed=compressed),
        max_tokens=max_tokens,
    )

def judge_call(question, response, golds):
    if not RUN_LLM_JUDGE:
        return np.nan
    gold_text = ' OR '.join(str(x) for x in golds[:5])
    output = chat_with_retry(
        judge_client,
        model=JUDGE_MODEL,
        prompt=JUDGE_PROMPT.format(
            question=str(question)[:500],
            response=str(response)[:1000],
            golds=gold_text[:500],
        ),
        max_tokens=4,
    ).strip()
    if output.startswith('1'):
        return 1.0
    if output.startswith('0'):
        return 0.0
    raise ValueError(f'Unexpected judge output: {output!r}')

def normalize_answer(text):
    text = re.sub(r'\b(a|an|the)\b', ' ', str(text).lower())
    return re.sub(r'[\W_]+', ' ', text).strip()

def score_mc(response, gold_letter):
    match = re.search(r'\b([A-Z])\b', str(response).strip().upper())
    prediction = match.group(1) if match else ''
    score = float(prediction == str(gold_letter).strip().upper())
    return score, score

def score_ext(response, golds):
    pred = normalize_answer(response)
    pred_tokens = pred.split()
    best_f1 = 0.0
    best_em = 0.0
    for gold in golds:
        normalized_gold = normalize_answer(gold)
        best_em = max(best_em, float(pred == normalized_gold))
        gold_tokens = normalized_gold.split()
        common = Counter(pred_tokens) & Counter(gold_tokens)
        overlap = sum(common.values())
        if not pred_tokens or not gold_tokens or overlap == 0:
            continue
        precision = overlap / len(pred_tokens)
        recall = overlap / len(gold_tokens)
        best_f1 = max(best_f1, 2 * precision * recall / (precision + recall))
    return best_f1, best_em

def fidelity_metrics(reconstruction, original):
    rouge_l = rouge.score(original, reconstruction)['rougeL'].fmeasure
    bleu = sacrebleu.sentence_bleu(reconstruction, [original]).score / 100.0
    bert_f1 = np.nan
    if bert_scorer is not None:
        _, _, score = bert_scorer.score([reconstruction], [original])
        bert_f1 = float(score[0])
    return {'bert_f1': bert_f1, 'rouge_l': float(rouge_l), 'bleu': float(bleu)}

print('Evaluation helpers ready.')
"""
    ),
    markdown(
        r"""
## 9. Evaluate compressed outputs

This writes the same main fields used by the existing baseline notebooks under
`results/r2c/<tier>/ratio_*.csv`. A failed API call raises an error after five
retries rather than silently turning a missing response into a zero score.
"""
    ),
    code(
        r"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm.auto import tqdm

raw_result_root = RESULTS_DIR / 'r2c' / RUN_TAG
raw_result_root.mkdir(parents=True, exist_ok=True)

def evaluate_sample(tier, sample_idx, row, compressed_row):
    task_kind = TIERS[tier]['task_kind']
    R, C = assign_R_C(sample_idx)
    compressed = str(compressed_row['compressed_text'] or '')
    original = str(row['context'])
    question = str(row['question'])
    gold = str(row.get('answer', ''))
    golds = parse_list(row.get('_all_answers')) or [gold]
    options = parse_list(row.get('options')) if task_kind == 'mc' else []

    records = []
    for rep in range(1, N_REPS + 1):
        direct_prompt = (
            build_mc_prompt(compressed, question, options)
            if task_kind == 'mc'
            else build_ext_prompt(compressed, question)
        )
        direct_pred = receiver_call(R, direct_prompt)
        reconstruction = reconstruct_call(C, compressed)
        recon_prompt = (
            build_mc_prompt(reconstruction, question, options)
            if task_kind == 'mc'
            else build_ext_prompt(reconstruction, question)
        )
        recon_pred = receiver_call(C, recon_prompt)

        if task_kind == 'mc':
            direct_correct, direct_em = score_mc(direct_pred, gold)
            recon_correct, recon_em = score_mc(recon_pred, gold)
            direct_judge = direct_em
            recon_judge = recon_em
        else:
            direct_correct, direct_em = score_ext(direct_pred, golds)
            recon_correct, recon_em = score_ext(recon_pred, golds)
            direct_judge = judge_call(question, direct_pred, golds)
            recon_judge = judge_call(question, recon_pred, golds)

        fidelity = fidelity_metrics(reconstruction, original)
        records.append({
            'id': str(row['id']),
            'rep': rep,
            'tier_subset': row.get('_tier', ''),
            'target_ratio': float(compressed_row['target_ratio']),
            'target_tokens': int(compressed_row['target_tokens']),
            'actual_ratio': float(compressed_row['actual_word_ratio']),
            'actual_word_ratio': float(compressed_row['actual_word_ratio']),
            'actual_token_ratio': float(compressed_row['actual_token_ratio']),
            'empty_compression': float(compressed_row['empty_compression']),
            'R': R,
            'C': C,
            'question': question,
            'gold_answers': json.dumps(golds, ensure_ascii=False),
            'compressed_text': compressed,
            'reconstruction_text': reconstruction,
            'direct_pred': direct_pred,
            'direct_correct': direct_correct,
            'direct_em': direct_em,
            'direct_judge': direct_judge,
            'recon_pred': recon_pred,
            'recon_correct': recon_correct,
            'recon_em': recon_em,
            'recon_judge': recon_judge,
            **fidelity,
        })
    return records

EVAL_TABLES = {}
for tier, rows in DATA.items():
    row_by_id = {str(row['id']): row for row in rows}
    index_by_id = {str(row['id']): idx for idx, row in enumerate(rows)}
    for ratio in RATIOS:
        output_dir = raw_result_root / tier
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f'ratio_{ratio:.2f}x.csv'
        EVAL_TABLES[(tier, ratio)] = output_path
        if output_path.exists() and not OVERWRITE_EVAL:
            print(f'[{tier}@{ratio}x] cached evaluation')
            continue

        # Preserve official empty compressed prompts as empty strings instead
        # of allowing pandas to coerce them to NaN / the literal text "nan".
        compressed_frame = pd.read_csv(
            COMPRESSED_TABLES[(tier, ratio)], keep_default_na=False
        )
        compressed_records = compressed_frame.to_dict('records')
        results = []
        with ThreadPoolExecutor(max_workers=API_MAX_WORKERS) as executor:
            futures = {
                executor.submit(
                    evaluate_sample,
                    tier,
                    index_by_id[str(comp['id'])],
                    row_by_id[str(comp['id'])],
                    comp,
                ): str(comp['id'])
                for comp in compressed_records
            }
            for future in tqdm(
                as_completed(futures),
                total=len(futures),
                desc=f'r2c/{tier}@{ratio}x',
            ):
                sample_id = futures[future]
                try:
                    results.extend(future.result())
                except Exception as exc:
                    raise RuntimeError(f'Evaluation failed for {tier}/{sample_id}@{ratio}x') from exc

        result_frame = pd.DataFrame(results).sort_values(['id', 'rep'])
        expected_rows = len(rows) * N_REPS
        assert len(result_frame) == expected_rows
        assert result_frame['id'].nunique() == len(rows)
        result_frame.to_csv(output_path, index=False)
        print(f'[{tier}@{ratio}x] wrote {len(result_frame)} rows -> {output_path}')
"""
    ),
    markdown("## 10. Aggregate summaries and run audit"),
    code(
        r"""
import subprocess
from datetime import datetime, timezone

metrics = [
    'actual_word_ratio',
    'actual_token_ratio',
    'empty_compression',
    'direct_correct',
    'direct_em',
    'direct_judge',
    'recon_correct',
    'recon_em',
    'recon_judge',
    'bert_f1',
    'rouge_l',
    'bleu',
]

summary_rows = []
all_eval_frames = []
audit_errors = []

for tier in TIERS:
    for ratio in RATIOS:
        path = EVAL_TABLES[(tier, ratio)]
        frame = pd.read_csv(path, keep_default_na=False)
        empty_mask = frame['compressed_text'].astype(str).str.strip().eq('')
        if 'empty_compression' not in frame:
            # Backward-compatible with already completed evaluation cells.
            frame['empty_compression'] = empty_mask.astype(float)
        all_eval_frames.append(frame.assign(tier=tier))
        expected_samples = SMOKE_N or 80
        if frame['id'].nunique() != expected_samples:
            audit_errors.append(f'{tier}@{ratio}: wrong unique sample count')
        if len(frame) != expected_samples * N_REPS:
            audit_errors.append(f'{tier}@{ratio}: wrong row count')
        recorded_empty = pd.to_numeric(
            frame['empty_compression'], errors='coerce'
        ).eq(1.0)
        if not empty_mask.equals(recorded_empty):
            audit_errors.append(f'{tier}@{ratio}: empty-output flag mismatch')

        record = {
            'baseline': 'r2c',
            'tier': tier,
            'target_ratio': ratio,
            'target_tokens': TARGET_TOKEN_BUDGETS[(tier, ratio)],
            'n_samples': frame['id'].nunique(),
            'n_reps': frame['rep'].nunique(),
        }
        for metric in metrics:
            if metric in frame:
                values = pd.to_numeric(frame[metric], errors='coerce')
                record[f'{metric}_mean'] = float(values.mean())
                record[f'{metric}_std'] = float(values.std())
        summary_rows.append(record)

summary = pd.DataFrame(summary_rows).sort_values(['tier', 'target_ratio'])
summary_path = RESULTS_DIR / f'summary_r2c_{RUN_TAG}.csv'
summary.to_csv(summary_path, index=False)

all_eval = pd.concat(all_eval_frames, ignore_index=True)
by_model_rows = []
for (tier, ratio, model), group in all_eval.groupby(['tier', 'target_ratio', 'R']):
    by_model_rows.append({
        'tier': tier,
        'target_ratio': ratio,
        'model': model,
        'role': 'R',
        'n': len(group),
        'direct_correct_mean': group['direct_correct'].mean(),
        'direct_judge_mean': group['direct_judge'].mean(),
    })
for (tier, ratio, model), group in all_eval.groupby(['tier', 'target_ratio', 'C']):
    by_model_rows.append({
        'tier': tier,
        'target_ratio': ratio,
        'model': model,
        'role': 'C',
        'n': len(group),
        'recon_correct_mean': group['recon_correct'].mean(),
        'recon_judge_mean': group['recon_judge'].mean(),
    })
pd.DataFrame(by_model_rows).to_csv(
    RESULTS_DIR / f'summary_r2c_by_model_{RUN_TAG}.csv', index=False
)

compression_frames = []
for path in COMPRESSED_TABLES.values():
    compression_frames.append(pd.read_csv(path, keep_default_na=False))
pd.concat(compression_frames, ignore_index=True).to_csv(
    RESULTS_DIR / f'r2c_compressed_all_{RUN_TAG}.csv', index=False
)

manifest = {
    'created_utc': datetime.now(timezone.utc).isoformat(),
    'r2c_commit': subprocess.check_output(
        ['git', '-C', str(R2C_REPO), 'rev-parse', 'HEAD'], text=True
    ).strip(),
    'checkpoint_source': str(checkpoint_source),
    'checkpoint_model_path': MODEL_PATH,
    'seed': SEED,
    'run_tag': RUN_TAG,
    'ratios': RATIOS,
    'n_reps': N_REPS,
    'tiers': {tier: len(rows) for tier, rows in DATA.items()},
    'max_chunk_tokens': MAX_CHUNK_TOKENS,
    'fid_text_maxlength': FID_TEXT_MAXLENGTH,
    'sent_comp_ratio': SENT_COMP_RATIO,
    'adaptive_sent_comp': ADAPTIVE_SENT_COMP,
    'score_power': SCORE_POWER,
    'receiver_models': RECEIVERS,
    'judge_enabled': RUN_LLM_JUDGE,
    'judge_model': JUDGE_MODEL if RUN_LLM_JUDGE else None,
    'target_token_budgets': {
        f'{tier}@{ratio}': target for (tier, ratio), target in TARGET_TOKEN_BUDGETS.items()
    },
    'scoring_seconds': SCORING_SECONDS,
    'score_audit': SCORE_AUDIT,
    'compression_seconds': {
        f'{tier}@{ratio}': seconds
        for (tier, ratio), seconds in COMPRESSION_SECONDS.items()
    },
    'audit_errors': audit_errors,
}
with (RESULTS_DIR / f'run_manifest_{RUN_TAG}.json').open('w', encoding='utf-8') as handle:
    json.dump(manifest, handle, indent=2)

display_columns = [
    'tier', 'target_ratio', 'target_tokens', 'n_samples', 'n_reps',
    'actual_word_ratio_mean', 'actual_token_ratio_mean',
    'empty_compression_mean',
    'direct_correct_mean', 'direct_judge_mean',
    'recon_correct_mean', 'recon_judge_mean',
]
print(summary[[col for col in display_columns if col in summary.columns]].to_string(index=False))
print('\nSummary:', summary_path)
print('Audit:', 'PASSED' if not audit_errors else audit_errors)
assert not audit_errors, f'Run audit failed: {audit_errors}'
"""
    ),
    markdown(
        r"""
## Outputs

- `results/r2c/<run_tag>/<tier>/ratio_*.csv`: per-sample, per-repeat evaluation rows
- `results/compressed/r2c/<run_tag>/<tier>/ratio_*.csv`: deterministic compression
- `results/summary_r2c_<run_tag>.csv`: paper/rebuttal-level aggregate table
- `results/summary_r2c_by_model_<run_tag>.csv`: receiver-specific breakdown
- `results/r2c_compressed_all_<run_tag>.csv`: compressed texts for qualitative analysis
- `results/run_manifest_<run_tag>.json`: checkpoint, configuration, timing, and audit

Use `summary_r2c.csv` only after the final audit prints `PASSED`. Keep
`run_manifest.json` with any numbers reported in the rebuttal.
"""
    ),
]


NOTEBOOK = {
    "cells": CELLS,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"name": "eval_r2c.ipynb", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}


def main() -> None:
    OUTPUT.write_text(json.dumps(NOTEBOOK, indent=1, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT} with {len(CELLS)} cells")


if __name__ == "__main__":
    main()
