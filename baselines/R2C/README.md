# R2C rebuttal experiment

This directory contains a Colab/RunPod-ready evaluation of the official R2C baseline
on the four 80-example test sets used by the existing baseline notebooks.

## Contents

```text
R2C/
├── eval_r2c.ipynb
├── build_notebook.py
├── resource_profile.py
├── validate_bundle.py
├── DATA_MANIFEST.json
├── data/
│   ├── A_race/test.csv              # 80 rows
│   ├── B_qasper/test_b.csv          # 80 rows
│   ├── C_multidoc/test_c.csv        # 80 rows
│   ├── E_longmemeval/test_e.csv     # 80 rows
│   └── efficiency_sample_inputs.json # fixed 10 x 4 cost benchmark
├── checkpoints/
│   └── README.md
├── cache/                            # populated by the notebook
└── results/                          # populated by the notebook
```

The CSVs are exact copies of the inputs used by the existing per-baseline
notebooks under `EMNLP2026/data/`. Do not replace them with `test_v2.csv` or
`test_v3.csv` when comparing against the existing 80-example baseline results.
Their source paths, row counts, and SHA-256 hashes are fixed in
`DATA_MANIFEST.json`.

Before upload, validate the whole bundle from this directory:

```bash
python3 validate_bundle.py
```

## Run on Colab

1. Upload this entire `R2C` directory to Google Drive.
2. Download and extract the official NQ-20 FiD checkpoint as described in
   `checkpoints/README.md`.
3. In Colab, select an NVIDIA GPU runtime. An A100 is preferred; a high-memory
   L4 may work, while a T4 can be tight for FiD on the longest examples.
4. Add these Colab Secrets:
   - `OPENROUTER_API_KEY`
   - `JUDGE_API_KEY` or `PROXY_API_KEY`
   - optional `JUDGE_BASE_URL` and `JUDGE_MODEL`
5. Open `eval_r2c.ipynb` and run cells in order.

No API key is stored in this directory or written to the result manifest.

## Run on RunPod

1. Upload `R2C_runpod.zip` to `/workspace` and run:

   ```bash
   cd /workspace
   unzip R2C_runpod.zip
   ```

2. Upload the official checkpoint archive as a single file, then move it into
   `/workspace/R2C/checkpoints/`. The notebook extracts supported archives.
3. Optionally export `OPENROUTER_API_KEY` and `JUDGE_API_KEY` in the notebook
   process environment. If absent, the configuration cell asks for them using
   hidden input fields.
4. Open `/workspace/R2C/eval_r2c.ipynb` and run cells in order.

The first cell automatically detects `/workspace/R2C`; no Colab import is
required on RunPod.

## Recommended run order

First set the configuration cell to:

```python
SMOKE_N = 2
N_REPS = 1
```

Run through the final audit. After it passes, change to:

```python
SMOKE_N = None
N_REPS = 3
```

The smoke and full caches use different run tags, so the smoke run cannot be
mistaken for the final result.

The full sweep contains 4 datasets x 4 ratios = 16 evaluation cells. With the
default `N_REPS=3` and LLM judge enabled, it makes approximately 17,280 API
calls: three receiver/reconstruction calls per repetition, plus two judge calls
for each non-RACE example. Use the smoke run to verify credentials and output
schema before committing this cost.

## R2C fidelity choices

- Official code: `https://github.com/eunseongc/R2C`
- Pinned official commit: `1388def3c40088c6d962ac371f5100306e0eea6b`
- Official NQ-20 FiD checkpoint
- GPT-token chunk size: 128
- FiD text maximum: 512
- Full prepared-chunk score audit: required for every dataset
- Chunk/sentence removal split: 80%/20%
- Context score: mean cross-attention
- Adaptive sentence compression: enabled
- Power parameter: 1
- Target ratios: 1.5x, 2.5x, 4x, 6x

The official implementation accepts a fixed token target rather than a
per-example ratio. For each dataset, the notebook uses:

```text
target_tokens = round(mean original context tokens / requested ratio)
```

Both achieved word and GPT-token ratios are saved. Rebuttal claims should cite
the achieved ratio rather than treating the requested ratio as exact.

## Result files

- `results/r2c/<run_tag>/<tier>/ratio_*.csv`: raw evaluation rows
- `results/compressed/r2c/<run_tag>/<tier>/ratio_*.csv`: deterministic outputs
- `results/summary_r2c_<run_tag>.csv`: aggregate table
- `results/summary_r2c_by_model_<run_tag>.csv`: receiver-model breakdown
- `results/r2c_compressed_all_<run_tag>.csv`: qualitative-analysis source
- `results/run_manifest_<run_tag>.json`: code/checkpoint/config/timing audit record
- `results/r2c_efficiency_table.csv`: automatic paper-table cost row
- `results/r2c_efficiency_per_dataset.csv`: resource and latency audit by dataset
- `results/r2c_efficiency_raw.json`: hardware, protocol, and raw cost manifest

Section 5b runs the fixed 40-input efficiency benchmark automatically. It adds
official FiD scoring latency to official hierarchical-compression latency,
excludes API inference, and prints the `Load / GPU / CPU / Latency` row used by
the paper table. Run it on the same A100 tier as the existing baseline cost
measurements and do not run another GPU job concurrently.

Do not report results unless the last notebook cell prints `Audit: PASSED`.

## Rebuild the notebook

`eval_r2c.ipynb` is generated from `build_notebook.py` so code cells can be
reviewed and regenerated deterministically:

```bash
python3 build_notebook.py
```
