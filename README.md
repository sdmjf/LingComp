# EMNLP 2026 — Evolutionary Prompt Compression: Code & Data

This repository contains the code, datasets, and evolved compressors that
accompany the EMNLP 2026 submission *Do Classical Linguistic Mechanisms Still
Contribute to LLM Prompt Comprehension Under Compression?*

## Repository layout

```
EMNLP2026_code/
├── data/                          # All datasets used for evolution and evaluation
│   ├── A_race/                    # RACE multiple-choice QA      (train 280 / val 40 / test 200)
│   ├── B_qasper/                  # Qasper scientific QA          (train 280 / val 40 / test 200)
│   ├── C_multidoc/                # HotpotQA + 2WikiMultihopQA    (train 280 / val 40 / test 200)
│   ├── E_longmemeval/             # LongMemEval long-doc QA       (train 280 / val 40 / test 200; test_e80.csv = 80-sample subset used by baseline detail tables)
│   └── D_ultralong/               # Held-out OOD: musique + narrativeqa (test 80 only)
│
├── baselines/                     # Per-baseline evaluation notebooks (Colab-ready)
│   ├── eval_no_compression.ipynb  # Upper-bound (no compression)
│   ├── eval_selective_context.ipynb
│   ├── eval_llmlingua1.ipynb
│   ├── eval_llmlingua2.ipynb
│   ├── eval_longllmlingua.ipynb
│   ├── eval_frugalprompt.ipynb
│   ├── eval_selection_p.ipynb
│   └── eval_partprompt.ipynb
│
├── search/                        # Self-evolving prompt-compression code
│   ├── evolve_compressor_mb/      # Compression-helper primitives (spaCy parse, sentences, noun chunks, subtree-pruning, etc.)
│   ├── openevolve_based/          # Evolution driver (OpenEvolve fork) — CPU runner
│   ├── discovered/                # 20 evolved compressor candidates (compressor_lab web UI for side-by-side inspection)
│   ├── run_experiment_mb.py       # Main evolution-run entry point
│   ├── top3_on_test_v3.py         # 1.5× cherry-pick evaluation
│   ├── top3_on_test_2p5x.py       # 2.5× cherry-pick evaluation
│   ├── top3_on_test_6x.py         # 6× cherry-pick evaluation
│   ├── best_on_v1_with_judge.py   # LLM-as-judge integration
│   ├── val_eval_top20.py          # Validation-set evaluation
│   ├── val_per_source_eval.py     # Per-task-source breakdown
│   └── README.md
│
├── compressors_train_best/        # Compressors selected on val/train (deployed without test cherry-pick)
│   ├── 1.5/best_program.py
│   ├── 2.5/best_program.py
│   ├── 4/best_program.py
│   └── 6/best_program.py
│
└── compressors_test_best/         # Cherry-pick on the 200-sample test set (what the main paper reports)
    ├── 1.5/best_program.py        # program ID e3081f01 (cherry-pick from pilot_v2)
    ├── 2.5/best_program.py        # program ID 3b5330be (cherry-pick from pilot_v3_2p5x)
    ├── 4/best_program.py          # program ID 2f7ca7d6 (cherry-pick from pilot_v3_4x)
    └── 6/best_program.py          # program ID 303299b3 (cherry-pick from pilot_v3_6x)
```

## Setup

### 1. Environment variables

The evolution loop and the baseline notebooks both rely on environment
variables to keep credentials out of source. Set the following before running
any code:

```bash
export OPENROUTER_API_KEY=sk-or-v1-...   # OpenRouter receiver-LM calls
export PROXY_API_KEY=...                 # LLM-as-judge proxy key
export PROXY_BASE_URL=https://...        # LLM-as-judge proxy URL (OpenAI-compatible)
```

In Colab, prefer the **Secrets panel** (🔑 icon, left sidebar). Each notebook
falls back to `os.environ` if the secret is not set.

### 2. Python deps

The evolution code requires:

```bash
pip install -U openai numpy pandas tqdm pyyaml spacy
python -m spacy download en_core_web_sm
```

Each baseline notebook installs its own neural-model deps in its first cell
(LLMLingua, FrugalPrompt, etc.).

### 3. Running the evolution

```bash
cd search/
export PYTHONPATH=$(pwd):$PYTHONPATH
python run_experiment_mb.py --target-ratio 2.5 --max-iters 50
```

Output goes to `runs/evolutions/<pilot_dir>/`; train-best compressors are
saved at each checkpoint, and the cherry-pick step
(`top3_on_test_*.py`) selects the test-best compressor afterward.

### 4. Running a single evolved compressor

```python
import os, sys
sys.path.insert(0, 'search')  # so the import of evolve_compressor_mb resolves
from compressors_test_best['2.5'].best_program import compress

compressed = compress("long input text...", target_ratio=2.5)
print(compressed)
```

Each `best_program.py` defines a `compress(text, target_ratio) -> str` and
relies on `evolve_compressor_mb.compression_helpers` for parse / sentence /
noun-chunk / subtree primitives.

### 5. Reproducing the baseline numbers

For each baseline notebook in `baselines/`:

1. Open in Colab.
2. Set `OPENROUTER_API_KEY`, `PROXY_API_KEY`, `PROXY_BASE_URL`, and
   `PROJECT_DIR` (Drive folder containing `data/`) via the Secrets panel.
3. Run all cells top-to-bottom.

PartPrompt is included for completeness, but its compression pipeline runs
~50× slower than the others and fails to compress `D_ultralong` (actual
ratio stays at 1.0× — see the paper's transferability footnote).

## Notes on dataset versions

* `train.csv` / `val.csv` are the same versions used during evolution.
* `test.csv` is the 200-sample test grid used for the per-receiver detail
  tables (200 = 66/67/67 across Gemma-3 / Llama-3.1 / Qwen-2.5).
* For `E_longmemeval`, `test_e80.csv` is an 80-sample subset; the paper's
  baseline tables aggregate over this subset (× 3 reps).
* `D_ultralong/test.csv` is the OOD held-out source (mixed MuSiQue +
  NarrativeQA passages, mean ~11K source words).

## Citation

```
@inproceedings{...
  title     = {Do Classical Linguistic Mechanisms Still Contribute to LLM
               Prompt Comprehension Under Compression?},
  booktitle = {EMNLP 2026},
  year      = {2026},
}
```
