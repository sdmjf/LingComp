# search/

MAP-Elites evolutionary engine. Derived from v4's openevolve fork, but
restructured for the multi-bin ratio sweep.

## Key changes vs v4

- **Ratio dimension expanded**: archive grid covers 5 bins log-spaced over
  ~{1.5, 2.5, 4, 6, 9}× (vs v4's 8 bins over [1.0, 10.0])
- **Fitness unchanged**: pure accuracy + 1e-6·log(s_len) tie-breaker
  (v4's Plan A confirmed correct by 4_20_pilot1)
- **Mutator ensemble updated**: 12+ islands for convergence claim N
- **Receivers extended**: open 7-12B + open ≥70B + closed-source for
  finding generalizability (see `../eval/`)

## Layout (after v4 port)

```
search/
├── run_experiment_mb.py        # main runner (v4)
├── val_eval_top20.py           # top-K final eval (v4)
├── build_race_v4_dataset.py    # RACE-v4 dataset builder (v4)
├── evolve_compressor_mb/       # engine package (controller / database / engine / evaluation)
├── openevolve_based/           # CPU-eval glue (proxy proxy)
│   ├── run.py
│   ├── config.yaml
│   ├── fitness_hook.py
│   ├── evaluator.py
│   ├── seeds_high_comp.py
│   └── openevolve/             # upstream openevolve package
├── openevolve_based_gpu/       # GPU-eval glue (local models, logprob scoring)
│   ├── run.py
│   ├── config.yaml
│   ├── seeds_structured_v2.py
│   └── ...
└── discovered/                 # top-K compressors from v4 search
    ├── rank_01_bin0_id*.py
    └── ...
```

The three engine packages and the two top-level scripts must stay sibling
inside `search/` — `run_experiment_mb.py` does
`sys.path.insert(0, os.path.dirname(__file__))` and imports
`evolve_compressor_mb.*`, and `openevolve_based/run.py` imports
`run_experiment_mb` and `from openevolve_based.fitness_hook ...` assuming
`search/` is on `sys.path`.

## EMNLP2026 changes (planned)

- Ratio dimension expanded to ≥12 archive bins covering [1.2, 10.0]
  (vs v4's 8 bins)
- Mutator ensemble: ≥12 islands for convergence claim
- Held-out receivers added in `../eval/` (open ≥70B + closed-source)
- New seeds added in `../seeds/`
