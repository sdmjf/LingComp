# search/

Core code for the self-evolving prompt-compression procedure.

```text
search/
├── run_experiment_mb.py       # Main MAP-Elites evolutionary-search entry point
├── evolve_compressor_mb/      # Engine, mutation, evaluation, and linguistic helpers
└── openevolve_based/          # Alternative OpenEvolve-based search runner and its local dependency
```

## Run the main engine

Run these commands from the repository root.

```bash
export OPENROUTER_API_KEY=...  # receiver-model access
export PROXY_BASE_URL=https://...  # OpenAI-compatible mutation/judge proxy
export PROXY_API_KEY=...

python search/run_experiment_mb.py --iterations 50
```

The default input is `data/evolution_train_data/train.csv`, the exact CSV used in the
native self-evolution pilot experiments. To use another prepared CSV, pass it
with `--csv PATH`.

Run `python search/run_experiment_mb.py --help` for the full set of supported
options. In particular, the main engine uses `--iterations`; it does not
accept `--target-ratio` or `--max-iters`.

The selected `best_program.py` compressors also import
`evolve_compressor_mb.compression_helpers`, so that package is required both
for evolution and for running the released compressors.
