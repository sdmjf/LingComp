# search/

Core code for the self-evolving prompt-compression procedure.

```text
search/
├── run_experiment_mb.py        # Main evolutionary-search entry point
├── evolve_compressor_mb/       # MAP-Elites engine, mutation, evaluation, and linguistic helpers
└── openevolve_based/           # Alternative OpenEvolve-based search runner and its local dependency
```

Run the main engine from this directory:

```bash
export PYTHONPATH=$(pwd):$PYTHONPATH
python run_experiment_mb.py --target-ratio 2.5 --max-iters 50
```

The selected `best_program.py` compressors also import
`evolve_compressor_mb.compression_helpers`, so that package is required both
for evolution and for running the released compressors.
