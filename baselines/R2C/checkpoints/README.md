# Official R2C checkpoint

Download the FiD checkpoint released by the R2C authors:

https://www.icloud.com/iclouddrive/0ceIMmpr82jmKTXotT18-G_og

Extract it under this directory. The notebook searches recursively, so nested
archive directories are acceptable. The required structure is:

```text
checkpoints/
└── nq_20_0/
    ├── options.json
    └── checkpoint/
        └── best_dev
```

The notebook also accepts a `.zip`, `.tar`, `.tar.gz`, or `.tgz` archive placed
directly in `checkpoints/`; it extracts the archive to temporary Colab storage.

For a paper comparison, use this released NQ-20 checkpoint. Do not silently
substitute the generic Facebook FiD checkpoint, because that would be a
different R2C configuration and must be labeled separately.
