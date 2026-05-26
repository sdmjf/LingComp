# Compressor Lab

A local web UI for comparing 20 OpenEvolve-discovered compressors side by side.

## Setup

```bash
cd compressor_lab/
pip3 install flask
```

## Required: set the project path

Each compressor file imports the `evolve_compressor_mb` package. Tell Python where to find it (pick one):

**Option A — environment variable (recommended):**
```bash
export COMPRESSOR_PROJECT_ROOT=/path/to/openevolve_code_root
python3 app.py
```

**Option B — PYTHONPATH:**
```bash
export PYTHONPATH=/path/to/openevolve_code_root:$PYTHONPATH
python3 app.py
```

Here `/path/to/openevolve_code_root` is the directory that contains the `evolve_compressor_mb/` folder.

Then open **http://localhost:5000**.

## Usage

1. Paste text on the left; token / character counts update live.
2. Click rank buttons to select which compressors to run (ALL / NONE quick-toggle).
3. Click **▶ RUN ALL SELECTED**, or press `Ctrl+Enter` / `Cmd+Enter`.
4. Each card shows: actual compression ratio, declared ratio, output token count, runtime.
5. Switch between LIST and GRID views.

## File layout

```
compressor_lab/
├── app.py
├── requirements.txt
├── static/
│   └── index.html
├── rank_01_bin0_id2b91f783.py
... (20 compressor files)
```
