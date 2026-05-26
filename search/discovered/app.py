"""
Compressor Lab — Flask backend
Run with: python app.py
"""

import os
import sys
import re
import time
import importlib.util
import traceback
from flask import Flask, request, jsonify, send_from_directory

app = Flask(__name__, static_folder="static")

# ── Discover & load all rank_XX compressors ──────────────────────────────────
COMPRESSOR_DIR = os.path.dirname(os.path.abspath(__file__))
COMPRESSORS = {}  # rank_num (int) -> {"name", "filename", "ratio", "module", "error"}

def _load_compressors():
    # compressor_lab/ is inside the project root, so parent dir = project root
    parent_dir = os.path.abspath(os.path.join(COMPRESSOR_DIR, ".."))
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
        print(f"   Added to sys.path: {parent_dir}")

    # Also support explicit override via env var
    project_root = os.environ.get("COMPRESSOR_PROJECT_ROOT", "")
    if project_root and project_root not in sys.path:
        sys.path.insert(0, project_root)
        print(f"   Added to sys.path: {project_root}")

    files = sorted(f for f in os.listdir(COMPRESSOR_DIR) if re.match(r"rank_\d+_bin\d+_id\w+\.py", f))
    for fname in files:
        m = re.match(r"rank_(\d+)_bin(\d+)_id(\w+)\.py", fname)
        if not m:
            continue
        rank = int(m.group(1))
        bin_  = int(m.group(2))
        uid   = m.group(3)

        entry = {
            "name": f"Rank {rank:02d}",
            "filename": fname,
            "bin": bin_,
            "uid": uid,
            "ratio": None,
            "module": None,
            "error": None,
        }

        try:
            spec = importlib.util.spec_from_file_location(
                f"compressor_rank_{rank}", os.path.join(COMPRESSOR_DIR, fname)
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            entry["module"] = mod
            ratio = getattr(mod, "_V11_TARGET_RATIO", None)
            entry["ratio"] = ratio
        except Exception as e:
            entry["error"] = traceback.format_exc()
            print(f"   ✗ rank_{rank:02d}: {type(e).__name__}: {e}")

        COMPRESSORS[rank] = entry

_load_compressors()

# ── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    resp = send_from_directory("static", "index.html")
    resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    return resp

@app.route("/api/compressors", methods=["GET"])
def list_compressors():
    result = []
    for rank in sorted(COMPRESSORS):
        e = COMPRESSORS[rank]
        result.append({
            "rank": rank,
            "name": e["name"],
            "filename": e["filename"],
            "bin": e["bin"],
            "uid": e["uid"],
            "declared_ratio": e["ratio"],
            "loaded": e["module"] is not None,
            "load_error": e["error"],
        })
    return jsonify(result)

@app.route("/api/compress", methods=["POST"])
def compress_text():
    data = request.get_json(force=True)
    text = data.get("text", "")
    ranks = data.get("ranks", list(sorted(COMPRESSORS.keys())))  # default: all

    if not text.strip():
        return jsonify({"error": "Empty input"}), 400

    src_tokens = text.split()
    src_n = len(src_tokens)

    results = {}
    for rank in ranks:
        if rank not in COMPRESSORS:
            results[rank] = {"error": f"Rank {rank} not found"}
            continue
        e = COMPRESSORS[rank]
        if e["module"] is None:
            results[rank] = {"error": e["error"] or "Module failed to load"}
            continue

        t0 = time.perf_counter()
        try:
            compressed = e["module"].compress(text)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            out_n = len(compressed.split()) if compressed else 0
            actual_ratio = round(src_n / max(1, out_n), 6)
            results[rank] = {
                "output": compressed,
                "src_tokens": src_n,
                "out_tokens": out_n,
                "actual_ratio": actual_ratio,
                "declared_ratio": e["ratio"],
                "elapsed_ms": round(elapsed_ms, 2),
            }
        except Exception as ex:
            results[rank] = {
                "error": traceback.format_exc(),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
            }

    return jsonify({
        "src_tokens": src_n,
        "results": results,
    })

if __name__ == "__main__":
    print(f"\n🧪 Compressor Lab — {len(COMPRESSORS)} compressors loaded")
    loaded = sum(1 for e in COMPRESSORS.values() if e["module"] is not None)
    print(f"   ✓ {loaded} loaded successfully, {len(COMPRESSORS)-loaded} failed")
    print(f"   → http://localhost:5000\n")
    app.run(debug=True, port=5000)
