"""Validate the portable R2C rebuttal experiment before uploading it."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REQUIRED_COLUMNS = {"id", "context", "question", "answer"}
SECRET_PATTERN = re.compile(r"sk-[A-Za-z0-9_-]{20,}")
EFFICIENCY_SHA256 = "2d7bef9ea31c5fe9907e53931b0777a74367c00989a49ba83a7e91c5e411e13e"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_data() -> None:
    manifest = json.loads((ROOT / "DATA_MANIFEST.json").read_text(encoding="utf-8"))
    datasets = manifest["datasets"]
    assert len(datasets) == 4, f"Expected four datasets, found {len(datasets)}"

    csv.field_size_limit(sys.maxsize)
    for entry in datasets:
        path = ROOT / entry["bundle_path"]
        assert path.is_file(), f"Missing input: {path}"
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            assert reader.fieldnames is not None, f"Missing CSV header: {path}"
            missing = REQUIRED_COLUMNS - set(reader.fieldnames)
            assert not missing, f"{path}: missing columns {sorted(missing)}"
            rows = list(reader)

        assert len(rows) == entry["rows"] == 80, f"{path}: expected 80 rows, found {len(rows)}"
        ids = [str(row["id"]).strip() for row in rows]
        assert all(ids), f"{path}: blank ID"
        assert len(set(ids)) == len(ids), f"{path}: duplicate IDs"
        for column in ("context", "question", "answer"):
            assert all(str(row[column]).strip() for row in rows), f"{path}: blank {column}"

        actual_hash = sha256(path)
        assert actual_hash == entry["sha256"], (
            f"{path}: SHA-256 mismatch\nexpected {entry['sha256']}\nactual   {actual_hash}"
        )
        print(f"data OK  {entry['tier']:16s} rows={len(rows):2d} sha256={actual_hash[:12]}...")


def validate_notebook() -> None:
    notebook_path = ROOT / "eval_r2c.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    assert notebook.get("nbformat") == 4, "Notebook must use nbformat 4"
    code_cells = [cell for cell in notebook["cells"] if cell.get("cell_type") == "code"]
    for index, cell in enumerate(code_cells, start=1):
        compile("".join(cell.get("source", [])), f"eval_r2c.ipynb:code-cell-{index}", "exec")

    source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
    for tier in ("A_race", "B_qasper", "C_multidoc", "E_longmemeval"):
        assert tier in source, f"Notebook does not reference {tier}"
    assert "RATIOS = [1.5, 2.5, 4.0, 6.0]" in source, "Unexpected ratio sweep"
    assert "1388def3c40088c6d962ac371f5100306e0eea6b" in source, "R2C commit is not pinned"
    print(f"notebook OK  cells={len(notebook['cells'])} code_cells={len(code_cells)}")


def validate_efficiency_profile() -> None:
    sample_path = ROOT / "data" / "efficiency_sample_inputs.json"
    assert sample_path.is_file(), f"Missing efficiency inputs: {sample_path}"
    assert sha256(sample_path) == EFFICIENCY_SHA256, "Efficiency input SHA-256 mismatch"
    samples = json.loads(sample_path.read_text(encoding="utf-8"))
    counts = {}
    for sample in samples:
        dataset = sample["dataset"]
        counts[dataset] = counts.get(dataset, 0) + 1
    assert len(samples) == 40, f"Expected 40 efficiency samples, found {len(samples)}"
    assert set(counts.values()) == {10}, f"Expected 10 samples per dataset: {counts}"
    profile_path = ROOT / "resource_profile.py"
    compile(profile_path.read_text(encoding="utf-8"), str(profile_path), "exec")
    print(f"efficiency OK  samples=40 datasets={len(counts)} sha256={EFFICIENCY_SHA256[:12]}...")


def validate_no_embedded_keys() -> None:
    paths = [
        ROOT / "build_notebook.py",
        ROOT / "eval_r2c.ipynb",
        ROOT / "resource_profile.py",
        ROOT / "README.md",
        ROOT / "checkpoints/README.md",
    ]
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert not SECRET_PATTERN.search(text), f"Possible embedded API key in {path}"
    print("secrets OK  no key-shaped literal in code/notebook")


def main() -> None:
    validate_data()
    validate_notebook()
    validate_efficiency_profile()
    validate_no_embedded_keys()
    print("Bundle validation: PASSED")


if __name__ == "__main__":
    main()
