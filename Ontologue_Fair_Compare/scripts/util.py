"""Shared helpers for the fair-compare harness."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import yaml


def load_panel(path: str | Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())

    def expand(x):
        if isinstance(x, str):
            return os.path.expanduser(os.path.expandvars(x))
        if isinstance(x, list):
            return [expand(v) for v in x]
        if isinstance(x, dict):
            return {k: expand(v) for k, v in x.items()}
        return x

    return expand(cfg)


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def require_hash(path: str | Path, expected: str, label: str) -> None:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{label}: missing {path}")
    got = sha256(path)
    if got != expected:
        raise ValueError(f"{label}: hash mismatch for {path}\n expected {expected}\n got      {got}")


def verify_panel(cfg: dict) -> None:
    require_hash(cfg["queries"], cfg["queries_sha256"], "queries")
    require_hash(cfg["truth"], cfg["truth_sha256"], "truth")
    require_hash(cfg["ontology"], cfg["ontology_sha256"], "ontology")
    require_hash(cfg["ia"], cfg["ia_sha256"], "ia")
    require_hash(cfg["baseline_prediction"], cfg["baseline_prediction_sha256"], "baseline_prediction")
    print("[panel] frozen hashes verified", flush=True)


def work_dirs(cfg: dict) -> dict[str, Path]:
    root = Path(cfg["work_root"])
    dirs = {
        "root": root,
        "predictions": root / "predictions",
        "scores": root / "scores",
        "logs": root / "logs",
        "imports": root / "imports",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs


def dump_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def load_go_aliases(obo: str | Path) -> dict[str, str]:
    alias: dict[str, str] = {}
    cur: str | None = None
    with Path(obo).open() as f:
        for line in f:
            line = line.strip()
            if line.startswith("id: "):
                cur = line[4:].strip()
            elif line.startswith("alt_id: ") and cur:
                alias[line[8:].strip()] = cur
    return alias
