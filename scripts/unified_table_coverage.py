#!/usr/bin/env python3
"""gogpt base ⨝ ectended / bioreason-v2 coverage smoke (plan Phase 4).

Prints join coverage by protein_id on locked train/val/test; refuses silent zeros.
Writes phase1_goalpha_split_lock/unified_table_coverage.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.config import load_config
from pipeline.data_loading import build_data_bundle

OUT = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/"
    "phase1_goalpha_split_lock"
)


def _cov(split, name: str) -> dict:
    n = len(split.ids)
    n_ipr = sum(1 for x in split.interpro if x)
    n_struct = sum(1 for p in (split.structure_path or []) if p) if hasattr(split, "structure_path") else None
    # structure may live as attribute or via sites
    struct_attr = getattr(split, "structure_path", None)
    if struct_attr is None:
        n_struct = None
    else:
        n_struct = sum(1 for p in struct_attr if p)
    n_taxon = sum(1 for t in split.taxon if t) if hasattr(split, "taxon") else 0
    return {
        "split": name,
        "n": n,
        "interpro_n": n_ipr,
        "interpro_frac": n_ipr / max(n, 1),
        "structure_n": n_struct,
        "structure_frac": (n_struct / max(n, 1)) if n_struct is not None else None,
        "taxon_n": n_taxon,
        "taxon_frac": n_taxon / max(n, 1),
        "sources": dict(
            __import__("collections").Counter(
                getattr(split, "sources", ["?"]) if hasattr(split, "sources") else ["?"]
            )
        ) if False else None,
    }


def main() -> int:
    scenario = sys.argv[1] if len(sys.argv) > 1 else "full"
    cfg = load_config(ROOT / "configs" / "phase1.yaml", scenario=scenario)
    OUT.mkdir(parents=True, exist_ok=True)
    bundle = build_data_bundle(cfg)
    meta = bundle.meta or {}
    report = {
        "loader_contract": cfg["data"].get("loader_contract"),
        "train_source": cfg["data"].get("train_source"),
        "test_source": cfg["data"].get("test_source"),
        "feature_join_bioreason_v2": cfg["data"].get("feature_join_bioreason_v2"),
        "ectended_meta": meta.get("ectended_data_table"),
        "load_stats": meta.get("load_stats"),
        "splits": {
            "train": _cov(bundle.train, "train"),
            "val": _cov(bundle.val, "val"),
            "test": _cov(bundle.test, "test"),
        },
    }
    # Fail loud if test InterPro join collapsed
    test_ipr = report["splits"]["test"]["interpro_frac"]
    train_ipr = report["splits"]["train"]["interpro_frac"]
    ok = train_ipr >= 0.80 and test_ipr >= 0.50
    report["ok"] = ok
    report["note"] = (
        "Train InterPro should be ~95%; test ~83% under ectended join. "
        "Refuse if joins silently zero."
    )
    path = OUT / "unified_table_coverage.json"
    path.write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report["splits"], indent=2), flush=True)
    print(f"[unified_table] ok={ok} wrote {path}", flush=True)
    if not ok:
        print("[unified_table] FAIL — join coverage below floor", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
