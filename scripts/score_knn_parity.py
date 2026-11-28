#!/usr/bin/env python3
"""Parity rescore: knn_sharp under PFA HiGO-R2 OBO + IA.txt (measurement integrity).

Does not change the scientific claim protocol (train-estimated IA on current OBO).
Writes knn_sharp_cafaeval_parity.json and updates KNN gap notes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.cafaeval_scorer import score_prior_bundle
from pipeline.config import load_config
from pipeline.data_loading import build_data_bundle
from pipeline.knn_sharp import build_sharpened_homology, prior_matrix

PFA_OBO = "/home/aj0486@students.ad.unt.edu/PFA/cafa6/runs/gogpt_cafa5/ref/go-basic_gogpt.obo"
PFA_IA = "/home/aj0486@students.ad.unt.edu/PFA/cafa6/runs/gogpt_cafa5/ref/IA.txt"


def main() -> int:
    scenario = sys.argv[1] if len(sys.argv) > 1 else "full"
    cfg = load_config(
        ROOT / "configs" / "phase1.yaml",
        scenario=scenario,
        overrides=[
            f"go.obo_path={PFA_OBO}",
            "go.ia_source=file",
            f"go.ia_path={PFA_IA}",
            "train.output_dir=/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/knn_parity_pfa",
            "homology.rebuild=false",
        ],
    )
    print("[score_knn_parity] PROTOCOL=PFA OBO 2023-01-01 + PFA IA.txt", flush=True)
    print(f"[score_knn_parity] obo={cfg['go']['obo_path']}", flush=True)
    print(f"[score_knn_parity] ia_path={cfg['go']['ia_path']}", flush=True)

    bundle = build_data_bundle(cfg)
    knn = build_sharpened_homology(cfg, bundle)
    print(
        f"[score_knn_parity] tool={knn['meta'].get('tool')} setting={knn['meta'].get('setting')} "
        f"db={knn['meta'].get('db')} n_db={knn['meta'].get('n_db')}",
        flush=True,
    )

    out = {
        "protocol": "pfa_obo_ia_parity",
        "scenario": scenario,
        "obo": cfg["go"]["obo_path"],
        "ia_path": cfg["go"]["ia_path"],
        "meta": knn["meta"],
        "splits": {},
        "bars": {"higo_r2_knn_alone": 0.7206, "higo_r2": 0.7178},
        "note": "Parity measurement only — not the scientific claim OBO/IA",
    }
    for split_name in ("val", "test"):
        split = getattr(bundle, split_name)
        priors, labels, ia_per = {}, {}, {}
        for ns in cfg["eval"]["namespaces"]:
            if not bundle.vocab.get(ns):
                continue
            priors[ns] = prior_matrix(split, knn, ns)
            labels[ns] = bundle.labels(split, ns)
            ia_per[ns] = np.array([bundle.ia.get(t, 0.0) for t in bundle.vocab[ns]], np.float32)
            nz = float((ia_per[ns] > 0).mean()) if len(ia_per[ns]) else 0.0
            print(f"[score_knn_parity] {split_name}/{ns}: vocab={len(bundle.vocab[ns])} "
                  f"IA_coverage={nz:.1%} mean_IA={float(ia_per[ns].mean()):.3f}", flush=True)
        parents = bundle.meta.get("term_parents") or {}
        scored = score_prior_bundle(
            priors, labels, ia_per, bundle.vocab, parents,
            namespaces=tuple(cfg["eval"]["namespaces"]),
        )
        hit = float(np.mean([knn["has_hit"].get(pid, False) for pid in split.ids]))
        scored["hit_rate"] = hit
        scored["gap_vs_higo_r2_knn"] = scored["ia_fw_mean"] - 0.7206
        out["splits"][split_name] = scored
        print(
            f"[score_knn_parity] {split_name} hit_rate={hit:.1%} "
            f"IA-Fw_mean={scored['ia_fw_mean']:.4f} gap={scored['gap_vs_higo_r2_knn']:+.4f}",
            flush=True,
        )

    out_dir = Path(cfg["train"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "knn_sharp_cafaeval_parity.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"[score_knn_parity] wrote {path}", flush=True)

    test_mean = float(out["splits"].get("test", {}).get("ia_fw_mean", 0.0))
    gap = test_mean - 0.7206
    if abs(gap) <= 0.01:
        print("[score_knn_parity] PARITY within 0.01 of 0.7206", flush=True)
    else:
        print(
            f"[score_knn_parity] residual gap {gap:+.4f} after OBO/IA align — "
            f"likely TV2 labels / joint prior / scorer",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
