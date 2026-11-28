#!/usr/bin/env python3
"""Score HiGO-R2-style sharpened kNN alone (no neural head).

This is the component that scores ~0.7206 on PFA's test. If we are far below
that here, the search/DB/labels differ — fix before touching the head.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.config import load_config
from pipeline.data_loading import build_data_bundle
from pipeline.knn_sharp import build_sharpened_homology, prior_matrix
from pipeline.train import _fmax
from pipeline.evaluate import _ia_fmax, _smin, _aupr_auc_mcc


def main() -> int:
    scenario = sys.argv[1] if len(sys.argv) > 1 else "full"
    cfg = load_config(ROOT / "configs" / "phase1.yaml", scenario=scenario)
    bundle = build_data_bundle(cfg)
    knn = build_sharpened_homology(cfg, bundle)
    print(f"[score_knn_sharp] tool={knn['meta']['tool']} setting={knn['meta']['setting']} "
          f"db={knn['meta']['db']} n_db={knn['meta']['n_db']}")

    out = {"scenario": scenario, "meta": knn["meta"], "per_ns": {}}
    for split_name in ("val", "test"):
        split = getattr(bundle, split_name)
        out["per_ns"][split_name] = {}
        fvals, ia_vals = [], []
        for ns in cfg["eval"]["namespaces"]:
            if not bundle.vocab.get(ns):
                continue
            P = prior_matrix(split, knn, ns).toarray()
            # score as logits via logit(clip p)
            eps = 1e-6
            logits = np.log(np.clip(P, eps, 1 - eps) / np.clip(1 - P, eps, 1 - eps))
            Y = bundle.labels(split, ns)
            ia = np.array([bundle.ia.get(t, 0.0) for t in bundle.vocab[ns]], np.float32)
            if float(ia.max()) <= 0:
                ia = np.ones_like(ia)
            row = {
                "fmax": _fmax(logits, Y),
                "ia_fmax": _ia_fmax(logits, Y, ia),
                "smin": _smin(logits, Y, ia),
                **_aupr_auc_mcc(logits, Y),
                "hit_rate": float(np.mean([knn["has_hit"].get(pid, False) for pid in split.ids])),
            }
            out["per_ns"][split_name][ns] = row
            fvals.append(row["fmax"])
            ia_vals.append(row["ia_fmax"])
            print(f"[score_knn_sharp] {split_name}/{ns}: Fmax={row['fmax']:.4f} "
                  f"IA-Fmax={row['ia_fmax']:.4f} Smin={row['smin']:.4f} "
                  f"hit_rate={row['hit_rate']:.1%}", flush=True)
        out["per_ns"][split_name]["fw_mean"] = float(np.mean(fvals)) if fvals else 0.0
        out["per_ns"][split_name]["ia_fw_mean"] = float(np.mean(ia_vals)) if ia_vals else 0.0
        print(f"[score_knn_sharp] {split_name} Fw_mean={out['per_ns'][split_name]['fw_mean']:.4f} "
              f"IA-Fw_mean={out['per_ns'][split_name]['ia_fw_mean']:.4f} "
              f"| HiGO-R2 knn-alone bar ≈ 0.7206 IA-w", flush=True)

    out_dir = Path(cfg["train"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "knn_sharp_alone.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"[score_knn_sharp] wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
