#!/usr/bin/env python3
"""Score sharpened kNN with cafaeval-style IA-Fmax; compare to HiGO-R2 0.7206."""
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


def main() -> int:
    scenario = sys.argv[1] if len(sys.argv) > 1 else "full"
    cfg = load_config(ROOT / "configs" / "phase1.yaml", scenario=scenario)
    # Force knn rebuild if val self-hit fix not yet in cache meta
    bundle = build_data_bundle(cfg)
    knn = build_sharpened_homology(cfg, bundle)
    print(f"[score_knn_cafaeval] tool={knn['meta'].get('tool')} setting={knn['meta'].get('setting')} "
          f"db={knn['meta'].get('db')} n_db={knn['meta'].get('n_db')}")

    out = {"scenario": scenario, "meta": knn["meta"], "splits": {}, "bars": {
        "higo_r2_knn_alone": 0.7206,
        "higo_r2": 0.7178,
        "gogpt_beam": 0.6866,
    }}
    for split_name in ("val", "test"):
        split = getattr(bundle, split_name)
        priors, labels, ia_per = {}, {}, {}
        for ns in cfg["eval"]["namespaces"]:
            if not bundle.vocab.get(ns):
                continue
            priors[ns] = prior_matrix(split, knn, ns)
            labels[ns] = bundle.labels(split, ns)
            ia_per[ns] = np.array([bundle.ia.get(t, 0.0) for t in bundle.vocab[ns]], np.float32)
        print(f"[score_knn_cafaeval] === {split_name} ===", flush=True)
        parents = bundle.meta.get("term_parents") or {}
        scored = score_prior_bundle(
            priors, labels, ia_per, bundle.vocab, parents,
            namespaces=tuple(cfg["eval"]["namespaces"]),
        )
        # hit rate
        hit = float(np.mean([knn["has_hit"].get(pid, False) for pid in split.ids]))
        scored["hit_rate"] = hit
        gap = scored["ia_fw_mean"] - 0.7206
        scored["gap_vs_higo_r2_knn"] = gap
        out["splits"][split_name] = scored
        print(f"[score_knn_cafaeval] {split_name} hit_rate={hit:.1%} "
              f"IA-Fw_mean={scored['ia_fw_mean']:.4f} gap_vs_0.7206={gap:+.4f}", flush=True)

    out_dir = Path(cfg["train"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "knn_sharp_cafaeval.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"[score_knn_cafaeval] wrote {path}")

    test = out["splits"].get("test", {})
    mean = float(test.get("ia_fw_mean", 0.0))
    if abs(mean - 0.7206) <= 0.01:
        print("[score_knn_cafaeval] PARITY: within 0.01 of HiGO-R2 knn bar")
        return 0
    print("[score_knn_cafaeval] GAP remains — see diagnosis notes; no head until closed or explained")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
