#!/usr/bin/env python3
"""Build Fmax / Smin / IA / AUPR / AUC / MCC board for locked-test arms.

Writes under phase1_goalpha_comparisons/. Uses score_cache + optional routed npz.
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from comparisons.bars import PUBLISHED_BARS
from comparisons.metrics import full_suite
from ontologue_goalpha.model.base import IdentityBinning

OUT = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/"
    "phase1_goalpha_comparisons"
)
PKL = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/"
    "phase1_sota_iter1_fusion/score_cache.pkl"
)
ROUTED = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/"
    "phase1_goalpha_sparse_rag/routed_scores.npz"
)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    dump = pickle.load(open(PKL, "rb"))
    test = dump["test"]
    ids = list(test["ids"])
    bins = list(test["bins"])
    binning = IdentityBinning(bins)
    routed = np.load(ROUTED) if ROUTED.exists() else None

    board = {
        "n": len(ids),
        "bin_summary": binning.summary(),
        "bars": {k: {"value": b.value, "protocol": b.protocol, "metric": b.metric}
                 for k, b in PUBLISHED_BARS.items()},
        "per_ns": {},
        "means": {},
    }

    arm_means = {}
    for ns in ("MFO", "BPO", "CCO"):
        d = test[ns]
        Pk, Ph, Y, ia = d["Pk"], d["Ph"], d["Y"], d["ia"]
        arms = {
            "knn": Pk,
            "hpsa": Ph,
        }
        if routed is not None and f"{ns}_P" in routed:
            arms["route_ipr_max"] = routed[f"{ns}_P"]

        ns_out = {}
        print(f"[board] {ns} ...", flush=True)
        for name, P in arms.items():
            print(f"[board]   {name} full suite...", flush=True)
            row = full_suite(P, Y, ia)
            if binning.blind.any():
                row["blind_ia_fmax"] = full_suite(P[binning.blind], Y[binning.blind], ia)["ia_fmax"]
            if binning.dense.any():
                row["dense_ia_fmax"] = full_suite(P[binning.dense], Y[binning.dense], ia)["ia_fmax"]
            ns_out[name] = row
            arm_means.setdefault(name, []).append(row["ia_fmax"])
            print(
                f"[board] {ns}/{name}: Fmax={row['fmax']:.4f} IA={row['ia_fmax']:.4f} "
                f"Smin={row['smin']:.4f} AUPR={row['aupr']:.4f}",
                flush=True,
            )
        board["per_ns"][ns] = ns_out

    board["means"] = {
        name: {
            "ia_fw_mean": float(np.mean(vals)),
            "vs_higo_r2": float(np.mean(vals) - PUBLISHED_BARS["higo_r2"].value),
            "vs_gogpt": float(np.mean(vals) - PUBLISHED_BARS["gogpt_beam"].value),
        }
        for name, vals in arm_means.items()
    }
    path = OUT / "multi_metric_board.json"
    path.write_text(json.dumps(board, indent=2))
    print(json.dumps(board["means"], indent=2), flush=True)
    print(f"[board] wrote {path}", flush=True)

    md = OUT / "MULTI_METRIC_BOARD.md"
    lines = ["# Multi-metric board (locked test)\n", "| Arm | IA-Fw mean | vs HiGO | vs GO-GPT |\n|---|---|---|---|"]
    for name, m in board["means"].items():
        lines.append(
            f"| {name} | {m['ia_fw_mean']:.4f} | {m['vs_higo_r2']:+.4f} | {m['vs_gogpt']:+.4f} |"
        )
    lines.append("\nPer-NS Fmax/Smin/AUPR/AUC/MCC in `multi_metric_board.json`.\n")
    md.write_text("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
