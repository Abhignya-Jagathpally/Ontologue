#!/usr/bin/env python3
"""Rebuild leaderboard.tsv from scored result.json files."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.util import load_panel, work_dirs


COLUMNS = [
    "method",
    "Fmax",
    "IA_Fmax",
    "Smin",
    "IA_Smin",
    "vs_dgpro_max_IA_Fmax",
    "beats_baseline",
    "tag",
    "prediction_sha256",
    "panel_id",
    "ia_scope",
    "sota_established",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "configs/panel.yaml"))
    a = ap.parse_args()
    cfg = load_panel(a.config)
    dirs = work_dirs(cfg)
    rows = []
    for path in sorted(dirs["scores"].glob("*/result.json")):
        rows.append(json.loads(path.read_text()))
    if not rows:
        print("[leaderboard] no scored results yet", flush=True)
        return
    base = float(cfg["baseline_expected"]["IA_Fmax"])
    baseline_name = cfg["baseline_method"]
    out_rows = []
    for r in rows:
        ia = float(r["IA_Fmax"])
        delta = ia - base
        tag = r.get("tag", "")
        if r["method"] == baseline_name:
            tag = tag or "baseline"
        out_rows.append(
            {
                "method": r["method"],
                "Fmax": float(r["Fmax"]),
                "IA_Fmax": ia,
                "Smin": float(r["Smin"]),
                "IA_Smin": float(r["IA_Smin"]),
                "vs_dgpro_max_IA_Fmax": delta,
                "beats_baseline": ia > base + 1e-9 and r["method"] != baseline_name,
                "tag": tag,
                "prediction_sha256": r.get("prediction_sha256", ""),
                "panel_id": r.get("panel_id", cfg["panel_id"]),
                "ia_scope": r.get("ia_scope", cfg["ia_scope"]),
                "sota_established": False,
            }
        )
    df = pd.DataFrame(out_rows)
    df = df.sort_values(["IA_Fmax", "Fmax"], ascending=False)
    dest = ROOT / "leaderboard.tsv"
    df.to_csv(dest, sep="\t", index=False, columns=COLUMNS)
    # Claim snippet
    top = df.iloc[0]
    claim = ROOT / "verification" / "CURRENT_CLAIM.md"
    claim.parent.mkdir(parents=True, exist_ok=True)
    leaders = df[df["method"] != baseline_name]
    better = leaders[leaders["beats_baseline"] == True]  # noqa: E712
    if better.empty:
        verdict = (
            f"On panel `{cfg['panel_id']}`, **{baseline_name}** still leads scored methods "
            f"(IA-Fmax={base:.3f}). SOTA established: false."
        )
    else:
        b = better.iloc[0]
        verdict = (
            f"On panel `{cfg['panel_id']}`, **{b['method']}** exceeds {baseline_name} "
            f"(IA-Fmax {b['IA_Fmax']:.3f} vs {base:.3f}; tag={b['tag'] or 'none'}). "
            f"SOTA established: false — check leakage/IA parity before any ranking claim."
        )
    claim.write_text(
        f"# Current claim\n\n{verdict}\n\nTop row: `{top['method']}` IA-Fmax={top['IA_Fmax']:.6f}\n"
        f"Scored methods: {len(df)}\n"
    )
    print(df[COLUMNS[:7]].to_string(index=False), flush=True)
    print(f"[leaderboard] wrote {dest}", flush=True)
    print(f"[leaderboard] {verdict}", flush=True)


if __name__ == "__main__":
    main()
