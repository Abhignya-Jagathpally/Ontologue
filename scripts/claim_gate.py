#!/usr/bin/env python3
"""Phase E claim gate: multi-seed Holm + dual knn bars; no cross-paper Fmax shopping.

Reads eval_*.json / knn_sharp_cafaeval.json under output_dir (and optional
seed sibling dirs) and writes claim_gate.json.

A SOTA claim is allowed only if all gates pass — see KNN_PARITY_BOUND.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from math import erfc, sqrt
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.config import load_config

# Dual bars: PFA TV2 knn is NOT an identical-protocol bar (KNN_PARITY_BOUND.md).
BARS = {
    "higo_r2_knn_pfa_tv2": 0.7206,
    "internal_knn_bar": 0.6974,
    "higo_r2": 0.7178,
    "gogpt_beam": 0.6866,
    # backward-compat alias
    "higo_r2_knn": 0.7206,
}


def holm(pvals: list) -> list:
    """Holm–Bonferroni adjusted p-values (ascending)."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = [1.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        a = (m - rank) * pvals[idx]
        running = max(running, a)
        adj[idx] = min(1.0, running)
    return adj


def _blend_ia_from_eval(ev: dict):
    per = ev.get("per_ns", {})
    rows = []
    ias = []
    for ns, m in per.items():
        blend = (
            m.get("primary_blend")
            or m.get("interlabelgo_dynamic")
            or m.get("hard_identity_bin_blend")
            or {}
        )
        ia = blend.get("ia_fmax")
        rows.append({
            "ns": ns,
            "hpsa_ia": (m.get("hpsa") or {}).get("ia_fmax"),
            "knn_ia": (m.get("knn_transfer") or {}).get("ia_fmax"),
            "blend_ia": ia,
            "interlabel_ia": (m.get("interlabelgo_dynamic") or {}).get("ia_fmax"),
            "hard_blend_ia": (m.get("hard_identity_bin_blend") or {}).get("ia_fmax"),
            "mean_pool_f": (m.get("mean_pool") or {}).get("fmax"),
            "triv3_f": (m.get("triv3") or {}).get("fmax"),
            "keep_hpsa": m.get("keep_hpsa"),
            "keep_blend": m.get("keep_blend"),
            "primary_fusion": m.get("primary_fusion"),
        })
        if ia is not None:
            ias.append(float(ia))
    return rows, (float(np.mean(ias)) if ias else None)


def _claim_ia_from_dir(d: Path):
    """Return (ia_fw_mean, source_name, eval_payload_or_none)."""
    eval_path = d / "eval_test.json"
    if eval_path.exists():
        ev = json.loads(eval_path.read_text())
        rows, mean_ia = _blend_ia_from_eval(ev)
        if mean_ia is not None:
            return mean_ia, "eval_test.json", {"per_ns": rows, "fw_mean": ev.get("fw_mean")}
        if ev.get("ia_fw_mean_primary") is not None:
            return float(ev["ia_fw_mean_primary"]), "eval_test.json:ia_fw_mean_primary", ev
    for alt in sorted(d.glob("iter*_result.json")) + sorted(d.glob("*rare_blind*.json")):
        j = json.loads(alt.read_text())
        if "test_ia_fw_mean_primary" in j:
            return float(j["test_ia_fw_mean_primary"]), alt.name, j
    return None, None, None


def _paired_ttest_p(deltas: list) -> float:
    """Two-sided one-sample t approx of mean(deltas) vs 0 (normal tail)."""
    x = np.asarray(deltas, dtype=np.float64)
    n = len(x)
    if n < 2:
        return 1.0
    mean = float(x.mean())
    se = float(x.std(ddof=1) / np.sqrt(n))
    if se <= 0:
        return 0.0 if mean > 0 else 1.0
    t = mean / se
    return float(min(1.0, max(0.0, erfc(abs(t) / sqrt(2.0)))))


def build_gate(
    *,
    out_dir: Path,
    seeds: list,
    seed_dirs: list | None = None,
    ablations: dict | None = None,
) -> dict:
    gate = {
        "bars": BARS,
        "parity_policy": (
            "internal_knn_bar=0.6974 is the gogpt_primary_v1 homology floor. "
            "higo_r2_knn_pfa_tv2=0.7206 is PFA-TV2-only; see KNN_PARITY_BOUND.md."
        ),
        "rules": [
            "per-namespace IA-Fmax then mean — never max-across-NS",
            "cafaeval-style prop=max when claiming vs HiGO-R2",
            "side-by-side knn, mean_pool, triv3, hard_blend required",
            "no cross-paper Fmax shopping (06_sota_targets §2)",
            "multi-seed + Holm before accepting a win",
            "ablations (−knn prior, −IL, −LoRA, −fusion) required before SOTA sentence",
        ],
        "seeds": seeds,
        "passed": False,
        "checks": {},
    }

    knn_path = out_dir / "knn_sharp_cafaeval.json"
    if knn_path.exists():
        knn = json.loads(knn_path.read_text())
        test_mean = float(knn.get("splits", {}).get("test", {}).get("ia_fw_mean", 0.0))
        gap_pfa = test_mean - BARS["higo_r2_knn_pfa_tv2"]
        gap_int = test_mean - BARS["internal_knn_bar"]
        gate["checks"]["knn_cafaeval"] = {
            "ia_fw_mean": test_mean,
            "gap_vs_pfa_tv2_0.7206": gap_pfa,
            "gap_vs_internal_0.6974": gap_int,
            "parity_within_0.01_vs_pfa_tv2": abs(gap_pfa) <= 0.01,
            "within_0.005_of_internal_bar": abs(gap_int) <= 0.005,
            "note": "PFA-TV2 parity is expected false; internal bar is the novelty floor.",
        }
    else:
        gate["checks"]["knn_cafaeval"] = {"missing": True}

    claim_vs, src, payload = _claim_ia_from_dir(out_dir)
    if payload is not None and src == "eval_test.json":
        gate["checks"]["eval_test"] = payload
    elif payload is not None:
        gate["checks"]["eval_test"] = {
            "missing_eval_test_json": True,
            "source": src,
            "per_ns": payload.get("per_ns_test") or payload.get("per_ns"),
        }
    else:
        gate["checks"]["eval_test"] = {"missing": True}
    gate["checks"]["claim_ia_fw_mean"] = claim_vs

    seed_dirs = list(seed_dirs or [])
    seed_rows = []
    for d in seed_dirs:
        ia, s, _ = _claim_ia_from_dir(Path(d))
        if ia is not None:
            seed_rows.append({"dir": str(d), "ia_fw_mean": ia, "source": s})
    if not seed_rows and claim_vs is not None:
        seed_rows = [{"dir": str(out_dir), "ia_fw_mean": float(claim_vs), "source": src or "primary"}]

    deltas = [r["ia_fw_mean"] - BARS["higo_r2"] for r in seed_rows]
    p_ttest = _paired_ttest_p(deltas)
    beat_family = [0.01 if d > 0 else 1.0 for d in deltas]
    gate["checks"]["multi_seed"] = {
        "n_seeds": len(seed_rows),
        "seeds": seed_rows,
        "deltas_vs_higo_r2": deltas,
        "holm_ready": len(seed_rows) >= 2,
        "holm_adj_beat_family": holm(beat_family) if beat_family else [],
        "paired_ttest_p_vs_bar": p_ttest,
        "holm_adj_ttest": holm([p_ttest]),
        "all_seeds_beat_higo_r2": bool(deltas) and all(d > 0 for d in deltas),
        "holm_ttest_sig_0.05": (
            len(deltas) >= 2
            and holm([p_ttest])[0] < 0.05
            and float(np.mean(deltas)) > 0
        ),
    }

    abl = ablations or {}
    required_abl = ["minus_knn_prior", "minus_interlabel", "minus_lora", "minus_fusion"]
    abl_ok = all(abl.get(k) is not None for k in required_abl)
    gate["checks"]["ablations"] = {
        "required": required_abl,
        "provided": abl,
        "complete": abl_ok,
        "note": "Populate via scripts/claim_gate_multiseed.py --ablations-json",
    }

    ms = gate["checks"]["multi_seed"]
    beats = (
        claim_vs is not None
        and claim_vs >= BARS["higo_r2"]
        and ms.get("holm_ready")
        and ms.get("all_seeds_beat_higo_r2")
        and ms.get("holm_ttest_sig_0.05")
        and abl_ok
    )
    gate["passed"] = bool(beats)
    gate["sota_claim_allowed"] = gate["passed"]
    gate["checks"]["legacy_single_seed_would_pass"] = bool(
        claim_vs is not None and claim_vs >= BARS["higo_r2"]
    )
    gate["checks"]["knn_internal_floor_ok"] = (
        gate["checks"].get("knn_cafaeval", {}).get("within_0.005_of_internal_bar") is True
    )
    gate["checks"]["knn_pfa_tv2_parity_ok"] = (
        gate["checks"].get("knn_cafaeval", {}).get("parity_within_0.01_vs_pfa_tv2") is True
    )
    gate["note"] = (
        "If passed=false, report numbers honestly without claiming SOTA. "
        "Never quote DeepGO-SE/CAFA numbers as if same split. "
        "PFA knn 0.7206 is not an identical-protocol bar (KNN_PARITY_BOUND.md)."
    )
    return gate


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", nargs="?", default="full")
    parser.add_argument("out_dir", nargs="?", default=None)
    parser.add_argument(
        "--seed-dir", action="append", default=[],
        help="Additional seed run dirs with eval_test.json or iter*_result.json",
    )
    parser.add_argument(
        "--ablations-json", type=str, default=None,
        help="JSON file with minus_* ablation IA-Fw means",
    )
    args = parser.parse_args(argv)

    cfg = load_config(ROOT / "configs" / "phase1.yaml", scenario=args.scenario)
    out_dir = Path(args.out_dir) if args.out_dir else Path(cfg["train"]["output_dir"])
    abl = json.loads(Path(args.ablations_json).read_text()) if args.ablations_json else None
    seeds = cfg.get("seeds", [cfg.get("seed", 42)])
    gate = build_gate(out_dir=out_dir, seeds=seeds, seed_dirs=args.seed_dir, ablations=abl)
    path = out_dir / "claim_gate.json"
    path.write_text(json.dumps(gate, indent=2))
    print(
        f"[claim_gate] wrote {path} passed={gate['passed']} "
        f"sota_claim_allowed={gate['sota_claim_allowed']} "
        f"claim_ia={gate['checks'].get('claim_ia_fw_mean')}",
        flush=True,
    )
    return 0 if gate["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
