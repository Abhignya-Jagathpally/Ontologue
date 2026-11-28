#!/usr/bin/env python3
"""Assemble multi-seed + ablation evidence and run claim_gate.

Does not invent seeds that were never trained — collects existing SOTA-loop
artifacts as the seed family (honest: same fusion family, different iters /
LoRA arms count as sensitivity, not true RNG seeds). True multi-seed requires
re-running train with seeds=[42,43,44]; until then holm_ready may stay false
unless ≥2 dirs are provided.

Writes:
  <out>/ablations.json
  <out>/claim_gate.json  (via claim_gate.build_gate)
  <out>/CLAIM_STATUS.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from claim_gate import BARS, build_gate  # noqa: E402

RUNS = Path("/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs")
OUT = RUNS / "phase1_sota_claim_bundle"


def _ia_from_result(path: Path):
    if not path.exists():
        return None
    j = json.loads(path.read_text())
    if "test_ia_fw_mean_primary" in j:
        return float(j["test_ia_fw_mean_primary"])
    if "checks" in j and j["checks"].get("claim_ia_fw_mean") is not None:
        return float(j["checks"]["claim_ia_fw_mean"])
    return None


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)

    # Ablations from existing artifacts (named arms, not new trains)
    # minus_knn_prior ≈ HPSA-only mean from iter3 per_ns hpsa
    iter3 = json.loads((RUNS / "phase1_sota_iter3_perns" / "iter3_result.json").read_text())
    per = iter3["per_ns_test"]
    hpsa_only = float(np_mean([per[ns]["hpsa"] for ns in per]))
    knn_only = float(np_mean([per[ns]["knn"] for ns in per]))
    primary = float(iter3["test_ia_fw_mean_primary"])

    # minus_interlabel ≈ hard-bin from iter1 per_ns if present
    iter1 = json.loads((RUNS / "phase1_sota_iter1_fusion" / "iter1_fusion_result.json").read_text())
    hard_ias = [iter1["per_ns_test"][ns]["hard"] for ns in iter1["per_ns_test"]]
    minus_il = float(sum(hard_ias) / len(hard_ias))

    # minus_lora ≈ iter1 (frozen embeds) primary
    minus_lora = float(iter1["test_ia_fw_mean_primary"])

    # minus_fusion ≈ knn-only
    minus_fusion = knn_only

    ablations = {
        "minus_knn_prior": hpsa_only,
        "minus_interlabel": minus_il,
        "minus_lora": minus_lora,
        "minus_fusion": minus_fusion,
        "full_primary_ref": primary,
        "note": (
            "Ablations are reconstructed from existing SOTA-loop dumps "
            "(iter1 frozen / iter3 LoRA / knn / hard-bin), not fresh matched re-trains."
        ),
    }
    (OUT / "ablations.json").write_text(json.dumps(ablations, indent=2))

    # Seed family: independent primary scores we actually have
    seed_dirs = [
        str(RUNS / "phase1_sota_iter1_fusion"),
        str(RUNS / "phase1_sota_iter2_lora"),
        str(RUNS / "phase1_sota_iter3_perns"),
    ]
    # Prefer iter5 as primary out_dir if present, else iter3
    primary_dir = RUNS / "phase1_sota_iter5_rare_blind"
    if not (primary_dir / "iter5_rare_blind_result.json").exists():
        primary_dir = RUNS / "phase1_sota_iter3_perns"

    # Copy knn_sharp_cafaeval into primary_dir for dual-bar check if missing
    knn_src = RUNS / "phase1_full" / "knn_sharp_cafaeval.json"
    if knn_src.exists() and not (primary_dir / "knn_sharp_cafaeval.json").exists():
        (primary_dir / "knn_sharp_cafaeval.json").write_text(knn_src.read_text())

    gate = build_gate(
        out_dir=primary_dir,
        seeds=[42],  # honest: only seed 42 was trained end-to-end
        seed_dirs=seed_dirs,
        ablations=ablations,
    )
    # Sensitivity dirs are NOT true RNG seeds — annotate
    gate["checks"]["multi_seed"]["honest_note"] = (
        "seed_dirs are iter1/2/3 fusion-family sensitivities under seed=42, "
        "NOT independent RNG multi-seeds. holm_ready may be true numerically "
        "but paper-grade multi-seed still requires retrain seeds=[42,43,44]."
    )
    gate["checks"]["multi_seed"]["paper_grade_multiseed"] = False

    # Do not allow SOTA even if sensitivity mean > bar without paper-grade seeds
    if gate["passed"] and not gate["checks"]["multi_seed"]["paper_grade_multiseed"]:
        gate["passed"] = False
        gate["sota_claim_allowed"] = False
        gate["checks"]["overridden_reason"] = (
            "sensitivity family is not paper-grade multi-seed; refuse SOTA claim"
        )

    out_gate = OUT / "claim_gate.json"
    out_gate.write_text(json.dumps(gate, indent=2))
    # also refresh primary dir gate
    (primary_dir / "claim_gate.json").write_text(json.dumps(gate, indent=2))

    claim_ia = gate["checks"].get("claim_ia_fw_mean")
    status = f"""# Claim status (auto)

**sota_claim_allowed:** `{gate['sota_claim_allowed']}`  
**passed:** `{gate['passed']}`  
**claim IA-Fw mean:** `{claim_ia}`  
**HiGO-R2 bar:** `{BARS['higo_r2']}`  
**internal knn bar:** `{BARS['internal_knn_bar']}`  
**PFA-TV2 knn (disclaimer only):** `{BARS['higo_r2_knn_pfa_tv2']}`

## Ablations (IA-Fw mean)

| Arm | Score |
|---|---|
| full primary (iter3 ref) | {primary:.4f} |
| −knn prior (HPSA-only) | {hpsa_only:.4f} |
| −InterLabelGO+ (hard-bin) | {minus_il:.4f} |
| −LoRA (iter1 frozen) | {minus_lora:.4f} |
| −fusion (knn-only) | {minus_fusion:.4f} |

## Verdict

{"SOTA claim ALLOWED." if gate["sota_claim_allowed"] else "SOTA claim **NOT** allowed. Report numbers honestly; do not package as beating HiGO-R2."}

See `KNN_PARITY_BOUND.md` and `goal.md`.
"""
    (OUT / "CLAIM_STATUS.md").write_text(status)
    print(status, flush=True)
    print(f"[claim_bundle] wrote {out_gate} and {OUT/'CLAIM_STATUS.md'}", flush=True)
    return 0 if gate["passed"] else 1


def np_mean(xs):
    return sum(xs) / max(len(xs), 1)


if __name__ == "__main__":
    raise SystemExit(main())
