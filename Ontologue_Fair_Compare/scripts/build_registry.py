#!/usr/bin/env python3
"""Triage bib.txt + goal.md baselines into registry/models.tsv."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIB = Path("/home/aj0486@students.ad.unt.edu/Ontologue/bib.txt")

# Explicit GO-term sequence predictors we may score (or already scored / blocked).
KNOWN = {
    "dgpro-max": ("scored", "contemporary-01 baseline; Tier-0 import", "tier0"),
    "dgpro": ("scored", "neural GO head alone; Tier-0", "tier0"),
    "sharp": ("scored", "homology transfer; Tier-0", "tier0"),
    "embedding": ("scored", "ESM embedding kNN; Tier-0", "tier0"),
    "semantic": ("scored", "definition semantic head; rejected by policy; Tier-0", "tier0"),
    "semantic-shuffled": ("scored", "shuffled-definition control; Tier-0", "tier0"),
    "gogpt-ep75": ("scored", "GO-GPT released ep75 binary; Tier-0", "tier0"),
    "GO-GPT": ("scored", "alias of gogpt-ep75 on this panel", "tier0"),
    "BioReason-Pro": ("blocked", "native full stack not matched-executed; ep75 binary already scored as gogpt-ep75", "blocked"),
    "SPROF-GO": ("reuse_ckpt", "PFA/cafa6/external/SPROF-GO; re-infer on panel FASTA", "tier1"),
    "DeepGOPlus": ("reuse_ckpt", "PFA/cafa6/external/deepgoplus", "tier1"),
    "DeepGO-SE": ("reuse_ckpt", "PFA/cafa6/external/deepgo2", "tier1"),
    "DeepGOZero": ("queued", "weights/repo survey required", "tier2"),
    "DeepGO": ("queued", "legacy; survey deepgoplus path first", "tier2"),
    "InterLabelGO+": ("reuse_ckpt", "Ontologue-PK prior run; tag label_leakage_risk if scored", "tier1"),
    "HiGO-R2": ("reuse_ckpt", "PFA predict_r2 serve stack if data/serve present", "tier1"),
    "TraceGO": ("reuse_ckpt", "Ontologue-PK / ProteinGO checkpoints if recoverable", "tier1"),
    "ProteInfer": ("queued", "use only if ensemble weights cached; else blocked_missing_weights", "tier1"),
    "GOAlpha": ("blocked", "blocked_docker; tarball present, docker.sock denied", "blocked"),
    "ProtBoost": ("blocked", "released models historically unavailable", "blocked"),
    "Naive": ("queued", "term-frequency control on training priors", "tier1"),
    "BLAST-best-hit": ("queued", "best-hit transfer control; reuse DIAMOND refs if available", "tier1"),
    "DIAMONDScore": ("queued", "bitscore-weighted transfer control", "tier1"),
    "TALE": ("queued", "survey weights", "tier2"),
    "TALE+": ("queued", "survey weights", "tier2"),
    "PFresGO": ("queued", "survey weights", "tier2"),
    "TransFew": ("queued", "survey weights", "tier2"),
    "NetGO3.0": ("queued", "network method; may need PPI features out of scope", "tier2"),
    "NetGO 2.0": ("queued", "network method; may need PPI features out of scope", "tier2"),
    "DPFunc": ("queued", "survey weights", "tier2"),
    "PhiGnet": ("queued", "survey weights", "tier2"),
    "SaProt": ("queued", "structure-aware PLM; needs structure channel", "tier2"),
    "CLEAN": ("not_scorable", "EC number task, not GO Fmax panel", "oos"),
    "Prot2Text-V2": ("not_scorable", "free-text descriptions; no GO Fmax protocol", "oos"),
    "ProtGO": ("queued", "multimodal GO; survey released weights", "tier2"),
    "ProtNote": ("not_scorable", "free-text notes", "oos"),
    "ProtNLM": ("queued", "Google ProtNLM; survey access", "tier2"),
    "ProtST": ("not_scorable", "contrastive pretrain; not a GO submitter by itself", "oos"),
    "ProTranslator": ("queued", "zero-shot text; survey", "tier2"),
    "BioTranslator": ("queued", "zero-shot text; survey", "tier2"),
    "ProtGPT2": ("not_scorable", "generative LM; not GO multi-label scorer", "oos"),
    "ProGen2": ("not_scorable", "generative LM", "oos"),
    "scvi-tools": ("not_scorable", "single-cell; wrong task", "oos"),
    "totalVI": ("not_scorable", "single-cell multimodal; wrong task", "oos"),
    "EigenFold": ("not_scorable", "structure diffusion; wrong task", "oos"),
    "PoET-2": ("not_scorable", "not a GO Fmax submitter without adapter", "oos"),
    "ProteinVista": ("not_scorable", "structure/foundation; no GO panel protocol here", "oos"),
    "BIOREASON": ("not_scorable", "DNA-LLM reasoning; wrong input modality for this panel", "oos"),
    "ProtBert": ("not_scorable", "encoder backbone; needs GO head", "oos"),
    "GOLabeler": ("queued", "classical; survey", "tier2"),
    "GOCurator": ("queued", "survey", "tier2"),
    "C-HMCNN": ("queued", "hierarchical multi-label; survey", "tier2"),
    "GOBoost": ("queued", "survey", "tier2"),
    "STAR-GO": ("queued", "survey", "tier2"),
    "S2DA-GO": ("queued", "survey", "tier2"),
    "ProtFun": ("queued", "survey", "tier2"),
    "PU-GO": ("scored", "architecture used inside dgpro neural head; not a separate external submitter here", "note"),
}

NOT_SCORABLE_PATTERNS = [
    r"review",
    r"taxonomy",
    r"CAFA challenge",
    r"ProLong-Bench",
    r"ProMiSE",
    r"Out-of-Distribution",
    r"geneontology\.org",
    r"cdd\.shtml",
    r"EigenFold",
    r"structure prediction",
    r"Language models of protein sequences at the scale of evolution",
]


def extract_names(text: str) -> list[str]:
    names = []
    # Pull parenthetical / leading model-like tokens
    for m in re.finditer(
        r"\b([A-Z][A-Za-z0-9][A-Za-z0-9.+/-]*(?:GO|Fun|Net|Boost|SE|Zero|Plus|NLM|CLIP)?[+]?)(?:\b|\()",
        text,
    ):
        names.append(m.group(1))
    # Also explicit known keys appearing as substrings
    for k in KNOWN:
        if k.lower() in text.lower():
            names.append(k)
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bib", default=str(BIB))
    ap.add_argument("--out", default=str(ROOT / "registry" / "models.tsv"))
    a = ap.parse_args()
    bib = Path(a.bib).read_text(errors="replace")
    found: dict[str, dict] = {}

    # Seed with KNOWN
    for name, (status, reason, tier) in KNOWN.items():
        found[name] = {"method": name, "status": status, "tier": tier, "reason": reason, "source": "seed"}

    # Parse bib lines for additional names
    for line in bib.splitlines():
        line = line.strip()
        if not line:
            continue
        oos = any(re.search(p, line, re.I) for p in NOT_SCORABLE_PATTERNS)
        # Prefer leading token before URL
        head = re.split(r"https?://", line)[0].strip(" \t-–—")
        candidates = []
        # First chunk often "Name. description" or "Name "
        m = re.match(r"^([A-Za-z0-9][A-Za-z0-9.+/-]*(?:\s*[+] )?)", head)
        if m:
            candidates.append(m.group(1).strip())
        candidates += extract_names(head)
        for raw in candidates:
            name = raw.strip().rstrip(".")
            if len(name) < 3 or name.lower() in {"the", "and", "for", "with", "from", "advancing"}:
                continue
            if name in found:
                continue
            if oos:
                found[name] = {
                    "method": name,
                    "status": "not_scorable",
                    "tier": "oos",
                    "reason": "bib context: review/benchmark/structure/non-GO task",
                    "source": "bib",
                }
            else:
                found[name] = {
                    "method": name,
                    "status": "queued",
                    "tier": "tier2",
                    "reason": "named in bib.txt; weights/protocol survey required",
                    "source": "bib",
                }

    # Force seed overrides
    for name, (status, reason, tier) in KNOWN.items():
        found[name] = {"method": name, "status": status, "tier": tier, "reason": reason, "source": "seed"}

    rows = sorted(found.values(), key=lambda r: (r["status"], r["tier"], r["method"].lower()))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        f.write("method\tstatus\ttier\treason\tsource\n")
        for r in rows:
            f.write(f"{r['method']}\t{r['status']}\t{r['tier']}\t{r['reason']}\t{r['source']}\n")
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print(f"[registry] wrote {out} n={len(rows)} counts={counts}", flush=True)


if __name__ == "__main__":
    main()
