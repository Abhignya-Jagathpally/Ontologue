# Ontologue-GOAlpha

Homology-gated multi-evidence predictor for Gene Ontology terms.

```
identity high (dense)  -> homology scores          (HiGO-style knn floor)
identity mid           -> IdentityWeightedFusion(homology, sequence)
identity blind/no-hit  -> sequence ⊔ domain ⊔ neighbor transfer (FAISS HNSW)
optional               -> ScalarLTR over the three arms (dense still gated)
```

This package is the **proposed model**. Published bars, multi-metric boards, and
ablations live next door in `../comparisons/`.

## Install / use

```bash
source /mnt/storage/.../ontologue_phase1/venv/bin/activate
cd Ontologue-v2
python -c "from ontologue_goalpha import EvidenceRouter; print(EvidenceRouter)"
python scripts/run_goalpha_package.py
```

## Layout

```
ontologue_goalpha/
  model/
    base.py      ScoreMatrix, EvidenceArm, IdentityBinning
    arms.py      MatrixArm, DomainEvidenceArm, NeighborTransferArm
    fusion.py    IdentityWeightedFusion
    router.py    EvidenceRouter          <-- proposed model
    ltr.py       ScalarLTR
  rag/
    faiss_index.py   ESM pooled HNSW (RAPM-lite)
    go_text.py       GO-def TF-IDF or dense FAISS
```

## Design notes

- Dense bins never leave the homology floor (kill criterion: ge80 drop ≤ 0.005).
- Blind lift is pre-registered (IA-Fw δ ≥ +0.05 vs homology alone).
- Neighbor transfer uses train-only annotations (time-cut; no test leakage).
- Literature lineage (InterLabelGO+, InterPro2GO, RAPM, HiGO-R2) is cited in
  docs; public class names follow the model flow, not paper acronyms.
