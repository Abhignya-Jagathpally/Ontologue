# External Closeout STATUS

- [x] Identify available approved storage (`storage/survey.console.log`)
- [x] External Closeout helper — workstation-built at `Ontologue_External_Closeout/` (official zip absent)
- [x] Prepare 6,112-protein BioReason-Pro 2 (`proteins_extra`/`test`, rev `26c5b0c3…`)
- [x] Execute locked Ontologue inference (`bce-17` on ESM2-650M)
- [x] Matched GO-GPT v2 comparison (published ep75 term sets, binary 1.0 scores)
- [x] GOAlpha storage — selective extract OK (~39G without utils)
- [ ] Execute native GOAlpha — **BLOCKED**: docker.sock permission denied
- [x] Quantify remaining SOTA gap (`gap/summary.json`)

## Descriptive BioReason-Pro 2 Fmax (oracle τ; not locked thresholds)

| Method | BP F | CC F | MF F | mean F |
|---|---:|---:|---:|---:|
| Ontologue `bce-17` | 0.339 | 0.648 | 0.585 | 0.524 |
| GO-GPT ep75 (binary) | 0.430 | 0.707 | 0.660 | 0.599 |

IA-weighted Fmax (`f_w`): Ontologue mean ≈ 0.463; GO-GPT ep75 mean ≈ 0.552.

**External SOTA superiority: NOT ESTABLISHED**  
**Temporal fairness: NOT ESTABLISHED** (Ontologue 2023 historical cut vs UniProt 2026_02 benchmark labels)  
GOAlpha native demo still required for that arm of the closeout.
