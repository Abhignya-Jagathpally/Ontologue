# Claim boundary — Fair GO Compare

- Panel: Ontologue_Research `contemporary-01` BioReason-Pro 2 external diagnostic (n=6,112).
- Evaluator: same OBO + historical locked IA + `cafaeval` flags as that run.
- `dgpro-max` is the baseline to beat **on this panel only**.
- **SOTA established: false** unless (a) an untouched temporal cohort and (b) verified IA/ontology parity with published BioReason-Pro 2 / CAFA6 resources are both satisfied. This harness does not claim either.
- Prediction TSVs are evaluation inputs only. No training on panel truth.
- Methods with known label leakage risk (e.g. InterLabelGO+) may be scored but must be tagged; they are not fair SOTA competitors.
- GOAlpha remains `blocked_docker` until a non-Docker execution path exists. Do not fabricate predictions.
- Free-text / structure-only / DNA-LLM entries from `bib.txt` are `not_scorable` on this Fmax panel.
- This package lives **outside** `Ontologue_Research` and must not modify that tree.
