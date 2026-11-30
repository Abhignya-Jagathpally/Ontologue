# TraceGO — fair panel status

**Status:** `blocked_panel_mismatch` (confirmed)  
**Panel:** `contemporary-01-bioreason2-historical-IA` (n=6,112)  
**Leakage tag:** n/a (unscored). Note: 130 panel IDs sit in TraceGO **train** split of the local bundle — any naive remapping of train-overlapping preds would be `label_leakage_risk`.

## Verdict

No fair inference path emits a CAFA TSV for **all 6,112** panel IDs without training on panel truth or inventing scores.

## Evidence

### 1. Ontologue-PK `e3_tracedecoder_*` (forecast MF path)
- Protocol is forecast-val (n=316), not the contemporary panel.
- Example preds (`e3_tracedecoder_forecast_full_cafaeval/tracego_full_unseeded`): 316 proteins, 930 GO terms; **panel overlap = 0**.
- Cannot remap to 6,112 IDs.

### 2. Full GO TraceGO / ProteinGO checkpoints (local)
- Code: `PFA/tracego` (+ `ontologue_unified/upstream/ProteinGO`); weights under `PFA/tracego/runs/full/` (`dec_curriculum`, `dec_anchor`, encoders, evidence caches).
- `tracego.eval.predict` is **bench-bound** (`tv` / `test` / `fr24p` / `tvr`) via `Bundle` — no arbitrary-FASTA / panel CLI.
- Bundle ∩ panel = 3,955 IDs; **2,309 panel IDs absent** from the TraceGO protein table.
- Existing `pred_fr24p_mix.npz` covers only **2,525** panel IDs (FR24-P subset), not the full panel.
- ProteinGO README: `runs/` weights are gitignored; no public HF/Zenodo release of a panel-agnostic TraceGO checkpoint found in-tree.

### 3. Why not partial remap
Scoring a 2,525-ID subset would violate the frozen-panel contract (same query IDs). Filling the rest would require new embedding + retrieval against train refs (engineering / potential train-label leakage for the 130 overlap), not a released fair path.

## Assets checked (read-only)
- `/home/aj0486@students.ad.unt.edu/PFA/tracego/runs/full/`
- `/home/aj0486@students.ad.unt.edu/Ontologue-PK/runs/e3_tracedecoder_*`
- `/mnt/storage/.../ontologue_unified/upstream/ProteinGO`

## Predictions / metrics
None. No fabricated TSV. `Ontologue_Research/` not edited.
