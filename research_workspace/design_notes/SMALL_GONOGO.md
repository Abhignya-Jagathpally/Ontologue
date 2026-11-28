# Small go/no-go — PASS (2026-11-25)

Scenario: `python main.py --scenario small` (ESM2-35M frozen + HPSA).
Artifacts: `/mnt/storage/.../runs/phase1_small/`.

## Gate (HIGO_R3_DESIGN §5)

| Criterion | Result |
|---|---|
| Train loss decreasing | Yes (all three namespaces) |
| Val Fw_mean ≥ 0.35 | **0.4334 PASS** |
| MCM active (no parent < child on sample) | `mcm_ok=True` every epoch |
| Homology prior on val | 60–62% rows with non-zero prior (hit_rate 68.7%; among hits prior is dense) |

## Per-namespace val Fmax (HPSA)

| NS | HPSA | mean_pool | knn_transfer |
|---|---|---|---|
| MFO | 0.482 | 0.361 | 0.451 |
| BPO | 0.330 | 0.260 | 0.281 |
| CCO | 0.488 | 0.442 | 0.413 |

No test look on small (selection on val only). Proceed to `full` (ESM2-3B).

## Wave-5 defects addressed in this run

- rare_upweight pos_weight (not inverted effective_num)
- per-namespace Fmax (never max-across-ns)
- protein_id / knn prior wired
- STLE / ForwardHead off metric path
- single `main.py` entrypoint
