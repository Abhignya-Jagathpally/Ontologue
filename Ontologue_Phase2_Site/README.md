# Ontologue Phase II site (Research model)

Duplicate of the hosted Ontologue website UX, **without modifying the live HiGO-R2 app**, wired to the locked **Ontologue_Research** contemporary predictor (`dgpro-max` from `contemporary-01`).

**SOTA is not established.** This is a serving surface over the Phase I research package, not a new ranking claim.

## What this is / is not

| | |
|---|---|
| **Is** | FastAPI landing page + `/predict` + `/api/predict` + TSV download, default port **7861** |
| **Is** | Ontologue_Research contemporary ESM2-650M + DIAMOND sharp transfer + hierarchy closure |
| **Is not** | An edit to `PFA/.../cafa6/webapp.py` or whatever process already serves port 7860 |
| **Is not** | A SOTA announcement; BioReason-Pro 2 numbers on the page are descriptive diagnostics |

`Ontologue_Site_Stage/` in this repo is an unrelated residue-site training helper. Do not confuse it with this website package.

## Prerequisites

Use the same Python environment that successfully ran Ontologue_Research / competitive ESM650 (PyTorch, transformers, datasets, diamond on `PATH`). Then:

```bash
pip install -r requirements.txt   # fastapi, uvicorn, pydantic
```

Confirm artifacts exist (defaults in `configs/serve.yaml`):

- `Ontologue_Research/` source
- `.../ontologue_research/runs/contemporary-01/{prepared,features,fit,policy_lock.json}`
- `Ontologue_Unified/configs/competitive_local.yaml`

## Run (does not touch the live site)

```bash
cd Ontologue_Phase2_Site
bash scripts/run.sh
# open http://127.0.0.1:7861
```

Overrides:

```bash
HOST=127.0.0.1 PORT=7861 DEVICE=cuda bash scripts/run.sh
# or CPU-only diagnostics:
DEVICE=cpu bash scripts/run.sh configs/serve.yaml
```

SSH tunnel from a laptop (same pattern as the original serving docs):

```bash
ssh -N -L 7861:127.0.0.1:7861 user@server
```

## API

```bash
curl -s http://127.0.0.1:7861/health
curl -s -H 'Content-Type: application/json' \
  -d '{"fasta":">q1 OX=9606\nMTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQE","min_score":0.2}' \
  http://127.0.0.1:7861/api/predict
```

## Smoke (no GPU load)

```bash
bash scripts/smoke.sh
```

## Historical track (optional)

Set `track: historical` in `configs/serve.yaml` and fill `competitive_config`, `prepared`, `fit`, `cache`, and `policy_lock` (e.g. `final-01/policy_lock.json`). Contemporary remains the default “latest” Ontologue_Research model.

## Claim boundary

Copied from Ontologue_Research STATUS/SUMMARY:

- Contemporary winner: `dgpro-max` (semantic rejected)
- External diagnostic IA-Fmax ≈ 0.656 vs GO-GPT ep75 binary ≈ 0.619 under historical IA
- Independent temporal confirmation and matched native comparator execution still required
- Phase II must not disturb the original hosted website — this package uses a separate tree and default port
