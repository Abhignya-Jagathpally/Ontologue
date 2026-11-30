# Phase II site verification

- [x] Package created under `Ontologue_Phase2_Site/` (separate from live PFA webapp)
- [x] Default bind port `7861` (live site convention `7860` undisturbed)
- [x] No `cafa6.webapp` imports in Phase II sources
- [x] Wired to Ontologue_Research contemporary-01 (`dgpro-max`) via `configs/serve.yaml`
- [x] Landing copy states SOTA not established
- [ ] Full GPU predict smoke on workstation (requires diamond + ESM2-650M load)

Unit / HTML smoke:

```bash
cd Ontologue_Phase2_Site && bash scripts/smoke.sh
```
