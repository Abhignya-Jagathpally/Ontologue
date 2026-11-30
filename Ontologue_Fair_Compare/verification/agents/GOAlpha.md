# GOAlpha

Status: **blocked_docker** (not scored).

- Selective extract ready: `/mnt/storage/.../ontologue_fair_compare/goalpha_extract/CAFA6_model` (`anno`/`data`/`model` present; `utils`/InterProScan omitted for quota).
- Docker: `docker.sock` permission denied.
- Apptainer: SIF can build; `exec` fails (setgroups/userns).
- No predictions fabricated.

Next: setuid/subuid Apptainer, Docker group, or native micromamba + BLAST + Foldseek, then score on frozen panel.
