# Infra Readiness Report

Generated: 2026-11-24 (fresh run, all commands executed live in this session)

## 1. mmseqs2 on PATH — PASS

Checked for the pre-built binary first:

```
$ ls -la /mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/bin/mmseqs/bin/mmseqs
-rwxr-xr-x 1 aj0486@students.ad.unt.edu aj0486@students.ad.unt.edu 24264160 Nov 18 06:34 .../bin/mmseqs/bin/mmseqs
```

Binary was already present, so `scripts/install_mmseqs.sh` was not re-run (its own idempotency check would have short-circuited anyway). Found `scripts/env.sh` in the project:

```
#!/usr/bin/env bash
STORE="/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1"
export PATH="$STORE/bin/mmseqs/bin:$PATH"
export PIP_CACHE_DIR="$STORE/pip_cache"
source "$STORE/venv/bin/activate"
echo "[env] venv active: $(which python)"
echo "[env] mmseqs: $(which mmseqs)"
```

Sourced it and verified:

```
$ source /home/aj0486@students.ad.unt.edu/Ontologue/scripts/env.sh
[env] venv active: /mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/venv/bin/python
[env] mmseqs: /mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/bin/mmseqs/bin/mmseqs

$ mmseqs version
ab57c0b9cd8893f1063e391c94cc845a3179bab1
```

(Note: `mmseqs version` normally prints a git-commit-hash-style version string — this is expected upstream behavior, not an error.)

**Confirmed binary path:** `/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/bin/mmseqs/bin/mmseqs`
**Confirmed version string:** `ab57c0b9cd8893f1063e391c94cc845a3179bab1`

Note: `scripts/env.sh` also activates a separate venv at `/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/venv` (distinct from the `venv/` directory inside the `Ontologue/` project root used in Task 3 below — these are two different, independently-populated virtualenvs; not a symlink).

## 2. DIAMOND — PASS (binary-tarball path)

Checked for conda/mamba first, per instructions:

```
$ which conda; echo $?
1
$ which mamba; echo $?
1
```

Neither conda nor mamba is available on this machine, so the `conda install -c bioconda diamond -y` path was skipped (not attempted, since the prerequisite tool is absent).

Fell back to a direct static-binary download from the official DIAMOND repo (`bbuchfink/diamond`; the repo named in the task instructions, `bbuteri/diamond`, does not exist — the correct official upstream is `bbuchfink/diamond`), following the same pattern as `scripts/install_mmseqs.sh` (GitHub releases, static Linux tarball):

```
$ curl -sL https://api.github.com/repos/bbuchfink/diamond/releases/latest
...
"tag_name": "v2.2.9"
"browser_download_url": "https://github.com/bbuchfink/diamond/releases/download/v2.2.9/diamond-linux64.tar.gz"
```

Downloaded and extracted into the storage path (not the home filesystem):

```
$ mkdir -p /mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/bin/diamond
$ curl -fL -o diamond-linux64.tar.gz "https://github.com/bbuchfink/diamond/releases/download/v2.2.9/diamond-linux64.tar.gz"
  (10.8M downloaded)
$ tar -xzf diamond-linux64.tar.gz -C /mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/bin/diamond
$ /mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/bin/diamond/diamond version
diamond version 2.2.9
```

**Confirmed binary path:** `/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/bin/diamond/diamond`
**Confirmed version:** `diamond version 2.2.9`

This binary is not yet wired onto PATH via `scripts/env.sh` (that file was not edited, per instructions not to modify things outside this report). If the project wants `diamond` on PATH by default, `scripts/env.sh` would need a line like `export PATH="$STORE/bin/diamond:$PATH"` added in a follow-up — flagging this, not doing it here since it's outside the explicit task list.

## 3. cafaeval pip package — PASS

Checked for a `venv/` directory in the project root (per instructions) — found one (distinct from the storage venv referenced by `scripts/env.sh` in Task 1):

```
$ ls -la /home/aj0486@students.ad.unt.edu/Ontologue/venv
drwxrwxr-x ... bin
-rw-rw-r-- ... pyvenv.cfg
drwxrwxr-x ... lib
drwxrwxr-x ... share
drwxrwxr-x ... source_docs
```

Installed into this venv:

```
$ cd /home/aj0486@students.ad.unt.edu/Ontologue
$ venv/bin/pip install cafaeval
Collecting cafaeval
  Downloading cafaeval-1.3.0-py3-none-any.whl.metadata (56 kB)
Requirement already satisfied: pandas, matplotlib, numpy, ...
Downloading cafaeval-1.3.0-py3-none-any.whl (69 kB)
Installing collected packages: cafaeval
Successfully installed cafaeval-1.3.0
```

Verified import:

```
$ venv/bin/python3 -c "import cafaeval; print(cafaeval.__file__)"
/home/aj0486@students.ad.unt.edu/Ontologue/venv/lib/python3.12/site-packages/cafaeval/__init__.py
```

**Confirmed:** cafaeval 1.3.0 installed and importable in `/home/aj0486@students.ad.unt.edu/Ontologue/venv`.

## 4. GO OBO file — PASS

Ran the fetch script:

```
$ bash /home/aj0486@students.ad.unt.edu/Ontologue/scripts/fetch_go_obo.sh
[fetch_go_obo] downloading http://purl.obolibrary.org/obo/go/go-basic.obo -> .../go/go-basic.obo via curl
100 30.7M  100 30.7M    0     0  41.4M      0 --:--:-- --:--:-- --:--:-- 79.2M
[fetch_go_obo] file path: /mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/go/go-basic.obo
[fetch_go_obo] file size: 31M
```

Verified file integrity:

```
$ ls -la /mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/go/go-basic.obo
-rw-rw-r-- 1 aj0486@students.ad.unt.edu aj0486@students.ad.unt.edu 32227785 Nov 24 23:29 go-basic.obo

$ head -5 go-basic.obo
format-version: 1.2
data-version: releases/2026-07-26
subsetdef: chebi_ph7_3 "Rhea list of ChEBI terms representing the major species at pH 7.3."
subsetdef: gocheck_do_not_annotate "Term not to be used for direct annotation"
subsetdef: gocheck_obsoletion_candidate "Terms planned for obsoletion"

$ grep -c "^\[Term\]" go-basic.obo
48340
```

File size: **32,227,785 bytes (~31 MB)**. Term count: **48,340 `[Term]` blocks**. Starts with a valid `format-version:` OBO header — this is a real, non-truncated OBO file.

**Config cross-check:**

```
$ grep -n "obo_path" configs/phase1.yaml
32:  obo_path: /mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/go/go-basic.obo
```

This matches the fetched file path exactly (`configs/phase1.yaml` was only read, not edited).

## 5. Fresh GPU/disk snapshot — PASS

```
$ nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv
index, memory.used [MiB], memory.total [MiB], utilization.gpu [%]
0, 4 MiB, 95830 MiB, 0 %
1, 4 MiB, 95830 MiB, 0 %
```

Both H100 GPUs (0 and 1) are visible, essentially idle (4 MiB used of ~95.8 GB each, 0% utilization) — both are available for use right now.

```
$ df -h / /mnt/storage/home/aj0486@students.ad.unt.edu
Filesystem                         Size  Used Avail Use% Mounted on
/dev/mapper/ubuntu--vg-ubuntu--lv  1.4T  1.3T  7.4G 100% /
/dev/mapper/storage-storage        7.0T  2.7T  4.0T  41% /mnt/storage
```

Home filesystem (`/`) is at 100% with only 7.4G free — confirms the known constraint; all new installs in this session (mmseqs2 binary already there, DIAMOND, GO OBO) were correctly placed on `/mnt/storage` (4.0T free, 41% used), not on `/`.

---

## Summary

| # | Task | Status |
|---|------|--------|
| 1 | mmseqs2 on PATH | PASS |
| 2 | DIAMOND install | PASS |
| 3 | cafaeval pip package | PASS |
| 4 | GO OBO file | PASS |
| 5 | Fresh GPU/disk snapshot | PASS |

All READY criteria met: mmseqs confirmed working, go-basic.obo valid (32MB, 48,340 terms, path matches config), cafaeval importable, GPUs idle and available, disk usable (storage path has 4.0T free; home `/` is full but all heavy artifacts are correctly routed to `/mnt/storage`). DIAMOND (nice-to-have) also succeeded via the static-binary fallback path.

infra_gate: READY
