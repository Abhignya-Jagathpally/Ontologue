#!/usr/bin/env python3
"""Handle one AGENT_LOOP_TICK_fair_compare: advance queue and launch next runner if idle."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = Path("/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_fair_compare")
PY = Path("/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_unified/venv/bin/python")

RUNNERS = {
    "SPROF-GO": ROOT / "scripts/run_sprof.py",
    "DeepGOPlus": ROOT / "scripts/run_deepgoplus.py",
    "InterLabelGO+": ROOT / "scripts/run_interlabelgo.py",
    "HiGO-R2": ROOT / "scripts/run_higo_r2.py",
    "Naive / BLAST-best-hit / DIAMONDScore": ROOT / "scripts/run_diamond_control.py",
}


def busy() -> bool:
    # Consider SPROF / deepgoplus / etc console pids
    for name in ("sprof_first_pass.pid", "deepgoplus.pid", "deepgose.pid", "higo.pid", "tick.pid"):
        p = WORK / "logs" / name
        if not p.is_file():
            continue
        try:
            pid = int(p.read_text().strip())
        except ValueError:
            continue
        try:
            Path(f"/proc/{pid}").stat()
            return True
        except FileNotFoundError:
            continue
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    py = str(PY if PY.is_file() else sys.executable)
    subprocess.run([py, str(ROOT / "scripts/advance_queue.py")], check=True)
    brief = (ROOT / "verification/NEXT_TICK.md").read_text()
    if "Queue empty" in brief:
        print("[tick] queue empty", flush=True)
        return
    if busy() and not a.force:
        print("[tick] inference already running; skip spawn", flush=True)
        return
    # Parse method name from brief
    method = None
    for line in brief.splitlines():
        if line.startswith("## Target"):
            continue
        if method is None and line.strip() and not line.startswith("#"):
            method = line.split(":")[0].strip()
            break
    runner = RUNNERS.get(method) if method else None
    if not runner or not runner.is_file():
        print(f"[tick] no runner for {method!r}; agent must handle manually", flush=True)
        return
    log = WORK / "logs" / f"tick_{method.replace(' ', '_').replace('/', '_')}.console.log"
    proc = subprocess.Popen(
        [py, "-u", str(runner), "--config", str(ROOT / "configs/panel.yaml")],
        stdout=log.open("w"),
        stderr=subprocess.STDOUT,
        cwd=str(ROOT),
    )
    (WORK / "logs" / "tick.pid").write_text(str(proc.pid))
    print(f"[tick] spawned {method} pid={proc.pid} log={log}", flush=True)


if __name__ == "__main__":
    main()
