#!/usr/bin/env python3
"""Pick the next unchecked Tier-1 QUEUE item and write a tick brief for agents."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "QUEUE.md"


def next_item(text: str) -> str | None:
    in_next = False
    for line in text.splitlines():
        if line.startswith("## Next"):
            in_next = True
            continue
        if in_next and line.startswith("## "):
            break
        if in_next:
            m = re.match(r"\d+\.\s+\[\s\]\s+\*\*([^*]+)\*\*\s+[—-]\s+(.*)", line)
            if m:
                return f"{m.group(1).strip()}: {m.group(2).strip()}"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    a = ap.parse_args()
    text = QUEUE.read_text()
    nxt = next_item(text)
    brief = ROOT / "verification" / "NEXT_TICK.md"
    brief.parent.mkdir(parents=True, exist_ok=True)
    if not nxt:
        brief.write_text("# Next tick\n\nQueue empty of runnable unchecked Tier-1 items.\n")
        print("[advance] queue empty", flush=True)
        return
    brief.write_text(
        f"""# Next tick

## Target
{nxt}

## Instructions for agent
1. Work only under Ontologue_Fair_Compare and /mnt/storage/.../ontologue_fair_compare
2. Do not modify Ontologue_Research
3. Reuse existing checkpoints/weights; do not train from scratch
4. Infer on frozen panel queries from configs/panel.yaml
5. Write predictions TSV (protein\\tGO\\tscore) under work_root/predictions/
6. Run: python scripts/score_tsv.py --config configs/panel.yaml --pred <tsv> --method <name>
7. Run: python scripts/update_leaderboard.py --config configs/panel.yaml
8. Mark the QUEUE.md item [x] or move to Blocked with reason
9. Respect CLAIM_BOUNDARY.md (SOTA false; tag leakage if InterLabelGO+)
"""
    )
    print(f"[advance] next = {nxt}", flush=True)


if __name__ == "__main__":
    main()
