"""FASTA parsing and validation for the Phase II site (self-contained)."""
from __future__ import annotations

import re

ALPHABET = set("ACDEFGHIKLMNPQRSTVWYXBZUO")
OX_RE = re.compile(r"(?:^|\s)OX=(\d+)\b")


def parse_fasta(text: str, default_taxon: int | None = None) -> list[dict]:
    text = (text or "").strip()
    if not text:
        return []
    records: list[dict] = []
    if not text.startswith(">"):
        seq = "".join(text.split()).upper().rstrip("*")
        return [{"id": "query", "seq": seq, "taxon": default_taxon}]
    cur_id, cur_tax, chunks = None, default_taxon, []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur_id is not None:
                records.append({"id": cur_id, "seq": "".join(chunks).upper().rstrip("*"), "taxon": cur_tax})
            header = line[1:].strip()
            cur_id = (header.split()[0] if header else f"seq{len(records)+1}")
            m = OX_RE.search(header)
            cur_tax = int(m.group(1)) if m else default_taxon
            chunks = []
        else:
            chunks.append("".join(line.split()))
    if cur_id is not None:
        records.append({"id": cur_id, "seq": "".join(chunks).upper().rstrip("*"), "taxon": cur_tax})
    return records


def validate(records: list[dict], max_seqs: int, max_len: int) -> list[str]:
    errs: list[str] = []
    if not records:
        errs.append("paste a protein sequence or FASTA")
        return errs
    if len(records) > max_seqs:
        errs.append(f"at most {max_seqs} sequences per request (got {len(records)})")
    seen = set()
    for r in records:
        pid, seq = r["id"], r["seq"]
        if not pid:
            errs.append("empty FASTA id")
        elif pid in seen:
            errs.append(f"duplicate id {pid!r}")
        seen.add(pid)
        if not seq:
            errs.append(f"{pid}: empty sequence")
            continue
        if len(seq) > max_len:
            errs.append(f"{pid}: {len(seq):,} residues exceeds limit {max_len:,}")
        bad = sorted(set(seq) - ALPHABET)
        if bad:
            errs.append(f"{pid}: invalid residues {''.join(bad)}")
    return errs


def identity_bin(pident: float) -> str:
    if pident < 0:
        return "no match"
    if pident >= 95:
        return "95%+"
    if pident >= 80:
        return "80-95%"
    if pident >= 50:
        return "50-80%"
    if pident >= 30:
        return "30-50%"
    return "<30%"
