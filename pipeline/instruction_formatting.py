"""Instruction-style text-to-text framing for the bidirectional
sequence <-> GO-term task: seq -> GO prediction, and GO -> candidate
sequence/description generation (the GO->seq traceability direction).
"""
from __future__ import annotations

import re

GO_ID_PATTERN = re.compile(r"GO:\d{7}")


def format_seq_to_go_prompt(sequence: str, cfg: dict, known_go_terms: list | None = None) -> str:
    """Build an instruction prompt asking a model to predict GO terms for
    an amino-acid sequence. If known_go_terms is given, they are included
    as already-known context, clearly separated from what is being asked."""
    lines = [
        "You are a protein function prediction assistant.",
        "Given the amino-acid sequence below, predict the Gene Ontology (GO) terms "
        "that annotate its molecular function, biological process, and cellular component.",
        "",
        f"Sequence: {sequence}",
    ]
    if known_go_terms:
        lines += [
            "",
            "Known GO terms already annotated for this sequence (partial knowledge, do not repeat these):",
            ", ".join(known_go_terms),
            "",
            "Predict only the ADDITIONAL GO terms that are still missing.",
        ]
    lines += [
        "",
        "Respond with a list of GO term IDs (format GO:XXXXXXX).",
    ]
    prompt = "\n".join(lines)
    print(f"[instruction_formatting] seq->GO prompt built: {len(prompt)} characters")
    return prompt


def format_go_to_seq_prompt(go_terms: list, cfg: dict) -> str:
    """Build an instruction prompt asking for a candidate sequence (or
    sequence description) consistent with the given GO terms -- the
    reverse, GO->seq traceability direction."""
    lines = [
        "You are a protein design assistant.",
        "Given the Gene Ontology (GO) terms below, propose a candidate amino-acid "
        "sequence (or a detailed sequence description) that would plausibly be "
        "annotated with all of these functions.",
        "",
        "GO terms: " + ", ".join(go_terms),
        "",
        "Respond with a candidate sequence or a precise description of one.",
    ]
    prompt = "\n".join(lines)
    print(f"[instruction_formatting] GO->seq prompt built: {len(prompt)} characters")
    return prompt


def parse_go_response(text: str) -> list:
    """Parse a model's free-text output back into a list of GO term ID
    strings (pattern GO:\\d{7}), deduplicated and order-preserved."""
    matches = GO_ID_PATTERN.findall(text or "")
    seen = []
    for term_id in matches:
        if term_id not in seen:
            seen.append(term_id)
    if not seen:
        print("[instruction_formatting] WARNING: no GO term IDs found in model response")
    else:
        print(f"[instruction_formatting] Parsed {len(seen)} GO term IDs from model response")
    return seen
