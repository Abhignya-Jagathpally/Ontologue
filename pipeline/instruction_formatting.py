"""Instruction-style text-to-text framing for the bidirectional
sequence <-> GO-term task: seq -> GO prediction, and GO -> candidate
sequence/description generation (the GO->seq traceability direction).
"""
from __future__ import annotations

import re

GO_ID_PATTERN = re.compile(r"GO:\d{7}")

_MAX_PARENTS_SHOWN = 3


def _render_go_term(term_id: str, go_graph: dict | None) -> str:
    """Render a bare GO id, or "GO:XXXXXXX (name)" when go_graph has a name
    for it. With go_graph=None (the default), this is byte-identical to the
    bare id -- today's behavior is preserved exactly."""
    if not go_graph:
        return term_id
    name = go_graph.get("names", {}).get(term_id)
    if not name:
        return term_id
    return f"{term_id} ({name})"


def _render_go_term_with_parents(term_id: str, go_graph: dict | None) -> str:
    """Render a GO term (see _render_go_term) and append up to
    _MAX_PARENTS_SHOWN immediate parent names for hierarchy context, when
    go_graph is provided. A truncation note is printed if there were more
    parents than the cap allows."""
    rendered = _render_go_term(term_id, go_graph)
    if not go_graph:
        return rendered
    parent_ids = go_graph.get("parents", {}).get(term_id, [])
    if not parent_ids:
        return rendered
    names = go_graph.get("names", {})
    shown_parent_ids = parent_ids[:_MAX_PARENTS_SHOWN]
    if len(parent_ids) > _MAX_PARENTS_SHOWN:
        print(
            f"[instruction_formatting] {term_id} has {len(parent_ids)} parents, "
            f"showing only {_MAX_PARENTS_SHOWN} for prompt brevity"
        )
    parent_names = [names.get(pid, pid) for pid in shown_parent_ids]
    return f"{rendered} [parents: {', '.join(parent_names)}]"


def format_seq_to_go_prompt(
    sequence: str,
    cfg: dict,
    known_go_terms: list | None = None,
    go_graph: dict | None = None,
    retrieved_context: list | None = None,
) -> str:
    """Build an instruction prompt asking a model to predict GO terms for
    an amino-acid sequence. If known_go_terms is given, they are included
    as already-known context, clearly separated from what is being asked.

    retrieved_context (prompt-level RAG ablation, scripts/ablation_rag_
    forward_head.py): GO ids annotated on a DIFFERENT, homologous protein
    (this row's best sequence-identity hit), not this row's own known
    labels -- deliberately rendered in its own section with "for reference
    only" framing so it reads as a hint, not ground truth, and is never
    confused with known_go_terms (this row's own partial, true labels).
    None (the default) is byte-identical to pre-RAG behavior.

    If go_graph is given, known_go_terms are rendered as "GO:XXXXXXX (name)"
    with up to 3 immediate parent names for hierarchy context. With
    go_graph=None (the default), output is byte-identical to bare-ID-only
    behavior."""
    lines = [
        "You are a protein function prediction assistant.",
        "Given the amino-acid sequence below, predict the Gene Ontology (GO) terms "
        "that annotate its molecular function, biological process, and cellular component.",
        "",
        f"Sequence: {sequence}",
    ]
    if retrieved_context:
        rendered_context = [_render_go_term(t, go_graph) for t in retrieved_context]
        lines += [
            "",
            "For reference only (NOT this protein's own annotation): a sequence-similarity "
            "search found a homologous protein annotated with these GO terms. Use this only "
            "as a hint -- the true answer may differ:",
            ", ".join(rendered_context),
        ]
    if known_go_terms:
        rendered_terms = [_render_go_term_with_parents(t, go_graph) for t in known_go_terms]
        lines += [
            "",
            "Known GO terms already annotated for this sequence (partial knowledge, do not repeat these):",
            ", ".join(rendered_terms),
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


def format_go_to_seq_prompt(go_terms: list, cfg: dict, go_graph: dict | None = None) -> str:
    """Build an instruction prompt asking for a candidate sequence (or
    sequence description) consistent with the given GO terms -- the
    reverse, GO->seq traceability direction.

    If go_graph is given, go_terms are rendered as "GO:XXXXXXX (name)". With
    go_graph=None (the default), output is byte-identical to bare-ID-only
    behavior."""
    rendered_terms = [_render_go_term(t, go_graph) for t in go_terms]
    lines = [
        "You are a protein design assistant.",
        "Given the Gene Ontology (GO) terms below, propose a candidate amino-acid "
        "sequence (or a detailed sequence description) that would plausibly be "
        "annotated with all of these functions.",
        "",
        "GO terms: " + ", ".join(rendered_terms),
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
