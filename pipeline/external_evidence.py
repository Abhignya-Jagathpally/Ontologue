"""Attach external per-protein evidence columns to loaded rows.

Flat function module (no classes), print-instrumented per this project's
style (see pipeline/config.py, main.py). This module does NOT fetch anything
from an external API itself -- see ectended_Data_Table.txt for the proposed
columns and research_workspace/GUARDRAILS.md for what has already been tried
and found to have no signal in the two prior repos (PFA, Ontologue-PK):

  - InterPro domain IDs / formatted text and PPI partner info are already
    present as native columns on some upstream HF datasets (wanglab's
    gogpt-training-data / bioreason-pro-sft-reasoning-data). This module just
    passes those through and normalizes their type -- it does not re-derive
    them from an API call.
  - residue_conservation_scores (ConSurf/MSA-derived) is DEFERRED: real
    per-protein compute, out of scope for this wave.
  - residue_contact_map / residue_distance_matrix are BLOCKED, not merely
    deferred: GUARDRAILS.md records contact maps and the ProstT5 structure
    channel as scoring below a shuffle control in two prior repos.
  - active_site_positions / ligand_binding_residues (M-CSA/BioLiP2) are
    DEFERRED: no existing column in the loaded HF datasets and no fetch code
    exists in this repo yet, but flagged as the most promising unbuilt item.

Call `attach_external_evidence(rows, cfg)` once per row-list, after data
loading, before the rows are consumed by downstream feature extraction.
"""
from __future__ import annotations

_DEFERRED_CONSERVATION_MSG = (
    "[external_evidence] residue_conservation_scores: DEFERRED, not computed "
    "this wave -- would require running MSAs through ConSurf per protein, new "
    "per-protein compute out of scope for Phase I; see ectended_Data_Table.txt proposal."
)
_BLOCKED_STRUCTURE_MSG = (
    "[external_evidence] residue_contact_map/residue_distance_matrix: BLOCKED "
    "-- GUARDRAILS.md records contact maps and the ProstT5 structure channel as "
    "NO SIGNAL (scored below shuffle control) in two prior repos; not "
    "re-attempting without new justification."
)
_DEFERRED_SITES_MSG = (
    "[external_evidence] active_site_positions/ligand_binding_residues: "
    "DEFERRED -- no existing column in the loaded HF datasets and no M-CSA/"
    "BioLiP2 fetch exists in this repo; this is the one ectended_Data_Table.txt "
    "item plausibly worth a dedicated follow-up (goal.md allows auxiliary, "
    "non-label-revealing supervision), scoped as a future ticket, not built here."
)


def _normalize_interpro_ids(value):
    """Coerce an interpro_ids field into a plain list.

    Handles: already-a-list (kept as-is), a comma-separated string (split and
    stripped), None/missing (empty list), or any other scalar (wrapped in a
    single-element list defensively rather than raising).
    """
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        return [tok.strip() for tok in stripped.split(",") if tok.strip()]
    return [value]


def _attach_row_evidence(row: dict) -> dict:
    """Normalize InterPro/PPI keys on one row; fill the deferred/blocked keys.

    InterPro/PPI fields that are already present are passed through
    unchanged (only interpro_ids is type-normalized to a list); fields
    missing entirely are set to an explicit None/[] rather than left absent.
    """
    row["interpro_ids"] = _normalize_interpro_ids(row.get("interpro_ids"))
    row["interpro_formatted"] = row.get("interpro_formatted")
    row["ppi_formatted"] = row.get("ppi_formatted")

    # DEFERRED (conservation), BLOCKED (structure), DEFERRED (sites) -- see
    # the module-level print lines in attach_external_evidence for why.
    row["conservation_scores"] = None
    row["contact_map"] = None
    row["distance_matrix"] = None
    row["active_site_positions"] = None
    row["ligand_binding_residues"] = None
    return row


def attach_external_evidence(rows: list[dict], cfg: dict) -> list[dict]:
    """Attach/normalize external-evidence columns on every row, in place.

    `cfg` is accepted for API symmetry with the rest of the pipeline (e.g.
    data_preprocessing.clean_and_split(raw, cfg)) but no evidence-specific
    config keys are read this wave -- every row gets the same treatment.

    Guarantees every row ends up with the keys: interpro_ids,
    interpro_formatted, ppi_formatted, conservation_scores, contact_map,
    distance_matrix, active_site_positions, ligand_binding_residues.
    Returns the same `rows` list (mutated in place) for convenience.
    """
    print(_DEFERRED_CONSERVATION_MSG)
    print(_BLOCKED_STRUCTURE_MSG)
    print(_DEFERRED_SITES_MSG)

    for row in rows:
        _attach_row_evidence(row)

    print(f"[external_evidence] rows processed: {len(rows)}")
    summarize_evidence_coverage(rows)
    return rows


def summarize_evidence_coverage(rows: list[dict]) -> dict:
    """Count rows with non-empty InterPro vs PPI evidence; print + return the summary.

    InterPro evidence = non-empty interpro_ids list OR a truthy
    interpro_formatted value. PPI evidence = a truthy ppi_formatted value.
    """
    total = len(rows)
    n_interpro = sum(
        1 for r in rows if r.get("interpro_ids") or r.get("interpro_formatted")
    )
    n_ppi = sum(1 for r in rows if r.get("ppi_formatted"))
    summary = {
        "total_rows": total,
        "rows_with_interpro_evidence": n_interpro,
        "rows_with_ppi_evidence": n_ppi,
    }
    print(f"[external_evidence] evidence coverage: {summary}")
    return summary
