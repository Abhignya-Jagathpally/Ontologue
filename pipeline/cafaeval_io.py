"""CAFA / cafaeval I/O helpers.

Ported (re-flattened to plain module-level functions, this repo's
print-banner style) from Ontologue-PK/ontologue/cafaeval_io.py. These
functions write prediction/ground-truth/Information-Accretion files in the
format the real `cafaeval` CLI/package expects:

  cafaeval go-basic.obo preds_dir/ ground_truth.tsv \\
    -ia IA.txt -prop max -norm cafa -th_step 0.001 -out_dir results/

and parse its `evaluation_all.tsv` output for the real, IA-weighted
Fmax/Smin -- as opposed to pipeline/evaluate.py's hand-rolled
`compute_fmax`/`compute_smin`, which are direct-Python approximations kept
around for when no real GO OBO is configured.

This module is intentionally self-contained: no imports from
Ontologue-PK's own class hierarchy, no Scorer class -- just plain functions
operating on dicts/arrays/file paths, so pipeline/evaluate.py can call the
real `cafaeval` scorer without taking on a dependency on that sibling
project.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------

def write_cafa_prediction_dir(
    accessions: Sequence[str],
    go_ids: Sequence[str],
    scores: np.ndarray,
    out_dir: str | Path,
    min_score: float = 0.01,
    top_k: int = 1500,
) -> Path:
    """Write cafaeval-compatible predictions.

    The `cafaeval` CLI's pred_parser expects whitespace-separated triples
    `protein_id  GO_ID  score`, evaluating every file under `out_dir` as
    one submission. We therefore write a single `predictions.tsv` (not one
    file per protein with GO\\tscore only).

    scores: (N, T) float matrix, rows aligned to `accessions`, columns
    aligned to `go_ids`.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scores = np.asarray(scores, dtype=np.float64)
    assert scores.shape == (len(accessions), len(go_ids)), (
        f"[cafaeval_io] write_cafa_prediction_dir: scores.shape={scores.shape} does not match "
        f"(len(accessions)={len(accessions)}, len(go_ids)={len(go_ids)})"
    )
    print(
        f"[cafaeval_io] Writing preds N={len(accessions)} T={len(go_ids)} -> {out_dir}",
        flush=True,
    )
    # Clear stale files from an earlier export in this same directory.
    for stale in out_dir.iterdir():
        if stale.is_file():
            stale.unlink()
    lines: List[str] = []
    for i, acc in enumerate(accessions):
        row = scores[i]
        order = np.argsort(-row)
        n_written = 0
        for j in order:
            if n_written >= top_k:
                break
            s = float(row[j])
            if s < min_score:
                break
            lines.append(f"{acc}\t{go_ids[j]}\t{s:.3f}\n")
            n_written += 1
    pred_path = out_dir / "predictions.tsv"
    pred_path.write_text("".join(lines))
    print(f"[cafaeval_io] Wrote {pred_path.name} n_lines={len(lines)}", flush=True)
    return out_dir


def write_ground_truth_tsv(
    accessions: Sequence[str],
    go_ids: Sequence[str],
    Y: np.ndarray,
    path: str | Path,
) -> Path:
    """CAFA ground-truth TSV: protein\\tGO_ID (positive labels only)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Y = np.asarray(Y)
    lines = []
    for i, acc in enumerate(accessions):
        for j in np.where(Y[i] > 0.5)[0]:
            lines.append(f"{acc}\t{go_ids[j]}\n")
    path.write_text("".join(lines))
    print(f"[cafaeval_io] Wrote ground truth n_lines={len(lines)} -> {path}", flush=True)
    return path


def write_ia_table(
    go_ids: Sequence[str],
    prevalence: np.ndarray,
    path: str | Path,
) -> Path:
    """IA(t) = -log2(p) from *training* prevalence only (never test)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    p = np.clip(np.asarray(prevalence, dtype=np.float64), 1e-6, 1.0)
    ia = -np.log2(p)
    lines = [f"{g}\t{v:.6f}\n" for g, v in zip(go_ids, ia)]
    path.write_text("".join(lines))
    print(f"[cafaeval_io] Wrote IA table T={len(go_ids)} -> {path}", flush=True)
    return path


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

def parse_fmax_ia(table_text: str) -> Dict[str, Optional[float]]:
    """Parse cafaeval's evaluation_all.tsv for best F, IA-weighted F (f_w),
    and Smin.

    Smin is reported two ways because they answer different questions:
    - `smin` (CAFA-official, from column `s_w`): semantic distance where
      each false negative/false positive is weighted by that GO term's
      Information Accretion (IA) -- missing a rare, specific term costs
      more than missing a common, shallow one. This is the number that is
      comparable to literature Smin values (DeepGO-SE, SPROF-GO, etc.),
      which are always IA-weighted.
    - `smin_unweighted` (from column `s`): every term counts equally
      regardless of specificity. Kept only as a diagnostic (e.g. to see
      how much of the weighted score is driven by a few rare terms), never
      as the headline number.
    A past bug (fixed upstream in Ontologue-PK) read the unweighted `s`
    column into a field literally named `smin` -- inconsistent with
    `ia_fmax` (which correctly read the weighted `f_w`) and silently wrong
    for any report that quoted "Smin" expecting the CAFA-standard
    definition. Both columns' extrema are tracked independently below so
    that mismatch cannot recur here.

    NOTE: this function assumes `table_text` is the output of a SINGLE
    cafaeval run against a SINGLE prediction submission (one model, one
    pred_dir). If multiple prediction files were scored in one cafaeval
    call, evaluation_all.tsv contains rows for every submission mixed
    together and this function's f/s extrema would silently blend across
    models -- callers that need per-model numbers must invoke cafaeval
    (and this parser) once per model, exactly as `run_cafaeval` below does.
    """
    out: Dict[str, Optional[float]] = {
        "fmax": None,
        "ia_fmax": None,
        "smin": None,
        "smin_unweighted": None,
        "fmax_tau": None,
        "ia_fmax_tau": None,
        "smin_tau": None,
    }
    if not table_text:
        return out
    lines = [ln for ln in table_text.strip().splitlines() if ln.strip()]
    if len(lines) < 2:
        return out
    header = [h.lower() for h in lines[0].split("\t")]
    hi = {h: i for i, h in enumerate(header)}
    if "f" not in hi:
        return out
    best_f, best_fw = -1.0, -1.0
    best_sw, best_s = float("inf"), float("inf")
    best_tau_f = best_tau_fw = best_tau_sw = None
    for ln in lines[1:]:
        r = ln.split("\t")
        try:
            f = float(r[hi["f"]])
            fw = float(r[hi["f_w"]]) if "f_w" in hi else float("nan")
            s = float(r[hi["s"]]) if "s" in hi else float("nan")
            sw = float(r[hi["s_w"]]) if "s_w" in hi else float("nan")
            tau = float(r[hi["tau"]]) if "tau" in hi else float("nan")
        except (ValueError, IndexError):
            continue
        if f > best_f:
            best_f, best_tau_f = f, tau
        if fw == fw and fw > best_fw:
            best_fw, best_tau_fw = fw, tau
        if s == s and s < best_s:
            best_s = s
        if sw == sw and sw < best_sw:
            best_sw, best_tau_sw = sw, tau
    out["fmax"] = best_f if best_f >= 0 else None
    out["ia_fmax"] = best_fw if best_fw >= 0 else None
    out["smin"] = best_sw if best_sw < float("inf") else None
    out["smin_unweighted"] = best_s if best_s < float("inf") else None
    out["fmax_tau"] = best_tau_f
    out["ia_fmax_tau"] = best_tau_fw
    out["smin_tau"] = best_tau_sw
    return out


# ---------------------------------------------------------------------------
# CLI invocation
# ---------------------------------------------------------------------------

def run_cafaeval(cfg: dict, pred_dir, gt_path, obo_path, out_dir) -> dict:
    """Shell out to the real `cafaeval` CLI for ONE prediction dir / ONE
    ground-truth file, and return its parsed IA-Fmax/Smin via
    `parse_fmax_ia`.

    Same invocation shape as pipeline/evaluate.py's pre-existing
    `_run_cafaeval` (obo, preds_dir, ground_truth, -out_dir ...), plus an
    optional `-ia` flag when `cfg['go']['ia_path']` points at a real,
    existing Information Accretion table (see
    stratified_novelty_gate_forecast.py::run_cafaeval for the sibling
    project's version of this same pattern). Never raises on a missing
    `cafaeval` executable, a timeout, or a non-zero exit code -- always
    returns a dict with a `status` key so callers can fall back to
    hand-rolled metrics cleanly.

    Returns:
      {"status": "ran", "out_dir": str, "parsed": {...}}  on success, or
      {"status": "skipped_cli_not_found" | "skipped_timeout" | "failed" | "ran_no_table",
       "parsed": {}, ...} otherwise.
    """
    pred_dir = Path(pred_dir)
    gt_path = Path(gt_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_cfg = (cfg or {}).get("eval", {})
    th_step = eval_cfg.get("cafaeval_th_step", 0.001)
    threads = eval_cfg.get("cafaeval_threads", 0)
    timeout_s = eval_cfg.get("cafaeval_timeout", 900)

    # `cafaeval` has no bare executable on PATH in this environment -- the
    # Python package is pip-installed and importable (`python -m cafaeval`
    # works), so invoke it that way instead of relying on a console-script
    # entry point that may not exist. sys.executable (not a hardcoded
    # "python"/"python3") ensures this runs in whichever interpreter/venv
    # this process itself is running under, where `cafaeval` is importable.
    cmd = [
        sys.executable,
        "-m",
        "cafaeval",
        str(obo_path),
        str(pred_dir) + "/",
        str(gt_path),
        "-prop",
        "max",
        "-norm",
        "cafa",
        "-th_step",
        str(th_step),
        "-threads",
        str(threads),
        "-out_dir",
        str(out_dir),
    ]
    ia_path = (cfg or {}).get("go", {}).get("ia_path")
    if ia_path and Path(ia_path).exists():
        cmd += ["-ia", str(ia_path)]
        print(f"[cafaeval_io] run_cafaeval: using IA table {ia_path}")
    else:
        print(
            f"[cafaeval_io] run_cafaeval: no Information Accretion file configured "
            f"(cfg['go']['ia_path']={ia_path!r}) -- cafaeval's own Smin will be computed "
            f"without real per-term IA weights until one is wired in"
        )

    print(f"[cafaeval_io] run_cafaeval: invoking CLI: {' '.join(cmd)}", flush=True)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    except FileNotFoundError:
        print("[cafaeval_io] run_cafaeval: SKIPPED -- `cafaeval` executable not found on PATH")
        return {"status": "skipped_cli_not_found", "parsed": {}}
    except subprocess.TimeoutExpired:
        print(f"[cafaeval_io] run_cafaeval: SKIPPED -- CLI call timed out after {timeout_s}s")
        return {"status": "skipped_timeout", "parsed": {}}

    if proc.returncode != 0:
        print(f"[cafaeval_io] run_cafaeval: CLI FAILED (exit code {proc.returncode})")
        print(f"[cafaeval_io] stdout:\n{(proc.stdout or '')[-2000:]}")
        print(f"[cafaeval_io] stderr:\n{(proc.stderr or '')[-2000:]}")
        return {
            "status": "failed",
            "returncode": proc.returncode,
            "stderr": (proc.stderr or "")[-2000:],
            "parsed": {},
        }

    table = ""
    for p in out_dir.rglob("evaluation_all.tsv"):
        table = p.read_text()
        break
    if not table:
        print(
            f"[cafaeval_io] run_cafaeval: CLI exited 0 but no evaluation_all.tsv found under {out_dir}"
        )
        return {"status": "ran_no_table", "out_dir": str(out_dir), "parsed": {}}

    parsed = parse_fmax_ia(table)
    print(f"[cafaeval_io] run_cafaeval: CLI ran successfully, parsed={parsed}")
    return {"status": "ran", "out_dir": str(out_dir), "parsed": parsed}
