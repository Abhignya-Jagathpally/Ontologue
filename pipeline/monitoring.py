"""Deployment-lifecycle Monitoring stage -- deliberately tiny.

Per "The Ultimate Guide to Fine-Tuning LLMs" (arxiv 2408.13296)'s 7-stage
lifecycle, this repo's main.py covers Data Prep / Model Init / Training
Setup / Fine-Tuning / Evaluation well but had zero run-over-run tracking.
This module is NOT a dashboard or hosted service (that is Phase II, out of
scope until requested) -- it is one function that appends one JSON line per
run to a flat runs_log.jsonl file, and prints a same-experiment delta
against the most recent prior run so regressions/improvements are visible
immediately in the console, without opening any file.

Flat function module, print-instrumented ("[monitoring] ..."), per this
project's style (pipeline/config.py, pipeline/data_balance.py).
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

CONFIG_HASH_LEN = 10


def _config_hash(cfg: dict) -> str:
    """First CONFIG_HASH_LEN hex chars of a sha256 over cfg's sorted-key JSON
    dump -- a short, deterministic fingerprint of the resolved config."""
    dumped = json.dumps(cfg, sort_keys=True, default=str)
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()[:CONFIG_HASH_LEN]


def _default_runs_log_path(cfg: dict) -> Path:
    """Parent directory of cfg['train']['output_dir'] / runs_log.jsonl --
    e.g. .../runs/phase1_full -> .../runs/runs_log.jsonl, so every
    experiment under the same runs/ root shares one log."""
    output_dir = Path(cfg["train"]["output_dir"])
    return output_dir.parent / "runs_log.jsonl"


def _read_existing_rows(runs_log_path: Path) -> list:
    """Read + parse every well-formed JSON line already in runs_log_path.
    Missing file -> empty list. A malformed line is printed and skipped
    rather than crashing the whole read."""
    if not runs_log_path.is_file():
        return []
    rows = []
    with runs_log_path.open("r") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(f"[monitoring] WARNING: skipping malformed line {line_no} in {runs_log_path}: {exc}")
    return rows


def _find_most_recent_prior(rows: list, experiment_name: str) -> Optional[dict]:
    """Most recent (last, since the log is append-only chronological) prior
    row with a matching experiment_name, or None."""
    for row in reversed(rows):
        if row.get("experiment_name") == experiment_name:
            return row
    return None


def _print_delta(prior: Optional[dict], new_row: dict) -> None:
    experiment_name = new_row["experiment_name"]
    if prior is None:
        print("[monitoring] no prior run logged for this experiment_name -- nothing to diff against")
        return
    prior_metrics = prior.get("key_metrics", {}) or {}
    new_metrics = new_row.get("key_metrics", {}) or {}
    shared_keys = [k for k in new_metrics if k in prior_metrics]
    if not shared_keys:
        print(
            f"[monitoring] prior run found for experiment_name={experiment_name!r} but it shares "
            f"no key_metrics keys with this run -- nothing to diff"
        )
        return
    for key in shared_keys:
        prior_value = prior_metrics[key]
        new_value = new_metrics[key]
        is_numeric = isinstance(prior_value, (int, float)) and isinstance(new_value, (int, float))
        if is_numeric:
            delta = new_value - prior_value
            print(f"[monitoring] {key}: {prior_value} -> {new_value} ({delta:+.4f})")
        else:
            print(f"[monitoring] {key}: {prior_value} -> {new_value}")


def append_run_log(cfg: dict, metrics_summary: dict, runs_log_path=None) -> dict:
    """Append one JSON-line row to runs_log.jsonl (default: parent of
    cfg['train']['output_dir']) summarizing this run, then print a one-line
    delta per shared key_metrics key against the most recent PRIOR row with
    the same experiment_name (if any). Returns the dict that was appended.
    """
    runs_log_path = Path(runs_log_path) if runs_log_path is not None else _default_runs_log_path(cfg)
    runs_log_path.parent.mkdir(parents=True, exist_ok=True)

    experiment_name = cfg["experiment_name"]
    new_row = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "experiment_name": experiment_name,
        "config_hash": _config_hash(cfg),
        "key_metrics": metrics_summary,
    }

    prior_rows = _read_existing_rows(runs_log_path)
    prior = _find_most_recent_prior(prior_rows, experiment_name)

    with runs_log_path.open("a") as f:
        f.write(json.dumps(new_row) + "\n")
    print(f"[monitoring] appended run log row for experiment_name={experiment_name!r} -> {runs_log_path}")

    _print_delta(prior, new_row)

    return new_row
