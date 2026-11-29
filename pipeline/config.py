"""Load and validate the YAML config that drives main.py."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

REQUIRED_TOP = ("seed", "experiment_name", "data", "encoder", "model", "train", "eval")
T_START = time.time()


def log(stage: str, msg: str) -> None:
    """Print one timestamped line. Used everywhere instead of the logging module,
    so the whole run reads as a plain, chronological transcript."""
    print(f"[{stage} {time.strftime('%H:%M:%S')} +{time.time() - T_START:6.0f}s] {msg}", flush=True)


def apply_overrides(cfg: Dict[str, Any], overrides: Optional[List[str]] = None) -> Dict[str, Any]:
    """Apply CLI overrides like ``train.batch_size=32`` on top of the loaded YAML."""
    for kv in overrides or []:
        key, value = kv.split("=", 1)
        node = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(value)
    return cfg


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``override`` onto ``base``: nested dicts are merged
    key-by-key, everything else (scalars, lists) from ``override`` replaces
    the value in ``base`` outright. Returns a new dict; neither input is
    mutated."""
    merged = dict(base)
    for key, value in override.items():
        base_value = merged.get(key)
        if isinstance(base_value, dict) and isinstance(value, dict):
            merged[key] = _deep_merge(base_value, value)
        else:
            merged[key] = value
    return merged


def load_config(
    path: str | Path,
    scenario: Optional[str] = None,
    overrides: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Load the YAML config, apply overrides, and fail loudly if a required
    section is missing rather than letting a later stage crash on a KeyError.

    If the loaded YAML has a top-level ``scenarios`` key (the new
    consolidated-config shape, e.g. configs/phase1.yaml), ``scenario`` picks
    which ``scenarios[<name>]`` dict gets deep-merged on top of the rest of
    the file (see `_deep_merge`) before validation, and the now-unneeded
    ``scenarios`` key is dropped from the result. Old-style single-scenario
    files (e.g. configs/base.yaml, configs/full.yaml) have no ``scenarios``
    key and behave exactly as before, regardless of what ``scenario`` is
    passed.
    """
    path = Path(path)
    print(f"[config] Loading YAML config: {path}")
    with path.open() as f:
        cfg = yaml.safe_load(f)

    scenarios = cfg.get("scenarios")
    if scenarios is not None:
        if scenario is None:
            available = list(scenarios.keys())
            raise ValueError(
                f"{path} defines scenarios but no scenario was selected; "
                f"available scenarios: {available}"
            )
        if scenario not in scenarios:
            available = list(scenarios.keys())
            raise ValueError(
                f"unknown scenario {scenario!r} for {path}; available scenarios: {available}"
            )
        print(f"[config] Merging scenario {scenario!r} over base config")
        cfg = _deep_merge(cfg, scenarios[scenario])
        del cfg["scenarios"]
    elif scenario is not None:
        print(
            f"[config] NOTE: scenario={scenario!r} was requested but {path} has no "
            "'scenarios' key (old-style single-scenario file) -- ignoring scenario, "
            "loading as-is"
        )

    apply_overrides(cfg, overrides)
    missing = [k for k in REQUIRED_TOP if k not in cfg]
    if missing:
        raise KeyError(f"config missing required top-level keys: {missing}")
    print("[config] Sections loaded:")
    for key, value in cfg.items():
        if isinstance(value, dict):
            print(f"  - {key}: keys={list(value.keys())}")
        else:
            print(f"  - {key}: {value}")
    return cfg
