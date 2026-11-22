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


def load_config(path: str | Path, overrides: Optional[List[str]] = None) -> Dict[str, Any]:
    """Load the YAML config, apply overrides, and fail loudly if a required
    section is missing rather than letting a later stage crash on a KeyError."""
    path = Path(path)
    print(f"[config] Loading YAML config: {path}")
    with path.open() as f:
        cfg = yaml.safe_load(f)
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
