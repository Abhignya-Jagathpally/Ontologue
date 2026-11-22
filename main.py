#!/usr/bin/env python3
"""
Ontologue Phase I entrypoint (YAML-config-driven, staged, print-instrumented).

Usage:
  python main.py --config configs/base.yaml

Each stage below is wired to one module in pipeline/. A stage whose module
does not exist yet prints a clear "not implemented" line and is skipped, so
this script runs end-to-end from day one and simply does more as pipeline/
fills in -- it is never in a half-broken state.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.config import load_config, log  # noqa: E402

TOTAL_STAGES = 9


def banner(stage: int, msg: str) -> None:
    print(f"\n[Ontologue] === Stage {stage}/{TOTAL_STAGES}: {msg} ===", flush=True)


def set_seed(seed: int) -> None:
    print(f"[main] Setting seed={seed}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(spec: str) -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if spec == "auto" else torch.device(spec)
    print(f"[main] Using device={device}")
    return device


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="Ontologue Phase I pipeline")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "base.yaml"))
    parser.add_argument("--override", action="append", default=[], help="dotted key=value overrides")
    args = parser.parse_args(argv)

    banner(1, "Load config")
    cfg = load_config(args.config, overrides=args.override)
    out_dir = Path(cfg["train"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[main] output_dir={out_dir}")

    banner(2, "Seed + device")
    set_seed(int(cfg["seed"]))
    device = resolve_device(str(cfg.get("device", "auto")))

    banner(3, "Load + preprocess data")
    try:
        from pipeline.data_loading import load_datasets
        from pipeline.data_preprocessing import clean_and_split
        from pipeline.data_balance import report_balance

        raw = load_datasets(cfg)
        splits = clean_and_split(raw, cfg)
        report_balance(splits, cfg)
    except ImportError as e:
        log("main", f"data stage not implemented yet, skipping ({e})")
        splits = None

    banner(4, "Build ESM2 encoder + extract/select features")
    try:
        from pipeline.esm_encoder import build_encoder
        from pipeline.feature_extraction import extract_features
        from pipeline.feature_selection import select_features

        encoder = build_encoder(cfg, device)
        features = extract_features(encoder, splits, cfg) if splits is not None else None
        features = select_features(features, cfg) if features is not None else None
    except ImportError as e:
        log("main", f"encoder/feature stage not implemented yet, skipping ({e})")
        encoder = None

    banner(5, "Build model (+ PEFT / alignment / quantization / pruning per config)")
    try:
        from pipeline.model import build_model

        model = build_model(cfg, encoder, device)
    except ImportError as e:
        log("main", f"model stage not implemented yet, skipping ({e})")
        model = None

    banner(6, "Train")
    try:
        from pipeline.train import run_training

        train_result = run_training(model, features, cfg, device, out_dir) if model is not None else None
    except ImportError as e:
        log("main", f"train stage not implemented yet, skipping ({e})")
        train_result = None

    banner(7, "Evaluate against mandatory baselines (mean-pool, TRIV-3)")
    try:
        from pipeline.evaluate import run_evaluation

        metrics = run_evaluation(model, features, cfg, out_dir) if model is not None else None
    except ImportError as e:
        log("main", f"evaluate stage not implemented yet, skipping ({e})")
        metrics = None

    banner(8, "Auxiliary science (signal peptide / clustering / eigen diagnostics)")
    try:
        from pipeline.auxiliary_heads import run_auxiliary_heads
        from pipeline.clustering import run_clustering_diagnostics

        run_auxiliary_heads(model, features, cfg, out_dir) if model is not None else None
        run_clustering_diagnostics(features, cfg, out_dir) if features is not None else None
    except ImportError as e:
        log("main", f"auxiliary stage not implemented yet, skipping ({e})")

    banner(9, "Visualize + report")
    try:
        from pipeline.visualize import write_report

        write_report(metrics, cfg, out_dir) if metrics is not None else None
    except ImportError as e:
        log("main", f"visualize stage not implemented yet, skipping ({e})")

    print(f"\n[main] Done. Artifacts in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
