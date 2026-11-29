#!/usr/bin/env python3
"""
Ontologue Phase I entrypoint (YAML-config-driven, staged, print-instrumented).

Usage:
  python main.py --scenario smoke
  python main.py --scenario full
  python main.py --config configs/base.yaml   # old-style single-scenario file, unchanged behavior

Each stage below is wired to one module in pipeline/. A stage whose module
does not exist yet prints a clear "not implemented" line and is skipped, so
this script runs end-to-end from day one and simply does more as pipeline/
fills in -- it is never in a half-broken state.
"""
from __future__ import annotations

import argparse
import random
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.config import load_config, log  # noqa: E402

TOTAL_STAGES = 11


def banner(stage: int, msg: str) -> None:
    print(f"\n[Ontologue] === Stage {stage}/{TOTAL_STAGES}: {msg} ===", flush=True)


def _quantified(stage: str, name: str, arr, **extras) -> None:
    """Best-effort Flatland state print; never blocks the pipeline."""
    try:
        from pipeline.flatland import print_quantified_state
        print_quantified_state(stage, name, arr, extras=extras or None)
    except Exception as exc:
        print(f"[main] flatland state print SKIPPED for {stage}/{name}: {exc}", flush=True)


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


def _enforce_mmseqs_gate(scenario: Optional[str]) -> None:
    """Fail loud (no silent random_fallback) outside the `smoke` scenario if
    neither mmseqs2 nor DIAMOND is installed. pipeline/data_preprocessing.py's
    clean_and_split() *can* silently fall back to a non-homology-aware random
    split when neither binary is found -- that is acceptable for a `smoke`
    plumbing check (configs/phase1.yaml's smoke scenario explicitly opts into
    this via data.split.allow_random_fallback=true) but NOT for any real run,
    per the plan's explicit "fail loud, no silent random_fallback" requirement.
    """
    effective_scenario = scenario or "unspecified"
    if effective_scenario == "smoke":
        print(
            f"[main] mmseqs/diamond gate: scenario={effective_scenario!r} -- skipping the hard "
            "requirement (smoke is a plumbing check only, random_fallback is an accepted "
            "limitation there, never a reported result)."
        )
        return

    mmseqs_path = shutil.which("mmseqs")
    diamond_path = shutil.which("diamond")
    if mmseqs_path or diamond_path:
        tool, path = ("mmseqs2", mmseqs_path) if mmseqs_path else ("diamond", diamond_path)
        print(f"[main] mmseqs/diamond gate: found {tool} at {path} -- proceeding with scenario={effective_scenario!r}")
        return

    print(
        "\n[main] FATAL: neither `mmseqs` nor `diamond` is installed on PATH, and "
        f"scenario={effective_scenario!r} is not 'smoke'.\n"
        "[main] Proceeding would silently fall back to pipeline/data_preprocessing.py's "
        "random/dedup split, which does NOT check train/val/test homology leakage -- exactly "
        "the leakage control research_workspace/GUARDRAILS.md spent months validating as "
        "essential. This run refuses to proceed on a leakage-blind split outside `smoke`.\n"
        "[main] Fix: run scripts/install_mmseqs.sh to install MMseqs2 (or install DIAMOND "
        "yourself), then re-run this command.\n"
    )
    raise SystemExit(1)


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="Ontologue Phase I pipeline")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "phase1.yaml"))
    parser.add_argument("--scenario", type=str, default=None,
                         help="scenario name in configs/phase1.yaml's scenarios: block (e.g. smoke, full, full_lora)")
    parser.add_argument("--override", action="append", default=[], help="dotted key=value overrides")
    args = parser.parse_args(argv)

    banner(1, "Load config")
    cfg = load_config(args.config, scenario=args.scenario, overrides=args.override)
    out_dir = Path(cfg["train"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[main] output_dir={out_dir}")

    _enforce_mmseqs_gate(args.scenario)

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

        try:
            from pipeline.external_evidence import attach_external_evidence
            if cfg.get("data", {}).get("external_evidence"):
                for split_name in ("train", "val", "test"):
                    if splits.get(split_name):
                        splits[split_name] = attach_external_evidence(splits[split_name], cfg)
            else:
                print("[main] external_evidence disabled (cfg['data']['external_evidence'] not set) -- skipping")
        except ImportError as e:
            log("main", f"external_evidence not available, skipping ({e})")

        report_balance(splits, cfg)
        if splits is not None:
            for split_name in ("train", "val", "test"):
                rows = splits.get(split_name) or []
                n_go = [len(r.get("go_ids") or []) for r in rows]
                _quantified(
                    "data/clean_and_split",
                    f"{split_name}/n_go_ids_per_row",
                    n_go,
                    n_rows=len(rows),
                    identity_bin_counts={
                        str(k): int(v)
                        for k, v in Counter(
                            (splits.get("identity_bin_per_row") or {}).get(split_name) or []
                        ).items()
                    } if split_name != "train" else {},
                )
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
        if features is not None:
            for split_name in ("train", "val", "test"):
                emb = (features.get(split_name) or {}).get("embeddings")
                if emb is not None:
                    _quantified("features/extract", f"{split_name}/embeddings", emb)
        features = select_features(features, cfg) if features is not None else None
        if features is not None:
            for split_name in ("train", "val", "test"):
                emb = (features.get(split_name) or {}).get("embeddings")
                if emb is not None:
                    _quantified(
                        "features/select",
                        f"{split_name}/embeddings",
                        emb,
                        selection_method=(features.get(split_name) or {}).get("selection_method"),
                        n_components=(features.get(split_name) or {}).get("n_components"),
                    )
    except ImportError as e:
        log("main", f"encoder/feature stage not implemented yet, skipping ({e})")
        encoder = None
        features = None

    banner(5, "Build model (+ PEFT / alignment / quantization / pruning per config)")
    try:
        from pipeline.model import build_model

        model = build_model(cfg, encoder, device)
        if model is not None:
            vocab = model.get("term_vocab") or []
            _quantified("model/build", "term_vocab_len", [len(vocab)], vocab_size=len(vocab))
            stle = model.get("sparse_term_local_head")
            if stle is not None:
                n_params = sum(p.numel() for p in stle.parameters())
                _quantified("model/build", "stle_param_count", [n_params], n_params=n_params)
    except ImportError as e:
        log("main", f"model stage not implemented yet, skipping ({e})")
        model = None

    banner(6, "Train")
    try:
        from pipeline.train import run_training

        train_result = run_training(model, features, cfg, device, out_dir) if model is not None else None
        if isinstance(train_result, dict):
            # Surface any numeric leaves so transform losses are not buried.
            for key in ("final_loss", "mean_pool_final_loss", "trainable_param_count"):
                if key in train_result and isinstance(train_result[key], (int, float)):
                    _quantified("train", key, [train_result[key]], value=train_result[key])
            fh = train_result.get("forward_head_status")
            if isinstance(fh, str) and "mean_loss=" in fh:
                try:
                    loss_val = float(fh.split("mean_loss=")[1].split(":")[0].split(",")[0])
                    _quantified("train", "forward_head_mean_loss", [loss_val], status=fh)
                except ValueError:
                    pass
            stle_tr = train_result.get("stle_training") or {}
            if isinstance(stle_tr, dict) and "trainable_param_count" in stle_tr:
                _quantified(
                    "train",
                    "stle_trainable_param_count",
                    [stle_tr["trainable_param_count"]],
                    status=stle_tr.get("status"),
                )
    except ImportError as e:
        log("main", f"train stage not implemented yet, skipping ({e})")
        train_result = None

    banner(7, "Alignment (RAFT/DPO once ForwardHead is really SFT'd)")
    try:
        from pipeline.alignment import run_alignment

        forward_head_status = (train_result or {}).get("forward_head_status", "")
        if forward_head_status.startswith("sft_complete") and model is not None and features is not None:
            train_split = features.get("train", {}) or {}
            sequences = train_split.get("sequences")
            go_ids_list = train_split.get("go_ids")
            if sequences and go_ids_list:
                training_rows = [{"sequence": seq, "go_ids": ids} for seq, ids in zip(sequences, go_ids_list)]
                # val_rows: for the pre-RAFT generation-quality gate inside
                # pipeline/alignment.py's run_alignment (checks the SFT'd
                # policy generalizes, not just memorizes training_rows).
                # Optional -- degrades to an honest (weaker) fallback inside
                # run_alignment itself if features['val'] lacks raw sequences.
                val_split = features.get("val", {}) or {}
                val_sequences = val_split.get("sequences")
                val_go_ids_list = val_split.get("go_ids")
                val_rows = (
                    [{"sequence": seq, "go_ids": ids} for seq, ids in zip(val_sequences, val_go_ids_list)]
                    if val_sequences and val_go_ids_list else None
                )
                alignment_result = run_alignment(model["forward_head"], training_rows, cfg, device, out_dir, val_rows=val_rows)
            else:
                print(
                    "[main] skipping alignment -- forward_head_status starts with 'sft_complete' but "
                    "features['train'] has no sequences/go_ids to build alignment training_rows from"
                )
                alignment_result = None
        else:
            print(f"[main] skipping alignment -- forward_head_status={forward_head_status!r} does not start with 'sft_complete'")
            alignment_result = None
    except ImportError as e:
        log("main", f"alignment stage not implemented yet, skipping ({e})")
        alignment_result = None
    except ValueError as e:
        log("main", f"alignment stage declined/failed: {e}")
        alignment_result = None

    banner(8, "Evaluate against mandatory baselines (mean-pool, TRIV-3)")
    try:
        from pipeline.evaluate import run_evaluation

        metrics = run_evaluation(model, features, cfg, out_dir, splits=splits, device=device) if model is not None else None
    except ImportError as e:
        log("main", f"evaluate stage not implemented yet, skipping ({e})")
        metrics = None

    banner(9, "Auxiliary science (signal peptide / clustering / eigen diagnostics)")
    try:
        from pipeline.auxiliary_heads import run_auxiliary_heads
        from pipeline.clustering import run_clustering_diagnostics

        run_auxiliary_heads(model, features, cfg, out_dir) if model is not None else None
        run_clustering_diagnostics(features, cfg, out_dir) if features is not None else None
    except ImportError as e:
        log("main", f"auxiliary stage not implemented yet, skipping ({e})")

    banner(10, "Visualize + report")
    try:
        from pipeline.visualize import write_report

        write_report(metrics, cfg, out_dir) if metrics is not None else None
    except ImportError as e:
        log("main", f"visualize stage not implemented yet, skipping ({e})")

    banner(11, "Monitoring: log this run")
    try:
        from pipeline.monitoring import append_run_log

        if metrics is not None:
            append_run_log(cfg, metrics)
        else:
            print("[main] monitoring: SKIPPED (metrics is None -- nothing to log)")
    except ImportError as e:
        log("main", f"monitoring stage not implemented yet, skipping ({e})")

    print(f"\n[main] Done. Artifacts in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
