#!/usr/bin/env python3
"""Ontologue Phase I — HiGO-R3 (single entrypoint).

Maps arXiv:2408.13296v1 seven stages. Wave-5 STLE/ForwardHead metric path retired.
Data path: goal.md line 17 (BioReason-Pro + gogpt train; bioreason-pro-test test).

Usage:
  source scripts/env.sh
  python main.py --scenario small
  python main.py --scenario full
  bash scripts/run.sh small
"""
from __future__ import annotations

import argparse
import json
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

TOTAL = 7


def banner(stage: int, msg: str) -> None:
    print(f"\n[Ontologue] === Stage {stage}/{TOTAL}: {msg} ===", flush=True)


def set_seed(seed: int) -> None:
    print(f"[main] Setting seed={seed}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(spec: str) -> str:
    if spec != "auto":
        print(f"[main] Using device={spec}")
        return spec
    if not torch.cuda.is_available():
        print("[main] Using device=cpu")
        return "cpu"
    # Prefer the freest GPU (other Ontologue session often holds cuda:0).
    best, best_free = "cuda:0", -1
    for i in range(torch.cuda.device_count()):
        try:
            free, _ = torch.cuda.mem_get_info(i)
            print(f"[main] cuda:{i} free={free/1e9:.1f}GB")
            if free > best_free:
                best_free, best = free, f"cuda:{i}"
        except Exception:
            pass
    print(f"[main] Using device={best}")
    return best


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="Ontologue Phase I HiGO-R3")
    parser.add_argument("--config", default=str(ROOT / "configs" / "phase1.yaml"))
    parser.add_argument("--scenario", required=True, choices=["small", "full"])
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument(
        "--stop-after",
        default="all",
        choices=["data", "homology", "embed", "train", "eval", "all"],
    )
    args = parser.parse_args(argv)

    banner(1, "Dataset Preparation (goal.md HF + ectended_Data_Table channels)")
    cfg = load_config(args.config, scenario=args.scenario, overrides=args.override)
    out_dir = Path(cfg["train"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[main] scenario={args.scenario} output_dir={out_dir}")
    print(f"[main] train_source={cfg['data']['train_source']} "
          f"bioreason_v2={cfg['data'].get('bioreason_v2_source')} "
          f"test_source={cfg['data']['test_source']}")
    print(f"[main] ablations={cfg.get('ablations')}")

    set_seed(int(cfg["seed"]))
    device = resolve_device(str(cfg.get("device", "auto")))

    from pipeline.data_loading import build_data_bundle
    bundle = build_data_bundle(cfg)
    print(f"[main] DataBundle train={len(bundle.train)} val={len(bundle.val)} "
          f"test={len(bundle.test)} key={bundle.meta.get('cache_key')}")
    if args.stop_after == "data":
        return 0

    hcfg = cfg.get("homology") or {}
    if hcfg.get("use_knn_sharp", True):
        # HiGO-R2 prior (T5_k50_g0_na). Plain bitscore MMseqs was the ~0.50 failure mode.
        from pipeline.knn_sharp import as_homology_bundle, build_sharpened_homology
        from pipeline.retrieval_baselines import build_homology

        knn = build_sharpened_homology(cfg, bundle)
        cons = {}
        try:
            # Reuse cached conservation only; do not rebuild the weak prior path.
            cons = build_homology(cfg, bundle).conservation
        except Exception as e:
            log("main", f"conservation attach skipped ({e})")
        hb = as_homology_bundle(knn, conservation=cons)
        print(
            f"[main] knn_sharp HomologyBundle tool={hb.meta.get('tool')} "
            f"setting={hb.meta.get('setting')} db={hb.meta.get('db')} "
            f"hits={hb.meta.get('n_queries_with_hits')} "
            f"conservation={hb.meta.get('n_conservation')}"
        )
    else:
        from pipeline.retrieval_baselines import build_homology
        hb = build_homology(cfg, bundle)
        print(f"[main] HomologyBundle (plain bitscore) hits={hb.meta.get('n_queries_with_hits')} "
              f"conservation={hb.meta.get('n_conservation')}")
    if cfg.get("ablations", {}).get("contacts"):
        from pipeline.structures import build_contact_maps
        print("[main] ablations.contacts=true — building contact maps (AUX only)")
        build_contact_maps(cfg, bundle, download=False)
    else:
        print("[main] ablations.contacts=false — skipping contact maps (GUARDRAILS)")
    if args.stop_after == "homology":
        return 0

    banner(2, "Model Initialisation (frozen ESM2 cache + HPSA)")
    from pipeline.feature_extraction import build_embeddings
    ckpt = cfg["encoder"].get("checkpoint") or "facebook/esm2_t12_35M_UR50D"
    print(f"[main] encoder checkpoint={ckpt}")
    embed_root = build_embeddings(cfg, bundle, device=device, checkpoint=ckpt)
    meta = json.loads((embed_root / "meta.json").read_text())
    pooled_dim = int(meta["hidden"])
    residue_dim = int(meta.get("residue_dim") or pooled_dim)
    print(f"[main] embeddings ready pooled_dim={pooled_dim} residue_dim={residue_dim} root={embed_root}")

    from pipeline.model import build_model
    model_bundle = build_model(cfg, bundle, residue_dim=residue_dim, pooled_dim=pooled_dim)
    if args.stop_after == "embed":
        return 0

    banner(3, "Training Environment Setup")
    print(f"[main] device={device} dtype={cfg['encoder'].get('dtype')} "
          f"optimizer={cfg['train'].get('optimizer')} "
          f"imbalance={cfg['train'].get('imbalance')}")
    print(f"[main] batch_size={cfg['train'].get('batch_size')} "
          f"residue_batch_size={cfg['train'].get('residue_batch_size')} "
          f"epochs={cfg['train'].get('epochs')} lr={cfg['train'].get('lr')}")

    banner(4, "Fine-Tuning (HPSA head; LoRA/instruction cases default off)")
    if cfg.get("ablations", {}).get("instruction"):
        print("[main] ablations.instruction=true but ForwardHead is NOT wired on metric path")
    use_live_lora = bool(cfg.get("ablations", {}).get("lora")) or bool(
        (cfg.get("encoder") or {}).get("peft")
    )
    if use_live_lora:
        print("[main] LIVE LoRA path (Schmirler): ESM2+LoRA → HPSA joint train — not frozen-cache")
        from pipeline.lora_live import run_training_live_lora
        train_result = run_training_live_lora(
            cfg, bundle, hb, model_bundle, device=device, embed_root=embed_root,
        )
    else:
        from pipeline.train import run_training
        train_result = run_training(
            cfg, bundle, hb, model_bundle, device=device, embed_root=embed_root,
        )
    (out_dir / "train_result.json").write_text(json.dumps(train_result, indent=2))
    if args.stop_after == "train":
        return 0

    banner(5, "Evaluation and Validation (per-namespace metrics)")
    from pipeline.evaluate import run_evaluation
    val_metrics = run_evaluation(
        cfg, bundle, hb, model_bundle, train_result,
        device=device, embed_root=embed_root, split_name="val",
    )
    # Small go/no-go gate
    fw = float(val_metrics.get("fw_mean", 0.0))
    gate = {
        "fw_mean": fw,
        "bar": 0.35,
        "pass": fw >= 0.35,
        "train_fw_mean": train_result.get("fw_mean"),
        "per_ns_best": {ns: r.get("best_val_fmax") for ns, r in train_result.get("per_ns", {}).items()},
    }
    print(f"[main] SMALL/VAL GATE: Fw_mean={fw:.4f} bar=0.35 -> "
          f"{'PASS' if gate['pass'] else 'FAIL'}")
    (out_dir / "go_nogo_gate.json").write_text(json.dumps(gate, indent=2))

    test_metrics = None
    if args.scenario == "full" and gate["pass"]:
        print("[main] full scenario + gate pass — one test look")
        test_metrics = run_evaluation(
            cfg, bundle, hb, model_bundle, train_result,
            device=device, embed_root=embed_root, split_name="test",
        )
    elif args.scenario == "full" and not gate["pass"]:
        print("[main] full scenario but val gate FAILED — refusing test look")
    else:
        print("[main] small scenario — no test look (selection on val only)")

    if args.stop_after == "eval":
        return 0

    banner(6, "Deployment")
    print("[main] entrypoint: python main.py --scenario small|full")
    print("[main] wrapper: bash scripts/run.sh small|full")

    banner(7, "Monitoring and Maintenance")
    try:
        from pipeline.ectended_channels import register_pending_kill_tests
        register_pending_kill_tests(cfg)
    except Exception as e:
        log("main", f"ectended kill-test stubs skipped ({e})")
    try:
        from pipeline.monitoring import append_run_log
        append_run_log(cfg, {"val": val_metrics, "test": test_metrics, "gate": gate})
    except Exception as e:
        log("main", f"monitoring skipped ({e})")

    # Phase E claim gate (honest; no cross-paper Fmax shopping)
    try:
        import subprocess
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "claim_gate.py"),
                args.scenario,
                str(out_dir),
            ],
            check=False,
        )
    except Exception as e:
        log("main", f"claim_gate skipped ({e})")

    # Side diagnostics (not metric path)
    try:
        from pipeline.clustering import run_clustering_diagnostics
        print("[main] clustering diagnostics (post-eval, not fed back into train)")
    except Exception:
        pass

    print(f"\n[main] Done. Artifacts in {out_dir}")
    return 0 if gate["pass"] or args.scenario == "small" else 1


if __name__ == "__main__":
    raise SystemExit(main())
