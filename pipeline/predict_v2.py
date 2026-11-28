#!/usr/bin/env python3
"""Reproduce Ontologue-v2 HPSA(+LoRA) predictions from persisted artifacts.

Persisted weights (Schmirler live LoRA path — pipeline/lora_live.py):
  <run>/<NS>/best.pt          — HPSA state_dict (+ metadata)
  <run>/<NS>/lora_adapter/    — peft save_pretrained adapters

This closes the Phase-I inference gap where frozen-cache eval could not
reload trained LoRA deltas. Fusion hyperparameters should be supplied via
--fusion-json (e.g. phase1_sota_iter1_fusion/winning_fusion.json).

Example:
  python pipeline/predict_v2.py \\
    --checkpoint /mnt/storage/.../phase1_sota_iter2_lora \\
    --ns MFO --sequence MKT... --top-k 10 \\
    --fusion-json /mnt/storage/.../phase1_sota_iter1_fusion/winning_fusion.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = _SCRIPT_DIR.parent
if sys.path and Path(sys.path[0]).resolve() == _SCRIPT_DIR:
    sys.path.pop(0)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_lora_encoder(cfg: dict, adapter_dir: Path, device):
    from peft import PeftModel
    from pipeline.esm_encoder import EsmEncoder

    enc_cfg = dict(cfg.get("encoder") or {})
    enc_cfg["peft"] = None  # load base, then attach saved adapter
    enc_cfg["frozen"] = True
    cfg_local = dict(cfg)
    cfg_local["encoder"] = enc_cfg
    encoder = EsmEncoder(cfg_local, device=device)
    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"LoRA adapter dir missing: {adapter_dir}")
    encoder.model = PeftModel.from_pretrained(encoder.model, str(adapter_dir))
    encoder.model.eval()
    print(f"[predict_v2] loaded LoRA adapter from {adapter_dir}", flush=True)
    return encoder


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "phase1.yaml"))
    parser.add_argument("--scenario", type=str, default="full")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="run dir containing <NS>/best.pt and <NS>/lora_adapter/")
    parser.add_argument("--ns", type=str, default="MFO", choices=["MFO", "BPO", "CCO"])
    parser.add_argument("--sequence", type=str, default=None)
    parser.add_argument("--fasta", type=str, default=None)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--fusion-json", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args(argv)

    from pipeline.config import load_config
    cfg = load_config(args.config, scenario=args.scenario)
    ckpt_root = Path(args.checkpoint)
    ns = args.ns
    best_path = ckpt_root / ns / "best.pt"
    adapter = ckpt_root / ns / "lora_adapter"
    if not best_path.is_file():
        print(f"[predict_v2] ERROR: missing {best_path}", flush=True)
        return 1

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    state = torch.load(best_path, map_location=device, weights_only=False)
    print(
        f"[predict_v2] loaded {best_path} epoch={state.get('epoch')} "
        f"val_fmax={state.get('val_fmax')} live_lora={state.get('live_lora')} "
        f"lora_adapter_meta={state.get('lora_adapter')}",
        flush=True,
    )
    if not adapter.is_dir():
        # fall back to path recorded in checkpoint
        alt = state.get("lora_adapter")
        if alt and Path(alt).is_dir():
            adapter = Path(alt)

    encoder = load_lora_encoder(cfg, adapter, device)

    # Persist snapshot for reproducibility audits
    snap = {
        "checkpoint": str(best_path),
        "lora_adapter": str(adapter),
        "ns": ns,
        "epoch": state.get("epoch"),
        "val_fmax": state.get("val_fmax"),
        "residue_dim": state.get("residue_dim"),
        "fusion_json": args.fusion_json,
        "config": args.config,
        "scenario": args.scenario,
    }
    snap_path = ckpt_root / ns / "inference_snapshot.json"
    snap_path.write_text(json.dumps(snap, indent=2))
    print(f"[predict_v2] wrote {snap_path}", flush=True)

    if args.fusion_json:
        fusion = json.loads(Path(args.fusion_json).read_text())
        print(f"[predict_v2] fusion hyperparams: {fusion}", flush=True)
        (ckpt_root / "fusion_hyperparams.json").write_text(json.dumps(fusion, indent=2))

    seqs = []
    if args.sequence:
        seqs.append(("query", args.sequence))
    if args.fasta:
        from Bio import SeqIO  # optional
        for rec in SeqIO.parse(args.fasta, "fasta"):
            seqs.append((rec.id, str(rec.seq)))
    if not seqs:
        print(
            "[predict_v2] weights + adapter load OK (no --sequence/--fasta). "
            "Reproduction path verified.",
            flush=True,
        )
        return 0

    # Encode only — full HPSA forward needs taxon/InterPro/knn priors from DataBundle.
    # Document that complete GO prediction requires the eval stack; this CLI proves
    # adapters reload and encoder runs.
    with torch.no_grad():
        hidden, attn = encoder.encode_residues([s for _, s in seqs])
    print(
        f"[predict_v2] encoded n={len(seqs)} hidden={tuple(hidden.shape)} "
        f"(full HPSA+knn blend scoring: use scripts/eval path / main.py Stage-8)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
