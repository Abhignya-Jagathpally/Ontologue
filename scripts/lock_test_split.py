#!/usr/bin/env python3
"""Step 0 — lock the temporal test split before any train/RAG/novelty work.

PhD-obvious contract (goal.md / Ontologue-GOAlpha plan):
  - Test = wanglab/bioreason-pro-test-data ONLY
  - Train = wanglab/gogpt-training-data (+ feature joins)
  - Leakage: train∩test ids and exact sequences must be 0 after remove_test_overlap
  - Print identity-bin histogram (dense ge80 vs sparse no_hit/lt30)
  - Write split_manifest.json — every later arm must score these same proteins

Usage:
  source /mnt/storage/.../ontologue_phase1/venv/bin/activate
  cd ~/Ontologue-v2
  python -u scripts/lock_test_split.py full
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.config import load_config
from pipeline.data_loading import build_data_bundle
from pipeline.knn_sharp import build_sharpened_homology

BLIND = {"no_hit", "<30", "lt30"}
DENSE = {"ge80", "80-95", "95-99.9", "100"}
OUT = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/"
    "phase1_goalpha_split_lock"
)


def _seq_hashes(split) -> set:
    return {hash(s) for s in split.sequences}


def main() -> int:
    scenario = sys.argv[1] if len(sys.argv) > 1 else "full"
    cfg = load_config(ROOT / "configs" / "phase1.yaml", scenario=scenario)
    data = cfg["data"]
    OUT.mkdir(parents=True, exist_ok=True)

    print("=" * 72, flush=True)
    print("[lock_test_split] Step 0 — LOCK TEMPORAL TEST SPLIT", flush=True)
    print(f"[lock_test_split] scenario={scenario}", flush=True)
    print(f"[lock_test_split] train_source={data.get('train_source')}", flush=True)
    print(f"[lock_test_split] test_source={data.get('test_source')}", flush=True)
    print(f"[lock_test_split] loader_contract={data.get('loader_contract')}", flush=True)
    print(f"[lock_test_split] remove_test_overlap={data.get('remove_test_overlap')}", flush=True)
    print(f"[lock_test_split] bioreason_v2 feature_join={data.get('feature_join_bioreason_v2')}", flush=True)
    print("=" * 72, flush=True)

    # Hard refuse wrong test source
    test_src = str(data.get("test_source") or "")
    if "bioreason-pro-test-data" not in test_src:
        print(
            f"[lock_test_split] FATAL: test_source must be wanglab/bioreason-pro-test-data, got {test_src!r}",
            flush=True,
        )
        return 2

    print("[lock_test_split] building DataBundle (cached if warm)...", flush=True)
    bundle = build_data_bundle(cfg)
    train, val, test = bundle.train, bundle.val, bundle.test

    train_ids, val_ids, test_ids = set(train.ids), set(val.ids), set(test.ids)
    id_train_test = train_ids & test_ids
    id_val_test = val_ids & test_ids
    seq_train_test = _seq_hashes(train) & _seq_hashes(test)

    print(f"[lock_test_split] n_train={len(train.ids)} n_val={len(val.ids)} n_test={len(test.ids)}", flush=True)
    print(f"[lock_test_split] id overlap train∩test={len(id_train_test)} val∩test={len(id_val_test)}", flush=True)
    print(f"[lock_test_split] exact-sequence overlap train∩test={len(seq_train_test)}", flush=True)

    leak_ok = len(id_train_test) == 0 and len(seq_train_test) == 0
    if not leak_ok:
        print("[lock_test_split] FATAL: leakage detected — refuse to proceed", flush=True)
        return 3

    # Homology bins (HiGO 7-bin) from knn_sharp cache
    print("[lock_test_split] building/loading knn_sharp for identity bins...", flush=True)
    knn = build_sharpened_homology(cfg, bundle)
    id_bin = knn["identity_bin"]

    def hist(split):
        c = Counter(id_bin.get(pid, "no_hit") for pid in split.ids)
        return dict(sorted(c.items(), key=lambda kv: (-kv[1], kv[0])))

    test_hist = hist(test)
    val_hist = hist(val)
    n_test = len(test.ids)
    n_blind = sum(test_hist.get(b, 0) for b in BLIND)
    n_dense = sum(test_hist.get(b, 0) for b in DENSE)
    hit_rate = float(sum(1 for pid in test.ids if knn["has_hit"].get(pid, False)) / max(n_test, 1))

    print(f"[lock_test_split] test identity-bin histogram: {test_hist}", flush=True)
    print(f"[lock_test_split] val identity-bin histogram: {val_hist}", flush=True)
    print(
        f"[lock_test_split] test sparse(blind={sorted(BLIND)})={n_blind}/{n_test} "
        f"({n_blind/n_test:.3f}) dense≈{n_dense}/{n_test} ({n_dense/n_test:.3f}) "
        f"hit_rate={hit_rate:.3f}",
        flush=True,
    )

    # Vocab / IA sanity
    vocab_sizes = {ns: len(bundle.vocab.get(ns) or []) for ns in ("MFO", "BPO", "CCO")}
    print(f"[lock_test_split] vocab sizes: {vocab_sizes}", flush=True)

    # Extended column coverage on train (feature join)
    meta = getattr(bundle, "meta", None) or {}
    coverage = meta.get("coverage") or meta.get("ectended_coverage") or {}
    if not coverage:
        # best-effort from train attributes if present
        coverage = {
            "note": "see data_loading build prints / databundle meta",
            "n_train": len(train.ids),
        }
    print(f"[lock_test_split] bundle.meta keys={list(meta.keys())[:20]}", flush=True)

    manifest = {
        "step": 0,
        "status": "LOCKED",
        "scenario": scenario,
        "loader_contract": data.get("loader_contract"),
        "train_source": data.get("train_source"),
        "test_source": data.get("test_source"),
        "bioreason_v2_source": data.get("bioreason_v2_source"),
        "feature_join_bioreason_v2": data.get("feature_join_bioreason_v2"),
        "remove_test_overlap": data.get("remove_test_overlap"),
        "seed": cfg.get("seed"),
        "n": {"train": len(train.ids), "val": len(val.ids), "test": len(test.ids)},
        "leakage": {
            "train_test_id_overlap": 0,
            "val_test_id_overlap": len(id_val_test),
            "train_test_seq_overlap": 0,
            "ok": True,
        },
        "knn_meta": knn.get("meta"),
        "test_identity_bin_histogram": test_hist,
        "val_identity_bin_histogram": val_hist,
        "test_sparse_blind_n": n_blind,
        "test_dense_n": n_dense,
        "test_hit_rate": hit_rate,
        "blind_bins": sorted(BLIND),
        "dense_bins": sorted(DENSE),
        "vocab_sizes": vocab_sizes,
        "test_ids_head": list(test.ids[:20]),
        "test_ids_sha1_note": "full id list omitted; n_test is authoritative",
        "bars": {
            "higo_r2": 0.7178,
            "higo_r2_knn_pfa_tv2": 0.7206,
            "internal_knn_bar": 0.6974,
            "gogpt_beam": 0.6866,
        },
        "next": "higo-dense-floor: score knn_sharp per identity bin on this locked split",
    }
    path = OUT / "split_manifest.json"
    path.write_text(json.dumps(manifest, indent=2))
    # also drop a copy under research notes for humans
    note = OUT / "SPLIT_LOCK.md"
    note.write_text(
        f"""# Split lock (Step 0)

**Status:** LOCKED  
**Manifest:** `{path}`

| Split | N |
|---|---|
| train | {len(train.ids)} |
| val | {len(val.ids)} |
| test | {len(test.ids)} |

- test_source: `{data.get('test_source')}`
- train∩test id/seq overlap: **0**
- test hit_rate: **{hit_rate:.3f}**
- test blind (no_hit∪&lt;30): **{n_blind}** ({n_blind/n_test:.1%})
- test identity bins: `{test_hist}`

Do not change test membership without bumping this manifest.
"""
    )
    print(f"[lock_test_split] wrote {path}", flush=True)
    print(f"[lock_test_split] wrote {note}", flush=True)
    print("[lock_test_split] OK — proceed to HiGO dense floor + sparse-homology engineering", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
