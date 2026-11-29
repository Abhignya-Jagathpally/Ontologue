#!/usr/bin/env python3
"""Drive the packaged EvidenceRouter + FAISS neighbor transfer + ScalarLTR.

Comparisons stay in comparisons/. This script only runs the proposed model.
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from comparisons.metrics import ia_fmax_fast
from ontologue_goalpha.model.arms import (
    DomainEvidenceArm,
    MatrixArm,
    NeighborTransferArm,
    fuse_max,
)
from ontologue_goalpha.model.base import IdentityBinning
from ontologue_goalpha.model.ltr import ScalarLTR
from ontologue_goalpha.model.router import EvidenceRouter
from ontologue_goalpha.rag.faiss_index import FaissHNSWIndex
from pipeline.blend import blend_identity_vector
from pipeline.cafaeval_scorer import ia_fmax_cafa
from pipeline.config import load_config
from pipeline.data_loading import build_data_bundle
from pipeline.knn_sharp import as_homology_bundle, build_sharpened_homology

OUT = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/"
    "phase1_goalpha_package"
)
PKL = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/"
    "phase1_sota_iter1_fusion/score_cache.pkl"
)
WIN = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/runs/"
    "phase1_sota_iter1_fusion/winning_fusion.json"
)
EMB = Path(
    "/mnt/storage/home/aj0486@students.ad.unt.edu/ontologue_phase1/v2_cache/"
    "embeds_8952ee31c350_facebook__esm2_t12_35M_UR50D_r256"
)
IPR2GO = Path(
    "/home/aj0486@students.ad.unt.edu/PFA/cafa6/data/grounding/interpro2go.tsv"
)
HIGO = 0.7178


def load_ids(emb_dir: Path, fallback):
    path = emb_dir / "ids.json"
    if path.exists():
        return json.loads(path.read_text())
    return list(fallback)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    dump = pickle.load(open(PKL, "rb"))
    win = json.loads(WIN.read_text()) if WIN.exists() else {}
    alpha = float(win.get("alpha", 0.25))
    k = float(win.get("k", 4.0))
    floor = win.get("hi_id_floor", 0.15)
    if floor is not None:
        floor = float(floor)

    print("[ontologue] loading DataBundle + homology...", flush=True)
    cfg = load_config(ROOT / "configs" / "phase1.yaml", scenario="full")
    bundle = build_data_bundle(cfg)
    knn = build_sharpened_homology(cfg, bundle)
    hb = as_homology_bundle(knn)

    train_emb_dir = EMB / "train"
    print("[ontologue] building FAISS HNSW on train pooled ESM...", flush=True)
    hnsw_path = OUT / "faiss_hnsw_train"
    if (hnsw_path / "hnsw.faiss").exists():
        hnsw = FaissHNSWIndex.load(hnsw_path, ef_search=64)
    else:
        hnsw = FaissHNSWIndex.from_pooled_dir(train_emb_dir, M=32, ef_search=64)
        hnsw.save(hnsw_path)

    train_ids = load_ids(train_emb_dir, bundle.train.ids)
    assert list(train_ids) == list(bundle.train.ids)
    test_ids = list(dump["test"]["ids"])
    val_ids = list(dump["val"]["ids"])
    assert test_ids == list(bundle.test.ids)

    test_emb = np.load(EMB / "test" / "pooled.npy").astype(np.float32)
    val_emb = np.load(EMB / "val" / "pooled.npy").astype(np.float32)

    ipr_map = {}
    for i, pid in enumerate(bundle.test.ids):
        ipr_map[pid] = bundle.test.interpro[i]
    for i, pid in enumerate(bundle.val.ids):
        ipr_map[pid] = bundle.val.interpro[i]
    domain_arm = DomainEvidenceArm.from_tsv(IPR2GO, ipr_map, conf=0.55)

    router = EvidenceRouter(
        alpha=alpha, k=k, hi_id_floor=floor, blind_retrieval_mix=0.55,
    )
    id_test = blend_identity_vector(test_ids, hb)
    id_val = blend_identity_vector(val_ids, hb)

    report = {"model": "EvidenceRouter+NeighborTransfer+ScalarLTR", "per_ns": {}}
    test_ias = []

    for ns in ("MFO", "BPO", "CCO"):
        print(f"\n[ontologue] === {ns} ===", flush=True)
        vocab = bundle.vocab[ns]
        Y_train = bundle.labels(bundle.train, ns)

        transfer_test = NeighborTransferArm(
            hnsw, Y_train, train_ids, vocab, test_emb, test_ids,
            top_k=25, min_sim=0.20,
        )
        transfer_val = NeighborTransferArm(
            hnsw, Y_train, train_ids, vocab, val_emb, val_ids,
            top_k=25, min_sim=0.20,
        )

        dt, dv = dump["test"][ns], dump["val"][ns]
        S_hom_t = MatrixArm("homology", dt["Pk"], test_ids, vocab).predict(test_ids, vocab)
        S_seq_t = MatrixArm("sequence", dt["Ph"], test_ids, vocab).predict(test_ids, vocab)
        S_hom_v = MatrixArm("homology", dv["Pk"], val_ids, vocab).predict(val_ids, vocab)
        S_seq_v = MatrixArm("sequence", dv["Ph"], val_ids, vocab).predict(val_ids, vocab)

        S_dom_t = domain_arm.predict(test_ids, vocab)
        S_nbr_t = transfer_test.predict(test_ids, vocab)
        S_ret_t = fuse_max(S_dom_t, S_nbr_t, "domain_neighbor")
        S_blind_t = fuse_max(S_seq_t, S_ret_t, "blind_evidence")

        S_dom_v = domain_arm.predict(val_ids, vocab)
        S_nbr_v = transfer_val.predict(val_ids, vocab)
        S_ret_v = fuse_max(S_dom_v, S_nbr_v, "domain_neighbor")
        S_blind_v = fuse_max(S_seq_v, S_ret_v, "blind_evidence")

        routed_t = router.forward(
            S_hom_t, S_seq_t, dump["test"]["bins"],
            identity=id_test, retrieval=S_blind_t,
        )
        routed_v = router.forward(
            S_hom_v, S_seq_v, dump["val"]["bins"],
            identity=id_val, retrieval=S_blind_v,
        )

        Yd_v = dv["Y"].toarray().astype(np.float32)

        def score_fn(P):
            return ia_fmax_fast(P, Yd_v, dv["ia"], n_thr=20)

        ltr = ScalarLTR(step=0.25, gate_dense=True)
        ltr.fit(S_hom_v, S_seq_v, S_ret_v, dump["val"]["bins"], score_fn)
        P_ltr = ltr.predict(S_hom_t, S_seq_t, S_ret_t, dump["test"]["bins"])

        print(f"[ontologue] {ns} cafaeval...", flush=True)
        ia_ltr = float(
            ia_fmax_cafa(
                P_ltr.values, dt["Y"], dt["ia"],
                child_to_parents=dt["c2p"], propagate=True,
            )["ia_fmax"]
        )
        ia_route = float(
            ia_fmax_cafa(
                routed_t.values, dt["Y"], dt["ia"],
                child_to_parents=dt["c2p"], propagate=True,
            )["ia_fmax"]
        )
        ia_hom = float(
            ia_fmax_cafa(
                S_hom_t.values, dt["Y"], dt["ia"],
                child_to_parents=dt["c2p"], propagate=True,
            )["ia_fmax"]
        )
        bins = IdentityBinning(dump["test"]["bins"])
        report["per_ns"][ns] = {
            "ia_homology": ia_hom,
            "ia_routed": ia_route,
            "ia_ltr": ia_ltr,
            "ltr_weights": list(ltr.weights) if ltr.weights else None,
            "blind_ia_routed": (
                ia_fmax_fast(
                    routed_t.values[bins.blind], dt["Y"][bins.blind], dt["ia"],
                )
                if bins.blind.any() else None
            ),
        }
        test_ias.append(ia_ltr)
        print(
            f"[ontologue] {ns} homology={ia_hom:.4f} "
            f"routed={ia_route:.4f} ltr={ia_ltr:.4f}",
            flush=True,
        )
        np.savez_compressed(
            OUT / f"scores_{ns}.npz",
            routed=routed_t.values,
            ltr=P_ltr.values,
        )
        del Yd_v, routed_v

    mean_ia = float(np.mean(test_ias))
    report["test_ia_fw_mean_primary"] = mean_ia
    report["gap_vs_higo_r2"] = mean_ia - HIGO
    report["sota_claim_allowed"] = False
    report["passed"] = mean_ia > HIGO
    (OUT / "package_result.json").write_text(json.dumps(report, indent=2))
    (OUT / "CLAIM_STATUS.md").write_text(
        "# Ontologue-GOAlpha (packaged)\n\n"
        f"- IA-Fw mean (cafaeval, ScalarLTR): **{mean_ia:.4f}**\n"
        f"- vs HiGO-R2: **{mean_ia - HIGO:+.4f}**\n"
        f"- sota_claim_allowed: **False**\n\n"
        "Model: `ontologue_goalpha/`  ·  Comparisons: `comparisons/`\n"
    )
    print(json.dumps({
        "test_ia_fw_mean_primary": mean_ia,
        "gap_vs_higo_r2": mean_ia - HIGO,
    }, indent=2), flush=True)
    print(f"[ontologue] wrote {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
