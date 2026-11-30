#!/usr/bin/env python3
"""Ontologue refinement pipeline: competitive anchor + hierarchy refinement."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import yaml

ROOT = Path(__file__).resolve().parent


def expand(x):
    if isinstance(x, str):
        return os.path.expanduser(os.path.expandvars(x))
    if isinstance(x, list):
        return [expand(v) for v in x]
    if isinstance(x, dict):
        return {k: expand(v) for k, v in x.items()}
    return x


def load_yaml(path):
    return expand(yaml.safe_load(Path(path).read_text()))


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")


class OntologuePipeline:
    def __init__(self, data_cfg, model_cfg, train_cfg, eval_cfg):
        self.data_cfg = data_cfg
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg
        self.eval_cfg = eval_cfg
        self.out = Path(data_cfg["output"]).resolve()
        self.device = data_cfg.get("device", "cuda")
        self.runtime = Path(data_cfg["runtime"]).resolve()
        self.contemporary = Path(data_cfg["contemporary_run"]).resolve()
        self.rng = np.random.default_rng(data_cfg.get("seed", 17))
        sys.path.insert(0, str(ROOT))
        sys.path.insert(0, str(ROOT / "engine"))
        sys.path.insert(0, str(self.runtime))

    def run(self):
        self.out.mkdir(parents=True, exist_ok=False)
        dump(self.out / "status.json", {"status": "running", "sota_established": False})
        try:
            corpus = self.prepare_data()
            partitions = self.verify_partitions(corpus)
            anchor = self.load_competitive_anchor()
            profiles = self.build_functional_profiles(partitions.train)
            evidence = self.extract_refinement_evidence(partitions, profiles, anchor)
            model = self.train_refinement(anchor, evidence)
            selected = self.select_on_development(model, anchor, evidence)
            self.freeze(selected)
            self.evaluate_independently(selected, partitions, profiles, anchor)
            self.export_results(selected)
            dump(
                self.out / "status.json",
                {
                    "status": "complete",
                    "winner": selected["winner"],
                    "sota_established": False,
                    "reason": "Refinement diagnostic on contemporary partitions; temporal SOTA not established",
                },
            )
            print(f"[complete] {self.out}; winner={selected['winner']}; SOTA not established", flush=True)
            return selected
        except BaseException as e:
            dump(self.out / "status.json", {"status": "failed", "error": str(e), "sota_established": False})
            raise

    def prepare_data(self):
        from data.corpus import prepare_from_contemporary

        competitive = yaml.safe_load((self.runtime / "configs/competitive_local.yaml").read_text())["competitive"]
        ontology = competitive["ontology_for_cli"]
        ia = competitive["ia"]
        prepared = Path(self.data_cfg["prepared"])
        print(f"[prepare_data] prepared={prepared}", flush=True)
        corpus = prepare_from_contemporary(prepared, ontology, ia)
        dump(
            self.out / "corpus_manifest.json",
            {
                "prepared": str(prepared),
                "prepared_manifest_sha256": digest(prepared / "manifest.json"),
                "n_train": len(corpus.partitions.train),
                "n_validation": len(corpus.partitions.validation),
                "n_audit": len(corpus.partitions.audit),
                "ontology": ontology,
                "ia": ia,
                "ia_sha256": digest(ia),
            },
        )
        self.corpus = corpus
        self.competitive_cfg = competitive
        return corpus

    def verify_partitions(self, corpus):
        parts = corpus.partitions
        hits = parts.quality["rounds"][-1]["hits"]
        print(f"[verify_partitions] final hits={hits}", flush=True)
        if any(hits.values()):
            raise ValueError(f"Partition verification failed: {hits}")
        dump(self.out / "partition_quality.json", parts.quality)
        return parts

    def load_competitive_anchor(self):
        import competitive_stage as native
        from contemporary.model import Predictor

        policy = json.loads(Path(self.data_cfg["policy_lock"]).read_text())
        winner = self.data_cfg.get("anchor_name") or policy["winner"]
        print(f"[anchor] policy_winner={policy['winner']} using={winner}", flush=True)
        fit = Path(self.data_cfg["fit"])
        model_lock = json.loads((fit / "model_lock.json").read_text())
        # Must reuse the exact sealed training config from the contemporary fit.
        cfg = model_lock["config"]
        self.competitive_cfg = cfg
        prepared = Path(self.data_cfg["prepared"])
        cohort = native.Cohort(prepared, cfg, ["train", "validation"])
        cache = native.FeatureCache(Path(self.data_cfg["features"]), cfg["encoders"]["esm650"], cohort)
        predictor = Predictor(cfg, cohort, cache, self.device)
        records = predictor.load_records(fit)
        anchor = {
            "policy": policy,
            "winner": winner,
            "predictor": predictor,
            "records": records,
            "fit": fit,
            "cohort": cohort,
            "cache": cache,
            "thresholds": policy["thresholds"][winner],
            "native": native,
        }
        dump(
            self.out / "anchor.json",
            {
                "winner": winner,
                "policy_lock": str(self.data_cfg["policy_lock"]),
                "policy_sha256": digest(self.data_cfg["policy_lock"]),
                "fit": str(self.data_cfg["fit"]),
                "thresholds": anchor["thresholds"],
                "scope": "contemporary locked dgpro-max / policy winner reused as competitive anchor",
            },
        )
        return anchor

    def build_functional_profiles(self, train_rows):
        from data.annotations import term_counts
        from data.ontology import build_topo_ontology
        from models.functional_profile import build_profiles

        go = self.anchor_go = self._go()
        parents_path = self.out / "parents.pkl"
        if parents_path.exists() and (self.out / "topo_meta.npz").exists():
            import pickle

            parents = pickle.loads(parents_path.read_bytes())
            meta = np.load(self.out / "topo_meta.npz", allow_pickle=True)
            topo = {
                "terms": meta["terms"].tolist(),
                "parents": parents,
                "index": {t: i for i, t in enumerate(meta["terms"].tolist())},
                "depths": meta["depths"],
                "ia": meta["ia"],
                "ns": meta["ns"],
            }
            print("[profiles] loaded cached topo ontology", flush=True)
        else:
            counts = term_counts(train_rows)
            min_count = int(self.data_cfg["min_term_count"])
            keep = {t for t, c in counts.items() if c >= min_count}
            print(
                f"[profiles] building topological ontology over {len(keep):,} "
                f"train-frequent terms (+ancestors)...",
                flush=True,
            )
            topo = build_topo_ontology(go, keep_term_ids=keep)
            import pickle

            parents_path.write_bytes(pickle.dumps(topo["parents"], protocol=4))
            np.savez_compressed(
                self.out / "topo_meta.npz",
                terms=np.array(topo["terms"]),
                depths=topo["depths"],
                ia=topo["ia"],
                ns=topo["ns"],
            )
        profiles = build_profiles(
            train_rows,
            topo,
            min_count=int(self.data_cfg["min_term_count"]),
            feature_dim=int(self.model_cfg["refinement"]["feature_dim"]),
        )
        self.topo = topo
        dump(
            self.out / "profiles_summary.json",
            {
                "terms": len(profiles.terms),
                "feature_dim": profiles.features.shape[1],
                "reliable_terms": int(profiles.reliability_prior.sum()),
                "min_term_count": self.data_cfg["min_term_count"],
            },
        )
        print(f"[profiles] terms={len(profiles.terms):,} reliable={int(profiles.reliability_prior.sum()):,}", flush=True)
        return profiles

    def _go(self):
        import competitive_stage as native

        Ontology, _, _ = native.native_scorer(self.competitive_cfg["pfa_repo"])
        return Ontology(self.corpus.ontology_path, self.competitive_cfg["ia"])

    def extract_refinement_evidence(self, partitions, profiles, anchor):
        native = anchor["native"]
        predictor = anchor["predictor"]
        # Subsample train for fitting; subsample validation for selection tensors
        train_idx = self.rng.choice(
            len(partitions.train),
            size=min(int(self.data_cfg["train_fit_proteins"]), len(partitions.train)),
            replace=False,
        )
        val_idx = self.rng.choice(
            len(partitions.validation),
            size=min(int(self.data_cfg["validation_eval_proteins"]), len(partitions.validation)),
            replace=False,
        )
        train_rows = [partitions.train[i] for i in train_idx]
        val_rows = [partitions.validation[i] for i in val_idx]
        print(f"[evidence] scoring anchor on train_fit={len(train_rows)} validation={len(val_rows)}", flush=True)
        # Features from sealed cache by protein id order in cohort
        id_to_i = {r["protein_id"]: i for i, r in enumerate(anchor["cohort"].rows["train"])}
        id_to_v = {r["protein_id"]: i for i, r in enumerate(anchor["cohort"].rows["validation"])}
        x_train_all = anchor["cache"].load("train")
        x_val_all = anchor["cache"].load("validation")
        x_tr = np.stack([x_train_all[id_to_i[r["protein_id"]]] for r in train_rows])
        x_va = np.stack([x_val_all[id_to_v[r["protein_id"]]] for r in val_rows])
        work = self.out / "evidence"
        work.mkdir(exist_ok=True)
        preds_tr = predictor.all_predictions(train_rows, x_tr, anchor["fit"], anchor["records"], work / "train_preds")
        preds_va = predictor.all_predictions(val_rows, x_va, anchor["fit"], anchor["records"], work / "val_preds")
        winner = anchor["winner"]
        base_tr = preds_tr[winner]
        base_va = preds_va[winner]
        # Propagate for hierarchy closure
        go = predictor.go
        base_tr = go.propagate_max(base_tr).tocsr()
        base_va = go.propagate_max(base_va).tocsr()
        pack_tr = self._pack(train_rows, base_tr, profiles, go)
        pack_va = self._pack(val_rows, base_va, profiles, go)
        evidence = {
            "train_rows": train_rows,
            "validation_rows": val_rows,
            "train": pack_tr,
            "validation": pack_va,
            "train_idx": train_idx.tolist(),
            "validation_idx": val_idx.tolist(),
            "anchor_predictions_train": preds_tr,
            "anchor_predictions_validation": preds_va,
        }
        dump(
            self.out / "evidence_summary.json",
            {
                "train_proteins": len(train_rows),
                "validation_proteins": len(val_rows),
                "terms": len(self.topo["terms"]),
                "observed_train": int(pack_tr["observed"].sum()),
                "observed_validation": int(pack_va["observed"].sum()),
            },
        )
        return evidence

    def _pack(self, rows, baseline_sp, profiles, go):
        # Map sparse baseline from GO term order into topo order dense arrays
        T = len(self.topo["terms"])
        N = len(rows)
        F = profiles.features.shape[1]
        baseline = np.zeros((N, T), dtype=np.float32)
        features = np.zeros((N, T, F), dtype=np.float32)
        reliability = np.zeros((N, T), dtype=np.float32)
        targets = np.zeros((N, T), dtype=np.float32)
        observed = np.zeros((N, T), dtype=bool)
        # Broadcast term features
        features[:] = profiles.features[None, :, :]
        # Fill baseline
        go_to_topo = {t: self.topo["index"][t] for t in self.topo["terms"] if t in go.idx}
        coo = baseline_sp.tocoo()
        for r, c, v in zip(coo.row, coo.col, coo.data):
            term = go.terms[c]
            j = go_to_topo.get(term)
            if j is not None:
                baseline[r, j] = max(baseline[r, j], float(v))
        # reliability: prior * whether baseline support exists for parents
        reliability[:] = profiles.reliability_prior[None, :]
        reliability *= (baseline > 0).astype(np.float32)
        # Observed conditional targets: child labeled and all parents labeled (verified)
        parents = self.topo["parents"]
        terms = self.topo["terms"]
        # Precompute candidate negative indices (reliable non-roots)
        cand_neg = [j for j, ps in enumerate(parents) if ps and profiles.reliability_prior[j] > 0]
        label_sets = [{t for t in r["labels"] if t in self.topo["index"]} for r in rows]
        for i, labs in enumerate(label_sets):
            for term in labs:
                j = self.topo["index"][term]
                ps = parents[j]
                if not ps:
                    continue
                if not all(terms[p] in labs for p in ps):
                    continue
                observed[i, j] = True
                targets[i, j] = 1.0
            # explicit negatives: parent labeled, child not, reliability>0
            for j in cand_neg:
                if observed[i, j] or reliability[i, j] <= 0:
                    continue
                ps = parents[j]
                if all(terms[p] in labs for p in ps) and terms[j] not in labs:
                    observed[i, j] = True
                    targets[i, j] = 0.0
        # Enforce baseline hierarchy numerically for the kernel
        baseline = self._project_hierarchy(baseline, parents)
        return {
            "baseline": baseline,
            "features": features,
            "reliability": reliability,
            "targets": targets,
            "observed": observed,
        }

    def _project_hierarchy(self, baseline, parents):
        # Ensure child <= min(parents) by clipping children downward in topo order
        out = baseline.copy()
        for i, ps in enumerate(parents):
            if not ps:
                continue
            cap = out[:, list(ps)].min(axis=1)
            out[:, i] = np.minimum(out[:, i], cap)
        return out

    def train_refinement(self, anchor, evidence):
        from training.trainer import train_refinement

        cfg = {
            "epochs": int(self.train_cfg["epochs"]),
            "batch": int(self.train_cfg["batch"]),
            "lr": float(self.train_cfg["lr"]),
            "weight_decay": float(self.train_cfg.get("weight_decay", 0.0)),
            "feature_dim": int(self.model_cfg["refinement"]["feature_dim"]),
            "max_odds": float(self.model_cfg["refinement"]["max_odds"]),
            "seed": int(self.data_cfg.get("seed", 17)),
        }
        model, history, ck = train_refinement(
            self.topo["parents"], evidence["train"], cfg, self.device, self.out / "fit"
        )
        self.refinement_model = model
        self.refinement_ckpt = ck
        return model

    def select_on_development(self, model, anchor, evidence):
        from training.selection import accept

        native = anchor["native"]
        pack = evidence["validation"]
        rows = evidence["validation_rows"]
        model.eval()
        with torch.inference_mode():
            b = torch.as_tensor(pack["baseline"], device=self.device)
            x = torch.as_tensor(pack["features"], device=self.device)
            r = torch.as_tensor(pack["reliability"], device=self.device)
            # batched forward to limit memory
            chunks = []
            bs = 8
            for i in range(0, len(rows), bs):
                p, _, _ = model(b[i : i + bs], x[i : i + bs], r[i : i + bs])
                chunks.append(p.cpu().numpy())
            refined = np.concatenate(chunks, axis=0)
        # Score mean fixed IA-F via native evaluator on this validation subset
        ev = anchor["predictor"].evaluator(rows)
        # Map topo dense -> GO sparse
        go = anchor["predictor"].go
        refined_sp = self._dense_to_go_sparse(refined, go)
        anchor_sp = self._dense_to_go_sparse(pack["baseline"], go)
        thr = anchor["thresholds"]
        # Use same thresholds for both (development-selected for anchor)
        m_ref = ev.score(refined_sp, thr)
        m_anc = ev.score(anchor_sp, thr)
        delta = m_ref["mean_fixed_f"] - m_anc["mean_fixed_f"]
        ok = accept(delta, float(self.train_cfg["min_delta"]))
        winner = "refined" if ok else "anchor"
        selected = {
            "winner": winner,
            "accepted_refinement": ok,
            "delta_mean_fixed_f": delta,
            "metrics_refined": m_ref,
            "metrics_anchor": m_anc,
            "thresholds": thr,
            "anchor_name": anchor["winner"],
            "checkpoint": str(self.refinement_ckpt),
            "scope": "development validation subsample; not independent confirmation",
        }
        dump(self.out / "selection.json", selected)
        print(
            f"[selection] winner={winner} delta={delta:+.5f} "
            f"refined={m_ref['mean_fixed_f']:.5f} anchor={m_anc['mean_fixed_f']:.5f}",
            flush=True,
        )
        self.selected = selected
        self._val_refined = refined
        self._val_rows = rows
        return selected

    def _dense_to_go_sparse(self, dense, go):
        N, T = dense.shape
        rows, cols, data = [], [], []
        for j, term in enumerate(self.topo["terms"]):
            gi = go.idx.get(term)
            if gi is None:
                continue
            col = dense[:, j]
            nz = np.flatnonzero(col >= 0.01)
            for i in nz:
                rows.append(int(i))
                cols.append(int(gi))
                data.append(float(col[i]))
        if not data:
            return sp.csr_matrix((N, len(go.terms)), dtype=np.float32)
        return sp.csr_matrix((data, (rows, cols)), shape=(N, len(go.terms)), dtype=np.float32)

    def freeze(self, selected):
        dump(
            self.out / "policy_lock.json",
            {
                **selected,
                "frozen": True,
                "refinement_checkpoint_sha256": digest(self.refinement_ckpt),
                "sota_established": False,
            },
        )
        print("[freeze] policy_lock.json written", flush=True)

    def evaluate_independently(self, selected, partitions, profiles, anchor):
        """Independent audit evaluation: apply frozen policy to audit partition."""
        native = anchor["native"]
        predictor = anchor["predictor"]
        # Build audit cohort features
        prepared = Path(self.data_cfg["prepared"])
        audit_cohort = native.Cohort(prepared, self.competitive_cfg, ["train", "validation", "audit"])
        cache = native.FeatureCache(Path(self.data_cfg["features"]), self.competitive_cfg["encoders"]["esm650"], audit_cohort)
        # Limit audit proteins for runtime if needed
        audit_rows = partitions.audit
        max_audit = int(self.data_cfg.get("validation_eval_proteins", 4096))
        if len(audit_rows) > max_audit:
            idx = self.rng.choice(len(audit_rows), size=max_audit, replace=False)
            audit_rows = [audit_rows[i] for i in idx]
            print(f"[audit] subsampled to {len(audit_rows)} proteins for refinement eval", flush=True)
        id_to_a = {r["protein_id"]: i for i, r in enumerate(audit_cohort.rows["audit"])}
        x_all = cache.load("audit")
        x = np.stack([x_all[id_to_a[r["protein_id"]]] for r in audit_rows])
        work = self.out / "audit_evidence"
        if work.exists():
            shutil.rmtree(work)
        preds = predictor.all_predictions(audit_rows, x, anchor["fit"], anchor["records"], work)
        go = predictor.go
        base = go.propagate_max(preds[anchor["winner"]]).tocsr()
        pack = self._pack(audit_rows, base, profiles, go)
        self.refinement_model.eval()
        with torch.inference_mode():
            chunks = []
            b = torch.as_tensor(pack["baseline"], device=self.device)
            feat = torch.as_tensor(pack["features"], device=self.device)
            rel = torch.as_tensor(pack["reliability"], device=self.device)
            for i in range(0, len(audit_rows), 8):
                p, _, _ = self.refinement_model(b[i : i + 8], feat[i : i + 8], rel[i : i + 8])
                chunks.append(p.cpu().numpy())
            refined = np.concatenate(chunks, axis=0)
        refined_sp = self._dense_to_go_sparse(refined, go)
        anchor_sp = self._dense_to_go_sparse(pack["baseline"], go)
        ev = predictor.evaluator(audit_rows)
        thr = selected["thresholds"]
        metrics = {
            "refined": ev.score(refined_sp, thr),
            "anchor": ev.score(anchor_sp, thr),
        }
        dest = self.out / "audit"
        dest.mkdir(exist_ok=True)
        (dest / "predictions").mkdir(exist_ok=True)
        ev.export(dest / "predictions" / "refined.tsv", refined_sp)
        ev.export(dest / "predictions" / "anchor.tsv", anchor_sp)
        ev.truth.to_csv(dest / "truth.tsv", sep="\t", header=False, index=False)
        dump(dest / "metrics.json", metrics)
        if self.eval_cfg.get("official", True):
            native.official(self.competitive_cfg, dest)
        dump(
            dest / "status.json",
            {
                "status": "complete",
                "winner": selected["winner"],
                "n_proteins": len(audit_rows),
                "delta_mean_fixed_f": metrics["refined"]["mean_fixed_f"] - metrics["anchor"]["mean_fixed_f"],
                "scope": "independent audit partition; not temporal SOTA",
                "sota_established": False,
            },
        )
        print(
            f"[audit] refined={metrics['refined']['mean_fixed_f']:.5f} "
            f"anchor={metrics['anchor']['mean_fixed_f']:.5f}",
            flush=True,
        )
        self.audit_metrics = metrics

    def export_results(self, selected):
        summary = {
            "selected": selected,
            "audit_metrics": getattr(self, "audit_metrics", None),
            "sota_established": False,
            "structure_deferred": True,
            "conservation_deferred": True,
            "functional_sites_deferred": True,
        }
        dump(self.out / "summary.json", summary)
        print("[export] summary.json written", flush=True)


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-config", default=str(ROOT / "configs/data.yaml"))
    p.add_argument("--model-config", default=str(ROOT / "configs/model.yaml"))
    p.add_argument("--training-config", default=str(ROOT / "configs/training.yaml"))
    p.add_argument("--evaluation-config", default=str(ROOT / "configs/evaluation.yaml"))
    p.add_argument("--out")
    p.add_argument("--device")
    a = p.parse_args()
    data_cfg = load_yaml(a.data_config)
    model_cfg = load_yaml(a.model_config)
    train_cfg = load_yaml(a.training_config)
    eval_cfg = load_yaml(a.evaluation_config)
    if a.out:
        data_cfg["output"] = str(Path(a.out).resolve())
    if a.device:
        data_cfg["device"] = a.device
    # disk check
    parent = Path(data_cfg["output"]).resolve().parent
    parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(parent).free < data_cfg.get("minimum_free_gib", 5) * 1024**3:
        raise RuntimeError("Insufficient filesystem free space")
    OntologuePipeline(data_cfg, model_cfg, train_cfg, eval_cfg).run()


if __name__ == "__main__":
    main()
