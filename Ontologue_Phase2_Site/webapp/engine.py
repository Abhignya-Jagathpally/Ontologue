"""Serve Ontologue_Research contemporary (or historical) predictors for the Phase II site.

Does not import or modify the hosted PFA HiGO-R2 webapp. Loads locked artifacts from an
Ontologue_Research run directory and returns per-protein GO predictions.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
from pathlib import Path

import scipy.sparse as sp
import torch
import yaml

from .names import go_names
from .parse import identity_bin

ASPECTS = ("MF", "BP", "CC")
NS = {"MF": "molecular_function", "BP": "biological_process", "CC": "cellular_component"}
ROOTS = {"GO:0003674", "GO:0008150", "GO:0005575"}


def _expand(cfg):
    def expand(x):
        if isinstance(x, str):
            return os.path.expanduser(os.path.expandvars(x))
        if isinstance(x, list):
            return [expand(v) for v in x]
        if isinstance(x, dict):
            return {k: expand(v) for k, v in x.items()}
        return x

    return expand(cfg)


def load_config(path: str | Path) -> dict:
    return _expand(yaml.safe_load(Path(path).read_text()))


class ServingEngine:
    """Lazy-loaded predictor bound to Ontologue_Research artifacts."""

    def __init__(self, config: dict):
        self.config = config
        self.lock = threading.Lock()
        self._ready = False
        self.track = config.get("track", "contemporary")
        self.device = config.get("device", "cpu")
        self.research_root = Path(config["research_root"]).resolve()
        self.run_dir = Path(config["run_dir"]).resolve()
        self.runtime = Path(config["runtime"]).resolve()
        self.work_root = Path(config.get("work_root") or (self.run_dir.parent / "phase2_serve_work")).resolve()
        self.work_root.mkdir(parents=True, exist_ok=True)
        self.names: dict[str, str] = {}
        self.policy: dict = {}
        self.thresholds: dict[str, float] = {}
        self.winner = ""
        self.predictor = None
        self.records = None
        self.fit = None
        self.go = None
        self.cfg = None
        self.claim = {
            "sota_established": False,
            "track": self.track,
            "scope": "Phase II duplicate site over Ontologue_Research; live HiGO-R2 site untouched",
        }

    @property
    def loaded(self) -> bool:
        return self._ready

    def load(self) -> None:
        with self.lock:
            if self._ready:
                return
            print(f"[phase2] loading Ontologue_Research track={self.track} from {self.run_dir}", flush=True)
            if self.device.startswith("cuda") and not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but unavailable")
            sys.path.insert(0, str(self.research_root / "engine"))
            sys.path.insert(0, str(self.research_root))
            if self.track == "contemporary":
                self._load_contemporary()
            elif self.track == "historical":
                self._load_historical()
            else:
                raise ValueError(f"Unknown track {self.track!r}; use contemporary or historical")
            self._ready = True
            print(
                f"[phase2] ready winner={self.winner} thresholds={self.thresholds} "
                f"terms={len(self.go.terms):,} device={self.device}",
                flush=True,
            )

    def _merge_training(self, base: dict, training: dict) -> dict:
        cfg = dict(base)
        cfg.update(training)
        return cfg

    def _load_contemporary(self) -> None:
        import competitive_stage as native
        from contemporary.model import Predictor

        run = self.run_dir
        policy = json.loads((run / "policy_lock.json").read_text())
        status = json.loads((run / "status.json").read_text())
        if status.get("sota_established"):
            raise ValueError("Refusing a run that claims SOTA without independent confirmation")
        runtime_yaml = self.runtime / "configs" / "competitive_local.yaml"
        base = yaml.safe_load(runtime_yaml.read_text())["competitive"]
        run_lock = json.loads((run / "run_lock.json").read_text())
        training = run_lock["settings"]["training"]
        cfg = self._merge_training(base, training)
        # Keep ontology / IA from the locked competitive config used at training time.
        cfg["ontology_for_cli"] = run_lock["data"]["ontology"]
        cfg["ia"] = run_lock["training"]["ia"]
        cfg["ia_sha256"] = run_lock["ia"]
        prepared = run / "prepared"
        cohort = native.Cohort(prepared, cfg, ["train", "validation"])
        spec = cfg["encoders"]["esm650"]
        cache = native.FeatureCache(run / "features", spec, cohort)
        # Touch train features so Predictor can build reference matrices.
        cache.load("train")
        cache.load("validation")
        from ontologue.io import digest

        predictor = Predictor(cfg, cohort, cache, self.device)
        fit = run / "fit"
        records = predictor.load_records(fit)
        if policy["model_lock_sha256"] != digest(fit / "model_lock.json"):
            raise ValueError("policy_lock model checksum mismatch")
        winner = policy["winner"]
        thresholds = policy["thresholds"][winner]
        self.policy = policy
        self.winner = winner
        self.thresholds = {a: float(thresholds[a]) for a in ASPECTS}
        self.predictor = predictor
        self.records = records
        self.fit = fit
        self.go = predictor.go
        self.cfg = cfg
        self.names = go_names(cfg["ontology_for_cli"])
        self.claim.update(
            {
                "winner": winner,
                "run_dir": str(run),
                "policy_scope": policy.get("scope"),
                "external_note": "BioReason-Pro 2 public diagnostic; SOTA not established",
            }
        )

    def _load_historical(self) -> None:
        from ontologue_final.pipeline import LockedModel, read_json

        settings = {
            "competitive_config": self.config["competitive_config"],
            "prepared": self.config["prepared"],
            "fit": self.config["fit"],
            "cache": self.config["cache"],
            "device": self.device,
            "min_delta": self.config.get("min_delta", 0.005),
            "output": str(self.work_root / "historical_load"),
        }
        model = LockedModel(
            settings["competitive_config"],
            settings["prepared"],
            settings["fit"],
            settings["cache"],
            settings["device"],
        )
        policy_path = Path(self.config["policy_lock"])
        policy = read_json(policy_path)
        winner = policy["winner"]
        self.policy = policy
        self.winner = winner
        self.thresholds = {a: float(policy["thresholds"][a]) for a in ASPECTS}
        self.predictor = model
        self.records = None
        self.fit = Path(settings["fit"])
        self.go = model.go
        self.cfg = model.cfg
        self.names = go_names(model.cohort.ontology)
        self.claim.update(
            {
                "winner": winner,
                "run_dir": str(self.run_dir),
                "policy_scope": policy.get("scope"),
                "external_note": "Historical BCE-17 lock; SOTA not established",
            }
        )

    def _score_contemporary(self, rows, features, work: Path):
        p = self.predictor
        w = self.winner
        method_map = {
            "dgpro": ["dgpro"],
            "dgpro-max": ["dgpro"],
            "semantic": ["semantic"],
            "semantic-max": ["semantic"],
            "semantic-shuffled": ["semantic-shuffled"],
            "max-all": ["dgpro"],
            "sharp": [],
            "embedding": [],
        }
        methods = method_map.get(w)
        if methods is None:
            raise ValueError(f"Unsupported contemporary winner {w!r}")

        neural = {}
        if methods:
            original = list(self.cfg["methods"])
            self.cfg["methods"] = methods
            try:
                neural = p.predict_models(rows, features, self.fit, self.records)
            finally:
                self.cfg["methods"] = original

        sharp = None
        embedding = None
        if w in ("sharp", "dgpro-max", "semantic-max", "max-all"):
            sharp = p.sharp(rows, work / "diamond")
        if w in ("embedding", "max-all"):
            embedding = p.embedding(rows, features)

        if w == "dgpro":
            return neural["dgpro"], sharp
        if w == "sharp":
            return sharp, sharp
        if w == "embedding":
            return embedding, sharp
        if w == "dgpro-max":
            return neural["dgpro"].maximum(sharp).tocsr(), sharp
        if w == "semantic":
            return neural["semantic"], sharp
        if w == "semantic-max":
            return neural["semantic"].maximum(sharp).tocsr(), sharp
        if w == "semantic-shuffled":
            return neural["semantic-shuffled"], sharp
        if w == "max-all":
            return neural["dgpro"].maximum(sharp).maximum(embedding).tocsr(), sharp
        raise ValueError(f"Unsupported contemporary winner {w!r}")

    def _score_historical(self, rows, features, work: Path):
        from ontologue_final.policy import combine

        m = self.predictor
        matrices = m.evidence(rows, features, work / "evidence")
        selected = m.candidate(self.winner, matrices)
        return selected, matrices[1]  # neural evidence pack order: neural, sharp, embedding

    def _nearest_from_diamond(self, rows, work: Path, k: int = 5):
        hits_path = work / "diamond" / "hits.tsv"
        identity_path = work / "diamond" / "identity.tsv"
        by: dict[str, list[dict]] = {r["protein_id"]: [] for r in rows}
        if hits_path.exists():
            for line in hits_path.read_text().splitlines():
                if not line.strip():
                    continue
                q, s, pident, bits = line.split("\t")[:4]
                if q == s:
                    continue
                by.setdefault(q, []).append(
                    {
                        "id": s,
                        "organism": "",
                        "split": "train",
                        "pident": float(pident),
                        "qcov": float("nan"),
                        "bits": float(bits),
                        "evalue": float("nan"),
                    }
                )
        for q, hits in by.items():
            hits.sort(key=lambda h: (-h["bits"], -h["pident"], h["id"]))
            by[q] = hits[:k]
        # Fill max identity from identity.tsv when present.
        max_id = {r["protein_id"]: -1.0 for r in rows}
        if identity_path.exists():
            for i, line in enumerate(identity_path.read_text().splitlines()):
                if i == 0 and line.startswith("protein_id"):
                    continue
                pid, best, n_hits = line.split("\t")[:3]
                max_id[pid] = float(best)
        return by, max_id

    def _format_results(self, rows, matrix: sp.csr_matrix, nearest, max_id) -> list[dict]:
        from cafa6.knn_sharp import to_submission

        go = self.go
        out = []
        for start in range(0, len(rows), 64):
            chunk = rows[start : start + 64]
            raw = to_submission(matrix[start : start + 64], top_k=1500, min_score=0.01)
            closed = go.propagate_max(raw).tocsr()
            for i, row in enumerate(chunk):
                pid = row["protein_id"]
                scores = []
                indptr = closed.indptr
                for j, v in zip(closed.indices[indptr[i] : indptr[i + 1]], closed.data[indptr[i] : indptr[i + 1]]):
                    term = go.terms[j]
                    if term in ROOTS:
                        continue
                    ns = int(go.ns[j])
                    aspect = ASPECTS[ns]
                    scores.append(
                        {
                            "term": term,
                            "name": self.names.get(term, ""),
                            "score": float(v),
                            "aspect": aspect,
                        }
                    )
                scores.sort(key=lambda s: (-s["score"], s["term"]))
                above = {a: [] for a in ASPECTS}
                for s in scores:
                    if s["score"] + 1e-8 >= self.thresholds[s["aspect"]]:
                        above[s["aspect"]].append(s)
                mid = float(max_id.get(pid, -1.0))
                hits = nearest.get(pid, [])
                out.append(
                    {
                        "id": pid,
                        "length": len(row["sequence"]),
                        "taxon": row.get("taxon"),
                        "organism": "",
                        "max_identity": mid if mid >= 0 else (hits[0]["pident"] if hits else -1.0),
                        "identity_bin": identity_bin(mid if mid >= 0 else (hits[0]["pident"] if hits else -1.0)),
                        "n_hits": len(hits),
                        "nearest": hits,
                        "above_threshold": above,
                        "scores": scores,
                        "method": self.winner,
                        "thresholds": dict(self.thresholds),
                    }
                )
        return out

    def predict(self, records: list[dict]) -> list[dict]:
        if not self._ready:
            self.load()
        rows = [
            {
                "protein_id": r["id"],
                "sequence": r["seq"],
                "labels": [],
                "group": r["id"],
                "taxon": r.get("taxon"),
            }
            for r in records
        ]
        work = Path(tempfile.mkdtemp(prefix="phase2_", dir=str(self.work_root)))
        try:
            print(f"[phase2] predict n={len(rows)} work={work}", flush=True)
            features = self.predictor.query_features(rows, work / "cache")
            if self.track == "contemporary":
                matrix, _sharp = self._score_contemporary(rows, features, work)
                diamond_root = work
            else:
                matrix, _sharp = self._score_historical(rows, features, work)
                diamond_root = work / "evidence"
            nearest, max_id = self._nearest_from_diamond(rows, diamond_root)
            results = self._format_results(rows, matrix, nearest, max_id)
            print(f"[phase2] done n={len(results)} winner={self.winner}", flush=True)
            return results
        finally:
            # Keep last failed workspaces for diagnosis; successful ones are removed.
            try:
                shutil.rmtree(work)
            except OSError:
                pass

    def health(self) -> dict:
        return {
            "status": "ok",
            "loaded": self._ready,
            "track": self.track,
            "winner": self.winner or None,
            "sota_established": False,
            "research_root": str(self.research_root),
            "run_dir": str(self.run_dir),
        }
