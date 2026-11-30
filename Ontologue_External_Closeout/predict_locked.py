#!/usr/bin/env python3
"""Run locked Competitive Stage winner on an external FASTA (no refit)."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import yaml
from torch import nn

ASPECTS = ("MF", "BP", "CC")
PU_COMMIT = "7e6bce9c27ccf48e5f6860af4a815525032f7d82"
PFA_COMMIT = "402e7632f6627ae4a96eac759f3fde8484071f80"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_fasta(path: Path) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    pid = None
    chunks: list[str] = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if pid is not None:
                    rows.append((pid, "".join(chunks)))
                pid = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)
    if pid is not None:
        rows.append((pid, "".join(chunks)))
    if not rows:
        raise SystemExit(f"Empty FASTA: {path}")
    return rows


def windows(sequence: str, length: int = 1022) -> list[str]:
    return [sequence[i : i + length] for i in range(0, len(sequence), length)]


def embed_means(rows, spec, device, token_budget: int) -> np.ndarray:
    from transformers import AutoModel, AutoTokenizer

    print(f"[embed] {spec['name']}@{spec['revision']}; proteins={len(rows):,}", flush=True)
    tok = AutoTokenizer.from_pretrained(spec["name"], revision=spec["revision"], do_lower_case=False)
    dtype = (
        torch.bfloat16
        if str(device).startswith("cuda") and torch.cuda.is_bf16_supported()
        else torch.float32
    )
    model = (
        AutoModel.from_pretrained(spec["name"], revision=spec["revision"], torch_dtype=dtype)
        .to(device)
        .eval()
    )
    dim = model.config.hidden_size
    jobs = [(i, s) for i, (_pid, seq) in enumerate(rows) for s in windows(seq)]
    jobs.sort(key=lambda p: len(p[1]))
    print(f"[embed] windows={len(jobs):,} width={dim} dtype={dtype}", flush=True)
    sums = np.zeros((len(rows), dim), np.float32)
    counts = np.zeros(len(rows), np.int64)
    batch: list[tuple[int, str]] = []
    completed = 0

    def flush(batch_local):
        nonlocal completed
        seqs = [s for _i, s in batch_local]
        encoded = tok(
            seqs,
            padding=True,
            return_tensors="pt",
            return_special_tokens_mask=True,
            truncation=False,
        )
        special = encoded.pop("special_tokens_mask").to(device).bool()
        encoded = {k: v.to(device) for k, v in encoded.items()}
        mask = encoded["attention_mask"].bool() & ~special
        with torch.inference_mode():
            h = model(**encoded).last_hidden_state.float()
            v = (h * mask.unsqueeze(-1)).sum(1).cpu().numpy()
            n = mask.sum(1).cpu().numpy()
        for (i, s), a, b in zip(batch_local, v, n):
            if int(b) != len(s):
                raise ValueError(f"Residue/token mismatch: {len(s)} vs {b}")
            sums[i] += a
            counts[i] += b
        completed += len(batch_local)
        if completed == len(jobs) or completed // 1000 != (completed - len(batch_local)) // 1000:
            print(f"[embed] {completed:,}/{len(jobs):,} windows", flush=True)

    for job in jobs:
        if batch and (len(job[1]) + 2) * (len(batch) + 1) > token_budget:
            flush(batch)
            batch = []
        batch.append(job)
    if batch:
        flush(batch)
    expected = np.array([len(seq) for _pid, seq in rows], dtype=np.int64)
    if not np.array_equal(counts, expected):
        raise ValueError("Incomplete residue coverage")
    result = (sums / counts[:, None]).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite embeddings")
    del model
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return result


def native_pu(path: Path, commit: str):
    actual = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if actual != commit:
        raise ValueError(f"PU-GO revision mismatch: {actual} != {commit}")
    spec = importlib.util.spec_from_file_location("published_pugo_nn", path / "nn.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PUModel


def native_ontology(pfa_repo: Path, ontology: Path, ia: Path):
    actual = subprocess.check_output(
        ["git", "-C", str(pfa_repo), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual != PFA_COMMIT:
        raise ValueError(f"PFA revision mismatch: {actual} != {PFA_COMMIT}")
    sys.path.insert(0, str(pfa_repo / "src"))
    from cafa6.knn_sharp import Ontology, to_submission

    return Ontology(str(ontology), str(ia)), to_submission


def build_head(PUModel, terms, counts, dim, cfg, device, seed):
    torch.manual_seed(seed)
    model = PUModel(
        len(terms),
        float(cfg["prior"]),
        0.0,
        "pu_ranking_multi",
        dict(zip(terms, counts)),
        device=device,
    )
    model.dgpro.net[0].linear = nn.Linear(dim, model.dgpro.net[0].linear.out_features)
    return model.to(device)


def sparse_scores(model, x, device, batch_size, top=1500, minimum=0.01):
    model.eval()
    blocks = []
    with torch.inference_mode():
        for i in range(0, len(x), batch_size):
            p = model.predict(torch.as_tensor(np.array(x[i : i + batch_size]), device=device))
            v, j = p.topk(min(top, p.shape[1]), dim=1)
            v = v.cpu().numpy()
            j = j.cpu().numpy()
            a, b = np.nonzero(v >= minimum)
            blocks.append(sp.csr_matrix((v[a, b], (a, j[a, b])), shape=(len(v), model.nb_gos)))
    return sp.vstack(blocks, format="csr")


def export_tsv(path: Path, ids, matrix: sp.csr_matrix, ontology, to_submission):
    path.parent.mkdir(parents=True, exist_ok=True)
    p = to_submission(matrix, top_k=1500, min_score=0.01).tocsr()
    with path.open("w") as handle:
        for i, protein in enumerate(ids):
            for j, v in zip(p.indices[p.indptr[i] : p.indptr[i + 1]], p.data[p.indptr[i] : p.indptr[i + 1]]):
                handle.write(f"{protein}\t{ontology.terms[j]}\t{v:.3f}\n")
    print(f"[export] {path} rows={p.nnz:,} proteins={len(ids):,}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True, help="Ontologue_Unified root")
    p.add_argument("--config", required=True)
    p.add_argument("--prepared", required=True, help="development prepared dir (lock check)")
    p.add_argument("--fit", required=True)
    p.add_argument("--fasta", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--encoder", default="esm650")
    args = p.parse_args()

    repo = Path(args.repo).resolve()
    sys.path.insert(0, str(repo))
    fit = Path(args.fit)
    if not fit.is_absolute():
        fit = (repo / fit).resolve()
    prepared = Path(args.prepared)
    if not prepared.is_absolute():
        prepared = (repo / prepared).resolve()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"Output already exists: {out}")
    out.mkdir(parents=True)

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = repo / cfg_path
    cfg = yaml.safe_load(cfg_path.read_text())["competitive"]
    lock = json.loads((fit / "selection_lock.json").read_text())
    prepared_sha = digest(prepared / "manifest.json")
    if not lock["passes_point_gate"]:
        raise SystemExit("Development gate failed; refuse locked inference")
    if lock["prepared"] != prepared_sha:
        raise SystemExit("Prepared manifest does not match selection lock")
    if lock["config"] != cfg:
        raise SystemExit("Config does not match selection lock")
    if lock["validation_metrics_sha256"] != digest(fit / "metrics.json"):
        raise SystemExit("metrics.json does not match selection lock")
    if lock["native_revisions"]["PU-GO"] != PU_COMMIT:
        raise SystemExit("PU-GO revision in lock unexpected")

    winner = lock["winner"]
    name = winner.removeprefix("fallback-")
    if name in ("sharp-vote", "frequency"):
        raise SystemExit(f"Winner {winner} has no neural checkpoints for external inference")

    rows = load_fasta(Path(args.fasta))
    ids = [pid for pid, _seq in rows]
    spec = cfg["encoders"][args.encoder]
    if lock["feature_identity"]["model"] != spec:
        raise SystemExit("Encoder spec mismatch vs selection lock feature identity")

    x = embed_means(rows, spec, args.device, cfg["token_budget"])
    np.save(out / "embeddings.npy", x)
    (out / "ids.json").write_text(json.dumps(ids) + "\n")

    man = json.loads((prepared / "manifest.json").read_text())
    ontology, to_submission = native_ontology(
        Path(cfg["pfa_repo"]), Path(man["config"]["ontology"]), Path(cfg["ia"])
    )
    PUModel = native_pu(Path(cfg["pu_repo"]), PU_COMMIT)

    scores = sp.csr_matrix((len(ids), len(ontology.terms)), dtype=np.float32)
    for asp in ASPECTS:
        rec = lock["checkpoints"][f"{asp}-{name}"]
        ck = fit / rec["checkpoint"]
        if digest(ck) != rec["sha256"]:
            raise SystemExit(f"Checkpoint checksum failure: {asp}-{name}")
        model = build_head(
            PUModel, rec["terms"], rec["counts"], rec["dim"], cfg, args.device, rec["seed"]
        )
        model.load_state_dict(torch.load(ck, map_location=args.device, weights_only=True))
        local = sparse_scores(model, x, args.device, cfg["batch"])
        coo = local.tocoo()
        cols = np.array([ontology.idx[rec["terms"][j]] for j in coo.col])
        lifted = sp.csr_matrix((coo.data, (coo.row, cols)), shape=scores.shape)
        scores = scores + lifted
        del model
        if str(args.device).startswith("cuda"):
            torch.cuda.empty_cache()
        print(f"[predict] {asp}-{name} done", flush=True)

    pred_dir = out / "predictions"
    export_tsv(pred_dir / f"{winner}.tsv", ids, scores, ontology, to_submission)

    # Official CAFA tables against supplied truth if present beside fasta
    truth = Path(args.fasta).resolve().parent / "truth.tsv"
    if truth.exists():
        import shutil

        pred_only = out / "cafa_predictions"
        pred_only.mkdir()
        (pred_only / f"{winner}.tsv").write_bytes((pred_dir / f"{winner}.tsv").read_bytes())
        (out / "truth.tsv").write_bytes(truth.read_bytes())
        if shutil.which("cafaeval"):
            cmd = [
                "cafaeval",
                cfg["ontology_for_cli"],
                str(pred_only),
                str(out / "truth.tsv"),
                "-ia",
                cfg["ia"],
                "-norm",
                "cafa",
                "-prop",
                "max",
                "-no_orphans",
                "-th_step",
                "0.01",
                "-threads",
                str(cfg["threads"]),
                "-out_dir",
                str(out / "official"),
            ]
            print("[official]", " ".join(cmd), flush=True)
            subprocess.run(cmd, check=True)

    status = {
        "winner": winner,
        "n_proteins": len(ids),
        "encoder": args.encoder,
        "selection_lock_sha256": digest(fit / "selection_lock.json"),
        "embeddings_sha256": digest(out / "embeddings.npy"),
        "scope": "external BioReason-Pro 2 inference; not SOTA; temporal fairness not established",
    }
    (out / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    print(json.dumps(status, indent=2), flush=True)


if __name__ == "__main__":
    main()
