"""Stage 7: score every available model/baseline together on the same test
set, with the same metrics, in the same run.

Per research_workspace/GUARDRAILS.md's "one discipline missing from every
failed track": no novel result (forward_head, reverse_retriever) means
anything until it is benchmarked against mean_pool_baseline AND
triv3_baseline in this same call. This module is written so that comparison
is structurally unavoidable -- every scoreable model is scored into one
table, always printed side by side, never one model evaluated alone.

Flat function module (no classes) -- see pipeline/config.py and main.py for
the style this project follows.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

from pipeline.config import log

# Threshold sweep for Fmax/Smin, per the brief: 0.00 .. 1.00 step 0.01.
THRESHOLD_SWEEP = np.round(np.arange(0.0, 1.01, 0.01), 2)
MCC_THRESHOLD = 0.5  # fixed operating point for the binary-prediction metrics (AUC/AUPR use raw scores)
ALL_METRIC_NAMES = ["fmax", "smin", "aupr", "auc", "mcc"]


# ---------------------------------------------------------------------------
# Binarization
# ---------------------------------------------------------------------------

def binarize_go_ids(go_ids_list: list, term_vocab: list) -> np.ndarray:
    """Turn a list[list[str]] of per-protein GO ids into a dense
    (n_proteins, vocab_size) 0/1 matrix indexed by term_vocab order."""
    term_index = {term: i for i, term in enumerate(term_vocab)}
    n = len(go_ids_list)
    vocab_size = len(term_vocab)
    y_true = np.zeros((n, vocab_size), dtype=np.float32)  # (n, vocab_size)
    n_unknown = 0
    for i, terms in enumerate(go_ids_list):
        for term in terms or []:
            j = term_index.get(term)
            if j is None:
                n_unknown += 1
            else:
                y_true[i, j] = 1.0
    if n_unknown:
        print(
            f"[evaluate] binarize_go_ids: {n_unknown} ground-truth annotations fell outside "
            f"term_vocab (ignored -- vocab_size={vocab_size})"
        )
    return y_true


# ---------------------------------------------------------------------------
# Metric functions
# ---------------------------------------------------------------------------

def macro_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Per-term ROC-AUC via sklearn.roc_auc_score, macro-averaged across
    terms. Terms with zero positives or zero negatives in the test set have
    no well-defined ROC curve and are skipped from the average."""
    n_terms = y_true.shape[1]
    scores = []
    skipped = 0
    for j in range(n_terms):
        col = y_true[:, j]
        if col.sum() == 0 or col.sum() == len(col):
            skipped += 1
            continue
        scores.append(roc_auc_score(col, y_score[:, j]))
    print(f"[evaluate]   AUC: {len(scores)}/{n_terms} terms scored, {skipped} skipped (zero positives or zero negatives)")
    return float(np.mean(scores)) if scores else float("nan")


def macro_aupr(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Per-term AUPR (average precision) via sklearn, macro-averaged across
    terms. Terms with zero positive test examples have no well-defined
    precision-recall curve and are skipped from the average."""
    n_terms = y_true.shape[1]
    scores = []
    skipped = 0
    for j in range(n_terms):
        col = y_true[:, j]
        if col.sum() == 0:
            skipped += 1
            continue
        scores.append(average_precision_score(col, y_score[:, j]))
    print(f"[evaluate]   AUPR: {len(scores)}/{n_terms} terms scored, {skipped} skipped (zero positive test examples)")
    return float(np.mean(scores)) if scores else float("nan")


def macro_mcc(y_true: np.ndarray, y_score: np.ndarray, threshold: float = MCC_THRESHOLD) -> float:
    """Per-term Matthews correlation coefficient at a fixed 0.5 score
    threshold, macro-averaged across terms. Terms with zero positives or
    zero negatives are undefined (MCC denominator is zero) and are skipped."""
    n_terms = y_true.shape[1]
    y_pred = (y_score >= threshold).astype(int)  # (n, vocab_size)
    scores = []
    skipped = 0
    for j in range(n_terms):
        col = y_true[:, j]
        if col.sum() == 0 or col.sum() == len(col):
            skipped += 1
            continue
        scores.append(matthews_corrcoef(col, y_pred[:, j]))
    print(f"[evaluate]   MCC: {len(scores)}/{n_terms} terms scored at threshold={threshold}, {skipped} skipped (zero positives or zero negatives)")
    return float(np.mean(scores)) if scores else float("nan")


def compute_fmax(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """CAFA-style Fmax: max over a 0.00..1.00 (step 0.01) threshold sweep of
    the F1 built from PER-PROTEIN precision/recall (not per-term) -- this is
    the standard CAFA protocol (Zhou et al. 2019 CAFA2; also how the
    installed `cafaeval` package scores it): at each threshold, precision is
    averaged over the m proteins that have at least one predicted term
    (CAFA's own normalization -- proteins with zero predictions do not
    drag precision down, they simply do not contribute to it), while recall
    is averaged over all n proteins (a protein with zero predictions still
    contributes a recall of 0). F1 is then the harmonic mean of those two
    macro-averaged values, and Fmax is the best F1 across the sweep.
    """
    n = y_true.shape[0]
    y_true_bool = y_true.astype(bool)
    best_f1, best_t = 0.0, 0.0
    for t in THRESHOLD_SWEEP:
        y_pred = y_score >= t  # (n, vocab_size)
        tp = np.logical_and(y_pred, y_true_bool).sum(axis=1)  # (n,)
        pred_count = y_pred.sum(axis=1)  # (n,)
        true_count = y_true_bool.sum(axis=1)  # (n,)

        has_pred = pred_count > 0
        m = int(has_pred.sum())
        precision = float((tp[has_pred] / pred_count[has_pred]).sum() / m) if m else 0.0

        recall_per_protein = np.divide(
            tp, true_count, out=np.zeros_like(tp, dtype=np.float64), where=true_count > 0
        )
        recall = float(recall_per_protein.sum() / n) if n else 0.0

        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    print(f"[evaluate]   Fmax: {best_f1:.4f} at threshold={best_t:.2f} (per-protein precision/recall macro-average, CAFA convention)")
    return best_f1


def compute_smin(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Approximate, UNWEIGHTED Smin: min over the same 0.00..1.00 threshold
    sweep of sqrt(ru^2 + mi^2), where mi (misinformation) is the average
    per-protein false-positive count and ru (remaining uncertainty) is the
    average per-protein false-negative count. Real CAFA Smin weights each
    term by its Information Accretion (IA); this project has no real IA
    file wired in yet (see pipeline/go_vocabulary.py's synthetic placeholder
    hierarchy), so every term here is weighted 1.0 -- this is an
    approximation, not the real CAFA metric, until real IA values land.
    """
    print("[evaluate]   Smin: UNWEIGHTED approximation (all term weights=1.0 -- no real Information Accretion file configured)")
    n = y_true.shape[0]
    y_true_bool = y_true.astype(bool)
    best_s, best_t = float("inf"), 0.0
    for t in THRESHOLD_SWEEP:
        y_pred = y_score >= t
        fp = np.logical_and(y_pred, ~y_true_bool).sum(axis=1)  # (n,) false positives per protein
        fn = np.logical_and(~y_pred, y_true_bool).sum(axis=1)  # (n,) false negatives per protein
        mi = float(fp.mean()) if n else 0.0
        ru = float(fn.mean()) if n else 0.0
        s = (ru ** 2 + mi ** 2) ** 0.5
        if s < best_s:
            best_s, best_t = s, float(t)
    print(f"[evaluate]   Smin: {best_s:.4f} at threshold={best_t:.2f}")
    return best_s


def score_all_metrics(y_true: np.ndarray, y_score: np.ndarray, metric_names: list) -> dict:
    """Compute whichever of fmax/smin/aupr/auc/mcc are requested for one
    (y_true, y_score) pair and return a flat {metric_name: float} dict."""
    out = {}
    if "fmax" in metric_names:
        out["fmax"] = compute_fmax(y_true, y_score)
    if "smin" in metric_names:
        out["smin"] = compute_smin(y_true, y_score)
    if "aupr" in metric_names:
        out["aupr"] = macro_aupr(y_true, y_score)
    if "auc" in metric_names:
        out["auc"] = macro_auc(y_true, y_score)
    if "mcc" in metric_names:
        out["mcc"] = macro_mcc(y_true, y_score)
    return out


# ---------------------------------------------------------------------------
# Per-model scoring (each returns a (n, vocab_size) float matrix, or None +
# a printed reason if that model/baseline is not usable right now)
# ---------------------------------------------------------------------------

def _score_mean_pool(model: dict, split: dict, term_vocab: list) -> Optional[np.ndarray]:
    """Run MeanPoolBaseline over split embeddings -> sigmoid probabilities."""
    baseline = model.get("mean_pool_baseline")
    if baseline is None:
        print("[evaluate] mean_pool_baseline: SKIPPED (not present in model dict)")
        return None
    embeddings = split["embeddings"]  # (n, hidden_dim)
    if embeddings.shape[0] == 0:
        print("[evaluate] mean_pool_baseline: SKIPPED (empty split)")
        return None
    try:
        device = next(baseline.parameters()).device  # respect wherever this model already lives
    except StopIteration:
        device = embeddings.device
    baseline.eval()
    with torch.no_grad():
        logits = baseline(embeddings.to(device))  # (n, vocab_size)
        scores = torch.sigmoid(logits).detach().cpu().numpy()
    if scores.shape[1] != len(term_vocab):
        print(
            f"[evaluate] mean_pool_baseline: SKIPPED (output dim {scores.shape[1]} != "
            f"term_vocab size {len(term_vocab)} -- still the build_model placeholder, not "
            f"rebuilt/retrained against the real vocabulary yet)"
        )
        return None
    print(f"[evaluate] mean_pool_baseline: scored -> matrix shape {scores.shape}")
    return scores


def _score_triv3(model: dict, split: dict, term_vocab: list) -> Optional[np.ndarray]:
    """Every protein gets the identical score row: 1.0 for the fitted top-k
    terms, 0.0 elsewhere (TRIV-3 has no per-protein signal by design)."""
    baseline = model.get("triv3_baseline")
    if baseline is None or not getattr(baseline, "top_terms", None):
        print("[evaluate] triv3_baseline: SKIPPED (not present, or .fit(training_ranking) was never called -- top_terms is empty)")
        return None
    n = split["embeddings"].shape[0]
    if n == 0:
        print("[evaluate] triv3_baseline: SKIPPED (empty split)")
        return None
    term_index = {term: i for i, term in enumerate(term_vocab)}
    row = np.zeros(len(term_vocab), dtype=np.float32)
    n_missing = 0
    for term in baseline.top_terms:
        j = term_index.get(term)
        if j is None:
            n_missing += 1
        else:
            row[j] = 1.0
    if n_missing:
        print(f"[evaluate] triv3_baseline: {n_missing}/{len(baseline.top_terms)} top-terms not found in term_vocab (ignored)")
    scores = np.tile(row, (n, 1))  # (n, vocab_size), identical row repeated
    print(f"[evaluate] triv3_baseline: scored -> matrix shape {scores.shape} (top_terms={baseline.top_terms})")
    return scores


def _score_forward_head(model: dict, split: dict, term_vocab: list, split_name: str = "test") -> Optional[np.ndarray]:
    """Seq->GO generation head. Needs raw sequence text (not just pooled
    embeddings) to build prompts -- skips cleanly if that isn't available."""
    head = model.get("forward_head")
    if head is None:
        print("[evaluate] forward_head: SKIPPED (not present in model dict)")
        return None
    sequences = split.get("sequences")
    if not sequences:
        print(
            f"[evaluate] forward_head: SKIPPED (features['{split_name}'] has no raw 'sequences' field -- "
            "ForwardHead.generate_go_terms needs sequence text to build seq->GO prompts, and "
            "feature_extraction.py only carries forward embeddings/go_ids/protein_ids)"
        )
        return None
    try:
        predicted_lists = head.generate_go_terms(sequences)  # list[list[str]], one per protein
    except Exception as exc:  # generation can fail for many reasons (OOM, bad checkpoint, etc.)
        print(f"[evaluate] forward_head: SKIPPED (generate_go_terms failed: {exc})")
        return None
    term_index = {term: i for i, term in enumerate(term_vocab)}
    scores = np.zeros((len(sequences), len(term_vocab)), dtype=np.float32)
    for i, terms in enumerate(predicted_lists):
        for term in terms:
            j = term_index.get(term)
            if j is not None:
                scores[i, j] = 1.0
    print(f"[evaluate] forward_head: scored -> matrix shape {scores.shape} (binary presence/absence, not calibrated probabilities)")
    return scores


def _check_reverse_retriever(model: dict) -> None:
    """ReverseRetriever does GO->sequence retrieval, the opposite task from
    everything else scored here (seq->GO term prediction). It has no
    per-term score vector to compare against Fmax/Smin/AUC/AUPR/MCC, so it
    is always reported as skipped rather than forced into a shape it
    doesn't produce."""
    retriever = model.get("reverse_retriever")
    if retriever is None:
        print("[evaluate] reverse_retriever: SKIPPED (not present in model dict)")
    else:
        print(
            "[evaluate] reverse_retriever: SKIPPED (performs GO->sequence retrieval, not "
            "sequence->GO scoring -- not comparable via these term-prediction metrics; "
            "evaluate it separately, e.g. retrieval@k against held-out query GO sets)"
        )


# ---------------------------------------------------------------------------
# Comparison table + per-split orchestration
# ---------------------------------------------------------------------------

def _print_comparison_table(split_results: dict, metric_names: list, split_name: str) -> None:
    """Always-visible, plain-text side-by-side table -- per GUARDRAILS.md,
    no result here is meaningful unless it is seen next to the baselines."""
    print(f"\n[evaluate] ==== {split_name.upper()} comparison table (mean_pool_baseline + TRIV-3 mandatory per GUARDRAILS.md) ====")
    if not split_results:
        print(f"[evaluate] (nothing scored on {split_name} -- see SKIPPED lines above)")
        return
    header = f"{'model':<22}" + "".join(f"{m:>10}" for m in metric_names)
    print(header)
    print("-" * len(header))
    for name, row in split_results.items():
        print(f"{name:<22}" + "".join(f"{row.get(m, float('nan')):>10.4f}" for m in metric_names))
    print("-" * len(header))
    has_mean_pool = "mean_pool_baseline" in split_results
    has_triv3 = "triv3_baseline" in split_results
    if not (has_mean_pool and has_triv3):
        print(
            "[evaluate] WARNING: mean_pool_baseline and/or triv3_baseline were NOT scored in "
            "this run -- per GUARDRAILS.md, nothing else in this table can be trusted as a "
            "comparison until both mandatory baselines are present."
        )


def _evaluate_split(model: dict, features: dict, split_name: str, term_vocab: list, metric_names: list) -> tuple:
    """Score every usable model/baseline on one split. Returns
    (metrics_dict, score_matrices_dict) -- the latter kept around only for
    the optional cafaeval export (test split only)."""
    split = features.get(split_name)
    if split is None:
        print(f"[evaluate] split '{split_name}' not present in features -- skipping")
        return {}, {}

    y_true = binarize_go_ids(split["go_ids"], term_vocab)  # (n, vocab_size)
    n_rows = y_true.shape[0]
    print(f"\n[evaluate] -- scoring split='{split_name}': n={n_rows}, vocab_size={len(term_vocab)} --")

    scorers = {
        "mean_pool_baseline": lambda m, s, v: _score_mean_pool(m, s, v),
        "triv3_baseline": lambda m, s, v: _score_triv3(m, s, v),
        "forward_head": lambda m, s, v: _score_forward_head(m, s, v, split_name=split_name),
    }
    results = {}
    score_matrices = {}
    for name, scorer_fn in scorers.items():
        scores = scorer_fn(model, split, term_vocab)
        if scores is None:
            continue
        print(f"[evaluate] {name}: computing metrics {metric_names}")
        results[name] = score_all_metrics(y_true, scores, metric_names)
        score_matrices[name] = scores
    _check_reverse_retriever(model)

    _print_comparison_table(results, metric_names, split_name)
    return results, score_matrices


# ---------------------------------------------------------------------------
# Opportunistic cafaeval CLI path
# ---------------------------------------------------------------------------

def _run_cafaeval(model: dict, features: dict, term_vocab: list, score_matrices: dict, cfg: dict, out_dir: Path) -> dict:
    """If cfg['eval']['cafaeval'] is on AND a real GO OBO is configured and
    present, write CAFA-format files and invoke the installed `cafaeval`
    CLI for real IA-Fmax scoring. Otherwise print a clear skip reason and
    fall back entirely to the direct-Python metrics above -- never crash
    on a missing OBO."""
    eval_cfg = cfg.get("eval", {})
    if not eval_cfg.get("cafaeval"):
        print("[evaluate] cafaeval: skipped (cfg['eval']['cafaeval'] is not set)")
        return {"status": "skipped_disabled"}

    obo_path = cfg.get("go", {}).get("obo_path")
    if not obo_path or not Path(obo_path).exists():
        print(
            f"[evaluate] cafaeval: SKIPPED -- no real GO OBO file configured/found "
            f"(cfg['go']['obo_path']={obo_path!r}). This project currently only has "
            f"pipeline/go_vocabulary.py's synthetic placeholder GO hierarchy, which is not a "
            f"real OBO file cafaeval can parse. Falling back to the direct-Python metrics above only."
        )
        return {"status": "skipped_no_obo"}

    if not score_matrices:
        print("[evaluate] cafaeval: SKIPPED -- no model/baseline score matrices were produced to export")
        return {"status": "skipped_no_scores"}

    test_split = features["test"]
    protein_ids = test_split["protein_ids"]
    go_ids = test_split["go_ids"]

    cafa_dir = Path(out_dir) / "cafaeval"
    pred_dir = cafa_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    gt_path = cafa_dir / "ground_truth.tsv"
    n_annotations = 0
    with gt_path.open("w") as f:
        for pid, terms in zip(protein_ids, go_ids):
            for term in terms or []:
                f.write(f"{pid}\t{term}\n")
                n_annotations += 1
    print(f"[evaluate] cafaeval: wrote ground truth -> {gt_path} ({n_annotations} annotations)")

    for model_name, scores in score_matrices.items():
        pred_path = pred_dir / f"{model_name}.tsv"
        n_lines = 0
        with pred_path.open("w") as f:
            for i, pid in enumerate(protein_ids):
                for j, term in enumerate(term_vocab):
                    score = float(scores[i, j])
                    if score > 0.0:
                        f.write(f"{pid}\t{term}\t{score:.4f}\n")
                        n_lines += 1
        print(f"[evaluate] cafaeval: wrote predictions for {model_name} -> {pred_path} ({n_lines} rows)")

    results_dir = cafa_dir / "results"
    cmd = ["cafaeval", str(obo_path), str(pred_dir), str(gt_path), "-out_dir", str(results_dir)]
    ia_path = cfg.get("go", {}).get("ia_path")
    if ia_path and Path(ia_path).exists():
        cmd += ["-ia", str(ia_path)]
    else:
        print(
            f"[evaluate] cafaeval: no Information Accretion file configured (cfg['go']['ia_path']"
            f"={ia_path!r}) -- cafaeval's own Smin will also be unweighted until real IA values are wired in"
        )

    print(f"[evaluate] cafaeval: invoking CLI: {' '.join(cmd)}")
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    except FileNotFoundError:
        print("[evaluate] cafaeval: SKIPPED -- `cafaeval` executable not found on PATH")
        return {"status": "skipped_cli_not_found"}
    except subprocess.TimeoutExpired:
        print("[evaluate] cafaeval: SKIPPED -- CLI call timed out after 900s")
        return {"status": "skipped_timeout"}

    if proc.returncode != 0:
        print(f"[evaluate] cafaeval: CLI FAILED (exit code {proc.returncode})")
        print(f"[evaluate] cafaeval stdout:\n{proc.stdout[-2000:]}")
        print(f"[evaluate] cafaeval stderr:\n{proc.stderr[-2000:]}")
        return {"status": "failed", "returncode": proc.returncode, "stderr": proc.stderr[-2000:]}

    print(f"[evaluate] cafaeval: CLI ran successfully, results written to {results_dir}")
    print(proc.stdout[-2000:])
    return {"status": "ran", "out_dir": str(results_dir)}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run_evaluation(model: dict, features: dict, cfg: dict, out_dir) -> dict:
    """Stage 7. Score every available model/baseline on features['test']
    (and features['val'] if present) with the same 5 metrics, print one
    side-by-side table per split, write out_dir/eval_metrics.json, and
    return the metrics dict (plain nested dicts/floats so an outer
    multi-seed/Holm-Bonferroni script can aggregate across runs later).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log("evaluate", "Stage 7: evaluating all available models/baselines together (GUARDRAILS.md mandatory comparison)")

    if features is None or "test" not in features:
        print("[evaluate] WARNING: features['test'] is missing -- nothing to evaluate. Returning empty metrics.")
        metrics = {"test": {}, "cafaeval": {"status": "skipped_no_features"}}
        _write_metrics(metrics, out_dir)
        return metrics

    term_vocab = model.get("term_vocab") if model else None
    if not term_vocab:
        print(
            "[evaluate] WARNING: model['term_vocab'] is missing. This is populated by "
            "pipeline/train.py (the ordered GO-term vocabulary matching MeanPoolBaseline's "
            "output dim) -- either train.py has not run yet, or it has not landed in this "
            "checkout. Cannot binarize ground truth or score anything without it. "
            "Returning an empty metrics dict rather than crashing."
        )
        metrics = {"test": {}, "cafaeval": {"status": "skipped_no_term_vocab"}}
        _write_metrics(metrics, out_dir)
        return metrics

    eval_cfg = cfg.get("eval", {})
    metric_names = eval_cfg.get("metrics") or ALL_METRIC_NAMES
    print(f"[evaluate] term_vocab size={len(term_vocab)}, metrics={metric_names}, baselines={eval_cfg.get('baselines')}")

    metrics: dict = {}
    score_matrices_by_split: dict = {}
    for split_name in ("test", "val"):
        split_results, score_matrices = _evaluate_split(model, features, split_name, term_vocab, metric_names)
        metrics[split_name] = split_results
        score_matrices_by_split[split_name] = score_matrices

    metrics["cafaeval"] = _run_cafaeval(
        model, features, term_vocab, score_matrices_by_split.get("test", {}), cfg, out_dir
    )

    _write_metrics(metrics, out_dir)
    return metrics


def _write_metrics(metrics: dict, out_dir: Path) -> None:
    """Write the metrics dict to out_dir/eval_metrics.json, plain floats only."""
    path = Path(out_dir) / "eval_metrics.json"
    with path.open("w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[evaluate] wrote {path}")
