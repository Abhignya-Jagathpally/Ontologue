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
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

from pipeline.config import log
from pipeline.train import DEFAULT_LORA_MICRO_BATCH_SIZE
from pipeline.cafaeval_io import (
    run_cafaeval as run_cafaeval_cli,
    write_cafa_prediction_dir,
    write_ground_truth_tsv,
)

# Threshold sweep for Fmax/Smin, per the brief: 0.00 .. 1.00 step 0.01.
THRESHOLD_SWEEP = np.round(np.arange(0.0, 1.01, 0.01), 2)
MCC_THRESHOLD = 0.5  # fixed operating point for the binary-prediction metrics (AUC/AUPR use raw scores)
ALL_METRIC_NAMES = ["fmax", "smin", "aupr", "auc", "mcc"]
AUC_CHANCE_FLOOR = 0.55  # fixed chance-floor constant: AUC=0.5 is pure chance, require a small margin above it
LABEL_SHUFFLE_SEED = 0  # fixed seed for the row-level permutation control (reproducible, not re-drawn per run)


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


def _score_permutation_control(y_true: np.ndarray, seed: int) -> np.ndarray:
    """Row-level permutation (label-shuffle) control.

    Shuffles the ROWS of `y_true` with a fixed `seed`, breaking the
    sequence<->label correspondence (row i's shuffled label vector almost
    certainly belongs to a different protein now) while leaving every
    COLUMN's marginal positive rate exactly unchanged -- a permutation of
    rows cannot change a column's sum, so each GO term's prevalence in the
    shuffled matrix is identical to the real one.

    No retraining is needed: the caller re-scores the EXISTING
    mean_pool_baseline score matrix (already computed against the real
    y_true) against this shuffled ground truth instead, using the same
    metric functions, to get a chance-level ("the model's embeddings carry
    no real signal about this specific protein's labels") baseline for
    Fmax/AUC/etc.
    """
    rng = np.random.default_rng(seed)
    n = y_true.shape[0]
    perm = rng.permutation(n)
    shuffled = np.asarray(y_true)[perm]
    print(f"[evaluate]   label_shuffle_control: permuted {n} rows with seed={seed} (marginal positive rate per column unchanged)")
    return shuffled


def _check_signal_floor(results: dict) -> dict:
    """For every scored model (every key in `results` except
    'label_shuffle_control' itself), check two signal floors:

    - clears_auc_floor: auc > AUC_CHANCE_FLOOR (fixed constant -- AUC has
      a well-defined 0.5-chance baseline, so requiring > 0.55 asks for a
      small margin above pure chance).
    - beats_shuffle_control_fmax: fmax > results['label_shuffle_control']['fmax']
      (a RELATIVE floor, since Fmax has no fixed chance constant -- the
      label-shuffle run above is the actual chance baseline to beat).

    NO_SIGNAL_FLAG is True if EITHER check fails (or can't be computed,
    e.g. a missing auc/fmax value, or no label_shuffle_control at all --
    "we couldn't verify this clears the floor" is treated the same as
    "it doesn't").

    Returns {model_name: {"clears_auc_floor": bool, "beats_shuffle_control_fmax": bool, "NO_SIGNAL_FLAG": bool}}.
    """
    out = {}
    shuffle_row = results.get("label_shuffle_control", {})
    shuffle_fmax = shuffle_row.get("fmax")
    for name, row in results.items():
        if name == "label_shuffle_control":
            continue
        auc = row.get("auc")
        fmax = row.get("fmax")
        clears_auc = bool(auc is not None and auc == auc and auc > AUC_CHANCE_FLOOR)
        beats_shuffle = bool(
            fmax is not None and fmax == fmax and shuffle_fmax is not None and shuffle_fmax == shuffle_fmax
            and fmax > shuffle_fmax
        )
        no_signal = (not clears_auc) or (not beats_shuffle)
        out[name] = {
            "clears_auc_floor": clears_auc,
            "beats_shuffle_control_fmax": beats_shuffle,
            "NO_SIGNAL_FLAG": no_signal,
        }
        print(
            f"[evaluate]   signal floor {name}: clears_auc_floor={clears_auc} "
            f"beats_shuffle_control_fmax={beats_shuffle} NO_SIGNAL_FLAG={no_signal}"
        )
    return out


def score_by_identity_bin(y_true: np.ndarray, y_score: np.ndarray, identity_bins, metric_fns: dict) -> dict:
    """Score y_true/y_score separately within each identity bin.

    `identity_bins` must be an array-like of length n (one bin-label
    STRING per row, in the same row order as `y_true`/`y_score`). The real
    label set this repo's pipeline/data_preprocessing.py actually emits
    (see configs/base.yaml's `data.split.identity_bins`) is exactly:

        {"lt30", "30_50", "50_80", "ge80", "no_hit"}

    -- not the "<30"/"30-50"/"50-80"/"80-95"/"95-99.9"/"100"/"no_hit"
    naming used by some other, unrelated bin scheme; this function loops
    over whichever distinct labels are actually present in the
    `identity_bins` array passed in, so it works unchanged if a caller
    passes a subset or renames bins later.

    `metric_fns` is a dict[str, callable] mapping a metric name to a
    function with signature (y_true_slice, y_score_slice) -> float, e.g.
    {"fmax": compute_fmax, "smin": compute_smin, "auc": macro_auc,
    "aupr": macro_aupr, "mcc": macro_mcc}.

    Returns {bin_label: {metric_name: float, ..., "n": int}} for every
    distinct bin label found. A bin with n=0 rows (shouldn't happen since
    bins are derived from the same rows, but guarded anyway) gets NaNs
    instead of a crash; a metric function that raises for a given bin is
    caught, printed, and recorded as NaN for that (bin, metric) only.

    WIRING NOTE (deferred to a later wave): this function is fully
    implemented and ready to use, but pipeline/evaluate.py does not call
    it yet. pipeline/data_preprocessing.py currently only returns
    per-SPLIT identity-bin *counts* (`features["identity_bins"] =
    {"test": {...}, "val": {...}}`), not a per-ROW label aligned to each
    test-split protein's position in `features["test"]["go_ids"]` /
    score-matrix rows. Once a later wave threads such a per-row array
    through (e.g. `features["test"]["identity_bins"]`), the caller just
    needs to pass it straight into this function alongside each model's
    existing score matrix -- nothing in this function's implementation
    needs to change for that wiring to land.
    """
    identity_bins = np.asarray(identity_bins)
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if identity_bins.shape[0] != y_true.shape[0]:
        raise ValueError(
            f"score_by_identity_bin: identity_bins length {identity_bins.shape[0]} != "
            f"y_true rows {y_true.shape[0]}"
        )
    out = {}
    distinct = sorted(set(identity_bins.tolist()))
    print(f"[evaluate] score_by_identity_bin: {len(distinct)} distinct bin labels found: {distinct}")
    for label in distinct:
        mask = identity_bins == label
        n = int(mask.sum())
        row: dict = {"n": n}
        if n == 0:
            for metric_name in metric_fns:
                row[metric_name] = float("nan")
            out[label] = row
            continue
        y_true_bin = y_true[mask]
        y_score_bin = y_score[mask]
        for metric_name, fn in metric_fns.items():
            try:
                row[metric_name] = fn(y_true_bin, y_score_bin)
            except Exception as exc:  # a metric can be undefined on a small/degenerate bin
                print(f"[evaluate] score_by_identity_bin: bin={label} metric={metric_name} FAILED: {exc}")
                row[metric_name] = float("nan")
        print(f"[evaluate] score_by_identity_bin: bin={label} n={n} -> {row}")
        out[label] = row
    return out


def compute_term_frequency_buckets(term_vocab: list, splits: Optional[dict]) -> dict:
    """Bucket `term_vocab` into common/mid/rare terciles by TRAIN-SET
    frequency, so evaluate.py can check that imbalance-aware training
    (pipeline/data_balance.py's inverse-frequency / class-balanced loss
    weights) actually helps both common AND rare GO terms, not just the
    macro average -- per goal.md.

    pipeline/data_balance.py writes `class_weights.npz` with a `term_vocab`
    array, but only the DERIVED weight arrays (inverse_freq/effective_num),
    not the raw per-term counts themselves -- re-deriving counts from
    `splits["train"]` (iterate rows, count `go_ids`) is cheaper than
    reverse-engineering counts out of those weight arrays, and is the exact
    same counting loop pipeline/data_balance.py's `report_balance` already
    does.

    Returns {bucket_name: {"indices": np.ndarray[int], "n_terms": int,
    "count_min": int, "count_max": int}} for bucket_name in
    ("common", "mid", "rare"), or {} if `splits["train"]` isn't available
    (an honest skip, never a crash -- callers must handle an empty dict).
    "common" = top third of term_vocab by train-set count, "rare" = bottom
    third (including zero/near-zero count terms -- and, since vocab_size
    may not divide evenly by 3, "rare" also absorbs the remainder), "mid"
    = the middle third.
    """
    vocab_size = len(term_vocab)
    if not splits or not splits.get("train"):
        print(
            "[evaluate] compute_term_frequency_buckets: SKIPPED (no splits['train'] provided -- "
            "caller did not pass splits= to run_evaluation, or splits['train'] is empty -- cannot "
            "derive train-set term frequency, so by_frequency_bucket stratification will be empty)"
        )
        return {}

    term_counts: dict = {}
    for row in splits["train"]:
        for term in row.get("go_ids") or []:
            term_counts[term] = term_counts.get(term, 0) + 1

    counts = np.array([term_counts.get(term, 0) for term in term_vocab], dtype=np.int64)
    order = np.argsort(-counts)  # descending by train-set count
    n_common = vocab_size // 3
    n_mid = vocab_size // 3
    # "rare" absorbs the remainder when vocab_size isn't divisible by 3 --
    # consistent with "rare" already being the catch-all for zero/near-zero
    # count terms.
    bucket_indices = {
        "common": order[:n_common],
        "mid": order[n_common:n_common + n_mid],
        "rare": order[n_common + n_mid:],
    }
    buckets = {}
    for name, idx in bucket_indices.items():
        bucket_counts = counts[idx]
        buckets[name] = {
            "indices": idx,
            "n_terms": int(len(idx)),
            "count_min": int(bucket_counts.min()) if len(idx) else None,
            "count_max": int(bucket_counts.max()) if len(idx) else None,
        }
        print(
            f"[evaluate] compute_term_frequency_buckets: bucket={name} n_terms={buckets[name]['n_terms']} "
            f"train_count_range=[{buckets[name]['count_min']}, {buckets[name]['count_max']}]"
        )
    return buckets


def score_by_frequency_bucket(y_true: np.ndarray, y_score: np.ndarray, buckets: dict, metric_fns: dict) -> dict:
    """Score y_true/y_score restricted to the TERM COLUMNS in each
    common/mid/rare frequency bucket (from `compute_term_frequency_buckets`),
    using the same (y_true_slice, y_score_slice) -> float `metric_fns`
    convention `score_by_identity_bin` above uses -- except here the slice
    is over columns (GO terms), not rows (proteins), since this
    stratification asks "does this model do better/worse on common vs.
    rare GO terms", not "...on high vs. low sequence-identity proteins".

    Returns {} if `buckets` is empty (propagates compute_term_frequency_buckets's
    honest skip rather than crashing). Otherwise returns
    {bucket_name: {metric_name: float, ..., "n_terms": int, "count_min": int,
    "count_max": int}} for every bucket in `buckets`.
    """
    if not buckets:
        return {}
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    out = {}
    for bucket_name, bucket_info in buckets.items():
        idx = bucket_info["indices"]
        n_terms = int(len(idx))
        row: dict = {
            "n_terms": n_terms,
            "count_min": bucket_info.get("count_min"),
            "count_max": bucket_info.get("count_max"),
        }
        if n_terms == 0:
            for metric_name in metric_fns:
                row[metric_name] = float("nan")
            out[bucket_name] = row
            continue
        y_true_bucket = y_true[:, idx]
        y_score_bucket = y_score[:, idx]
        for metric_name, fn in metric_fns.items():
            try:
                row[metric_name] = fn(y_true_bucket, y_score_bucket)
            except Exception as exc:  # a metric can be undefined on a small/degenerate bucket
                print(f"[evaluate] score_by_frequency_bucket: bucket={bucket_name} metric={metric_name} FAILED: {exc}")
                row[metric_name] = float("nan")
        print(f"[evaluate] score_by_frequency_bucket: bucket={bucket_name} n_terms={n_terms} -> {row}")
        out[bucket_name] = row
    return out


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

def _score_mean_pool(model: dict, split: dict, term_vocab: list) -> tuple[Optional[np.ndarray], str]:
    """Run MeanPoolBaseline over split embeddings -> sigmoid probabilities.

    Returns (scores_or_None, reason) -- `reason` explains the skip when
    scores is None (unused otherwise), so callers can record an honest
    `{"status": "skipped", "reason": ...}` row instead of a silent absence."""
    baseline = model.get("mean_pool_baseline")
    if baseline is None:
        reason = "not present in model dict"
        print(f"[evaluate] mean_pool_baseline: SKIPPED ({reason})")
        return None, reason
    embeddings = split["embeddings"]  # (n, hidden_dim)
    if embeddings.shape[0] == 0:
        reason = "empty split"
        print(f"[evaluate] mean_pool_baseline: SKIPPED ({reason})")
        return None, reason
    try:
        device = next(baseline.parameters()).device  # respect wherever this model already lives
    except StopIteration:
        device = embeddings.device
    baseline.eval()
    with torch.no_grad():
        logits = baseline(embeddings.to(device))  # (n, vocab_size)
        scores = torch.sigmoid(logits).detach().cpu().numpy()
    if scores.shape[1] != len(term_vocab):
        reason = (
            f"output dim {scores.shape[1]} != term_vocab size {len(term_vocab)} -- still the "
            "build_model placeholder, not rebuilt/retrained against the real vocabulary yet"
        )
        print(f"[evaluate] mean_pool_baseline: SKIPPED ({reason})")
        return None, reason
    print(f"[evaluate] mean_pool_baseline: scored -> matrix shape {scores.shape}")
    return scores, "scored"


def _score_triv3(model: dict, split: dict, term_vocab: list) -> tuple[Optional[np.ndarray], str]:
    """Every protein gets the identical score row: 1.0 for the fitted top-k
    terms, 0.0 elsewhere (TRIV-3 has no per-protein signal by design).

    Returns (scores_or_None, reason) -- see _score_mean_pool's docstring."""
    baseline = model.get("triv3_baseline")
    if baseline is None or not getattr(baseline, "top_terms", None):
        reason = "not present, or .fit(training_ranking) was never called -- top_terms is empty"
        print(f"[evaluate] triv3_baseline: SKIPPED ({reason})")
        return None, reason
    n = split["embeddings"].shape[0]
    if n == 0:
        reason = "empty split"
        print(f"[evaluate] triv3_baseline: SKIPPED ({reason})")
        return None, reason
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
    return scores, "scored"


def _score_forward_head(model: dict, split: dict, term_vocab: list, split_name: str = "test") -> tuple[Optional[np.ndarray], str]:
    """Seq->GO generation head. Needs raw sequence text (not just pooled
    embeddings) to build prompts -- skips cleanly if that isn't available.

    Returns (scores_or_None, reason) -- see _score_mean_pool's docstring."""
    head = model.get("forward_head")
    if head is None:
        reason = "not present in model dict"
        print(f"[evaluate] forward_head: SKIPPED ({reason})")
        return None, reason
    sequences = split.get("sequences")
    if not sequences:
        reason = (
            f"features['{split_name}'] has no raw 'sequences' field -- ForwardHead.generate_go_terms "
            "needs sequence text to build seq->GO prompts, and feature_extraction.py only carries "
            "forward embeddings/go_ids/protein_ids"
        )
        print(f"[evaluate] forward_head: SKIPPED ({reason})")
        return None, reason
    # Batched, not one `generate()` call over the whole split: generate_go_terms's
    # tokenizer call is now max_length-bounded (pipeline/model.py), but a single
    # `.generate()` over thousands of rows at once is still wasteful/risky memory-
    # wise -- batch at a small, fixed size (independent of cfg['train']['batch_size'],
    # which is tuned for the much cheaper mean-pool linear head).
    gen_batch_size = 16
    try:
        predicted_lists = []
        for start in range(0, len(sequences), gen_batch_size):
            batch_seqs = sequences[start:start + gen_batch_size]
            predicted_lists.extend(head.generate_go_terms(batch_seqs))
    except Exception as exc:  # generation can fail for many reasons (OOM, bad checkpoint, etc.)
        reason = f"generate_go_terms failed: {exc}"
        print(f"[evaluate] forward_head: SKIPPED ({reason})")
        return None, reason
    term_index = {term: i for i, term in enumerate(term_vocab)}
    scores = np.zeros((len(sequences), len(term_vocab)), dtype=np.float32)
    for i, terms in enumerate(predicted_lists):
        for term in terms:
            j = term_index.get(term)
            if j is not None:
                scores[i, j] = 1.0
    print(f"[evaluate] forward_head: scored -> matrix shape {scores.shape} (binary presence/absence, not calibrated probabilities)")
    return scores, "scored"


def _check_reverse_retriever(model: dict, results: dict) -> None:
    """ReverseRetriever does GO->sequence retrieval, the opposite task from
    everything else scored here (seq->GO term prediction). It has no
    per-term score vector to compare against Fmax/Smin/AUC/AUPR/MCC, so it
    is always reported as skipped rather than forced into a shape it
    doesn't produce -- but still recorded into `results["reverse_retriever"]`
    as an honest {"status": "skipped", "reason": ...} row, same as every
    other skipped arm, rather than a silent absence from eval_metrics.json."""
    retriever = model.get("reverse_retriever")
    if retriever is None:
        reason = "not present in model dict"
    else:
        reason = (
            "performs GO->sequence retrieval, not sequence->GO scoring -- not comparable via "
            "these term-prediction metrics; evaluate it separately, e.g. retrieval@k against "
            "held-out query GO sets"
        )
    print(f"[evaluate] reverse_retriever: SKIPPED ({reason})")
    results["reverse_retriever"] = {"status": "skipped", "reason": reason}


# ---------------------------------------------------------------------------
# Real (IA-weighted) Smin/Fmax via the cafaeval CLI, per model
# ---------------------------------------------------------------------------

def _cafaeval_score_model(
    model_name: str,
    protein_ids,
    term_vocab: list,
    y_true: np.ndarray,
    scores: np.ndarray,
    cfg: dict,
    out_dir: Path,
    split_name: str,
) -> Optional[dict]:
    """Run the real cafaeval CLI for ONE model's score matrix on ONE split
    and return `parse_fmax_ia`'s parsed dict (fmax/ia_fmax/smin/...), or
    None if cafaeval couldn't produce a result (CLI not installed, OBO
    missing, non-zero exit, etc.) -- callers fall back to the hand-rolled
    compute_fmax/compute_smin in that case, never crash.
    """
    obo_path = cfg.get("go", {}).get("obo_path")
    cafa_dir = Path(out_dir) / "cafaeval_real" / split_name / model_name
    try:
        pred_dir = write_cafa_prediction_dir(protein_ids, term_vocab, scores, cafa_dir / "preds")
        gt_path = write_ground_truth_tsv(protein_ids, term_vocab, y_true, cafa_dir / "ground_truth.tsv")
    except Exception as exc:
        print(f"[evaluate] real cafaeval ({model_name}/{split_name}): SKIPPED -- failed writing CAFA-format files: {exc}")
        return None
    result = run_cafaeval_cli(cfg, pred_dir, gt_path, obo_path, cafa_dir / "results")
    if result.get("status") != "ran" or not result.get("parsed"):
        print(
            f"[evaluate] real cafaeval ({model_name}/{split_name}): unavailable "
            f"(status={result.get('status')}) -- keeping hand-rolled Fmax/Smin"
        )
        return None
    return result["parsed"]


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
    # Checked against "really scored", not merely "has a dict entry" --
    # since every skipped arm now also gets a {"status": "skipped", ...}
    # placeholder row in split_results (so it's visible in eval_metrics.json),
    # a bare `name in split_results` check would no longer tell skipped
    # baselines apart from scored ones.
    has_mean_pool = "mean_pool_baseline" in split_results and split_results["mean_pool_baseline"].get("status") != "skipped"
    has_triv3 = "triv3_baseline" in split_results and split_results["triv3_baseline"].get("status") != "skipped"
    if not (has_mean_pool and has_triv3):
        print(
            "[evaluate] WARNING: mean_pool_baseline and/or triv3_baseline were NOT scored in "
            "this run -- per GUARDRAILS.md, nothing else in this table can be trusted as a "
            "comparison until both mandatory baselines are present."
        )


def _evaluate_split(
    model: dict,
    features: dict,
    split_name: str,
    term_vocab: list,
    metric_names: list,
    cfg: Optional[dict] = None,
    out_dir: Optional[Path] = None,
    identity_bin_per_row: Optional[list] = None,
    best_hit_train_id: Optional[dict] = None,
    train_rows_by_id: Optional[dict] = None,
    term_freq_buckets: Optional[dict] = None,
    device=None,
) -> tuple:
    """Score every usable model/baseline on one split. Returns
    (metrics_dict, score_matrices_dict) -- the latter kept around only for
    the optional cafaeval export (test split only).

    `cfg`/`out_dir` are optional: when both are given AND this file's
    existing cafaeval gate (`cfg['eval']['cafaeval']` truthy and
    `cfg['go']['obo_path']` set to a file that exists -- same gate
    `_run_cafaeval` below already used) is open, each model's Smin (and,
    opportunistically, Fmax) is recomputed via the real `cafaeval` CLI and
    overrides the hand-rolled approximation; otherwise the hand-rolled
    numbers stand unchanged. Either way every model's row carries a
    `smin_source`/`fmax_source` label so it's always clear which one
    produced the number.

    `identity_bin_per_row`/`best_hit_train_id`/`train_rows_by_id` are
    optional, caller-supplied (from pipeline/data_preprocessing.py's
    clean_and_split output, threaded through run_evaluation's `splits`
    param) extras needed by the diamond_transfer/stle/blend/gogpt scorers
    below; when any is None those scorers degrade to an honest skip rather
    than crash. `device` likewise optional, needed only by the STLE/GO-GPT
    scorers.

    `term_freq_buckets` (from `compute_term_frequency_buckets`, computed
    once in `run_evaluation` and passed to every split) drives the
    common/mid/rare GO-term-frequency stratification: every model scored
    here with a usable (y_true, scores) pair gets a `"by_frequency_bucket"`
    key in its results row alongside its macro metrics, so a later read of
    eval_metrics.json can check goal.md's imbalance-aware-training claim
    directly (does the inverse-frequency/class-balanced loss actually help
    BOTH common and rare terms, not just the macro average). None/empty
    degrades to an honest `{}` per model, never a crash.
    """
    split = features.get(split_name)
    if split is None:
        print(f"[evaluate] split '{split_name}' not present in features -- skipping")
        return {}, {}

    y_true = binarize_go_ids(split["go_ids"], term_vocab)  # (n, vocab_size)
    n_rows = y_true.shape[0]
    print(f"\n[evaluate] -- scoring split='{split_name}': n={n_rows}, vocab_size={len(term_vocab)} --")

    # Flatland discipline: quantify the label matrix before any scorer runs so
    # a silent all-zero / degenerate ground truth cannot hide behind later Fmax.
    try:
        from pipeline.flatland import print_quantified_state
        print_quantified_state(
            f"evaluate/{split_name}",
            "y_true",
            y_true,
            extras={
                "mean_labels_per_protein": float(y_true.sum(axis=1).mean()) if n_rows else 0.0,
                "frac_proteins_with_any_label": float((y_true.sum(axis=1) > 0).mean()) if n_rows else 0.0,
            },
        )
    except Exception as exc:
        print(f"[evaluate] flatland y_true state print SKIPPED ({exc})")

    # Built once, shared by every model's by_frequency_bucket stratification
    # below AND by the gogpt_baseline call further down (which previously
    # built its own identical copy of this same dict inline).
    metric_fns_all = {
        name: fn for name, fn in (
            ("fmax", compute_fmax), ("smin", compute_smin), ("aupr", macro_aupr),
            ("auc", macro_auc), ("mcc", macro_mcc),
        ) if name in metric_names
    }

    cfg = cfg or {}
    obo_path = cfg.get("go", {}).get("obo_path")
    real_cafaeval_ready = bool(cfg.get("eval", {}).get("cafaeval")) and bool(obo_path) and Path(obo_path).exists()
    protein_ids = split.get("protein_ids")
    if real_cafaeval_ready and protein_ids is None:
        print(
            f"[evaluate] real cafaeval requested for split='{split_name}' but features['{split_name}'] has no "
            f"'protein_ids' field -- falling back to hand-rolled Fmax/Smin for every model on this split"
        )
        real_cafaeval_ready = False
    if real_cafaeval_ready and out_dir is None:
        print("[evaluate] real cafaeval requested but no out_dir given to _evaluate_split -- falling back to hand-rolled Fmax/Smin")
        real_cafaeval_ready = False

    scorers = {
        "mean_pool_baseline": lambda m, s, v: _score_mean_pool(m, s, v),
        "triv3_baseline": lambda m, s, v: _score_triv3(m, s, v),
        "forward_head": lambda m, s, v: _score_forward_head(m, s, v, split_name=split_name),
    }
    results = {}
    score_matrices = {}
    for name, scorer_fn in scorers.items():
        scores, reason = scorer_fn(model, split, term_vocab)
        if scores is None:
            results[name] = {"status": "skipped", "reason": reason}
            continue
        print(f"[evaluate] {name}: computing metrics {metric_names}")
        row = score_all_metrics(y_true, scores, metric_names)
        if "fmax" in metric_names:
            row["fmax_source"] = "hand_rolled"
        if "smin" in metric_names:
            row["smin_source"] = "hand_rolled"

        if real_cafaeval_ready and ("fmax" in metric_names or "smin" in metric_names):
            parsed = _cafaeval_score_model(name, protein_ids, term_vocab, y_true, scores, cfg, out_dir, split_name)
            if parsed:
                if "smin" in metric_names and parsed.get("smin") is not None:
                    row["smin"] = parsed["smin"]
                    row["smin_source"] = "cafaeval"
                    row["smin_unweighted"] = parsed.get("smin_unweighted")
                    row["ia_fmax"] = parsed.get("ia_fmax")
                if "fmax" in metric_names and parsed.get("fmax") is not None:
                    row["fmax"] = parsed["fmax"]
                    row["fmax_source"] = "cafaeval"

        row["by_frequency_bucket"] = score_by_frequency_bucket(y_true, scores, term_freq_buckets or {}, metric_fns_all)
        results[name] = row
        score_matrices[name] = scores

    # -----------------------------------------------------------------
    # Additional scorers: diamond_transfer, stle, the non-learned blend,
    # and (opt-in) GO-GPT/BioReason-Pro. Each individually try/except
    # guarded so one scorer's failure never kills the others or the run.
    # -----------------------------------------------------------------
    diamond_scores = None
    stle_scores = None

    if identity_bin_per_row is not None and best_hit_train_id is not None and train_rows_by_id is not None:
        try:
            from pipeline.retrieval_baselines import diamond_transfer_baseline
            # split["protein_ids"] (pipeline/feature_extraction.py) and
            # best_hit_train_id's keys (pipeline/data_preprocessing.py's
            # clean_and_split) both default to row.get("id") when present,
            # so they line up for every real row that carries an "id" field
            # (true for every row this pipeline's HF datasets emit); only a
            # row with a missing "id" could use a differing fallback format
            # between the two modules.
            eval_rows = [{"id": pid} for pid in split["protein_ids"]]
            diamond_scores = diamond_transfer_baseline(eval_rows, train_rows_by_id, best_hit_train_id, term_vocab)
            print(f"[evaluate] diamond_transfer: computing metrics {metric_names}")
            row = score_all_metrics(y_true, diamond_scores, metric_names)
            if "fmax" in metric_names:
                row["fmax_source"] = "hand_rolled"
            if "smin" in metric_names:
                row["smin_source"] = "hand_rolled"
            row["by_frequency_bucket"] = score_by_frequency_bucket(y_true, diamond_scores, term_freq_buckets or {}, metric_fns_all)
            results["diamond_transfer"] = row
            score_matrices["diamond_transfer"] = diamond_scores
        except Exception as exc:
            reason = f"failed: {exc}"
            print(f"[evaluate] diamond_transfer: SKIPPED ({reason})")
            diamond_scores = None
            results["diamond_transfer"] = {"status": "skipped", "reason": reason}
    else:
        reason = (
            "identity_bin_per_row/best_hit_train_id/train_rows_by_id not provided -- caller did "
            "not pass splits= to run_evaluation"
        )
        print(f"[evaluate] diamond_transfer: SKIPPED ({reason})")
        results["diamond_transfer"] = {"status": "skipped", "reason": reason}

    stle_head = model.get("sparse_term_local_head")
    encoder = model.get("encoder")
    if stle_head is not None and split.get("sequences") and encoder is not None:
        try:
            stle_head.eval()
            sequences = split["sequences"]
            n_seq = len(sequences)
            # NOT cfg["train"]["batch_size"] (256, tuned for the cheap
            # frozen-embedding linear-probe path) -- STLE's forward here
            # builds a (batch, n_terms, seq_len) tensor per
            # SparseTermLocalHead.forward (pipeline/model.py), the same
            # memory shape pipeline/train.py's own lora_micro_batch_size=16
            # was sized for. Reusing batch_size=256 here OOM'd a real H100
            # during the actual production run.
            batch_size = int((cfg.get("train", {}) or {}).get(
                "lora_micro_batch_size", DEFAULT_LORA_MICRO_BATCH_SIZE
            )) if cfg else DEFAULT_LORA_MICRO_BATCH_SIZE
            print(
                f"[evaluate] stle: scoring n={n_seq} with lora_micro_batch_size={batch_size} "
                f"(NOT train.batch_size -- Wave5 OOM fix; STLE builds (B, n_terms, L))"
            )
            logits_chunks = []
            with torch.no_grad():
                for start in range(0, n_seq, batch_size):
                    batch_seqs = sequences[start:start + batch_size]
                    hidden, mask = encoder.encode_residues(batch_seqs)
                    if start == 0:
                        try:
                            from pipeline.flatland import print_quantified_state
                            print_quantified_state(
                                "evaluate/stle",
                                "encode_residues/hidden_batch0",
                                hidden,
                                extras={"batch_size": len(batch_seqs), "mask_mean": float(mask.float().mean())},
                            )
                        except Exception as exc:
                            print(f"[evaluate] stle flatland state SKIPPED ({exc})")
                    logits_chunks.append(stle_head(hidden, mask).detach().cpu())
                    del hidden, mask
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            logits_full = torch.cat(logits_chunks, dim=0) if logits_chunks else torch.zeros((0, len(term_vocab)))
            candidate_scores = torch.sigmoid(logits_full).numpy()
            try:
                from pipeline.flatland import print_quantified_state
                print_quantified_state("evaluate/stle", "sigmoid_scores", candidate_scores)
            except Exception as exc:
                print(f"[evaluate] stle score state SKIPPED ({exc})")
            if candidate_scores.shape[1] != len(term_vocab):
                reason = (
                    f"output dim {candidate_scores.shape[1]} != term_vocab size {len(term_vocab)} -- "
                    "still build_model's placeholder, not rebuilt/retrained against the real "
                    "vocabulary yet"
                )
                print(f"[evaluate] stle: SKIPPED ({reason})")
                results["stle"] = {"status": "skipped", "reason": reason}
            else:
                stle_scores = candidate_scores
                print(f"[evaluate] stle: computing metrics {metric_names}")
                row = score_all_metrics(y_true, stle_scores, metric_names)
                if "fmax" in metric_names:
                    row["fmax_source"] = "hand_rolled"
                if "smin" in metric_names:
                    row["smin_source"] = "hand_rolled"
                row["by_frequency_bucket"] = score_by_frequency_bucket(y_true, stle_scores, term_freq_buckets or {}, metric_fns_all)
                results["stle"] = row
                score_matrices["stle"] = stle_scores
        except Exception as exc:
            reason = f"failed: {exc}"
            print(f"[evaluate] stle: SKIPPED ({reason})")
            stle_scores = None
            results["stle"] = {"status": "skipped", "reason": reason}
    else:
        reason = "sparse_term_local_head/sequences/encoder not available"
        print(f"[evaluate] stle: SKIPPED ({reason})")
        results["stle"] = {"status": "skipped", "reason": reason}

    if diamond_scores is not None and stle_scores is not None and identity_bin_per_row is not None:
        try:
            from pipeline.blend import hard_identity_bin_blend
            blend_scores = hard_identity_bin_blend(diamond_scores, stle_scores, identity_bin_per_row)
            print(f"[evaluate] novel_stack_blend: computing metrics {metric_names}")
            row = score_all_metrics(y_true, blend_scores, metric_names)
            if "fmax" in metric_names:
                row["fmax_source"] = "hand_rolled"
            if "smin" in metric_names:
                row["smin_source"] = "hand_rolled"
            row["by_frequency_bucket"] = score_by_frequency_bucket(y_true, blend_scores, term_freq_buckets or {}, metric_fns_all)
            results["novel_stack_blend"] = row
            score_matrices["novel_stack_blend"] = blend_scores

            # "full novel stack" row: blend + forward_head's own predictions,
            # folded in via a non-learned element-wise-max (set-union) rule --
            # explicitly NOT a learned combiner (GUARDRAILS.md forbids
            # learned blend gates).
            if "forward_head" in score_matrices:
                full_stack_scores = np.maximum(blend_scores, score_matrices["forward_head"])
                print(
                    f"[evaluate] full_novel_stack: computing metrics {metric_names} "
                    "(element-wise max/union of novel_stack_blend + forward_head, non-learned rule)"
                )
                row2 = score_all_metrics(y_true, full_stack_scores, metric_names)
                if "fmax" in metric_names:
                    row2["fmax_source"] = "hand_rolled"
                if "smin" in metric_names:
                    row2["smin_source"] = "hand_rolled"
                row2["by_frequency_bucket"] = score_by_frequency_bucket(y_true, full_stack_scores, term_freq_buckets or {}, metric_fns_all)
                results["full_novel_stack"] = row2
                score_matrices["full_novel_stack"] = full_stack_scores
            else:
                reason = "forward_head score matrix not available this split"
                print(f"[evaluate] full_novel_stack: SKIPPED ({reason})")
                results["full_novel_stack"] = {"status": "skipped", "reason": reason}
        except Exception as exc:
            reason = f"failed: {exc}"
            print(f"[evaluate] novel_stack_blend: SKIPPED ({reason})")
            # novel_stack_blend's own row may already have been written above
            # before the failure (e.g. if only the full_novel_stack step
            # raised) -- only backfill an honest skip entry for whichever of
            # the two is still missing, never overwrite a real result.
            if "novel_stack_blend" not in results:
                results["novel_stack_blend"] = {"status": "skipped", "reason": reason}
            if "full_novel_stack" not in results:
                results["full_novel_stack"] = {"status": "skipped", "reason": reason}
    else:
        reason = (
            "need both diamond_transfer AND stle score matrices plus identity_bin_per_row -- "
            "never fabricating one side of the blend"
        )
        print(f"[evaluate] novel_stack_blend: SKIPPED ({reason})")
        results["novel_stack_blend"] = {"status": "skipped", "reason": reason}
        results["full_novel_stack"] = {"status": "skipped", "reason": reason}

    # -----------------------------------------------------------------
    # Spaceland triangulation (Abbott / Flatland): homology-orthogonal
    # residual + Spaceland-first blend. Measurement only — never replaces
    # the Ontologue-PK hard identity-bin blend above. Requires diamond
    # (Flatland) plus at least one neural arm; skips honestly otherwise.
    # -----------------------------------------------------------------
    if diamond_scores is not None and identity_bin_per_row is not None:
        try:
            from pipeline.flatland import (
                print_quantified_state,
                spaceland_prefer_blend,
                triangulate_spaceland,
            )
            spaceland_report = {"arms": {}}
            neural_candidates = []
            for arm_name in ("stle", "forward_head", "novel_stack_blend"):
                if arm_name in score_matrices and score_matrices[arm_name] is not None:
                    neural_candidates.append(arm_name)
            if not neural_candidates:
                reason = "no neural score matrix available to triangulate against diamond_transfer"
                print(f"[evaluate] spaceland_triangulation: SKIPPED ({reason})")
                results["spaceland_triangulation"] = {"status": "skipped", "reason": reason}
            else:
                for arm_name in neural_candidates:
                    spaceland_report["arms"][arm_name] = triangulate_spaceland(
                        y_true,
                        score_matrices[arm_name],
                        diamond_scores,
                        identity_bin_per_row,
                        metric_fns_all,
                        term_freq_buckets=term_freq_buckets or {},
                        neural_name=arm_name,
                    )
                # Spaceland-first blend scored as its own arm (non-learned).
                primary_neural = (
                    "stle" if "stle" in score_matrices and score_matrices["stle"] is not None
                    else neural_candidates[0]
                )
                sp_blend = spaceland_prefer_blend(
                    diamond_scores, score_matrices[primary_neural], identity_bin_per_row
                )
                print(f"[evaluate] spaceland_prefer_blend (vs {primary_neural}): computing metrics {metric_names}")
                sp_row = score_all_metrics(y_true, sp_blend, metric_names)
                if "fmax" in metric_names:
                    sp_row["fmax_source"] = "hand_rolled"
                if "smin" in metric_names:
                    sp_row["smin_source"] = "hand_rolled"
                sp_row["by_frequency_bucket"] = score_by_frequency_bucket(
                    y_true, sp_blend, term_freq_buckets or {}, metric_fns_all
                )
                sp_row["primary_neural"] = primary_neural
                results["spaceland_prefer_blend"] = sp_row
                score_matrices["spaceland_prefer_blend"] = sp_blend
                print_quantified_state(
                    f"evaluate/{split_name}",
                    "spaceland_prefer_blend",
                    sp_blend,
                    extras={"primary_neural": primary_neural},
                )
                spaceland_report["spaceland_prefer_blend_primary_neural"] = primary_neural
                results["spaceland_triangulation"] = spaceland_report
        except Exception as exc:
            reason = f"failed: {exc}"
            print(f"[evaluate] spaceland_triangulation: SKIPPED ({reason})")
            results["spaceland_triangulation"] = {"status": "skipped", "reason": reason}
    else:
        reason = "need diamond_transfer scores plus identity_bin_per_row -- Flatland plane undefined"
        print(f"[evaluate] spaceland_triangulation: SKIPPED ({reason})")
        results["spaceland_triangulation"] = {"status": "skipped", "reason": reason}

    gogpt_requested = "gogpt" in ((cfg.get("eval", {}) or {}).get("baselines") or []) if cfg else False
    if gogpt_requested and split.get("sequences"):
        try:
            from pipeline.baselines_gogpt import score_gogpt_baseline, GoGptUnavailableError
        except ImportError as exc:
            reason = f"pipeline.baselines_gogpt not importable: {exc}"
            print(f"[evaluate] gogpt_baseline: SKIPPED ({reason})")
            results["gogpt_baseline"] = {"status": "skipped", "reason": reason}
        else:
            bins_for_gogpt = identity_bin_per_row if identity_bin_per_row is not None else ["no_hit"] * len(split["sequences"])
            try:
                gogpt_result = score_gogpt_baseline(
                    sequences=split["sequences"], go_ids_true=split["go_ids"],
                    identity_bins=bins_for_gogpt, cfg=cfg, device=device,
                    metric_fns=metric_fns_all,
                )
                results["gogpt_baseline"] = dict(gogpt_result["overall"])
                results["gogpt_baseline"]["_by_identity_bin"] = gogpt_result.get("by_identity_bin")
                # NOT score_by_frequency_bucket(term_vocab's bucket column indices):
                # score_gogpt_baseline builds its OWN combined true+predicted term
                # vocabulary internally (pipeline/baselines_gogpt.py's
                # score_gogpt_baseline, `term_vocab = sorted({... go_ids_true +
                # predicted_go_ids ...})`), not this split's shared `term_vocab` --
                # so `term_freq_buckets`' column indices (computed against the
                # shared vocab) would silently misalign with gogpt's own y_true/
                # y_score columns. score_gogpt_baseline also never returns its
                # y_true/y_score matrices, so there is nothing to re-slice here
                # even if the vocabularies did match. Recording an honest None
                # rather than a silently-misaligned stratification.
                results["gogpt_baseline"]["by_frequency_bucket"] = None
                print(
                    "[evaluate] gogpt_baseline: by_frequency_bucket SKIPPED (gogpt scores against its "
                    "own combined true+predicted term vocabulary, not this split's shared term_vocab -- "
                    "would misalign with term_freq_buckets' column indices)"
                )
            except GoGptUnavailableError as e:
                reason = str(e)
                print(f"[evaluate] gogpt baseline SKIPPED: {reason}")
                results["gogpt_baseline"] = {"status": "skipped", "reason": reason}
            except Exception as exc:
                reason = f"unexpected failure: {exc}"
                print(f"[evaluate] gogpt_baseline: SKIPPED ({reason})")
                results["gogpt_baseline"] = {"status": "skipped", "reason": reason}
    else:
        reason = "cfg['eval']['baselines'] does not list 'gogpt', or this split has no raw sequences"
        print(f"[evaluate] gogpt_baseline: SKIPPED ({reason})")
        results["gogpt_baseline"] = {"status": "skipped", "reason": reason}

    if "mean_pool_baseline" in score_matrices:
        shuffled_y_true = _score_permutation_control(y_true, seed=LABEL_SHUFFLE_SEED)
        print(f"[evaluate] label_shuffle_control: re-scoring mean_pool_baseline's existing score matrix against shuffled labels")
        results["label_shuffle_control"] = score_all_metrics(shuffled_y_true, score_matrices["mean_pool_baseline"], metric_names)
    else:
        print("[evaluate] label_shuffle_control: SKIPPED (mean_pool_baseline score matrix not available on this split)")

    floors = _check_signal_floor(results)
    for name, floor in floors.items():
        results[name]["signal_floor"] = floor

    _check_reverse_retriever(model, results)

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
    cmd = [sys.executable, "-m", "cafaeval", str(obo_path), str(pred_dir), str(gt_path), "-out_dir", str(results_dir)]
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

def run_evaluation(model: dict, features: dict, cfg: dict, out_dir, splits: Optional[dict] = None, device=None) -> dict:
    """Stage 7. Score every available model/baseline on features['test']
    (and features['val'] if present) with the same 5 metrics, print one
    side-by-side table per split, write out_dir/eval_metrics.json, and
    return the metrics dict (plain nested dicts/floats so an outer
    multi-seed/Holm-Bonferroni script can aggregate across runs later).

    `splits` is the raw dict pipeline/data_preprocessing.py's clean_and_split
    returns (NOT `features`, which is post feature-extraction) -- optional;
    when given, it supplies identity_bin_per_row/best_hit_train_id/train
    rows so _evaluate_split can additionally score diamond_transfer, stle,
    the non-learned identity-bin blend, and (opt-in) the GO-GPT baseline.
    When `splits` is None, every one of those degrades to an honest skip,
    never a crash. `device` is optional, needed only by the stle/gogpt scorers.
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

    train_rows_by_id = None
    if splits is not None:
        train_rows_by_id = {row.get("id", f"train{i}"): row for i, row in enumerate(splits.get("train", []))}

    # Computed ONCE (train-set GO-term frequency is a property of the
    # vocabulary, not of which split -- test or val -- is being scored) and
    # passed to every split below.
    term_freq_buckets = compute_term_frequency_buckets(term_vocab, splits)

    metrics: dict = {}
    score_matrices_by_split: dict = {}
    for split_name in ("test", "val"):
        identity_bin_per_row = splits.get("identity_bin_per_row", {}).get(split_name) if splits is not None else None
        best_hit_train_id = splits.get("best_hit_train_id", {}).get(split_name) if splits is not None else None
        split_results, score_matrices = _evaluate_split(
            model, features, split_name, term_vocab, metric_names, cfg=cfg, out_dir=out_dir,
            identity_bin_per_row=identity_bin_per_row, best_hit_train_id=best_hit_train_id,
            train_rows_by_id=train_rows_by_id, term_freq_buckets=term_freq_buckets, device=device,
        )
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
