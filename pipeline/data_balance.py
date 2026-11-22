"""Report per-GO-term class balance on the training split.

Flat function module (no classes), print-instrumented per this project's
style. Per goal.md: check whether data is balanced, then report
precision/recall for terms that are balanced and sensitivity/specificity for
terms that are imbalanced.
"""
from __future__ import annotations

import json
from pathlib import Path

from pipeline.config import log

# Treat each GO term as a binary presence/absence label. A term's positive
# rate within [0.30, 0.70] is "roughly 1:2 to 2:1" and is treated as balanced
# enough for precision/recall to be a fair summary; outside that band the
# class skew is reported via sensitivity/specificity instead, per goal.md.
BALANCE_LOWER = 0.30
BALANCE_UPPER = 0.70


def report_balance(splits: dict, cfg: dict) -> dict:
    """Compute per-GO-term frequency on splits["train"], classify balance, write a JSON report."""
    train_rows = splits["train"]
    n_rows = len(train_rows)
    log("data_balance", f"computing label frequency over {n_rows} train rows")

    term_counts: dict = {}
    for row in train_rows:
        for term in row.get("go_ids") or []:
            term_counts[term] = term_counts.get(term, 0) + 1
    n_terms = len(term_counts)
    print(f"[data_balance] distinct GO terms observed in train: {n_terms}")

    term_rates = {term: count / n_rows for term, count in term_counts.items()} if n_rows else {}
    balanced_terms = [t for t, r in term_rates.items() if BALANCE_LOWER <= r <= BALANCE_UPPER]
    imbalanced_terms = [t for t, r in term_rates.items() if r < BALANCE_LOWER or r > BALANCE_UPPER]
    print(f"[data_balance] balanced terms (positive rate in [{BALANCE_LOWER:.0%}, {BALANCE_UPPER:.0%}]): {len(balanced_terms)}")
    print(f"[data_balance] imbalanced terms (outside that band): {len(imbalanced_terms)}")

    sorted_by_count = sorted(term_counts.items(), key=lambda kv: kv[1], reverse=True)
    most_frequent = sorted_by_count[:5]
    least_frequent = sorted_by_count[-5:] if len(sorted_by_count) >= 5 else sorted_by_count
    print(f"[data_balance] most frequent terms: {most_frequent}")
    print(f"[data_balance] least frequent terms: {least_frequent}")

    print(
        f"[data_balance] metric regime per goal.md: {len(balanced_terms)} balanced term(s) -> "
        f"score with precision/recall; {len(imbalanced_terms)} imbalanced term(s) -> "
        f"score with sensitivity/specificity"
    )

    output_dir = Path(cfg["train"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "data_balance_report.json"

    summary = {
        "n_train_rows": n_rows,
        "n_distinct_go_terms": n_terms,
        "balance_threshold_lower": BALANCE_LOWER,
        "balance_threshold_upper": BALANCE_UPPER,
        "n_balanced_terms": len(balanced_terms),
        "n_imbalanced_terms": len(imbalanced_terms),
        "balanced_terms": balanced_terms,
        "most_frequent_terms": most_frequent,
        "least_frequent_terms": least_frequent,
        "metric_regime": {
            "balanced_terms_metric": "precision_recall",
            "imbalanced_terms_metric": "sensitivity_specificity",
        },
    }

    with report_path.open("w") as f:
        json.dump(summary, f, indent=2)
    print(f"[data_balance] wrote balance report to {report_path}")

    return summary
