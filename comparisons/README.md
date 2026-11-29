# Comparisons (not the proposed model)

This tree holds published bars, multi-metric boards, and ablations.

The proposed model lives in `../ontologue_goalpha/`.

## Layout

| Path | Role |
|---|---|
| `bars.py` | Tagged SOTA / baseline numbers + protocol |
| `metrics.py` | Fmax, Smin, IA, AUPR, AUC, MCC helpers |
| `run_multi_metric_board.py` | Build JSON board for knn / neural / routed / LTR |

## Protocol rule

Never claim a win by shopping Fmax from one paper and IA-Fw from another.
Re-score under the locked BioReason-Pro test + cafaeval, or tag the bar.
