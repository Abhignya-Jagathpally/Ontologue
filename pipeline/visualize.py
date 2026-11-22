"""Stage 9: turn Stage 7's evaluate.py metrics into a chart + markdown report.

Per research_workspace/GUARDRAILS.md's "one discipline missing from every
failed track": no model/baseline result means anything on its own -- it only
means something sitting next to the mandatory mean_pool_baseline and
triv3_baseline numbers. This module's one job is to make that comparison
visually unavoidable (grouped bar chart, one group per metric, one bar per
model/baseline) and to write it down in plain language in a markdown summary.

Flat function module, print/log-instrumented at every step, per this
project's style (pipeline/config.py, pipeline/clustering.py,
pipeline/data_balance.py). A plotting failure is caught and reported rather
than allowed to crash the run (same pattern as clustering.py's
_umap_projection) -- everything else here is allowed to raise normally.
"""
from __future__ import annotations

import json
from pathlib import Path

from pipeline.config import log

# The 5 metrics evaluate.py always computes, in table/plot order.
ALL_METRIC_NAMES = ["fmax", "smin", "aupr", "auc", "mcc"]
HIGHER_IS_BETTER = ["fmax", "aupr", "auc", "mcc"]  # smin is lower-is-better, handled separately

# Known candidate model/baseline names evaluate.py can score, mandatory ones first.
MANDATORY_BASELINES = ["mean_pool_baseline", "triv3_baseline"]
KNOWN_CANDIDATES = MANDATORY_BASELINES + ["forward_head"]


def _extract_scored_splits(metrics: dict) -> dict:
    """Return {split_name: {model_name: {metric: value}}} for every split in
    `metrics` that is a non-empty dict of per-model metric dicts. Skips
    'cafaeval' (different shape) and any split that is missing/empty."""
    scored = {}
    for split_name in ("test", "val"):
        split_data = metrics.get(split_name)
        if isinstance(split_data, dict) and split_data:
            scored[split_name] = split_data
        else:
            print(f"[visualize] split '{split_name}' absent or empty in metrics, nothing to plot/report for it")
    return scored


def _order_models(model_names: list) -> list:
    """Mandatory baselines first (in a fixed order), then everything else alphabetically."""
    ordered = [m for m in MANDATORY_BASELINES if m in model_names]
    rest = sorted(m for m in model_names if m not in MANDATORY_BASELINES)
    return ordered + rest


def _plot_comparison_chart(split_name: str, split_results: dict, out_dir: Path) -> str:
    """Build and save the grouped bar chart for one split: left subplot =
    fmax/aupr/auc/mcc (higher is better), right subplot = smin alone, axis
    inverted and labeled so a taller bar still reads as 'better' even though
    the raw Smin number is lower-is-better. Returns the saved path, or ''
    if plotting failed (caught, not re-raised -- see module docstring)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        model_names = _order_models(list(split_results.keys()))
        colors = plt.get_cmap("tab10")(np.linspace(0, 1, max(len(model_names), 1)))
        color_by_model = {name: colors[i] for i, name in enumerate(model_names)}

        fig, (ax_main, ax_smin) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [2, 1]})

        # Left: higher-is-better metrics, grouped by metric, one bar per model.
        n_models = len(model_names)
        bar_width = 0.8 / max(n_models, 1)
        x = np.arange(len(HIGHER_IS_BETTER))
        for i, model_name in enumerate(model_names):
            row = split_results[model_name]
            values = [row.get(m, float("nan")) for m in HIGHER_IS_BETTER]
            offsets = x + (i - (n_models - 1) / 2) * bar_width
            ax_main.bar(offsets, values, width=bar_width, label=model_name, color=color_by_model[model_name])
        ax_main.set_xticks(x)
        ax_main.set_xticklabels(HIGHER_IS_BETTER)
        ax_main.set_ylabel("score (higher is better)")
        ax_main.set_title(f"{split_name}: fmax / aupr / auc / mcc (higher is better)")
        ax_main.legend(fontsize=8)
        ax_main.axhline(0, color="black", linewidth=0.5)

        # Right: Smin alone, axis inverted so a taller bar still means "better",
        # with the raw (true) value annotated on each bar to avoid a misread.
        smin_x = np.arange(1)
        for i, model_name in enumerate(model_names):
            value = split_results[model_name].get("smin", float("nan"))
            offset = smin_x + (i - (n_models - 1) / 2) * bar_width
            ax_smin.bar(offset, [value], width=bar_width, color=color_by_model[model_name])
            ax_smin.annotate(f"{value:.3f}", xy=(offset[0], value), ha="center", va="bottom", fontsize=7)
        ax_smin.set_xticks(smin_x)
        ax_smin.set_xticklabels(["smin"])
        ax_smin.invert_yaxis()  # taller bar after inversion == lower Smin == better
        ax_smin.set_ylabel("Smin (axis INVERTED: taller bar = lower Smin = better)")
        ax_smin.set_title(f"{split_name}: smin (LOWER raw value is better)")

        fig.suptitle(f"Model vs. mandatory baselines -- {split_name} split (GUARDRAILS.md comparison)")
        fig.tight_layout()
        png_path = out_dir / f"metrics_comparison_{split_name}.png"
        fig.savefig(png_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[visualize] saved comparison chart for split='{split_name}' -> {png_path}")
        return str(png_path)
    except Exception as exc:  # plotting failure must not crash Stage 9 -- see module docstring
        print(f"[visualize] WARNING: plotting failed for split='{split_name}' ({exc}), skipping its PNG")
        return ""


def _metrics_table_markdown(split_results: dict) -> str:
    """Plain markdown table: one row per model, mandatory baselines first."""
    model_names = _order_models(list(split_results.keys()))
    header = "| model | " + " | ".join(ALL_METRIC_NAMES) + " |"
    sep = "|---|" + "|".join(["---"] * len(ALL_METRIC_NAMES)) + "|"
    lines = [header, sep]
    for name in model_names:
        row = split_results[name]
        cells = []
        for m in ALL_METRIC_NAMES:
            value = row.get(m)
            cells.append(f"{value:.4f}" if isinstance(value, (int, float)) else "n/a")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _beats_both_baselines_sentence(split_name: str, split_results: dict) -> str:
    """One explicit sentence: did any non-baseline model beat BOTH mandatory
    baselines on Fmax? State plainly if the honest answer is 'no', or if the
    baselines themselves are missing so the comparison can't even be made."""
    has_mean_pool = "mean_pool_baseline" in split_results
    has_triv3 = "triv3_baseline" in split_results
    if not (has_mean_pool and has_triv3):
        missing = [b for b in MANDATORY_BASELINES if b not in split_results]
        return (
            f"On **{split_name}**: cannot judge any model against GUARDRAILS.md's mandatory "
            f"comparison -- {', '.join(missing)} was not scored in this run."
        )

    mean_pool_fmax = split_results["mean_pool_baseline"].get("fmax", float("-inf"))
    triv3_fmax = split_results["triv3_baseline"].get("fmax", float("-inf"))
    floor = max(mean_pool_fmax, triv3_fmax)

    candidates = {
        name: row.get("fmax", float("-inf"))
        for name, row in split_results.items()
        if name not in MANDATORY_BASELINES
    }
    winners = {name: fmax for name, fmax in candidates.items() if fmax > floor}
    if not candidates:
        return (
            f"On **{split_name}**: no non-baseline model was scored this run, so there is "
            f"nothing to compare against mean_pool_baseline (fmax={mean_pool_fmax:.4f}) and "
            f"triv3_baseline (fmax={triv3_fmax:.4f})."
        )
    if winners:
        best_name = max(winners, key=winners.get)
        return (
            f"On **{split_name}**: **{best_name}** (fmax={winners[best_name]:.4f}) beat BOTH "
            f"mandatory baselines on Fmax (mean_pool_baseline={mean_pool_fmax:.4f}, "
            f"triv3_baseline={triv3_fmax:.4f})."
        )
    return (
        f"On **{split_name}**: no scored model beat BOTH mandatory baselines on Fmax -- "
        f"mean_pool_baseline={mean_pool_fmax:.4f}, triv3_baseline={triv3_fmax:.4f}, and the "
        f"best non-baseline candidate was {max(candidates, key=candidates.get)} "
        f"(fmax={max(candidates.values()):.4f})."
    )


def _skipped_models_note(split_results: dict) -> str:
    """List which of the known candidate models were NOT scored on this split."""
    skipped = [name for name in KNOWN_CANDIDATES if name not in split_results]
    if not skipped:
        return "All known candidate models/baselines were scored."
    return (
        f"Not scored this run: {', '.join(skipped)} (see the evaluate.py console transcript for "
        f"the specific SKIPPED reason printed by Stage 7). `reverse_retriever` is never scored "
        f"here by design -- it performs GO->sequence retrieval, not sequence->GO term prediction, "
        f"so these term-prediction metrics do not apply to it."
    )


def _write_summary_markdown(metrics: dict, cfg: dict, scored_splits: dict, out_dir: Path) -> Path:
    """Write out_dir/RUN_SUMMARY.md: experiment/config header, debug-run
    warning if applicable, scored-vs-skipped note, full metrics table per
    split, and one explicit beats-both-baselines sentence per split."""
    experiment_name = cfg.get("experiment_name", "UNKNOWN")
    encoder_cfg = cfg.get("encoder", {})
    model_cfg = cfg.get("model", {})
    debug_max_rows = cfg.get("data", {}).get("debug_max_rows")

    lines = [f"# Run summary: {experiment_name}", ""]

    if debug_max_rows:
        lines += [
            f"**This is a smoke-scale run capped at `debug_max_rows={debug_max_rows}` rows -- "
            "not a real result.** Numbers below are only a pipeline-wiring sanity check, not a "
            "claim about model quality.",
            "",
        ]

    lines += [
        "## Config",
        f"- encoder: backbone=`{encoder_cfg.get('backbone')}`, checkpoint=`{encoder_cfg.get('checkpoint')}`, "
        f"frozen={encoder_cfg.get('frozen')}, peft={encoder_cfg.get('peft')}",
        f"- model: head=`{model_cfg.get('head')}`, decoder_checkpoint=`{model_cfg.get('decoder_checkpoint')}`, "
        f"bidirectional={model_cfg.get('bidirectional')}",
        "",
    ]

    for split_name, split_results in scored_splits.items():
        lines += [
            f"## {split_name} split",
            "",
            _skipped_models_note(split_results),
            "",
            _metrics_table_markdown(split_results),
            "",
            _beats_both_baselines_sentence(split_name, split_results),
            "",
        ]

    cafaeval_status = metrics.get("cafaeval", {}).get("status") if isinstance(metrics.get("cafaeval"), dict) else None
    if cafaeval_status:
        lines += [f"## cafaeval", "", f"status: `{cafaeval_status}`", ""]

    summary_path = out_dir / "RUN_SUMMARY.md"
    summary_path.write_text("\n".join(lines))
    print(f"[visualize] wrote run summary -> {summary_path}")
    return summary_path


def write_report(metrics: dict, cfg: dict, out_dir) -> dict:
    """Stage 9 entry point. Build the grouped bar chart(s) comparing every
    scored model/baseline against the mandatory baselines, and write a plain
    markdown RUN_SUMMARY.md. Returns a dict of what was written; returns
    {'status': 'nothing_to_visualize', ...} rather than crashing if `metrics`
    is empty or missing the expected per-split shape."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log("visualize", "Stage 9: building metrics comparison chart(s) + RUN_SUMMARY.md")

    if not isinstance(metrics, dict) or not metrics:
        print("[visualize] metrics is empty/missing -- nothing to visualize")
        return {"status": "nothing_to_visualize", "reason": "metrics is empty or not a dict"}

    scored_splits = _extract_scored_splits(metrics)
    if not scored_splits:
        print("[visualize] no split in metrics has any scored model/baseline -- nothing to visualize")
        return {"status": "nothing_to_visualize", "reason": "no split had any scored model/baseline"}

    png_paths = {}
    for split_name, split_results in scored_splits.items():
        png_path = _plot_comparison_chart(split_name, split_results, out_dir)
        if png_path:
            png_paths[split_name] = png_path

    summary_path = _write_summary_markdown(metrics, cfg, scored_splits, out_dir)

    result = {
        "status": "ok",
        "splits_visualized": list(scored_splits.keys()),
        "comparison_pngs": png_paths,
        "run_summary_md": str(summary_path),
    }
    print(f"[visualize] Stage 9 done: {json.dumps(result, indent=2)}")
    return result
