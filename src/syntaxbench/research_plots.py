"""Regenerate local SVG research figures from reconciled fictional receipts."""
from pathlib import Path

import numpy as np

from .report_sources import ReportSource


def _figure(plt, title, source):
    fig, axis = plt.subplots(figsize=(8, 4.8))
    fig.suptitle("FICTIONAL FIXTURE | " + title, fontsize=14, fontweight="bold")
    fig.text(.01, .01, f"Source SHA-256: {source[:16]}… · not an official model/study result", fontsize=8)
    return fig, axis


def _save(fig, path, plt):
    fig.tight_layout(rect=(0, .09, 1, .95))
    fig.savefig(path, format="svg", metadata={"Date": None})
    plt.close(fig)


def _accuracy_plot(plt, report, root, attractors):
    payload = report.payload
    if attractors:
        categories = [f"test.{k}" for k in range(6)]
        labels = []
        for k, split in enumerate(categories):
            receipt = payload["split_receipts"][split]
            detail = "missing" if receipt["status"] == "missing" else f"N={receipt['count']}"
            labels.append(f"{k}\n{detail}")

        def metrics(model):
            return [model["splits"][split]["overall"] for split in categories]
        title, filename, xlabel = "Attractor cohorts", "attractors.svg", "Attractor count (separate cohorts)"
    else:
        categories = ("1-5", "6-10", "11-20", "21+")
        first = payload["models"][0]["splits"]["test"]["length"]
        labels = [f"{key}\nN={first[key]['total']}" for key in categories]

        def metrics(model):
            return [model["splits"]["test"]["length"][key] for key in categories]
        title, filename, xlabel = "Preamble length", "length.svg", "Whitespace token count"
    fig, axis = _figure(plt, title, report.payload_sha256)
    x = np.arange(len(categories))
    model_count = len(payload["models"])
    offsets = np.linspace(-.045, .045, model_count) if model_count > 1 else [0]
    markers = ("o", "s", "^", "D", "v", "P")
    for index, (model, offset) in enumerate(zip(payload["models"], offsets)):
        values = metrics(model)
        position = x + offset
        marker = markers[index % len(markers)]
        ys = [row["accuracy"] if row["accuracy"] is not None else np.nan for row in values]
        if attractors:
            intervals = [row["accuracy_wilson_95"] for row in values]
            minus = [max(0, y - interval[0]) if interval is not None else np.nan
                     for y, interval in zip(ys, intervals)]
            plus = [max(0, interval[1] - y) if interval is not None else np.nan
                    for y, interval in zip(ys, intervals)]
            axis.errorbar(position, ys, yerr=[minus, plus], marker=marker, capsize=3, label=model["model_id"])
        else:
            axis.plot(position, ys, marker=marker, label=model["model_id"])
    axis.set_xticks(x, labels)
    axis.set(xlabel=xlabel, ylabel="Strict accuracy (all rows)", ylim=(-.03, 1.03),
             xlim=(-.35, len(categories) - .65))
    axis.grid(alpha=.22)
    axis.legend(fontsize=8, loc="best")
    if attractors:
        fig.text(.01, .045, "Descriptive row-level Wilson intervals; cohorts are not pooled. Points slightly offset for legibility.",
                 fontsize=8)
    else:
        fig.text(.01, .045, "Points slightly offset for legibility.", fontsize=8)
    _save(fig, root / filename, plt)


def _confusion(plt, report, root):
    models = report.payload["models"]
    fig, axes = plt.subplots(1, len(models), figsize=(max(7, 3.2 * len(models)), 4.7), squeeze=False)
    fig.suptitle("FICTIONAL FIXTURE | Primary test confusion", fontweight="bold")
    fig.text(.01, .01, f"Source SHA-256: {report.payload_sha256[:16]}…", fontsize=8)
    for axis, model in zip(axes[0], models):
        metric = model["splits"]["test"]["overall"]
        matrix = np.asarray(metric["confusion"]["counts"])
        axis.imshow(matrix, cmap="Blues", vmin=0, aspect="auto")
        axis.set(title=f"{model['model_id']}\nN={metric['total']}", xlabel="Prediction", ylabel="Target")
        axis.set_xticks([0, 1, 2], ["0", "1", "abstain"])
        axis.set_yticks([0, 1], ["0", "1"])
        for row in range(2):
            for col in range(3):
                color = "white" if matrix[row, col] > matrix.max() / 2 else "black"
                axis.text(col, row, str(matrix[row, col]), ha="center", va="center", color=color)
    _save(fig, root / "confusion.svg", plt)


def _calibration(plt, report, root):
    fig, axis = _figure(plt, "Winning-score calibration", report.payload_sha256)
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Ideal reference")
    plotted = False
    for model in report.payload["models"]:
        calibration = model["splits"]["test"]["overall"]["calibration"]
        cells = [cell for cell in calibration["bins"] if cell["count"]]
        if not cells:
            continue
        plotted = True
        axis.plot([cell["mean_confidence"] for cell in cells],
                  [cell["accuracy"] for cell in cells], marker="o",
                  label=f"{model['model_id']} (N={calibration['count']})")
    if not plotted:
        axis.text(.5, .15, "No probability-bearing predictions", ha="center")
    axis.set(xlabel="Mean winning probability", ylabel="Observed accuracy", xlim=(0, 1), ylim=(0, 1))
    axis.grid(alpha=.22)
    axis.legend(fontsize=8)
    _save(fig, root / "calibration.svg", plt)


def _learning(plt, report, root):
    run = report.payload
    fig, axis = _figure(plt, f"Validation learning curve · {run['run_id'][:10]}", report.payload_sha256)
    epochs = run["epochs"]
    axis.plot([row["epoch"] for row in epochs], [row["validation_accuracy"] for row in epochs], marker="o")
    axis.axvline(run["best_epoch"], linestyle="--", color="teal", label="Validation-selected best")
    axis.set(xlabel="Epoch", ylabel=f"Validation accuracy (N={run['split_receipts']['validation']['count']})",
             ylim=(-.03, 1.03))
    axis.set_xticks([row["epoch"] for row in epochs])
    axis.legend()
    axis.grid(alpha=.22)
    _save(fig, root / "learning.svg", plt)


def _human(plt, report, root):
    groups = report.payload["groups"]
    data = [(group, result) for group in groups for result in group["associations"]]
    fig, axis = plt.subplots(figsize=(12, max(5, .48 * len(data))))
    fig.suptitle("FICTIONAL FIXTURE | Human–model association", fontweight="bold")
    fig.text(.01, .01, f"Source SHA-256: {report.payload_sha256[:16]}… · no actual human data", fontsize=8)
    labels = []
    for index, (group, result) in enumerate(data):
        paradigm = group["paradigm"].removeprefix("fixture-")
        condition = group["condition"].removeprefix("fixture-")
        outcome = "Response" if result["outcome"] == "human-binary-response" else "RT"
        labels.append(f"{paradigm} · {condition} · {outcome} (N={result['items']}, p={result['participants']})")
        effect = result["effect_r"]
        if effect is None:
            axis.text(0, index, "Unavailable", ha="center", color="gray")
            continue
        interval = result["bootstrap_ci_95"]
        if interval is not None:
            axis.hlines(index, interval[0], interval[1], color="teal", linewidth=2)
        axis.plot(effect, index, "o", color="navy")
    axis.axvline(0, color="gray", linestyle="--")
    axis.set_yticks(range(len(labels)), labels, fontsize=9)
    axis.set_ylim(len(labels) - .5, -.5)
    axis.set(xlabel="Exploratory Pearson r (crossed bootstrap interval if available)", xlim=(-1.05, 1.05))
    axis.grid(axis="x", alpha=.2)
    _save(fig, root / "human-alignment.svg", plt)


def generate_plots(benchmark, output_dir, *, human=None, learning=None):
    """Only call with sources returned by report_sources loaders."""
    if not isinstance(benchmark, ReportSource) or benchmark.payload.get("data_scope") != "fictional-fixture":
        raise ValueError("Verified fictional benchmark source required.")
    if human is not None and (not isinstance(human, ReportSource) or human.payload.get("scope") != "fictional-fixture"):
        raise ValueError("Verified fictional human source required.")
    if learning is not None and (not isinstance(learning, ReportSource) or learning.payload.get("config", {}).get("data_scope") != "fixture"):
        raise ValueError("Verified fictional learning manifest required.")
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from cycler import cycler

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    with plt.rc_context({"svg.fonttype": "none", "svg.hashsalt": "syntaxbench-fixture-v1",
                         "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.prop_cycle": cycler(color=["#203c58", "#087f83", "#b56332", "#5b6d8d",
                                                          "#8b5a81", "#587d49"])}):
        _accuracy_plot(plt, benchmark, root, True)
        _confusion(plt, benchmark, root)
        _accuracy_plot(plt, benchmark, root, False)
        _calibration(plt, benchmark, root)
        if learning is not None:
            _learning(plt, learning, root)
        if human is not None:
            _human(plt, human, root)
    return sorted(path.name for path in root.glob("*.svg"))
