"""Traceable research-pack generator from verified fictional aggregates."""
import json
from pathlib import Path

from .artifacts import digest
from .experiment import _source_fingerprint
from .report_sources import load_benchmark_fixture, load_human_fixture, load_learning_fixture
from .research_dashboard import write_dashboard
from .research_plots import generate_plots


def _display(value):
    return "Not available" if value is None else f"{value:.3f}"


def _interval(value):
    return "Not available" if value is None else f"[{_display(value[0])}, {_display(value[1])}]"


def _source_ledger(benchmark, human, learning):
    return {
        "benchmark": {"receipt_sha256": benchmark.receipt_sha256, "benchmark_json_sha256": benchmark.payload_sha256,
                      "source_code_sha256": benchmark.payload["benchmark_source_sha256"]},
        "human": ({"receipt_sha256": human.receipt_sha256, "human_json_sha256": human.payload_sha256,
                   "source_code_sha256": human.payload["source_sha256"]} if human else None),
        "learning": ({"config_sha256": learning.receipt_sha256, "run_json_sha256": learning.payload_sha256,
                      "run_id": learning.payload["run_id"],
                      "source_code_sha256": learning.payload["source_sha256"]} if learning else None),
    }


def _markdown(benchmark, human, learning, plots, ledger):
    rows = ["# Syntactic agreement: fictional research engineering report", "",
            "**FICTIONAL FIXTURE ONLY. No official benchmark or original human behavioral results are available here.**",
            "", "## Methods", "",
            "Canonical subject–verb number targets (0 singular, 1 plural); frozen fixture model predictions. "
            "Strict accuracy counts abstentions as incorrect; answered-only accuracy and coverage are separate. "
            "Macro metrics require both reference classes; probability calibration uses only probability-bearing "
            "predictions. Attractor cohorts are separate and length means whitespace-token count. "
            "Subject distance is unavailable without actual annotations.",
            "", "## Primary held-out fictional fixture", "",
            "| Model | Rows | Correct | Abstained | Strict accuracy | Answered accuracy | Macro F1 | Balanced accuracy | "
            "Row-level Wilson 95% | Calibration N | ECE |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for model in benchmark.payload["models"]:
        metric = model["splits"]["test"]["overall"]
        rows.append(f"| {model['model_id']} | {metric['total']} | {metric['correct']} | {metric['abstained']} | "
                    f"{_display(metric['accuracy'])} | {_display(metric['answered_accuracy'])} | "
                    f"{_display(metric['macro_f1'])} | {_display(metric['balanced_accuracy'])} | "
                    f"{_interval(metric['accuracy_wilson_95'])} | {metric['calibration']['count']} | "
                    f"{_display(metric['calibration']['ece'])} |")
    rows.extend(["", "## Fictional attractor cohorts (not pooled)", "",
                 "| Model | Attractors | Status | N | Strict accuracy | Descriptive error interval |",
                 "|---|---:|---|---:|---:|---|"])
    for model in benchmark.payload["models"]:
        for k in range(6):
            result = model["splits"][f"test.{k}"]
            metric = result["overall"]
            rows.append(f"| {model['model_id']} | {k} | {result['status']} | {metric['total']} | "
                        f"{_display(metric['accuracy'])} | {_interval(metric['error_wilson_95'])} |")
    rows.extend(["", "## Learning curve", ""])
    if learning is None:
        rows.append("Not available: no verified completed fictional experiment run was supplied.")
    else:
        run = learning.payload
        rows.extend([f"Run ID: {run['run_id']}. Model: {run['config']['model']}; seed: {run['config']['seed']}. "
                     f"Best validation epoch: {run['best_epoch']}. Validation N={run['metrics']['validation']['count']}; "
                     f"fictional test N={run['metrics']['test']['count']}.",
                     "", "| Epoch | Validation accuracy |", "|---:|---:|"])
        rows.extend(f"| {epoch['epoch']} | {_display(epoch['validation_accuracy'])} |" for epoch in run["epochs"])
        rows.extend(["", "Validation learning curve only; no unrecorded training loss is invented."])
    rows.extend(["", "## Fictional human alignment", ""])
    if human is None:
        rows.append("Not available: no verified fictional human analysis report was supplied.")
    else:
        rows.extend(["These are artificial paradigm/condition aggregates, not original study data.", "",
                     "| Paradigm | Condition | Items | Participants | Trials | Model item accuracy | Human answered accuracy | "
                     "RT median (ms) |",
                     "|---|---|---:|---:|---:|---:|---:|"])
        for group in human.payload["groups"]:
            rows.append(f"| {group['paradigm']} | {group['condition']} | {group['items']} | {group['participants']} | "
                        f"{group['trials']} | {_display(group['model_item_metrics']['accuracy'])} | "
                        f"{_display(group['human']['answered_accuracy'])} | {_display(group['rt']['median_ms'])} |")
        rows.extend(["", "| Paradigm / condition | Outcome | Items | Participants | Pearson r | Crossed bootstrap 95% | Holm p |",
                     "|---|---|---:|---:|---:|---:|---:|"])
        for group in human.payload["groups"]:
            for result in group["associations"]:
                rows.append(f"| {group['paradigm']} / {group['condition']} | {result['outcome']} | {result['items']} | "
                            f"{result['participants']} | {_display(result['effect_r'])} | "
                            f"{_interval(result['bootstrap_ci_95'])} | {_display(result['p_holm'])} |")
    rows.extend(["", "## Generated figures and local dashboard", "",
                 *[f"![Fictional {name[:-4]} plot](figures/{name})" for name in plots],
                 "", "[Open local aggregate-only dashboard](dashboard.html)", "",
                 "## Evidence ledger", "",
                 "All tables above trace to verified source receipt and payload SHA-256 values. "
                 "The source ledger is also copied to source-ledger.json.", ""])
    for kind, entry in ledger.items():
        rows.append(f"### {kind.capitalize()}")
        if entry is None:
            rows.append("Not supplied.")
        else:
            rows.extend(f"- {key}: {value}" for key, value in entry.items())
        rows.append("")
    rows.extend(["## Limitations", "",
                 "- No official full-data results, original human records or pretrained model quality claims.",
                 "- Wilson intervals are descriptive row-level intervals; duplicates and overlapping cohorts are not independent.",
                 "- Fictional human associations are exploratory and do not support population-level or causal inference.",
                 "- Actual study authorization, data/model provenance, full checkpoint evaluation and release remain unresolved.",
                 "- This report cannot establish causal explanations from token sensitivity or gradient/occlusion methods.",
                 "", "## References (context only)", "",
                 "- Linzen, Dupoux and Goldberg (2016), Assessing the Ability of LSTMs to Learn Syntax-Sensitive Dependencies. "
                 "[Paper](https://aclanthology.org/Q16-1037/).",
                 "- Warstadt et al. (2020), BLiMP: The Benchmark of Linguistic Minimal Pairs for English. "
                 "[Paper](https://doi.org/10.1162/tacl_a_00321).",
                 ""])
    return "\n".join(rows)


def build_research_fixture(benchmark_root, output_dir, *, human_root=None, learning_root=None):
    """Verify local aggregate input receipts first; no original data or checkpoint inference."""
    root = Path(output_dir)
    if "human_behavior_data" in root.resolve().parts or root.exists() or root.is_symlink():
        raise ValueError("Use a new report directory outside historical human data.")
    benchmark = load_benchmark_fixture(benchmark_root)
    human = load_human_fixture(human_root) if human_root is not None else None
    learning = load_learning_fixture(learning_root) if learning_root is not None else None
    ledger = _source_ledger(benchmark, human, learning)
    root.mkdir(parents=True, exist_ok=False)
    plots = generate_plots(benchmark, root / "figures", human=human, learning=learning)
    dashboard = write_dashboard(root / "dashboard.html", benchmark, human)
    report = root / "research-report.md"
    report.write_text(_markdown(benchmark, human, learning, plots, ledger), encoding="utf-8")
    ledger_path = root / "source-ledger.json"
    ledger_path.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    files = [report, ledger_path, dashboard, *(root / "figures" / name for name in plots)]
    receipt = {"schema_version": 1, "scope": "fictional-fixture", "generator_source_sha256": _source_fingerprint(),
               "files": {path.relative_to(root).as_posix(): digest(path) for path in files}}
    (root / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return root
