"""Read and reconcile only checksummed aggregate fictional research receipts."""
import csv
from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path
import re

from .benchmark import BENCHMARK_SPLITS, _flatten
from .cohorts import DISTANCE_BINS, LENGTH_BINS
from .human_report import _row

MAX_BYTES = 16 * 1024 * 1024
HEX64 = re.compile(r"[0-9a-f]{64}")
SAFE_ID = re.compile(r"[A-Za-z0-9_./-]{1,100}")


def _bytes(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError("Required aggregate artifact missing or nonregular.")
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("Aggregate artifact exceeds size bound.")
    with path.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("Aggregate artifact exceeds size bound.")
    return raw, hashlib.sha256(raw).hexdigest()


def _reject_constant(_):
    raise ValueError("Nonfinite JSON constant in aggregate artifact.")


def _json(path):
    raw, sha = _bytes(path)
    obj = json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)
    if not isinstance(obj, dict):
        raise ValueError("Expected object aggregate artifact.")
    return obj, sha


def _receipt_hash(value, expected):
    if not isinstance(value, str) or not HEX64.fullmatch(value) or value != expected:
        raise ValueError("Aggregate artifact checksum mismatch.")


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _count(value):
    if type(value) is not int or value < 0:
        raise ValueError("Aggregate count must be a nonnegative integer.")
    return value


def _ratio(actual, expected):
    if expected is None:
        if actual is not None:
            raise ValueError("Undefined aggregate metric must be null.")
    elif not _number(actual) or not math.isclose(actual, expected, abs_tol=1e-10, rel_tol=1e-10):
        raise ValueError("Aggregate metric denominator mismatch.")


def _verify_metric(metric):
    total = _count(metric["total"])
    answered, abstained, correct = (_count(metric[key]) for key in ("answered", "abstained", "correct"))
    doc = metric["confusion"]
    if doc["rows"] != [0, 1] or doc["columns"] != [0, 1, "abstained"]:
        raise ValueError("Unexpected confusion schema.")
    matrix = doc["counts"]
    if len(matrix) != 2 or any(len(row) != 3 for row in matrix):
        raise ValueError("Unexpected confusion shape.")
    for row in matrix:
        for value in row:
            _count(value)
    support = [sum(row) for row in matrix]
    if any((sum(support) != total, answered + abstained != total, correct > answered,
            correct != matrix[0][0] + matrix[1][1], abstained != matrix[0][2] + matrix[1][2])):
        raise ValueError("Confusion matrix does not reconcile with aggregate counts.")
    f1, recall = [], []
    for index in (0, 1):
        record = metric["per_class"][str(index)]
        tp, fp, fn = matrix[index][index], matrix[1 - index][index], support[index] - matrix[index][index]
        if any((record["support"] != support[index], record["abstained"] != matrix[index][2],
                record["predicted"] != tp + fp)):
            raise ValueError("Per-class support mismatch.")
        _ratio(record["precision"], tp / (tp + fp) if tp + fp else None)
        _ratio(record["recall"], tp / support[index] if support[index] else None)
        _ratio(record["f1"], (2 * tp) / (2 * tp + fp + fn) if 2 * tp + fp + fn else None)
        f1.append(record["f1"])
        recall.append(record["recall"])
    _ratio(metric["accuracy"], correct / total if total else None)
    _ratio(metric["answered_accuracy"], correct / answered if answered else None)
    _ratio(metric["coverage"], answered / total if total else None)
    _ratio(metric["error_rate"], (total - correct) / total if total else None)
    _ratio(metric["macro_f1"], sum(f1) / 2 if all(support) else None)
    _ratio(metric["balanced_accuracy"], sum(recall) / 2 if all(support) else None)
    for field in ("accuracy_wilson_95", "error_wilson_95"):
        interval = metric[field]
        if total == 0:
            if interval is not None:
                raise ValueError("Empty interval must be null.")
        else:
            if not isinstance(interval, list) or len(interval) != 2 or not all(map(_number, interval)):
                raise ValueError("Invalid interval.")
            point = metric["accuracy" if field.startswith("accuracy") else "error_rate"]
            if not 0 <= interval[0] <= point + 1e-10 or not point - 1e-10 <= interval[1] <= 1:
                raise ValueError("Interval does not contain its point estimate.")
    calibration = metric["calibration"]
    count = _count(calibration["count"])
    if count > answered or len(calibration["bins"]) != 10:
        raise ValueError("Calibration denominator mismatch.")
    _ratio(calibration["coverage"], count / total if total else None)
    seen, ece_sum = 0, 0.0
    for index, cell in enumerate(calibration["bins"]):
        n = _count(cell["count"])
        hits = _count(cell["correct"])
        if hits > n or cell["lower"] != index / 10 or cell["upper"] != (index + 1) / 10:
            raise ValueError("Invalid calibration cell.")
        _ratio(cell["accuracy"], hits / n if n else None)
        confidence = cell["mean_confidence"]
        if n:
            if not _number(confidence) or not cell["lower"] - 1e-10 <= confidence <= cell["upper"] + 1e-10:
                raise ValueError("Calibration confidence outside its bin.")
            ece_sum += n * abs(cell["accuracy"] - confidence)
        elif confidence is not None:
            raise ValueError("Empty confidence cell must be null.")
        seen += n
    if seen != count:
        raise ValueError("Calibration bins do not reconcile.")
    _ratio(calibration["ece"], ece_sum / count if count else None)
    brier = calibration["binary_brier"]
    if count and (not _number(brier) or not 0 <= brier <= 1):
        raise ValueError("Invalid Brier score.")
    if not count and brier is not None:
        raise ValueError("Unavailable Brier score must be null.")


def _verify_csv(raw, expected_rows, keys):
    try:
        table = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
    except (UnicodeError, csv.Error) as exc:
        raise ValueError("Invalid aggregate CSV.") from exc

    def index(rows):
        result = {}
        for row in rows:
            key = tuple(str(row[field]) for field in keys)
            if key in result:
                raise ValueError("Duplicate aggregate CSV row.")
            result[key] = {field: "" if value is None else str(value) for field, value in row.items()}
        return result

    if index(table) != index(expected_rows):
        raise ValueError("Aggregate CSV and JSON metrics do not reconcile.")


@dataclass(frozen=True)
class ReportSource:
    payload: dict
    receipt_sha256: str
    payload_sha256: str


def load_benchmark_fixture(root):
    root = Path(root)
    receipt, receipt_sha = _json(root / "receipt.json")
    if receipt.get("schema_version") != 1 or receipt.get("data_scope") != "fictional-fixture":
        raise ValueError("Only checksummed fictional benchmark receipts are accepted.")
    report, report_sha = _json(root / "benchmark.json")
    table, table_sha = _bytes(root / "metrics.csv")
    _receipt_hash(receipt.get("benchmark_sha256"), report_sha)
    _receipt_hash(receipt.get("metrics_sha256"), table_sha)
    if report.get("data_scope") != "fictional-fixture" or report.get("schema_version") != 1:
        raise ValueError("Official or unknown benchmark scope is not accepted.")
    if not HEX64.fullmatch(report.get("benchmark_source_sha256", "")):
        raise ValueError("Missing benchmark source fingerprint.")
    models = report["models"]
    if not isinstance(models, list) or not 1 <= len(models) <= 12:
        raise ValueError("Expected bounded fixture comparison models.")
    receipts = report["split_receipts"]
    if set(receipts) != set(BENCHMARK_SPLITS):
        raise ValueError("Incomplete benchmark split receipt set.")
    expected_rows = []
    ids = set()
    for model in models:
        name = model["model_id"]
        if not isinstance(name, str) or not SAFE_ID.fullmatch(name) or name in ids:
            raise ValueError("Invalid or duplicate fixture model identifier.")
        ids.add(name)
        if not isinstance(model["kind"], str) or not re.fullmatch(r"[a-z0-9_-]+", model["kind"]):
            raise ValueError("Invalid fixture model kind.")
        if model["seed"] is not None and (type(model["seed"]) is not int or not 0 <= model["seed"] < 2**32):
            raise ValueError("Invalid fixture seed.")
        if set(model["splits"]) != set(BENCHMARK_SPLITS):
            raise ValueError("Incomplete benchmark model split set.")
        for split, result in model["splits"].items():
            status = result["status"]
            split_receipt = receipts[split]
            if status not in {"evaluated", "empty", "missing"} or split_receipt["status"] != status:
                raise ValueError("Split status mismatch.")
            overall = result["overall"]
            _verify_metric(overall)
            if overall["model_id"] != name or overall["total"] != _count(split_receipt["count"]):
                raise ValueError("Model or source denominator mismatch.")
            if (status == "evaluated") != bool(overall["total"]):
                raise ValueError("Split status does not match denominator.")
            for group, bins in (("length", LENGTH_BINS), ("distance", DISTANCE_BINS)):
                if set(result[group]) != set(bins):
                    raise ValueError("Missing required analysis bins.")
                for metric in result[group].values():
                    _verify_metric(metric)
                    if metric["model_id"] != name:
                        raise ValueError("Model identity mismatch within analysis group.")
                if sum(m["total"] for m in result[group].values()) != overall["total"]:
                    raise ValueError("Analysis group counts do not reconcile.")
                expected_rows.extend(_flatten(model, split, group, key, metric, status)
                                     for key, metric in result[group].items())
            expected_rows.append(_flatten(model, split, "overall", "", overall, status))
    _verify_csv(table, expected_rows, ("model_id", "split", "group", "bin"))
    return ReportSource(report, receipt_sha, report_sha)


def load_human_fixture(root):
    root = Path(root)
    receipt, receipt_sha = _json(root / "receipt.json")
    if receipt.get("schema_version") != 1 or receipt.get("scope") != "fictional-fixture":
        raise ValueError("Only checksummed fictional human report receipts are accepted.")
    if set(receipt.get("files", {})) != {"human-report.json", "metrics.csv", "summary.md"}:
        raise ValueError("Unexpected human fixture aggregate artifact set.")
    report, report_sha = _json(root / "human-report.json")
    table, table_sha = _bytes(root / "metrics.csv")
    _, markdown_sha = _bytes(root / "summary.md")
    for key, sha in (("human-report.json", report_sha), ("metrics.csv", table_sha), ("summary.md", markdown_sha)):
        _receipt_hash(receipt["files"][key], sha)
    if report.get("schema_version") != 1 or report.get("scope") != "fictional-fixture":
        raise ValueError("Original human-study reports are not accepted.")
    if not HEX64.fullmatch(report.get("source_sha256", "")):
        raise ValueError("Missing fictional analysis source fingerprint.")
    groups = report["groups"]
    if not isinstance(groups, list) or not 1 <= len(groups) <= 64:
        raise ValueError("Expected bounded fictional groups.")
    expected = []
    seen = set()
    for group in groups:
        key = (group["paradigm"], group["condition"])
        if key in seen or any(not isinstance(value, str) or not re.fullmatch(r"fixture-[A-Za-z0-9._-]{1,60}", value)
                              for value in key):
            raise ValueError("Invalid fictional group identifiers.")
        seen.add(key)
        items, trials = _count(group["items"]), _count(group["trials"])
        _verify_metric(group["model_item_metrics"])
        human, rt = group["human"], group["rt"]
        human_excluded, human_missing, human_answered, human_correct = (
            _count(human[key]) for key in ("protocol_excluded", "missing_response", "answered", "correct"))
        if human_correct > human_answered:
            raise ValueError("Invalid human response denominator.")
        _ratio(human["answered_accuracy"], human_correct / human_answered if human_answered else None)
        eligible = trials - human_excluded
        _ratio(human["accuracy_including_missing_response"], human_correct / eligible if eligible > 0 else None)
        if any((group["model_item_metrics"]["total"] != items,
                human["trials"] != trials, rt["total_trials"] != trials,
                human_excluded + human_missing + human_answered != trials,
                sum(_count(value) for value in rt["reason_counts"].values()) != trials)):
            raise ValueError("Fictional group denominators mismatch.")
        if {row["outcome"] for row in group["associations"]} != {"human-binary-response", "rt-item-mean-ms"}:
            raise ValueError("Unexpected fictional association outcomes.")
        if len(group["associations"]) != 2:
            raise ValueError("Unexpected number of fictional associations.")
        for association in group["associations"]:
            if association["items"] > items or association["participants"] > group["participants"]:
                raise ValueError("Association denominator exceeds group.")
            effect = association["effect_r"]
            if effect is not None and (not _number(effect) or not -1 <= effect <= 1):
                raise ValueError("Invalid association effect.")
        expected.append(_row(group))
    if any((sum(g["items"] for g in groups) != report["counts"]["items"],
            sum(g["trials"] for g in groups) != report["counts"]["trials"])):
        raise ValueError("Fictional report totals mismatch.")
    _verify_csv(table, expected, ("paradigm", "condition"))
    return ReportSource(report, receipt_sha, report_sha)


def load_learning_fixture(root):
    root = Path(root)
    run, run_sha = _json(root / "run.json")
    config, config_sha = _json(root / "config.json")
    if run.get("schema_version") != 1 or run.get("status") != "success" or config.get("data_scope") != "fixture":
        raise ValueError("Only completed fictional experiment manifests are accepted.")
    if config.get("model") not in {"logistic", "rnn", "gru", "bilstm", "lstm", "bert", "distilbert", "roberta"} or type(config.get("seed")) is not int:
        raise ValueError("Unexpected fixture experiment model or seed.")
    if run.get("config") != config or not HEX64.fullmatch(run.get("source_sha256", "")):
        raise ValueError("Experiment configuration/source receipt mismatch.")
    if not re.fullmatch(r"[a-f0-9]{32}", run.get("run_id", "")):
        raise ValueError("Invalid experiment run ID.")
    epochs = run["epochs"]
    if not isinstance(epochs, list) or not 1 <= len(epochs) <= 128:
        raise ValueError("Expected bounded recorded epoch history.")
    for index, epoch in enumerate(epochs, 1):
        name = f"epoch-{index:06d}"
        if epoch["epoch"] != index or epoch["checkpoint"] != name or epoch["kind"] != config["model"]:
            raise ValueError("Epoch ordering or model kind mismatch.")
        value = epoch["validation_accuracy"]
        if not _number(value) or not 0 <= value <= 1:
            raise ValueError("Invalid recorded validation accuracy.")
        manifest, sha = _json(root / "checkpoints" / name / "artifact-manifest.json")
        _receipt_hash(epoch["manifest_sha256"], sha)
        if manifest["labels"] != {"singular": 0, "plural": 1} or manifest["kind"] != config["model"]:
            raise ValueError("Epoch artifact metadata mismatch.")
    best_index = max(range(len(epochs)), key=lambda index: epochs[index]["validation_accuracy"])
    best, _ = _json(root / "checkpoints/best.json")
    last, _ = _json(root / "checkpoints/last.json")
    if best != epochs[best_index] or last != epochs[-1] or run["best_epoch"] != best["epoch"]:
        raise ValueError("Best/last checkpoint selection mismatch.")
    if run["metrics"]["validation"]["accuracy"] != best["validation_accuracy"]:
        raise ValueError("Selected validation score mismatch.")
    return ReportSource(run, config_sha, run_sha)
