"""Streaming metrics for canonical binary predictions, including abstentions."""
from itertools import zip_longest
from math import isfinite, sqrt
from numbers import Real

from .prediction import Prediction

ABSTENTION_POLICY = "abstentions-incorrect-for-strict-accuracy-and-class-recall"
CALIBRATION_POLICY = "answered-probability-rows-only; winning-probability calibration"


def _ratio(n, d):
    return n / d if d else None


def _label(value):
    if type(value) is not int or value not in (0, 1):
        raise ValueError("Expected canonical binary label (integer 0 or 1).")


def _wilson(successes, count):
    if count == 0:
        return None
    z = 1.959963984540054
    p = successes / count
    denominator = 1 + z * z / count
    center = (p + z * z / (2 * count)) / denominator
    half = z * sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denominator
    return [max(0.0, center - half), min(1.0, center + half)]


class MetricsAccumulator:
    """One model, one cohort, no raw text or predictions retained."""

    def __init__(self, model_id):
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("A model ID is required.")
        self.model_id = model_id
        self.confusion = [[0, 0, 0], [0, 0, 0]]
        self.calibration = [[0, 0, 0.0] for _ in range(10)]
        self.brier_sum = 0.0

    def update(self, label, prediction):
        _label(label)
        if not isinstance(prediction, Prediction) or prediction.model_id != self.model_id:
            raise ValueError("Expected one model's canonical Prediction records.")
        if prediction.label is not None:
            _label(prediction.label)
        if prediction.score_kind == "unavailable":
            if prediction.score is not None:
                raise ValueError("Unavailable scores must be null.")
        elif prediction.score_kind == "uncalibrated_probability":
            score = prediction.score
            if any((prediction.label is None, isinstance(score, bool), not isinstance(score, Real))):
                raise ValueError("Probability requires an answered binary prediction.")
            if not isfinite(score) or not 0.5 <= score <= 1:
                raise ValueError("Winning-class probability must be finite in [0.5, 1].")
            confidence_bin = min(9, int(score * 10))
            cell = self.calibration[confidence_bin]
            cell[0] += 1
            cell[1] += int(label == prediction.label)
            cell[2] += float(score)
            plural_probability = score if prediction.label == 1 else 1 - score
            self.brier_sum += float((plural_probability - label) ** 2)
        else:
            raise ValueError("Unsupported score kind.")
        column = 2 if prediction.label is None else prediction.label
        self.confusion[label][column] += 1

    def result(self):
        matrix = [row.copy() for row in self.confusion]
        support = [sum(row) for row in matrix]
        total = sum(support)
        abstained = matrix[0][2] + matrix[1][2]
        answered = total - abstained
        correct = matrix[0][0] + matrix[1][1]
        per_class = {}
        for label in (0, 1):
            tp = matrix[label][label]
            fp = matrix[1 - label][label]
            fn = support[label] - tp
            per_class[str(label)] = {
                "support": support[label], "predicted": tp + fp, "abstained": matrix[label][2],
                "precision": _ratio(tp, tp + fp), "recall": _ratio(tp, support[label]),
                "f1": _ratio(2 * tp, 2 * tp + fp + fn),
            }
        both_classes = all(support)
        interval = _wilson(correct, total)
        confidence_count = sum(cell[0] for cell in self.calibration)
        ece = 0.0
        bins = []
        for index, (count, hits, confidence_sum) in enumerate(self.calibration):
            accuracy = _ratio(hits, count)
            confidence = _ratio(confidence_sum, count)
            if count:
                ece += count * abs(accuracy - confidence)
            bins.append({
                "lower": index / 10, "upper": (index + 1) / 10,
                "upper_inclusive": index == 9, "count": count,
                "correct": hits, "accuracy": accuracy, "mean_confidence": confidence,
            })
        return {
            "model_id": self.model_id, "total": total, "correct": correct,
            "answered": answered, "abstained": abstained,
            "coverage": _ratio(answered, total),
            "accuracy": _ratio(correct, total),
            "answered_accuracy": _ratio(correct, answered),
            "error_rate": _ratio(total - correct, total),
            "macro_f1": sum(per_class[str(k)]["f1"] for k in (0, 1)) / 2 if both_classes else None,
            "balanced_accuracy": sum(per_class[str(k)]["recall"] for k in (0, 1)) / 2 if both_classes else None,
            "confusion": {"rows": [0, 1], "columns": [0, 1, "abstained"], "counts": matrix},
            "per_class": per_class, "abstention_policy": ABSTENTION_POLICY,
            "accuracy_wilson_95": interval,
            "error_wilson_95": [1 - interval[1], 1 - interval[0]] if interval is not None else None,
            "interval_assumption": "descriptive row-level Wilson; not duplicate/cluster-adjusted",
            "calibration": {
                "policy": CALIBRATION_POLICY, "count": confidence_count,
                "coverage": _ratio(confidence_count, total),
                "ece": _ratio(ece, confidence_count),
                "binary_brier": _ratio(self.brier_sum, confidence_count),
                "bins": bins,
            },
        }


def classification_metrics(labels, predictions, model_id):
    accumulator = MetricsAccumulator(model_id)
    sentinel = object()
    for label, prediction in zip_longest(labels, predictions, fillvalue=sentinel):
        if label is sentinel or prediction is sentinel:
            raise ValueError("Reference and prediction counts differ.")
        accumulator.update(label, prediction)
    return accumulator.result()
