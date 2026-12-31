import math

import pytest

from syntaxbench.baselines import MajorityBaseline
from syntaxbench.cohorts import (AgreementRow, SubjectAnnotation, distance_bin,
                                 evaluate_attractor_bins, evaluate_cohort, length_bin)
from syntaxbench.metrics import classification_metrics
from syntaxbench.prediction import Prediction, Predictor


def test_known_scores_abstention_and_calibration():
    predictions = [Prediction("test", 0, .8, "uncalibrated_probability"),
                   Prediction("test", None, None, "unavailable"),
                   Prediction("test", 0, .7, "uncalibrated_probability"),
                   Prediction("test", 1, .9, "uncalibrated_probability")]
    result = classification_metrics([0, 0, 1, 1], predictions, "test")
    assert result["total"] == 4 and result["answered"] == 3 and result["abstained"] == 1
    assert result["accuracy"] == .5 and result["answered_accuracy"] == pytest.approx(2 / 3)
    assert result["confusion"]["counts"] == [[1, 0, 1], [1, 1, 0]]
    assert result["macro_f1"] == pytest.approx(7 / 12)
    assert result["balanced_accuracy"] == .5
    assert result["per_class"]["0"]["support"] == result["per_class"]["1"]["support"] == 2
    assert result["calibration"]["count"] == 3
    assert result["calibration"]["ece"] == pytest.approx(1 / 3)
    assert result["calibration"]["binary_brier"] == pytest.approx(.18)
    lower, upper = result["accuracy_wilson_95"]
    assert lower < .5 < upper
    assert result["error_wilson_95"] == pytest.approx([1 - upper, 1 - lower])


def test_empty_single_class_and_all_abstentions():
    empty = classification_metrics([], [], "m")
    for key in ("accuracy", "coverage", "macro_f1", "balanced_accuracy", "accuracy_wilson_95"):
        assert empty[key] is None
    single = classification_metrics([0], [Prediction("m", 0, None, "unavailable")], "m")
    assert single["accuracy"] == 1 and single["macro_f1"] is None
    assert single["balanced_accuracy"] is None and single["calibration"]["ece"] is None
    all_abstain = classification_metrics([0, 1], [Prediction("m", None, None, "unavailable")] * 2, "m")
    assert all_abstain["accuracy"] == 0 and all_abstain["answered_accuracy"] is None
    assert all_abstain["macro_f1"] == 0 and all_abstain["balanced_accuracy"] == 0


@pytest.mark.parametrize("record", [
    Prediction("other", 0, .9, "uncalibrated_probability"),
    Prediction("m", True, .9, "uncalibrated_probability"),
    Prediction("m", 2, None, "unavailable"),
    Prediction("m", None, .8, "uncalibrated_probability"),
    Prediction("m", 0, .499, "uncalibrated_probability"),
    Prediction("m", 0, 1.01, "uncalibrated_probability"),
    Prediction("m", 0, math.nan, "uncalibrated_probability"),
    Prediction("m", 0, 0.9, "unavailable"),
    Prediction("m", 0, None, "custom-score"),
])
def test_bad_prediction_contract(record):
    with pytest.raises(ValueError):
        classification_metrics([0], [record], "m")


def test_reference_mismatch_and_types():
    with pytest.raises(ValueError):
        classification_metrics([0, 1], [Prediction("m", 0, None, "unavailable")], "m")
    with pytest.raises(ValueError):
        classification_metrics([True], [Prediction("m", 0, None, "unavailable")], "m")


@pytest.mark.parametrize("count,expected", [(1, "1-5"), (5, "1-5"), (6, "6-10"),
                                            (10, "6-10"), (11, "11-20"), (20, "11-20"), (21, "21+")])
def test_length_boundaries(count, expected):
    assert length_bin(" ".join(["word"] * count)) == expected


@pytest.mark.parametrize("index,expected", [(7, "1"), (6, "2-3"), (5, "2-3"),
                                            (4, "4-7"), (1, "4-7"), (0, "8+")])
def test_annotated_distance_boundaries(index, expected):
    text = "one two three four five six seven eight"
    assert distance_bin(text, SubjectAnnotation(index, 8, "fictional")) == expected
    assert distance_bin(text) == "unknown"


def test_invalid_annotations_and_cohort_reconciliation():
    model = Predictor(MajorityBaseline(0), "majority")
    first = AgreementRow(0, "the dog", SubjectAnnotation(1, 2, "fictional"))
    second = AgreementRow(1, "the dogs near the old cabin")
    report = evaluate_cohort(model, [first, second], batch_size=1)
    assert report["overall"]["total"] == 2
    assert report["length"]["1-5"]["total"] == report["length"]["6-10"]["total"] == 1
    assert report["distance"]["1"]["total"] == report["distance"]["unknown"]["total"] == 1
    assert report["annotation_sources"] == {"fictional": 1}
    with pytest.raises(ValueError, match="next-token"):
        distance_bin("the dog", SubjectAnnotation(1, 1, "fictional"))
    bins = {0: [first, first], 1: [second], 2: [], 5: [first, second]}
    cohorts = evaluate_attractor_bins(model, bins, batch_size=1)
    assert [cohorts[str(k)]["overall"]["total"] for k in range(6)] == [2, 1, 0, 0, 0, 2]
    assert cohorts["2"]["status"] == "empty" and cohorts["3"]["status"] == "missing"
    assert cohorts["2"]["overall"]["accuracy"] is None
    assert cohorts["1"]["overall"]["error_rate"] == 1
