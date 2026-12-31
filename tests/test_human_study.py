from dataclasses import replace
import math

import numpy as np
import pytest

from syntaxbench.cli import main
from syntaxbench.evaluation import evaluation
from syntaxbench.human_analysis import align_predictions, classify_rt, group_analysis
from syntaxbench.human_report import make_fictional_study
from syntaxbench.human_study import (FIXTURE_SCOPE, FIXTURE_SOURCE, ParadigmDesign, StudyDesign, StudyItem,
                                     StudyTrial, design_receipt, fixture_input_receipt, validate_study)
from syntaxbench.prediction import Predictor


def test_blocked_original_scope_and_legacy_evaluation(tmp_path, capsys):
    class Poison:
        def __iter__(self):
            raise AssertionError("Unauthorized records must not be inspected.")

        def __fspath__(self):
            raise AssertionError("Legacy evaluator must not inspect paths.")

    with pytest.raises(PermissionError, match="blocked"):
        validate_study(StudyDesign("actual-study", "unknown", ()), Poison(), Poison())
    with pytest.raises(PermissionError, match="blocked"):
        evaluation(Poison())
    with pytest.raises(SystemExit) as exc:
        main(["--project-root", str(tmp_path), "evaluate", "--model", "bert"])
    assert exc.value.code == 2 and "blocked" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


@pytest.fixture
def study_inputs():
    paradigm = "fixture-rsvp"
    condition = "fixture-matching"
    design = StudyDesign(FIXTURE_SCOPE, FIXTURE_SOURCE, (
        ParadigmDesign(paradigm, (condition,), "fixture-rt", "s", 100, 1000, True),))
    items = [StudyItem(paradigm, condition, "fixture-item-a", "the dog", 0),
             StudyItem(paradigm, condition, "fixture-item-b", "the dogs", 1)]
    trials = [
        StudyTrial(*items[0].key, "fixture-person-a", 1, 0, .1),
        StudyTrial(*items[0].key, "fixture-person-a", 2, 1, 1.0),
        StudyTrial(*items[0].key, "fixture-person-b", 1, 0, .8),
        StudyTrial(*items[1].key, "fixture-person-a", 1, None, .5),
        StudyTrial(*items[1].key, "fixture-person-b", 1, 1, .9, "fixture-protocol"),
    ]
    return design, items, trials


def test_duplicate_missing_condition_and_label_rejection(study_inputs):
    design, items, trials = study_inputs
    for bad_items, bad_trials, pattern in (
            (items + [items[0]], trials, "Duplicate item"),
            (items, trials + [trials[0]], "Duplicate repeated"),
            (items, [replace(trials[0], item_id="fixture-unknown")], "missing item"),
            (items, [replace(trials[0], response=True)], "canonical"),
            ([replace(items[0], target=True), items[1]], trials, "Grammatical target"),
            (items, [replace(trials[0], condition="fixture-unknown")], "missing item"),
            (items + [replace(items[0], item_id="fixture-other", target=1)], trials, "conflicting"),
            (items, [replace(trials[0], trial_index=0)], "positive"),
            (items, [replace(trials[0], exclusion="unknown")], "protocol")):
        with pytest.raises(ValueError, match=pattern):
            validate_study(design, bad_items, bad_trials)
    study = validate_study(design, items, trials)
    assert len(study.trials) == 5
    assert design_receipt(study) == design_receipt(validate_study(design, items, trials))
    changed = validate_study(design, items, [replace(trials[0], response=1), *trials[1:]])
    assert fixture_input_receipt(study) != fixture_input_receipt(changed)


def test_rt_units_exclusions_boundaries(study_inputs):
    _, items, trials = study_inputs
    policy = ParadigmDesign("fixture-rsvp", ("fixture-matching",), "fixture-rt", "s", 100, 1000, True)
    trial = trials[0]
    for value, expected in ((None, "missing"), (math.nan, "invalid"), (True, "invalid"),
                            (-.1, "invalid"), (.099, "out-of-range"), (1.001, "out-of-range"),
                            (.1, "included"), (1.0, "included")):
        reason, ms = classify_rt(replace(trial, rt_value=value), policy, items[0].target)
        assert reason == expected
        if expected == "included":
            assert ms == pytest.approx(value * 1000)
        else:
            assert ms is None
    assert classify_rt(replace(trial, response=1), policy, 0)[0] == "not-correct-response"
    assert classify_rt(replace(trial, exclusion="fixture-timeout"), policy, 0)[0] == "protocol-excluded"
    with pytest.raises(ValueError):
        replace(policy, rt_unit="unknown").validate()
    with pytest.raises(ValueError):
        replace(policy, min_ms=1001).validate()


def test_correctness_and_repeated_trial_alignment(study_inputs):
    design, items, trials = study_inputs
    study = validate_study(design, items, trials)

    class RecordingModel:
        def __init__(self):
            self.inputs = []

        def predict_proba(self, texts):
            self.inputs.extend(texts)
            # Deliberately wrong for item A, correct for B.
            return np.array([[.2, .8] for _ in texts])

    model = RecordingModel()
    aligned, receipt = align_predictions(study, Predictor(model, "fixture-model"), batch_size=1)
    assert model.inputs == ["the dog", "the dogs"]
    assert receipt == {"items": 2, "unique_model_inputs": 2, "model_predictions": 2, "trial_join_count": 5}
    assert [row.model_correct for row in aligned] == [False, True]
    assert [row.model_gold_probability for row in aligned] == pytest.approx([.2, .8])
    summary, _, responses, rt = group_analysis(study, aligned, items[0].paradigm, items[0].condition, "fixture-model")
    assert summary["model_item_metrics"]["accuracy"] == .5
    assert summary["human"]["correct"] == 2 and summary["human"]["answered"] == 3
    assert summary["human"]["protocol_excluded"] == 1 and summary["human"]["missing_response"] == 1
    assert summary["human"]["answered_accuracy"] == pytest.approx(2 / 3)
    # Equal-participant weighting: A has 1 correct / 2 responses, B 1 / 1.
    assert summary["human"]["equal_item_equal_participant_accuracy"] == .75
    assert summary["rt"]["reason_counts"]["included"] == 2
    assert summary["rt"]["median_ms"] == pytest.approx(450)
    assert len(responses[items[0].key]) == len(rt[items[0].key]) == 2
    with pytest.raises(ValueError, match="Missing"):
        group_analysis(study, aligned[:1], items[0].paradigm, items[0].condition, "fixture-model")


def test_fixture_deduplicates_across_paradigms():
    study, predictor = make_fictional_study()
    aligned, receipt = align_predictions(study, predictor)
    assert len(aligned) == 36
    assert receipt["unique_model_inputs"] == receipt["model_predictions"] == 12
    assert receipt["trial_join_count"] == 360
    assert len({row.item.key for row in aligned}) == 36
