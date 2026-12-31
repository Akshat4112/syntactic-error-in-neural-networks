import json

import numpy as np
import pytest

from syntaxbench.artifacts import digest
from syntaxbench.baselines import NearestNounBaseline
from syntaxbench.cli import main
from syntaxbench.minimal_pairs import synthetic_agreement_cases
from syntaxbench.perturbations import evaluate_synthetic_perturbations
from syntaxbench.prediction import Predictor


def test_controlled_subject_and_distractor_flips():
    cases = synthetic_agreement_cases()
    gold = {case.row.preamble: case.row.label for case in cases}

    class Scripted:
        def predict_proba(self, texts):
            plural = np.array([.8 if gold[text] == 1 else .2 for text in texts])
            return np.column_stack((1 - plural, plural))

    predictor = Predictor(Scripted(), "scripted-fixture")
    report = evaluate_synthetic_perturbations(predictor)
    assert report == evaluate_synthetic_perturbations(predictor)
    assert report["cases"] == len(report["pairs"]) == 8
    subject = report["rules"]["subject-number-swap"]
    distractor = report["rules"]["distractor-number-swap"]
    assert subject["flips"] == distractor["same"] == 4
    assert subject["expected_behavior_rate"] == distractor["expected_behavior_rate"] == 1
    assert subject["both_correct"] == distractor["both_correct"] == 4
    assert subject["mean_original_target_probability_delta"] == pytest.approx(-.6)
    assert subject["mean_gold_probability_delta"] == pytest.approx(0)
    assert distractor["mean_original_target_probability_delta"] == pytest.approx(0)


def test_abstention_explicit_and_unavailable_probabilities():
    predictor = Predictor(NearestNounBaseline(lambda _: [], "fictional-tagger"), "abstain-fixture")
    report = evaluate_synthetic_perturbations(predictor)
    for rule in report["rules"].values():
        assert rule["pairs_with_abstention"] == rule["pairs"] == 4
        assert rule["expected_behavior_rate_answered"] is None
        assert rule["probability_pair_count"] == 0
        assert rule["mean_gold_probability_delta"] is None


def test_actual_logistic_perturbation_cli(tmp_path):
    pytest.importorskip("sklearn")
    output = tmp_path / "runs/report"
    main(["perturbation-fixture", "--output", str(output)])
    payload = json.loads((output / "perturbations.json").read_text())
    receipt = json.loads((output / "receipt.json").read_text())
    assert payload["scope"] == "fictional-fixture"
    assert len(payload["pairs"]) == 8
    assert receipt["perturbation_sha256"] == digest(output / "perturbations.json")
