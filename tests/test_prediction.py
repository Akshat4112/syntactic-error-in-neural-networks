import numpy as np
import pytest

from syntaxbench.baselines import MajorityBaseline, NearestNounBaseline
from syntaxbench.prediction import Predictor


def test_baseline_prediction_contract():
    majority = Predictor(MajorityBaseline(0), "majority")
    assert majority.predict(["the dog"])[0].label == 0
    assert majority.predict(["the dog"])[0].score is None
    pos = Predictor(NearestNounBaseline(lambda s: [("dogs", "NNS")] if s == "dogs" else [],
                                        "fixture-pos"), "nearest")
    assert [row.label for row in pos.predict(["dogs", "unknown"])] == [1, None]
    assert majority.predict([]) == []
    with pytest.raises(TypeError):
        majority.predict("dog")


@pytest.mark.parametrize("probs", [[[0.2, 0.8]], [[1, 1]], [[-0.1, 1.1]], [[np.nan, 0]], [[0.5]]])
def test_probability_contract(probs):
    class Model:
        def predict_proba(self, texts):
            return probs
    predictor = Predictor(Model(), "fixture")
    if probs == [[0.2, 0.8]]:
        row = predictor.predict(["the dogs"])[0]
        assert row.label == 1 and row.score == 0.8
        assert row.score_kind == "uncalibrated_probability"
    else:
        with pytest.raises(ValueError):
            predictor.predict(["dog"])


def test_real_supervised_contract():
    pytest.importorskip("sklearn")
    from syntaxbench.logistic import LogisticBaseline
    model = LogisticBaseline.fit([(0, "dog"), (1, "dogs")], seed=9)
    batch = ["dog", "dogs", "unknown"]
    result = Predictor(model, "logistic").predict(batch)
    assert [r.label for r in result] == model.predict(batch)
    np.testing.assert_allclose([r.score for r in result], model.predict_proba(batch).max(axis=1))
