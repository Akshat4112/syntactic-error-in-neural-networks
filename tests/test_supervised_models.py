"""Train actual CPU baseline models and exercise persisted inference."""
import json

import numpy as np
import pytest

from syntaxbench.logistic import LogisticBaseline
from syntaxbench.rnn import VanillaRNNClassifier
from syntaxbench.supervised import training_examples


TRAIN = [(0, "the dog"), (1, "the dogs"), (0, "a cat"), (1, "some cats")]
HELD_OUT = ["the dog", "some cats", "unseen dog", "unknown"]


@pytest.fixture(params=["logistic", "rnn"])
def classifier(request):
    if request.param == "logistic":
        pytest.importorskip("sklearn")
        return LogisticBaseline.fit(TRAIN, seed=7)
    pytest.importorskip("torch")
    return VanillaRNNClassifier.fit(
        TRAIN, seed=7, epochs=2, batch_size=2, embedding_dim=4, hidden_dim=5
    )


def test_cpu_fit_predict_and_reload(classifier, tmp_path):
    vocab = (classifier.vectorizer.vocabulary_ if isinstance(classifier, LogisticBaseline)
             else classifier.vocabulary)
    assert set(vocab) == {"the", "dog", "dogs", "a", "cat", "some", "cats"}
    before = classifier.predict_proba(HELD_OUT)
    assert before.shape == (4, 2)
    assert np.isfinite(before).all()
    np.testing.assert_allclose(before.sum(axis=1), 1.0, atol=1e-6)
    assert classifier.predict(HELD_OUT) == before.argmax(axis=1).tolist()
    assert set(classifier.predict(HELD_OUT)) <= {0, 1}
    assert classifier.predict([]) == []
    path = tmp_path / "model.json"
    classifier.save(path)
    restored = type(classifier).load(path)
    np.testing.assert_allclose(restored.predict_proba(HELD_OUT), before, atol=1e-6)
    with pytest.raises(ValueError):
        restored.predict([" "])
    with pytest.raises(TypeError):
        restored.predict("the dog")


def test_checkpoint_rejects_bad_format(classifier, tmp_path):
    path = tmp_path / "model.json"
    classifier.save(path)
    payload = json.loads(path.read_text())
    payload["format"] = "unsupported"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="format"):
        type(classifier).load(path)


def test_rnn_padding_and_unknown_tokens():
    torch = pytest.importorskip("torch")
    model = VanillaRNNClassifier.fit(
        TRAIN, seed=7, epochs=1, embedding_dim=4, hidden_dim=5, max_length=3
    )
    assert model._encode("unknown") == [1]
    assert model._encode("unknown the dog cats") == [
        model.vocabulary["the"], model.vocabulary["dog"], model.vocabulary["cats"]
    ]
    assert next(model.model.parameters()).device == torch.device("cpu")
    np.testing.assert_allclose(
        model.predict_proba(["the dog"])[0],
        model.predict_proba(["the dog", "a cat dogs"])[0],
        atol=1e-6,
    )


@pytest.mark.parametrize("records", [[], [(0, "dog")], [(2, "dog")],
                                     [(True, "dog")], [(0, "")]])
def test_invalid_training_examples(records):
    with pytest.raises(ValueError):
        training_examples(records)
