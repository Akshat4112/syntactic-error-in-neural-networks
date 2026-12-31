"""Real CPU fixture tests for recurrent variants and verified persistence."""
import json

import numpy as np
import pytest

from syntaxbench.artifacts import MANIFEST, load_classifier_bundle, save_classifier_bundle
from syntaxbench.logistic import LogisticBaseline
from syntaxbench.rnn import BiLSTMClassifier, GRUClassifier, VanillaRNNClassifier

TRAIN = [(0, "a cat"), (1, "two cats"), (0, "the dog"), (1, "the dogs")]
EVAL = ["a cat", "the dogs", "an unknown word"]


@pytest.mark.parametrize("kind,cls", [("rnn", VanillaRNNClassifier), ("gru", GRUClassifier),
                                      ("bilstm", BiLSTMClassifier)])
def test_recurrent_bundle_roundtrip(tmp_path, kind, cls):
    pytest.importorskip("torch")
    config = {"seed": 7, "epochs": 2, "batch_size": 2, "embedding_dim": 4,
              "hidden_dim": 5, "max_length": 8}
    fitted = cls.fit(TRAIN, **config)
    repeat = cls.fit(TRAIN, **config)
    before = fitted.predict_proba(EVAL)
    assert before.shape == (3, 2)
    np.testing.assert_allclose(before.sum(axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(repeat.predict_proba(EVAL), before, atol=1e-6)
    np.testing.assert_allclose(fitted.predict_proba(EVAL[:1]), before[:1], atol=1e-6)
    vocab_size = len(fitted.vocabulary) + 2
    # Match dimensions, report actual parameter counts rather than equating capacity.
    gates, directions = {"rnn": (1, 1), "gru": (3, 1), "bilstm": (4, 2)}[kind]
    expected = vocab_size * 4 + directions * gates * (5 * 4 + 5 * 5 + 2 * 5) + 2 * directions * 5 + 2
    assert fitted.parameter_count == expected
    root = tmp_path / kind
    path = save_classifier_bundle(fitted, root, kind, config)
    manifest = json.loads(path.read_text())
    assert manifest["labels"] == {"singular": 0, "plural": 1}
    assert manifest["config"]["parameter_count"] == expected
    restored = load_classifier_bundle(root, kind)
    np.testing.assert_allclose(restored.predict_proba(EVAL), before, atol=1e-6)
    from syntaxbench.prediction import Predictor
    assert [row.label for row in Predictor(restored, kind).predict(EVAL)] == restored.predict(EVAL)
    assert restored.predict([]) == []
    with pytest.raises(ValueError, match="kind"):
        load_classifier_bundle(root, "logistic")
    with pytest.raises(FileExistsError):
        save_classifier_bundle(fitted, root, kind, config)


@pytest.fixture
def logistic_bundle(tmp_path):
    pytest.importorskip("sklearn")
    root = tmp_path / "logistic"
    model = LogisticBaseline.fit(TRAIN, seed=7)
    save_classifier_bundle(model, root, "logistic", {"seed": 7})
    return root, model


def test_logistic_bundle_roundtrip(logistic_bundle):
    root, model = logistic_bundle
    np.testing.assert_allclose(load_classifier_bundle(root, "logistic").predict_proba(EVAL),
                               model.predict_proba(EVAL))


@pytest.mark.parametrize("fault", ["bytes", "missing", "labels", "label_bool", "config", "preprocessing",
                                   "missing_manifest", "extra_file", "symlink"])
def test_bad_bundles_fail_closed(logistic_bundle, fault):
    root, _ = logistic_bundle
    manifest_path = root / MANIFEST
    model_path = root / "model.json"
    manifest = json.loads(manifest_path.read_text())
    if fault == "bytes":
        model_path.write_text(model_path.read_text() + " ")
    elif fault == "missing":
        model_path.unlink()
    elif fault == "missing_manifest":
        manifest_path.unlink()
    elif fault == "symlink":
        real_path = root / "elsewhere.json"
        model_path.rename(real_path)
        model_path.symlink_to(real_path)
    else:
        if fault == "labels":
            manifest["labels"] = {"singular": 1, "plural": 0}
        elif fault == "label_bool":
            manifest["labels"]["plural"] = True
        elif fault == "config":
            manifest["config"]["features"] += 1
        elif fault == "preprocessing":
            manifest["preprocessing"] = {}
        else:
            manifest["files"]["../../outside"] = "0" * 64
        manifest_path.write_text(json.dumps(manifest))
    with pytest.raises((ValueError, FileNotFoundError)):
        load_classifier_bundle(root, "logistic")
