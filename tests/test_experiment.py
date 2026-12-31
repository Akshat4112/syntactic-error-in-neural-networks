import json
from pathlib import Path

import numpy as np
import pytest

from syntaxbench.checkpoint import restore
from syntaxbench.cli import main
from syntaxbench.config import ExperimentConfig
from syntaxbench.experiment import run_experiment


@pytest.fixture
def fixture_splits(tmp_path):
    raw = tmp_path / "data/rnn_agr_simple"
    raw.mkdir(parents=True)
    (raw / "numpred.train").write_text("VBZ\tthe dog\nVBP\tthe dogs\nVBZ\ta cat\nVBP\ttwo cats\n")
    (raw / "numpred.val").write_text("VBP\tvalidation dogs\nVBZ\tvalidation cat\n")
    (raw / "numpred.test").write_text("VBZ\ttest dog\nVBP\ttest cats\n")
    return tmp_path


def test_config_overrides(tmp_path):
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({"schema_version": 1, "epochs": 2}))
    assert ExperimentConfig.load(profile, ["epochs=3"]).epochs == 3
    for overrides in (["epochs=0"], ["epochs=true"], ["model=\"unknown\""], ["unknown=1"],
                      ["seed=7", "seed=8"], ["schema_version=2"], ["device=cuda"]):
        with pytest.raises(ValueError):
            ExperimentConfig.load(profile, overrides)


def test_logistic_registry_and_corruption(fixture_splits):
    pytest.importorskip("sklearn")
    root = fixture_splits
    config = ExperimentConfig(model="logistic", epochs=1)
    run = run_experiment(root, config, root / "runs")
    record = json.loads((run / "run.json").read_text())
    assert record["status"] == "success"
    assert record["metrics"]["test"]["count"] == 2
    assert record["split_receipts"]["train"]["count"] == 4
    assert len(record["source_sha256"]) == 64
    model, receipt = restore(run / "checkpoints", "best", "logistic")
    last, _ = restore(run / "checkpoints", "last", "logistic")
    np.testing.assert_allclose(model.predict_proba(["dog"]), last.predict_proba(["dog"]))
    manifest = run / "checkpoints" / receipt["checkpoint"] / "artifact-manifest.json"
    manifest.write_text(manifest.read_text() + " ")
    with pytest.raises(ValueError, match="checksum"):
        restore(run / "checkpoints", "best", "logistic")


def test_registry_failure_and_official_gate(fixture_splits):
    root = fixture_splits
    config = ExperimentConfig(model="logistic", epochs=1)
    with pytest.raises(ValueError, match="authorization"):
        run_experiment(root, ExperimentConfig(data_scope="official-splits"), root / "runs")
    (root / "data/rnn_agr_simple/numpred.test").unlink()
    pytest.importorskip("sklearn")
    with pytest.raises(FileNotFoundError):
        run_experiment(root, config, root / "runs")
    run = next((root / "runs").iterdir())
    record = json.loads((run / "run.json").read_text())
    assert record["status"] == "failed"
    assert record["error_type"] == "FileNotFoundError" and "metrics" not in record


def test_cpu_cli_profile_and_seed_repeat(fixture_splits, capsys):
    pytest.importorskip("torch")
    root = fixture_splits
    profile = Path(__file__).resolve().parents[1] / "configs/fixture-rnn.json"
    runs, predictions = [], []
    for _ in range(2):
        main(["--project-root", str(root), "experiment", "--config", str(profile)])
        run = Path(capsys.readouterr().out.strip())
        runs.append(run)
        record = json.loads((run / "run.json").read_text())
        assert record["status"] == "success"
        assert len(record["epochs"]) == 2
        assert record["environment"]["device"] == "cpu"
        assert record["config"]["seed"] == 7
        restored, best = restore(run / "checkpoints", "best", "rnn")
        _, last = restore(run / "checkpoints", "last", "rnn")
        assert best["epoch"] in (1, 2) and last["epoch"] == 2
        assert best["validation_accuracy"] == max(row["validation_accuracy"] for row in record["epochs"])
        if record["epochs"][0]["validation_accuracy"] == record["epochs"][1]["validation_accuracy"]:
            assert best["epoch"] == 1
        predictions.append(restored.predict_proba(["the dog", "two cats"]))
    assert runs[0] != runs[1]
    np.testing.assert_allclose(predictions[0], predictions[1], atol=1e-6)


def test_fixture_scope_blocks_large_real_like_partitions(fixture_splits):
    from syntaxbench.experiment_data import read_partition

    raw = fixture_splits / "data/rnn_agr_simple/numpred.train"
    raw.write_text("VBZ\tthe dog\n" * 257)
    with pytest.raises(ValueError, match="Fixture partition"):
        read_partition(fixture_splits, "train", fixture_scope=True)


def test_streamed_heldout_and_bounded_predictions(fixture_splits):
    from syntaxbench.artifacts import digest
    from syntaxbench.experiment import score_batches, score_primary_stream
    from syntaxbench.experiment_data import PartitionStream

    class RecordingClassifier:
        def __init__(self):
            self.sizes = []

        def predict(self, batch):
            self.sizes.append(len(batch))
            return [0] * len(batch)

    model = RecordingClassifier()
    metrics, receipt = score_primary_stream(model, fixture_splits, "test", True, batch_size=1)
    assert metrics == {"count": 2, "accuracy": .5}
    assert receipt["sha256"] == digest(fixture_splits / "data/rnn_agr_simple/numpred.test")
    assert model.sizes == [1, 1]
    result = score_batches(model, ((i % 2, "invented text") for i in range(37)), batch_size=3)
    assert result == {"count": 37, "accuracy": 19 / 37}
    assert max(model.sizes) == 3
    stream = PartitionStream(fixture_splits, "test", True)
    iterator = iter(stream)
    next(iterator)
    assert stream.receipt is None
    list(iterator)
    assert stream.receipt == receipt
    with pytest.raises(ValueError, match="reused"):
        list(stream)
    with pytest.raises(ValueError, match="bounded"):
        score_batches(model, [(0, "invented")], batch_size=4097)
