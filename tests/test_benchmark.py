import csv
import json
from pathlib import Path

import pytest

from syntaxbench.artifacts import digest
from syntaxbench.benchmark import (CheckpointRequest, ModelSpec, _matching_training, run_fixture_comparison,
                                   run_official_comparison)
from syntaxbench.cli import main
from syntaxbench.prediction import Predictor


@pytest.fixture
def fictional_splits(tmp_path):
    raw = tmp_path / "data/rnn_agr_simple"
    raw.mkdir(parents=True)
    (raw / "numpred.train").write_text("VBZ\tthe dog\nVBP\tthe dogs\nVBZ\ta cat\nVBP\ttwo cats\n")
    (raw / "numpred.val").write_text("VBP\ttwo birds\nVBZ\ta bird\n")
    (raw / "numpred.test").write_text("VBZ\tthe pilot near the gates\nVBP\tthe pilots near the gate\n")
    (raw / "numpred.test.0").write_text("VBZ\tthe pilot near the gates\n")
    (raw / "numpred.test.1").write_text("VBP\tthe pilots near the gate\n")
    (raw / "numpred.test.2").write_text("")
    (raw / "numpred.test.5").write_text("VBZ\tthe pilot near the gates\nVBP\tthe pilots near the gate\n")
    return tmp_path


def _check_report(root, expected_models):
    payload = json.loads((root / "benchmark.json").read_text())
    receipt = json.loads((root / "receipt.json").read_text())
    assert payload["data_scope"] == "fictional-fixture"
    assert len(payload["benchmark_source_sha256"]) == 64
    assert {row["kind"] for row in payload["models"]} == expected_models
    assert receipt["benchmark_sha256"] == digest(root / "benchmark.json")
    assert receipt["metrics_sha256"] == digest(root / "metrics.csv")
    assert payload["split_receipts"]["test"]["count"] == 2
    assert payload["split_receipts"]["test.2"]["status"] == "empty"
    assert payload["split_receipts"]["test.3"]["status"] == "missing"
    assert "the pilot near the gates" not in (root / "benchmark.json").read_text()
    with (root / "metrics.csv").open(newline="") as stream:
        table = list(csv.DictReader(stream))
    for model in payload["models"]:
        for split, result in model["splits"].items():
            overall = result["overall"]
            selected = [row for row in table
                        if all((row["model_id"] == model["model_id"], row["split"] == split,
                                row["group"] == "overall"))]
            assert len(selected) == 1 and int(selected[0]["total"]) == overall["total"]
            assert selected[0]["split_status"] == result["status"]
            if overall["accuracy_wilson_95"] is None:
                assert selected[0]["accuracy_wilson_95_lower"] == ""
            else:
                assert float(selected[0]["accuracy_wilson_95_lower"]) == overall["accuracy_wilson_95"][0]
            assert sum(metric["total"] for metric in result["length"].values()) == overall["total"]
            assert sum(metric["total"] for metric in result["distance"].values()) == overall["total"]
            assert result["distance"]["unknown"]["total"] == overall["total"]
    return payload


def test_fixture_cli_and_receipts(fictional_splits, capsys):
    pytest.importorskip("sklearn")
    root = fictional_splits
    output = root / "runs/report"
    main(["--project-root", str(root), "benchmark-fixture", "--output", str(output)])
    assert Path(capsys.readouterr().out.strip()) == output
    report = _check_report(output, {"majority", "logistic"})
    majority = next(row for row in report["models"] if row["kind"] == "majority")
    assert majority["splits"]["test"]["overall"]["accuracy"] == .5
    assert majority["splits"]["test.0"]["overall"]["accuracy"] == 1
    assert majority["splits"]["test.1"]["overall"]["accuracy"] == 0


def test_real_frozen_fixture_comparison(fictional_splits):
    pytest.importorskip("torch")
    pytest.importorskip("tensorflow")
    pytest.importorskip("transformers")
    from syntaxbench.baselines import NearestNounBaseline
    from syntaxbench.checkpoint import restore
    from syntaxbench.config import ExperimentConfig
    from syntaxbench.dataset import dataset
    from syntaxbench.experiment import run_experiment
    from syntaxbench.lstm import load_lstm_classifier
    from syntaxbench.train import training_model
    from syntaxbench.transformer import load_encoder, train_encoder
    from tests.test_transformer_runtime import local_encoder

    root = fictional_splits
    run = run_experiment(root, ExperimentConfig(epochs=1, batch_size=2, embedding_dim=4,
                                                hidden_dim=5, max_length=8), root / "runs")
    rnn, pointer = restore(run / "checkpoints", "best", "rnn")
    dataset(root).preprocess_data()
    lstm_trainer = training_model(root)
    lstm_trainer.prepare_training()
    lstm_trainer.train_lstm(num_epochs=1)
    lstm = load_lstm_classifier(root / "models")
    source = root / "tiny-source"
    local_encoder(source, "bert")
    encoder_root = root / "models/tiny-bert"
    train_encoder(root, "bert", source, encoder_root, epochs=1, batch_size=2, max_length=8)
    bert = load_encoder(encoder_root, "bert")

    def synthetic_tagger(text):
        return [(token, "NNS" if token.endswith("s") else "NN")
                for token in text.split() if token in {"pilot", "pilots", "gate", "gates", "bird", "birds"}]

    nearest = NearestNounBaseline(synthetic_tagger, "fictional-lexicon-v1")
    specs = [ModelSpec("nearest-noun", None, Predictor(nearest, "nearest-fixture"),
                       {"fixture_method": "fictional-lexicon-v1"}),
             ModelSpec("rnn", 7, Predictor(rnn, "rnn-fixture"),
                       {"checkpoint_sha256": pointer["manifest_sha256"]}),
             ModelSpec("lstm", 7, Predictor(lstm, "lstm-fixture"),
                       {"checkpoint_sha256": digest(root / "models/artifact-manifest.json")}),
             ModelSpec("bert", 7, Predictor(bert, "bert-fixture"),
                       {"checkpoint_sha256": digest(encoder_root / "artifact-manifest.json")})]
    report = root / "runs/fixture-report"
    run_fixture_comparison(root, specs, report, batch_size=1)
    first = _check_report(report, {"majority", "nearest-noun", "rnn", "lstm", "bert"})
    # Re-evaluate the exact frozen RNN checkpoint with the same held-out fixture.
    restored, _ = restore(run / "checkpoints", "best", "rnn")
    second = root / "runs/recheck"
    run_fixture_comparison(root, [ModelSpec("rnn", 7, Predictor(restored, "rnn-fixture"),
                                            {"checkpoint_sha256": pointer["manifest_sha256"]})],
                           second, batch_size=1)
    second_payload = _check_report(second, {"majority", "rnn"})
    first_rnn = next(row for row in first["models"] if row["kind"] == "rnn")
    second_rnn = next(row for row in second_payload["models"] if row["kind"] == "rnn")
    assert first_rnn == second_rnn


def test_official_rights_provenance_and_seed_gate(fictional_splits, monkeypatch):
    root = fictional_splits
    from syntaxbench import fetch

    def unexpected(*args, **kwargs):
        raise AssertionError("Must not fetch/open archive with missing gates.")

    monkeypatch.setattr(fetch, "fetch_dataset", unexpected)
    args = {"tagger": lambda _: [], "tagger_id": "not-approved", "tagger_asset": root / "unknown"}
    with pytest.raises(ValueError, match="authorization"):
        run_official_comparison(root, [], [7], root / "forbidden", **args)
    with pytest.raises(ValueError, match="exactly one"):
        run_official_comparison(root, [CheckpointRequest("rnn", 7, root)], [7], root / "forbidden",
                                **args, confirm_authorized_data=True, confirm_authorized_models=True)
    train = {"count": 2, "sha256": "a" * 64}
    val = {"count": 2, "sha256": "b" * 64}
    with pytest.raises(ValueError, match="provenance"):
        _matching_training({"seed": 7}, 7, train, val, "splits")
    with pytest.raises(ValueError, match="partitions"):
        _matching_training({"seed": 7, "data_scope": "official-splits",
                            "splits": {"train": val, "validation": train}}, 7, train, val, "splits")
    assert not (root / "forbidden").exists()


def test_completed_cohort_receipts_resume_exact_fixture(fictional_splits):
    pytest.importorskip("sklearn")
    from syntaxbench.artifacts import load_classifier_bundle, save_classifier_bundle
    from syntaxbench.experiment_data import read_partition
    from syntaxbench.logistic import LogisticBaseline

    root = fictional_splits
    rows, _ = read_partition(root, "train", fixture_scope=True)
    bundle = root / "trusted-fixture"
    manifest = save_classifier_bundle(LogisticBaseline.fit(rows, seed=7), bundle, "logistic", {"data_scope": "fixture"})
    model = load_classifier_bundle(bundle, "logistic")
    provenance = {"training_scope": "fictional-fixture", "checkpoint_sha256": digest(manifest)}

    class TrackingPredictor(Predictor):
        def __init__(self, fail_at=None):
            super().__init__(model, "logistic-fixture")
            self.calls = 0
            self.fail_at = fail_at

        def predict(self, preambles):
            self.calls += 1
            if self.calls == self.fail_at:
                raise RuntimeError("Simulated interruption during a cohort")
            return super().predict(preambles)

    journal = root / "aggregate-journal"
    interrupted = TrackingPredictor(fail_at=2)
    with pytest.raises(RuntimeError, match="interruption"):
        run_fixture_comparison(root, [ModelSpec("logistic", 7, interrupted, provenance)], root / "interrupted",
                               resume_dir=journal)
    assert not (root / "interrupted").exists()
    # Majority all eight cohorts and logistic validation were committed, not the failed test cohort.
    assert len(list(journal.glob("*.json"))) == 10
    resumed = TrackingPredictor()
    run_fixture_comparison(root, [ModelSpec("logistic", 7, resumed, provenance)], root / "resumed", resume_dir=journal)
    fresh = TrackingPredictor()
    run_fixture_comparison(root, [ModelSpec("logistic", 7, fresh, provenance)], root / "fresh")
    assert resumed.calls + 1 == fresh.calls
    for name in ("benchmark.json", "metrics.csv", "receipt.json"):
        assert (root / "resumed" / name).read_bytes() == (root / "fresh" / name).read_bytes()
    with pytest.raises(ValueError, match="plan"):
        run_fixture_comparison(root, [ModelSpec("logistic", 7, fresh, provenance)], root / "different-batch",
                               resume_dir=journal, batch_size=64)
    with pytest.raises(ValueError, match="checkpoint"):
        run_fixture_comparison(root, [ModelSpec("logistic", 7, fresh, {"training_scope": "fictional-fixture"})],
                               root / "unbound", resume_dir=root / "unbound-journal")
    path = next(path for path in journal.glob("*.json") if path.name != "plan.json")
    envelope = json.loads(path.read_text())
    envelope["payload"]["result"]["overall"]["total"] += 1
    path.write_text(json.dumps(envelope))
    with pytest.raises(ValueError, match="checksum"):
        run_fixture_comparison(root, [ModelSpec("logistic", 7, fresh, provenance)], root / "tampered",
                               resume_dir=journal)
    (root / "data/rnn_agr_simple/numpred.test").write_text("VBZ\tinvented different test\n")
    with pytest.raises(ValueError, match="plan"):
        run_fixture_comparison(root, [ModelSpec("logistic", 7, fresh, provenance)], root / "changed-data",
                               resume_dir=journal)
