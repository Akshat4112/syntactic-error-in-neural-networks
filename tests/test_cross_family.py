"""Actual local fixture checkpoints, no network or original study inputs."""
import json
from pathlib import Path

import numpy as np
import pytest

from syntaxbench.benchmark import CheckpointRequest, _load_official_request, _load_tracked_request
from syntaxbench.checkpoint import restore
from syntaxbench.cli import main
from syntaxbench.config import ExperimentConfig
from syntaxbench.cross_family import source_tree_sha256
from syntaxbench.experiment import run_experiment
from syntaxbench.report_sources import load_learning_fixture


@pytest.fixture
def local_splits(tmp_path):
    raw = tmp_path / "data/rnn_agr_simple"
    raw.mkdir(parents=True)
    (raw / "numpred.train").write_text("VBZ\tthe dog\nVBP\tthe dogs\nVBZ\ta cat\nVBP\tsome cats\n")
    (raw / "numpred.val").write_text("VBP\ttwo birds\nVBZ\ta bird\n")
    (raw / "numpred.test").write_text("VBZ\tthe pilot\nVBP\tthe pilots\n")
    return tmp_path


def test_source_profile_and_consent(tmp_path, capsys):
    for kwargs in ({"model": "bert"}, {"model": "bert", "source_sha256": "bad"},
                   {"model": "lstm", "source_sha256": "a" * 64}, {"model": "lstm", "device": "cuda"}):
        with pytest.raises(ValueError):
            ExperimentConfig(**kwargs)
    source = tmp_path / "local-fixture-identity"
    source.mkdir()
    (source / "config.json").write_text("{}")
    (source / "model.safetensors").write_bytes(b"synthetic identity fixture, not model weights")
    with pytest.raises(ValueError, match="authorization"):
        source_tree_sha256(source)
    main(["encoder-source-hash", "--source", str(source), "--confirm-authorized-model"])
    identity = capsys.readouterr().out.strip()
    assert len(identity) == 64
    config = ExperimentConfig(model="bert", source_sha256=identity)
    assert config.snapshot()["source_sha256"] == identity
    (source / "model.safetensors").write_bytes(b"changed")
    assert source_tree_sha256(source, confirm_authorized_model=True) != identity
    (source / "unexpected.csv").write_bytes(b"fixture")
    with pytest.raises(ValueError, match="Unexpected"):
        source_tree_sha256(source, confirm_authorized_model=True)


@pytest.mark.parametrize("kind", ["lstm", "bert", "distilbert", "roberta"])
def test_tracked_actual_family_seed_selection_and_restore(local_splits, kind, monkeypatch, capsys):
    from syntaxbench import experiment

    root = local_splits
    source = None
    if kind == "lstm":
        pytest.importorskip("tensorflow")
        pytest.importorskip("gensim")
        identity = None
    else:
        pytest.importorskip("torch")
        pytest.importorskip("transformers")
        from tests.test_transformer_runtime import local_encoder
        source = root / "tiny-source"
        local_encoder(source, kind)
        identity = source_tree_sha256(source, confirm_authorized_model=True, fixture=True)
    config = ExperimentConfig(model=kind, source_sha256=identity, epochs=2, seed=7,
                              batch_size=2, max_length=8, embedding_dim=4, hidden_dim=5,
                              learning_rate=0.001)
    seen = []
    read = experiment.read_partition
    save = experiment.CheckpointManager.save_epoch

    def track_read(project_root, split, fixture_scope):
        seen.append("read:" + split)
        return read(project_root, split, fixture_scope)

    def track_save(manager, model, epoch, value):
        seen.append("save:" + str(epoch))
        return save(manager, model, epoch, value)

    monkeypatch.setattr(experiment, "read_partition", track_read)
    monkeypatch.setattr(experiment.CheckpointManager, "save_epoch", track_save)
    profile = root / "profile.json"
    profile.write_text(json.dumps(config.snapshot()))
    args = ["--project-root", str(root), "experiment", "--config", str(profile)]
    if source is not None:
        args += ["--encoder-source", str(source), "--confirm-authorized-model"]
    main(args)
    output = capsys.readouterr().out.strip().splitlines()[-1]
    first = Path(output)
    assert seen == ["read:train", "read:validation", "save:1", "save:2", "read:test"]
    second = run_experiment(root, config, root / "runs", encoder_source=source,
                            confirm_authorized_model=source is not None)
    assert seen == ["read:train", "read:validation", "save:1", "save:2", "read:test"] * 2
    predictions = []
    for run in (first, second):
        record = json.loads((run / "run.json").read_text())
        assert record["status"] == "success" and record["metrics"]["test"]["count"] == 2
        assert record["environment"]["seed"] == 7 and record["config"]["source_sha256"] == identity
        assert record["elapsed_seconds"] > 0
        assert record["best_epoch"] in (1, 2)
        assert load_learning_fixture(run).payload["run_id"] == run.name
        model, best = restore(run / "checkpoints", "best", kind)
        _, last = restore(run / "checkpoints", "last", kind)
        assert last["epoch"] == 2
        assert best == max(record["epochs"], key=lambda entry: entry["validation_accuracy"])
        manifest = json.loads((run / "checkpoints" / best["checkpoint"] / "artifact-manifest.json").read_text())
        assert manifest["labels"] == {"singular": 0, "plural": 1}
        assert manifest["config"]["training"]["split_receipts"] == {
            key: record["split_receipts"][key] for key in ("train", "validation")}
        probes = ["the dog", "two cats"]
        prediction = model.predict_proba(probes)
        np.testing.assert_allclose(prediction.sum(axis=1), 1, atol=1e-6)
        predictions.append(prediction)
        request = CheckpointRequest(kind, 7, run)
        tracked = _load_tracked_request(request, record["split_receipts"]["train"],
                                        record["split_receipts"]["validation"], expected_scope="fixture")
        np.testing.assert_allclose(tracked.predictor.model.predict_proba(probes), prediction, atol=1e-6)
        with pytest.raises(ValueError, match="scope"):
            _load_official_request(request, record["split_receipts"]["train"], record["split_receipts"]["validation"])
    np.testing.assert_allclose(predictions[0], predictions[1], atol=1e-6, rtol=1e-6)
    selected = json.loads((first / "checkpoints/best.json").read_text())
    manifest_path = first / "checkpoints" / selected["checkpoint"] / "artifact-manifest.json"
    manifest_path.write_text(manifest_path.read_text() + " ")
    with pytest.raises(ValueError, match="checksum"):
        restore(first / "checkpoints", "best", kind)
    print(f"{kind}: actual tracked CPU repeat, validation-selected best/last, test once, verified restore.")


def test_failed_encoder_receipt_and_official_gate(local_splits):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from tests.test_transformer_runtime import local_encoder

    source = local_splits / "tiny"
    local_encoder(source, "bert")
    bad = ExperimentConfig(model="bert", source_sha256="0" * 64, epochs=1, max_length=8)
    with pytest.raises(ValueError, match="authorized"):
        run_experiment(local_splits, bad, local_splits / "runs", encoder_source=source)
    with pytest.raises(ValueError, match="hash mismatch"):
        run_experiment(local_splits, bad, local_splits / "runs", encoder_source=source, confirm_authorized_model=True)
    run = next((local_splits / "runs").iterdir())
    record = json.loads((run / "run.json").read_text())
    assert record["status"] == "failed" and record["error_type"] == "ValueError"
    assert "test" not in record["split_receipts"] and "metrics" not in record
    official = ExperimentConfig(model="bert", source_sha256="0" * 64, data_scope="official-splits")
    with pytest.raises(ValueError, match="data-use"):
        run_experiment(local_splits, official, local_splits / "runs", encoder_source=source,
                       confirm_authorized_model=True)
