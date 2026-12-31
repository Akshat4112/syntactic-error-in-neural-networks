"""Local offline supervised experiment registry and checkpoint-controlled runner."""
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import re
import sys
import time
import uuid

import numpy as np

from .artifacts import digest
from .checkpoint import CheckpointManager, restore
from .config import ExperimentConfig
from .logistic import LogisticBaseline
from .rnn import BiLSTMClassifier, GRUClassifier, VanillaRNNClassifier
from .validation import SPLITS, parse_record


@contextmanager
def seeded_cpu_or_cuda(seed, use_torch, device):
    python_state, numpy_state = random.getstate(), np.random.get_state()
    random.seed(seed)
    np.random.seed(seed)
    previous = None
    try:
        if use_torch:
            import torch

            if device == "cuda":
                if not torch.cuda.is_available():
                    raise ValueError("CUDA profile requires an available CUDA-enabled Torch runtime.")
                if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in {":4096:8", ":16:8"}:
                    raise ValueError("Set CUBLAS_WORKSPACE_CONFIG before starting deterministic CUDA training.")
            previous = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
            torch.use_deterministic_algorithms(True)
        yield
    finally:
        if previous is not None:
            torch.use_deterministic_algorithms(previous[0], warn_only=previous[1])
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def _environment(config):
    versions = {}
    for package in ("numpy", "pandas", "torch", "scikit-learn"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    result = {"python": sys.version.split()[0], "platform": platform.platform(),
              "machine": platform.machine(), "packages": versions, "device": config.device,
              "determinism": "seeded Python/NumPy, seeded Torch initialization/batches, deterministic Torch kernels"}
    if config.device == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise ValueError("CUDA unavailable.")
        result["gpu"] = torch.cuda.get_device_name(torch.cuda.current_device())
        result["cuda"] = torch.version.cuda
    return result


def _source_fingerprint():
    root = Path(__file__).parent
    files = {path.name: digest(path) for path in sorted(root.glob("*.py"))}
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def _write(path, payload):
    target = Path(path)
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(target)


def _partition(project_root, split):
    path = Path(project_root) / "data/rnn_agr_simple" / SPLITS[split]
    checksum = hashlib.sha256()
    records = []
    with path.open("rb") as stream:
        for raw in stream:
            checksum.update(raw)
            records.append(parse_record(raw.decode("utf-8")))
    if not records:
        raise ValueError(f"Empty split: {split}")
    return records, {"count": len(records), "sha256": checksum.hexdigest()}


def _accuracy(model, records):
    labels, preambles = zip(*records)
    prediction = model.predict(preambles)
    if len(prediction) != len(labels):
        raise ValueError("Prediction count differs from split size.")
    return float(np.mean(np.asarray(prediction) == np.asarray(labels)))


def run_experiment(project_root, config, runs_root, *, declared_commit=None, confirm_authorized_data=False):
    """Train one model, select best validation epoch, evaluate test once.

    The default fixture scope is not a real benchmark. This runner supports
    the supervised JSON models; encoder training keeps its separate receipt.
    """
    if not isinstance(config, ExperimentConfig):
        raise TypeError("Expected a validated ExperimentConfig.")
    if declared_commit is not None and not re.fullmatch(r"[a-f0-9]{40}", declared_commit):
        raise ValueError("Declared commit must be a full Git SHA.")
    if config.data_scope == "official-splits" and not confirm_authorized_data:
        raise ValueError("Explicit data-use authorization is required.")
    run_id = uuid.uuid4().hex
    root = Path(runs_root) / run_id
    root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = {"schema_version": 1, "run_id": run_id, "status": "running",
              "declared_git_commit": declared_commit, "source_sha256": _source_fingerprint(),
              "config": config.snapshot(), "split_receipts": {}, "epochs": []}
    _write(root / "config.json", config.snapshot())
    _write(root / "run.json", report)
    try:
        report["environment"] = _environment(config)
        if config.data_scope == "official-splits":
            from .fetch import fetch_dataset
            fetch_dataset(project_root, offline=True)
        for split in ("train", "validation"):
            records, receipt = _partition(project_root, split)
            report["split_receipts"][split] = receipt
            if split == "train":
                train = records
            else:
                validation = records
        manager = CheckpointManager(root / "checkpoints", config.model, config.snapshot())

        def finish_epoch(model, epoch):
            score = _accuracy(model, validation)
            entry = manager.save_epoch(model, epoch, score)
            report["epochs"].append(entry)
            _write(root / "run.json", report)

        with seeded_cpu_or_cuda(config.seed, config.model != "logistic", config.device):
            if config.model == "logistic":
                model = LogisticBaseline.fit(train, seed=config.seed)
                finish_epoch(model, 1)
            else:
                cls = {"rnn": VanillaRNNClassifier, "gru": GRUClassifier, "bilstm": BiLSTMClassifier}[config.model]
                cls.fit(train, seed=config.seed, epochs=config.epochs,
                        batch_size=config.batch_size, learning_rate=config.learning_rate,
                        embedding_dim=config.embedding_dim, hidden_dim=config.hidden_dim,
                        max_length=config.max_length, device=config.device, epoch_callback=finish_epoch)
        best, receipt = restore(root / "checkpoints", "best", config.model)
        test, test_receipt = _partition(project_root, "test")
        report["split_receipts"]["test"] = test_receipt
        report["metrics"] = {"validation": {"count": len(validation), "accuracy": receipt["validation_accuracy"]},
                             "test": {"count": len(test), "accuracy": _accuracy(best, test)}}
        report["best_epoch"] = receipt["epoch"]
        report["artifacts"] = {"best": "checkpoints/best.json", "last": "checkpoints/last.json",
                               "config": "config.json", "artifact_format": "checksummed-json"}
        report["status"] = "success"
    except Exception as exc:
        # Store only the exception class to avoid exposing record text or secrets.
        report["status"] = "failed"
        report["error_type"] = type(exc).__name__
        raise
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        _write(root / "run.json", report)
    return root
