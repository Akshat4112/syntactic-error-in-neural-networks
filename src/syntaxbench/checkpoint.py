"""Validation-selected, immutable local checkpoints and explicit receipts."""
import json
import math
from pathlib import Path
import re

from .artifacts import MANIFEST, digest, load_classifier_bundle, save_classifier_bundle


class CheckpointManager:
    """Keep immutable epoch bundles; best is selected solely on validation accuracy.

    Last and best receipts are overwritten only within the newly created run.
    Tied scores retain the earlier checkpoint. No optimizer state is restored:
    these are inference checkpoints, not resumable training states.
    """

    def __init__(self, root, kind, training_config):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=False)
        self.kind = kind
        self.training_config = training_config
        self.best = None
        self.last_epoch = 0

    def _pointer(self, name, payload):
        target = self.root / (name + ".json")
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(target)

    def save_epoch(self, model, epoch, validation_accuracy):
        if type(epoch) is not int or epoch != self.last_epoch + 1:
            raise ValueError("Checkpoints must be saved in strict epoch order.")
        if not math.isfinite(validation_accuracy) or not 0 <= validation_accuracy <= 1:
            raise ValueError("Invalid validation metric.")
        key = f"epoch-{epoch:06d}"
        if self.kind in {"lstm", "bert", "distilbert", "roberta"}:
            from .cross_family import save_family_bundle
            path = save_family_bundle(model, self.root / key, self.kind, self.training_config)
        else:
            path = save_classifier_bundle(model, self.root / key, self.kind, self.training_config)
        payload = {"schema_version": 1, "epoch": epoch, "checkpoint": key,
                   "kind": self.kind, "validation_accuracy": validation_accuracy,
                   "manifest_sha256": digest(path)}
        self._pointer("last", payload)
        if self.best is None or validation_accuracy > self.best["validation_accuracy"]:
            self._pointer("best", payload)
            self.best = payload
        self.last_epoch = epoch
        return payload


def restore(root, pointer, kind):
    if pointer not in {"best", "last"}:
        raise ValueError("Unknown checkpoint selector.")
    root = Path(root)
    receipt_path = root / (pointer + ".json")
    if receipt_path.is_symlink() or not receipt_path.is_file():
        raise FileNotFoundError("Missing or non-regular checkpoint receipt.")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if not isinstance(receipt, dict) or receipt.get("schema_version") != 1 or receipt.get("kind") != kind:
        raise ValueError("Incompatible checkpoint receipt.")
    key = receipt.get("checkpoint")
    if not isinstance(key, str) or not re.fullmatch(r"epoch-\d{6,}", key):
        raise ValueError("Invalid checkpoint directory.")
    epoch = receipt.get("epoch")
    if type(epoch) is not int or epoch <= 0 or key != f"epoch-{epoch:06d}":
        raise ValueError("Checkpoint epoch mismatch.")
    directory = root / key
    manifest = directory / MANIFEST
    if directory.is_symlink() or manifest.is_symlink() or digest(manifest) != receipt.get("manifest_sha256"):
        raise ValueError("Checkpoint manifest checksum mismatch.")
    if kind in {"lstm", "bert", "distilbert", "roberta"}:
        from .cross_family import load_family_bundle
        return load_family_bundle(directory, kind), receipt
    return load_classifier_bundle(directory, kind), receipt
