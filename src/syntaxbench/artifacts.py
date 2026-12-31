"""Checksummed, versioned manifests for trusted local model artifacts.

Hashes detect accidental corruption and mismatched files; they are not signatures.
Do not load bundles from untrusted sources (including native Keras archives).
"""
import hashlib
import json
from pathlib import Path

LABELS = {"singular": 0, "plural": 1}
MANIFEST = "artifact-manifest.json"


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def _artifact(root, name):
    if not isinstance(name, str) or name in {"", ".", "..", MANIFEST}:
        raise ValueError("Invalid artifact name.")
    if "/" in name or "\\" in name:
        raise ValueError("Artifact names must be direct filenames.")
    path = root / name
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"Missing or non-regular model artifact: {name}")
    return path


def write_manifest(root, kind, filenames, config, preprocessing):
    root = Path(root)
    names = tuple(filenames)
    if not names or len(set(names)) != len(names):
        raise ValueError("Expected distinct artifact filenames.")
    if not isinstance(kind, str) or not kind or not isinstance(config, dict):
        raise ValueError("Expected a kind and configuration mapping.")
    if not isinstance(preprocessing, dict):
        raise ValueError("Expected a preprocessing mapping.")
    manifest = {
        "schema_version": 1,
        "kind": kind,
        "labels": LABELS,
        "config": config,
        "preprocessing": preprocessing,
        "files": {name: digest(_artifact(root, name)) for name in sorted(names)},
    }
    encoded = json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
    target = root / MANIFEST
    if target.is_symlink():
        raise ValueError("Manifest must not be a symlink.")
    target.write_text(encoded, encoding="utf-8")
    return target


def validate_manifest(root, kind, filenames):
    root = Path(root)
    path = root / MANIFEST
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError("Missing artifact manifest; retrain or export a new bundle.")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("Artifact manifest must be an object.")
    labels = manifest.get("labels")
    if any((type(manifest.get("schema_version")) is not int,
            manifest.get("schema_version") != 1, manifest.get("kind") != kind)):
        raise ValueError("Unsupported manifest schema or model kind.")
    if not isinstance(labels, dict) or labels != LABELS or any(type(v) is not int for v in labels.values()):
        raise ValueError("Artifact label mapping mismatch.")
    if not isinstance(manifest.get("config"), dict) or not isinstance(manifest.get("preprocessing"), dict):
        raise ValueError("Missing artifact configuration or preprocessing.")
    files = manifest.get("files")
    if not isinstance(files, dict) or set(files) != set(filenames):
        raise ValueError("Artifact manifest file set mismatch.")
    for name, expected in files.items():
        if digest(_artifact(root, name)) != expected:
            raise ValueError(f"Artifact checksum mismatch: {name}")
    return manifest


def _classifier_types():
    from .logistic import LogisticBaseline
    from .rnn import BiLSTMClassifier, GRUClassifier, VanillaRNNClassifier

    return {"logistic": LogisticBaseline, "rnn": VanillaRNNClassifier,
            "gru": GRUClassifier, "bilstm": BiLSTMClassifier}


def _classifier_metadata(model, kind):
    if kind == "logistic":
        return {"features": len(model.vectorizer.vocabulary_)}, {"tokenizer": "lowercase-whitespace"}
    return {
        "embedding_dim": model.embedding_dim,
        "hidden_dim": model.hidden_dim,
        "max_length": model.max_length,
        "parameter_count": model.parameter_count,
    }, {"tokenizer": "lowercase-whitespace", "padding_id": 0, "oov_id": 1,
        "truncation": "keep-rightmost"}


def save_classifier_bundle(model, root, kind, training_config):
    """Export a new immutable-directory bundle without overwriting existing files."""
    if type(model) is not _classifier_types().get(kind) or not isinstance(training_config, dict):
        raise ValueError("Invalid classifier kind or training configuration.")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    model.save(root / "model.json")
    config, preprocessing = _classifier_metadata(model, kind)
    config["training"] = training_config
    return write_manifest(root, kind, ("model.json",), config, preprocessing)


def load_classifier_bundle(root, kind):
    classifier = _classifier_types().get(kind)
    if classifier is None:
        raise ValueError("Unknown classifier kind.")
    manifest = validate_manifest(root, kind, ("model.json",))
    model = classifier.load(Path(root) / "model.json")
    config, preprocessing = _classifier_metadata(model, kind)
    if any((manifest["preprocessing"] != preprocessing,
            {k: v for k, v in manifest["config"].items() if k != "training"} != config,
            not isinstance(manifest["config"].get("training"), dict))):
        raise ValueError("Artifact model configuration mismatch.")
    return model
