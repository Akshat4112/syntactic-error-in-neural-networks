"""Controlled agreement benchmark reports with scoped data and model provenance."""
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import tarfile

from .artifacts import MANIFEST, digest, validate_manifest
from .baselines import MajorityBaseline, NearestNounBaseline
from .benchmark_resume import CohortJournal, runtime_metadata
from .cohorts import DISTANCE_BINS, LENGTH_BINS, evaluate_cohort
from .experiment import _source_fingerprint
from .experiment_data import FIXTURE_MAX_BYTES, FIXTURE_MAX_ROWS, read_partition
from .prediction import Predictor
from .validation import SPLITS, parse_record

REQUIRED_SEEDED_FAMILIES = {"rnn", "lstm", "bert"}
BENCHMARK_SPLITS = ("validation", "test", *(f"test.{k}" for k in range(6)))
SHA256 = re.compile(r"[a-f0-9]{64}")


@dataclass(frozen=True)
class ModelSpec:
    kind: str
    seed: int | None
    predictor: Predictor
    provenance: dict


class CohortStream:
    """Single-use record stream with a receipt bound to consumed bytes."""
    def __init__(self, project_root, split, fixture_scope):
        if split not in BENCHMARK_SPLITS:
            raise ValueError("Unsupported benchmark split.")
        self.path = Path(project_root) / "data/rnn_agr_simple" / SPLITS[split]
        self.fixture_scope = fixture_scope
        self.receipt = None
        self.started = False

    def __iter__(self):
        if self.started:
            raise ValueError("Benchmark streams cannot be reused.")
        self.started = True
        if self.path.is_symlink() or not self.path.is_file():
            raise FileNotFoundError("Required benchmark partition missing or nonregular.")
        if self.fixture_scope and self.path.stat().st_size > FIXTURE_MAX_BYTES:
            raise ValueError("Fixture partition exceeds byte bound.")
        checksum = hashlib.sha256()
        count = size = 0
        with self.path.open("rb") as stream:
            for raw in stream:
                size += len(raw)
                if self.fixture_scope and (count >= FIXTURE_MAX_ROWS or size > FIXTURE_MAX_BYTES):
                    raise ValueError("Fixture partition exceeds row/byte bound.")
                checksum.update(raw)
                count += 1
                yield parse_record(raw.decode("utf-8"))
        self.receipt = {"count": count, "sha256": checksum.hexdigest()}


def _seed(seed):
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Expected unsigned 32-bit experiment seed.")


def _assert_model_spec(spec):
    if not isinstance(spec, ModelSpec) or not isinstance(spec.predictor, Predictor):
        raise ValueError("Expected canonical benchmark model specs.")
    if not isinstance(spec.kind, str) or not re.fullmatch(r"[a-z0-9_-]+", spec.kind):
        raise ValueError("Expected safe model family identifier.")
    if not re.fullmatch(r"[A-Za-z0-9_./-]+", spec.predictor.model_id):
        raise ValueError("Expected safe model identifier for CSV export.")
    if spec.seed is not None:
        _seed(spec.seed)
    if not isinstance(spec.provenance, dict):
        raise ValueError("Expected model provenance.")


def _safe_provenance(spec):
    """Output only approved metadata fields, never caller paths or unbounded blobs."""
    allowed = {"checkpoint_sha256", "run_sha256", "tagger_asset_sha256", "tagger_id",
               "training_scope", "source_revision", "fixture_method"}
    if set(spec.provenance) - allowed:
        raise ValueError("Unsupported benchmark provenance key.")
    for key, value in spec.provenance.items():
        if not isinstance(value, str) or not value or len(value) > 160:
            raise ValueError("Invalid benchmark provenance value.")
        if key.endswith("_sha256") and not SHA256.fullmatch(value):
            raise ValueError("Invalid benchmark provenance digest.")
    return spec.provenance.copy()


def _flatten(model, split, group, name, metrics, status):
    matrix = metrics["confusion"]["counts"]
    accuracy_interval = metrics["accuracy_wilson_95"] or (None, None)
    error_interval = metrics["error_wilson_95"] or (None, None)
    return {
        "model_id": model["model_id"], "kind": model["kind"], "seed": model["seed"],
        "split": split, "split_status": status, "group": group, "bin": name,
        **{key: metrics[key] for key in ("total", "answered", "abstained", "correct", "accuracy",
                                         "answered_accuracy", "coverage", "error_rate", "macro_f1",
                                         "balanced_accuracy")},
        "true_0_pred_0": matrix[0][0], "true_0_pred_1": matrix[0][1], "true_0_abstained": matrix[0][2],
        "true_1_pred_0": matrix[1][0], "true_1_pred_1": matrix[1][1], "true_1_abstained": matrix[1][2],
        "accuracy_wilson_95_lower": accuracy_interval[0], "accuracy_wilson_95_upper": accuracy_interval[1],
        "error_wilson_95_lower": error_interval[0], "error_wilson_95_upper": error_interval[1],
        "calibration_count": metrics["calibration"]["count"],
        "ece": metrics["calibration"]["ece"], "binary_brier": metrics["calibration"]["binary_brier"],
    }


def _write_report(root, payload):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    report = root / "benchmark.json"
    report.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    rows = []
    for model in payload["models"]:
        for split, result in model["splits"].items():
            rows.append(_flatten(model, split, "overall", "", result["overall"], result["status"]))
            for group, bins in (("length", LENGTH_BINS), ("distance", DISTANCE_BINS)):
                rows.extend(_flatten(model, split, group, key, result[group][key], result["status"])
                            for key in bins)
    table = root / "metrics.csv"
    with table.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    receipt = {"schema_version": 1, "data_scope": payload["data_scope"],
               "benchmark_sha256": digest(report), "metrics_sha256": digest(table)}
    (root / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return root


def _split_hash(project_root, split, fixture):
    path = CohortStream(project_root, split, fixture).path
    if fixture and split.startswith("test.") and not path.exists() and not path.is_symlink():
        return None
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError("Required journal source partition missing or nonregular.")
    if fixture and path.stat().st_size > FIXTURE_MAX_BYTES:
        raise ValueError("Fixture partition exceeds byte bound.")
    return digest(path)


def _journal(project_root, specs, output_dir, resume_dir, scope, train_receipt, batch_size, expected_hashes, source):
    output, journal_root = Path(output_dir).resolve(), Path(resume_dir).resolve()
    if any((output == journal_root, output in journal_root.parents, journal_root in output.parents)):
        raise ValueError("Journal directory and final output must be separate.")
    dataset_root = (Path(project_root) / "data").resolve()
    if journal_root == dataset_root or dataset_root in journal_root.parents:
        raise ValueError("Keep journal receipts outside the dataset directory.")
    models = []
    for spec in specs:
        provenance = _safe_provenance(spec)
        if spec.kind == "nearest-noun":
            if not provenance.get("tagger_asset_sha256") or not provenance.get("tagger_id"):
                raise ValueError("Resumable tagger requires bound identity and asset digest.")
        elif not (spec.kind == "majority" and spec.predictor.model_id == "majority"):
            if not provenance.get("checkpoint_sha256"):
                raise ValueError("Resumable model requires exact checkpoint digest.")
        models.append({"kind": spec.kind, "seed": spec.seed, "model_id": spec.predictor.model_id,
                       "provenance": provenance})
    hashes = (dict(expected_hashes) if expected_hashes is not None else
              {split: _split_hash(project_root, split, scope == "fictional-fixture") for split in BENCHMARK_SPLITS})
    plan = {"schema_version": 1, "data_scope": scope, "source_sha256": source, "runtime": runtime_metadata(),
            "batch_size": batch_size, "training_receipt": train_receipt, "split_hashes": hashes, "models": models}
    return CohortJournal(resume_dir, plan), hashes


def _run(project_root, specs, output_dir, data_scope, train_receipt, *, batch_size=128,
         expected_validation_receipt=None, expected_hashes=None, resume_dir=None):
    if Path(output_dir).exists() or Path(output_dir).is_symlink():
        raise ValueError("Final benchmark output must be new.")
    if type(batch_size) is not int or not 1 <= batch_size <= 4096:
        raise ValueError("Expected bounded positive inference batch size.")
    if not specs:
        raise ValueError("At least one comparison model is required.")
    identifiers = set()
    for spec in specs:
        _assert_model_spec(spec)
        _safe_provenance(spec)
        if spec.predictor.model_id in identifiers:
            raise ValueError("Duplicate comparison model ID.")
        identifiers.add(spec.predictor.model_id)
    fixture = data_scope == "fictional-fixture"
    source = _source_fingerprint()
    journal, journal_hashes = None, None
    if resume_dir is not None:
        journal, journal_hashes = _journal(project_root, specs, output_dir, resume_dir, data_scope,
                                           train_receipt, batch_size, expected_hashes, source)
    split_receipts = {}
    models = []
    for spec in specs:
        model = {"model_id": spec.predictor.model_id, "kind": spec.kind, "seed": spec.seed,
                 "provenance": _safe_provenance(spec), "splits": {}}
        for split in BENCHMARK_SPLITS:
            stream = CohortStream(project_root, split, fixture)
            cached = None
            if journal is not None:
                current_hash = _split_hash(project_root, split, fixture)
                if current_hash != journal_hashes[split]:
                    raise ValueError("Current split differs from resume plan.")
                cached = journal.get(spec.predictor.model_id, split, current_hash)
            if cached is not None:
                result, receipt = cached
            elif fixture and split.startswith("test.") and not stream.path.exists() and not stream.path.is_symlink():
                result = evaluate_cohort(spec.predictor, (), batch_size)
                result["status"] = "missing"
                receipt = {"count": 0, "sha256": None, "status": "missing"}
            else:
                result = evaluate_cohort(spec.predictor, stream, batch_size)
                result["status"] = "empty" if stream.receipt["count"] == 0 else "evaluated"
                receipt = {**stream.receipt, "status": result["status"]}
                if result["status"] == "empty" and (not fixture or split in ("validation", "test")):
                    raise ValueError("Primary and official partitions cannot be empty.")
            if expected_hashes is not None and receipt["sha256"] != expected_hashes[split]:
                raise ValueError("Evaluation file differs from the verified archival bytes.")
            if split in split_receipts and split_receipts[split] != receipt:
                raise ValueError("Evaluation files changed between comparison models.")
            if result["overall"]["total"] != receipt["count"]:
                raise ValueError("Evaluation denominator differs from exact source receipt.")
            if split == "validation" and expected_validation_receipt is not None:
                if {key: receipt[key] for key in ("count", "sha256")} != expected_validation_receipt:
                    raise ValueError("Validation differs from checkpoint training receipt.")
            if journal is not None:
                if receipt["sha256"] != journal_hashes[split]:
                    raise ValueError("Consumed split differs from resume plan.")
                if cached is None:
                    journal.put(spec.predictor.model_id, split, result, receipt)
            split_receipts[split] = receipt
            model["splits"][split] = result
        models.append(model)
    payload = {
        "schema_version": 1, "data_scope": data_scope, "models": models,
        "benchmark_source_sha256": source, "batch_size": batch_size,
        "training_receipt": train_receipt, "split_receipts": split_receipts,
        "primary_heldout": "test", "attractor_policy": "0–5 are separate, potentially overlapping cohorts; never pool",
        "model_selection": "supplied frozen checkpoint; no test-driven tuning in this runner",
        "limitations": "Whitespace length only; subject distance unknown without annotations. "
                       "Row-level Wilson intervals are descriptive, not cluster/duplicate-adjusted.",
    }
    return _write_report(output_dir, payload)


def run_fixture_comparison(project_root, specs, output_dir, *, batch_size=128, resume_dir=None):
    """Bounded fictional fixture only; caller-supplied models must be trained on fixture data."""
    train, receipt = read_partition(project_root, "train", fixture_scope=True)
    majority = ModelSpec("majority", None, Predictor(MajorityBaseline.fit(train), "majority"),
                         {"training_scope": "fictional-fixture"})
    return _run(project_root, [majority, *specs], output_dir, "fictional-fixture",
                receipt, batch_size=batch_size, resume_dir=resume_dir)


@dataclass(frozen=True)
class CheckpointRequest:
    """Trusted local frozen checkpoint; no network or new training."""
    kind: str
    seed: int
    path: Path


def _matching_training(config, seed, train_receipt, validation_receipt, splits_key, expected_scope="official-splits"):
    _seed(seed)
    if not isinstance(config, dict):
        raise ValueError("Invalid checkpoint provenance configuration.")
    scope = config.get("data_scope")
    splits = config.get(splits_key)
    if any((scope != expected_scope, type(config.get("seed")) is not int,
            config.get("seed") != seed, not isinstance(splits, dict))):
        raise ValueError("Checkpoint is missing matching training scope/seed/split provenance.")
    if any((splits.get("train") != train_receipt, splits.get("validation") != validation_receipt)):
        raise ValueError("Checkpoint training partitions differ from the verified official data.")


def _regular_json(path):
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError("Required local checkpoint receipt missing or nonregular.")
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ValueError("Expected object checkpoint receipt.")
    return doc


def _load_tracked_request(request, train_receipt, validation_receipt, *, expected_scope="official-splits"):
    """Read an immutable tracked run's best checkpoint, verify its selection and provenance."""
    from .checkpoint import restore

    root = Path(request.path)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Tracked checkpoint run must be a trusted direct local directory.")
    record_path = root / "run.json"
    record = _regular_json(record_path)
    config = record.get("config", {})
    source_hash = record.get("source_sha256")
    if not isinstance(config, dict) or not isinstance(source_hash, str):
        raise ValueError("Invalid tracked run configuration or source hash.")
    if any((record.get("schema_version") != 1, record.get("status") != "success",
            config.get("model") != request.kind, _regular_json(root / "config.json") != config,
            not SHA256.fullmatch(source_hash))):
        raise ValueError("Tracked checkpoint requires a completed, matching run receipt.")
    scope = {**config, "split_receipts": record.get("split_receipts")}
    _matching_training(scope, request.seed, train_receipt, validation_receipt, "split_receipts", expected_scope)
    epochs = record.get("epochs")
    if not isinstance(epochs, list) or not epochs or any(not isinstance(entry, dict) for entry in epochs):
        raise ValueError("Missing validation epoch history.")
    if any(entry.get("epoch") != index or entry.get("kind") != request.kind for index, entry in enumerate(epochs, 1)):
        raise ValueError("Invalid tracked epoch sequence.")
    if any(type(entry.get("validation_accuracy")) not in (int, float) for entry in epochs):
        raise ValueError("Invalid tracked validation scores.")
    if any(not 0 <= entry["validation_accuracy"] <= 1 for entry in epochs):
        raise ValueError("Invalid tracked validation scores.")
    winner = max(epochs, key=lambda row: row["validation_accuracy"])
    model, pointer = restore(root / "checkpoints", "best", request.kind)
    if pointer != winner or pointer["epoch"] != record.get("best_epoch"):
        raise ValueError("Best checkpoint does not match the validation-selected run receipt.")
    checkpoint_dir = root / "checkpoints" / pointer["checkpoint"]
    manifest = _regular_json(checkpoint_dir / MANIFEST)
    train = manifest.get("config", {}).get("training", {})
    if request.kind in {"lstm", "bert", "distilbert", "roberta"}:
        _matching_training(train, request.seed, train_receipt, validation_receipt, "split_receipts", expected_scope)
        if any(train.get(key) != value for key, value in config.items()):
            raise ValueError("Tracked checkpoint profile differs from run configuration.")
    provenance = {"training_scope": "fictional-fixture" if expected_scope == "fixture" else "official-splits",
                  "checkpoint_sha256": pointer["manifest_sha256"], "run_sha256": digest(record_path)}
    return ModelSpec(request.kind, request.seed, Predictor(model, f"{request.kind}/seed-{request.seed}"), provenance)


def _load_official_request(request, train_receipt, validation_receipt):
    from .lstm import LSTM_FILES, load_lstm_classifier
    from .transformer import _files, load_encoder

    root = Path(request.path)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Checkpoint directory must be a trusted direct local directory.")
    if request.kind == "rnn" or (root / "run.json").is_file():
        return _load_tracked_request(request, train_receipt, validation_receipt)
    provenance = {"training_scope": "official-splits"}
    if request.kind == "bert":
        manifest = validate_manifest(root, "bert", _files(root))
        _matching_training(manifest["config"], request.seed, train_receipt, validation_receipt, "splits")
        model = load_encoder(root, "bert")
        provenance["checkpoint_sha256"] = digest(root / MANIFEST)
    elif request.kind == "lstm":
        manifest = validate_manifest(root, "lstm", LSTM_FILES)
        # Legacy LSTM artifacts do not contain this provenance; fail closed.
        _matching_training(manifest["config"], request.seed, train_receipt, validation_receipt, "split_receipts")
        model = load_lstm_classifier(root)
        provenance["checkpoint_sha256"] = digest(root / MANIFEST)
    else:
        raise ValueError("Unknown seeded benchmark family.")
    return ModelSpec(request.kind, request.seed,
                     Predictor(model, f"{request.kind}/seed-{request.seed}"), provenance)


def _archival_split_hashes(project_root):
    """Bind all exact official evaluation bytes to the locally verified archive."""
    from .fetch import SOURCE_SHA256

    archive = Path(project_root) / "data/rnn_agr_simple.tar.gz"
    if archive.is_symlink() or digest(archive) != SOURCE_SHA256:
        raise ValueError("Verified immutable archive required.")
    names = {f"rnn_agr_simple/{filename}": split for split, filename in SPLITS.items()}
    observed = {}
    with tarfile.open(archive, "r:gz") as source:
        for member in source:
            name = PurePosixPath(member.name).as_posix()
            if name not in names:
                continue
            split = names[name]
            if not member.isfile() or split in observed:
                raise ValueError("Unexpected archival split member.")
            checksum = hashlib.sha256()
            with source.extractfile(member) as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    checksum.update(chunk)
            observed[split] = checksum.hexdigest()
    if set(observed) != set(SPLITS) or digest(archive) != SOURCE_SHA256:
        raise ValueError("Archive changed or lacks expected split members.")
    return observed


def run_official_comparison(project_root, requests, seeds, output_dir, *, tagger, tagger_id,
                            tagger_asset, confirm_authorized_data=False, confirm_authorized_models=False,
                            batch_size=128, resume_dir=None):
    """Evaluate frozen local checkpoints only after explicit rights and provenance gates.

    Caller is responsible for a genuinely independent tagger, not a gold-derived
    annotation. The tagger asset receipt aids auditing; it cannot prove the
    callable's implementation. All model families/seeds must be supplied.
    """
    if not confirm_authorized_data or not confirm_authorized_models:
        raise ValueError("Official benchmarking requires data, checkpoint and independent tagger authorization.")
    seeds = tuple(seeds)
    requests = tuple(requests)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected a nonempty distinct seed set.")
    for seed in seeds:
        _seed(seed)
    expected = {(kind, seed) for kind in REQUIRED_SEEDED_FAMILIES for seed in seeds}
    if any(not isinstance(request, CheckpointRequest) for request in requests):
        raise ValueError("Expected typed checkpoint requests.")
    supplied = {(request.kind, request.seed) for request in requests}
    if supplied != expected or len(requests) != len(expected):
        raise ValueError("Provide exactly one frozen RNN, LSTM and BERT checkpoint per declared seed.")
    asset = Path(tagger_asset)
    if asset.is_symlink() or not asset.is_file():
        raise FileNotFoundError("Independent tagger asset/manifest unavailable.")
    nearest = NearestNounBaseline(tagger, tagger_id)
    from .fetch import fetch_dataset
    fetch_dataset(project_root, offline=True)
    expected_hashes = _archival_split_hashes(project_root)
    train, train_receipt = read_partition(project_root, "train", fixture_scope=False)
    _, validation_receipt = read_partition(project_root, "validation", fixture_scope=False)
    if any((train_receipt["sha256"] != expected_hashes["train"],
            validation_receipt["sha256"] != expected_hashes["validation"])):
        raise ValueError("Training/validation bytes differ from the verified archive.")
    specs = [ModelSpec("majority", None, Predictor(MajorityBaseline.fit(train), "majority"),
                       {"training_scope": "official-splits"}),
             ModelSpec("nearest-noun", None, Predictor(nearest, "nearest-noun"),
                       {"tagger_id": tagger_id, "tagger_asset_sha256": digest(asset)})]
    specs.extend(_load_official_request(request, train_receipt, validation_receipt)
                 for request in sorted(requests, key=lambda item: (item.kind, item.seed)))
    return _run(project_root, specs, output_dir, "verified-official-splits", train_receipt,
                batch_size=batch_size, expected_validation_receipt=validation_receipt, expected_hashes=expected_hashes,
                resume_dir=resume_dir)
