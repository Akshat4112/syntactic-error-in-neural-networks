"""Offline-capable transformer classification and local verified inference.

Remote model identities require an immutable revision and explicit opt-in.
Local source paths are treated as trusted caller-supplied checkpoints.
"""
import json
import re
from pathlib import Path

import numpy as np

from .artifacts import digest, validate_manifest, write_manifest
from .experiment_data import read_partition
from .supervised import texts, training_examples

ENCODERS = {"bert", "distilbert", "roberta"}
ID2LABEL = {0: "singular", 1: "plural"}
LABEL2ID = {value: key for key, value in ID2LABEL.items()}


def _source(source, revision, allow_remote):
    path = Path(source)
    if path.is_dir():
        if revision is not None:
            raise ValueError("A local source does not accept a remote revision.")
        if path.is_symlink():
            raise ValueError("Provide a direct local checkpoint directory.")
        if any(p.is_symlink() or not p.is_file() for p in path.iterdir()):
            raise ValueError("Trusted local source must contain direct regular files only.")
        files = {p.name: digest(p) for p in sorted(path.iterdir())}
        return str(path.resolve()), {"local_sha256": files}, {"local_files_only": True}
    if not allow_remote or not isinstance(revision, str) or not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("Remote sources require explicit permission and a pinned 40-hex revision.")
    return str(source), {"model_id": str(source), "revision": revision}, {
        "revision": revision, "local_files_only": False}


def _files(root):
    root = Path(root)
    if any(p.is_symlink() or not p.is_file() for p in root.iterdir()):
        raise ValueError("Model bundle must contain direct regular files only.")
    return tuple(sorted(p.name for p in root.iterdir() if p.name != "artifact-manifest.json"))


def accuracy_metrics(eval_pred):
    logits, labels = eval_pred
    return {"accuracy": float(np.mean(np.argmax(logits, axis=-1) == labels))}


def train_encoder(project_root, encoder, source, output_dir, *, revision=None, allow_remote=False,
                  epochs=1, batch_size=8, max_length=128, seed=7, learning_rate=5e-5,
                  data_scope="fixture", device="cpu", confirm_authorized_data=False):
    from datasets import Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)

    if encoder not in ENCODERS:
        raise ValueError("Unknown encoder.")
    if any(type(n) is not int or n <= 0 for n in (epochs, batch_size, max_length)):
        raise ValueError("Epochs, batch size and maximum length must be positive integers.")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be finite and positive.")
    if data_scope not in {"fixture", "official-splits"} or device not in {"cpu", "auto"}:
        raise ValueError("Invalid data scope or device.")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Seed must be an unsigned 32-bit integer.")
    source_path, provenance, source_args = _source(source, revision, allow_remote)
    project_root = Path(project_root)
    if data_scope == "official-splits":
        if not confirm_authorized_data:
            raise ValueError("Confirm authorization for the verified official data before training.")
        from .fetch import fetch_dataset
        fetch_dataset(project_root, offline=True)
    records, split_info = {}, {}
    for split in ("train", "validation"):
        records[split], split_info[split] = read_partition(project_root, split, data_scope == "fixture")
    training_examples(records["train"])

    # Model initialization and batch order are seeded before loading weights.
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(source_path, trust_remote_code=False, **source_args)
    model = AutoModelForSequenceClassification.from_pretrained(
        source_path, num_labels=2, id2label=ID2LABEL, label2id=LABEL2ID,
        trust_remote_code=False, use_safetensors=True, **source_args)
    if model.config.model_type != encoder:
        raise ValueError("Source model architecture does not match the requested encoder.")
    if tokenizer.pad_token_id is None:
        raise ValueError("Classification tokenizer requires a padding token.")
    max_position = getattr(model.config, "max_position_embeddings", None)
    if encoder == "roberta" and max_position is not None:
        max_position -= model.config.pad_token_id + 1
    if max_position is not None and max_length > max_position:
        raise ValueError("Maximum length exceeds encoder position capacity.")

    def encode(examples):
        return tokenizer(examples["text"], truncation=True, max_length=max_length,
                         return_token_type_ids=False)

    def partition_dataset(rows):
        labels, preambles = zip(*rows)
        return Dataset.from_dict({"labels": list(labels), "text": list(preambles)}).map(encode, batched=True)

    datasets = {name: partition_dataset(rows) for name, rows in records.items()}
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    args = TrainingArguments(output_dir=str(root.parent / (root.name + "-trainer")),
                             evaluation_strategy="epoch", save_strategy="no", report_to=[],
                             num_train_epochs=epochs, per_device_train_batch_size=batch_size,
                             per_device_eval_batch_size=batch_size, learning_rate=learning_rate,
                             seed=seed, data_seed=seed, use_cpu=(device == "cpu"),
                             save_safetensors=True, disable_tqdm=True,
                             full_determinism=(device == "cpu"))
    trainer = Trainer(model=model, args=args, train_dataset=datasets["train"],
                      eval_dataset=datasets["validation"], tokenizer=tokenizer,
                      data_collator=collator, compute_metrics=accuracy_metrics)
    trainer.train()
    # Test is scored only after training; no test-driven tuning.
    records["test"], split_info["test"] = read_partition(project_root, "test", data_scope == "fixture")
    datasets["test"] = partition_dataset(records["test"])
    metrics = {}
    for split in ("validation", "test"):
        result = trainer.predict(datasets[split], metric_key_prefix=split)
        metrics[split] = {"count": len(records[split]),
                          "accuracy": float(accuracy_metrics((result.predictions, result.label_ids))["accuracy"])}
    trainer.model.save_pretrained(root, safe_serialization=True)
    tokenizer.save_pretrained(root)
    config = {"max_length": max_length, "encoder": encoder,
              "parameter_count": sum(p.numel() for p in model.parameters()),
              "seed": seed, "epochs": epochs, "batch_size": batch_size,
              "learning_rate": learning_rate, "device": device,
              "source": provenance, "data_scope": data_scope, "splits": split_info}
    (root / "metrics.json").write_text(json.dumps({"schema_version": 1, "data_scope": data_scope,
                                                  "splits": metrics}, sort_keys=True, indent=2) + "\n",
                                       encoding="utf-8")
    preprocessing = {"tokenizer": "checkpoint-local", "padding": "dynamic", "truncation": True}
    return write_manifest(root, encoder, _files(root), config, preprocessing)


class EncoderClassifier:
    def __init__(self, model, tokenizer, max_length):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def predict_proba(self, preambles, batch_size=16):
        import torch

        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("Batch size must be a positive integer.")
        batch = texts(preambles)
        if not batch:
            return np.empty((0, 2), dtype=float)
        result = []
        with torch.no_grad():
            for start in range(0, len(batch), batch_size):
                encoded = self.tokenizer(batch[start:start + batch_size], return_tensors="pt",
                                         padding=True, truncation=True, max_length=self.max_length,
                                         return_token_type_ids=False)
                logits = self.model(**encoded).logits
                result.append(torch.softmax(logits, dim=-1).cpu().numpy())
        return np.concatenate(result)

    def predict(self, preambles):
        return self.predict_proba(preambles).argmax(axis=1).tolist()


def load_encoder(root, encoder):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if encoder not in ENCODERS:
        raise ValueError("Unknown encoder.")
    manifest = validate_manifest(root, encoder, _files(root))
    tokenizer = AutoTokenizer.from_pretrained(str(root), local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(root), local_files_only=True, trust_remote_code=False, use_safetensors=True)
    config = manifest["config"]
    preprocessing = {"tokenizer": "checkpoint-local", "padding": "dynamic", "truncation": True}
    if type(config.get("max_length")) is not int or config["max_length"] <= 0:
        raise ValueError("Encoder maximum length mismatch.")
    if any((model.config.model_type != encoder, model.config.id2label != ID2LABEL,
            model.config.label2id != LABEL2ID, model.config.num_labels != 2,
            config.get("parameter_count") != sum(p.numel() for p in model.parameters()),
            config.get("encoder") != encoder, manifest["preprocessing"] != preprocessing)):
        raise ValueError("Encoder configuration or label mapping mismatch.")
    return EncoderClassifier(model, tokenizer, config["max_length"])


def main(project_root=None):
    predictor = load_encoder(Path(project_root or Path.cwd()) / "models" / "training_model_bert_full_data", "bert")
    print(predictor.predict(["My all friends "]))


if __name__ == "__main__":
    main()
