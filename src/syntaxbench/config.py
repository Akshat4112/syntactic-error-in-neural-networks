"""Versioned JSON profile for supervised experiment runs."""
from dataclasses import asdict, dataclass, fields
import json
import math
import re
from pathlib import Path


@dataclass(frozen=True)
class ExperimentConfig:
    schema_version: int = 1
    model: str = "rnn"
    seed: int = 7
    epochs: int = 2
    batch_size: int = 8
    learning_rate: float = 0.01
    embedding_dim: int = 32
    hidden_dim: int = 32
    max_length: int = 128
    device: str = "cpu"
    data_scope: str = "fixture"
    source_sha256: str | None = None

    def __post_init__(self):
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("Unsupported experiment config version.")
        if self.model not in {"logistic", "rnn", "gru", "bilstm", "lstm", "bert", "distilbert", "roberta"}:
            raise ValueError("Unsupported supervised experiment model.")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("Seed must be an unsigned 32-bit integer.")
        if any(type(n) is not int or n <= 0 for n in
               (self.epochs, self.batch_size, self.embedding_dim, self.hidden_dim, self.max_length)):
            raise ValueError("Experiment dimensions, epochs and batch size must be positive integers.")
        if type(self.learning_rate) not in (int, float) or not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Learning rate must be finite and positive.")
        if self.device not in {"cpu", "cuda"} or self.data_scope not in {"fixture", "official-splits"}:
            raise ValueError("Unsupported device or data scope.")
        if self.model == "logistic" and (self.device != "cpu" or self.epochs != 1):
            raise ValueError("Logistic profiles require CPU and one fit/checkpoint.")
        if self.model in {"lstm", "bert", "distilbert", "roberta"} and self.device != "cpu":
            raise ValueError("Tracked Keras LSTM and encoder profiles currently support CPU only.")
        if self.model in {"bert", "distilbert", "roberta"}:
            if not isinstance(self.source_sha256, str) or not re.fullmatch(r"[a-f0-9]{64}", self.source_sha256):
                raise ValueError("Encoder profile requires exact trusted local source SHA-256.")
        elif self.source_sha256 is not None:
            raise ValueError("Encoder source hash is only valid for an encoder profile.")

    def snapshot(self):
        return asdict(self)

    @classmethod
    def load(cls, path, overrides=()):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        allowed = {field.name for field in fields(cls)}
        if not isinstance(payload, dict) or set(payload) - allowed or payload.get("schema_version") != 1:
            raise ValueError("Unknown or missing experiment config fields/version.")
        seen = set()
        for override in overrides:
            key, separator, value = override.partition("=")
            if not separator or key not in allowed or key == "schema_version" or key in seen:
                raise ValueError("Unknown, immutable or duplicate config override.")
            try:
                payload[key] = json.loads(value)
            except json.JSONDecodeError as exc:
                raise ValueError("Config overrides require JSON values.") from exc
            seen.add(key)
        return cls(**payload)
