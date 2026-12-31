"""Unified prediction output with explicit score meaning and abstention."""
from dataclasses import dataclass

import numpy as np

from .supervised import texts


@dataclass(frozen=True)
class Prediction:
    model_id: str
    label: int | None
    score: float | None
    score_kind: str


class Predictor:
    """Adapt canonical supervised classifiers and scalar heuristic baselines."""

    def __init__(self, model, model_id):
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("A nonempty model ID is required.")
        if not callable(getattr(model, "predict_proba", None)) and not callable(getattr(model, "predict", None)):
            raise ValueError("Model must provide a prediction method.")
        self.model = model
        self.model_id = model_id

    def predict(self, preambles):
        batch = texts(preambles)
        if not batch:
            return []
        if callable(getattr(self.model, "predict_proba", None)):
            probs = np.asarray(self.model.predict_proba(batch), dtype=float)
            if probs.shape != (len(batch), 2):
                raise ValueError("Expected finite normalized probabilities [singular, plural].")
            if any((not np.isfinite(probs).all(), np.any(probs < 0), np.any(probs > 1),
                    not np.allclose(probs.sum(axis=1), 1.0, rtol=0, atol=1e-6))):
                raise ValueError("Expected finite normalized probabilities [singular, plural].")
            labels = probs.argmax(axis=1)
            return [Prediction(self.model_id, int(label), float(row[label]), "uncalibrated_probability")
                    for label, row in zip(labels, probs)]
        predictions = []
        for text in batch:
            label = self.model.predict(text)
            if label is not None and (type(label) is not int or label not in (0, 1)):
                raise ValueError("Expected a canonical binary label or abstention.")
            predictions.append(Prediction(self.model_id, label, None, "unavailable"))
        return predictions
