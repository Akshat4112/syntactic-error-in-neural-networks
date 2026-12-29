"""Bag-of-words logistic regression baseline with JSON persistence."""
import json
from pathlib import Path

import numpy as np

from syntaxbench.supervised import texts, tokens, training_examples


class LogisticBaseline:
    """Fit on training records; predict batches of raw preambles."""

    def __init__(self, vectorizer, estimator):
        self.vectorizer = vectorizer
        self.estimator = estimator

    @classmethod
    def fit(cls, train_records, seed=0, max_iter=500):
        from sklearn.feature_extraction.text import CountVectorizer
        from sklearn.linear_model import LogisticRegression

        preambles, labels = training_examples(train_records)
        vectorizer = CountVectorizer(analyzer=tokens)
        features = vectorizer.fit_transform(preambles)
        estimator = LogisticRegression(random_state=seed, max_iter=max_iter)
        estimator.fit(features, labels)
        return cls(vectorizer, estimator)

    def predict_proba(self, preambles):
        batch = texts(preambles)
        if not batch:
            return np.empty((0, 2), dtype=float)
        return self.estimator.predict_proba(self.vectorizer.transform(batch))

    def predict(self, preambles):
        return self.predict_proba(preambles).argmax(axis=1).tolist()

    def save(self, path):
        payload = {
            "format": "syntaxbench-logistic-v1",
            "vocabulary": self.vectorizer.vocabulary_,
            "coef": self.estimator.coef_.tolist(),
            "intercept": self.estimator.intercept_.tolist(),
        }
        Path(path).write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path):
        from sklearn.feature_extraction.text import CountVectorizer
        from sklearn.linear_model import LogisticRegression

        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") != "syntaxbench-logistic-v1":
            raise ValueError("Unsupported logistic checkpoint format.")
        vocabulary = payload["vocabulary"]
        if not isinstance(vocabulary, dict) or not vocabulary or any(
            type(index) is not int for index in vocabulary.values()
        ) or set(vocabulary.values()) != set(range(len(vocabulary))):
            raise ValueError("Invalid vocabulary.")
        coef = np.asarray(payload["coef"], dtype=float)
        intercept = np.asarray(payload["intercept"], dtype=float)
        if coef.shape != (1, len(vocabulary)) or intercept.shape != (1,) or not (
            np.isfinite(coef).all() and np.isfinite(intercept).all()
        ):
            raise ValueError("Invalid logistic checkpoint parameters.")
        vectorizer = CountVectorizer(analyzer=tokens, vocabulary=vocabulary)
        vectorizer.vocabulary_ = vocabulary
        vectorizer.fixed_vocabulary_ = True
        estimator = LogisticRegression()
        estimator.classes_ = np.array([0, 1])
        estimator.coef_ = coef
        estimator.intercept_ = intercept
        estimator.n_features_in_ = len(vocabulary)
        return cls(vectorizer, estimator)
