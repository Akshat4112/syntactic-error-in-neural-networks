"""Shared preamble-only input validation for supervised classifiers."""
from numbers import Integral


def tokens(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected a nonempty text preamble.")
    return text.lower().split()


def texts(preambles):
    if isinstance(preambles, str):
        raise TypeError("Pass a batch of preamble strings, not a single string.")
    batch = list(preambles)
    for text in batch:
        tokens(text)
    return batch


def training_examples(records):
    """Read (canonical label, preamble) pairs from the training split only."""
    labels, preambles = [], []
    for label, preamble in records:
        if isinstance(label, bool) or not isinstance(label, Integral) or label not in (0, 1):
            raise ValueError("Expected canonical binary labels (0 singular, 1 plural).")
        tokens(preamble)
        labels.append(int(label))
        preambles.append(preamble)
    if set(labels) != {0, 1}:
        raise ValueError("Training must contain both agreement classes.")
    return preambles, labels
