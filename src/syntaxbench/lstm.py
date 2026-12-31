"""Inference for the active LSTM and its checksummed fitted tokenizer."""
from pathlib import Path

import numpy as np

from .artifacts import validate_manifest
from .supervised import texts

LSTM_FILES = ("LSTM_model.keras", "LSTM_tokenizer.json")
LSTM_PREPROCESSING = {"tokenizer": "keras", "padding": "post", "truncation": "pre", "oov": "<OOV>"}


class LSTMClassifier:
    def __init__(self, model, tokenizer, max_len):
        self.model = model
        self.tokenizer = tokenizer
        self.max_len = max_len

    def predict_proba(self, preambles):
        from tensorflow.keras.utils import pad_sequences

        batch = texts(preambles)
        if not batch:
            return np.empty((0, 2), dtype=float)
        encoded = pad_sequences(self.tokenizer.texts_to_sequences(batch), maxlen=self.max_len,
                                padding="post", truncating="pre")
        return self.model.predict(encoded, verbose=0)

    def predict(self, preambles):
        return self.predict_proba(preambles).argmax(axis=1).tolist()


def load_lstm_classifier(model_dir):
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing.text import tokenizer_from_json

    model_dir = Path(model_dir)
    manifest = validate_manifest(model_dir, "lstm", LSTM_FILES)
    tokenizer = tokenizer_from_json((model_dir / "LSTM_tokenizer.json").read_text(encoding="utf-8"))
    model = load_model(model_dir / "LSTM_model.keras", compile=False, safe_mode=True)
    max_len = model.input_shape[-1]
    if not isinstance(max_len, int) or max_len <= 0 or model.output_shape[-1] != 2:
        raise ValueError("LSTM must have a fixed positive input length and two output labels.")
    config = manifest["config"]
    vocabulary = tokenizer.word_index
    embedding = model.layers[0]
    if any((not vocabulary, set(vocabulary.values()) != set(range(1, len(vocabulary) + 1)),
            tokenizer.oov_token != "<OOV>", vocabulary.get("<OOV>") != 1,
            not getattr(embedding, "mask_zero", False),
            getattr(embedding, "input_dim", None) != len(vocabulary) + 1,
            config.get("max_length") != max_len,
            config.get("vocab_size") != len(vocabulary) + 1,
            config.get("embedding_dim") != getattr(embedding, "output_dim", None),
            config.get("parameter_count") != model.count_params(),
            manifest["preprocessing"] != LSTM_PREPROCESSING)):
        raise ValueError("LSTM tokenizer or model configuration mismatch.")
    return LSTMClassifier(model, tokenizer, max_len)


def load_lstm_predictor(model_dir):
    classifier = load_lstm_classifier(model_dir)

    def predict(text):
        return classifier.predict([text])[0]

    return predict
