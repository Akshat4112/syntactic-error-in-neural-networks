"""CPU vanilla recurrent classifier over training-only token IDs."""
import json
from collections import Counter
from pathlib import Path

import numpy as np

from syntaxbench.supervised import texts, tokens, training_examples


def _network(vocab_size, embedding_dim, hidden_dim, architecture):
    import torch
    from torch import nn
    from torch.nn.utils.rnn import pack_padded_sequence

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
            if architecture == "rnn":
                self.recurrent = nn.RNN(embedding_dim, hidden_dim, batch_first=True)
            elif architecture == "gru":
                self.recurrent = nn.GRU(embedding_dim, hidden_dim, batch_first=True)
            elif architecture == "bilstm":
                self.recurrent = nn.LSTM(embedding_dim, hidden_dim, batch_first=True,
                                         bidirectional=True)
            else:
                raise ValueError("Unsupported recurrent architecture.")
            self.output = nn.Linear(hidden_dim * (2 if architecture == "bilstm" else 1), 2)

        def forward(self, encoded, lengths):
            packed = pack_padded_sequence(
                self.embedding(encoded), lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            _, hidden = self.recurrent(packed)
            if architecture == "bilstm":
                hidden, _ = hidden
                return self.output(torch.cat((hidden[-2], hidden[-1]), dim=1))
            return self.output(hidden[-1])

    return Network()


class VanillaRNNClassifier:
    """A single-layer tanh RNN with explicit PAD=0 and OOV=1."""

    architecture = "rnn"
    checkpoint_format = "syntaxbench-rnn-v1"

    def __init__(self, vocabulary, embedding_dim, hidden_dim, max_length):
        if any(type(n) is not int or n <= 0 for n in (embedding_dim, hidden_dim, max_length)):
            raise ValueError("Model dimensions and maximum length must be positive integers.")
        if not isinstance(vocabulary, dict) or not vocabulary or any(
            type(index) is not int for index in vocabulary.values()
        ) or set(vocabulary.values()) != set(range(2, len(vocabulary) + 2)):
            raise ValueError("Invalid RNN vocabulary.")
        self.vocabulary = vocabulary
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.max_length = max_length
        self.model = _network(len(vocabulary) + 2, embedding_dim, hidden_dim, self.architecture)

    @property
    def parameter_count(self):
        return sum(parameter.numel() for parameter in self.model.parameters())

    def _encode(self, text):
        return [self.vocabulary.get(token, 1) for token in tokens(text)[-self.max_length:]]

    def _batch(self, preambles):
        import torch
        from torch.nn.utils.rnn import pad_sequence

        sequences = [torch.tensor(self._encode(text), dtype=torch.long) for text in preambles]
        lengths = torch.tensor([len(sequence) for sequence in sequences], dtype=torch.long)
        return pad_sequence(sequences, batch_first=True, padding_value=0), lengths

    @classmethod
    def fit(cls, train_records, seed=0, epochs=5, batch_size=64, learning_rate=0.01,
            embedding_dim=32, hidden_dim=32, max_length=128, device="cpu", epoch_callback=None):
        import torch

        if any(type(n) is not int or n <= 0 for n in (epochs, batch_size)):
            raise ValueError("Epochs and batch size must be positive integers.")
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Learning rate must be finite and positive.")
        if device not in {"cpu", "cuda"} or (device == "cuda" and not torch.cuda.is_available()):
            raise ValueError("Requested training device is not available.")
        if epoch_callback is not None and not callable(epoch_callback):
            raise ValueError("Epoch callback must be callable.")
        preambles, labels = training_examples(train_records)
        counts = Counter(token for text in preambles for token in tokens(text))
        ordered = sorted(counts, key=lambda token: (-counts[token], token))
        vocabulary = {token: index + 2 for index, token in enumerate(ordered)}
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device == "cuda" else []):
            torch.random.default_generator.manual_seed(seed)
            if device == "cuda":
                torch.cuda.manual_seed(seed)
            classifier = cls(vocabulary, embedding_dim, hidden_dim, max_length)
            classifier.model.to(device)
            optimizer = torch.optim.Adam(classifier.model.parameters(), lr=learning_rate)
            generator = torch.Generator().manual_seed(seed)
            for epoch in range(1, epochs + 1):
                classifier.model.train()
                order = torch.randperm(len(labels), generator=generator).tolist()
                for start in range(0, len(order), batch_size):
                    indices = order[start:start + batch_size]
                    encoded, lengths = classifier._batch([preambles[i] for i in indices])
                    target = torch.tensor([labels[i] for i in indices], dtype=torch.long, device=device)
                    optimizer.zero_grad()
                    logits = classifier.model(encoded.to(device), lengths)
                    loss = torch.nn.functional.cross_entropy(logits, target)
                    loss.backward()
                    optimizer.step()
                if epoch_callback is not None:
                    epoch_callback(classifier, epoch)
        classifier.model.eval()
        return classifier

    def predict_proba(self, preambles, batch_size=128):
        import torch

        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("Batch size must be a positive integer.")
        batch = texts(preambles)
        if not batch:
            return np.empty((0, 2), dtype=float)
        self.model.eval()
        outputs = []
        with torch.no_grad():
            for start in range(0, len(batch), batch_size):
                encoded, lengths = self._batch(batch[start:start + batch_size])
                device = next(self.model.parameters()).device
                logits = self.model(encoded.to(device), lengths)
                outputs.append(torch.softmax(logits, dim=1).cpu().numpy())
        return np.concatenate(outputs, axis=0)

    def predict(self, preambles):
        return self.predict_proba(preambles).argmax(axis=1).tolist()

    def save(self, path):
        payload = {
            "format": self.checkpoint_format,
            "vocabulary": self.vocabulary,
            "embedding_dim": self.embedding_dim,
            "hidden_dim": self.hidden_dim,
            "max_length": self.max_length,
            "weights": {name: tensor.detach().cpu().tolist()
                        for name, tensor in self.model.state_dict().items()},
        }
        Path(path).write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path):
        import torch

        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") != cls.checkpoint_format:
            raise ValueError("Unsupported recurrent checkpoint format.")
        with torch.random.fork_rng(devices=[]):
            classifier = cls(payload["vocabulary"], payload["embedding_dim"],
                             payload["hidden_dim"], payload["max_length"])
        expected = classifier.model.state_dict()
        if set(payload["weights"]) != set(expected):
            raise ValueError("RNN checkpoint parameter names do not match.")
        restored = {}
        for name, parameter in expected.items():
            value = torch.tensor(payload["weights"][name], dtype=parameter.dtype)
            if value.shape != parameter.shape or not torch.isfinite(value).all():
                raise ValueError("Invalid RNN checkpoint parameter: " + name)
            restored[name] = value
        classifier.model.load_state_dict(restored, strict=True)
        classifier.model.eval()
        return classifier


class GRUClassifier(VanillaRNNClassifier):
    """Single-layer GRU under the same tokenization and training protocol."""

    architecture = "gru"
    checkpoint_format = "syntaxbench-gru-v1"


class BiLSTMClassifier(VanillaRNNClassifier):
    """Single-layer bidirectional LSTM with both final directional states."""

    architecture = "bilstm"
    checkpoint_format = "syntaxbench-bilstm-v1"
