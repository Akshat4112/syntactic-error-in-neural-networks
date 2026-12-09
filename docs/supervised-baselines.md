# Logistic regression and vanilla RNN (SYN-012)

These are supervised binary agreement classifiers, not language models or
minimal-pair scorers. Label 0 is singular and label 1 is plural. Both accept
training-only (label, raw preamble) records and batch raw-text prediction.

Install the pinned ML and development extras:

```bash
python -m pip install '.[ml,dev]'
python -m pytest -q tests/test_supervised_models.py
```

Example using an artificial fixture (not a benchmark result):

```python
from syntaxbench.logistic import LogisticBaseline
from syntaxbench.rnn import VanillaRNNClassifier

train = [(0, "the dog"), (1, "the dogs")]
for cls in (LogisticBaseline, VanillaRNNClassifier):
    model = cls.fit(train, seed=7)
    print(model.predict(["the cat", "the cats"]))
    path = cls.__name__ + ".json"
    model.save(path)
    restored = cls.load(path)
    print(restored.predict_proba(["the dog"]))
```

The logistic model uses lowercased whitespace tokens and count features.
Unknown tokens are ignored; an all-unknown preamble receives the fitted
intercept-only distribution. The RNN uses an embedding, single-layer tanh
recurrent network and two-class output, trained on CPU with Adam and
cross-entropy. Token IDs are ordered by training frequency then lexical
order. PAD=0 and OOV=1; sequences keep the rightmost max_length tokens,
and packed lengths prevent padding from influencing the final hidden state.

Both store vocabulary and fitted parameters as versioned JSON, without
pickle execution. These are small fixture-oriented formats; unified artifact
manifests, checksums and full configuration tracking are subsequent tasks.
Do not load artifacts from untrusted sources. Probability columns are
ordered [singular, plural]; scores are not calibrated confidence.
Training records must come only from the official training partition;
validation/test data must never be passed to fit. See dataset cards.

No full-data scores are reported by this task. Fixture tests verify execution,
label shape, vocabulary isolation, padding and checkpoint equivalence.
