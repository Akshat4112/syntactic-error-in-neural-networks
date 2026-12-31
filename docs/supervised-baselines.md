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
pickle execution. These are small fixture-oriented formats; verified artifact
bundles now add explicit label mapping, checksum and configuration metadata.
Full experiment tracking remains a separate task.
Do not load artifacts from untrusted sources. Probability columns are
ordered [singular, plural]; scores are not calibrated confidence.
Training records must come only from the official training partition;
validation/test data must never be passed to fit. See dataset cards.

No full-data scores are reported by this task. Fixture tests verify execution,
label shape, vocabulary isolation, padding and checkpoint equivalence.


## Recurrent variants and verified bundles (SYN-014/015)

The GRU and BiLSTM variants use identical training examples, tokenizer,
truncation, embedding dimension and hidden dimension to the vanilla RNN.
Their parameter counts naturally differ; the BiLSTM combines both final
directional states. Use `parameter_count` for capacity reporting and adjust
hidden dimensions explicitly for parameter-matched research comparisons.

```python
from syntaxbench.rnn import GRUClassifier, BiLSTMClassifier
from syntaxbench.artifacts import save_classifier_bundle, load_classifier_bundle

fixture = [(0, "the dog"), (1, "the dogs")]
config = {"seed": 7, "epochs": 2, "embedding_dim": 4, "hidden_dim": 5}
for kind, cls in (("gru", GRUClassifier), ("bilstm", BiLSTMClassifier)):
    model = cls.fit(fixture, **config)
    print(kind, model.parameter_count)
    save_classifier_bundle(model, f"models/{kind}-fixture", kind, config)
    restored = load_classifier_bundle(f"models/{kind}-fixture", kind)
    print(restored.predict(["the dog"]))
```

The same bundle API also supports `logistic` and `rnn`. The output directory
must be new. A model JSON and manifest (canonical labels, model/preprocessing
configuration and exact file SHA-256) are written together; inference rejects
absent, corrupt, inconsistent or unexpected artifacts. The caller supplies
training configuration; use the experiment registry for authoritative training
receipts once available. Legacy direct JSON loaders remain available for trusted
local files but do not provide bundle integrity verification.

```sh
python -m pytest -v tests/test_model_artifacts.py
```

No real-dataset performance is implied by these artificial fixture tests.
