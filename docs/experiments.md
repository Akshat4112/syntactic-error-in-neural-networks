# Local supervised experiment profiles (SYN-021–025)

The versioned JSON configuration and CLI cover logistic, RNN/GRU/BiLSTM, tracked CPU Keras LSTM, and BERT/DistilBERT/RoBERTa with explicitly authorized local safetensors source identities. Historical direct LSTM/encoder commands remain separate and do not imply this validation-selected tracked protocol. No model efficacy or official split performance
is inferred from fixture tests.

## CPU fixture execution

Create an isolated workspace with three tiny synthetic split files (bounded
to 256 rows and 256 KiB per partition; names
matched to the original protocol, not the original data):

```sh
work=$(mktemp -d)
mkdir -p "$work/data/rnn_agr_simple"
printf 'VBZ\tthe dog\nVBP\tthe dogs\n' > "$work/data/rnn_agr_simple/numpred.train"
printf 'VBP\ttwo birds\nVBZ\ta bird\n' > "$work/data/rnn_agr_simple/numpred.val"
printf 'VBZ\tthe bird\nVBP\tthe birds\n' > "$work/data/rnn_agr_simple/numpred.test"
syntaxbench --project-root "$work" experiment --config configs/fixture-rnn.json --set epochs=2
```

Override values are JSON, for example `--set 'model="gru"'`. Invalid, unknown,
duplicate or out-of-range keys fail before training. Each new run records
a unique ID, exact config, seed, installed library versions, hardware/device,
source code fingerprint, optional **declared** Git commit, split receipts,
elapsed time and success/failure status. Prefer passing the checked-out
commit via `--commit "$(git rev-parse HEAD)"`; the declared value is not a
cryptographic proof of checkout, and source fingerprint separately binds the
installed package. Failure manifests record only exception class rather than
potentially sensitive raw text.

Python/NumPy seed scopes, Torch initialization/shuffling and CPU deterministic kernels are recorded. The tracked Keras LSTM uses seeded TensorFlow, process-global op determinism, training-only single-worker Word2Vec with stable hash, and seeded batch order. This does not claim the same historical checkpoint or result. The tracked encoder uses continuous AdamW training (no optimizer reset between epochs), training-only batches, local-only safetensors and checkpoint-local tokenization. This is not a cross-version or cross-device determinism
guarantee. Tests repeat identical CPU runs and compare restored predictions
within a numerical tolerance.

## Full experiment profile

`configs/official-rnn-cuda.json` is an explicit example profile, not a result.
Use a supported pinned Python 3.10/3.11 ML environment with an appropriate
CUDA-enabled Torch 2.3.1 wheel, compatible CUDA driver and sufficient writable
disk for isolated artifacts. Set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before
starting if selecting CUDA deterministic execution. The profile fails if CUDA
is absent, never silently falls back. No compute purchases are made.

Actual corpus training requires authorization for the intended purpose,
a local pinned archive and matching extracted dataset files; the runner uses
the existing offline archive verifier with no dataset download. Data
redistribution and checkpoint publication remain unresolved. Do not execute
the official profile before those usage rights and compute constraints are met.

```sh
# Only after independent rights/compute clearance:
CUBLAS_WORKSPACE_CONFIG=:4096:8 syntaxbench --project-root /approved/workspace \
    experiment --config configs/official-rnn-cuda.json \
    --commit "$(git rev-parse HEAD)" --confirm-authorized-data
```

## Validation checkpoint selection

Only train is used for fitting; after each epoch, validation accuracy controls
the best checkpoint. Ties preserve the earliest epoch. The runner restores
best and scores the separate test partition once. Each run retains immutable
epoch bundles (JSON, trusted local native Keras loaded in safe mode, or safetensors), `best.json` and `last.json` checksum receipts, and a summary
manifest; model and run outputs are ignored by Git. Explicitly budget disk
space for all epochs; no automatic deletion is performed. Copy/delete only
a completed local run with its manifest according to an approved retention
policy. Artifacts hold classifier parameters for inference, not optimizer or
RNG state; resuming this way is unsupported. Create a fresh run for training.

```python
from syntaxbench.checkpoint import restore
model, receipt = restore("runs/<run-id>/checkpoints", "best", "rnn")
print(model.predict(["the dogs"]))
```

Run `pytest -v tests/test_experiment.py` for actual small CPU training,
determinism, artifact restoration, checksum failures and failed-run receipts.
The hosted ML split smoke includes these tests.


## Tracked local source profiles

A tracked LSTM fixture profile is provided at [configs/fixture-lstm.json](../configs/fixture-lstm.json). Use the same isolated fictional workspace from the example above:
```sh
syntaxbench --project-root "$work" experiment --config configs/fixture-lstm.json
```

For an encoder, the operator must separately obtain and authorize a locally available source checkpoint/tokenizer. No download is triggered. Obtain its identity with `syntaxbench encoder-source-hash --source /trusted/local/source --confirm-authorized-model`. Save a schema-v1 JSON profile with `"model": "bert"` (or "distilbert"/"roberta"), `"source_sha256"` equal to the exact returned hash, appropriate `"max_length"`, `"learning_rate"`, CPU and fixture scope. Pass `--encoder-source /trusted/local/source --confirm-authorized-model` to `experiment`. Source bytes must be direct approved safetensors/config/tokenizer files and fixture dimensions are bounded. The local path itself is not recorded in the run receipt. A hash binds bytes, not source rights. This tracked profile intentionally rejects CUDA for Keras/encoders until reviewed; existing recurrent CUDA profile remains separate.

For an authorized official comparison, prefer complete tracked run roots with validation-selected best pointer and matching train/validation receipts for RNN, LSTM and BERT. The fixture tests exercise the tracked adapter against actual tiny models and verify it rejects fixture scope as official. The full official dataset or external pretrained weights were not run.

Run `pytest -v tests/test_cross_family.py` for actual repeated local fixture training, exact source hash, save/reload, best/last, test-after-selection and corruption/missing authorization checks. Tracked inference checkpoint formats do not support optimizer/RNG resume.

The official held-out primary split is consumed through a single-use byte-hashed stream and bounded prediction batches, checked against verified archival bytes after validation selection. The fixture and validation paths also score in bounded batches. This avoids all-test materialization and all-record LSTM padding; it does not alter scientific denominators or constitute full official training evidence.
