# Local supervised experiment profiles (SYN-021–025)

The versioned JSON configuration and CLI cover the logistic and recurrent
family. The encoder path has its own verified model and metrics receipts
(see [transformers](transformers.md)); an eventual common benchmark runner
must unify their reports. No model efficacy or official split performance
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

Python/NumPy seed scopes and Torch initialization/shuffling are seeded;
Torch deterministic algorithms are requested, with previous process settings
restored afterward. This is not a cross-version or cross-device determinism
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
epoch bundles, `best.json` and `last.json` checksum receipts, and a summary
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
