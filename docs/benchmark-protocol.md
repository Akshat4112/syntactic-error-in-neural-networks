# Controlled agreement benchmark (SYN-026–030)

This is the benchmark implementation and fixture verification protocol, not an
official performance report. No original human behavioral records are used.
Do not read those records until the study provenance/permission gate in
[dataset cards](dataset-cards.md) is resolved.

## Binary prediction metrics

The canonical targets are singular=0 and plural=1. Each confusion matrix has
two true-label rows and three prediction columns: 0, 1, abstained. Strict
accuracy is correct divided by every reference row, treating abstentions as
incorrect; answered-only accuracy and coverage are reported separately.
Per-class recall includes abstentions as false negatives. Precision uses
predicted support; F1 uses TP, FP and FN directly. Macro F1 and balanced
accuracy average both classes only when both have nonzero reference support.
Empty denominators and undefined statistics remain null, not zero.

Winning-class probabilities must be finite and at least 0.5. For binary
predictions, the probability of plural is either the winning probability
(label 1) or its complement (label 0). Brier score and ten fixed confidence
bins (lower-inclusive, upper-exclusive except 1.0) use only probability-bearing
answered rows; confidence coverage and count are explicit. ECE is the weighted
absolute difference of observed accuracy and mean confidence per bin, weighted
by those probability-bearing rows. These scores are not calibrated by this
runner. A heuristic's unavailable scores are null, not fabricated probabilities.

Each nonempty strict accuracy has a descriptive 95% Wilson row-level interval;
the corresponding error bounds are inverted. Official examples contain
duplicates and overlapping cohorts, so these intervals are **not independent,
cluster-adjusted inference**. Do not compare overlapping bins as independent
samples or present them as corrected confidence intervals. The primary test
population and each attractor cohort retain their original row denominators.

## Stratification

- Attractors: files 0–5, each evaluated separately. No inferred attractor
  labels; no pooled denominator. See [verified cohort membership](attractor-subsets.md).
- Preamble length: whitespace-v1 token count, bins 1–5, 6–10, 11–20, 21+.
- Subject–verb distance: only a supplied typed annotation can define it.
  The subject index is zero-based in the whitespace-tokenized preamble;
  the target must be the next token. Distance is target index minus subject
  index, adjacent=1. Bins 1, 2–3, 4–7, 8+, unknown.
  The repository's official two-column agreement corpus does not provide
  these indices. Unknown is explicit; length and distance are never conflated.
  Annotated synthetic templates have their own source ID.
- Empty bins have zero support and null metrics. Missing fictional attractor
  files are marked missing, not treated as observed zero; missing or empty
  official partitions are errors.

## Fixture CLI

Use only a deliberately fictional workspace (256 rows/256 KiB per partition):
```sh
syntaxbench --project-root /path/to/fictional-workspace benchmark-fixture \
    --output /path/to/fictional-workspace/runs/fixture-report
```

This fits majority and logistic on the fixture train partition. The Python
fixture API also accepts local frozen classifiers and an independent synthetic
tagger. The output is a new directory containing aggregate-only
`benchmark.json`, `metrics.csv` and checksum-bound `receipt.json`.
Both primary partitions, each attractor cohort, and all length and distance
groups have metrics in CSV and JSON, including split status and row-level Wilson bounds;
per-class/calibration details are in JSON. The report records the installed package
source fingerprint and inference batch size.
No raw examples, labels by individual case, or model weights are written.

The hosted test constructs tiny real RNN, Keras LSTM and BERT models from
scratch on fictional data, alongside majority and an explicitly fictional
tagger. It executes the comparison and re-evaluates the exact restored RNN
checkpoint; rows and metrics reconcile. This is engineering evidence only.

## Official comparison API (not executed)

After explicit data and model-use authorization, a local matching pinned
archive, genuinely independent POS tagger plus reviewed asset, and frozen
checkpoint receipts for every declared seed:

```python
from pathlib import Path
from syntaxbench.benchmark import CheckpointRequest, run_official_comparison

requests = [
    CheckpointRequest("rnn", 7, Path("/approved/rnn-run")),
    CheckpointRequest("lstm", 7, Path("/approved/lstm-bundle")),
    CheckpointRequest("bert", 7, Path("/approved/bert-bundle")),
]
# independent_tagger is a caller-provided, independently versioned callable.
# No gold subject/target annotation or reference label may enter the tagger.
# Do not run until all rights and checkpoint gates have been met.
run_official_comparison(
    "/approved/workspace", requests, [7], "/approved/runs/benchmark",
    tagger=independent_tagger, tagger_id="approved-tagger-revision",
    tagger_asset="/approved/tagger-asset-manifest",
    confirm_authorized_data=True, confirm_authorized_models=True,
)
```

The runner rejects missing/duplicate family/seed combinations. It verifies
the existing pinned archive offline, binds all partition receipts to archival
bytes and will not tune any model on test. Majority fits only training;
nearest noun receives only the preamble. The RNN must have a successful
run receipt and matching validation-selected best checkpoint, and all three
trained families must carry exact official train/validation provenance and
matching seed. Bare historical LSTM weights fail this gate. A tagger asset
checksum records the provided artifact but does not independently establish
the callable's provenance; independent review is required. Existing data
rights, full checkpoint provenance across model families, an independent
tagger and compatible compute remain prerequisites. No release or official
benchmark claim follows from fixture tests.


The tracked [common experiment runner](experiments.md) supports RNN, native Keras LSTM and all three local encoders with source/config/epoch receipts. For official RNN/LSTM/BERT comparison, the adapter accepts a completed tracked run root, verifies exact source fingerprint, config, training/validation split receipts, checkpoint manifest and earliest maximal validation-selected epoch. Direct legacy BERT/LSTM bundles remain a separate compatibility path and do not imply this tracked selection protocol. Actual fixture runtime tests verify the adapter and rejection of fixture scope as official. No official training or benchmark scores were generated here.

See [official execution readiness](official-execution-readiness.md) for measured row workload, outstanding use/compute decisions and the bounded preflight plan. No official training was performed as part of this source/compute assessment.


## Bounded scoring and optional cohort-level recovery

The tracked runner scores model predictions in bounded batches (128 by default), including a single-use hashed streaming reader for the large official held-out split. Its consumed split bytes/count must match the verified archive; it does not allocate all held-out preambles or pad all LSTM inputs at once. The existing cohort benchmark already streams each split independently.

For a specifically authorized future official run, call the API with `resume_dir=Path("/approved/persistent/aggregate-journal")` and a separate, new final output path. The journal binds the exact installed source fingerprint, runtime metadata, ordered model IDs/seed/checkpoint hashes, POS tagger asset and identity, training/source receipts and batch size. Each fully completed model/split is atomically saved with a payload checksum and source count/hash. Restarting with an identical plan reuses only complete compatible aggregate receipts; changed source, batch/model/asset/runtime or tampered receipt is rejected. An interrupted **in-progress cohort is rerun from its beginning**, not resumed mid-row. One trusted writer and durable disk are required; hashes are integrity checks, not signatures or proof of licensing, tagger implementation or hardware equivalence. There are no per-record outputs, no official results or resource claims implied by the journal.

Synthetic tests simulate an interruption after a completed model/validation split, reuse completed aggregate receipts, and compare the resumed final output byte-for-byte with a fresh fixture run. They also demonstrate source/plan/receipt tampering and missing checkpoint identity refusal. This is engineering-only evidence.
