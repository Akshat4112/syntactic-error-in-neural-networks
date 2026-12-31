# Official benchmark execution readiness — not yet cleared

This is a planning document, not a result or a permission grant. No additional official Linzen archive was downloaded and no official model training or inference was undertaken in this review.

## Evidence and scope

The exact [pinned upstream README](https://github.com/TalLinzen/rnn_agreement/blob/0001b91aab94c0f834f354a04ed22ba15cefd8da/README.md) offers the source archive for academic use and requests citation. Its [LICENSE.md](https://github.com/TalLinzen/rnn_agreement/blob/0001b91aab94c0f834f354a04ed22ba15cefd8da/LICENSE.md) covers software and associated documentation under MIT, not a demonstrated corpus redistribution/weights grant. See [dataset cards](dataset-cards.md) for precise limitations. An explicit decision on private nonredistributive academic use, exact model/tokenizer/POS tagger source authorization and provenance is required before actual benchmark execution. No public raw data, weights, demo or results are authorized by this document.

## Known measured workload

The existing [checksum-verified archive CI](https://github.com/Akshat4112/syntactic-error-in-neural-networks/actions/runs/53028255987) reports 141,948 training rows (28,115 repeated rows), 15,772 validation rows (1,860 repeated rows) and 1,419,491 primary-test rows (403,048 repeated rows). The six separate [attractor cohorts](attractor-subsets.md) total 1,211,081 rows; they overlap the primary test and each other and must not be interpreted as a pooled independent population.

One model/seed evaluates 2,646,344 rows across validation, primary test and separate cohorts. A specified three-seed RNN/LSTM/BERT comparison plus two controls requires 29,109,784 row predictions (not unique items), in addition to training. This is a workload count, not a runtime estimate.

## Resource and protocol requirements

On 2026-12-31 the inspected cloud workspace reported nine CPUs, 9.7 GiB RAM (roughly 7.9 GiB available), 58 GiB free disk, no GPU device/Docker, Python 3.12.16/3.13 only and no installed Torch/TensorFlow/Transformers runtime. The canonical package requires Python 3.10/3.11. The connected environment inventory/attachment service was unavailable; no durable compatible runner has been verified. Hosted CI validates small CPU fixtures only; long jobs may consume repository Actions minutes and are not an approved durable benchmark location.

A release-quality private run requires:

1. Explicit owner decision for the identified academic nonredistributive use, source hashes and attribution; separate exact local pretrained encoder model/tokenizer and independent POS tagger authorization and provenance. Do not use any original human records until separately cleared.
2. Dedicated persistent workspace with canonical Python 3.11 dependencies, adequate disk, checkpoint manifests, CPU/GPU availability and owner-approved resource allocation. A CPU-only tracked Keras/encoder profile is verified on tiny fixtures; tracked accelerator support is not verified. Do not silently substitute different model families or hardware.
3. Before allocating the full workload, perform owner-approved bounded real-data resource validation, measuring throughput, peak RAM/VRAM, checkpoint size and failure/restart behavior without changing held-out model selection rules. Freeze seed list, configs, model/asset revisions and source hashes. No elapsed-time prediction without measurements.
4. Use the bounded held-out scorer and optional completed-cohort aggregate journal described in [benchmark protocol](benchmark-protocol.md), verified on fictional interruption/restart fixtures. The in-progress cohort must be rerun after an interruption. Persist checkpoint and completed cohort receipts on approved durable disk. Never mix official and fictional results.
5. Freeze selection on validation only, evaluate exact held-out partitions without adapting to test, audit duplicate/overlap caveats and report support and uncertainty. Keep all data/checkpoints/private results local until distribution permissions and release approval are separately established.

The [tracked experiments](experiments.md), [benchmark protocol](benchmark-protocol.md) and [fixture reproducibility](reproducibility.md) describe verified engineering, not actual full-data performance. Original study records require a separate authorization/schema/privacy gate. No resource purchase, hosting, weight download, publication or official model run was performed for this assessment.
