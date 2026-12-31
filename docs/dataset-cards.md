# Dataset cards and usage restrictions

Reviewed 2026-11-22; source-rights clarification and BLiMP integrity audit 2026-12-31. This document records provenance, not a grant of rights.

## Linzen agreement benchmark

Source: [upstream README at pinned revision](https://github.com/TalLinzen/rnn_agreement/blob/0001b91aab94c0f834f354a04ed22ba15cefd8da/README.md). The authors describe a simple dependency dataset and request academic citation. Cite Tal Linzen, Emmanuel Dupoux and Yoav Goldberg (2016), *Assessing the Ability of LSTMs to Learn Syntax-Sensitive Dependencies*, TACL 4, 521–535, [paper](https://aclanthology.org/Q16-1037/).

- Origin: parsed Wikipedia dependencies; English subject–verb number prediction from a preamble.
- Archive: https://tallinzen.net/media/rnn_agreement/rnn_agr_simple.tar.gz
- SHA-256: `3e0e0c194696dc53378791ac9a75a35d134f4de0dc9253de7cc0a5c8e48b3142` (see `src/syntaxbench/fetch.py`; measured in [fetch verification](https://github.com/Akshat4112/syntactic-error-in-neural-networks/actions/runs/44922540789)).
- Official files: numpred.train, numpred.val, numpred.test and numpred.test.0 through numpred.test.5; labels VBZ = 0, VBP = 1. Fit preprocessing on train only, tune on validation, report held-out test separately. See [attractor subsets](attractor-subsets.md) for measured denominators and overlapping records; do not pool overlapping cohorts as unique observations.
- Existing integrity CI has verified the pinned archive and aggregate counts. Any further acquisition or training requires an explicit approved use decision and compatible compute. Preserve raw files separately from derived outputs; do not commit newly downloaded records.

### Terms and limitations

The exact pinned upstream [LICENSE.md](https://github.com/TalLinzen/rnn_agreement/blob/0001b91aab94c0f834f354a04ed22ba15cefd8da/LICENSE.md) contains MIT terms for software and associated documentation. The previously checked filename LICENSE was not the actual LICENSE.md. The pinned README offers the simple dependency archive to researchers and requests citation for academic use of the data/code, providing evidence of intended academic analysis. It is not a blanket grant to redistribute the corpus or resulting checkpoints. Wikipedia text has its own attribution and share-alike requirements; exact original article and revision provenance of the archive remains unverified (see [Wikimedia's reuse guidance](https://foundation.wikimedia.org/wiki/Legal:Wikimedia_Developer_App_Guidelines/en)). The 2016 paper's CC BY 4.0 license covers the publication, not automatically the archive. A private, nonredistributive academic benchmark could be considered following an explicit owner use decision, verified source provenance and compatible resources; no further official-data acquisition/training has been authorized here. Redistribution of raw/derived data and publication of weights remain **unresolved**. The parent project's own software license is independent of the upstream MIT file. Existing tracked copies do not establish authorization; review them before release. See [official execution readiness](official-execution-readiness.md).

This benchmark measures a specific binary agreement task, not general grammatical competence. Record overlap and imbalance, and distinguish official primary test results from cohort results and smoke runs.

## Human behavioral data (restricted; not cleared)

The existing repository refers to SPEEDED_RSVP, SPEEDED_SPR and UNSPEEDED paradigms under `data/human_behavior_data/`. Original study citation, collection conditions, consent, license, participant/item schema, units and redistribution rights have not been established in this review. Do not infer these from filenames. Do not redistribute, train or evaluate against these records until the owner supplies authoritative study documentation and permission for the intended use (SYN-031). Do not expose raw participant identifiers, rows or reaction times in logs, demos or reports.

After clearance, distinguish grammatical target, human correctness and model prediction; verify participant/item keys, repeated trials, units and exclusions. Publish only permitted aggregate statistics, with uncertainty and disclosure review. Keep private input outside public artifacts.

## Software and release gate

The historical project README asserted MIT, but a root LICENSE request on main returned 404 during this review. Confirm authorization and the actual license text in SYN-049 rather than treating the claim as verified. This documentation does not relicense existing material. SYN-010 documents unresolved restrictions; SYN-031, SYN-045 and SYN-049 must enforce relevant permission gates before human-data analysis, checkpoint publication or release.

## BLiMP subject–verb agreement extension

The [minimal-pair protocol](minimal-pairs.md) records the source's CC BY 4.0 notice, citation, pinned revision and file identities. Explicitly approved retrieval of six licensed files at the pinned revision was verified by the actual local loader (6,000 pairs). Only the [aggregate integrity receipt](blimp-source-integrity.json) is in this repository; no raw BLiMP files were copied here and no actual model scoring/official training leakage was measured. Separate model/data authorization remains required.

See the [blocked human data card and fictional analysis protocol](human-data-card.md). The legacy evaluator now fails closed before any file access. Historical tracked records are unchanged and publication/remediation remains unresolved.
