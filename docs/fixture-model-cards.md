# Fixture-only model cards (draft, not weights publication)

These cards document tiny synthetic educational fixtures. They do not authorize any public model distribution, and no original research data is represented.

| Model | Input / output | Fixture provenance | Intended use and limits |
|---|---|---|---|
| Majority control | Preamble / canonical singular or plural | Label frequency on invented training rows, ties favor singular; algorithm revision shown | Sanity control; no probability score or attribution |
| Logistic classifier | Whitespace preamble / normalized binary probability | Seed 7, invented data, training-only count vocabulary, exact JSON manifest and source/run receipts | Test serialization, metrics and token OOV sensitivity; bag-of-words cannot capture order; uncalibrated scores |
| Vanilla RNN | Whitespace preamble / normalized binary probability | Seed 7, two CPU epochs, training-only vocabulary, validation-selected checkpoint, exact JSON manifest and source/run receipts | Test sequence model and OOV token sensitivity; rightmost truncation; tiny sample no generalization estimate |

Actual available checkpoint revision is the manifest SHA-256 shown in the local demo or run receipt, not a fixed claimed scientific result. Other recurrent and encoder adapters have bounded model-runtime tests but no approved published checkpoint model card. Legacy LSTM provenance is separate. The fictional human report's scripted model is not a trained model. [Reproducibility protocol](reproducibility.md), [interpretability](interpretability.md), [dataset restrictions](dataset-cards.md).

Before publishing any model: identify authors/owners and source rights, exact base model identifier and license, training-data provenance and permitted scope, frozen model/hash, full measured evaluation and limitations, intended use and misuse risks, disclosure review, security checks and clean-download independent inference. None of these draft cards constitutes approval.
