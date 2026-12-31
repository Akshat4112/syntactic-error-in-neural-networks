# Fixture-only model cards (draft, not weights publication)

These cards document tiny synthetic educational fixtures. They do not authorize any public model distribution, and no original research data is represented.

| Model | Input / output | Fixture provenance | Intended use and limits |
|---|---|---|---|
| Majority control | Preamble / canonical singular or plural | Label frequency on invented training rows, ties favor singular; algorithm revision shown | Sanity control; no probability score or attribution |
| Logistic classifier | Whitespace preamble / normalized binary probability | Seed 7, invented data, training-only count vocabulary, exact JSON manifest and source/run receipts | Test serialization, metrics and token OOV sensitivity; bag-of-words cannot capture order; uncalibrated scores |
| Vanilla RNN | Whitespace preamble / normalized binary probability | Seed 7, two CPU epochs, training-only vocabulary, validation-selected checkpoint, exact JSON manifest and source/run receipts | Test sequence model and OOV token sensitivity; rightmost truncation; tiny sample no generalization estimate |

Actual available checkpoint revision is the manifest SHA-256 shown in the local demo or run receipt, not a fixed claimed scientific result. Tracked Keras LSTM (train-only seeded Word2Vec, validation-selected native Keras safe-mode checkpoints) and BERT/DistilBERT/RoBERTa (trusted locally initialized tiny safetensors, continuous AdamW, seed/source digest) now have bounded tracked CPU runtime tests. They do not have approved published checkpoint model cards. Legacy direct LSTM/encoder provenance is separate. The fictional human report's scripted model is not a trained model. [Reproducibility protocol](reproducibility.md), [interpretability](interpretability.md), [dataset restrictions](dataset-cards.md).

Before publishing any model: identify authors/owners and source rights, exact base model identifier and license, training-data provenance and permitted scope, frozen model/hash, full measured evaluation and limitations, intended use and misuse risks, disclosure review, security checks and clean-download independent inference. None of these draft cards constitutes approval.
