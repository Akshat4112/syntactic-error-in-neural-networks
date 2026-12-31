# Syntactic Agreement in Neural Networks

**A controlled research framework for subject–verb number agreement.** Can a neural network predict the grammatical number of an upcoming verb when intervening nouns disagree with the subject?

> **Research status:** experimental engineering infrastructure. No verified official multi-model benchmark results or original human behavioral results are available from the active pipeline. All runnable examples below use original, invented synthetic fixtures. Public release and checkpoint redistribution remain gated.

## Research question

Consider “the key to the **cabinets** …”. The intervening plural noun is an agreement attractor; the grammatical target is singular (*is*, not *are*). The task predicts **singular (0)** or **plural (1)** from the preamble alone. We investigate model behavior as attractors, preamble length and annotated subject distance vary, then compare with controlled minimal pairs and, only once authorization is established, human behavioral patterns.

The workflow builds on [Linzen, Dupoux & Goldberg (2016)](https://aclanthology.org/Q16-1037/) and the [BLiMP benchmark](https://doi.org/10.1162/tacl_a_00321). The experiments measure a narrow agreement task, not broad syntactic competence.

## What is implemented

| Capability | Verified engineering scope |
|---|---|
| Baselines | Majority, independent POS nearest-noun protocol, logistic regression |
| Recurrent models | RNN, GRU, BiLSTM checksummed JSON and tracked Keras LSTM safe-mode inference checkpoints |
| Encoders | BERT, DistilBERT, RoBERTa tracked validation-selected local safetensors and separately verified direct trainer |
| Evaluation | Unified accuracy/coverage, per-class confusion, macro F1, balanced accuracy, probability metrics, cohort receipts |
| Interpretability | Model-aligned token occlusion, transformer gradient × input and controlled template perturbations |
| Human-model protocol | Invented repeated-trial data, separate correctness and RT analysis; original study ingestion blocked |
| Reproducibility | Immutable epoch receipts, validation-selected best checkpoint, fixture reports and executed notebook |
| Local demo | Verified tiny logistic and optional CPU RNN, reference labels, model comparison and token sensitivity |

```mermaid
flowchart TD
    A["Invented fixture or separately authorized data"] --> B["Train · validation · held-out test"]
    B --> C["Fit tokenizer and model on training only"]
    C --> D["Freeze selected checkpoint + manifest"]
    D --> E["Canonical predictions and cohort metrics"]
    E --> F["Verified aggregate receipts"]
    D --> G["Local attribution and perturbations"]
    F --> H["Figures · notebook · local dashboard"]
    G --> H
    H --> I["Release review: unresolved gates block publication"]
```

## Quick start: reproduce the fictional pipeline

Use Python 3.10 or 3.11 on Linux. For CPU-only development, in a fresh environment:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -c requirements/maintenance-constraints.txt torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c requirements/maintenance-constraints.txt '.[dev,ml,notebook]'
python -m pip check
syntaxbench --help
syntaxbench fixture-suite --output runs/fictional-suite
syntaxbench release-readiness --suite runs/fictional-suite
```

The output path must be new. No external model weights, original datasets or participant records are required. The generated benchmark, human fixture, perturbation report, model checkpoint, six plots and dashboard are checksummed in `suite-receipt.json`. Open the locally generated `report/research-report.md` and `report/dashboard.html` inside the suite.

For a tiny two-epoch CPU RNN comparison rather than the single-fit logistic exercise:

```sh
syntaxbench fixture-suite --output runs/fictional-rnn --recurrent
```

See the [reproducibility protocol](docs/reproducibility.md) and [clean executable notebook](notebooks/fixture-reproducibility.ipynb). Run the notebook validation with:

```sh
python -m pytest -q tests/test_release_notebook.py
```

These are direct dependency pins plus a small tested maintenance constraint subset, not a fully transitive lock. See [dependency profiles](docs/dependencies.md) and [official execution readiness](docs/official-execution-readiness.md).

## Results: evidence and boundaries

| Evidence | Status |
|---|---|
| Fictional four-example primary test | Majority control is 2/4 by fixture construction; the actual classifier score is generated and verified, not presented as an official finding. |
| Tiny end-to-end checkpoint and metric integration | Supported model families have bounded runtime tests; fixture scope recorded in the artifacts. |
| Official Linzen / BLiMP matched model experiments | **Not yet verified.** [Six-file BLiMP source integrity](docs/blimp-source-integrity.json) and pinned Linzen archive integrity are distinct from model efficacy. |
| Original human behavioral comparison | **Blocked** on original study identification, usage/consent rights, schema and disclosure review. |
| Public model/demo release | **Not authorized or verified.** |

Legacy reported validation percentages lack matched run receipts and are deliberately not reproduced here as results. The [benchmark protocol](docs/benchmark-protocol.md) specifies split boundaries, denominator handling and calibration semantics. See [minimal pairs](docs/minimal-pairs.md), [interpretability](docs/interpretability.md), and [research-report generation](docs/research-report.md).

## Local interactive playground

A separate private Gradio environment is required because the current Gradio dependency stack conflicts with the canonical ML Transformers pin.

```sh
python3.11 -m venv .venv-demo
source .venv-demo/bin/activate
python -m pip install -c requirements/maintenance-constraints.txt '.[demo]'
syntaxbench demo
```

Open `http://127.0.0.1:7860` on your own machine. It uses actual tiny fictional checkpoints, not a remote inference service. Model revision and availability are visible; winning-label probability is uncalibrated. Signed token sensitivity is not a causal explanation. Do not enter confidential data or expose the port. [Demo instructions and limits](docs/private-demo.md).

## Testing and methodology

```sh
python -m pytest tests/
flake8 . --ignore=E501 --max-line-length=120
```

Canonical CI tests Python 3.10 and 3.11, package installation and entry points. Independent demo CI verifies a compatible local Gradio and CPU runtime using actual HTTP inference and browser interaction. Notebook CI executes clean cells and verifies generated receipts. These are engineering checks; official full-run results need separately authorized data and verified run profiles.

| Reference | Contents |
|---|---|
| [Dataset cards](docs/dataset-cards.md) · [official splits](docs/official-splits.md) · [attractors](docs/attractor-subsets.md) | Provenance, rights, split boundaries |
| [Experiments](docs/experiments.md) · [supervised models](docs/supervised-baselines.md) · [transformers](docs/transformers.md) | Training, selection and local inference |
| [Human data card](docs/human-data-card.md) | Restricted original study and fictional protocol |
| [Fixture model cards](docs/fixture-model-cards.md) | Intended uses, provenance, scope and limitations |
| [Changelog](CHANGELOG.md) · [release readiness](docs/release-readiness.md) | Verified changes and unresolved approvals |

## Citation and licensing

Cite the [project repository metadata](CITATION.cff) when referring to the software, and separately cite the original research and datasets. Project citation maintainers and actual software license require owner review. The previous README claimed MIT without a confirmed root LICENSE; **no new license grant is made here**. Data and model redistribution rights are separate. See [rights and release status](docs/release-readiness.md).
