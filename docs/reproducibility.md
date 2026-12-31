# Fictional reproducibility protocol

The active pipeline contains engineering verification, not completed official research. The `fixture-suite` command constructs its own small invented agreement dataset under a new workspace, fits the model, saves immutable checkpoints, restores the validation-selected model, compares canonical predictions, generates artificial human and perturbation receipts, then produces the six research SVGs, Markdown report and local HTML dashboard. It verifies artifact SHA-256 values and reconciles the aggregate inputs and checkpoint receipt. No original archive or human data is accessed by this path.

## Run and inspect

In the [README canonical Linux ML environment](../README.md#quick-start-reproduce-the-fictional-pipeline):

```sh
syntaxbench fixture-suite --output runs/fictional-suite
syntaxbench release-readiness --suite runs/fictional-suite
syntaxbench fixture-suite --output runs/fictional-rnn --recurrent
python -m pytest -q tests/test_release_notebook.py
```

Each output path must be new. The default is one-fit logistic regression; the recurrent profile uses a two-epoch CPU RNN, and compares majority/logistic/RNN. The official archive verifier is separate; its success does not imply official research results.

The [fixture notebook](../notebooks/fixture-reproducibility.ipynb) contains no stored outputs, credentials, data dumps, or participant identifiers. It executes in a clean Python kernel on new generated fictional files. The executed notebook and output files stay local; reruns use a new temporary directory unless a fresh output location is supplied. Inspect the generated `report/research-report.md`, `report/dashboard.html`, `report/figures/*.svg`, `benchmark/metrics.csv`, and `suite-receipt.json`. A successful run demonstrates only the controlled fixture workflow; file hashes prove integrity, not origin, licensing, or external authenticity.

Run `syntaxbench release-readiness --suite runs/fictional-suite --require-ready` for the release gate: it deliberately exits nonzero while unresolved approvals and official evidence remain. See [release readiness](release-readiness.md).
