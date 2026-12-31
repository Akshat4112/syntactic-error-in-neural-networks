# Private fictional agreement playground

This is a local engineering demonstrator, not an official benchmark, a deployed service, or published weights.
The fixture registry trains a tiny logistic classifier and (if CPU PyTorch is installed) an RNN on four invented preambles. It exports and reloads checksummed JSON checkpoints before offering inference. A deterministic majority control has no probability score. The selectable examples are separate invented templates; they are illustrative, not held-out efficacy evidence.

## Launch

Use a fresh Python 3.11 environment, separate from the canonical ML training environment:
```sh
python3.11 -m venv .venv-demo
source .venv-demo/bin/activate
pip install '.[demo]'
# Optional CPU recurrent models; this installs software, not external model weights.
pip install torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu
pip check
syntaxbench demo
```
Open http://127.0.0.1:7860 on the same computer. Stop with Ctrl+C. Gradio 6.34.0 requires a newer Hub dependency than pinned Transformers 4.40.2; do not combine the demo and ml extras. Encoders and legacy Keras LSTM are explicitly unavailable in this isolated demo. The full model API remains available in the separate ML profile.

To select an operator-approved, already-local supervised fictional fixture checkpoint instead of the generated one:
```sh
syntaxbench demo --allow-local-fixture-checkpoints \
  --checkpoint logistic <trusted-manifest-sha256> /absolute/path/to/fixture-bundle
```
Repeat for distinct supported kinds (logistic, rnn, gru, bilstm). Only trusted direct JSON classifier bundles with fixture training scope, exact expected manifest hash, matching file digest and bounded vocabulary and dimensions are loaded. The hashes demonstrate integrity, not origin or licensing; the operator must confirm source authorization. Missing, invalid and incompatible bundles are disabled with no optimistic score. Model selection never accepts paths or external model IDs from callers.

## Interpretation and privacy

- The app shows labels and uncalibrated winning-label probabilities or explicitly unavailable; do not interpret as calibrated confidence. Token scores are signed sensitivity to OOV masking with fixed predicted target, not a causal explanation.
- Reference labels are known only for the exact synthetic examples, separate from predictions. Other preambles have unknown references. Input limited to 1024 characters and 128 whitespace tokens.
- No uploads or file output components, no share tunnel, loopback-only host, disabled telemetry intent, run history, monitoring and MCP. Checkpoints generated in an ephemeral directory, with project directory, home and checkpoint directories blocked from file serving. The application is intended for a trusted local workstation; **do not enter confidential or original participant data**, expose its port, reverse proxy, or deploy it. It is not a hardened public service.
- Stacked labeled components and wrapped tables provide readable fields, signed numeric deltas and textual labels independent of color; dedicated CI checks a narrow browser viewport and focus. Native-device and assistive-technology certification are not claimed.
- Dedicated isolated-profile CI starts the actual CLI and requests inference using the local client, exercising known, custom and blank input.

## Deployment and checkpoint publication gate

Issue #72 remains open: approval of model and training-data rights, disclosure-safe model cards and independently verified scientific results; reviewed deployment/privacy/security policy, hosting and cost authorization; clean download at exact revision/hash; live inference/health and abuse controls. No model weights, human records or service have been published or deployed by this feature.
