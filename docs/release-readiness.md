# Release readiness: blocked

The software is under private development. A verified synthetic fixture run is not a license grant, an official scientific result, or authorization to deploy.

| Gate | State / required evidence |
|---|---|
| Engineering reproducibility | Fixture-only CLI, test suite, aggregate report and notebook can be regenerated; use the [reproducibility protocol](reproducibility.md). Require exact main/CI and post-merge evidence at release. |
| Code rights | Historical README claimed MIT, but no confirmed root license text or owner authorization. Review contribution and third-party rights; record approved license before adding LICENSE. |
| Data rights & privacy | Linzen archive redistribution rights unresolved; BLiMP review separate. Original human study identity, consent/use rights, schema, RT units, disclosure and historical tracked-data remediation unresolved. No raw human records read by the new workflow. [Dataset cards](dataset-cards.md). |
| Scientific results | Official matched checkpoints, benchmark and controlled analyses, original human comparisons and reproducibility receipts not yet available. No unsupported accuracy claims. |
| Models | Exact published weight permissions and independently verified clean-download inference absent; [fixture cards](fixture-model-cards.md) are not publication approval. |
| Demo/hosting | Local-only fictional Gradio verified; no public hosting or cost authorization. Deployment security, abuse prevention and privacy policy required. |
| Final repository audit | Historical tracked files and history have not been adjudicated for disclosure; current engineering commits contain no new original records. An owner-approved release audit and version decision are required. |

The initial source tree contains historical data, figures and references. Path inventory alone does not establish privacy or rights. No history rewrite, deletion, license grant, publication, paid hosting, version tag, or v1.0.0 action performed. The current development version remains unchanged.

The read-only gate verifies the synthetic suite and returns `ready_for_release: false`; its `--require-ready` flag fails closed. It does not interpret caller-provided approval flags as authorization and cannot publish anything.

```sh
syntaxbench release-readiness --suite runs/fictional-suite
syntaxbench release-readiness --suite runs/fictional-suite --require-ready
```

Deferred release work includes optional public demo, weight hosting and external model providers; official research and rights gates are required, not optional. Cite the [software repository](../CITATION.cff) provisionally; owner must confirm citation authorship and actual license metadata.
