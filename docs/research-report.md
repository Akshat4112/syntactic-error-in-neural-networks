# Verified local fixture plots/dashboard/report (SYN-038–040)

The report generator accepts only fictional benchmark and human aggregate
receipts and completed fictional supervised run manifests. It verifies
checksums, scopes, CSV/JSON reconciliation, confusion/support and
calibration counts, group totals, checkpoint manifest receipts and
validation-selected best/last ordering. It never loads an original data
partition or a checkpoint's model weights during report rendering.
Verified official benchmark results are not available and are explicitly
not accepted by this fixture-only command.

Create an isolated workspace with artificial agreement examples:

```sh
work=$(mktemp -d)
mkdir -p "$work/data/rnn_agr_simple"
printf 'VBZ\tthe dog\nVBP\tthe dogs\n' > "$work/data/rnn_agr_simple/numpred.train"
printf 'VBZ\ta bird\nVBP\ttwo birds\n' > "$work/data/rnn_agr_simple/numpred.val"
printf 'VBZ\tthe pilot\nVBP\tthe pilots\n' > "$work/data/rnn_agr_simple/numpred.test"
# Optional synthetic attractor cohort files (missing/empty recorded explicitly):
printf 'VBZ\tthe pilot\n' > "$work/data/rnn_agr_simple/numpred.test.0"
syntaxbench --project-root "$work" benchmark-fixture --output "$work/runs/benchmark"
syntaxbench --project-root "$work" experiment --config configs/fixture-rnn.json
syntaxbench human-fixture --output "$work/runs/human"
# Substitute the exact printed experiment run directory:
syntaxbench research-fixture --benchmark "$work/runs/benchmark" \
    --human "$work/runs/human" --learning "$work/runs/<run-id>" \
    --output "$work/runs/research-pack"
```

All artifacts are new local outputs:
- source-ledger.json with exact input receipt, JSON payload and source-code
  SHA-256 values, plus run ID/config hash where applicable;
- research-report.md, aggregate tables and methods, limitations, links and
  scientific references; missing inputs/metrics stay explicitly unavailable;
- figures/attractors.svg: strict fixture accuracy and descriptive row-level
  Wilson intervals, with cohort Ns and missing status;
- figures/confusion.svg: labeled true and predicted number plus abstentions;
- figures/length.svg: whitespace bins and denominators;
- figures/calibration.svg: probability-bearing confidence bins and Ns,
  qualitative reference diagonal; unavailable scores omitted, not invented;
- figures/learning.svg: recorded validation metric vs epoch and best-epoch
  marker, real run ID and validation N. Unrecorded training loss is not plotted;
- figures/human-alignment.svg: fictional group correlations and available
  crossed-bootstrap intervals, sample counts; no original participant data;
- dashboard.html: local standalone aggregate-only error and condition analysis,
  model/split/group/bin filters, separate fictional paradigm/condition
  filters, no overlapping cohort pooling, no network load, raw examples,
  account or deployment;
- receipt.json: all generated artifact SHA-256 values and generator source hash.

Human and learning inputs are optional; missing input sections are marked
unavailable and the corresponding figures are not fabricated. New artifact
outputs must be outside historical human-study directories.

The dashboard uses native labeled controls, visible keyboard focus,
announced result counts, scoped headers/captions, scrollable tables, empty
states, safe text insertion and a static no-JavaScript fallback. Tests run
the embedded JavaScript filter logic using Node, verify aggregate totals
and structural accessibility landmarks, and validate absence of external
script loads. A separate optional smoke runs actual filter events, empty state,
condition filtering, focus and live status in an existing Chromium-family
browser only; it skips explicitly if no runnable browser is installed. No
browser downloads are performed. This is not native-device or screen-reader
certification.

Figure tests regenerate actual SVGs from fictional inference and training
receipts, verify visible fixture/source labels, compare generated Markdown
tables with aggregate inputs, check exact source/asset hashes, and reject
tampered or mismatched reports. All figures remain local generated fixtures,
not committed or advertised as official research results. Actual original
data use, full research measurements and publication remain separately gated.
