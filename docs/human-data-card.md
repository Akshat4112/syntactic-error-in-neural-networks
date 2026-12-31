# Human behavioral data card: blocked (SYN-031–035)

## Original study: no authorization or schema verified

The historical repository refers to SPEEDED_RSVP, SPEEDED_SPR and UNSPEEDED
datasets and derived CSVs. The file names identify historical categories only:
they do not establish the study, corresponding experimental measures, units,
participant/item keys, response meanings, exclusion procedures, or use rights.
No original records, headers, participant IDs, reaction times or derived
outputs were opened for this implementation.

**Original behavioral data use remains blocked.** The active legacy
evaluate command and evaluation constructor now fail before reading any
file or model. They no longer automatically read human data or write per-row
predictions. The historical tracked files and prior Git history are not
changed by this work. Their redistribution authorization and appropriate
owner-led retention/remediation remain unresolved; the repository must not
claim their release readiness or that previous exposure was removed.

Before any actual study ingestion, require:
- an authoritative study citation, source revision/file digests and original
  data dictionary, including task labels and whether responses represent
  correctness, judgments, reading measures or another behavioral variable;
- documented consent/collection conditions and license or explicit data-use
  permission for the specific intended analysis;
- verified participant, item, condition, repeated-trial keys and annotation
  mapping, paradigm-specific units/measures and prespecified exclusion rules;
- a private approved workspace, approved output disclosure policy, minimum
  group-cell thresholds and review of aggregate publication/redistribution;
- an independently reviewed adapter for that actual schema. No automatic
  interpretation of filenames/columns, no implicit real-data fallback.

The normalized schema in this PR deliberately supports only bounded **fictional
in-memory** study records; it has no actual human-study file loader or override.
If original provenance is confirmed in future, adapt and review the private
source separately rather than weakening fixture scope. Do not copy raw records
to public PRs, logs, notebooks, artifacts or reports.

## Fictional engineering study (not the original study)

The artificial source syntaxbench-fictional-study-v1 is generated locally by
the test and demo code. Three deliberately distinct **fictional** paradigms
have independent conditions and explicit synthetic measures. These are not
assertions about the original experimental design.

Each item has (paradigm, condition, item_id) as a unique key, a fictional
preamble and canonical grammatical target (0 singular, 1 plural). Each trial
has the item key plus an artificial participant key and positive repeated-trial
index. Missing/duplicate references or conflicting grammatical targets for the
same preamble fail closed. Human binary response is separately represented
(0/1/missing), not a synonym for model correctness. The fixture accepts at
most 128 items and 4096 trials, with reserved fictional identifiers and
bounded preambles. Original study scope is rejected before inspecting
record iterables.

Model inference receives only exact unique preamble strings. Condition,
item/trial IDs, participant, target and human observations are not passed.
The prediction cardinality/model ID, canonical label/probability contract and
the item/trial join are checked. Item-level model accuracy is reported
separately from eligible human-trial accuracy, answered human accuracy and
equal-item/equal-participant human accuracy. Repeated trials are retained;
model predictions are not duplicated into a trial-level accuracy denominator.

## Reaction time and exclusions

Each artificial paradigm declares one named RT measure, unit and inclusive
millisecond bounds, or explicitly no applicable time measure. Seconds are
converted to ms only within that paradigm; unrelated RT measures are never
pooled. Protocol exclusion, missing value, malformed/nonfinite/nonpositive
value, out-of-range value, and optional correct-response filtering are
mutually exclusive RT exclusion reasons (in that order). Every trial remains
in the audit denominator. For the no-RT paradigm, every trial is marked
not-applicable.

Report raw included-trial mean, median and IQR in ms; for associations,
average repeats within participant × item and average participant means
within item. Report all counts and exclusions before summary statistics.
Model gold-target probability is an uncalibrated probability, not a human
judgment or an observed reaction time.

## Exploratory associations and uncertainty

For each paradigm × condition and each applicable outcome, compute Pearson
r between the frozen model's gold-target probability and equal-participant
human item means (binary response correctness or RT). Unavailable model
probability, missing human observations, insufficient items/participants and
constant vectors are explicit, not replaced with zeros.

Crossed item/participant bootstrap resamples both item and participant
clusters independently with replacement after aggregating repeated trials.
Sparse draws lacking enough valid items are omitted; report requested and
valid draws, and only return a percentile 95% interval with sufficient valid
draws. The permutation test shuffles model scores across items within a
declared condition, uses a two-sided absolute-correlation statistic and plus-one
Monte Carlo p-value. Holm-adjust available p-values across the declared family
of groups and outcomes; null stays null. These tests are exploratory,
conditional on the fixed model and the exchangeability assumptions. They do
not establish participant-population inference, a causal relationship or a
mixed-effects analysis of the unresolved original study.

## Aggregate-only fixture report

```sh
syntaxbench human-fixture --output /path/to/fictional-runs/human-report
```

The generated demo uses original template preambles, deterministic fabricated
binary responses and timings, and **scripted** probabilities by construction.
It is not a trained model evaluation, not a human study, and not scientific
evidence of an effect. Six fixture paradigm/condition groups illustrate the
pipeline (36 items, 360 repeated trials, 12 unique preamble inputs).

Outputs: aggregate JSON, CSV, Markdown summary and checksum receipt only.
The report binds the artificial design, canonical fixture analysis inputs
(invalid RTs represented by category/type), installed source fingerprint,
seed, resampling policy, counts and limitations. The report never outputs
individual participant/item IDs, raw preambles, trial rows, per-item predictions
or participant-level results. The output directory must be new and outside
historical human-data directories. A future real-data report requires
independent disclosure review and genuine source rights; this fixture does not
grant permission.

Validation includes exact reference/join cardinality, duplicate/repeat keys,
blocked source access, known RT and statistics, missing/constant values,
crossed bootstrap reproducibility, Holm adjustment, aggregate denominator
reconciliation and byte-identical regeneration from the fictional fixture.
