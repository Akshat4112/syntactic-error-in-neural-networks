# Agreement minimal-pair benchmark (SYN-029)

## Upstream source and rights

[BLiMP official README at reviewed revision](https://github.com/alexwarstadt/blimp/blob/3e56b06fcabca9b30822fc66435fca6b1aa40bb1/README.md)
was checked on 2026-12-31. It identifies the generated minimal pairs and links
their CC BY 4.0 [license](https://creativecommons.org/licenses/by/4.0/).
Cite Alex Warstadt, Alicia Parrish, Haokun Liu, Anhad Mohananey, Wei Peng,
Sheng-Fu Wang, and Samuel R. Bowman (2020), *BLiMP: The Benchmark of Linguistic
Minimal Pairs for English*, TACL 8, 377–392,
[DOI 10.1162/tacl_a_00321](https://doi.org/10.1162/tacl_a_00321).
Preserve attribution, license notice, source/revision, and indicate any
modifications; this license does not establish rights for other training
corpora or model weights.

The loader selects six subject–verb agreement paradigms only:
regular and irregular plural subject–verb agreement (1 and 2),
distractor agreement with relational nouns and relative clauses. Exact file
sizes and Git blob identities are pinned from the
[reviewed upstream tree](https://github.com/alexwarstadt/blimp/tree/3e56b06fcabca9b30822fc66435fca6b1aa40bb1/data).
The source files themselves have **not** been fetched or copied into this
repository. A caller must explicitly authorize the intended use and provide
the reviewed local file. The loader verifies byte length, Git blob identity,
1000 distinct pair IDs and the expected paradigm, and records consumed file
SHA-256. No download is part of the loader.

## Scoring and leakage

The full-sentence causal implementation scores the **sum** of conditional
token log-probabilities with an explicit BOS and no EOS. It rejects overlong
inputs rather than truncating, and scores both sentences separately in lexicographic text order with a
stateless scorer.
This explicit method is not claimed to reproduce a particular original
BLiMP tokenizer/model/evaluation configuration. Record the scorer method,
revision and checksum, and report grammatical preference rate separately
from preamble binary classification accuracy. Ties remain in the denominator
as ties (no half credit). No grammar labels or pair IDs are passed to the
sentence scorer.

```python
from syntaxbench.minimal_pairs import load_blimp_agreement, leakage_report, score_minimal_pairs
from syntaxbench.pairwise import CausalPreferenceScorer, CausalSentenceScorer
# Only with authorized local source bytes / model:
pairs, receipt = load_blimp_agreement("/approved/blimp",
                                      "distractor_agreement_relational_noun",
                                      confirm_authorized_data=True)
# training_preambles must be the actual authorized training partition.
leakage = leakage_report(pairs, training_preambles)
assert leakage["pairs_with_training_exact_sentence"] == 0
assert leakage["pairs_with_training_strict_sentence_prefix"] == 0
assert leakage["normalized_duplicate_pairs"] == 0
assert leakage["sentence_good_bad_role_overlap"] == 0
causal = CausalPreferenceScorer.load("/approved/gpt2-local")
scorer = CausalSentenceScorer(causal.model, causal.tokenizer)
result = score_minimal_pairs(pairs, scorer.score)
```

The leakage audit normalizes Unicode case and whitespace and counts exact
sentences, strict training-preamble prefixes, duplicate pair IDs/contents
and cross-role overlap. It never outputs raw sentences. A nonzero overlap
requires explicit analysis before reporting independent evaluation; these
checks cannot establish pretrained model absence of contamination or detect
near-paraphrases. The example deliberately fails closed if exact/prefix
overlap occurs.

Synthetic contrast construction is separate: eight original deterministic
template cases vary subject number and distractor number independently,
with explicit canonical labels and subject position. These limited templates
illustrate subject/distractor counterfactual behavior; they are not an
annotator or general grammatical transformation engine. The fixture tests
verify template structure, label invariance under distractor changes, label changes under
subject swaps, score ties, multi-token scoring and a fabricated pinned-file
roundtrip. Real BLiMP ingestion and scores have not been run.
