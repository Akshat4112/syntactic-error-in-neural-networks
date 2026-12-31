# Bounded agreement model interpretation (SYN-036–037)

This module explains a local model on a caller-supplied, allowed preamble. The
tests use artificial model fixtures; the original benchmark and behavioral
corpora are not read. No protected/historical human study text may be passed
until independently authorized. The module does not load external models or
datasets, write raw attributions to disk, or assert model effectiveness.

```python
from syntaxbench.attribution import explain
from syntaxbench.artifacts import load_classifier_bundle

model = load_classifier_bundle("models/trusted-local-rnn", "rnn")
result = explain(model, "the dog near the gates", target=0)
print(result)
```

The target is a fixed canonical class (0 singular, 1 plural); if omitted it
is the original model prediction. All probability occlusion scores are
original fixed-target probability minus perturbed fixed-target probability.
Signed values and character offsets are preserved; an increase in target
probability on masking gives a negative score. Scores are sensitivity
measurements, **not causal explanations, calibrated confidence or grammar
proof**; the specific occlusion intervention matters.

- Logistic: replace exactly one whitespace token occurrence with a token
  outside the fitted count vocabulary.
- RNN, GRU, BiLSTM: aligned encoded whitespace token replaced with OOV ID 1,
  preserving sequence length, packing and padding. Tokens dropped by the
  original truncation are explicitly unscored.
- Keras LSTM: reconstruct supported token offsets from the fitted tokenizer's
  filter/lower/split rules, verify the exact encoded token sequence, replace
  an aligned token with OOV, and preserve the original right truncation
  and post-padding. Unsupported/ambiguous character alignment fails closed.
- Fast-tokenizer transformer encoders: use exact returned subword offsets
  and special-token masks. Mask one subword with MASK or UNK; associate
  the raw character span with overlapping whitespace word indices. Original
  input spans with no represented subword are explicitly unscored. No
  additive whole-word or causal claim is inferred by summing subword scores.

For encoder models only, a separate local method
`explain(model, preamble, method="gradient-x-input", target=1)` computes
the signed sum of input-embedding components times the gradient of the
fixed target **logit**. Direct ID and embedding forward predictions must
match; autograd only requests an input gradient and no parameter update.
Gradient/logit and occlusion/probability units are not directly comparable.

All encoders use the original trained model tokenizer and truncation.
The implementation caps the caller-supplied preamble and scored token
count; it refuses unsupported model/tokenizer alignments rather than inventing
scores. Tests exercise actual tiny neural modules including WordPiece
subword splitting, aligned Keras punctuation, recurrent truncation,
logistic feature masking, and transformer gradient shape/finite scores
with no parameter gradients accumulated.

## Controlled artificial perturbations

```sh
syntaxbench perturbation-fixture --output runs/fictional-perturbation
```

The pre-existing original template corpus varies subject and distractor number
independently. The evaluator forms four subject-number swap pairs and four
distractor-number swap pairs, checks exact changed token indices, grammatical
target/continuation invariance or reversal, and executes a predictor with
only fictional preambles. It reports predicted label flips, abstention pairs,
expected behavior (subject should flip, distractor should remain unchanged),
both-correct counts, fixed original-target probability deltas and separate
gold-target probability deltas. Unavailable probabilities are null with
explicit denominators. A pair with any abstention remains in the strict
denominator rather than being silently counted correct.

The CLI fits a tiny logistic classifier on separately written artificial
preambles and outputs a checksum-bound fictional perturbation report. This
is a controlled engineering fixture, not evidence about the real benchmark.
Paired template rules are structurally validated; this is not a general
natural-language grammar correction or automatic grammatical validator.
