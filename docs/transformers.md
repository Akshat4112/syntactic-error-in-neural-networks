# Encoder and causal agreement models (SYN-016–020)

The encoder CLI no longer executes recurrent Word2Vec preparation. BERT,
DistilBERT and RoBERTa use the same raw preamble and canonical target mapping
(0 singular, 1 plural), dynamic batch padding, and local checkpoint tokenizer.
The default CPU path is for fixture development. Give it a trusted *new*
local checkpoint directory (with safetensors weights and tokenizer), e.g.:

```sh
syntaxbench --project-root /path/to/fixture train --model bert \
    --source /path/to/trusted-tiny-bert --epochs 1 --max-length 32
```

For every encoder, the output bundle stores model and tokenizer, separate
validation/test accuracy and counts, exact source file hashes or a remote
revision, requested training configuration, parameter count and SHA-256
of each primary split. A new output directory is required. Model checkpoints
are saved as safetensors; no remote code is loaded. The source must have
an appropriate classification head or compatible base weights; mismatched
weight shapes are errors. Remote access is off by default and requires
`--allow-remote-model --revision <immutable-40-hex-commit>`.
Do not use these options without permission for the chosen model and data.

The fixture flag is only for deliberately fictional input, bounded to 256 rows
and 256 KiB per partition; it never establishes official benchmark identity.
Do not point the default fixture command at the tracked historical data. For real approved source data, explicitly use
`--data-scope official-splits --confirm-authorized-data` after establishing
rights and verifying the pinned upstream archive locally. The training path
checks the existing archive offline and verifies its extracted file tree.
We do not claim official benchmark scores here. Tune only on validation;
test is scored once after training. The seed and CPU deterministic setting
are recorded, not a guarantee of equivalence across hardware and libraries.

```python
from syntaxbench.transformer import load_encoder
from syntaxbench.prediction import Predictor
model = load_encoder("models/training_model_bert_full_data", "bert")
print(Predictor(model, "bert-local-run").predict(["the cats"]))
```

The `Predictor` adapter uses explicit caller-supplied model IDs and ordered
binary probabilities, or scalar labels/abstentions from deterministic
baselines. Probabilities are uncalibrated; heuristic confidence is unavailable.
No raw human behavioral data should be used until SYN-031 is cleared.

## GPT-2 pairwise grammatical preference

```python
from syntaxbench.pairwise import CausalPreferenceScorer
scorer = CausalPreferenceScorer.load("/path/to/trusted-local-gpt2")
print(scorer.compare("the dogs", " are happy", " is happy"))
```

The scorer checks concatenated tokenization to prevent invalid token boundary
comparisons. It rejects overlong examples rather than silently truncating,
scores every continuation token by autoregressive mean log probability, and
records the two token counts and tie/correct/incorrect outcome. The caller
must supply a meaningful labelled minimal pair. Preference is distinct from
classifier accuracy and no benchmark score is asserted.

Tests construct tiny offline BERT, DistilBERT, RoBERTa and GPT-2 models from
scratch on artificial inputs to exercise actual training and reloading.
`python -m pytest -v tests/test_transformer_runtime.py tests/test_prediction.py`.
