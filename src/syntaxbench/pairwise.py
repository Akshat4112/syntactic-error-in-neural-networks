"""Causal language model grammatical continuation preference, not accuracy."""
from dataclasses import dataclass
import math

from .transformer import _source


@dataclass(frozen=True)
class Preference:
    correct_mean_log_probability: float
    incorrect_mean_log_probability: float
    correct_tokens: int
    incorrect_tokens: int
    outcome: str


class CausalPreferenceScorer:
    def __init__(self, model, tokenizer):
        self.model = model.eval()
        self.tokenizer = tokenizer

    @classmethod
    def load(cls, source, revision=None, allow_remote=False):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        path, provenance, source_args = _source(source, revision, allow_remote)
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=False, **source_args)
        model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=False,
                                                     use_safetensors=True, **source_args)
        if model.config.model_type != "gpt2":
            raise ValueError("Expected a GPT-2 causal checkpoint.")
        scorer = cls(model, tokenizer)
        scorer.provenance = provenance
        return scorer

    def _mean_log_probability(self, prefix, continuation):
        import torch

        if not isinstance(prefix, str) or not prefix.strip():
            raise ValueError("A nonempty prefix is required.")
        if not isinstance(continuation, str) or not continuation.strip():
            raise ValueError("A nonempty continuation is required.")
        # Tokenize concatenated text, not independently concatenated token IDs.
        prefix_ids = self.tokenizer.encode(prefix, add_special_tokens=False)
        full_ids = self.tokenizer.encode(prefix + continuation, add_special_tokens=False)
        if not prefix_ids or full_ids[:len(prefix_ids)] != prefix_ids or len(full_ids) <= len(prefix_ids):
            raise ValueError("Prefix/continuation token boundary changed; choose an aligned separator.")
        context_limit = self.model.config.n_positions
        if len(full_ids) > context_limit:
            raise ValueError("Pair exceeds model context; no silent truncation permitted.")
        ids = torch.tensor([full_ids], dtype=torch.long, device=next(self.model.parameters()).device)
        with torch.no_grad():
            logits = self.model(ids).logits[0, len(prefix_ids) - 1:-1]
            targets = ids[0, len(prefix_ids):]
            values = torch.log_softmax(logits, dim=-1).gather(1, targets[:, None])[:, 0]
        score = float(values.mean().item())
        if not math.isfinite(score):
            raise ValueError("Nonfinite continuation score.")
        return score, len(targets)

    def compare(self, prefix, correct, incorrect, tie_tolerance=1e-8):
        if not math.isfinite(tie_tolerance) or tie_tolerance < 0:
            raise ValueError("Tie tolerance must be finite and nonnegative.")
        correct_score, correct_n = self._mean_log_probability(prefix, correct)
        incorrect_score, incorrect_n = self._mean_log_probability(prefix, incorrect)
        delta = correct_score - incorrect_score
        outcome = "tie" if abs(delta) <= tie_tolerance else ("correct" if delta > 0 else "incorrect")
        return Preference(correct_score, incorrect_score, correct_n, incorrect_n, outcome)


class CausalSentenceScorer:
    """Full-sentence sum log probability conditioned on an explicit BOS token."""

    method = "causal-sentence-sum-bos-no-eos-v1"

    def __init__(self, model, tokenizer):
        self.model = model.eval()
        self.tokenizer = tokenizer
        bos = getattr(model.config, "bos_token_id", None)
        if type(bos) is not int or not 0 <= bos < model.config.vocab_size:
            raise ValueError("Full-sentence scoring requires an explicit model BOS token.")
        self.bos = bos

    def score(self, sentence):
        import torch

        if not isinstance(sentence, str) or not sentence.strip():
            raise ValueError("Expected nonempty sentence.")
        tokens = self.tokenizer.encode(sentence, add_special_tokens=False)
        if not tokens:
            raise ValueError("Sentence has no scoreable tokens.")
        ids = [self.bos] + tokens
        if len(ids) > self.model.config.n_positions:
            raise ValueError("Sentence exceeds context; no truncation.")
        encoded = torch.tensor([ids], dtype=torch.long, device=next(self.model.parameters()).device)
        with torch.no_grad():
            logits = self.model(encoded).logits[0, :-1]
            score = torch.log_softmax(logits, dim=-1).gather(1, encoded[0, 1:, None]).sum().item()
        if not math.isfinite(score):
            raise ValueError("Nonfinite full-sentence score.")
        return float(score)
