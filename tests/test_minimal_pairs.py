import hashlib
import json

import pytest

from syntaxbench import minimal_pairs as mp


def test_pinned_local_loader_and_license_gate(tmp_path, monkeypatch):
    folder = tmp_path / "data"
    folder.mkdir()
    paradigm = "fictional"
    path = folder / f"{paradigm}.jsonl"
    raw = "".join(json.dumps({"UID": paradigm, "pairID": str(i),
                              "sentence_good": f"Fictional robot {i} is ready.",
                              "sentence_bad": f"Fictional robot {i} are ready."}) + "\n"
                  for i in range(1000)).encode()
    path.write_bytes(raw)
    # Pin a fabricated fixture only; real corpus bytes are never downloaded.
    fixture_blob = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    monkeypatch.setitem(mp.BLIMP_PINS, paradigm, {"bytes": len(raw), "git_blob_sha1": fixture_blob})
    with pytest.raises(ValueError, match="authorization"):
        mp.load_blimp_agreement(tmp_path, paradigm)
    pairs, receipt = mp.load_blimp_agreement(tmp_path, paradigm, confirm_authorized_data=True)
    assert len(pairs) == 1000 and receipt["sha256"] == hashlib.sha256(raw).hexdigest()
    path.write_bytes(raw.replace(b"robot", b"plane", 1))
    with pytest.raises(ValueError, match="identity"):
        mp.load_blimp_agreement(tmp_path, paradigm, confirm_authorized_data=True)
    with pytest.raises(ValueError, match="Unsupported"):
        mp.load_blimp_agreement(tmp_path, "../unknown", confirm_authorized_data=True)


def test_leakage_and_pair_protocol():
    pairs = [mp.MinimalPair("a", "robot is ready", "robot are ready"),
             mp.MinimalPair("b", "planes are ready", "planes is ready"),
             mp.MinimalPair("c", "ships are ready", "ships is ready")]
    report = mp.leakage_report(pairs, ["Robot is ready", "planes", "unrelated"])
    assert report["pairs_with_training_exact_sentence"] == 1
    assert report["pairs_with_training_strict_sentence_prefix"] == 1
    assert report["normalized_duplicate_pairs"] == 0
    values = {"robot is ready": 1, "robot are ready": 0, "planes are ready": 0,
              "planes is ready": 1, "ships are ready": 1, "ships is ready": 1}
    results = mp.score_minimal_pairs(pairs, values.__getitem__)
    assert results["total"] == 3 and results["correct"] == results["incorrect"] == results["tie"] == 1
    assert results["strict_preference_rate"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="distinct"):
        mp.score_minimal_pairs([pairs[0], pairs[0]], values.__getitem__)


def test_deterministic_synthetic_number_and_distractor_contrasts():
    cases = mp.synthetic_agreement_cases()
    assert len(cases) == 8 and len({row.case_id for row in cases}) == 8
    assert cases == mp.synthetic_agreement_cases()
    for family in range(2):
        chunk = cases[family * 4:family * 4 + 4]
        assert [x.row.label for x in chunk] == [0, 0, 1, 1]
        assert chunk[0].row.preamble.split()[:-1] == chunk[1].row.preamble.split()[:-1]
        assert chunk[0].correct_continuation == chunk[1].correct_continuation
        assert chunk[0].correct_continuation == chunk[2].incorrect_continuation
        assert chunk[0].row.annotation.target_index == len(chunk[0].row.preamble.split())


def test_causal_full_sentence_sum():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    from syntaxbench.pairwise import CausalSentenceScorer

    vocab = {"[UNK]": 0, "robot": 1, "is": 2, "ready": 3}
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    model = GPT2LMHeadModel(GPT2Config(vocab_size=4, n_layer=1, n_head=2, n_embd=8,
                                       n_positions=8, bos_token_id=0, eos_token_id=0)).eval()
    scorer = CausalSentenceScorer(model, tokenizer)
    with torch.no_grad():
        logits = model(torch.tensor([[0, 1, 2, 3]])).logits[0, :-1]
        expected = float(torch.log_softmax(logits, dim=-1)[[0, 1, 2], [1, 2, 3]].sum())
    assert scorer.score("robot is ready") == pytest.approx(expected)
    with pytest.raises(ValueError, match="context"):
        scorer.score("robot " * 8)
