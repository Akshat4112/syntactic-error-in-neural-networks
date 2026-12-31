"""Actual small local encoder and causal models, with no network or data downloads."""
import json

import numpy as np
import pytest

from syntaxbench.cli import main
from syntaxbench.prediction import Predictor
from syntaxbench.transformer import load_encoder, train_encoder


@pytest.fixture
def fixture_splits(tmp_path):
    raw = tmp_path / "data/rnn_agr_simple"
    raw.mkdir(parents=True)
    (raw / "numpred.train").write_text("VBZ\tthe dog\nVBP\tthe dogs\n")
    (raw / "numpred.val").write_text("VBP\tvalidation dogs\n")
    (raw / "numpred.test").write_text("VBZ\ttest dog\n")
    return tmp_path


def local_encoder(path, encoder):
    from tokenizers import ByteLevelBPETokenizer
    from transformers import (BertConfig, BertForSequenceClassification, BertTokenizerFast, DistilBertConfig,
                              DistilBertForSequenceClassification, RobertaConfig,
                              RobertaForSequenceClassification, RobertaTokenizerFast)
    path.mkdir()
    if encoder == "roberta":
        backend = ByteLevelBPETokenizer()
        backend.train_from_iterator(["the dog", "the dogs", "validation dogs", "test dog"],
                                    vocab_size=280, min_frequency=1,
                                    special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"])
        backend.save_model(str(path))
        tokenizer = RobertaTokenizerFast(vocab_file=str(path / "vocab.json"),
                                          merges_file=str(path / "merges.txt"), model_max_length=8)
    else:
        (path / "vocab.txt").write_text(
            "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nthe\ndog\ndogs\nvalidation\ntest\n")
        tokenizer = BertTokenizerFast(vocab_file=str(path / "vocab.txt"), model_max_length=8)
    vocab_size = len(tokenizer)
    config, model_cls = {
        "bert": (BertConfig(vocab_size=vocab_size, hidden_size=16, num_hidden_layers=1,
                            num_attention_heads=2, intermediate_size=32, max_position_embeddings=32,
                            pad_token_id=tokenizer.pad_token_id), BertForSequenceClassification),
        "distilbert": (DistilBertConfig(vocab_size=vocab_size, dim=16, hidden_dim=32, n_layers=1,
                                       n_heads=2, max_position_embeddings=32, pad_token_id=tokenizer.pad_token_id),
                        DistilBertForSequenceClassification),
        "roberta": (RobertaConfig(vocab_size=vocab_size, hidden_size=16, num_hidden_layers=1,
                                  num_attention_heads=2, intermediate_size=32, max_position_embeddings=32,
                                  pad_token_id=tokenizer.pad_token_id), RobertaForSequenceClassification),
    }[encoder]
    tokenizer.save_pretrained(path)
    model_cls(config).save_pretrained(path, safe_serialization=True)


@pytest.mark.parametrize("encoder", ["bert", "distilbert", "roberta"])
def test_encoder_fixture_cli_and_reload(fixture_splits, encoder, monkeypatch):
    pytest.importorskip("transformers")
    from transformers import Trainer

    root = fixture_splits
    source = root / "tiny-source"
    local_encoder(source, encoder)
    # Assert actual Trainer sees only train and validation in training.
    original_init = Trainer.__init__
    original_predict = Trainer.predict
    recorded = []

    def checked_init(self, *args, **kwargs):
        assert kwargs["train_dataset"]["text"] == ["the dog", "the dogs"]
        assert kwargs["eval_dataset"]["text"] == ["validation dogs"]
        original_init(self, *args, **kwargs)

    def checked_predict(self, test_dataset, *args, **kwargs):
        recorded.append(test_dataset["text"])
        return original_predict(self, test_dataset, *args, **kwargs)

    monkeypatch.setattr(Trainer, "__init__", checked_init)
    monkeypatch.setattr(Trainer, "predict", checked_predict)
    main(["--project-root", str(root), "train", "--model", encoder, "--source", str(source),
          "--epochs", "1", "--batch-size", "2", "--max-length", "8"])
    assert recorded == [["validation dogs"], ["test dog"]]
    assert not (root / "data/train_df.csv").exists()
    bundle = root / "models" / f"training_model_{encoder}_full_data"
    manifest = json.loads((bundle / "artifact-manifest.json").read_text())
    assert manifest["labels"] == {"singular": 0, "plural": 1}
    assert manifest["config"]["encoder"] == encoder
    assert manifest["config"]["parameter_count"] > 0
    assert manifest["config"]["source"]["local_sha256"]["config.json"]
    metrics = json.loads((bundle / "metrics.json").read_text())
    assert metrics["data_scope"] == "fixture"
    assert metrics["splits"]["validation"]["count"] == metrics["splits"]["test"]["count"] == 1
    model = load_encoder(bundle, encoder)
    probs = model.predict_proba(["the dog", "the dogs"])
    np.testing.assert_allclose(probs.sum(axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(probs, load_encoder(bundle, encoder).predict_proba(["the dog", "the dogs"]))
    assert len(Predictor(model, encoder).predict(["the dog", "the dogs"])) == 2
    assert model.predict([]) == []
    with pytest.raises(ValueError, match="pinned"):
        train_encoder(root, encoder, "dummy/unapproved", root / "no", revision="main", allow_remote=True)
    with pytest.raises(ValueError, match="authorization"):
        train_encoder(root, encoder, source, root / "no", data_scope="official-splits")


def test_gpt2_continuation_scoring(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    from syntaxbench.pairwise import CausalPreferenceScorer

    vocab = {"[UNK]": 0, "dogs": 1, "are": 2, "is": 3, "happy": 4}
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    model = GPT2LMHeadModel(GPT2Config(vocab_size=len(vocab), n_layer=1, n_head=2, n_embd=8,
                                       n_positions=8, bos_token_id=0, eos_token_id=0)).eval()
    model.save_pretrained(tmp_path, safe_serialization=True)
    tokenizer.save_pretrained(tmp_path)
    scorer = CausalPreferenceScorer.load(tmp_path)
    result = scorer.compare("dogs", " are happy", " is")
    with torch.no_grad():
        logits = model(torch.tensor([[1, 2, 4]])).logits[0, :2]
        expected = float(torch.log_softmax(logits, dim=-1)[[0, 1], [2, 4]].mean())
    assert result.correct_mean_log_probability == pytest.approx(expected)
    assert (result.correct_tokens, result.incorrect_tokens) == (2, 1)
    assert scorer.compare("dogs", " are", " are").outcome == "tie"
    with pytest.raises(ValueError, match="boundary"):
        scorer.compare("dogs", "are", " is")
    with pytest.raises(ValueError, match="context"):
        scorer.compare("dogs", " are" * 8, " is")
