import numpy as np
import pytest

from syntaxbench.attribution import explain


def test_logistic_exact_whitespace_occlusion():
    pytest.importorskip("sklearn")
    from syntaxbench.logistic import LogisticBaseline
    model = LogisticBaseline.fit([(0, "the dog"), (1, "the dogs"), (0, "a cat"), (1, "two cats")])
    text = "the dog   near dogs"
    result = explain(model, text, target=0)
    assert result["method"] == "occlusion" and result["target_label"] == 0
    assert [row["text"] for row in result["tokens"]] == ["the", "dog", "near", "dogs"]
    assert result["tokens"][1]["score"] == pytest.approx(
        model.predict_proba([text])[0, 0] - model.predict_proba(["the zzsyntaxbenchoccludedtoken   near dogs"])[0, 0])
    assert not result["unrepresented_spans"]
    with pytest.raises(ValueError):
        explain(model, text, target=True)
    with pytest.raises(ValueError):
        explain(model, text, method="gradient-x-input")


@pytest.mark.parametrize("kind", ["rnn", "gru", "bilstm"])
def test_recurrent_aligned_mask_truncation(kind):
    pytest.importorskip("torch")
    from syntaxbench.rnn import VanillaRNNClassifier, GRUClassifier, BiLSTMClassifier
    cls = {"rnn": VanillaRNNClassifier, "gru": GRUClassifier, "bilstm": BiLSTMClassifier}[kind]
    model = cls.fit([(0, "the dog"), (1, "the dogs")], seed=7, epochs=1,
                    embedding_dim=4, hidden_dim=5, max_length=2)
    result = explain(model, "extra the dogs", target=1)
    assert result["target_probability"] == pytest.approx(model.predict_proba(["extra the dogs"])[0, 1])
    assert [row["text"] for row in result["tokens"]] == ["the", "dogs"]
    assert result["unrepresented_spans"][0]["text"] == "extra"
    assert result["unrepresented_spans"][0]["score"] is None
    assert all(np.isfinite(row["score"]) for row in result["tokens"])


def test_lstm_keras_punctuation_alignment():
    tf = pytest.importorskip("tensorflow")
    from tensorflow.keras.preprocessing.text import Tokenizer
    from syntaxbench.lstm import LSTMClassifier

    tokenizer = Tokenizer(oov_token="<OOV>")
    tokenizer.fit_on_texts(["the dog", "the dogs"])
    model = tf.keras.Sequential([
        tf.keras.layers.Embedding(len(tokenizer.word_index) + 1, 4, input_length=2, mask_zero=True),
        tf.keras.layers.LSTM(4),
        tf.keras.layers.Dense(2, activation="softmax"),
    ])
    model(np.array([[1, 2]], dtype=np.int32))
    classifier = LSTMClassifier(model, tokenizer, 2)
    result = explain(classifier, "extra the, dogs!", target=0)
    assert [row["text"] for row in result["tokens"]] == ["the", "dogs"]
    assert result["unrepresented_spans"][0]["text"] == "extra"
    assert result["target_probability"] == pytest.approx(classifier.predict_proba(["extra the, dogs!"])[0, 0])
    assert all(np.isfinite(row["score"]) for row in result["tokens"])


def test_transformer_wordpiece_occlusion_and_actual_gradient(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast
    from syntaxbench.transformer import EncoderClassifier

    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nthe\ndog\n##s\n")
    tokenizer = BertTokenizerFast(vocab_file=str(vocab), model_max_length=8)
    model = BertForSequenceClassification(BertConfig(vocab_size=len(tokenizer), hidden_size=16,
                                                     num_hidden_layers=1, num_attention_heads=2,
                                                     intermediate_size=32, max_position_embeddings=32))
    classifier = EncoderClassifier(model, tokenizer, 8)
    for method in ("occlusion", "gradient-x-input"):
        result = explain(classifier, "the dogs", target=1, method=method)
        assert [row["text"] for row in result["tokens"]] == ["the", "dog", "s"]
        assert [row["word_indices"] for row in result["tokens"]] == [[0], [1], [1]]
        assert [row["model_token"] for row in result["tokens"]] == ["the", "dog", "##s"]
        assert result["target_probability"] == pytest.approx(classifier.predict_proba(["the dogs"])[0, 1])
        assert all(np.isfinite(row["score"]) for row in result["tokens"])
        assert result["method"] == method
    assert all(parameter.grad is None for parameter in model.parameters())
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
