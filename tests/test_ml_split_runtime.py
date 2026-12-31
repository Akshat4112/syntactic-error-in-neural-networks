"""Optional ML runtime regression; run with the pinned ML extra."""
import numpy as np
import pytest

from syntaxbench.dataset import dataset


def test_real_training_paths(tmp_path):
    pytest.importorskip("tensorflow")
    from syntaxbench import train

    raw = tmp_path / "data" / "rnn_agr_simple"
    raw.mkdir(parents=True)
    (raw / "numpred.train").write_text("VBZ\tthe dog\nVBP\tthe dogs\n")
    (raw / "numpred.val").write_text("VBP\tvalidation dogs\n")
    (raw / "numpred.test").write_text("VBZ\ttest dog\n")
    dataset(tmp_path).preprocess_data()
    model = train.training_model(tmp_path)
    model.prepare_training()
    assert model.x_train.shape[0] == 2
    assert model.x_val.shape[0] == 1
    assert model.y_val.tolist() == [[0, 1]]
    assert model.vocab_size == 5
    assert 'validation' not in model.tokenizer.word_index
    assert 'test' not in model.tokenizer.word_index
    assert model.x_val[0, 0] == model.tokenizer.word_index['<OOV>']
    assert np.all(model.x_val[0, 2:] == 0)
    model.train_lstm(num_epochs=1)
    restored = train.tf.keras.models.load_model(tmp_path / "models" / "LSTM_model.keras")
    probs = restored.predict(model.x_val, verbose=0)
    assert probs.shape == (1, 2)
    assert restored.layers[0].mask_zero
    from syntaxbench.lstm import load_lstm_classifier, load_lstm_predictor
    predict = load_lstm_predictor(tmp_path / 'models')
    assert predict('validation dogs') == int(probs[0].argmax())
    np.testing.assert_allclose(load_lstm_classifier(tmp_path / 'models').predict_proba(['validation dogs']),
                               probs, atol=1e-6)
    from syntaxbench.prediction import Predictor
    row = Predictor(load_lstm_classifier(tmp_path / 'models'), 'lstm-fixture').predict(['validation dogs'])[0]
    assert row.label == predict('validation dogs')
    assert predict('unseen word') in (0, 1)
    manifest_path = tmp_path / 'models' / 'artifact-manifest.json'
    manifest_text = manifest_path.read_text()
    import json
    manifest = json.loads(manifest_text)
    manifest['labels'] = {'singular': 1, 'plural': 0}
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='label'):
        load_lstm_predictor(tmp_path / 'models')
    manifest_path.write_text(manifest_text)
    tokenizer_path = tmp_path / 'models' / 'LSTM_tokenizer.json'
    tokenizer_text = tokenizer_path.read_text()
    tokenizer_path.write_text(tokenizer_text + ' ')
    with pytest.raises(ValueError, match='checksum'):
        load_lstm_predictor(tmp_path / 'models')
    tokenizer_path.write_text(tokenizer_text)
    with pytest.raises(ValueError):
        predict('  ')
    (tmp_path / 'models' / 'LSTM_tokenizer.json').unlink()
    with pytest.raises(FileNotFoundError):
        load_lstm_predictor(tmp_path / 'models')
