"""Tracked CPU Keras LSTM and local-safetensors encoder training.

No remote model requests. The caller must independently confirm source rights;
an exact source hash detects mismatch, not legitimacy or license.
"""
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from .artifacts import digest, validate_manifest, write_manifest
from .lstm import LSTMClassifier, LSTM_FILES, LSTM_PREPROCESSING, load_lstm_classifier
from .supervised import training_examples
from .transformer import ENCODERS, ID2LABEL, LABEL2ID, EncoderClassifier, _files, load_encoder

LOCAL_SOURCE_FILES = {"config.json", "model.safetensors", "model.safetensors.index.json", "tokenizer.json",
                      "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
                      "vocab.txt", "vocab.json", "merges.txt"}
FAMILIES = ENCODERS | {"lstm"}


def source_tree_sha256(source, *, confirm_authorized_model=False, fixture=False):
    """Hash only explicit allowed direct, regular model/tokenizer files."""
    if not confirm_authorized_model:
        raise ValueError("Confirm authorization for the trusted local encoder source.")
    root = Path(source)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Provide a trusted direct local source directory; remote sources are unsupported.")
    if "human_behavior_data" in root.resolve().parts:
        raise ValueError("Historical human study data must not be accessed.")
    files = sorted(root.iterdir())
    if not 1 <= len(files) <= 64:
        raise ValueError("Unexpected local encoder source file count.")
    names = {path.name for path in files}
    if "config.json" not in names or not any(name.endswith(".safetensors") for name in names):
        raise ValueError("Local source must provide model configuration and safetensors weights.")
    for path in files:
        shard = re.fullmatch(r"model-\d{5}-of-\d{5}\.safetensors", path.name)
        if path.name not in LOCAL_SOURCE_FILES and not shard:
            raise ValueError("Unexpected local source file.")
        if path.is_symlink() or not path.is_file():
            raise ValueError("Local source must contain only direct regular files.")
    if fixture and sum(path.stat().st_size for path in files) > 64 * 1024 * 1024:
        raise ValueError("Fixture source exceeds the bounded local model size.")
    manifest = {path.name: digest(path) for path in files}
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _stable_hash(word):
    return int.from_bytes(hashlib.sha256(word.encode("utf-8")).digest()[:8], "big")


def fit_lstm(records, config, finish_epoch):
    """Tracked legacy-shaped LSTM; train-only deterministic Word2Vec and tokenizer."""
    import tensorflow as tf
    from gensim.models import Word2Vec
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Dense, Dropout, Embedding, LSTM
    from tensorflow.keras.preprocessing.text import Tokenizer, text_to_word_sequence
    from tensorflow.keras.utils import pad_sequences

    preambles, labels = training_examples(records)
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(config.seed)
    tf.config.experimental.enable_op_determinism()
    rng = np.random.default_rng(config.seed)
    tokenizer = Tokenizer(oov_token="<OOV>")
    tokenizer.fit_on_texts(preambles)
    sentences = [text_to_word_sequence(text, filters=tokenizer.filters, lower=tokenizer.lower,
                                       split=tokenizer.split) for text in preambles]
    if any(not sentence for sentence in sentences):
        raise ValueError("LSTM training preambles require tokenizable text.")
    vectors = Word2Vec(sentences=sentences, vector_size=config.embedding_dim, window=10, min_count=1,
                       workers=1, seed=config.seed, hashfxn=_stable_hash, epochs=10)
    matrix = np.zeros((len(tokenizer.word_index) + 1, config.embedding_dim), dtype=np.float32)
    for word, index in tokenizer.word_index.items():
        if word in vectors.wv:
            matrix[index] = vectors.wv[word]
    encoded = pad_sequences(tokenizer.texts_to_sequences(preambles), maxlen=config.max_length,
                            padding="post", truncating="pre")
    targets = np.asarray(labels, dtype=np.int32)
    with tf.device("/CPU:0"):
        model = Sequential([
            Embedding(len(matrix), config.embedding_dim, input_length=config.max_length,
                      weights=[matrix], mask_zero=True),
            LSTM(config.hidden_dim), Dense(64, activation="relu"), Dropout(.50),
            Dense(64, activation="relu"), Dropout(.20), Dense(2, activation="softmax"),
        ])
        model.compile(optimizer=tf.keras.optimizers.RMSprop(learning_rate=config.learning_rate),
                      loss="sparse_categorical_crossentropy")
        for epoch in range(1, config.epochs + 1):
            order = rng.permutation(len(labels))
            for start in range(0, len(order), config.batch_size):
                indices = order[start:start + config.batch_size]
                loss = model.train_on_batch(encoded[indices], targets[indices])
                if not np.isfinite(loss):
                    raise ValueError("Nonfinite LSTM training loss.")
            finish_epoch(LSTMClassifier(model, tokenizer, config.max_length), epoch)


def fit_encoder(records, config, source, finish_epoch, *, confirm_authorized_model=False):
    """Train one continuous seeded CPU optimization run; no final-epoch test tuning."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    exact = source_tree_sha256(source, confirm_authorized_model=confirm_authorized_model,
                               fixture=config.data_scope == "fixture")
    if exact != config.source_sha256:
        raise ValueError("Trusted local encoder source hash mismatch.")
    preambles, labels = training_examples(records)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config.seed)
        tokenizer = AutoTokenizer.from_pretrained(str(source), local_files_only=True, trust_remote_code=False)
        model = AutoModelForSequenceClassification.from_pretrained(
            str(source), local_files_only=True, trust_remote_code=False, use_safetensors=True,
            num_labels=2, id2label=ID2LABEL, label2id=LABEL2ID).to("cpu")
        if model.config.model_type != config.model or tokenizer.pad_token_id is None:
            raise ValueError("Local encoder architecture or padding mismatch.")
        max_position = getattr(model.config, "max_position_embeddings", None)
        if config.model == "roberta" and max_position is not None:
            max_position -= model.config.pad_token_id + 1
        if max_position is not None and config.max_length > max_position:
            raise ValueError("Maximum length exceeds encoder position capacity.")
        if config.data_scope == "fixture" and sum(p.numel() for p in model.parameters()) > 4_000_000:
            raise ValueError("Fixture encoder exceeds bounded parameter count.")
        # Verify source files were unchanged during initialization.
        if source_tree_sha256(source, confirm_authorized_model=confirm_authorized_model,
                              fixture=config.data_scope == "fixture") != exact:
            raise ValueError("Local encoder source changed while loading.")
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
        rng = np.random.default_rng(config.seed)
        for epoch in range(1, config.epochs + 1):
            model.train()
            order = rng.permutation(len(labels))
            for start in range(0, len(order), config.batch_size):
                indices = order[start:start + config.batch_size]
                encoded = tokenizer([preambles[i] for i in indices], return_tensors="pt",
                                    truncation=True, max_length=config.max_length, padding=True,
                                    return_token_type_ids=False)
                target = torch.tensor([labels[i] for i in indices], dtype=torch.long)
                optimizer.zero_grad(set_to_none=True)
                loss = model(**encoded, labels=target).loss
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite encoder training loss.")
                loss.backward()
                optimizer.step()
            finish_epoch(EncoderClassifier(model, tokenizer, config.max_length), epoch)


def save_family_bundle(classifier, root, kind, training):
    """Persist epoch-specific trusted native Keras/safetensors inference bundles."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    if kind == "lstm" and isinstance(classifier, LSTMClassifier):
        classifier.model.save(str(root / LSTM_FILES[0]))
        (root / LSTM_FILES[1]).write_text(classifier.tokenizer.to_json(), encoding="utf-8")
        embedding = classifier.model.layers[0]
        config = {"max_length": classifier.max_len, "vocab_size": embedding.input_dim,
                  "embedding_dim": embedding.output_dim, "parameter_count": classifier.model.count_params(),
                  "architecture": "tracked-word2vec-lstm-dense64-dense64-softmax2",
                  "data_scope": training["data_scope"], "seed": training["seed"],
                  "split_receipts": training["split_receipts"], "training": training}
        return write_manifest(root, kind, LSTM_FILES, config, LSTM_PREPROCESSING)
    if kind in ENCODERS and isinstance(classifier, EncoderClassifier):
        classifier.model.save_pretrained(root, safe_serialization=True)
        classifier.tokenizer.save_pretrained(root)
        config = {"max_length": classifier.max_length, "encoder": kind,
                  "parameter_count": sum(p.numel() for p in classifier.model.parameters()),
                  "seed": training["seed"], "data_scope": training["data_scope"],
                  "source": {"local_tree_sha256": training["source_sha256"]},
                  "splits": training["split_receipts"], "training": training}
        prep = {"tokenizer": "checkpoint-local", "padding": "dynamic", "truncation": True}
        return write_manifest(root, kind, _files(root), config, prep)
    raise ValueError("Invalid tracked model family.")


def load_family_bundle(root, kind):
    """Load a verified inference-only model; legacy independent bundles stay separate."""
    names = LSTM_FILES if kind == "lstm" else _files(root)
    manifest = validate_manifest(root, kind, names)
    config, training = manifest["config"], manifest["config"].get("training")
    split_key = "split_receipts" if kind == "lstm" else "splits"
    if not isinstance(training, dict):
        raise ValueError("Tracked family requires a training profile.")
    if any((training.get("model") != kind, config.get("data_scope") != training.get("data_scope"),
            config.get("seed") != training.get("seed"), config.get(split_key) != training.get("split_receipts"),
            config.get("max_length") != training.get("max_length"))):
        raise ValueError("Tracked family training provenance mismatch.")
    if kind in ENCODERS and config.get("source") != {"local_tree_sha256": training.get("source_sha256")}:
        raise ValueError("Tracked encoder source provenance mismatch.")
    return load_lstm_classifier(root) if kind == "lstm" else load_encoder(root, kind)
