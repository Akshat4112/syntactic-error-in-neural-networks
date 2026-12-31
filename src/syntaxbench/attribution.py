"""Bounded local fixed-target sensitivity; no causal explanation claims."""
import re

import numpy as np

MAX_CHARS = 1024
MAX_SCORED_TOKENS = 128
LIMITATION = ("Sensitivity to a specified intervention or local gradient, not a causal explanation, "
              "grammatical proof, or cross-model comparable importance scale.")


def _spans(text):
    if not isinstance(text, str) or not text.strip() or len(text) > MAX_CHARS:
        raise ValueError("Expected bounded nonempty preamble.")
    spans = [(match.start(), match.end()) for match in re.finditer(r"\S+", text)]
    if not spans or len(spans) > MAX_SCORED_TOKENS:
        raise ValueError("Preamble exceeds attribution token bound.")
    return spans


def _probabilities(values, rows):
    values = np.asarray(values, dtype=float)
    if values.shape != (rows, 2):
        raise ValueError("Expected binary probability rows.")
    if any((not np.isfinite(values).all(), np.any(values < 0), np.any(values > 1),
            not np.allclose(values.sum(axis=1), 1.0, atol=1e-6, rtol=0))):
        raise ValueError("Invalid binary probabilities.")
    return values


def _base(model, text, target):
    base = _probabilities(model.predict_proba([text]), 1)[0]
    if target is None:
        target = int(base.argmax())
    if type(target) is not int or target not in (0, 1):
        raise ValueError("Attribution target must be canonical label 0 or 1.")
    return base, target


def _check_base(direct, base):
    if not np.allclose(_probabilities(direct, 1)[0], base, atol=1e-6, rtol=1e-5):
        raise ValueError("Attribution forward path does not match canonical prediction.")


def _token(text, span, score, *, status="scored", token=None, word_indices=None):
    start, end = span
    return {"start": start, "end": end, "text": text[start:end], "model_token": token,
            "word_indices": word_indices, "status": status, "score": score}


def _result(method, base, target, records, intervention, omitted_spans, target_logit=None):
    return {"method": method, "target_label": target, "prediction": int(base.argmax()),
            "target_probability": float(base[target]), "target_logit": target_logit,
            "tokens": records, "unrepresented_spans": omitted_spans,
            "intervention": intervention, "limitation": LIMITATION,
            "score_semantics": ("original minus perturbed target probability"
                                if method == "occlusion" else "signed target-logit gradient × input embedding sum")}


def _logistic(model, text, spans, base, target):
    # Replacing a whitespace token with a vocabulary-absent token deletes its
    # count contribution without producing an empty preamble.
    placeholder = "zzsyntaxbenchoccludedtoken"
    while placeholder in model.vectorizer.vocabulary_:
        placeholder += "z"
    masked = [text[:start] + placeholder + text[end:] for start, end in spans]
    probabilities = _probabilities(model.predict_proba(masked), len(spans))
    records = [_token(text, span, float(base[target] - row[target]), word_indices=[index])
               for index, (span, row) in enumerate(zip(spans, probabilities))]
    return _result("occlusion", base, target, records, "replace one whitespace token with OOV count feature", [])


def _recurrent(model, text, spans, base, target):
    import torch

    encoded, lengths = model._batch([text])
    kept = spans[-model.max_length:]
    if encoded.shape != (1, len(kept)) or int(lengths[0]) != len(kept):
        raise ValueError("Recurrent token/offset alignment mismatch.")
    model.model.eval()
    device = next(model.model.parameters()).device
    with torch.no_grad():
        direct = torch.softmax(model.model(encoded.to(device), lengths), dim=-1).cpu().numpy()
        _check_base(direct, base)
        masked = encoded.repeat(len(kept), 1)
        masked[torch.arange(len(kept)), torch.arange(len(kept))] = 1
        output = torch.softmax(model.model(masked.to(device), lengths.repeat(len(kept))), dim=-1).cpu().numpy()
    probabilities = _probabilities(output, len(kept))
    omitted = spans[:len(spans) - len(kept)]
    records = [_token(text, span, float(base[target] - row[target]),
                      token=str(int(encoded[0, index])), word_indices=[index + len(omitted)])
               for index, (span, row) in enumerate(zip(kept, probabilities))]
    return _result("occlusion", base, target, records, "replace encoded recurrent token with OOV ID 1",
                   [_token(text, span, None, status="truncated") for span in omitted])


def _keras_spans(text, tokenizer):
    if any((tokenizer.char_level, getattr(tokenizer, "analyzer", None) is not None, tokenizer.split != " ")):
        raise ValueError("Unsupported Keras tokenizer alignment.")
    normalized = text.lower() if tokenizer.lower else text
    if len(normalized) != len(text):
        raise ValueError("Case conversion changes character offsets; attribution alignment unsupported.")
    normalized = normalized.translate(str.maketrans({char: " " for char in tokenizer.filters}))
    matches = list(re.finditer(r"[^ ]+", normalized))
    if not matches or len(matches) > MAX_SCORED_TOKENS:
        raise ValueError("No bounded scoreable Keras token spans.")
    oov = tokenizer.word_index.get(tokenizer.oov_token)
    if type(oov) is not int or oov <= 0:
        raise ValueError("Keras attribution requires an explicit positive OOV ID.")
    ids = []
    for match in matches:
        token = tokenizer.word_index.get(match.group(), oov)
        if tokenizer.num_words is not None and token >= tokenizer.num_words:
            token = oov
        ids.append(token)
    if tokenizer.texts_to_sequences([text])[0] != ids:
        raise ValueError("Keras token/offset reconstruction mismatch.")
    return [(match.start(), match.end()) for match in matches], ids, oov


def _lstm(model, text, base, target):
    spans, ids, oov = _keras_spans(text, model.tokenizer)
    kept, ids = spans[-model.max_len:], ids[-model.max_len:]
    encoded = np.zeros((1, model.max_len), dtype=np.int32)
    encoded[0, :len(ids)] = ids
    _check_base(model.model(encoded, training=False).numpy(), base)
    masked = np.repeat(encoded, len(ids), axis=0)
    masked[np.arange(len(ids)), np.arange(len(ids))] = oov
    probabilities = _probabilities(model.model(masked, training=False).numpy(), len(ids))
    omitted = spans[:len(spans) - len(kept)]
    records = [_token(text, span, float(base[target] - row[target]), token=str(ids[index]),
                      word_indices=[index + len(omitted)])
               for index, (span, row) in enumerate(zip(kept, probabilities))]
    return _result("occlusion", base, target, records, "replace aligned Keras token with tokenizer OOV ID",
                   [_token(text, span, None, status="truncated") for span in omitted])


def _encoder(model, text, spans, base, target, method):
    import torch

    if not model.tokenizer.is_fast:
        raise ValueError("Transformer attribution requires a fast tokenizer with exact offsets.")
    encoded = model.tokenizer(text, return_tensors="pt", truncation=True, max_length=model.max_length,
                              return_token_type_ids=False, return_offsets_mapping=True, return_special_tokens_mask=True)
    offsets = encoded.pop("offset_mapping")[0].tolist()
    special = encoded.pop("special_tokens_mask")[0].tolist()
    ids = encoded["input_ids"][0]
    if len(ids) != len(offsets) or len(ids) != len(special):
        raise ValueError("Transformer subword/offset alignment mismatch.")
    positions = [index for index, ((start, end), is_special) in enumerate(zip(offsets, special))
                 if not is_special and start < end]
    if not positions or len(positions) > MAX_SCORED_TOKENS:
        raise ValueError("No bounded scoreable transformer token spans.")
    for index in positions:
        start, end = offsets[index]
        if not 0 <= start < end <= len(text):
            raise ValueError("Transformer offset outside input text.")
    model.model.eval()
    device = next(model.model.parameters()).device
    inputs = {key: value.to(device) for key, value in encoded.items()}
    with torch.no_grad():
        direct_logits = model.model(**inputs).logits
        direct = torch.softmax(direct_logits, dim=-1).cpu().numpy()
        _check_base(direct, base)
    target_logit = float(direct_logits[0, target].item())
    if method == "occlusion":
        replacement = model.tokenizer.mask_token_id
        intervention = "replace aligned subword with tokenizer MASK ID"
        if replacement is None:
            replacement = model.tokenizer.unk_token_id
            intervention = "replace aligned subword with tokenizer UNK ID"
        if type(replacement) is not int or replacement < 0:
            raise ValueError("Transformer tokenizer has no supported occlusion token.")
        batch = {key: value.repeat(len(positions), 1) for key, value in inputs.items()}
        for row, index in enumerate(positions):
            batch["input_ids"][row, index] = replacement
        with torch.no_grad():
            values = torch.softmax(model.model(**batch).logits, dim=-1).cpu().numpy()
        probabilities = _probabilities(values, len(positions))
        scores = [float(base[target] - row[target]) for row in probabilities]
    else:
        embeddings = model.model.get_input_embeddings()(inputs["input_ids"]).detach().requires_grad_(True)
        other = {key: value for key, value in inputs.items() if key != "input_ids"}
        logits = model.model(inputs_embeds=embeddings, **other).logits
        _check_base(torch.softmax(logits, dim=-1).detach().cpu().numpy(), base)
        gradient = torch.autograd.grad(logits[0, target], embeddings)[0]
        scores = (gradient * embeddings).sum(dim=-1)[0].detach().cpu().numpy()[positions].tolist()
        scores = [float(value) for value in scores]
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite transformer gradient attribution.")
        intervention = "input embedding gradient of fixed target logit; no parameter update"
    records, represented = [], set()
    for index, score in zip(positions, scores):
        start, end = offsets[index]
        words = [k for k, (left, right) in enumerate(spans) if left < end and start < right]
        represented.update(words)
        records.append(_token(text, (start, end), score, token=model.tokenizer.convert_ids_to_tokens(int(ids[index])),
                              word_indices=words))
    omitted = [_token(text, span, None, status="not-represented") for index, span in enumerate(spans)
               if index not in represented]
    return _result(method, base, target, records, intervention, omitted, target_logit)


def explain(model, preamble, *, target=None, method="occlusion"):
    """Local explanation on caller-supplied allowed text; never opens source datasets."""
    from .logistic import LogisticBaseline
    from .lstm import LSTMClassifier
    from .rnn import VanillaRNNClassifier
    from .transformer import EncoderClassifier

    spans = _spans(preamble)
    if method not in {"occlusion", "gradient-x-input"}:
        raise ValueError("Unsupported attribution method.")
    if method == "gradient-x-input" and not isinstance(model, EncoderClassifier):
        raise ValueError("Gradient × input is supported for transformer encoders only.")
    if not isinstance(model, (LogisticBaseline, LSTMClassifier, VanillaRNNClassifier, EncoderClassifier)):
        raise ValueError("Unsupported attribution model.")
    base, target = _base(model, preamble, target)
    if isinstance(model, LogisticBaseline):
        return _logistic(model, preamble, spans, base, target)
    if isinstance(model, VanillaRNNClassifier):
        return _recurrent(model, preamble, spans, base, target)
    if isinstance(model, LSTMClassifier):
        return _lstm(model, preamble, base, target)
    return _encoder(model, preamble, spans, base, target, method)
