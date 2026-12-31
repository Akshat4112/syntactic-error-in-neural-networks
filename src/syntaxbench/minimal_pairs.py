"""Pinned local BLiMP agreement input and deterministic synthetic contrasts."""
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from math import isfinite

from .cohorts import AgreementRow, SubjectAnnotation

BLIMP_REVISION = "3e56b06fcabca9b30822fc66435fca6b1aa40bb1"
BLIMP_LICENSE = "CC-BY-4.0"
BLIMP_PINS = {
    "distractor_agreement_relational_noun": {
        "git_blob_sha1": "d454cd7d6b293866b427b6759b88fbb8b9c646bf",
        "bytes": 525650
    },
    "distractor_agreement_relative_clause": {
        "git_blob_sha1": "ebc95e27000b7febd42c85151de1cb4a3aa33054",
        "bytes": 564770
    },
    "irregular_plural_subject_verb_agreement_1": {
        "git_blob_sha1": "99a06c91da16d40695e3cfadeef69609b8e6e992",
        "bytes": 460705
    },
    "irregular_plural_subject_verb_agreement_2": {
        "git_blob_sha1": "1065055efd751d24dd998cb2c271870f0bace652",
        "bytes": 453376
    },
    "regular_plural_subject_verb_agreement_1": {
        "git_blob_sha1": "846083500c7e341c24c1f7411aa624de85f148bb",
        "bytes": 451850
    },
    "regular_plural_subject_verb_agreement_2": {
        "git_blob_sha1": "a0a39113346823981537f4bbdd4635c87eaed1e5",
        "bytes": 456477
    }
}
BLIMP_SOURCE = "https://github.com/alexwarstadt/blimp"


@dataclass(frozen=True)
class MinimalPair:
    pair_id: str
    good: str
    bad: str


@dataclass(frozen=True)
class SyntheticContrast:
    case_id: str
    row: AgreementRow
    correct_continuation: str
    incorrect_continuation: str


def _text(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected nonempty sentence text.")
    return value


def _pair(raw, paradigm):
    if not isinstance(raw, dict) or raw.get("UID") != paradigm:
        raise ValueError("Unexpected minimal-pair paradigm.")
    pair_id = raw.get("pairID")
    if isinstance(pair_id, str) and pair_id.isascii() and pair_id.isdigit():
        if str(int(pair_id)) != pair_id:
            raise ValueError("Noncanonical pair identifier.")
        pair_id = int(pair_id)
    if type(pair_id) is not int or not 0 <= pair_id < 1000:
        raise ValueError("Invalid pair identifier.")
    good, bad = _text(raw.get("sentence_good")), _text(raw.get("sentence_bad"))
    if good == bad:
        raise ValueError("Identical good/bad sentences.")
    return MinimalPair(f"{paradigm}/{pair_id}", good, bad)


def load_blimp_agreement(root, paradigm, *, confirm_authorized_data=False):
    """Read only one exact pinned, rights-cleared local agreement file; no download."""
    if not confirm_authorized_data:
        raise ValueError("Explicit data-use authorization is required.")
    if paradigm not in BLIMP_PINS:
        raise ValueError("Unsupported pinned subject-verb agreement paradigm.")
    path = Path(root) / "data" / f"{paradigm}.jsonl"
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError("Pinned local BLiMP file is unavailable.")
    pin = BLIMP_PINS[paradigm]
    if path.stat().st_size != pin["bytes"]:
        raise ValueError("BLiMP pinned file size mismatch.")
    with path.open("rb") as stream:
        raw = stream.read(pin["bytes"] + 1)
    if len(raw) != pin["bytes"]:
        raise ValueError("BLiMP pinned file size mismatch.")
    identity = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    if identity != pin["git_blob_sha1"]:
        raise ValueError("BLiMP pinned Git blob identity mismatch.")
    pairs = tuple(_pair(json.loads(line), paradigm) for line in raw.decode("utf-8").splitlines())
    if len(pairs) != 1000 or len({pair.pair_id for pair in pairs}) != 1000:
        raise ValueError("BLiMP expected 1000 distinct pair IDs.")
    receipt = {"source": BLIMP_SOURCE, "revision": BLIMP_REVISION, "license": BLIMP_LICENSE,
               "paradigm": paradigm, "count": len(pairs), "sha256": hashlib.sha256(raw).hexdigest(),
               "git_blob_sha1": identity}
    return pairs, receipt


def _normalize(text):
    return " ".join(_text(text).casefold().split())


def leakage_report(pairs, training_preambles):
    """Check normalized exact/full-prefix matches; no raw training or test strings in report."""
    train = {_normalize(text) for text in training_preambles}
    pair_counter = Counter()
    seen_sentences = set()
    good_sentences, bad_sentences = set(), set()
    exact_pair_count, strict_prefix_pair_count = 0, 0
    count, duplicate_pair_ids = 0, 0
    ids = set()
    for pair in pairs:
        if not isinstance(pair, MinimalPair):
            raise ValueError("Expected MinimalPair records.")
        good, bad = _normalize(pair.good), _normalize(pair.bad)
        if good == bad:
            raise ValueError("Pair collapses under leakage normalization.")
        pair_counter[(good, bad)] += 1
        duplicate_pair_ids += int(pair.pair_id in ids)
        ids.add(pair.pair_id)
        count += 1
        exact_pair_count += int(good in train or bad in train)
        prefixes = (sentence.split() for sentence in (good, bad))
        strict_prefix_pair_count += int(any(
            " ".join(words[:end]) in train for words in prefixes for end in range(1, len(words))))
        seen_sentences.update((good, bad))
        good_sentences.add(good)
        bad_sentences.add(bad)
    return {
        "normalization": "Unicode casefold and whitespace, punctuation unchanged",
        "training_unique_preambles": len(train), "pairs": count,
        "pair_ids_duplicate": duplicate_pair_ids, "normalized_duplicate_pairs": count - len(pair_counter),
        "unique_sentences": len(seen_sentences), "sentence_good_bad_role_overlap": len(good_sentences & bad_sentences),
        "pairs_with_training_exact_sentence": exact_pair_count,
        "pairs_with_training_strict_sentence_prefix": strict_prefix_pair_count,
        "limitations": "Exact/prefix only; no evidence about pretrained-model contamination or near paraphrases.",
    }


def synthetic_agreement_cases():
    """Controlled template contrasts; not arbitrary natural-language editing."""
    result = []
    subjects = (("pilot", "pilots"), ("gardener", "gardeners"))
    distractors = (("gate", "gates"), ("boat", "boats"))
    for family, ((singular, plural), (distractor_singular, distractor_plural)) in enumerate(zip(subjects, distractors)):
        for label, subject in enumerate((singular, plural)):
            for distractor_number, distractor in enumerate((distractor_singular, distractor_plural)):
                text = f"The {subject} near the {distractor}"
                annotation = SubjectAnnotation(1, len(text.split()), "synthetic-template-v1")
                correct = " are ready." if label == 1 else " is ready."
                incorrect = " is ready." if label == 1 else " are ready."
                case_id = f"synthetic-v1/{family}/{label}/{distractor_number}"
                result.append(SyntheticContrast(case_id, AgreementRow(label, text, annotation),
                                                correct, incorrect))
    return tuple(result)


def score_minimal_pairs(pairs, sentence_scorer, *, tie_tolerance=1e-8):
    """Compare two scalar full-sentence scores; ties counted separately."""
    if not isfinite(tie_tolerance) or tie_tolerance < 0:
        raise ValueError("Invalid tie tolerance.")
    counts = {"correct": 0, "incorrect": 0, "tie": 0}
    seen = set()
    for pair in pairs:
        if not isinstance(pair, MinimalPair) or pair.pair_id in seen:
            raise ValueError("Expected distinct canonical pair identifiers.")
        seen.add(pair.pair_id)
        # Use text order, not a systematic gold-first order; require a stateless scorer.
        good_text, bad_text = _text(pair.good), _text(pair.bad)
        if good_text == bad_text:
            raise ValueError("Identical good/bad sentences.")
        scores = {sentence: sentence_scorer(sentence) for sentence in sorted((good_text, bad_text))}
        good, bad = scores[good_text], scores[bad_text]
        if not isfinite(good) or not isfinite(bad):
            raise ValueError("Nonfinite sentence score.")
        delta = good - bad
        outcome = "tie" if abs(delta) <= tie_tolerance else ("correct" if delta > 0 else "incorrect")
        counts[outcome] += 1
    total = sum(counts.values())
    return {"total": total, **counts, "strict_preference_rate": counts["correct"] / total if total else None,
            "tie_policy": "ties retained in denominator, no half-credit"}


def write_blimp_integrity_audit(source, output, *, confirm_authorized_data=False):
    """Audit the six local licensed files against only the invented training fixture.

    This does not download data, score any model, or assess leakage against the
    official training partition or pretrained corpora.
    """
    if not confirm_authorized_data:
        raise ValueError("Explicit data-use authorization is required.")
    source, output = Path(source), Path(output)
    if source.is_symlink() or "human_behavior_data" in source.resolve().parts:
        raise ValueError("Use direct authorized BLiMP files outside historical human data.")
    if output.exists() or output.is_symlink() or "human_behavior_data" in output.resolve().parts:
        raise ValueError("Use a new aggregate output outside historical human data.")
    from .fixture_suite import PARTITIONS

    training = [line.split("\t", 1)[1] for line in PARTITIONS["numpred.train"].splitlines()]
    groups, all_pairs = [], []
    for paradigm in BLIMP_PINS:
        pairs, receipt = load_blimp_agreement(source, paradigm, confirm_authorized_data=True)
        groups.append({"receipt": receipt, "audit_against_fictional_training": leakage_report(pairs, training)})
        all_pairs.extend(pairs)
    payload = {"schema_version": 1, "scope": "licensed-source-integrity-and-leakage-method-only",
               "source": BLIMP_SOURCE, "revision": BLIMP_REVISION, "license": BLIMP_LICENSE,
               "audit_against": "four invented fixture training preambles; no official training or model evaluation",
               "groups": groups, "aggregate": leakage_report(all_pairs, training),
               "official_training_leakage": "Not evaluated", "model_efficacy": "Not evaluated"}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return output
