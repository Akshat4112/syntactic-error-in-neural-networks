"""Paired sensitivity to controlled fictional agreement templates."""
import re

from .metrics import classification_metrics
from .minimal_pairs import synthetic_agreement_cases
from .prediction import Predictor


def _gold_probability(prediction, label):
    if prediction.score_kind != "uncalibrated_probability":
        return None
    return float(prediction.score if prediction.label == label else 1 - prediction.score)


def _delta(left, right):
    return None if left is None or right is None else float(right - left)


def _pair(rule, before, after, before_prediction, after_prediction):
    a, b = before.row, after.row
    first, second = a.preamble.split(), b.preamble.split()
    if len(first) != len(second) or a.annotation != b.annotation:
        raise ValueError("Synthetic transformation changed template structure.")
    changed = [index for index, (left, right) in enumerate(zip(first, second)) if left != right]
    if rule == "subject-number-swap":
        if changed != [a.annotation.subject_index] or a.label == b.label:
            raise ValueError("Subject intervention did not change grammatical target correctly.")
        if before.correct_continuation != after.incorrect_continuation:
            raise ValueError("Subject intervention did not reverse target continuation.")
    elif rule == "distractor-number-swap":
        if changed != [len(first) - 1] or a.label != b.label:
            raise ValueError("Distractor intervention changed the grammatical target.")
        if before.correct_continuation != after.correct_continuation:
            raise ValueError("Distractor intervention changed target continuation.")
    else:
        raise ValueError("Unknown synthetic transformation rule.")
    answered = before_prediction.label is not None and after_prediction.label is not None
    flip = before_prediction.label != after_prediction.label if answered else None
    before_gold = _gold_probability(before_prediction, a.label)
    after_gold = _gold_probability(after_prediction, b.label)
    after_original_target = _gold_probability(after_prediction, a.label)
    return {
        "rule": rule, "before_case": before.case_id, "after_case": after.case_id,
        "changed_token_index": changed[0], "before_target": a.label, "after_target": b.label,
        "before_prediction": before_prediction.label, "after_prediction": after_prediction.label,
        "answered_pair": answered, "prediction_flip": flip,
        "expected_label_behavior": ("flip" if rule == "subject-number-swap" else "same"),
        "expected_behavior_met": (flip == (rule == "subject-number-swap")) if answered else None,
        "both_correct": before_prediction.label == a.label and after_prediction.label == b.label,
        "before_gold_probability": before_gold, "after_gold_probability": after_gold,
        "gold_probability_delta": _delta(before_gold, after_gold),
        "original_target_probability_delta": _delta(before_gold, after_original_target),
    }


def _summarize(rows):
    answered = sum(row["answered_pair"] for row in rows)
    met = sum(row["expected_behavior_met"] is True for row in rows)
    flips = sum(row["prediction_flip"] is True for row in rows)
    gold = [row["gold_probability_delta"] for row in rows if row["gold_probability_delta"] is not None]
    fixed = [row["original_target_probability_delta"] for row in rows
             if row["original_target_probability_delta"] is not None]
    return {"pairs": len(rows), "answered_pairs": answered, "pairs_with_abstention": len(rows) - answered,
            "flips": flips, "same": answered - flips, "expected_behavior_count": met,
            "expected_behavior_rate": met / len(rows) if rows else None,
            "expected_behavior_rate_answered": met / answered if answered else None,
            "both_correct": sum(row["both_correct"] for row in rows),
            "probability_pair_count": len(gold),
            "mean_gold_probability_delta": sum(gold) / len(gold) if gold else None,
            "mean_original_target_probability_delta": sum(fixed) / len(fixed) if fixed else None}


def evaluate_synthetic_perturbations(predictor):
    """Only original fixed templates, not automatic rewriting of natural corpora."""
    if not isinstance(predictor, Predictor):
        raise ValueError("Expected canonical Predictor.")
    cases, keys = synthetic_agreement_cases(), {}
    for case in cases:
        match = re.fullmatch(r"synthetic-v1/(\d+)/([01])/([01])", case.case_id)
        if match is None:
            raise ValueError("Unexpected synthetic case identifier.")
        key = tuple(map(int, match.groups()))
        if key in keys or key[1] != case.row.label:
            raise ValueError("Duplicate or incompatible template case.")
        keys[key] = case
    predictions = predictor.predict([case.row.preamble for case in cases])
    classification_metrics([case.row.label for case in cases], predictions, predictor.model_id)
    by_case = {case.case_id: prediction for case, prediction in zip(cases, predictions)}
    results = []
    for family in sorted({key[0] for key in keys}):
        for label in (0, 1):
            before, after = keys[(family, label, 0)], keys[(family, label, 1)]
            results.append(_pair("distractor-number-swap", before, after, by_case[before.case_id],
                                 by_case[after.case_id]))
        for distractor in (0, 1):
            before, after = keys[(family, 0, distractor)], keys[(family, 1, distractor)]
            results.append(_pair("subject-number-swap", before, after, by_case[before.case_id],
                                 by_case[after.case_id]))
    rules = {rule: _summarize([row for row in results if row["rule"] == rule])
             for rule in ("subject-number-swap", "distractor-number-swap")}
    return {"schema_version": 1, "scope": "fictional-fixture", "model_id": predictor.model_id,
            "source": "synthetic-template-v1", "cases": len(cases), "pairs": results, "rules": rules,
            "limitation": "Controlled artificial template pairs only; probability sensitivity is not causal evidence."}


def write_perturbation_fixture(output_dir, *, seed=7):
    """Generate a small original synthetic experiment, not a held-out research result."""
    import json
    from pathlib import Path

    from .artifacts import digest
    from .logistic import LogisticBaseline
    from .experiment import _source_fingerprint

    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Invalid fixture seed.")
    root = Path(output_dir)
    if "human_behavior_data" in root.resolve().parts or root.exists() or root.is_symlink():
        raise ValueError("Use a new fixture output directory outside historical human data.")
    train = [(0, "the dog beyond the crates"), (1, "the dogs beyond the crate"),
             (0, "a cat near the birds"), (1, "some cats near the bird")]
    model = LogisticBaseline.fit(train, seed=seed)
    report = evaluate_synthetic_perturbations(Predictor(model, "fixture-logistic"))
    report["seed"] = seed
    report["source_sha256"] = _source_fingerprint()
    root.mkdir(parents=True, exist_ok=False)
    path = root / "perturbations.json"
    path.write_text(json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (root / "receipt.json").write_text(json.dumps({"schema_version": 1, "scope": "fictional-fixture",
                                                  "perturbation_sha256": digest(path)},
                                                  sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return root
