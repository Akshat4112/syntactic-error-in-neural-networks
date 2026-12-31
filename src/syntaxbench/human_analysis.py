"""Fictional human/model joins and paradigm-specific aggregate observations."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import isfinite
from numbers import Real

import numpy as np

from .human_study import StudyItem, ValidatedStudy
from .metrics import classification_metrics
from .prediction import Prediction, Predictor


@dataclass(frozen=True)
class AlignedItem:
    item: StudyItem
    prediction: Prediction

    @property
    def model_correct(self):
        return self.prediction.label == self.item.target

    @property
    def model_gold_probability(self):
        if self.prediction.score_kind != "uncalibrated_probability":
            return None
        score = self.prediction.score
        return float(score if self.model_correct else 1 - score)


def align_predictions(study, predictor, batch_size=32):
    """Deduplicate exact input text; never expose study metadata to the model."""
    if not isinstance(study, ValidatedStudy):
        raise ValueError("Validate fictional study before prediction.")
    study = study.validate()
    if not isinstance(predictor, Predictor):
        raise ValueError("Expected canonical Predictor adapter.")
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("Batch size must be a positive integer.")
    inputs = list(dict.fromkeys(item.preamble for item in study.items))
    returned = {}
    for start in range(0, len(inputs), batch_size):
        batch = inputs[start:start + batch_size]
        predictions = predictor.predict(batch)
        if len(predictions) != len(batch):
            raise ValueError("Unique model input and prediction counts differ.")
        returned.update(zip(batch, predictions))
    if len(returned) != len(inputs):
        raise ValueError("Unique model input join cardinality mismatch.")
    aligned = tuple(AlignedItem(item, returned[item.preamble]) for item in study.items)
    if len({row.item.key for row in aligned}) != len(study.items):
        raise ValueError("Aligned item join cardinality mismatch.")
    # Validate canonical score/label and model identity before downstream analysis.
    classification_metrics((row.item.target for row in aligned), (row.prediction for row in aligned),
                           predictor.model_id)
    return aligned, {"items": len(aligned), "unique_model_inputs": len(inputs),
                     "model_predictions": len(returned), "trial_join_count": len(study.trials)}


def human_response(trial, target):
    if trial.exclusion is not None or trial.response is None:
        return None
    return int(trial.response == target)


def classify_rt(trial, policy, target):
    """Mutually exclusive RT inclusion/exclusion reasons; return milliseconds."""
    if policy.rt_measure is None:
        return "not-applicable", None
    if trial.exclusion is not None:
        return "protocol-excluded", None
    value = trial.rt_value
    if value is None:
        return "missing", None
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value <= 0:
        return "invalid", None
    ms = float(value) * (1000 if policy.rt_unit == "s" else 1)
    if not isfinite(ms):
        return "invalid", None
    if not policy.min_ms <= ms <= policy.max_ms:
        return "out-of-range", None
    if policy.correct_only and human_response(trial, target) != 1:
        return "not-correct-response", None
    return "included", ms


def _mean(values):
    return float(np.mean(values)) if len(values) else None


def _item_means(observations):
    """Mean repeats within participant×item; equal participant weight within item."""
    return {item: _mean([_mean(values) for values in people.values()])
            for item, people in observations.items() if people}


def group_analysis(study, aligned, paradigm, condition, model_id):
    """Return a privacy-safe group summary and private in-memory cluster observations."""
    if not isinstance(study, ValidatedStudy):
        raise ValueError("Validate fictional study before group analysis.")
    study = study.validate()
    if (paradigm, condition) not in study.groups:
        raise ValueError("Unknown group.")
    expected = {item.key: item for item in study.items}
    supplied = {}
    for row in aligned:
        if not isinstance(row, AlignedItem) or row.item.key in supplied or expected.get(row.item.key) != row.item:
            raise ValueError("Aligned item table does not match the validated study.")
        supplied[row.item.key] = row
    if set(supplied) != set(expected):
        raise ValueError("Missing or duplicate aligned items.")
    policy = next(p for p in study.design.paradigms if p.name == paradigm)
    subset = {key: row for key, row in supplied.items() if key[:2] == (paradigm, condition)}
    trials = [t for t in study.trials if t.item_key in subset]
    responses, rt_observations = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    human_counts = Counter(protocol_excluded=0, missing_response=0, answered=0, correct=0)
    rt_counts = Counter({key: 0 for key in ("not-applicable", "protocol-excluded", "missing", "invalid",
                                            "out-of-range", "not-correct-response", "included")})
    protocol_counts = Counter()
    participants = set()
    observed_items = set()
    rt_values = []
    for trial in trials:
        target = subset[trial.item_key].item.target
        observed_items.add(trial.item_key)
        participants.add(trial.participant_id)
        if trial.exclusion is not None:
            human_counts["protocol_excluded"] += 1
            protocol_counts[trial.exclusion] += 1
        else:
            correct = human_response(trial, target)
            if correct is None:
                human_counts["missing_response"] += 1
            else:
                human_counts["answered"] += 1
                human_counts["correct"] += correct
                responses[trial.item_key][trial.participant_id].append(correct)
        reason, value = classify_rt(trial, policy, target)
        rt_counts[reason] += 1
        if value is not None:
            rt_values.append(value)
            rt_observations[trial.item_key][trial.participant_id].append(value)
    observed_human = _item_means(responses)
    observed_rt = _item_means(rt_observations)
    valid_response_denominator = len(trials) - human_counts["protocol_excluded"]
    answered = human_counts["answered"]
    item_model_metrics = classification_metrics((row.item.target for row in subset.values()),
                                                (row.prediction for row in subset.values()), model_id)
    probabilities = {key: row.model_gold_probability for key, row in subset.items()}
    correctness = {
        "trials": len(trials), **dict(human_counts),
        "eligible_trials": valid_response_denominator,
        "accuracy_including_missing_response": (human_counts["correct"] / valid_response_denominator
                                                if valid_response_denominator else None),
        "answered_accuracy": human_counts["correct"] / answered if answered else None,
        "items_with_responses": len(observed_human),
        "equal_item_equal_participant_accuracy": _mean(list(observed_human.values())),
        "policy": "protocol exclusions removed; missing answers retained in strict eligible denominator",
        "protocol_exclusions": dict(sorted(protocol_counts.items())),
    }
    if rt_values:
        q1, median, q3 = np.quantile(rt_values, (.25, .5, .75))
        rt_summary = {"mean_ms": _mean(rt_values), "median_ms": float(median), "iqr_ms": float(q3 - q1)}
    else:
        rt_summary = {"mean_ms": None, "median_ms": None, "iqr_ms": None}
    rt = {"status": "not-applicable" if policy.rt_measure is None else "defined",
          "measure": policy.rt_measure, "declared_unit": policy.rt_unit,
          "inclusive_bounds_ms": [policy.min_ms, policy.max_ms] if policy.rt_measure else None,
          "correct_only": policy.correct_only, "total_trials": len(trials),
          "reason_counts": dict(rt_counts), **rt_summary,
          "items_with_valid_rt": len(observed_rt),
          "equal_item_equal_participant_mean_ms": _mean(list(observed_rt.values())),
          "policy": "convert declared units only; no cross-paradigm or cross-measure pooling"}
    if sum(rt_counts.values()) != len(trials):
        raise ValueError("RT count reconciliation failed.")
    if human_counts["protocol_excluded"] + human_counts["missing_response"] + answered != len(trials):
        raise ValueError("Human response count reconciliation failed.")
    summary = {"paradigm": paradigm, "condition": condition,
               "items": len(subset), "items_without_trials": len(subset) - len(observed_items),
               "participants": len(participants), "trials": len(trials),
               "model_item_metrics": item_model_metrics, "human": correctness, "rt": rt}
    # These are deliberately retained only in memory by the report pipeline.
    return summary, probabilities, dict(responses), dict(rt_observations)
