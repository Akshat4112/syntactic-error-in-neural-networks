"""Exploratory item associations with crossed item/participant resampling."""
from collections import Counter
import math
from numbers import Real

import numpy as np


def _finite(value):
    return not isinstance(value, bool) and isinstance(value, Real) and math.isfinite(value)


def _pearson(x, y):
    if len(x) != len(y) or len(x) < 3:
        return None
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    dx, dy = x - x.mean(), y - y.mean()
    denominator = np.linalg.norm(dx) * np.linalg.norm(dy)
    if not denominator or not np.isfinite(denominator):
        return None
    return float(np.clip(np.dot(dx, dy) / denominator, -1.0, 1.0))


def _participant_means(scores, observations):
    table = {}
    for item, people in observations.items():
        score = scores.get(item)
        if score is None:
            continue
        if not _finite(score):
            raise ValueError("Nonfinite model association score.")
        means = {}
        for participant, values in people.items():
            if not values:
                continue
            if not all(map(_finite, values)):
                raise ValueError("Association requires finite, prefiltered observations.")
            mean = float(np.mean(values))
            if not math.isfinite(mean):
                raise ValueError("Nonfinite participant/item mean.")
            means[participant] = mean
        if means:
            table[item] = (float(score), means)
    return table


def item_association(scores, observations, *, seed=7, bootstrap_draws=399, permutations=399):
    """Correlate model scores with equal-participant item means.

    Repeated trials are averaged within participant × item first. Bootstrap
    sampling crosses item and participant clusters, conditional on the frozen
    model. Permutation p values shuffle model scores across items within one
    supplied paradigm/condition and are exploratory under exchangeability.
    """
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Seed must be an unsigned 32-bit integer.")
    if any(type(n) is not int or not 25 <= n <= 10000 for n in (bootstrap_draws, permutations)):
        raise ValueError("Resample counts must be integers from 25 through 10000.")
    table = _participant_means(scores, observations)
    items = sorted(table)
    participants = sorted({participant for _, means in table.values() for participant in means})
    n_items, n_participants = len(items), len(participants)
    x = [table[item][0] for item in items]
    y = [float(np.mean(list(table[item][1].values()))) for item in items]
    effect = _pearson(x, y)
    result = {
        "method": "Pearson r on equal-participant item means",
        "model_score": "uncalibrated probability of grammatical target",
        "items": n_items, "participants": n_participants, "candidate_items": len(scores),
        "excluded_items": len(scores) - n_items,
        "effect_r": effect, "bootstrap_ci_95": None, "p_permutation": None,
        "bootstrap_draws_requested": bootstrap_draws, "bootstrap_draws_valid": 0,
        "permutations_requested": permutations, "permutations_valid": 0, "seed": seed,
        "limitation": "Exploratory; crossed item/participant clusters, conditional on frozen model. "
                      "Permutation assumes within-condition item exchangeability; no mixed-effects "
                      "or population-level claim without verified study design.",
        "status": "computed" if effect is not None and n_participants >= 2 else "insufficient-or-constant",
    }
    if effect is None or n_participants < 2:
        return result

    rng = np.random.default_rng(seed)
    bootstrap = []
    for _ in range(bootstrap_draws):
        sampled_items = rng.integers(0, n_items, size=n_items)
        participant_counts = Counter(participants[index] for index in
                                     rng.integers(0, n_participants, size=n_participants))
        sample_x, sample_y = [], []
        for index in sampled_items:
            item = items[index]
            score, means = table[item]
            weights = [(value, participant_counts[participant])
                       for participant, value in means.items() if participant_counts[participant]]
            denominator = sum(weight for _, weight in weights)
            if denominator:
                sample_x.append(score)
                sample_y.append(sum(value * weight for value, weight in weights) / denominator)
        value = _pearson(sample_x, sample_y)
        if value is not None:
            bootstrap.append(value)
    result["bootstrap_draws_valid"] = len(bootstrap)
    if len(bootstrap) >= max(20, math.ceil(.8 * bootstrap_draws)):
        result["bootstrap_ci_95"] = [float(v) for v in np.quantile(bootstrap, (.025, .975))]

    valid = extreme = 0
    for _ in range(permutations):
        value = _pearson(rng.permutation(x), y)
        if value is not None:
            valid += 1
            extreme += int(abs(value) >= abs(effect) - 1e-12)
    result["permutations_valid"] = valid
    if valid:
        result["p_permutation"] = (extreme + 1) / (valid + 1)
    return result


def holm_adjust(p_values):
    """Holm step-down familywise multiplicity correction; missing p stays null."""
    adjusted = [None] * len(p_values)
    present = []
    for index, value in enumerate(p_values):
        if value is None:
            continue
        if not _finite(value) or not 0 <= value <= 1:
            raise ValueError("P values must be finite in [0, 1] or null.")
        present.append((float(value), index))
    present.sort()
    running_max = 0.0
    for rank, (value, index) in enumerate(present):
        running_max = max(running_max, min(1.0, value * (len(present) - rank)))
        adjusted[index] = running_max
    return adjusted
