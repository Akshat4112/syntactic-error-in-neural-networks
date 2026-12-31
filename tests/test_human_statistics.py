import pytest

from syntaxbench.human_statistics import holm_adjust, item_association


def test_known_effect_and_crossed_bootstrap_reproducibility():
    scores = {str(i): float(i) for i in range(6)}
    observations = {str(i): {"a": [float(i), float(i)], "b": [i + .1]} for i in range(6)}
    first = item_association(scores, observations, seed=3, bootstrap_draws=99, permutations=99)
    second = item_association(scores, observations, seed=3, bootstrap_draws=99, permutations=99)
    assert first == second
    assert first["items"] == 6 and first["participants"] == 2
    assert first["effect_r"] == pytest.approx(1)
    assert first["bootstrap_ci_95"] == pytest.approx([1, 1])
    assert first["bootstrap_draws_valid"] >= 80
    assert 0 < first["p_permutation"] <= 1
    negative = {key: -value for key, value in scores.items()}
    assert item_association(negative, observations, bootstrap_draws=99, permutations=99)["effect_r"] == pytest.approx(-1)


def test_missing_constant_and_invalid_associations():
    scores = {"a": .4, "b": .5, "c": None}
    observations = {"a": {"x": [1]}, "b": {"x": [1]}, "c": {"x": [1]}}
    result = item_association(scores, observations, bootstrap_draws=25, permutations=25)
    assert result["candidate_items"] == 3 and result["items"] == 2 and result["excluded_items"] == 1
    assert result["effect_r"] is None and result["bootstrap_ci_95"] is None and result["p_permutation"] is None
    with pytest.raises(ValueError, match="finite"):
        item_association({"a": 1.0}, {"a": {"x": [float("nan")]}}, bootstrap_draws=25, permutations=25)
    with pytest.raises(ValueError):
        item_association({}, {}, seed=True)


def test_holm_missing_and_monotonic_adjustment():
    adjusted = holm_adjust([.01, .04, .03, None])
    assert adjusted[:3] == pytest.approx([.03, .06, .06]) and adjusted[3] is None
    assert holm_adjust([None, None]) == [None, None]
    with pytest.raises(ValueError):
        holm_adjust([1.1])
