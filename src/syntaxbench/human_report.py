"""Aggregate-only fictional human/model report; no historical study file input."""
import csv
import json
from pathlib import Path
import re

import numpy as np

from .artifacts import digest
from .experiment import _source_fingerprint
from .human_analysis import align_predictions, group_analysis
from .human_statistics import holm_adjust, item_association
from .human_study import (FIXTURE_SCOPE, FIXTURE_SOURCE, ParadigmDesign, StudyDesign, StudyItem,
                          StudyTrial, ValidatedStudy, design_receipt, fixture_input_receipt, validate_study)
from .prediction import Predictor


def _safe_model_id(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9._/-]{1,100}", value) is not None


def build_report(study, predictor, *, seed=7, bootstrap_draws=399, permutations=399):
    if not isinstance(study, ValidatedStudy):
        raise ValueError("Validate fictional study before reporting.")
    study = study.validate()
    if not isinstance(predictor, Predictor) or not _safe_model_id(predictor.model_id):
        raise ValueError("Expected fixture predictor with safe model ID.")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Seed must be an unsigned 32-bit integer.")
    aligned, alignment = align_predictions(study, predictor)
    groups = []
    associations = []
    for index, (paradigm, condition) in enumerate(study.groups):
        summary, probabilities, responses, rt_observations = group_analysis(
            study, aligned, paradigm, condition, predictor.model_id)
        for offset, (outcome, observations) in enumerate(
                (("human-binary-response", responses), ("rt-item-mean-ms", rt_observations))):
            analysis = item_association(probabilities, observations, seed=(seed + 2 * index + offset) % 2**32,
                                        bootstrap_draws=bootstrap_draws, permutations=permutations)
            analysis["outcome"] = outcome
            associations.append(analysis)
        summary["associations"] = associations[-2:]
        groups.append(summary)
    adjusted = holm_adjust([result["p_permutation"] for result in associations])
    tested = sum(value is not None for value in adjusted)
    for result, value in zip(associations, adjusted):
        result["p_holm"] = value
        result["multiplicity_family_size"] = tested
    if sum(group["items"] for group in groups) != len(study.items):
        raise ValueError("Group item denominators do not reconcile.")
    if sum(group["trials"] for group in groups) != len(study.trials):
        raise ValueError("Group trial denominators do not reconcile.")
    return {
        "schema_version": 1, "scope": FIXTURE_SCOPE, "source": FIXTURE_SOURCE,
        "design_sha256": design_receipt(study), "fixture_input_sha256": fixture_input_receipt(study),
        "source_sha256": _source_fingerprint(), "model_id": predictor.model_id,
        "data_use_status": "fictional-only; original human study blocked",
        "alignment": alignment,
        "counts": {"items": len(study.items), "trials": len(study.trials),
                   "participant_paradigm_keys": len({(trial.paradigm, trial.participant_id) for trial in study.trials}),
                   "groups": len(groups)},
        "analysis": {"seed": seed, "bootstrap_draws": bootstrap_draws, "permutations": permutations,
                     "multiple_testing": "Holm across available tests of declared groups and outcomes",
                     "multiplicity_family_size": tested},
        "groups": groups,
        "limitations": [
            "All study items, participants, responses and timings are fictional; default scores are scripted.",
            "This is not a measured result for SPEEDED_RSVP, SPEEDED_SPR or UNSPEEDED.",
            "Grammatical target, binary human response and model prediction are distinct variables.",
            "RT measures and units are declared within artificial paradigms only; never pooled.",
            "Item-level exploratory associations are not mixed-effects or population-level inference.",
            "No original behavioral data access, publication or participant-level export is authorized.",
        ],
    }


def _row(group):
    human, rt, model = group["human"], group["rt"], group["model_item_metrics"]
    output = {"paradigm": group["paradigm"], "condition": group["condition"],
              "items": group["items"], "participants": group["participants"], "trials": group["trials"],
              "items_without_trials": group["items_without_trials"],
              "model_item_accuracy": model["accuracy"], "model_item_coverage": model["coverage"],
              "human_eligible_trials": human["eligible_trials"], "human_answered": human["answered"],
              "human_correct": human["correct"], "human_protocol_excluded": human["protocol_excluded"],
              "human_missing_response": human["missing_response"],
              "human_strict_trial_accuracy": human["accuracy_including_missing_response"],
              "human_equal_item_equal_participant_accuracy": human["equal_item_equal_participant_accuracy"],
              "rt_measure": rt["measure"], "rt_status": rt["status"], "rt_original_unit": rt["declared_unit"],
              **{f"rt_{key}": value for key, value in rt["reason_counts"].items()},
              "rt_mean_ms": rt["mean_ms"], "rt_median_ms": rt["median_ms"], "rt_iqr_ms": rt["iqr_ms"]}
    for association in group["associations"]:
        prefix = "response" if association["outcome"] == "human-binary-response" else "rt"
        lower, upper = association["bootstrap_ci_95"] or (None, None)
        output.update({f"{prefix}_association_items": association["items"],
                       f"{prefix}_association_participants": association["participants"],
                       f"{prefix}_pearson_r": association["effect_r"],
                       f"{prefix}_bootstrap_valid": association["bootstrap_draws_valid"],
                       f"{prefix}_bootstrap_lower": lower, f"{prefix}_bootstrap_upper": upper,
                       f"{prefix}_permutation_p": association["p_permutation"],
                       f"{prefix}_holm_p": association["p_holm"]})
    return output


def _display(value):
    return "—" if value is None else f"{value:.3f}"


def _markdown(payload):
    rows = ["# Fictional human–model analysis",
            "", "**Synthetic engineering fixture only. No human behavioral data were accessed or evaluated.**",
            "", "Original study provenance, consent/use rights, measures and disclosure review remain blocked.",
            "", "| Paradigm | Condition | Items | Participants | Trials | Model item accuracy | "
            "Human answered trial accuracy | RT median (ms) |",
            "|---|---|---:|---:|---:|---:|---:|---:|"]
    for group in payload["groups"]:
        rows.append(f"| {group['paradigm']} | {group['condition']} | {group['items']} | "
                    f"{group['participants']} | {group['trials']} | "
                    f"{_display(group['model_item_metrics']['accuracy'])} | "
                    f"{_display(group['human']['answered_accuracy'])} | "
                    f"{_display(group['rt']['median_ms'])} |")
    rows.extend(["", "## Exploratory associations", "",
                 "| Paradigm | Condition | Outcome | Items | Participants | Pearson r | Crossed bootstrap 95% | Holm p |",
                 "|---|---|---|---:|---:|---:|---:|---:|"])
    for group in payload["groups"]:
        for result in group["associations"]:
            interval = result["bootstrap_ci_95"]
            bounds = f"[{_display(interval[0])}, {_display(interval[1])}]" if interval is not None else "—"
            rows.append(f"| {group['paradigm']} | {group['condition']} | {result['outcome']} | "
                        f"{result['items']} | {result['participants']} | {_display(result['effect_r'])} | "
                        f"{bounds} | {_display(result['p_holm'])} |")
    rows.extend(["", "Full denominators, exclusion reasons and method metadata: human-report.json and metrics.csv.",
                 "", "## Limitations", "", *[f"- {line}" for line in payload["limitations"]], ""])
    return "\n".join(rows)


def write_report(output_dir, study, predictor, **analysis):
    # Accept only validated in-memory fictional data; never a source file path.
    root = Path(output_dir)
    if "human_behavior_data" in root.resolve().parts:
        raise PermissionError("Do not write fictional reports into historical human data directories.")
    if root.exists() or root.is_symlink():
        raise FileExistsError("Fictional report output directory already exists.")
    payload = build_report(study, predictor, **analysis)
    root.mkdir(parents=True, exist_ok=False)
    report = root / "human-report.json"
    report.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    markdown = root / "summary.md"
    markdown.write_text(_markdown(payload), encoding="utf-8")
    table = root / "metrics.csv"
    rows = [_row(group) for group in payload["groups"]]
    with table.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    receipt = {"schema_version": 1, "scope": FIXTURE_SCOPE,
               "files": {path.name: digest(path) for path in (report, markdown, table)}}
    (root / "receipt.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return root


class ScriptedFixtureModel:
    """By-construction artificial scores; never described as learned efficacy."""

    def __init__(self, probabilities):
        self.probabilities = probabilities.copy()

    def predict_proba(self, texts):
        plural = np.array([self.probabilities[text] for text in texts], dtype=float)
        return np.column_stack((1 - plural, plural))


def make_fictional_study():
    conditions = ("fixture-matching", "fixture-attractor")
    policies = (
        ParadigmDesign("fixture-speeded-rsvp", conditions, "fixture-response-latency", "ms", 100, 2500, True),
        ParadigmDesign("fixture-self-paced", conditions, "fixture-critical-word-latency", "s", 80, 3000, False),
        ParadigmDesign("fixture-unspeeded", conditions),
    )
    subjects = (("pilot", "pilots"), ("gardener", "gardeners"), ("sailor", "sailors"),
                ("driver", "drivers"), ("robot", "robots"), ("baker", "bakers"))
    distractors = (("gate", "gates"), ("boat", "boats"), ("cabin", "cabins"),
                   ("cart", "carts"), ("bridge", "bridges"), ("bench", "benches"))
    items, trials, probabilities = [], [], {}
    for paradigm_index, policy in enumerate(policies):
        for condition_index, condition in enumerate(conditions):
            for index, (subject_forms, distractor_forms) in enumerate(zip(subjects, distractors)):
                target = index % 2
                distractor_label = target if condition_index == 0 else 1 - target
                preamble = f"the {subject_forms[target]} beside the {distractor_forms[distractor_label]}"
                gold_probability = .56 + .07 * index - .03 * condition_index
                probabilities[preamble] = gold_probability if target == 1 else 1 - gold_probability
                key = (policy.name, condition, f"fixture-item-{index}")
                items.append(StudyItem(*key, preamble, target))
                for participant in range(5):
                    for repeat in (1, 2):
                        correctness_threshold = ((participant * 2 + repeat + paradigm_index) % 10) / 10
                        response = target if correctness_threshold < gold_probability else 1 - target
                        protocol = None
                        if (index, participant, repeat) == (0, 0, 1):
                            protocol = "fixture-timeout"
                        if (index, participant, repeat) == (1, 1, 1):
                            response = None
                        value = None
                        if policy.rt_measure is not None:
                            latency_ms = 1150 - 90 * index + 10 * participant + 5 * repeat + 20 * condition_index
                            value = latency_ms / 1000 if policy.rt_unit == "s" else latency_ms
                            if (index, participant, repeat) == (2, 2, 1):
                                value = None
                            if (index, participant, repeat) == (3, 3, 2):
                                value = -1
                            if (index, participant, repeat) == (4, 4, 1):
                                value = 20 if policy.rt_unit == "s" else 20000
                        trials.append(StudyTrial(*key, f"fixture-person-{participant}", repeat,
                                                 response, value, protocol))
    design = StudyDesign(FIXTURE_SCOPE, FIXTURE_SOURCE, policies)
    study = validate_study(design, items, trials)
    predictor = Predictor(ScriptedFixtureModel(probabilities), "fixture-scripted-probability-v1")
    return study, predictor


def run_human_fixture(output_dir, *, seed=7):
    study, predictor = make_fictional_study()
    return write_report(output_dir, study, predictor, seed=seed)
