"""Typed, bounded fictional study input; original study access stays blocked."""
from dataclasses import dataclass
import hashlib
import json
from math import isfinite
from numbers import Real
import re

FIXTURE_SCOPE = "fictional-fixture"
FIXTURE_SOURCE = "syntaxbench-fictional-study-v1"
HUMAN_BLOCK = (
    "Historical human behavioral data are blocked: study provenance, consent/use rights, "
    "schema, measures and disclosure rules must be verified before an adapter is authorized. "
    "Use human-fixture for fictional analysis only."
)
MAX_ITEMS = 128
MAX_TRIALS = 4096
EXCLUSIONS = {"fixture-timeout", "fixture-protocol", "fixture-withdrawn"}


def _fixture_identifier(value):
    return isinstance(value, str) and re.fullmatch(r"fixture-[A-Za-z0-9._-]{1,60}", value) is not None


def _response(value):
    return value is None or (type(value) is int and value in (0, 1))


@dataclass(frozen=True)
class ParadigmDesign:
    name: str
    conditions: tuple[str, ...]
    rt_measure: str | None = None
    rt_unit: str | None = None
    min_ms: float | None = None
    max_ms: float | None = None
    correct_only: bool = False

    def validate(self):
        if not _fixture_identifier(self.name):
            raise ValueError("Invalid fictional paradigm identifier.")
        if not isinstance(self.conditions, tuple) or not self.conditions:
            raise ValueError("Expected declared fictional conditions.")
        if len(self.conditions) > 8 or not all(map(_fixture_identifier, self.conditions)):
            raise ValueError("Invalid fictional conditions.")
        if len(set(self.conditions)) != len(self.conditions):
            raise ValueError("Invalid or duplicate fictional conditions.")
        if type(self.correct_only) is not bool:
            raise ValueError("RT correctness policy must be explicit.")
        if self.rt_measure is None:
            if any(value is not None for value in (self.rt_unit, self.min_ms, self.max_ms)) or self.correct_only:
                raise ValueError("A paradigm without RT must not declare RT units, bounds or filtering.")
        else:
            if not _fixture_identifier(self.rt_measure) or self.rt_unit not in {"ms", "s"}:
                raise ValueError("Expected named fictional RT measure and explicit unit.")
            if any(isinstance(v, bool) or not isinstance(v, Real) for v in (self.min_ms, self.max_ms)):
                raise ValueError("Expected finite numerical RT bounds in milliseconds.")
            if any((not isfinite(self.min_ms), not isfinite(self.max_ms),
                    self.min_ms <= 0, self.max_ms < self.min_ms)):
                raise ValueError("Invalid RT bounds.")


@dataclass(frozen=True)
class StudyDesign:
    scope: str
    source: str
    paradigms: tuple[ParadigmDesign, ...]


@dataclass(frozen=True)
class StudyItem:
    paradigm: str
    condition: str
    item_id: str
    preamble: str
    target: int

    @property
    def key(self):
        return self.paradigm, self.condition, self.item_id


@dataclass(frozen=True)
class StudyTrial:
    paradigm: str
    condition: str
    item_id: str
    participant_id: str
    trial_index: int
    response: int | None
    rt_value: float | None
    exclusion: str | None = None

    @property
    def item_key(self):
        return self.paradigm, self.condition, self.item_id

    @property
    def key(self):
        return (*self.item_key, self.participant_id, self.trial_index)


@dataclass(frozen=True)
class ValidatedStudy:
    design: StudyDesign
    items: tuple[StudyItem, ...]
    trials: tuple[StudyTrial, ...]
    groups: tuple[tuple[str, str], ...]

    def validate(self):
        """Revalidate even manually constructed objects before analysis."""
        expected = validate_study(self.design, self.items, self.trials)
        if expected.groups != self.groups:
            raise ValueError("Study groups differ from the validated design.")
        return expected


def validate_study(design, items, trials):
    # Check scope and source before inspecting any item/trial iterable.
    if not isinstance(design, StudyDesign) or design.scope != FIXTURE_SCOPE or design.source != FIXTURE_SOURCE:
        raise PermissionError(HUMAN_BLOCK)
    if not isinstance(design.paradigms, tuple) or not 1 <= len(design.paradigms) <= 8:
        raise ValueError("Expected a declared fictional study design.")
    policies = {}
    groups = []
    for policy in design.paradigms:
        if not isinstance(policy, ParadigmDesign):
            raise ValueError("Expected typed paradigm design.")
        policy.validate()
        if policy.name in policies:
            raise ValueError("Duplicate paradigm design.")
        policies[policy.name] = policy
        groups.extend((policy.name, condition) for condition in policy.conditions)
    groups = tuple(groups)
    group_set = set(groups)
    if not isinstance(items, (tuple, list)) or not isinstance(trials, (tuple, list)):
        raise ValueError("Only bounded in-memory fictional collections are supported.")
    if not 0 < len(items) <= MAX_ITEMS or len(trials) > MAX_TRIALS:
        raise ValueError("Fictional study exceeds item/trial limits or is empty.")
    item_table = {}
    targets_by_preamble = {}
    for item in items:
        if not isinstance(item, StudyItem):
            raise ValueError("Expected typed fictional item.")
        if not all(map(_fixture_identifier, (item.paradigm, item.condition, item.item_id))):
            raise ValueError("Invalid fictional item key.")
        if (item.paradigm, item.condition) not in group_set:
            raise ValueError("Unknown group or invalid fictional item ID.")
        if not isinstance(item.preamble, str) or not item.preamble.strip() or len(item.preamble) > 1024:
            raise ValueError("Invalid fictional preamble.")
        if type(item.target) is not int or item.target not in (0, 1):
            raise ValueError("Grammatical target must use canonical label 0 or 1.")
        if item.key in item_table:
            raise ValueError("Duplicate item key.")
        if item.preamble in targets_by_preamble and targets_by_preamble[item.preamble] != item.target:
            raise ValueError("Same model preamble has conflicting grammatical targets.")
        targets_by_preamble[item.preamble] = item.target
        item_table[item.key] = item
    trial_keys = set()
    for trial in trials:
        if not isinstance(trial, StudyTrial):
            raise ValueError("Expected typed fictional trial.")
        if not all(map(_fixture_identifier, (trial.paradigm, trial.condition, trial.item_id))):
            raise ValueError("Invalid fictional trial item key.")
        if trial.item_key not in item_table:
            raise ValueError("Trial references a missing item/condition key.")
        if not _fixture_identifier(trial.participant_id) or type(trial.trial_index) is not int or trial.trial_index <= 0:
            raise ValueError("Trial needs a fictional participant ID and positive repeated-trial index.")
        if trial.key in trial_keys:
            raise ValueError("Duplicate repeated-trial key.")
        trial_keys.add(trial.key)
        if not _response(trial.response):
            raise ValueError("Human response must be canonical 0, 1 or missing.")
        if trial.exclusion is not None:
            if not isinstance(trial.exclusion, str) or trial.exclusion not in EXCLUSIONS:
                raise ValueError("Unknown declared protocol exclusion.")
        if policies[trial.paradigm].rt_measure is None and trial.rt_value is not None:
            raise ValueError("Unexpected RT in paradigm without a declared RT measure.")
    return ValidatedStudy(design, tuple(items), tuple(trials), groups)


def design_receipt(study):
    """Receipt for the artificial measurement/exclusion design, not raw records."""
    from dataclasses import asdict

    design = asdict(study.design)
    canonical = json.dumps(design, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(canonical).hexdigest()


def fixture_input_receipt(study):
    """Hash canonical fictional analysis inputs; invalid RTs are represented by type/category."""
    def rt_repr(value):
        if value is None:
            return ["missing"]
        if isinstance(value, bool):
            return ["invalid-type", "bool"]
        if isinstance(value, Real):
            return ["number", float(value).hex()]
        return ["invalid-type", type(value).__name__]

    payload = {
        "items": [[*i.key, i.preamble, i.target] for i in study.items],
        "trials": [[*t.key, t.response, rt_repr(t.rt_value), t.exclusion] for t in study.trials],
    }
    encoded = json.dumps(payload, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()
