"""Length and annotated distance stratification; no invented syntactic proxies."""
from dataclasses import dataclass
from itertools import islice

from .metrics import MetricsAccumulator

LENGTH_BINS = ("1-5", "6-10", "11-20", "21+")
DISTANCE_BINS = ("1", "2-3", "4-7", "8+", "unknown")


@dataclass(frozen=True)
class SubjectAnnotation:
    """Zero-based token offsets on whitespace-v1 preamble + next verb."""
    subject_index: int
    target_index: int
    source: str
    tokenization: str = "whitespace-v1"


@dataclass(frozen=True)
class AgreementRow:
    label: int
    preamble: str
    annotation: SubjectAnnotation | None = None


def _tokens(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected a nonempty preamble.")
    return text.split()


def length_bin(preamble):
    count = len(_tokens(preamble))
    if count <= 5:
        return "1-5"
    if count <= 10:
        return "6-10"
    if count <= 20:
        return "11-20"
    return "21+"


def distance_bin(preamble, annotation=None):
    count = len(_tokens(preamble))
    if annotation is None:
        return "unknown"
    if not isinstance(annotation, SubjectAnnotation):
        raise ValueError("Expected a typed subject annotation.")
    if any((annotation.tokenization != "whitespace-v1", not isinstance(annotation.source, str),
            not annotation.source, type(annotation.subject_index) is not int,
            type(annotation.target_index) is not int)):
        raise ValueError("Invalid annotation provenance or token indices.")
    if annotation.target_index != count or not 0 <= annotation.subject_index < count:
        raise ValueError("Annotation must point to a subject in the preamble and the next-token target.")
    distance = annotation.target_index - annotation.subject_index
    if distance == 1:
        return "1"
    if distance <= 3:
        return "2-3"
    if distance <= 7:
        return "4-7"
    return "8+"


def _row(record):
    if isinstance(record, AgreementRow):
        return record
    label, preamble = record
    return AgreementRow(label, preamble)


def evaluate_cohort(predictor, records, batch_size=128):
    """Score one cohort once, and derive all length/distance bins from those predictions."""
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("Batch size must be a positive integer.")
    overall = MetricsAccumulator(predictor.model_id)
    lengths = {key: MetricsAccumulator(predictor.model_id) for key in LENGTH_BINS}
    distances = {key: MetricsAccumulator(predictor.model_id) for key in DISTANCE_BINS}
    sources = {}
    iterator = iter(records)
    while True:
        batch = [_row(record) for record in islice(iterator, batch_size)]
        if not batch:
            break
        grouping = [(length_bin(row.preamble), distance_bin(row.preamble, row.annotation)) for row in batch]
        predictions = predictor.predict([row.preamble for row in batch])
        if len(predictions) != len(batch):
            raise ValueError("Prediction count differs from cohort size.")
        for row, prediction, (length, distance) in zip(batch, predictions, grouping):
            overall.update(row.label, prediction)
            lengths[length].update(row.label, prediction)
            distances[distance].update(row.label, prediction)
            if row.annotation is not None:
                source = row.annotation.source
                sources[source] = sources.get(source, 0) + 1
    return {
        "overall": overall.result(),
        "length": {key: metric.result() for key, metric in lengths.items()},
        "distance": {key: metric.result() for key, metric in distances.items()},
        "length_definition": "whitespace-v1 preamble token count, inclusive bin boundaries",
        "distance_definition": "annotated next-verb index minus subject index; no proxy for missing annotations",
        "annotation_sources": sources,
    }


def evaluate_attractor_bins(predictor, bins, batch_size=128):
    """Keep 0–5 official cohort membership separate; do not pool overlapping rows."""
    if any(type(key) is not int or not 0 <= key <= 5 for key in bins):
        raise ValueError("Expected attractor bin keys 0 through 5.")
    report = {}
    for key in range(6):
        result = evaluate_cohort(predictor, bins.get(key, ()), batch_size)
        result["status"] = ("missing" if key not in bins else
                            "empty" if result["overall"]["total"] == 0 else "evaluated")
        report[str(key)] = result
    return report
