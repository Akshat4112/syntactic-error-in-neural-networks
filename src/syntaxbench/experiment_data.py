"""Read primary partition records with bound provenance and bounded fixture scope."""
import hashlib
from pathlib import Path

from .validation import SPLITS, parse_record

PRIMARY = {"train", "validation", "test"}
FIXTURE_MAX_ROWS = 256
FIXTURE_MAX_BYTES = 256 * 1024


def read_partition(project_root, split, fixture_scope):
    if split not in PRIMARY:
        raise ValueError("Expected a primary partition.")
    path = Path(project_root) / "data/rnn_agr_simple" / SPLITS[split]
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"Missing or non-regular partition: {split}")
    if fixture_scope and path.stat().st_size > FIXTURE_MAX_BYTES:
        raise ValueError("Fixture partition exceeds the permitted byte bound.")
    checksum = hashlib.sha256()
    records = []
    total = 0
    with path.open("rb") as stream:
        for raw in stream:
            total += len(raw)
            if fixture_scope and (len(records) >= FIXTURE_MAX_ROWS or total > FIXTURE_MAX_BYTES):
                raise ValueError("Fixture partition exceeds the permitted row/byte bound.")
            checksum.update(raw)
            records.append(parse_record(raw.decode("utf-8")))
    if not records:
        raise ValueError(f"Empty split: {split}")
    return records, {"count": len(records), "sha256": checksum.hexdigest()}
