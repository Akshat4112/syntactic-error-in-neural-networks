"""Read primary partition records with bound provenance and bounded fixture scope."""
import hashlib
from pathlib import Path

from .validation import SPLITS, parse_record

PRIMARY = {"train", "validation", "test"}
FIXTURE_MAX_ROWS = 256
FIXTURE_MAX_BYTES = 256 * 1024


class PartitionStream:
    """Single-use primary record stream; receipt exists only after full consumption."""

    def __init__(self, project_root, split, fixture_scope):
        if split not in PRIMARY:
            raise ValueError("Expected a primary partition.")
        if "human_behavior_data" in Path(project_root).resolve().parts:
            raise ValueError("Historical human study data must not be accessed.")
        self.split = split
        self.path = Path(project_root) / "data/rnn_agr_simple" / SPLITS[split]
        self.fixture_scope = fixture_scope
        self.receipt = None
        self.started = False

    def __iter__(self):
        if self.started:
            raise ValueError("Primary partition stream cannot be reused.")
        self.started = True
        if self.path.is_symlink() or not self.path.is_file():
            raise FileNotFoundError(f"Missing or non-regular partition: {self.split}")
        if self.fixture_scope and self.path.stat().st_size > FIXTURE_MAX_BYTES:
            raise ValueError("Fixture partition exceeds the permitted byte bound.")
        checksum = hashlib.sha256()
        count = size = 0
        with self.path.open("rb") as stream:
            for raw in stream:
                size += len(raw)
                if self.fixture_scope and (count >= FIXTURE_MAX_ROWS or size > FIXTURE_MAX_BYTES):
                    raise ValueError("Fixture partition exceeds the permitted row/byte bound.")
                checksum.update(raw)
                count += 1
                yield parse_record(raw.decode("utf-8"))
        if not count:
            raise ValueError(f"Empty split: {self.split}")
        self.receipt = {"count": count, "sha256": checksum.hexdigest()}


def read_partition(project_root, split, fixture_scope):
    stream = PartitionStream(project_root, split, fixture_scope)
    records = list(stream)
    return records, stream.receipt
