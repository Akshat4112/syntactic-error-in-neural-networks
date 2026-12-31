"""Bounded aggregate-only cohort journal with exact plan/receipt identities."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import tempfile


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _hash(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def runtime_metadata():
    versions = {}
    for package in ("numpy", "pandas", "torch", "tensorflow", "keras", "transformers", "tokenizers",
                    "scikit-learn", "scipy", "gensim", "safetensors"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {"python": sys.version.split()[0], "platform": platform.platform(),
            "machine": platform.machine(), "packages": versions,
            "cuda_visibility": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS")}


def _read(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 2 * 1024 * 1024:
        raise ValueError("Missing or invalid bounded journal receipt.")
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic(path, payload):
    if path.exists() or path.is_symlink():
        raise ValueError("Journal receipt already exists.")
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", prefix=".receipt-", dir=path.parent, delete=False) as handle:
            temp = Path(handle.name)
            handle.write(_canonical(payload))
            handle.flush()
            os.fsync(handle.fileno())
        if path.exists() or path.is_symlink():
            raise ValueError("Concurrent journal writers are unsupported.")
        os.replace(temp, path)
        temp = None
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


class CohortJournal:
    """Completed model/split receipts only; interruption mid-split reruns that split.

    One trusted writer and a durable filesystem are required. Checksums are
    integrity checks, not signatures or proof of licensing or hardware.
    """

    def __init__(self, root, plan):
        root = Path(root)
        if root.is_symlink() or "human_behavior_data" in root.resolve().parts:
            raise ValueError("Use direct journal directory outside historical human data.")
        self.root = root
        self.plan_sha256 = _hash(plan)
        path = root / "plan.json"
        if root.exists():
            if not root.is_dir():
                raise ValueError("Invalid journal directory.")
            if path.exists() or path.is_symlink():
                if _read(path) != plan:
                    raise ValueError("Resume plan differs from the original run.")
            elif any(root.iterdir()):
                raise ValueError("Cannot create resume plan in nonempty unrelated directory.")
            else:
                _atomic(path, plan)
        else:
            root.mkdir(parents=True, exist_ok=False)
            _atomic(path, plan)

    def _path(self, model_id, split):
        return self.root / (_hash([model_id, split]) + ".json")

    def get(self, model_id, split, current_hash):
        path = self._path(model_id, split)
        if not path.exists() and not path.is_symlink():
            return None
        envelope = _read(path)
        if not isinstance(envelope, dict) or set(envelope) != {"payload", "sha256"}:
            raise ValueError("Invalid journal receipt envelope.")
        payload = envelope["payload"]
        if not isinstance(payload, dict) or envelope["sha256"] != _hash(payload):
            raise ValueError("Journal receipt checksum mismatch.")
        if any((payload.get("schema_version") != 1, payload.get("plan_sha256") != self.plan_sha256,
                payload.get("model_id") != model_id, payload.get("split") != split)):
            raise ValueError("Journal receipt identity mismatch.")
        receipt, result = payload.get("split_receipt"), payload.get("result")
        if not isinstance(receipt, dict) or not isinstance(result, dict) or not isinstance(result.get("overall"), dict):
            raise ValueError("Invalid journal receipt structure.")
        if any((receipt.get("sha256") != current_hash, result.get("status") != receipt.get("status"),
                result["overall"].get("total") != receipt.get("count"))):
            raise ValueError("Journal receipt differs from current split or denominator.")
        return result, receipt

    def put(self, model_id, split, result, receipt):
        payload = {"schema_version": 1, "plan_sha256": self.plan_sha256, "model_id": model_id,
                   "split": split, "result": result, "split_receipt": receipt}
        _atomic(self._path(model_id, split), {"payload": payload, "sha256": _hash(payload)})
