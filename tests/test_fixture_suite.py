import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from syntaxbench.artifacts import digest
from syntaxbench.fixture_suite import verify_suite, release_readiness


def _cli(*args, expected=0):
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
           "WANDB_DISABLED": "true", "MPLBACKEND": "Agg", "OMP_NUM_THREADS": "1"}
    result = subprocess.run([sys.executable, "-m", "syntaxbench", *map(str, args)], capture_output=True,
                            text=True, timeout=180, env=env)
    assert result.returncode == expected, result.stderr[-3000:]
    return result.stdout


def test_full_fixture_cli_and_fail_closed_release(tmp_path):
    root = tmp_path / "suite"
    assert Path(_cli("fixture-suite", "--output", root).strip()) == root
    receipt = verify_suite(root)
    assert receipt["model"] == "logistic" and receipt["scope"] == "fictional-fixture"
    assert receipt["files"]["report/dashboard.html"] == digest(root / "report/dashboard.html")
    payload = json.loads((root / "benchmark/benchmark.json").read_text())
    assert payload["split_receipts"]["test"]["count"] == 4
    majority = next(row for row in payload["models"] if row["kind"] == "majority")
    assert majority["splits"]["test"]["overall"]["accuracy"] == 0.5
    status = json.loads(_cli("release-readiness", "--suite", root))
    assert status["fixture_verified"] and not status["ready_for_release"]
    assert len(status["blockers"]) >= 5
    assert json.loads(_cli("release-readiness", "--suite", root, "--require-ready", expected=2)) == status
    _cli("fixture-suite", "--output", root, expected=2)
    (root / "report/dashboard.html").write_text("tampered")
    with pytest.raises(ValueError, match="checksum"):
        verify_suite(root)


def test_recurrent_fixture_end_to_end(tmp_path):
    pytest.importorskip("torch")
    root = tmp_path / "recurrent"
    _cli("fixture-suite", "--output", root, "--recurrent")
    receipt = verify_suite(root)
    run = json.loads((root / "runs" / receipt["run_id"] / "run.json").read_text())
    assert len(run["epochs"]) == 2 and run["status"] == "success"
    benchmark = json.loads((root / "benchmark" / "benchmark.json").read_text())
    assert {row["kind"] for row in benchmark["models"]} == {"majority", "logistic", "rnn"}


def test_preflight_refuses_nonfixture_and_missing_artifact(tmp_path):
    with pytest.raises(ValueError):
        release_readiness(tmp_path)
    root = tmp_path / "suite"
    _cli("fixture-suite", "--output", root)
    (root / "benchmark/metrics.csv").unlink()
    with pytest.raises(ValueError, match="Missing"):
        release_readiness(root)
