"""One-command reproducibility exercise using newly generated invented data only."""
import json
import re
from pathlib import Path

from .artifacts import digest
from .benchmark import ModelSpec, run_fixture_comparison
from .checkpoint import restore
from .config import ExperimentConfig
from .experiment import run_experiment
from .human_report import run_human_fixture
from .logistic import LogisticBaseline
from .perturbations import write_perturbation_fixture
from .prediction import Predictor
from .research_report import build_research_fixture

MARKER = {"schema_version": 1, "scope": "fictional-fixture", "generator": "syntaxbench-fixture-suite-v1"}
PARTITIONS = {
    "numpred.train": "VBZ\tthe dog beyond the crates\nVBP\tthe dogs beyond the crate\nVBZ\ta cat near birds\nVBP\tsome cats near a bird\n",
    "numpred.val": "VBZ\tthe baker beside flowers\nVBP\tthe bakers beside a flower\n",
    "numpred.test": "VBZ\tthe pilot near the gates\nVBP\tthe pilots near the gate\nVBZ\tthe gardener near the boat\nVBP\tthe gardeners near the boats\n",
    "numpred.test.0": "VBZ\tthe gardener near the boat\nVBP\tthe gardeners near the boats\n",
    "numpred.test.1": "VBZ\tthe pilot near the gates\nVBP\tthe pilots near the gate\n",
}
RELEASE_BLOCKERS = (
    "Software ownership and license approval not recorded.",
    "Original benchmark and human-study data rights/disclosure and historical repository remediation unresolved.",
    "Official matched multi-seed model runs, BLiMP and authorized human research not completed.",
    "Approved weights, independent model cards, verified clean download, deployment and hosting/cost approval absent.",
    "Final owner release decision and exact post-merge audit required.",
)


def _root(path):
    resolved = Path(path).resolve()
    if any(part.lower() == "human_behavior_data" for part in resolved.parts):
        raise ValueError("Historical human study data must not be accessed.")
    return resolved


def _write(path, payload):
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _safe_file(root, name):
    rel = Path(name)
    if rel.is_absolute() or ".." in rel.parts or not rel.parts:
        raise ValueError("Unsafe fixture receipt path.")
    name = rel.as_posix()
    fixed = {"fixture-spec.json", "benchmark/benchmark.json", "benchmark/metrics.csv", "benchmark/receipt.json",
             "human/human-report.json", "human/metrics.csv", "human/summary.md", "human/receipt.json",
             "perturbation/perturbations.json", "perturbation/receipt.json", "report/research-report.md",
             "report/dashboard.html", "report/source-ledger.json", "report/receipt.json"}
    fixed |= {"fixture-data/data/rnn_agr_simple/" + part for part in PARTITIONS}
    fixed |= {"report/figures/" + part + ".svg" for part in
              ("attractors", "length", "confusion", "calibration", "learning", "human-alignment")}
    allowed_run = re.fullmatch(r"runs/[a-f0-9]{32}/(?:run.json|config.json|checkpoints/(?:best.json|last.json|"
                               r"epoch-\d{6}/(?:model.json|artifact-manifest.json)))", name)
    if name not in fixed and not allowed_run:
        raise ValueError("Unexpected fixture receipt path.")
    path = root / rel
    if any(p.is_symlink() for p in (path, *path.parents) if p != root.parent):
        raise ValueError("Fixture artifact symlinks are prohibited.")
    if not path.is_file() or path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("Missing or excessive fixture artifact.")
    return path


def verify_suite(output_dir):
    """Verify newly generated fictional receipts only; hashes prove integrity, not origin or rights."""
    root = _root(output_dir)
    marker = _safe_file(root, "fixture-spec.json")
    if marker.stat().st_size > 1024 or json.loads(marker.read_text()) != MARKER:
        raise ValueError("Not a newly generated fictional fixture suite.")
    receipt_path = root / "suite-receipt.json"
    if receipt_path.is_symlink() or not receipt_path.is_file() or receipt_path.stat().st_size > 65536:
        raise ValueError("Missing or excessive fixture suite receipt.")
    receipt = json.loads(receipt_path.read_text())
    if receipt.get("scope") != MARKER["scope"] or receipt.get("schema_version") != 1:
        raise ValueError("Unexpected suite receipt scope.")
    if receipt.get("status") != "success" or receipt.get("model") not in {"logistic", "rnn"}:
        raise ValueError("Incomplete or invalid suite.")
    files = receipt.get("files")
    if not isinstance(files, dict) or not 1 <= len(files) <= 128:
        raise ValueError("Invalid fixture receipt file list.")
    mandatory = {"fixture-spec.json", "benchmark/benchmark.json", "benchmark/receipt.json", "benchmark/metrics.csv",
                 "human/human-report.json", "human/receipt.json", "perturbation/perturbations.json",
                 "perturbation/receipt.json", "report/research-report.md", "report/dashboard.html",
                 "report/receipt.json", "report/source-ledger.json"}
    run_id = receipt.get("run_id")
    if not isinstance(run_id, str) or not re.fullmatch(r"[a-f0-9]{32}", run_id):
        raise ValueError("Invalid fixture run identifier.")
    mandatory |= {f"runs/{run_id}/run.json", f"runs/{run_id}/config.json", f"runs/{run_id}/checkpoints/best.json",
                  f"runs/{run_id}/checkpoints/last.json", "human/metrics.csv", "human/summary.md"}
    mandatory |= {"fixture-data/data/rnn_agr_simple/" + name for name in PARTITIONS}
    mandatory |= {"report/figures/" + name + ".svg" for name in
                  ("attractors", "length", "confusion", "calibration", "learning", "human-alignment")}
    for epoch in range(1, 3 if receipt["model"] == "rnn" else 2):
        mandatory |= {f"runs/{run_id}/checkpoints/epoch-{epoch:06d}/" + name
                      for name in ("model.json", "artifact-manifest.json")}
    if set(files) != mandatory:
        raise ValueError("Incomplete fixture receipt file list.")
    for name, expected in files.items():
        if not isinstance(expected, str) or not re.fullmatch(r"[a-f0-9]{64}", expected):
            raise ValueError("Invalid artifact hash.")
        if digest(_safe_file(root, name)) != expected:
            raise ValueError("Fixture artifact checksum mismatch.")
    # Reconcile the aggregate inputs and checkpoint without accessing other source directories.
    from .report_sources import load_benchmark_fixture, load_human_fixture, load_learning_fixture
    load_benchmark_fixture(root / "benchmark")
    load_human_fixture(root / "human")
    run_root = root / "runs" / run_id
    load_learning_fixture(run_root)
    restore(run_root / "checkpoints", "best", receipt["model"])
    return receipt


def run_fixture_suite(output_dir, *, recurrent=False):
    """Generate an independent fixture workspace, train/reload, benchmark, render and verify."""
    root = _root(output_dir)
    if Path(output_dir).is_symlink() or root.exists():
        raise ValueError("Choose a new, empty output path.")
    root.mkdir(parents=True, exist_ok=False)
    _write(root / "fixture-spec.json", MARKER)
    workspace = root / "fixture-data"
    source = workspace / "data/rnn_agr_simple"
    source.mkdir(parents=True)
    for name, text in PARTITIONS.items():
        (source / name).write_text(text, encoding="utf-8")
    config = ExperimentConfig(model="rnn" if recurrent else "logistic", epochs=2 if recurrent else 1,
                              seed=7, batch_size=2, embedding_dim=4, hidden_dim=5, max_length=16)
    run = run_experiment(workspace, config, root / "runs")
    restored, checkpoint = restore(run / "checkpoints", "best", config.model)
    provenance = {"training_scope": "fictional-fixture", "run_sha256": digest(run / "run.json"),
                  "checkpoint_sha256": checkpoint["manifest_sha256"]}
    specs = [ModelSpec(config.model, 7, Predictor(restored, config.model + "-fixture"), provenance)]
    if recurrent:
        from .experiment_data import read_partition
        records, _ = read_partition(workspace, "train", fixture_scope=True)
        logistic = LogisticBaseline.fit(records, seed=7)
        specs.append(ModelSpec("logistic", 7, Predictor(logistic, "logistic-fixture"),
                               {"training_scope": "fictional-fixture"}))
    bench = run_fixture_comparison(workspace, specs, root / "benchmark")
    human = run_human_fixture(root / "human")
    write_perturbation_fixture(root / "perturbation")
    build_research_fixture(bench, root / "report", human_root=human, learning_root=run)
    files = {path.relative_to(root).as_posix(): digest(path) for path in sorted(root.rglob("*")) if path.is_file()}
    receipt = {"schema_version": 1, "scope": "fictional-fixture", "status": "success",
               "run_id": run.name, "model": config.model, "files": files}
    _write(root / "suite-receipt.json", receipt)
    verify_suite(root)
    return root


def release_readiness(output_dir):
    receipt = verify_suite(output_dir)
    return {"schema_version": 1, "scope": "fictional-fixture-readiness", "fixture_verified": True,
            "fixture_receipt_sha256": digest(_root(output_dir) / "suite-receipt.json"),
            "fixture_artifact_count": len(receipt["files"]), "ready_for_release": False,
            "blockers": list(RELEASE_BLOCKERS),
            "deferred_optional_scope": ["Public demo", "Published checkpoints", "New external model providers"]}
