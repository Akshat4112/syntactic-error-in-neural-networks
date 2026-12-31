import csv
from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from syntaxbench.artifacts import digest
from syntaxbench.benchmark import ModelSpec, run_fixture_comparison
from syntaxbench.cli import main
from syntaxbench.config import ExperimentConfig
from syntaxbench.experiment import run_experiment
from syntaxbench.human_report import make_fictional_study, write_report
from syntaxbench.logistic import LogisticBaseline
from syntaxbench.prediction import Predictor
from syntaxbench.report_sources import load_benchmark_fixture, load_learning_fixture
from syntaxbench.research_report import build_research_fixture


@pytest.fixture
def fixture_sources(tmp_path):
    pytest.importorskip("sklearn")
    raw = tmp_path / "data/rnn_agr_simple"
    raw.mkdir(parents=True)
    train = [(0, "the dog"), (1, "the dogs"), (0, "a cat"), (1, "two cats")]
    (raw / "numpred.train").write_text("VBZ\tthe dog\nVBP\tthe dogs\nVBZ\ta cat\nVBP\ttwo cats\n")
    (raw / "numpred.val").write_text("VBZ\tvalidation dog\nVBP\tvalidation cats\n")
    (raw / "numpred.test").write_text("VBZ\ttest bird\nVBP\tthe birds beside the gate\n")
    (raw / "numpred.test.0").write_text("VBZ\ttest bird\n")
    (raw / "numpred.test.1").write_text("VBP\tthe birds beside the gate\n")
    (raw / "numpred.test.2").write_text("")
    checkpoint = run_experiment(tmp_path, ExperimentConfig(model="logistic", epochs=1), tmp_path / "runs")
    logistic = LogisticBaseline.fit(train)
    spec = ModelSpec("logistic", 7, Predictor(logistic, "logistic-fixture"),
                     {"training_scope": "fictional-fixture"})
    benchmark = run_fixture_comparison(tmp_path, [spec], tmp_path / "benchmark")
    study, predictor = make_fictional_study()
    human = write_report(tmp_path / "human-fixture", study, predictor, bootstrap_draws=25, permutations=25)
    return benchmark, human, checkpoint


class Inspector(HTMLParser):
    def __init__(self):
        super().__init__()
        self.selects, self.labels = set(), set()
        self.captions, self.live = 0, 0
        self.scripts = []
        self.current = None
        self.has_noscript = False
        self.external_scripts = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "select":
            self.selects.add(attrs["id"])
        if tag == "label":
            self.labels.add(attrs["for"])
        if tag == "caption":
            self.captions += 1
        if attrs.get("aria-live") == "polite":
            self.live += 1
        if tag == "noscript":
            self.has_noscript = True
        if tag == "script":
            self.current = ""
            self.external_scripts |= "src" in attrs

    def handle_data(self, data):
        if self.current is not None:
            self.current += data

    def handle_endtag(self, tag):
        if tag == "script":
            self.scripts.append(self.current)
            self.current = None


def test_verified_report_pack_and_actual_dashboard_filters(fixture_sources, tmp_path):
    pytest.importorskip("matplotlib")
    benchmark, human, learning = fixture_sources
    output = tmp_path / "research"
    main(["research-fixture", "--benchmark", str(benchmark), "--human", str(human),
          "--learning", str(learning), "--output", str(output)])
    receipt = json.loads((output / "receipt.json").read_text())
    assert receipt["scope"] == "fictional-fixture"
    expected = {"research-report.md", "dashboard.html", "source-ledger.json",
                *(f"figures/{name}.svg" for name in
                  ("attractors", "confusion", "length", "calibration", "learning", "human-alignment"))}
    assert set(receipt["files"]) == expected
    for name, sha in receipt["files"].items():
        assert digest(output / name) == sha
        if name.endswith(".svg"):
            assert "FICTIONAL FIXTURE" in (output / name).read_text()
    report = (output / "research-report.md").read_text()
    assert "No official benchmark" in report and "Not available" in report
    assert "| majority | 2 | 1 | 0 | 0.500 |" in report
    ledger = json.loads((output / "source-ledger.json").read_text())
    assert ledger["benchmark"]["benchmark_json_sha256"] == digest(benchmark / "benchmark.json")
    assert ledger["human"]["human_json_sha256"] == digest(human / "human-report.json")
    assert ledger["learning"]["run_json_sha256"] == digest(learning / "run.json")
    page = (output / "dashboard.html").read_text()
    assert "fixture-person-0" not in page and "fixture-item-0" not in page and "the pilot beside" not in page
    assert "test bird" not in page and "default-src 'none'" in page
    parser = Inspector()
    parser.feed(page)
    assert len(parser.selects) == 6 and parser.selects == parser.labels
    assert parser.captions >= 2 and parser.live == 2 and parser.has_noscript and not parser.external_scripts
    data = json.loads(parser.scripts[0])
    # Execute the actual embedded pure JavaScript filters in Node, not a Python reimplementation.
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node unavailable for JavaScript filter smoke")
    script = parser.scripts[1] + """
const data = JSON.parse(require("fs").readFileSync(0, "utf8"));
const b = module.exports.filterBenchmark(data.benchmark, {model:"majority",split:"test.1",group:"overall",bin:"overall"});
const e = module.exports.filterBenchmark(data.benchmark, {model:"unknown",split:"all",group:"all",bin:"all"});
const h = module.exports.filterHuman(data.human, {paradigm:"all",condition:"fixture-matching"});
console.log(JSON.stringify({b,e,h}));
"""
    completed = subprocess.run([node, "-e", script], input=json.dumps(data), text=True, capture_output=True, check=True)
    result = json.loads(completed.stdout)
    assert len(result["b"]) == 1 and result["b"][0]["total"] == 1 and result["b"][0]["errors"] == 1
    assert result["e"] == [] and len(result["h"]) == 3


def test_optional_missing_and_tampered_receipts(fixture_sources, tmp_path):
    pytest.importorskip("matplotlib")
    benchmark, human, learning = fixture_sources
    output = tmp_path / "partial"
    build_research_fixture(benchmark, output)
    text = (output / "research-report.md").read_text()
    assert "no verified completed fictional experiment run" in text
    assert "no verified fictional human analysis report" in text
    assert not (output / "figures/human-alignment.svg").exists()
    table = benchmark / "metrics.csv"
    with table.open() as stream:
        rows = list(csv.DictReader(stream))
    rows[0]["total"] = "999"
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="checksum"):
        load_benchmark_fixture(benchmark)
    receipt_path = benchmark / "receipt.json"
    receipt = json.loads(receipt_path.read_text())
    receipt["metrics_sha256"] = digest(table)
    receipt_path.write_text(json.dumps(receipt))
    forbidden = tmp_path / "corrupt"
    with pytest.raises(ValueError, match="reconcile"):
        build_research_fixture(benchmark, forbidden, human_root=human, learning_root=learning)
    assert not forbidden.exists()
    receipt["data_scope"] = "verified-official-splits"
    receipt_path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="fictional"):
        load_benchmark_fixture(benchmark)


def test_real_recurrent_learning_curve_fixture(fixture_sources, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("matplotlib")
    benchmark, _, _ = fixture_sources
    run = run_experiment(tmp_path, ExperimentConfig(epochs=2, batch_size=2, embedding_dim=4,
                                                    hidden_dim=5, max_length=8), tmp_path / "runs")
    source = load_learning_fixture(run)
    assert len(source.payload["epochs"]) == 2
    output = tmp_path / "recurrent-pack"
    build_research_fixture(benchmark, output, learning_root=run)
    figure = (output / "figures/learning.svg").read_text()
    assert source.payload["run_id"][:10] in figure
    best_path = Path(run) / "checkpoints/best.json"
    best = json.loads(best_path.read_text())
    best["epoch"] = 99
    best_path.write_text(json.dumps(best))
    with pytest.raises(ValueError, match="selection"):
        load_learning_fixture(run)


def test_optional_headless_browser_dynamic_smoke(fixture_sources, tmp_path):
    """Use a preinstalled Chromium-family binary only; no browser downloads."""
    import os

    executable = next((path for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser")
                       if (path := shutil.which(name))), None)
    if executable is None:
        pytest.skip("No preinstalled Chromium-family browser for dynamic DOM smoke")
    version = subprocess.run([executable, "--version"], capture_output=True, text=True, timeout=15)
    if version.returncode != 0:
        pytest.skip("Preinstalled Chromium launcher is not runnable")
    benchmark, human, _ = fixture_sources
    output = tmp_path / "browser-pack"
    build_research_fixture(benchmark, output, human_root=human)
    html = (output / "dashboard.html").read_text()
    # Test copy only: exercise the exact embedded UI in a real browser DOM.
    check = """
<script>
const status=document.createElement("p");status.id="dynamic-smoke";
try {
  function choose(id,value) {const el=document.getElementById(id);el.value=value;
                            el.dispatchEvent(new Event("change"));}
  choose("benchmark-model","majority");choose("benchmark-split","test.1");
  choose("benchmark-group","overall");choose("benchmark-bin","overall");
  const rows=document.querySelectorAll("#benchmark-body tr");
  if(rows.length!==1 || rows[0].cells[9].textContent!=="1") throw Error("filter");
  choose("benchmark-group","length");
  if(document.querySelectorAll("#benchmark-body tr").length!==0 ||
     !document.getElementById("benchmark-status").textContent.includes("No aggregate")) throw Error("empty");
  choose("human-condition","fixture-matching");
  if(document.querySelectorAll("#human-body tr").length!==3) throw Error("condition");
  document.getElementById("benchmark-model").focus();
  if(document.activeElement.id!=="benchmark-model") throw Error("focus");
  if(document.getElementById("benchmark-status").getAttribute("aria-live")!=="polite") throw Error("live");
  status.textContent="DYNAMIC DOM PASS";
} catch(error) {status.textContent="DYNAMIC DOM FAIL: "+error.message;}
document.body.appendChild(status);
</script>
"""
    copy = output / "dashboard-smoke.html"
    copy.write_text(html.replace("</body>", check + "</body>"), encoding="utf-8")
    environment = dict(os.environ, HOME=str(tmp_path), XDG_CONFIG_HOME=str(tmp_path / "browser-config"))
    result = subprocess.run([executable, "--headless", "--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage",
                             "--disable-background-networking", "--no-first-run", "--no-default-browser-check",
                             "--user-data-dir=" + str(tmp_path / "browser-profile"), "--dump-dom", copy.as_uri()],
                            capture_output=True, text=True, timeout=60, env=environment)
    assert result.returncode == 0, "Preinstalled browser failed during actual dashboard DOM smoke"
    assert '<p id="dynamic-smoke">DYNAMIC DOM PASS</p>' in result.stdout
