import json
from pathlib import Path

import pytest

from syntaxbench.fixture_suite import verify_suite


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/fixture-reproducibility.ipynb"


def test_clean_notebook_and_documentation_links():
    notebook = json.loads(NOTEBOOK.read_text())
    assert notebook["nbformat"] == 4
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None and cell["outputs"] == []
    import re
    for path in (ROOT / "README.md", ROOT / "docs/release-readiness.md", ROOT / "docs/reproducibility.md"):
        content = path.read_text()
        for link in re.findall(r"\]\(([^ )]+)\)", content):
            if "://" in link or link.startswith("#"):
                continue
            assert (path.parent / link.split("#")[0]).exists(), f"Broken relative link: {link}"
    readme = (ROOT / "README.md").read_text()
    assert "~93%" not in readme and "~99%" not in readme
    assert "No verified official" in readme


def test_execute_notebook_from_clean_kernel(tmp_path, monkeypatch):
    nbformat = pytest.importorskip("nbformat")
    pytest.importorskip("ipykernel")
    client = pytest.importorskip("nbclient")
    from syntaxbench.artifacts import digest

    root = tmp_path / "notebook-suite"
    monkeypatch.setenv("SYNTAXBENCH_NOTEBOOK_OUTPUT", str(root))
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(notebook)
    # A local kernel uses Jupyter messaging internally, not a public notebook server.
    result = client.NotebookClient(notebook, timeout=180, kernel_name="python3",
                                   resources={"metadata": {"path": str(tmp_path)}}).execute()
    outputs = [out for cell in result.cells if cell.cell_type == "code" for out in cell.outputs]
    assert not any(out.output_type == "error" for out in outputs)
    assert sum("image/svg+xml" in out.get("data", {}) for out in outputs) == 3
    stream = "".join(out.get("text", "") for out in outputs if out.output_type == "stream")
    assert digest(root / "suite-receipt.json") in stream and "Release ready: False" in stream
    assert verify_suite(root)["model"] == "logistic"
    # Executed notebook is an ephemeral CI proof, never committed.
    executed = tmp_path / "executed-fixture.ipynb"
    nbformat.write(result, executed)
    assert executed.stat().st_size > NOTEBOOK.stat().st_size
    print("Clean kernel executed all cells; three SVG outputs, verified artifact receipt and hold-only preflight.")
