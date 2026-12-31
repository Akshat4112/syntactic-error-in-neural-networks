import os
import shutil
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

import pytest

from syntaxbench.artifacts import digest
from syntaxbench.demo import EXAMPLES, HEADERS, TOKEN_HEADERS, compare, create_registry, launch_options


@pytest.fixture
def registry(tmp_path):
    return create_registry(tmp_path)


def test_fixture_predictions_and_revisions(registry):
    text = next(iter(EXAMPLES))
    status, reference, scores, tokens = compare(registry, text, ["majority", "logistic", "bert"])
    assert "uncalibrated" in status
    assert reference.startswith("Known synthetic reference:")
    assert scores[0][3:5] == ["Unavailable", "Unavailable"]
    assert scores[1][0] == "logistic"
    assert 0.5 <= float(scores[1][3]) <= 1
    assert len(scores[1][-1]) == 64
    assert scores[2][2:5] == ["Unavailable"] * 3
    assert len(tokens) == len(text.split())
    for row in tokens:
        assert row[2] == text[int(row[3]):int(row[4])]
        assert -1 <= float(row[6]) <= 1
    assert compare(registry, "The unknown subject", ["logistic"])[1] == "Unknown for custom preamble"


@pytest.mark.parametrize("text,models", [("", ["logistic"]), ("x" * 1025, ["logistic"]),
                                         ("x " * 129, ["logistic"]), ("the dog", []),
                                         ("the dog", ["missing"]), ("the dog", ["logistic"] * 2)])
def test_invalid_input(registry, text, models):
    _, _, scores, tokens = compare(registry, text, models)
    assert not scores and not tokens


def test_checkpoint_refusal(tmp_path):
    src = tmp_path / "source"
    src.mkdir()
    create_registry(src)
    folder = src / "logistic"
    sha = digest(folder / "artifact-manifest.json")
    out = tmp_path / "output"
    out.mkdir()
    with pytest.raises(ValueError, match="Explicit"):
        create_registry(out, [("logistic", sha, folder)])
    loaded = create_registry(out, [("logistic", sha, folder)], allow_local_fixture_checkpoints=True)
    assert loaded["logistic"].revision == sha
    assert loaded["logistic"].predictor is not None
    (folder / "model.json").write_text("{}")
    corrupt = tmp_path / "corrupt"
    corrupt.mkdir()
    loaded = create_registry(corrupt, [("logistic", sha, folder)], allow_local_fixture_checkpoints=True)
    assert loaded["logistic"].predictor is None
    assert "unverified" in loaded["logistic"].status
    missing = tmp_path / "missing"
    missing.mkdir()
    loaded = create_registry(missing, [("logistic", sha, tmp_path / "nonexistent")],
                             allow_local_fixture_checkpoints=True)
    assert loaded["logistic"].predictor is None


def test_recurrent_real_checkpoint(registry):
    pytest.importorskip("torch")
    assert registry["rnn"].predictor is not None
    _, _, rows, tokens = compare(registry, next(iter(EXAMPLES)), ["logistic", "rnn"])
    assert all(0.5 <= float(row[3]) <= 1 for row in rows)
    assert {row[0] for row in tokens} == {"logistic", "rnn"}


def test_private_config(tmp_path):
    options = launch_options(tmp_path, [tmp_path / "checkpoint"])
    assert options["server_name"] == "127.0.0.1"
    assert options["share"] is options["run_history"] is options["enable_monitoring"] is False
    assert options["strict_cors"] and options["allowed_paths"] == options["trusted_origins"] == []
    assert str(tmp_path / "checkpoint") in options["blocked_paths"]
    assert options["max_file_size"] == 1


def test_cli_http_real_inference(tmp_path):
    gradio = pytest.importorskip("gradio")
    assert gradio.__version__ == "6.34.0"
    from gradio_client import Client

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    # Launch the same module entry point as users, in a fresh loopback-only process.
    env = {**os.environ, "GRADIO_ANALYTICS_ENABLED": "False", "GRADIO_SHARE": "False",
           "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
           "TRANSFORMERS_OFFLINE": "1", "NO_PROXY": "127.0.0.1,localhost",
           "no_proxy": "127.0.0.1,localhost"}
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        env.pop(key, None)
    with (tmp_path / "local-launch.log").open("w+") as log:
        process = subprocess.Popen([sys.executable, "-m", "syntaxbench.cli", "--project-root", str(tmp_path),
                                    "demo", "--port", str(port)], env=env, stdout=log, stderr=log)
        try:
            for _ in range(120):
                if process.poll() is not None:
                    log.seek(0)
                    pytest.fail("Demo startup failed: " + log.read()[-3000:])
                try:
                    with urlopen(url, timeout=1) as response:
                        if response.status == 200:
                            break
                except OSError:
                    time.sleep(0.5)
            else:
                log.seek(0)
                pytest.fail("Demo startup timed out: " + log.read()[-3000:])
            client = Client(url, verbose=False)
            text = next(iter(EXAMPLES))
            status, ref, rows, tokens = client.predict(text, ["majority", "logistic"], api_name="/compare")
            assert "uncalibrated" in status and ref.startswith("Known synthetic reference")
            assert rows["headers"] == HEADERS
            assert rows["data"][0][3] == "Unavailable"
            assert float(rows["data"][1][3]) >= 0.5
            assert tokens["headers"] == TOKEN_HEADERS
            assert all(row[2] == text[int(row[3]):int(row[4])] for row in tokens["data"])
            status, ref, _, _ = client.predict("The unknown subject", ["logistic"], api_name="/compare")
            assert ref == "Unknown for custom preamble"
            status, _, _, _ = client.predict("", ["logistic"], api_name="/compare")
            assert status.startswith("Enter a nonempty")
            print("Actual CLI launch and local HTTP inference, custom and invalid input passed.")
            _browser_smoke(url)
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def _browser_smoke(url):
    required = os.environ.get("SYNTAXBENCH_REQUIRE_DEMO_BROWSER") == "1"
    executable = next((path for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser")
                       if (path := shutil.which(name))), None)
    if executable is None or subprocess.run([executable, "--version"], capture_output=True, timeout=15).returncode:
        assert not required, "Required preinstalled Chromium is unavailable"
        return
    try:
        from playwright.sync_api import sync_playwright, expect
    except ImportError:
        assert not required, "Required browser harness unavailable"
        return
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=executable, headless=True,
                                             args=["--no-sandbox", "--disable-background-networking"])
        try:
            page = browser.new_page(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
            page.goto(url, wait_until="domcontentloaded")
            expect(page.get_by_role("button", name="Compare agreement predictions")).to_be_visible(timeout=30000)
            expect(page.locator("#demo-preamble textarea")).to_be_visible()
            page.locator("#demo-preamble textarea").fill(next(iter(EXAMPLES)))
            page.get_by_role("button", name="Compare agreement predictions").click()
            expect(page.locator("#demo-reference textarea")).to_have_value(
                "Known synthetic reference: " + ("Plural" if next(iter(EXAMPLES.values())) else "Singular"), timeout=30000)
            expect(page.locator("#demo-predictions")).to_be_visible()
            expect(page.locator("#demo-attribution")).to_be_visible()
            # Data tables may scroll internally; the page must not horizontally overflow.
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 2")
            page.locator("#demo-preamble textarea").focus()
            expect(page.locator("#demo-preamble textarea")).to_be_focused()
            print("Hosted narrow-viewport browser render, actual button inference and input focus passed.")
        finally:
            browser.close()
