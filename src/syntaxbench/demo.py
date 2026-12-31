"""Private, bounded fixture-only playground; no production dataset or remote model access."""
import json
import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from .artifacts import MANIFEST, digest, load_classifier_bundle, save_classifier_bundle, validate_manifest
from .attribution import MAX_CHARS, MAX_SCORED_TOKENS, explain
from .baselines import MajorityBaseline
from .logistic import LogisticBaseline
from .minimal_pairs import synthetic_agreement_cases
from .prediction import Predictor

KINDS = ("logistic", "rnn", "gru", "bilstm", "lstm", "bert", "distilbert", "roberta")
SUPPORTED = KINDS[:4]
TRAIN = ((0, "the dog beyond the crates"), (1, "the dogs beyond the crate"),
         (0, "a cat near the birds"), (1, "some cats near the bird"))
EXAMPLES = {case.row.preamble: case.row.label for case in synthetic_agreement_cases()}
SCORE_NOTE = "Winning-label probability is uncalibrated; unavailable scores are not zero."
ATTR_NOTE = "Signed original minus occluded target probability; sensitivity, not causal proof. Target is the predicted class."
HEADERS = ["Model", "Availability", "Prediction", "Score", "Score semantics", "Manifest SHA-256 / algorithm revision"]
TOKEN_HEADERS = ["Model", "Target", "Token", "Start", "End", "Status", "Signed delta", "Direction and magnitude"]


@dataclass(frozen=True)
class Entry:
    kind: str
    revision: str
    status: str
    predictor: object = None


def _label(value):
    return {0: "Singular", 1: "Plural", None: "Abstained"}[value]


def _bundle(kind, root, expected):
    """Only operator-selected trusted local fixture bundles; size and scope checked before load."""
    if kind not in SUPPORTED:
        return Entry(kind, "Unavailable", "Model family not supported in isolated demo profile")
    if not isinstance(expected, str) or not re.fullmatch(r"[a-f0-9]{64}", expected):
        return Entry(kind, "Unavailable", "Expected manifest SHA-256 is required")
    root = Path(root)
    try:
        # Never inspect any original-study directory (including symlink aliases).
        resolved = root.resolve()
        if any("human" in part.lower() and ("data" in part.lower() or "behavior" in part.lower())
               for part in resolved.parts):
            raise ValueError("Prohibited source")
        if root.is_symlink() or not root.is_dir():
            raise ValueError("Missing or nonregular bundle")
        manifest_path = root / MANIFEST
        model_path = root / "model.json"
        if any(path.is_symlink() or not path.is_file() for path in (manifest_path, model_path)):
            raise ValueError("Missing or nonregular model file")
        if manifest_path.stat().st_size > 65536 or model_path.stat().st_size > 16 * 1024 * 1024:
            raise ValueError("Excessive fixture bundle size")
        if digest(manifest_path) != expected:
            raise ValueError("Manifest revision mismatch")
        manifest = validate_manifest(root, kind, ("model.json",))
        config = manifest["config"]
        if not isinstance(config.get("training"), dict) or config["training"].get("data_scope") != "fixture":
            raise ValueError("Only verified fixture training scope accepted")
        payload = json.loads(model_path.read_text(encoding="utf-8"))
        vocabulary = payload.get("vocabulary")
        if not isinstance(vocabulary, dict) or len(vocabulary) > 4096:
            raise ValueError("Fixture vocabulary constraint")
        if kind != "logistic":
            for key, limit in (("embedding_dim", 128), ("hidden_dim", 128), ("max_length", 128)):
                if type(payload.get(key)) is not int or not 1 <= payload[key] <= limit:
                    raise ValueError("Fixture recurrent shape constraint")
        model = load_classifier_bundle(root, kind)
        predictor = Predictor(model, kind)
        # Actual checked inference before offering this model.
        predictor.predict(["the smoke test"])
        return Entry(kind, expected, "Available (verified fixture)", predictor)
    except ImportError:
        return Entry(kind, "Unavailable", "Required local CPU model runtime not installed")
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, AttributeError):
        return Entry(kind, "Unavailable", "Missing, incompatible, invalid or unverified fixture checkpoint")


def create_registry(workspace, checkpoints=(), *, allow_local_fixture_checkpoints=False):
    """Generate actual tiny models from original invented text; optionally use trusted fixtures."""
    workspace = Path(workspace)
    if workspace.is_symlink() or not workspace.is_dir() or any(workspace.iterdir()):
        raise ValueError("Use a new empty fixture workspace")
    if checkpoints and not allow_local_fixture_checkpoints:
        raise ValueError("Explicit trusted-local fixture permission is required")
    selected = {}
    for kind, expected, path in checkpoints:
        if kind not in SUPPORTED or kind in selected:
            raise ValueError("Specify each supported checkpoint kind at most once")
        selected[kind] = (expected, path)
    entries = {"majority": Entry("majority", "majority-fixture-v1", "Available (fictional control)",
                                 Predictor(MajorityBaseline.fit(TRAIN), "majority"))}
    for kind in KINDS:
        if kind in selected:
            expected, path = selected[kind]
            entries[kind] = _bundle(kind, path, expected)
        elif kind in ("logistic", "rnn"):
            try:
                if kind == "logistic":
                    model = LogisticBaseline.fit(TRAIN, seed=7)
                else:
                    from .rnn import VanillaRNNClassifier
                    model = VanillaRNNClassifier.fit(TRAIN, seed=7, epochs=2, batch_size=4,
                                                     embedding_dim=8, hidden_dim=8, max_length=32)
                folder = workspace / kind
                manifest = save_classifier_bundle(model, folder, kind, {"data_scope": "fixture",
                                                                        "seed": 7, "source": "invented-demo-v1"})
                entries[kind] = _bundle(kind, folder, digest(manifest))
            except ImportError:
                entries[kind] = Entry(kind, "Unavailable", "Required local CPU model runtime not installed")
        elif kind in SUPPORTED:
            entries[kind] = Entry(kind, "Unavailable", "No verified local fixture checkpoint")
        else:
            entries[kind] = Entry(kind, "Unavailable", "Not supported in isolated demo profile")
    return entries


def availability_rows(registry):
    return [[entry.kind, entry.status, entry.revision] for entry in registry.values()]


def compare(registry, preamble, chosen):
    """Shared bounded callback; ground-truth examples stay outside model inputs."""
    if not isinstance(preamble, str) or not preamble.strip():
        return "Enter a nonempty preamble.", "Unknown", [], []
    if len(preamble) > MAX_CHARS or len(preamble.split()) > MAX_SCORED_TOKENS:
        return f"Limit: {MAX_CHARS} characters and {MAX_SCORED_TOKENS} whitespace tokens.", "Unknown", [], []
    ref = "Unknown for custom preamble"
    if preamble in EXAMPLES:
        ref = f"Known synthetic reference: {_label(EXAMPLES[preamble])}"
    if not isinstance(chosen, (list, tuple)) or not chosen:
        return "Select at least one available model.", ref, [], []
    if len(chosen) > len(registry) or any(not isinstance(item, str) for item in chosen):
        return "Invalid model selection.", ref, [], []
    if len(set(chosen)) != len(chosen) or any(item not in registry for item in chosen):
        return "Invalid model selection.", ref, [], []
    scores, tokens = [], []
    for kind in chosen:
        entry = registry[kind]
        if entry.predictor is None:
            scores.append([kind, entry.status, "Unavailable", "Unavailable", "Unavailable", entry.revision])
            continue
        try:
            pred = entry.predictor.predict([preamble])[0]
        except (RuntimeError, ValueError, TypeError, OSError):
            scores.append([kind, "Inference failed", "Unavailable", "Unavailable", "Unavailable", entry.revision])
            continue
        score = f"{pred.score:.5f}" if pred.score_kind == "uncalibrated_probability" else "Unavailable"
        semantics = "Uncalibrated winning-label probability" if pred.score is not None else "Unavailable"
        scores.append([kind, entry.status, _label(pred.label), score, semantics, entry.revision])
        if pred.score is None or pred.label is None:
            continue
        try:
            attribution = explain(entry.predictor.model, preamble, target=pred.label)
        except (RuntimeError, ValueError, TypeError, ImportError, OSError):
            tokens.append([kind, _label(pred.label), "", "", "", "Attribution unavailable", "", ""])
            continue
        for record in sorted(attribution["tokens"] + attribution["unrepresented_spans"], key=lambda row: row["start"]):
            value = record["score"]
            bar = "Unavailable"
            if value is not None:
                direction = "Positive" if value > 0 else "Negative" if value < 0 else "Zero"
                bar = f"{direction}: " + "▮" * max(1, round(20 * abs(value))) if value else direction
            tokens.append([kind, _label(pred.label), record["text"], str(record["start"]), str(record["end"]),
                           record["status"], f"{value:+.6f}" if value is not None else "Unavailable", bar])
    return "Fictional checkpoint demonstration only. " + SCORE_NOTE, ref, scores, tokens


def build_app(registry):
    import gradio as gr

    ready = [kind for kind, entry in registry.items() if entry.predictor is not None]
    with gr.Blocks(analytics_enabled=False, title="Syntactic Agreement — private fixture playground") as app:
        gr.Markdown("# Syntactic agreement playground\nLocal-only fictional models. Do not enter confidential data.")
        example = gr.Dropdown(label="Synthetic example", choices=list(EXAMPLES), value=next(iter(EXAMPLES)))
        preamble = gr.Textbox(label="Sentence preamble (without target verb)", value=next(iter(EXAMPLES)), lines=3, elem_id="demo-preamble",
                              info="Maximum 1024 characters / 128 whitespace tokens. Custom references unknown.")
        chosen = gr.CheckboxGroup(label="Available models", choices=ready, value=ready)
        gr.Dataframe(label="All model availability and revisions", headers=["Model", "Status", "Revision"],
                     value=availability_rows(registry), datatype="str", interactive=False, wrap=True)
        run = gr.Button("Compare agreement predictions", variant="primary")
        status = gr.Textbox(label="Status and limitations", interactive=False)
        reference = gr.Textbox(label="Reference answer (independent of predictions)", interactive=False, elem_id="demo-reference")
        gr.Markdown(SCORE_NOTE)
        predictions = gr.Dataframe(label="Model predictions and score semantics", headers=HEADERS,
                                   datatype="str", interactive=False, wrap=True, elem_id="demo-predictions")
        gr.Markdown(ATTR_NOTE + " Signed values and words remain visible without relying on color.")
        attribution = gr.Dataframe(label="Aligned token sensitivity", headers=TOKEN_HEADERS,
                                   datatype="str", interactive=False, wrap=True, elem_id="demo-attribution")
        example.change(lambda text: text, inputs=example, outputs=preamble, api_name=False)
        run.click(lambda text, models: compare(registry, text, models), inputs=[preamble, chosen],
                  outputs=[status, reference, predictions, attribution], api_name="compare", concurrency_limit=1)
    return app


def launch_options(project_root, checkpoint_dirs=()):
    """No public tunnel, persisted history, upload components or served checkpoint paths."""
    roots = [str(Path(project_root).resolve()), str(Path.home().resolve())]
    roots.extend(str(Path(path).resolve()) for path in checkpoint_dirs)
    return {"server_name": "127.0.0.1", "share": False, "run_history": False, "enable_monitoring": False,
            "strict_cors": True, "trusted_origins": [], "mcp_server": False, "pwa": False, "ssr_mode": False,
            "allowed_paths": [], "blocked_paths": roots, "max_file_size": 1, "max_threads": 4,
            "show_error": False, "inbrowser": False, "footer_links": [],
            "css": "#demo-predictions, #demo-attribution {min-width:0;max-width:100%;overflow-x:auto;}"}


def run_demo(project_root, checkpoints=(), *, allow_local_fixture_checkpoints=False, port=7860):
    import os
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    with TemporaryDirectory(prefix="syntaxbench-demo-") as directory:
        registry = create_registry(directory, checkpoints, allow_local_fixture_checkpoints=allow_local_fixture_checkpoints)
        app = build_app(registry)
        app.launch(server_port=port, **launch_options(project_root, [directory] + [path for _, _, path in checkpoints]))
