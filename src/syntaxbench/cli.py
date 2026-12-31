import argparse
from pathlib import Path


def main(argv=None, project_root=None):
    parser = argparse.ArgumentParser(description="Syntactic Agreement in Neural Networks")
    parser.add_argument("--project-root", type=Path, default=project_root or Path.cwd(),
                        help="Workspace containing data, models and figures (default: current directory)")
    subparsers = parser.add_subparsers(dest="command", required=True)

    fetch = subparsers.add_parser("fetch", help="Explicitly retrieve verified raw data")
    fetch.add_argument("--sha256", help="Override pinned archive SHA-256")
    fetch.add_argument("--offline", action="store_true")

    subparsers.add_parser("validate", help="Validate raw splits and write integrity manifest")

    prep = subparsers.add_parser("preprocess", help="Preprocess data")
    prep.add_argument("--download", action="store_true", help="Download raw data first")

    prep.add_argument("--sha256", help="Trusted archive SHA-256 for explicit download")

    train = subparsers.add_parser("train", help="Train a model")
    train.add_argument("--model", choices=["lstm", "bert", "distilbert", "roberta"], required=True, help="Model to train")
    train.add_argument("--epochs", type=int, default=10, help="Number of training epochs (default: 10)")

    train.add_argument("--source", help="Trusted local encoder checkpoint or explicitly permitted remote model")
    train.add_argument("--revision", help="Immutable remote model commit (40 hex characters)")
    train.add_argument("--allow-remote-model", action="store_true")
    train.add_argument("--batch-size", type=int, default=8)
    train.add_argument("--max-length", type=int, default=128)
    train.add_argument("--seed", type=int, default=7)
    train.add_argument("--data-scope", choices=["fixture", "official-splits"], default="fixture")
    train.add_argument("--confirm-authorized-data", action="store_true")
    train.add_argument("--device", choices=["cpu", "auto"], default="cpu")

    exp = subparsers.add_parser("experiment", help="Run a validated local supervised model profile")
    exp.add_argument("--config", type=Path, required=True)
    exp.add_argument("--runs", type=Path, default=Path("runs"))
    exp.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=JSON")
    exp.add_argument("--commit", help="Declared full Git commit for the executed source")
    exp.add_argument("--confirm-authorized-data", action="store_true")
    exp.add_argument("--encoder-source", type=Path, help="Trusted local encoder source (never remote)")
    exp.add_argument("--confirm-authorized-model", action="store_true")

    identity = subparsers.add_parser("encoder-source-hash", help="Hash an explicitly authorized local encoder source")
    identity.add_argument("--source", type=Path, required=True)
    identity.add_argument("--confirm-authorized-model", action="store_true")

    bench = subparsers.add_parser("benchmark-fixture", help="Compare majority and logistic on bounded fictional data")
    bench.add_argument("--output", type=Path, required=True)
    bench.add_argument("--seed", type=int, default=7)

    research = subparsers.add_parser("research-fixture", help="Render verified fictional research receipts")
    research.add_argument("--benchmark", type=Path, required=True)
    research.add_argument("--human", type=Path)
    research.add_argument("--learning", type=Path)
    research.add_argument("--output", type=Path, required=True)

    perturb = subparsers.add_parser("perturbation-fixture", help="Evaluate controlled original template pairs")
    perturb.add_argument("--output", type=Path, required=True)
    perturb.add_argument("--seed", type=int, default=7)

    human = subparsers.add_parser("human-fixture", help="Run bounded fictional human–model analysis")
    human.add_argument("--output", type=Path, required=True)
    human.add_argument("--seed", type=int, default=7)

    demo = subparsers.add_parser("demo", help="Launch a private loopback-only fictional checkpoint playground")
    demo.add_argument("--port", type=int, default=7860)
    demo.add_argument("--checkpoint", action="append", nargs=3, metavar=("KIND", "MANIFEST_SHA256", "DIRECTORY"), default=[])
    demo.add_argument("--allow-local-fixture-checkpoints", action="store_true")

    suite = subparsers.add_parser("fixture-suite", help="Run the full original fictional reproducibility exercise")
    suite.add_argument("--output", type=Path, required=True)
    suite.add_argument("--recurrent", action="store_true", help="Include a two-epoch CPU RNN instead of one-fit logistic")

    ready = subparsers.add_parser("release-readiness", help="Verify fixture evidence and report unresolved release gates")
    ready.add_argument("--suite", type=Path, required=True)
    ready.add_argument("--require-ready", action="store_true", help="Exit nonzero when release gates remain")

    blimp = subparsers.add_parser("blimp-integrity", help="Audit approved local pinned BLiMP files; no model scoring")
    blimp.add_argument("--source", type=Path, required=True)
    blimp.add_argument("--output", type=Path, required=True)
    blimp.add_argument("--confirm-authorized-data", action="store_true")

    evl = subparsers.add_parser("evaluate", help="Legacy human-study evaluator (blocked pending authorization)")
    evl.add_argument("--model", choices=["lstm", "rnn", "bert"], required=True, help="Model to evaluate")

    args = parser.parse_args(argv)

    if args.command == "fetch":
        from .fetch import fetch_dataset
        try:
            print(fetch_dataset(args.project_root, args.sha256, args.offline))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))

    elif args.command == "validate":
        from .validation import write_manifest
        try:
            print(write_manifest(args.project_root))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))

    elif args.command == "preprocess":
        from .dataset import dataset
        data_obj = dataset(project_root=args.project_root)
        if args.download:
            data_obj.download_data(args.sha256)
        data_obj.preprocess_data()

    elif args.command == "train":
        if args.model == "lstm":
            from .train import training_model
            train_obj = training_model(project_root=args.project_root)
            train_obj.prepare_training()
            train_obj.train_lstm(num_epochs=args.epochs)
        else:
            if not args.source:
                parser.error("--source is required for encoder training")
            from .transformer import train_encoder
            try:
                output = args.project_root / "models" / f"training_model_{args.model}_full_data"
                print(train_encoder(args.project_root, args.model, args.source, output,
                                    revision=args.revision, allow_remote=args.allow_remote_model,
                                    epochs=args.epochs, batch_size=args.batch_size,
                                    max_length=args.max_length, seed=args.seed, device=args.device,
                                    data_scope=args.data_scope,
                                    confirm_authorized_data=args.confirm_authorized_data))
            except (OSError, ValueError) as exc:
                parser.error(str(exc))

    elif args.command == "experiment":
        from .config import ExperimentConfig
        from .experiment import run_experiment
        try:
            config = ExperimentConfig.load(args.config, args.overrides)
            runs = args.runs if args.runs.is_absolute() else args.project_root / args.runs
            print(run_experiment(args.project_root, config, runs, declared_commit=args.commit,
                                 confirm_authorized_data=args.confirm_authorized_data,
                                 encoder_source=args.encoder_source, confirm_authorized_model=args.confirm_authorized_model))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))

    elif args.command == "encoder-source-hash":
        from .cross_family import source_tree_sha256
        try:
            print(source_tree_sha256(args.source, confirm_authorized_model=args.confirm_authorized_model))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))

    elif args.command == "benchmark-fixture":
        from .benchmark import ModelSpec, run_fixture_comparison
        from .experiment_data import read_partition
        from .logistic import LogisticBaseline
        from .prediction import Predictor
        try:
            records, _ = read_partition(args.project_root, "train", fixture_scope=True)
            model = LogisticBaseline.fit(records, seed=args.seed)
            spec = ModelSpec("logistic", args.seed, Predictor(model, "logistic-fixture"),
                             {"training_scope": "fictional-fixture"})
            print(run_fixture_comparison(args.project_root, [spec], args.output))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))

    elif args.command == "research-fixture":
        from .research_report import build_research_fixture
        try:
            print(build_research_fixture(args.benchmark, args.output, human_root=args.human,
                                         learning_root=args.learning))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))

    elif args.command == "perturbation-fixture":
        from .perturbations import write_perturbation_fixture
        try:
            print(write_perturbation_fixture(args.output, seed=args.seed))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))

    elif args.command == "human-fixture":
        from .human_report import run_human_fixture
        try:
            print(run_human_fixture(args.output, seed=args.seed))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))

    elif args.command == "demo":
        from .demo import run_demo
        if not 1024 <= args.port <= 65535:
            parser.error("Use a port between 1024 and 65535.")
        try:
            run_demo(args.project_root, args.checkpoint, allow_local_fixture_checkpoints=args.allow_local_fixture_checkpoints,
                     port=args.port)
        except ImportError:
            parser.error("Install the isolated demo dependencies in a dedicated environment (.[demo]).")
        except (OSError, ValueError) as exc:
            parser.error(str(exc))

    elif args.command == "fixture-suite":
        from .fixture_suite import run_fixture_suite
        try:
            print(run_fixture_suite(args.output, recurrent=args.recurrent))
        except (OSError, ValueError, ImportError) as exc:
            parser.error(str(exc))

    elif args.command == "release-readiness":
        import json
        from .fixture_suite import release_readiness
        try:
            readiness = release_readiness(args.suite)
            print(json.dumps(readiness, indent=2, sort_keys=True))
            if args.require_ready and not readiness["ready_for_release"]:
                raise SystemExit(2)
        except (OSError, ValueError, ImportError) as exc:
            parser.error(str(exc))

    elif args.command == "blimp-integrity":
        from .minimal_pairs import write_blimp_integrity_audit
        try:
            print(write_blimp_integrity_audit(args.source, args.output, confirm_authorized_data=args.confirm_authorized_data))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))

    elif args.command == "evaluate":
        from .human_study import HUMAN_BLOCK
        parser.error(HUMAN_BLOCK)


if __name__ == "__main__":
    main()
