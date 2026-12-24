"""Keep every training run and every model version in MLflow, and choose the served one.

Kaggle writes a report file per run. `import` copies those files into the local MLflow, so
Kaggle never needs access to this computer.

Run with:
    python -m acv.registry import                      # all reports in reports/training
    python -m acv.registry register <run> <folder>     # an exported model becomes a version
    python -m acv.registry promote <version>           # gate first, then "production"
    python -m acv.registry pull [--version N]          # copy it to models/serving
    python -m acv.registry list
"""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path

from mlflow import MlflowClient
from mlflow.store.artifact.runs_artifact_repo import RunsArtifactRepository

from acv.gate import check, collect
from acv.predictor import CONFIG_FILE, MODEL_FILE, TOKENIZER_FILE

DEFAULT_SERVER = "http://127.0.0.1:5000"
EXPERIMENT = "sentiment"
MODEL_NAME = "arabic-sentiment"
PRODUCTION = "production"
TRAINING_DIR = Path("reports/training")
SERVING_DIR = Path("models/serving")
FILES = (CONFIG_FILE, MODEL_FILE, TOKENIZER_FILE)


class GateError(ValueError):
    """The model is below one of the agreed floors."""


def log_training(client: MlflowClient, report_file: Path, extra: Mapping[str, float]) -> str:
    """Copy one training report into MLflow and return the run id. Safe to repeat."""
    content = report_file.read_bytes()
    report = json.loads(content)
    sha256 = hashlib.sha256(content).hexdigest()
    experiment = client.get_experiment_by_name(EXPERIMENT)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(EXPERIMENT)
    found = client.search_runs([experiment_id], f"tags.report_sha256 = '{sha256}'")
    if found:
        run_id = found[0].info.run_id
    else:
        tags = {"data_version": report["data_version"], "report_sha256": sha256}
        run_id = client.create_run(experiment_id, run_name=report_file.stem, tags=tags).info.run_id
        for name, value in report["params"].items():
            client.log_param(run_id, name, value)
        for epoch in report["history"]:
            for name, value in epoch.items():
                if name != "epoch" and isinstance(value, int | float):
                    client.log_metric(run_id, f"epoch_{name}", value, step=epoch["epoch"])
        client.log_metric(run_id, "asad_macro_f1", report["macro_f1"])
        client.log_metric(run_id, "asad_accuracy", report["accuracy"])
        for label, value in report["f1_per_class"].items():
            client.log_metric(run_id, f"asad_f1_{label}", value)
        client.log_artifact(run_id, str(report_file))
        client.set_terminated(run_id)
    known = client.get_run(run_id).data.metrics
    for name, value in extra.items():
        if known.get(name) != value:
            client.log_metric(run_id, name, value)
    return run_id


def register(client: MlflowClient, run_id: str, folder: Path) -> str:
    """Store an exported model as a new version, linked to the training run it came from."""
    name = _model_name(folder)
    sha256 = _fingerprint(folder)
    _create_model(client)
    for version in client.search_model_versions(f"name = '{MODEL_NAME}'"):
        if version.tags["model"] == name:
            if version.tags["sha256"] != sha256:
                raise ValueError(f"{name} is already registered with other content")
            return version.version
    path = f"model/{name}"
    client.log_artifacts(run_id, str(folder), path)
    tags = {"model": name, "sha256": sha256}
    created = client.create_model_version(
        MODEL_NAME, f"runs:/{run_id}/{path}", run_id=run_id, tags=tags
    )
    return created.version


def promote(client: MlflowClient, version: str) -> None:
    """Make this version the production one. Rolling back is promoting an older version."""
    run_id = client.get_model_version(MODEL_NAME, version).run_id
    problems = check(client.get_run(run_id).data.metrics)
    if problems:
        raise GateError(f"Version {version} does not pass the gate: {'; '.join(problems)}")
    client.set_registered_model_alias(MODEL_NAME, PRODUCTION, version)


def pull(client: MlflowClient, target: Path, version: str | None = None) -> str:
    """Copy a version (production, if none is given) to a folder and return its name."""
    if version is None:
        found = client.get_model_version_by_alias(MODEL_NAME, PRODUCTION)
    else:
        found = client.get_model_version(MODEL_NAME, version)
    with tempfile.TemporaryDirectory() as folder:
        repository = RunsArtifactRepository(found.source, tracking_uri=client.tracking_uri)
        downloaded = Path(repository.download_artifacts("", folder))
        if _fingerprint(downloaded) != found.tags["sha256"]:
            raise ValueError(f"{found.tags['model']} was changed after it was registered")
        target.mkdir(parents=True, exist_ok=True)
        for file in FILES:
            shutil.copyfile(downloaded / file, target / file)
    return found.tags["model"]


def _create_model(client: MlflowClient) -> None:
    if not client.search_registered_models(f"name = '{MODEL_NAME}'"):
        client.create_registered_model(MODEL_NAME)


def _model_name(folder: Path) -> str:
    return json.loads((folder / CONFIG_FILE).read_text(encoding="utf-8"))["version"]


def _fingerprint(folder: Path) -> str:
    digest = hashlib.sha256()
    for file in FILES:
        digest.update(hashlib.sha256((folder / file).read_bytes()).digest())
    return digest.hexdigest()


def _import_all(client: MlflowClient) -> None:
    for file in sorted(TRAINING_DIR.glob("*.json")):
        numbers = collect(file.stem)
        log_training(client, file, numbers)
        print(file.stem, {name: round(value, 3) for name, value in numbers.items()})


def _list(client: MlflowClient) -> None:
    aliases = client.get_registered_model(MODEL_NAME).aliases
    for version in client.search_model_versions(f"name = '{MODEL_NAME}'"):
        mark = "  <- production" if aliases.get(PRODUCTION) == version.version else ""
        run = client.get_run(version.run_id).info.run_name
        print(f"version {version.version}: {version.tags['model']} (from {run}){mark}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("import")
    commands.add_parser("list")
    registering = commands.add_parser("register")
    registering.add_argument("run", help="name of a report in reports/training")
    registering.add_argument("folder", type=Path)
    commands.add_parser("promote").add_argument("version")
    commands.add_parser("pull").add_argument("--version")
    args = parser.parse_args()

    server = os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_SERVER)
    client = MlflowClient(tracking_uri=server, registry_uri=server)
    if args.command == "import":
        _import_all(client)
    elif args.command == "register":
        run_id = log_training(client, TRAINING_DIR / f"{args.run}.json", collect(args.run))
        print(f"{_model_name(args.folder)} is version {register(client, run_id, args.folder)}")
    elif args.command == "promote":
        promote(client, args.version)
        _list(client)
    elif args.command == "pull":
        print(f"{SERVING_DIR} now holds {pull(client, SERVING_DIR, args.version)}")
    else:
        _list(client)


if __name__ == "__main__":
    main()
