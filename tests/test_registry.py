"""Uses a real MLflow store in a temporary folder."""

import json
import shutil

import pytest
from mlflow import MlflowClient

from acv.registry import MODEL_NAME, GateError, log_training, promote, pull, register

GOOD = {"customer_macro_f1": 0.84, "customer_negative_recall": 0.89, "asad_macro_f1": 0.786}


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    folder = tmp_path_factory.mktemp("mlflow")
    uri = f"sqlite:///{(folder / 'mlflow.db').as_posix()}"
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    client.create_experiment("sentiment", artifact_location=(folder / "artifacts").as_uri())
    return client


@pytest.fixture
def report(tmp_path):
    path = tmp_path / "camelbert-seed0.json"
    content = {
        "model": "camelbert-seed0",
        "split": "validation",
        "data_version": "asad-1",
        "macro_f1": 0.786,
        "accuracy": 0.8,
        "f1_per_class": {"negative": 0.67, "neutral": 0.88, "positive": 0.81},
        "params": {"learning_rate": 2e-5, "epochs": 2, "seed": 0},
        "history": [
            {"epoch": 1, "loss": 0.54, "macro_f1": 0.786, "seconds": 160.0},
            {"epoch": 2, "loss": 0.34, "macro_f1": 0.779, "seconds": 161.0},
        ],
    }
    path.write_text(json.dumps(content), encoding="utf-8")
    return path


def exported(folder, name):
    folder.mkdir()
    (folder / "model.onnx").write_bytes(name.encode())
    (folder / "config.json").write_text(json.dumps({"version": name}), encoding="utf-8")
    (folder / "tokenizer.json").write_text("{}", encoding="utf-8")
    return folder


def test_a_training_run_keeps_its_settings_results_and_data_version(store, report):
    run = store.get_run(log_training(store, report, {"customer_macro_f1": 0.84}))

    assert run.info.run_name == "camelbert-seed0"
    assert run.data.params["learning_rate"] == "2e-05"
    assert run.data.tags["data_version"] == "asad-1"
    assert run.data.metrics["asad_macro_f1"] == 0.786
    assert run.data.metrics["asad_f1_negative"] == 0.67
    assert run.data.metrics["customer_macro_f1"] == 0.84
    epochs = store.get_metric_history(run.info.run_id, "epoch_macro_f1")
    assert [(point.step, point.value) for point in epochs] == [(1, 0.786), (2, 0.779)]
    assert [file.path for file in store.list_artifacts(run.info.run_id)] == [report.name]


def test_importing_the_same_report_twice_keeps_one_run(store, report):
    assert log_training(store, report, {}) == log_training(store, report, {})


def test_production_can_go_forward_and_back(store, report, tmp_path):
    run = log_training(store, report, GOOD)
    first = register(store, run, exported(tmp_path / "a", "model-a"))
    second = register(store, run, exported(tmp_path / "b", "model-b"))

    promote(store, first)
    promote(store, second)
    assert pull(store, tmp_path / "serving") == "model-b"

    promote(store, first)  # rollback
    assert pull(store, tmp_path / "serving") == "model-a"
    assert (tmp_path / "serving" / "model.onnx").read_bytes() == b"model-a"


def test_a_version_can_be_pulled_by_number(store, report, tmp_path):
    run = log_training(store, report, GOOD)
    version = register(store, run, exported(tmp_path / "c", "model-c"))

    assert pull(store, tmp_path / "serving", version) == "model-c"


def test_one_name_cannot_mean_two_models(store, report, tmp_path):
    """The name becomes the image tag, so it must not change its content."""
    run = log_training(store, report, GOOD)
    folder = exported(tmp_path / "d", "model-d")
    version = register(store, run, folder)
    assert register(store, run, folder) == version

    (folder / "model.onnx").write_bytes(b"something else")

    with pytest.raises(ValueError, match="model-d"):
        register(store, run, folder)


def test_a_model_below_the_floors_cannot_become_production(store, report, tmp_path):
    weak = json.loads(report.read_text("utf-8")) | {"macro_f1": 0.70}
    path = report.with_name("weak.json")
    path.write_text(json.dumps(weak), encoding="utf-8")
    run = log_training(store, path, {**GOOD, "asad_macro_f1": 0.70})
    version = register(store, run, exported(tmp_path / "e", "model-e"))

    with pytest.raises(GateError, match="asad_macro_f1"):
        promote(store, version)

    alias = store.get_registered_model(MODEL_NAME).aliases.get("production")
    assert alias != version


def test_a_broken_download_does_not_replace_the_served_model(store, report, tmp_path):
    run = log_training(store, report, GOOD)
    good = register(store, run, exported(tmp_path / "f", "model-f"))
    target = tmp_path / "serving"
    pull(store, target, good)
    broken = register(store, run, exported(tmp_path / "g", "model-g"))
    source = store.get_model_version(MODEL_NAME, broken).tags["sha256"]
    assert source  # the content is checked against this after the download
    store.set_model_version_tag(MODEL_NAME, broken, "sha256", "0" * 64)

    with pytest.raises(ValueError, match="model-g"):
        pull(store, target, broken)

    assert (target / "model.onnx").read_bytes() == b"model-f"
    shutil.rmtree(target)
