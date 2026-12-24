import logging
import time

import pytest
from fastapi.testclient import TestClient

from acv.api import Settings, create_app
from acv.prediction_log import read_log


@pytest.fixture(scope="module")
def client(tiny_exported):
    with TestClient(create_app(Settings(model_dir=tiny_exported))) as client:
        wait_until_ready(client)
        yield client


def wait_until_ready(client):
    for _ in range(200):
        if client.get("/ready").status_code == 200:
            return
        time.sleep(0.05)
    raise AssertionError(client.get("/ready").json())


def metric(client, name):
    """Sum of all series of one metric."""
    lines = client.get("/metrics").text.splitlines()
    return sum(float(x.rsplit(" ", 1)[1]) for x in lines if x.split("{")[0].split(" ")[0] == name)


def test_one_message_gets_a_label_and_the_model_version(client):
    answer = client.post("/predict", json={"text": "الطلب ماوصلش"}).json()

    assert answer["model_version"] == "tiny-1"
    assert set(answer["probabilities"]) == {"negative", "neutral", "positive"}
    assert answer["confidence"] == answer["probabilities"][answer["label"]]
    assert sum(answer["probabilities"].values()) == pytest.approx(1, abs=1e-5)


def test_batch_answers_in_the_order_of_the_messages(client):
    texts = ["الطلب ماوصلش لسه", "شكرا", "خدمة سيئة جدا"]

    batch = client.post("/predict/batch", json={"texts": texts}).json()

    assert batch["model_version"] == "tiny-1"
    alone = [client.post("/predict", json={"text": text}).json() for text in texts]
    for one, many in zip(alone, batch["predictions"], strict=True):
        assert many["label"] == one["label"]
        assert many["confidence"] == pytest.approx(one["confidence"], abs=1e-5)


@pytest.mark.parametrize("text", ["", "   ", "\u200f\u200b", "ا" * 5001])
def test_empty_and_very_long_messages_are_refused(client, text):
    assert client.post("/predict", json={"text": text}).status_code == 422
    assert client.post("/predict/batch", json={"texts": ["شكرا", text]}).status_code == 422


def test_batch_size_is_limited(client):
    assert client.post("/predict/batch", json={"texts": []}).status_code == 422
    assert client.post("/predict/batch", json={"texts": ["شكرا"] * 65}).status_code == 422
    assert client.post("/predict/batch", json={"texts": ["شكرا"] * 64}).status_code == 200


def test_a_refused_message_is_not_repeated_in_the_answer(client):
    """It may hold personal data, and error answers often end up in logs."""
    answer = client.post("/predict", json={"text": "رقمي 0501234567 " * 400})

    assert answer.status_code == 422
    assert "0501234567" not in answer.text


def test_messages_never_reach_the_logs(client, caplog):
    with caplog.at_level(logging.DEBUG):
        client.post("/predict", json={"text": "رقمي 0501234567 الطلب ماوصلش"})

    assert "0501234567" not in caplog.text
    assert "ماوصلش" not in caplog.text


def test_not_ready_without_a_model_but_still_alive(tmp_path):
    with TestClient(create_app(Settings(model_dir=tmp_path / "missing"))) as client:
        assert client.get("/health").status_code == 200
        for _ in range(100):
            if client.get("/ready").json()["status"] == "failed":
                break
            time.sleep(0.05)
        assert client.get("/ready").json()["status"] == "failed"
        assert client.get("/ready").status_code == 503
        assert client.post("/predict", json={"text": "شكرا"}).status_code == 503


def test_ready_says_which_model_is_loaded(client):
    assert client.get("/ready").json() == {"status": "ready", "model_version": "tiny-1"}


def test_metrics_count_requests_errors_and_predictions(client):
    names = [
        "acv_requests_total",
        "acv_predictions_total",
        "acv_message_length_chars_count",
        "acv_pieces_per_word_count",
    ]
    before = [metric(client, name) for name in names]

    client.post("/predict/batch", json={"texts": ["شكرا", "الطلب ماوصلش"]})
    client.post("/predict", json={"text": ""})

    after = [metric(client, name) for name in names]
    assert [b - a for a, b in zip(before, after, strict=True)] == [2, 2, 2, 2]
    text = client.get("/metrics").text
    assert 'acv_requests_total{path="/predict",status="422"}' in text
    assert 'acv_request_seconds_bucket{le="0.05",path="/predict/batch"}' in text
    assert 'acv_model_info{version="tiny-1"} 1.0' in text


def test_unknown_paths_do_not_create_new_metric_series(client):
    client.get("/wp-admin/x1")
    client.get("/wp-admin/x2")

    assert "wp-admin" not in client.get("/metrics").text


def test_predictions_are_logged_without_personal_data(tiny_exported, tmp_path):
    settings = Settings(model_dir=tiny_exported, log_dir=tmp_path)
    with TestClient(create_app(settings)) as client:
        wait_until_ready(client)
        client.post("/predict", json={"text": "رقمي 0501234567 والطلب ماوصلش"})
        client.post("/predict/batch", json={"texts": ["شكرا", "خدمة سيئة"]})

    rows = read_log(tmp_path)

    assert [row["text"] for row in rows] == ["رقمي NUM والطلب ماوصلش", "شكرا", "خدمة سيئة"]
    assert {row["model_version"] for row in rows} == {"tiny-1"}


def test_a_full_disk_does_not_stop_the_answers(tiny_exported, tmp_path, caplog):
    not_a_folder = tmp_path / "file"
    not_a_folder.write_text("")
    settings = Settings(model_dir=tiny_exported, log_dir=not_a_folder)
    with TestClient(create_app(settings)) as client:
        wait_until_ready(client)
        response = client.post("/predict", json={"text": "الطلب ماوصلش"})
        failures = metric(client, "acv_prediction_log_failures_total")

    assert response.status_code == 200
    assert failures == 1
    assert "ماوصلش" not in caplog.text


def test_settings_come_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("ACV_MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("ACV_MAX_BATCH", "8")

    monkeypatch.setenv("ACV_LOG_DIR", str(tmp_path / "log"))

    settings = Settings.from_environment()

    assert (settings.model_dir, settings.max_batch) == (tmp_path, 8)
    assert settings.log_dir == tmp_path / "log"


def test_nothing_is_logged_unless_a_folder_is_given(monkeypatch):
    monkeypatch.delenv("ACV_LOG_DIR", raising=False)

    assert Settings.from_environment().log_dir is None
