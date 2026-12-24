"""The alerts and the dashboard ask for metrics by name. A renamed one shows nothing, silently."""

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from acv.api import Settings, create_app
from acv.review import UNFAMILIAR, UNSURE

ALERTS = Path("monitoring/alerts.yml")
DASHBOARD = Path("monitoring/grafana/dashboards/overview.json")


@pytest.fixture(scope="module")
def samples(tiny_exported):
    app = create_app(Settings(model_dir=tiny_exported))
    with TestClient(app) as client:
        while client.get("/ready").json()["status"] == "loading":
            pass
        client.post("/predict", json={"text": "الطلب ماوصلش"}).raise_for_status()
        text = client.get("/metrics").text
    return [s for family in text_string_to_metric_families(text) for s in family.samples]


@pytest.mark.parametrize("file", [ALERTS, DASHBOARD], ids=lambda file: file.stem)
def test_every_metric_that_is_asked_for_exists(file, samples):
    asked = set(re.findall(r"acv_\w+", file.read_text(encoding="utf-8")))

    assert asked
    assert asked <= {sample.name for sample in samples}


@pytest.mark.parametrize("file", [ALERTS, DASHBOARD], ids=lambda file: file.stem)
def test_limits_are_the_edge_of_a_bucket_and_the_same_as_in_the_review(file, samples):
    text = file.read_text(encoding="utf-8").replace("\\", "")
    for name, limit in (("acv_confidence", UNSURE), ("acv_pieces_per_word", UNFAMILIAR)):
        asked = set(re.findall(rf'{name}_bucket{{le="([\d.]+)"}}', text))
        edges = {s.labels["le"] for s in samples if s.name == f"{name}_bucket"}

        assert asked == {str(limit)}
        assert asked <= edges
