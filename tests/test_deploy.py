import re
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def set_model():
    return runpy.run_path(str(ROOT / "scripts" / "deploy.py"))["set_model"]


def test_only_the_model_changes_in_the_compose_file(set_model):
    before = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")

    after = set_model(before, "camelbert-mix-v9")

    assert "image: acv-api:0.1.0-camelbert-mix-v9\n" in after
    assert "MODEL_VERSION: camelbert-mix-v9\n" in after
    current = re.search(r"MODEL_VERSION: (\S+)", before).group(1)
    assert set_model(after, current) == before


def test_a_compose_file_without_the_api_image_is_an_error(set_model):
    with pytest.raises(ValueError, match="acv-api"):
        set_model("services: {}\n", "camelbert-mix-v9")


@pytest.mark.parametrize("name", ["two words", "a/b", "", "x\nprivileged: true"])
def test_a_name_that_is_not_a_valid_tag_is_refused(set_model, name):
    with pytest.raises(ValueError, match="tag"):
        set_model((ROOT / "docker-compose.yml").read_text(encoding="utf-8"), name)
