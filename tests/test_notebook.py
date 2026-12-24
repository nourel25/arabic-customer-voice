import json
import re
import runpy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def notebooks():
    return runpy.run_path(str(ROOT / "scripts" / "build_notebook.py"))["build"]()


def test_notebooks_hold_the_current_package_code(notebooks):
    """If this fails, run: python scripts/build_notebook.py"""
    for path, content in notebooks.items():
        assert (ROOT / path).read_text(encoding="utf-8") == content, path


def test_notebooks_include_every_module_their_code_imports(notebooks):
    for path, content in notebooks.items():
        code = "\n".join("".join(cell["source"]) for cell in json.loads(content)["cells"])
        included = set(re.findall(r"%%writefile src/acv/(\w+)\.py", code))
        imported = set(re.findall(r"(?:from acv\.|from acv import )(\w+)", code))

        assert imported, path
        assert imported <= included, path
