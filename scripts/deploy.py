"""Run the production model of the registry in the local API. Also used to roll back.

    python -m acv.registry promote 2 && python scripts/deploy.py    # go forward
    python -m acv.registry promote 1 && python scripts/deploy.py    # go back

The compose file keeps the tag, so the change is visible in git and `docker compose up`
keeps working when MLflow is off.
"""

import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMPOSE_FILE = ROOT / "docker-compose.yml"
IMAGE = "acv-api"
TAG = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")
LINES = (
    re.compile(rf"(image: {IMAGE}:\d+\.\d+\.\d+-)\S+"),
    re.compile(r"(MODEL_VERSION: )\S+"),
)


def set_model(compose: str, name: str) -> str:
    """Return the compose file with another model in it, and nothing else changed."""
    if not TAG.fullmatch(name):
        raise ValueError(f"Not a valid image tag: {name!r}")
    for line in LINES:
        compose, count = line.subn(lambda match: match.group(1) + name, compose)
        if count != 1:
            raise ValueError(f"Expected one line with {line.pattern}, found {count}")
    return compose


def main() -> None:
    from mlflow import MlflowClient

    from acv.registry import DEFAULT_SERVER, SERVING_DIR, pull

    os.chdir(ROOT)
    server = os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_SERVER)
    name = pull(MlflowClient(tracking_uri=server, registry_uri=server), SERVING_DIR)
    compose = COMPOSE_FILE.read_text(encoding="utf-8")
    compose = set_model(compose, name)
    COMPOSE_FILE.write_text(compose, encoding="utf-8", newline="\n")
    image = re.search(rf"image: ({IMAGE}:\S+)", compose).group(1)
    exists = subprocess.run(["docker", "image", "inspect", image], capture_output=True, check=False)
    if exists.returncode:
        subprocess.run(["docker", "compose", "build", "api"], check=True)
    subprocess.run(["docker", "compose", "up", "--detach", "--wait", "api"], check=True)
    print(f"The API now runs {image}")


if __name__ == "__main__":
    main()
