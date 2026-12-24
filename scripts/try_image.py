"""Start an API image, check that it answers, and stop it. Used in CI and by hand.

Run with: python scripts/try_image.py acv-api:tiny
"""

import argparse
import subprocess
import time

import httpx

STARTUP_SECONDS = 60


def docker(*command: str) -> str:
    return subprocess.run(
        ["docker", *command], check=True, capture_output=True, text=True, encoding="utf-8"
    ).stdout.strip()


def wait_until_ready(client: httpx.Client) -> dict:
    deadline = time.monotonic() + STARTUP_SECONDS
    while time.monotonic() < deadline:
        try:
            answer = client.get("/ready")
            if answer.status_code == 200:
                return answer.json()
        except httpx.TransportError:
            pass  # the server has not opened its port yet
        time.sleep(0.5)
    raise TimeoutError(f"Not ready after {STARTUP_SECONDS} seconds")


def check(client: httpx.Client, container: str) -> None:
    version = wait_until_ready(client)["model_version"]
    one = client.post("/predict", json={"text": "الطلب ماوصلش"}).raise_for_status().json()
    assert set(one["probabilities"]) == {"negative", "neutral", "positive"}, one
    assert one["model_version"] == version, one
    batch = client.post("/predict/batch", json={"texts": ["شكرا", "متى يفتح الفرع"]})
    assert len(batch.raise_for_status().json()["predictions"]) == 2, batch.text
    assert client.post("/predict", json={"text": ""}).status_code == 422
    assert 'acv_requests_total{path="/predict",status="200"} 1.0' in client.get("/metrics").text
    assert docker("exec", container, "id", "-u") != "0", "the image runs as root"
    print(f"The image answers. Model: {version}, example: {one['label']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    image = parser.parse_args().image
    container = docker("run", "--detach", "--publish", "127.0.0.1::8000", image)
    try:
        address = docker("port", container, "8000").splitlines()[0]
        with httpx.Client(base_url=f"http://{address}", timeout=10) as client:
            check(client, container)
    except Exception:
        print(docker("logs", container))
        raise
    finally:
        docker("rm", "--force", container)


if __name__ == "__main__":
    main()
