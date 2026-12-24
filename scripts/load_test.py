"""Send messages to a running API and time the answers, network included.

Run with: python scripts/load_test.py --users 4 --requests 200
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np

MESSAGES = (
    "لو سمحتم الطلب ماوصلش لحد دلوقتي",
    "متى يفتح فرع الرياض؟",
    "شكرا على سرعة الرد، خدمة ممتازة",
    "التطبيق بيقفل كل ما أفتحه وكلمت خدمة العملاء أكتر من مرة ومحدش رد عليا لحد النهارده",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--users", type=int, default=4, help="requests in flight at a time")
    parser.add_argument("--requests", type=int, default=200)
    args = parser.parse_args()

    with httpx.Client(base_url=args.url, timeout=30) as client:

        def send(number: int) -> float:
            start = time.perf_counter()
            text = MESSAGES[number % len(MESSAGES)]
            client.post("/predict", json={"text": text}).raise_for_status()
            return (time.perf_counter() - start) * 1000

        for number in range(10):  # warm up
            send(number)
        start = time.perf_counter()
        with ThreadPoolExecutor(args.users) as pool:
            times = list(pool.map(send, range(args.requests)))
        seconds = time.perf_counter() - start
    p50, p95 = np.percentile(times, [50, 95])
    print(
        f"{args.users} users: p50 {p50:.0f} ms, p95 {p95:.0f} ms, "
        f"{args.requests / seconds:.0f} requests/s"
    )


if __name__ == "__main__":
    main()
