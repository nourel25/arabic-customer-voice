"""Send SIMULATED customer messages to the API, so the dashboards have something to show.

All messages are made up. In the drift phase customers start to write Arabic in Latin
letters. The model calls almost all of them neutral and is sure about it, so confidence
alone does not show the problem. The MessagesChanged alert should fire.

Run with: python scripts/simulate_traffic.py --normal 300 --drift 480
"""

import argparse
import random
import time

import httpx

NORMAL = (
    "الطلب رقم {n} ماوصلش لحد دلوقتي",
    "طلبت من {d} أيام ولسه مفيش رد",
    "التطبيق بيقفل كل ما أفتح صفحة الدفع",
    "المندوب اتأخر ساعتين والأكل وصل بارد",
    "تم خصم المبلغ مرتين من البطاقة",
    "خدمة العملاء ما يردون على الاتصال",
    "النت بطيء جدا من {d} أيام",
    "شكرا على سرعة التوصيل",
    "خدمة ممتازة والموظف كان محترم جدا",
    "التطبيق سهل وسريع، أنصح فيه",
    "تجربة رائعة وأسعار مناسبة",
    "متى يفتح فرع الرياض؟",
    "كم سعر الباقة الشهرية؟",
    "هل فيه توصيل يوم الجمعة؟",
    "كيف أغير رقم الجوال في الحساب؟",
    "وين أقرب فرع لي في جدة؟",
)
DRIFT = (
    "el order raqam {n} lessa mawaslsh",
    "ana talabt men {d} ayam w mafeesh rad",
    "el app beye2fel kol ma afta7 el payment",
    "3ayez arga3 el montag da law sama7t",
    "emta hatefta7o far3 el tagamo3?",
    "el mandoob kan mo7taram bas et2akhar shwaya",
    "ya gama3a el sites betefta7 bel 3afya",
    "momken a3raf se3r el ba2a el gedida",
    "tab w el garanti sary 3ala el gehaz da?",
    "7awelt a2amel update w mesh rady",
)


def send(client: httpx.Client, templates: tuple[str, ...], seconds: int, rate: float) -> None:
    stop = time.monotonic() + seconds
    while time.monotonic() < stop:
        text = random.choice(templates).format(
            n=random.randint(100_000, 999_999), d=random.randint(2, 9)
        )
        client.post("/predict", json={"text": text}).raise_for_status()
        time.sleep(random.expovariate(rate))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--normal", type=int, default=300, help="seconds of normal messages")
    parser.add_argument("--drift", type=int, default=480, help="seconds of changed messages")
    parser.add_argument("--rate", type=float, default=4, help="messages per second")
    args = parser.parse_args()
    with httpx.Client(base_url=args.url, timeout=30) as client:
        for name, templates, seconds in (
            ("normal", NORMAL, args.normal),
            ("drift", DRIFT, args.drift),
        ):
            print(f"{seconds}s of {name} messages (simulated)", flush=True)
            send(client, templates, seconds, args.rate)


if __name__ == "__main__":
    main()
