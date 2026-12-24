from acv.benchmark import measure_speed


def test_speed_is_measured_alone_and_in_batches():
    calls = []

    speed = measure_speed(lambda texts: calls.append(len(texts)), ["شكرا"] * 100, batch_size=32)

    assert calls.count(1) == 100 + 10  # ten to warm up
    assert [size for size in calls if size > 1] == [32, 32, 32, 4]
    assert 0 < speed["alone_ms_p50"] <= speed["alone_ms_p95"]
    assert speed["batch_messages_per_second"] > 0
