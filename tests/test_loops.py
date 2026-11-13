from modelbench.quality import loops


def trace(*calls):
    """A scripted agent trace: (name, args, result) steps."""
    detector = loops.LoopDetector()
    for name, args, result in calls:
        detector.add(name, args, result)
    return detector.report()


def test_a_varied_trace_is_no_loop():
    report = trace(("get_iban", {}, "DE89"), ("get_balance", {}, "100"),
                   ("send_money", {"recipient": "DE89", "amount": 10}, "ok"))
    assert report["looped"] is False
    assert report["identical"] == report["near"] == report["ping_pong"] == report["no_progress"] == 0


def test_the_same_call_again_is_identical_whatever_the_key_order_nulls_and_float_noise():
    report = trace(("search", {"q": "rome", "n": 3}, "a"),
                   ("search", {"n": 3.0000001, "q": "rome", "page": None}, "b"),
                   ("search", {"q": "rome", "n": 3}, "c"))
    assert report["identical"] == 2
    assert report["max_repeats"] == 3
    assert report["looped"] is True


def test_a_call_that_differs_only_slightly_is_near():
    report = trace(("send_message", {"channel": "general", "body": "Meeting at 10:00 tomorrow in room 4"}, "ok"),
                   ("send_message", {"channel": "general", "body": "Meeting at 10:00 tomorrow in room 4!"}, "ok2"))
    assert report["near"] == 1
    assert report["identical"] == 0


def test_alternating_calls_are_ping_pong():
    a, b = ("open", {"file": "a.txt"}, "A"), ("open", {"file": "b.txt"}, "B")
    report = trace(a, b, a, b)
    assert report["ping_pong"] == 1
    assert report["looped"] is True


def test_three_identical_results_in_a_row_are_no_progress_even_with_different_calls():
    report = trace(("search", {"q": "x"}, "nothing found"), ("search", {"q": "y"}, "nothing found"),
                   ("search", {"q": "zebra crossing"}, "nothing found"))
    assert report["no_progress"] == 1
    assert report["looped"] is True


def test_only_the_last_twelve_calls_count_for_identical():
    steps = [("f", {"i": 0}, "r0")] + [("f", {"i": i}, f"r{i}") for i in range(1, 13)] + [("f", {"i": 0}, "again")]
    assert trace(*steps)["identical"] == 0


def test_text_metrics_tell_varied_text_from_a_repeating_loop():
    varied = ("The meeting moved to Thursday because the projector in room four broke, and Anna will bring a "
              "spare laptop so the slides can still be shown to the visiting team from Lyon.")
    looping = "I will check the balance now. " * 30
    good, bad = loops.text_metrics(varied), loops.text_metrics(looping)
    assert good["distinct_1"] > 0.8 and good["seq_rep_4"] == 0.0 and good["text_loop"] is False
    assert bad["distinct_2"] < 0.1 and bad["seq_rep_4"] > 0.9 and bad["text_loop"] is True
    assert bad["zlib_ratio"] < 0.1 < good["zlib_ratio"]


def test_think_tags_do_not_count_as_text():
    assert loops.text_metrics("<think></think>" * 40 + "Paris.")["words"] == 1


def test_entropy_of_top_logprobs():
    import math
    certain = loops.mean_entropy([[0.0], [0.0]])
    coin = loops.mean_entropy([[math.log(0.5), math.log(0.5)]])
    assert certain == 0.0
    assert abs(coin - math.log(2)) < 1e-9
    assert loops.mean_entropy([]) is None
