import json
import os
import threading
import time

import psutil
import pytest
from conftest import FAKE, FakeProbe

from modelbench import chat, speed, telemetry, worker
from modelbench import config as app_config
from modelbench.adapters import Launch, LlamaServer, argv_of
from modelbench.capture import LogCapture
from modelbench.store import Store


def config(**over):
    return {"ladder": [20, 60], "output_tokens": 8, "repetitions": 2, "warmup": True, "sampler": {"seed": 1}, **over}


@pytest.fixture
def setup(store, free_port, no_other_servers):
    store.add_model("9b", "D:/models/x/Qwen3.5-9B-Q4_K_M.gguf", ctx=4096)
    store.add_suite("speed", "speed", config())

    def server(name, *flags, mode="llamacpp"):
        kind = "llamacpp" if mode == "llamacpp" else "bmoe-server"
        store.add_server(name, kind, FAKE, port=free_port, flags=["--mode", mode, "--load-seconds", "0.1", *flags])
    return store, server


def test_streaming_client_measures_scripted_delays(store, free_port, no_other_servers):
    run_id = store.new_run("check")
    capture = LogCapture(store.path, run_id, "llamacpp")
    launch = Launch("m.gguf", 4096, port=free_port, flags=["--mode", "llamacpp", "--ttft-ms", "80", "--itl-ms", "15",
                                                           "--load-seconds", "0.1"])
    adapter = LlamaServer(argv_of(FAKE), launch, capture)
    try:
        adapter.ensure_loaded()
        adapter.wait_ready(20)
        speed.measure(adapter, capture, "warm the connection up", 4)
        s = speed.measure(adapter, capture, "one two three four five", 40)
    finally:
        adapter.stop()
        capture.close()
    # TTFT adds the fake's own connect and per-request thread start (1-30 ms on Windows) to its scripted 80 ms; every
    # gap after the first token is scripted exactly
    assert 80 <= s["ttft_ms"] < 115
    assert abs(s["ttst_ms"] - s["ttft_ms"] - 15) < 3
    assert abs(s["itl_p50_ms"] - 15) < 3 and len(s["itl_ms"]) == 39
    assert abs(s["decode_tps"] - 1000 / 15) < 4
    assert s["output_tokens"] == 40 and s["prompt_tokens"] == 5 and s["cache_n"] == 0
    assert s["server_timings"]["decode_tps"] == pytest.approx(1000 / 15)
    assert s["finish_reason"] == "length" and s["error"] is None and s["answer_text"].startswith("w0 w1")


def test_percentiles_and_prompt_fitting():
    assert speed.percentile([1, 2, 3, 4], 50) == 2.5 and speed.percentile([5], 99) == 5
    assert speed.distribution([10, 20, 30])["p90"] == 28
    text, tokens = speed.fit_prompt(512, speed.words_of)
    assert tokens == 512 and speed.words_of(text) == 512 and text == speed.corpus(512)
    counter = speed.TokenCounter(lambda text: None, lambda text: round(1.3 * speed.words_of(text) + 12))
    assert counter(speed.corpus(1000)) == 1300 and counter.fit == (1.3, 12) and counter.calibrated
    assert chat.split_inline_reasoning("", "<think>hmm</think> 42") == ("hmm", "42")


def test_spill_check():
    def row(t, dedicated, shared):
        return {"phase": "steady", "t_rel": t, "proc_count": 1, "gpu_total_mib": 8192,
                "adapter_dedicated_mib": dedicated, "proc_shared_mib": shared, "proc_nonlocal_mib": 0}
    assert telemetry.spill_check([row(1, 7000, 100), row(2, 8150, 200)]) == (False, None)
    spilled, evidence = telemetry.spill_check([row(1, 7000, 100), row(2, 8150, 900)])
    assert spilled and evidence["rise_mib"] == 800


def test_the_monitor_reads_while_watched_and_stops_after(monkeypatch):
    monkeypatch.setattr(telemetry.Monitor, "IDLE_S", 0.3)
    monitor = telemetry.Monitor(probe=FakeProbe, every=0.02, keep=5)
    monitor.watch()
    deadline = time.monotonic() + 5
    while len(monitor.readings()) < 5 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert len(monitor.readings()) == 5 and monitor.readings()[-1]["ram_pct"] == 50.0  # only the last `keep`
    monitor._thread.join(5)  # nobody watched for IDLE_S: it stopped by itself
    assert not monitor._thread.is_alive()
    monitor.watch()
    assert monitor._thread.is_alive()
    monitor.stop()


def test_speed_suite_end_to_end(setup):
    store, server = setup
    server("fake")
    run_id = worker.enqueue(store, "speed", "fake", "9b")
    assert store.run(run_id)["status"] == "queued"
    ran, holder = worker.drain(store, probe=FakeProbe())
    assert ran == [run_id] and holder is None
    run = store.run(run_id)
    assert run["status"] == "done", run["error"]
    samples = store.samples(run_id)
    assert len(samples) == 2 * 3 and sum(s["warmup"] for s in samples) == 2
    assert {s["rung"] for s in samples} == {20, 60}
    # the random prefix and instruction add their words to the fitted corpus text
    assert all(s["prompt_tokens"] > s["rung"] for s in samples)
    result = run["result"]
    assert [r["rung"] for r in result["rungs"]] == [20, 60] and result["rungs"][0]["n"] == 2
    assert set(result["rungs"][0]["ttft_ms"]) == {"p50", "p90", "p95", "p99", "mean", "n"}
    assert abs(result["timing_check"]["decode_tps"]["diff_pct"]) < 15
    assert result["memory"]["gpu_used_mib_net"] == 3000 and result["spill"] is None
    assert run["flags"] == ["backend-unknown", "short-decode"]  # 8 output tokens; the fake logs no devices
    assert run["idle_reading"]["gpu_used_mib"] == 1500 and run["provenance"]["gpu"]["driver"] == "0.0"
    phases = [r["phase"] for r in store.telemetry(run_id)]
    assert phases[:4] == ["idle"] * 4 and "loading" in phases and "steady" in phases
    progress = run["progress"]  # every request counted, warmups included; the bar ends full
    assert (progress["done"], progress["total"], progress["unit"]) == (6, 6, "requests")
    assert progress["phase"] == "stopping" and progress["measuring_at"] >= run["started_at"]


def test_bmoe_suite_calibrates_tokens_and_reads_its_log(setup):
    store, server = setup
    server("fake-bmoe", mode="bmoe")
    run_id = worker.enqueue(store, "speed", "fake-bmoe", "9b", ladder=[40], repetitions=1)
    worker.drain(store, probe=FakeProbe())
    run = store.run(run_id)
    assert run["status"] == "done", run["error"]
    assert "tokens-calibrated" in run["flags"]
    sample = store.samples(run_id)[-1]
    assert sample["server_timings"]["output_tokens"] == 8 and sample["prompt_tokens"] > 40
    assert "decode_tps" in run["result"]["timing_check"]


def test_memory_guard_aborts_the_run(setup):
    store, server = setup
    server("fake-slow", "--itl-ms", "50")
    run_id = worker.enqueue(store, "speed", "fake-slow", "9b", output_tokens=400)
    probe = FakeProbe(ram=lambda n, pid: 95.0 if pid and n > 10 else 50.0)
    started = time.monotonic()
    worker.drain(store, probe=probe)
    run = store.run(run_id)
    assert run["status"] == "aborted-memory" and "RAM at 95.0 %" in run["error"]
    assert time.monotonic() - started < 15  # the request in flight was cut, not waited out
    assert not any(p.info["cmdline"] and str(FAKE) in " ".join(p.info["cmdline"])
                   for p in psutil.process_iter(["cmdline"]) if p.pid != os.getpid())
    assert any("killed" in line["text"] for line in store.lines(run_id))


def test_cancel_a_running_run(setup):
    store, server = setup
    server("fake-slow", "--itl-ms", "50")
    run_id = worker.enqueue(store, "speed", "fake-slow", "9b", output_tokens=400)

    def drain():
        with Store(store.path) as own:  # a connection of the thread's own
            worker.drain(own, probe=FakeProbe())

    drained = threading.Thread(target=drain)
    drained.start()
    deadline = time.monotonic() + 20
    while not store.samples(run_id) and time.monotonic() < deadline:  # the warmup is stored: it is mid-ladder
        time.sleep(0.1)
    assert worker.cancel(store, run_id)["cancel_requested"] == 1
    drained.join(20)
    assert store.run(run_id)["status"] == "cancelled"


def test_queue_order_cancel_lock_and_recovery(setup, monkeypatch):
    store, server = setup
    server("fake")
    first = worker.enqueue(store, "speed", "fake", "9b", ladder=[20], repetitions=1, warmup=False)
    dropped = worker.enqueue(store, "speed", "fake", "9b", ladder=[20], repetitions=1)
    last = worker.enqueue(store, "speed", "fake", "9b", ladder=[20], repetitions=1, warmup=False)
    assert worker.cancel(store, dropped)["status"] == "cancelled"
    with pytest.raises(worker.RunError, match="only a queued or running"):
        worker.cancel(store, dropped)

    # another live process holds the worker lock: this one only queues
    parent = psutil.Process(os.getppid())
    store.set_setting("worker", {"pid": parent.pid, "created": parent.create_time()})
    assert worker.drain(store, probe=FakeProbe()) == (None, store.setting("worker"))
    assert worker.recover(store) == []

    # it died with `first` running: the next worker marks it interrupted and runs what waits
    store.set_setting("worker", {"pid": 999999, "created": 1.0})
    store.update_run(first, status="running")
    ran, _ = worker.drain(store, probe=FakeProbe())
    assert ran == [last] and store.run(first)["status"] == "interrupted"
    assert store.run(last)["status"] == "done" and store.setting("worker") is None


def test_nonconforming_and_empty_answers(setup):
    store, server = setup
    server("fake-cached", "--cache-n", "3")
    server("fake-empty", "--empty-answer")
    cached = worker.enqueue(store, "speed", "fake-cached", "9b", ladder=[20], repetitions=1)
    empty = worker.enqueue(store, "speed", "fake-empty", "9b", ladder=[20], repetitions=1)
    worker.drain(store, probe=FakeProbe())
    assert "nonconforming" in store.run(cached)["flags"]
    run = store.run(empty)
    assert run["result"]["failed"] == 2 and run["result"]["rungs"] == []
    assert store.samples(empty)[0]["error"] == "empty answer with finish_reason stop"
    assert store.samples(empty)[0]["reasoning_text"].startswith("w0")


def test_the_real_probe_reads_this_machine():
    """Read-only: RAM, commit and this test's own process; GPU fields only where a driver answers."""
    probe = telemetry.Probe()
    try:
        values = probe.read(os.getpid())
    finally:
        probe.close()
    assert 0 < values["ram_pct"] < 100 and values["proc_count"] == 1 and values["proc_ws_mib"] > 1
    if "pdh" not in probe.errors:
        assert 0 < values["commit_pct"] < 100 and values["commit_limit_mib"] > values["commit_mib"]
    if "nvml" not in probe.errors:
        assert values["gpu_total_mib"] > 0


def test_suite_config_check():
    good = {"ladder": [4096, 512], "repetitions": 3, "output_tokens": 256, "warmup": True,
            "sampler": {"temperature": 0.0, "seed": 1234}}
    assert speed.check_config(good)["ladder"] == [512, 4096]  # sorted, smallest prompt first
    for bad, message in [({"ladder": []}, "ladder"), ({"ladder": [0]}, "ladder"), ({"repetitions": 0}, "repetitions"),
                         ({"output_tokens": 0}, "output_tokens"), ({"sampler": {"seed": "x"}}, "seed"),
                         ({"sampler": {"temperature": -1}}, "temperature"),
                         ({"repetitions": True}, "repetitions")]:
        with pytest.raises(ValueError, match=message):
            speed.check_config({**good, **bad})


def manifest_of(run_id):
    return json.loads((app_config.run_dir(run_id) / "run.json").read_text(encoding="utf-8"))


def test_a_speed_run_leaves_a_complete_manifest(setup):
    store, server = setup
    server("fake")
    run_id = worker.enqueue(store, "speed", "fake", "9b")
    worker.drain(store, probe=FakeProbe())
    run = store.run(run_id)
    m = manifest_of(run_id)
    assert (m["run"]["status"], m["suite"]["name"], m["suite"]["kind"]) == ("done", "speed", "speed")
    assert (m["model"]["name"], m["server"]["name"], m["server"]["kind"]) == ("9b", "fake", "llamacpp")
    assert m["command"] == run["command"] and m["machine"]["label"] == "16 GB 2x8 @2133"
    assert m["idle_reading"]["gpu_used_mib"] == 1500 and m["at_start"]["gpu_used_mib"] == 1500.0
    assert m["result"]["rungs"][0]["rung"] == 20 and m["times"]["ready"] and m["times"]["ended"]
    assert m["logs"]["server_log"]["lines"] == store.line_count(run_id) > 0
    assert (m["hwinfo"], "hwinfo" in m["unknown"]) == (None, True)  # no HWiNFO log in tests


def test_a_cancelled_and_an_aborted_speed_run_end_their_manifests(setup):
    store, server = setup
    server("fake-slow", "--itl-ms", "50")
    queued = worker.enqueue(store, "speed", "fake-slow", "9b")
    worker.cancel(store, queued)  # before it started
    m = manifest_of(queued)
    assert (m["run"]["status"], m["run"]["error"]) == ("cancelled", "cancelled before it started")
    aborted = worker.enqueue(store, "speed", "fake-slow", "9b", output_tokens=400)
    worker.drain(store, probe=FakeProbe(ram=lambda n, pid: 95.0 if pid and n > 10 else 50.0))
    m = manifest_of(aborted)
    assert m["run"]["status"] == "aborted-memory" and "RAM at 95.0 %" in m["run"]["error"]
    assert m["times"]["ended"] and m["result"] is not None


def test_a_running_speed_run_cancelled_ends_its_manifest(setup):
    store, server = setup
    server("fake-slow", "--itl-ms", "50")
    run_id = worker.enqueue(store, "speed", "fake-slow", "9b", output_tokens=400)

    def drain():
        with Store(store.path) as own:
            worker.drain(own, probe=FakeProbe())

    drained = threading.Thread(target=drain)
    drained.start()
    deadline = time.monotonic() + 20
    while not store.samples(run_id) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert manifest_of(run_id)["run"]["status"] == "running"  # written at the start
    worker.cancel(store, run_id)
    drained.join(20)
    m = manifest_of(run_id)
    assert m["run"]["status"] == "cancelled" and m["times"]["ended"]
