"""Ticket 07: Ollama, LM Studio and Lemonade adapters against the fake server's matching mode, and llama-bench's
reference rows. Ollama and LM Studio play servers the owner runs: the test starts them, never the app."""

import json
import subprocess
import time

import httpx
import psutil
import pytest
from conftest import FAKE, TESTS, FakeProbe, fake_argv

from modelbench import chat, procs, runs, speed, trial_isolation, worker
from modelbench.adapters import Launch, LemonadeServer, LmStudioServer, LoadFailed, NotReady, OllamaServer
from modelbench.capture import LogCapture

TOOL = {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}}


@pytest.fixture
def owner_server(free_port):
    """Start a fake server the way the owner would have (the app didn't start it); stopped after the test."""
    started = []

    def start(mode, *args):
        proc = subprocess.Popen(fake_argv(mode, "--port", str(free_port), "--load-seconds", "0.2", *args),
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        started.append(proc)
        deadline = time.monotonic() + 20
        while not procs.port_taken("127.0.0.1", free_port):
            assert time.monotonic() < deadline and proc.poll() is None, "the fake server did not come up"
            time.sleep(0.05)
        return proc

    yield start
    for proc in started:
        proc.kill()
        proc.wait()


@pytest.fixture
def lms(tmp_path, free_port):
    """A fake `lms` CLI as one executable (the server row's exe), talking to the fake LM Studio on free_port."""
    script = tmp_path / "lms.py"
    script.write_text(f"import runpy, sys\nsys.argv = [{str(FAKE)!r}, '--mode', 'lms', '--port', '{free_port}', "
                      f"*sys.argv[1:]]\nrunpy.run_path({str(FAKE)!r}, run_name='__main__')\n", encoding="utf-8")
    return script


def capture_for(store, family="llamacpp"):
    run_id = store.new_run("check", family=family)
    return run_id, LogCapture(store.path, run_id, family)


def texts(store, run_id, source=None):
    return [line["text"] for line in store.lines(run_id) if source is None or line["source"] == source]


def ps(port):
    return httpx.get(f"http://127.0.0.1:{port}/api/ps", trust_env=False).json()["models"]


# Ollama


def test_ollama_loads_measures_on_its_native_api_and_unloads_only_its_own(store, free_port, no_other_servers,
                                                                           owner_server, tmp_path):
    log_file = tmp_path / "server.log"
    log_file.write_text("a line from before the run\n", encoding="utf-8")
    owner = owner_server("ollama", "--server-log", str(log_file))
    run_id, capture = capture_for(store)
    adapter = OllamaServer(["ollama.exe"], Launch("D:/m.gguf", 4096, port=free_port), capture, "brain-9b",
                           log_path=log_file)
    adapter.ensure_loaded()
    try:
        assert adapter.loaded_by_app and adapter.wait_ready(20) >= 0.2
        assert adapter.info()["ps"]["context_length"] == 4096
        # the listener (the venv's python.exe may be a launcher with the server under it)
        assert adapter.pid in {owner.pid, *(c.pid for c in psutil.Process(owner.pid).children(recursive=True))}
        s = speed.measure(adapter, capture, "one two three four five", 12, {"seed": 1, "temperature": 0.0})
        reply = adapter.chat({"messages": [{"role": "user", "content": "weather?"}], "tools": [TOOL],
                              "max_tokens": 8})
    finally:
        adapter.stop()
        capture.close()
    assert s["error"] is None and s["output_tokens"] == 12 and s["prompt_tokens"] == 5
    assert s["finish_reason"] == "length" and s["answer_text"].startswith("w0 w1")
    # nanosecond timings, as Ollama counts them: 5 prompt tokens in 40 ms, 12 tokens in 110 ms
    assert s["server_timings"]["prefill_tps"] == pytest.approx(125)
    assert s["server_timings"]["decode_tps"] == pytest.approx(12 / 0.110)
    assert s["server_timings"]["load_ms"] == pytest.approx(0.001)
    # Ollama's object-shaped arguments come back as OpenAI's string
    call = reply["choices"][0]["message"]["tool_calls"][0]["function"]
    assert call["name"] == "get_weather" and json.loads(call["arguments"]) == {"x": 1}
    assert reply["choices"][0]["finish_reason"] == "tool_calls"
    # the owner's server runs on; the model the app loaded is gone
    assert owner.poll() is None and ps(free_port) == []
    log = texts(store, run_id, "ollama")
    assert any("num_ctx=4096" in line for line in log) and not any("before the run" in line for line in log)
    assert "load brain-9b with context 4096" in texts(store, run_id) and "unload brain-9b" in texts(store, run_id)


def test_ollama_leaves_a_model_the_owner_loaded(store, free_port, no_other_servers, owner_server, tmp_path):
    owner_server("ollama", "--preloaded", "brain-9b")
    run_id, capture = capture_for(store)
    adapter = OllamaServer(["ollama.exe"], Launch("D:/m.gguf", 4096, port=free_port), capture, "brain-9b",
                           log_path=tmp_path / "none.log")
    adapter.ensure_loaded()
    adapter.wait_ready(20)
    adapter.kill()  # the memory guard: not the owner's model
    adapter.stop()
    capture.close()
    assert not adapter.loaded_by_app and [m["name"] for m in ps(free_port)] == ["brain-9b:latest"]
    assert "unload brain-9b" not in texts(store, run_id)


def test_ollama_not_running_or_without_the_model(store, free_port, no_other_servers, owner_server, tmp_path):
    _run, capture = capture_for(store)
    absent = OllamaServer(["ollama.exe"], Launch("D:/m.gguf", 4096, port=free_port), capture, "brain-9b",
                          log_path=tmp_path / "none.log")
    with pytest.raises(NotReady, match="not running"):
        absent.ensure_loaded()
    owner_server("ollama")
    missing = OllamaServer(["ollama.exe"], Launch("D:/m.gguf", 4096, port=free_port), capture, "nope",
                           log_path=tmp_path / "none.log")
    missing.ensure_loaded()
    with pytest.raises(LoadFailed, match="not found"):
        missing.wait_ready(20)
    missing.stop()
    capture.close()


def test_a_speed_run_through_the_owners_ollama(store, free_port, no_other_servers, owner_server):
    owner_server("ollama")
    model = store.add_model("9b", "D:/models/x/Qwen3.5-9B-Q4_K_M.gguf", ctx=4096)
    store.update_model(model["name"], served_as={"ollama": "brain-9b"})
    store.add_suite("speed", "speed", {"ladder": [20], "output_tokens": 8, "repetitions": 1, "warmup": False})
    store.add_server("ollama", "ollama", "ollama.exe", port=free_port)
    run_id = worker.enqueue(store, "speed", "ollama", "9b")
    worker.drain(store, probe=FakeProbe())
    run = store.run(run_id)
    assert run["status"] == "done", run["error"]
    assert run["command"] is None and run["family"] == "llamacpp"
    assert run["result"]["timing_check"]["decode_tps"]["server"] == pytest.approx(8 / 0.070, abs=0.01)
    assert run["provenance"]["info"]["version"] == "0.13.0" and ps(free_port) == []


def test_a_serve_session_on_the_owners_ollama(store, free_port, no_other_servers, owner_server):
    """The UI's Start: the port is the owner's server's, so only other model servers refuse it."""
    owner_server("ollama")
    store.add_model("brain-9b", "D:/models/x/Qwen3.5-9B-Q4_K_M.gguf", ctx=4096)
    store.add_server("ollama", "ollama", "ollama.exe", port=free_port)
    session = runs.Session(store.path, "ollama", "brain-9b", probe=FakeProbe())
    session.start(20)
    assert session.running and not session.loading and session.pid
    session.stop()
    assert not session.running and ps(free_port) == []
    assert store.run(session.run_id)["status"] == "done"


# LM Studio


def test_lm_studio_loads_with_lms_streams_its_log_and_unloads(store, free_port, no_other_servers, owner_server, lms):
    owner_server("lmstudio", "--models", "brain-9b,other")
    run_id, capture = capture_for(store)
    adapter = LmStudioServer(runs.argv_of(lms), Launch("D:/m.gguf", 8192, port=free_port, flags=["--gpu", "max"]),
                             capture, "brain-9b")
    adapter.ensure_loaded()
    try:
        adapter.wait_ready(30)
        assert adapter.info()["state"] == "loaded"
        s = speed.measure(adapter, capture, "one two three four five", 6)
    finally:
        adapter.stop()
        capture.close()
    assert s["error"] is None and s["prompt_tokens"] == 5 and s["output_tokens"] == 6
    models = httpx.get(f"http://127.0.0.1:{free_port}/api/v0/models", trust_env=False).json()["data"]
    assert {m["id"]: m["state"] for m in models} == {"brain-9b": "not-loaded", "other": "not-loaded"}
    start = next(t for t in texts(store, run_id, "modelbench") if t.startswith("start: "))
    assert "load brain-9b --context-length 8192 --ttl 900 --gpu max" in start
    assert "Model loaded successfully" in texts(store, run_id, "lms load")
    assert "Streaming logs from LM Studio" in texts(store, run_id, "lms log")
    assert "Model brain-9b unloaded" in texts(store, run_id, "lms unload")


def test_lm_studio_load_failure(store, free_port, no_other_servers, owner_server, lms):
    owner_server("lmstudio")
    _run, capture = capture_for(store)
    adapter = LmStudioServer(runs.argv_of(lms), Launch("D:/m.gguf", 4096, port=free_port), capture, "missing")
    adapter.ensure_loaded()
    with pytest.raises(LoadFailed, match="exited with code 1"):
        adapter.wait_ready(30)
    adapter.stop()
    capture.close()


def test_a_tool_request_block_in_the_answer_is_a_malformed_call(store, free_port, no_other_servers, owner_server,
                                                                lms):
    """LM Studio's fallback for a model without a native tool format: the call comes back as text, no error."""
    owner_server("lmstudio", "--tool-request", "--preloaded", "brain-9b")
    store.add_model("brain-9b", "D:/models/x/Qwen3.5-9B-Q4_K_M.gguf", ctx=4096)
    store.add_suite("tools", "quality", {"tests": ["bfcl.simple"], "limit": 1})
    store.add_server("lms", "lmstudio", lms, port=free_port)
    run_id = worker.enqueue(store, "tools", "lms", "brain-9b")
    worker.drain(store, probe=FakeProbe())
    run = store.run(run_id)
    assert run["status"] == "done", run["error"]
    prediction = store.predictions(run_id)[0]["prediction"]
    assert prediction["calls"] == [] and "[TOOL_REQUEST]" in prediction["parse_error"]
    assert run["result"]["tests"][0]["score"] == 0.0
    assert chat.tool_request_in("plain answer") is None


# Lemonade


def test_lemonade_starts_loads_and_reports_the_backends_ttft(store, free_port, no_other_servers):
    run_id, capture = capture_for(store)
    adapter = LemonadeServer(fake_argv("lemonade", "--load-seconds", "0.2", "--ttft-ms", "60"),
                             Launch("D:/m.gguf", 4096, port=free_port, flags=["--no-tray"]), capture, "brain-9b")
    assert adapter.command()[-5:] == ["--host", "127.0.0.1", "--port", str(free_port), "--no-tray"]
    adapter.ensure_loaded()
    try:
        assert adapter.wait_ready(20) >= 0.2
        info = adapter.info()
        assert info["health"]["all_models_loaded"][0]["model_name"] == "brain-9b" and info["features"] == ["logprobs"]
        s = speed.measure(adapter, capture, "one two three four five", 6)
        reply = adapter.chat({"messages": [{"role": "user", "content": "hi"}], "logprobs": True, "top_logprobs": 2,
                              **adapter.model_fields()})
    finally:
        adapter.stop()
        capture.close()
    assert adapter.proc.poll() is not None
    assert s["error"] is None and s["ttft_ms"] >= 60
    assert s["server_timings"]["ttft_ms"] == pytest.approx(30) and s["server_timings"]["cache_n"] == 0
    assert s["server_timings"]["prefill_tps"] == pytest.approx(5 / 0.03)
    assert reply["choices"][0]["logprobs"]["content"][0]["top_logprobs"][1]["token"] == "no"
    assert "load brain-9b with ctx_size 4096" in texts(store, run_id)


def test_lemonade_without_the_model(store, free_port, no_other_servers):
    _run, capture = capture_for(store)
    adapter = LemonadeServer(fake_argv("lemonade"), Launch("D:/m.gguf", 4096, port=free_port), capture, "nope")
    adapter.ensure_loaded()
    try:
        with pytest.raises(LoadFailed, match="not registered"):
            adapter.wait_ready(20)
    finally:
        adapter.stop()
        capture.close()


def test_a_lemonade_speed_run_checks_ttft_against_the_backend(store, free_port, no_other_servers):
    model = store.add_model("9b", "D:/models/x/Qwen3.5-9B-Q4_K_M.gguf", ctx=4096)
    store.update_model(model["name"], served_as={"lemonade": "brain-9b"})
    store.add_suite("speed", "speed", {"ladder": [20], "output_tokens": 8, "repetitions": 2, "warmup": False})
    store.add_server("lemon", "lemonade", FAKE, port=free_port, flags=["--mode", "lemonade", "--load-seconds", "0.1"])
    run_id = worker.enqueue(store, "speed", "lemon", "9b")
    worker.drain(store, probe=FakeProbe())
    run = store.run(run_id)
    assert run["status"] == "done", run["error"]
    check = run["result"]["timing_check"]["ttft_ms"]
    assert check["server"] == pytest.approx(20) and check["client"] > check["server"]


# llama-bench


def test_llama_bench_rows_are_stored_per_model_quant_and_offload(store, no_other_servers):
    store.add_model("9b", "D:/models/x/Qwen3.5-9B-Q4_K_M.gguf")
    store.add_server("bench", "llama-bench", FAKE, flags=["--mode", "llama-bench", "-r", "2"])
    run_id = runs.bench(store, "bench", "9b", ["-p", "512", "-n", "128", "-ngl", "99,20", "-fa", "on", "-ub", "256"],
                        probe=FakeProbe())
    run = store.run(run_id)
    assert run["status"] == "done", run["error"]
    assert run["kind"] == "bench" and run["command"][-2:] == ["-o", "json"]
    rows = store.bench_rows(run_id=run_id)
    assert [(r["ngl"], r["fa"], r["ub"], r["n_prompt"], r["n_gen"]) for r in rows] == [
        (99, 1, 256, 512, 0), (99, 1, 256, 0, 128), (20, 1, 256, 512, 0), (20, 1, 256, 0, 128)]
    assert {r["quant"] for r in rows} == {"Q4_K_M"} and rows[0]["avg_ts"] == 1500.0 and rows[1]["avg_ts"] == 40.0
    assert rows[0]["raw"]["gpu_info"] == "NVIDIA GeForce RTX 2080"
    assert run["result"]["rows"] == 4 and store.telemetry(run_id)
    assert store.bench_rows(model_id=run["model_id"]) == rows


def test_a_failed_llama_bench_keeps_its_log(store, no_other_servers):
    store.add_model("9b", "D:/models/x/Qwen3.5-9B-Q4_K_M.gguf")
    store.add_server("bench", "llama-bench", FAKE, flags=["--mode", "llama-bench"])
    run_id = runs.bench(store, "bench", "9b", ["--bench-fail"], probe=FakeProbe())
    run = store.run(run_id)
    assert (run["status"], run["error"]) == ("failed", "llama-bench exited with code 1")
    assert store.bench_rows(run_id=run_id) == [] and "error: failed to load model" in texts(store, run_id)


def test_llama_bench_refuses_while_another_model_server_runs(store, monkeypatch):
    monkeypatch.setattr(procs, "running_model_servers", lambda: [("llama-server.exe", 4711)])
    store.add_model("9b", "D:/models/x/Qwen3.5-9B-Q4_K_M.gguf")
    store.add_server("bench", "llama-bench", FAKE, flags=["--mode", "llama-bench"])
    with pytest.raises(procs.Busy):
        runs.bench(store, "bench", "9b", probe=FakeProbe())
    assert store.runs() == []


def test_ollamas_native_body_pins_context_and_maps_the_thinking_switch():
    adapter = OllamaServer(["ollama.exe"], Launch("D:/m.gguf", 8192, port=11434), None, "brain-9b")
    body = adapter.native({"messages": [], "max_tokens": 64, "seed": 3, "dry_multiplier": 0.0, "stream": True,
                           "chat_template_kwargs": {"enable_thinking": False}})
    assert body["options"] == {"num_ctx": 8192, "num_predict": 64, "seed": 3} and body["think"] is False
    assert "think" not in adapter.native({"messages": []})


def test_a_bench_row_without_its_offload_fields_still_shows(capsys):
    from modelbench.cli import _show_bench
    _show_bench([{"quant": None, "ngl": None, "fa": None, "ub": 512, "n_prompt": 0, "n_gen": 0, "avg_ts": None,
                  "stddev_ts": None}])
    assert "ngl None" in capsys.readouterr().out


# Trials (benchmarking ticket 19): a trial starts its own server through the serve session and refuses a busy machine


@pytest.fixture
def trial_setup(store, free_port, tmp_path):
    store.add_model("9b", "D:/models/x/Qwen3.5-9B-Q4_K_M.gguf", ctx=8192)
    store.add_server("fake-llama", "llamacpp", FAKE, port=free_port, flags=["--mode", "llamacpp"])
    workspace = tmp_path / "workspace"
    (workspace / ".git").mkdir(parents=True)
    return store, workspace


def test_a_running_foreign_server_refuses_the_trial(trial_setup, monkeypatch, tmp_path):
    store, workspace = trial_setup
    monkeypatch.setattr(procs, "running_model_servers", lambda: [("llama-server.exe", 4242)])
    trial = trial_isolation.Trial(store.path, "t1", "fake-llama", "9b", workspace, TESTS / "stub_omp.py",
                                  folder=tmp_path / "t1", probe=FakeProbe())
    with pytest.raises(procs.Busy, match=r"llama-server.exe \(pid 4242\)"):
        trial.start(timeout=20)
    assert store.runs() == [] and not trial.running
    assert not (tmp_path / "t1" / "agent").exists()
    record = json.loads((tmp_path / "t1" / "trial.json").read_text(encoding="utf-8"))
    assert record["status"] == "refused" and "pid 4242" in record["error"]


def test_a_taken_port_refuses_the_trial(trial_setup, no_other_servers, owner_server, tmp_path):
    store, workspace = trial_setup
    owner_server("llamacpp", "--load-seconds", "0")  # the owner's server on the trial server's port
    trial = trial_isolation.Trial(store.path, "t2", "fake-llama", "9b", workspace, TESTS / "stub_omp.py",
                                  folder=tmp_path / "t2", probe=FakeProbe())
    with pytest.raises(procs.Busy, match="already listens"):
        trial.start(timeout=20)
    assert store.runs() == []
