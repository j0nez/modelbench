import pytest
from conftest import FAKE, FakeProbe

from modelbench import sweeps, worker
from modelbench.runs import RunError


@pytest.fixture
def swept(store, free_port, no_other_servers):
    """A fake llama-server, a profile on it, a speed suite and a quality suite."""
    store.add_model("9b", "D:/models/x/Qwen3.5-9B-Q4_K_M.gguf", ctx=4096)
    store.add_server("fake", "llamacpp", FAKE, port=free_port,
                     flags=["--mode", "llamacpp", "--load-seconds", "0.1"])
    store.add_profile("9b-brain", "fake", "9b", ctx=8192, start={"flash_attn": "on", "ubatch": 512},
                      sampler={"top_k": 20})
    store.add_suite("speed", "speed", {"ladder": [20, 40], "output_tokens": 8, "repetitions": 2, "warmup": False})
    store.add_suite("tool-use", "quality", {"tests": ["bfcl.simple"], "limit": 2})
    store.set_setting("default_sampler", {"temperature": 0.0})
    return store


def test_a_sweep_queues_one_run_per_value_and_suite_in_order(swept):
    store = swept
    sweep_id = sweeps.queue(store, "9b-brain", "ubatch", ["256", "1024"], ["speed", "tool-use"])
    runs = [store.run(i) for i in store.queued()]
    assert [(r["config"]["sweep_value"], r["suite"]) for r in runs] == [
        (256, "speed"), (256, "tool-use"), (1024, "speed"), (1024, "tool-use")]
    assert {r["config"]["sweep"] for r in runs} == {sweep_id}
    assert all(r["config"]["profile"] == "9b-brain" for r in runs)
    assert runs[0]["config"]["flags"] == ["--flash-attn", "on", "-ub", "256"]
    sweep = store.sweep(sweep_id)
    assert (sweep["profile"], sweep["setting"], sweep["values"], sweep["suites"]) == (
        "9b-brain", "ubatch", [256, 1024], ["speed", "tool-use"])


def test_each_kind_of_setting_reaches_its_runs(swept):
    store = swept
    ctx = sweeps.queue(store, "9b-brain", "ctx", ["8k", "16384"], ["speed"])
    assert [store.run(i)["ctx"] for i in store.queued()] == [8192, 16384]
    kv = sweeps.queue(store, "9b-brain", "kv_cache", ["q8_0", "f16"], ["speed"])
    flags = [r["config"]["flags"] for r in map(store.run, store.queued()) if r["config"]["sweep"] == kv]
    assert flags[0] == ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--flash-attn", "on", "-ub", "512"]
    temp = sweeps.queue(store, "9b-brain", "temperature", ["0", "0.6"], ["speed"])
    samplers = [r["config"]["sampler"] for r in map(store.run, store.queued()) if r["config"]["sweep"] == temp]
    assert samplers == [{"temperature": 0, "top_k": 20}, {"temperature": 0.6, "top_k": 20}]
    assert ctx < kv < temp
    store.add_suite("pinned", "speed", {"ladder": [20], "output_tokens": 8, "repetitions": 1,
                                        "sampler": {"temperature": 0.0}})
    with pytest.raises(RunError, match="pins its sampler"):
        sweeps.queue(store, "9b-brain", "temperature", ["0", "0.6"], ["pinned"])


def test_a_bad_value_queues_nothing(swept):
    store = swept
    for setting, values, match in (("ubatch", ["256", "big"], "big"), ("kv_cache", ["q5_9"], "q5_9"),
                                   ("temperature", ["0.5", "9"], "temperature"), ("mirostat", ["1"], "mirostat"),
                                   ("ubatch", [], "values"), ("auto", ["on"], "auto")):
        with pytest.raises((RunError, ValueError), match=match):
            sweeps.queue(store, "9b-brain", setting, values, ["speed"])
    with pytest.raises(RunError, match="no suite"):
        sweeps.queue(store, "9b-brain", "ubatch", ["256"], ["speed", "nope"])
    assert store.queued() == [] and store.sweeps() == []


def test_the_settings_and_presets_follow_the_server_kind():
    llama = sweeps.settings("llamacpp")
    assert llama["n_cpu_moe"].presets == ("20", "26", "32") and llama["kv_cache"].presets == ("q8_0", "f16")
    assert llama["ubatch"].speed_only and not llama["ctx"].speed_only and not llama["temperature"].speed_only
    assert "ngl" not in sweeps.settings("bmoe-server") and "cache_mb" in sweeps.settings("bmoe-server")
    assert set(sweeps.settings("ollama")) == {"ctx", *sweeps.request.SAMPLER}


def test_the_memory_guard_on_one_value_is_a_value_that_does_not_fit(swept):
    store = swept
    sweep_id = sweeps.queue(store, "9b-brain", "ubatch", ["256", "512", "1024"], ["speed"])

    def ram(n, pid):  # the server started with -ub 1024 fills the RAM
        import psutil
        return 95.0 if pid and "1024" in psutil.Process(pid).cmdline() else 50.0

    worker.drain(store, probe=FakeProbe(ram=ram))
    assert [store.run(i)["status"] for i in sorted(store.runs_of_sweep(sweep_id))] == [
        "done", "done", "aborted-memory"]
    result = sweeps.result(store, sweep_id)
    rows = result["rows"]
    assert [r["value"] for r in rows] == [256, 512, 1024]
    assert [r["state"] for r in rows] == ["done", "done", "doesn't fit"]
    assert "RAM at 95.0 %" in rows[2]["note"]
    assert rows[0]["decode_tps"]["mean"] > 0 and rows[0]["decode_tps"]["ci"] is not None
    assert rows[0]["vram_mib"] == 4500.0 and rows[0]["ram_mib"] == 8000.0 and rows[0]["commit_mib"] == 13000.0
    assert result["best"]["decode_tps"]["value"] in (256, 512)  # a value that doesn't fit is never best
    commands = [store.run(i)["command"] for i in store.runs_of_sweep(sweep_id)]
    assert [c[c.index("-ub") + 1] for c in commands] == ["256", "512", "1024"]


def _finish(store, sweep_id, decode, prefill, scores, vram):
    """Each value's speed run done with its repetitions' decode and prefill tok/s, its quality run with its sample
    scores, both with the value's VRAM peak."""
    for run_id in store.runs_of_sweep(sweep_id):
        run = store.run(run_id)
        v = run["config"]["sweep_value"]
        store.finish_run(run_id, "done", result={"memory": {"gpu_used_mib": vram[v], "ram_used_mib": 8000.0,
                                                            "commit_mib": 13000.0}})
        if run["suite"] == "speed":
            for rep, (d, p) in enumerate(zip(decode[v], prefill[v], strict=True)):
                store.add_sample(run_id, {"rung": 512, "rep": rep, "t": float(rep), "decode_tps": d, "prefill_tps": p})
        else:
            store.add_predictions(run_id, [
                {"test": "bfcl.simple", "sample_id": str(i), "epoch": 1, "target": {}, "prediction": {"answer": "x"},
                 "score": {"value": s, "passed": s > 0.5, "explanation": "", "metrics": {}, "scorer": "test"}}
                for i, s in enumerate(scores[v])])


def test_the_result_marks_the_best_value_per_metric_and_no_real_difference_inside_the_noise(swept):
    store = swept
    sweep_id = sweeps.queue(store, "9b-brain", "ubatch", ["256", "512", "1024"], ["speed", "tool-use"])
    _finish(store, sweep_id,
            decode={256: [50, 51, 49], 512: [60, 61, 59], 1024: [59, 60, 61]},
            prefill={256: [100, 101, 99], 512: [200, 201, 199], 1024: [300, 301, 299]},
            scores={256: [1, 1, 1, 1, 1], 512: [1, 1, 1, 1, 0], 1024: [0, 0, 0, 0, 1]},
            vram={256: 4000.0, 512: 4100.0, 1024: 6000.0})
    result = sweeps.result(store, sweep_id)
    assert [round(r["decode_tps"]["mean"]) for r in result["rows"]] == [50, 60, 60]
    assert [r["score"]["mean"] for r in result["rows"]] == [1.0, 0.8, 0.2]
    assert result["rows"][1]["score"]["ci"][0] < 0.8 < result["rows"][1]["score"]["ci"][1]
    best = result["best"]
    assert best["decode_tps"] == {"value": 512, "tied": [512, 1024], "verdict": "no real difference"}
    assert best["prefill_tps"] == {"value": 1024, "tied": [1024], "verdict": "best"}
    assert best["score"] == {"value": 256, "tied": [256, 512], "verdict": "no real difference"}
    assert best["vram_mib"] == {"value": 256, "tied": [256, 512], "verdict": "no real difference"}


def test_one_repetition_is_too_few_to_tell_and_waiting_values_are_not_ranked(swept):
    store = swept
    sweep_id = sweeps.queue(store, "9b-brain", "ubatch", ["256", "512", "1024"], ["speed"])
    for run_id in store.runs_of_sweep(sweep_id)[:2]:
        store.finish_run(run_id, "done")
        store.add_sample(run_id, {"rung": 512, "rep": 0, "t": 0.0, "decode_tps": 10.0 * run_id, "prefill_tps": 1.0})
    result = sweeps.result(store, sweep_id)
    assert [r["state"] for r in result["rows"]] == ["done", "done", "queued"]
    assert result["best"]["decode_tps"] == {"value": 512, "tied": [512], "verdict": "too few repetitions to tell"}
    assert "score" not in result["best"]


def test_the_best_value_is_saved_as_a_copy_of_the_base_as_it_was(swept):
    store = swept
    sweep_id = sweeps.queue(store, "9b-brain", "kv_cache", ["q8_0", "f16"], ["speed"])
    store.update_profile("9b-brain", ctx=4096)  # an edit after the sweep doesn't reach its saved values
    saved = sweeps.save_profile(store, sweep_id, "q8_0")
    assert saved["name"] == "9b-brain-kv_cache-q8_0" and saved["ctx"] == 8192
    assert saved["start"] == {"flash_attn": "on", "ubatch": 512, "cache_type_k": "q8_0", "cache_type_v": "q8_0"}
    assert saved["sampler"] == {"top_k": 20}
    with pytest.raises(ValueError, match="already"):
        sweeps.save_profile(store, sweep_id, "q8_0")
    with pytest.raises(ValueError, match="not one of"):
        sweeps.save_profile(store, sweep_id, "q4_0")


def test_a_speed_only_llama_cpp_sweep_offers_llama_bench(swept):
    store = swept
    ub = store.sweep(sweeps.queue(store, "9b-brain", "ubatch", ["256", "512", "1024"], ["speed"]))
    assert sweeps.bench_command(ub) == ["modelbench", "bench", "9b", "--server", "llama-bench", "--",
                                        "-fa", "on", "-ub", "256,512,1024"]
    temp = store.sweep(sweeps.queue(store, "9b-brain", "temperature", ["0", "1"], ["speed"]))
    assert sweeps.bench_command(temp) is None


def test_a_sessions_runs_score_is_its_values_quality_score(swept):
    store = swept
    store.add_suite("project", "sessions", {"project": "todo"})
    sweep_id = sweeps.queue(store, "9b-brain", "temperature", ["0", "0.6"], ["project"])
    for run_id, score in zip(store.runs_of_sweep(sweep_id), (0.5, 0.8), strict=True):
        store.finish_run(run_id, "done", result={"score": score, "curve": [score]})
    result = sweeps.result(store, sweep_id)
    assert [r["score"]["mean"] for r in result["rows"]] == [0.5, 0.8]  # one score per run: no predictions
    assert result["best"]["score"]["verdict"] == "too few repetitions to tell"
