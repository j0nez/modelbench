import json

import pytest
from conftest import FAKE, FakeProbe

from modelbench import compare, profiles, request, views, worker
from modelbench.runs import RunError


def test_start_settings_become_the_flags_of_their_server_kind():
    start = {"ngl": 99, "n_cpu_moe": 30, "cache_type_k": "q8_0", "cache_type_v": "q4_0", "flash_attn": "on",
             "batch": 2048, "ubatch": 512, "cache_ram": 1024, "load": "no-mmap", "threads": 6}
    assert profiles.start_flags("llamacpp", start) == [
        "-ngl", "99", "--n-cpu-moe", "30", "--cache-type-k", "q8_0", "--cache-type-v", "q4_0", "--flash-attn", "on",
        "-b", "2048", "-ub", "512", "--cache-ram", "1024", "--no-mmap", "-t", "6"]
    assert profiles.start_flags("llamacpp", {"load": "mmap"}) == []
    assert profiles.start_flags("bmoe-server", {"auto": True, "ubatch": 512, "cache_mb": 4000}) == [
        "--ubatch", "512", "--cache-mb", "4000", "--auto"]
    assert profiles.start_flags("bmoe-server", {"auto": False}) == []
    assert profiles.start_flags("ollama", {}) == []


def test_start_settings_are_checked_against_their_server_kind():
    with pytest.raises(ValueError, match="ngl"):
        profiles.check_start("bmoe-server", {"ngl": 99})
    with pytest.raises(ValueError, match="cache_type_k"):
        profiles.check_start("llamacpp", {"cache_type_k": "q5_9"})
    with pytest.raises(ValueError, match="ubatch"):
        profiles.check_start("llamacpp", {"ubatch": -1})


def test_sampler_ranges_are_the_brains():
    request.check_sampler({"temperature": 0.7, "top_k": 20, "min_p": 0.05, "presence_penalty": -1.5, "seed": 3})
    for bad, match in (({"top_k": 2.5}, "top_k"), ({"temperature": 2.5}, "temperature"), ({"min_p": -0.1}, "min_p"),
                       ({"seed": 1.5}, "seed"), ({"mirostat": 1}, "unknown")):
        with pytest.raises(ValueError, match=match):
            request.check_sampler(bad)


def test_a_system_prompt_fills_in_or_leads_the_samples_own():
    user = [{"role": "user", "content": "hi"}]
    assert request.with_system(user, "") == user
    assert request.with_system(user, "Be brief.") == [{"role": "system", "content": "Be brief."}, *user]
    own = [{"role": "system", "content": "Tools: f(x)"}, *user]
    assert request.with_system(own, "Be brief.") == [{"role": "system", "content": "Be brief.\n\nTools: f(x)"}, *user]


@pytest.fixture
def profiled(store, free_port, no_other_servers, tmp_path):
    """A fake llama-server that records its argv and requests, and a profile on it."""
    recorded = tmp_path / "requests.jsonl"
    store.add_model("9b", "D:/models/x/Qwen3.5-9B-Q4_K_M.gguf", ctx=4096)
    store.add_server("fake", "llamacpp", FAKE, port=free_port,
                     flags=["--mode", "llamacpp", "--load-seconds", "0.1", "--record", str(recorded)])
    store.add_profile("9b-brain", "fake", "9b", ctx=8192, start={"flash_attn": "on", "ubatch": 512},
                      flags=["--no-warmup"], sampler={"temperature": 0.6, "top_k": 20}, thinking="off",
                      system_prompt="You are the brain. Be brief.")

    def requests():
        lines = [json.loads(line) for line in recorded.read_text(encoding="utf-8").splitlines()]
        return lines[0]["argv"], [e["body"] for e in lines[1:] if e["path"] == "/v1/chat/completions"]
    return store, requests


def _chat_carries_the_profile(body):
    assert body["messages"][0] == {"role": "system", "content": "You are the brain. Be brief."} or \
        body["messages"][0]["content"].startswith("You are the brain. Be brief.\n\n")
    assert (body["temperature"], body["top_k"]) == (0.6, 20)
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


def test_a_speed_run_from_a_profile_sends_its_sampler_system_prompt_and_flags(profiled):
    store, requests = profiled
    store.add_suite("speed", "speed", {"ladder": [20], "output_tokens": 8, "repetitions": 1, "warmup": False})
    store.set_setting("default_sampler", {"seed": 1, "temperature": 0.0})  # the profile's is set over it
    run_id = profiles.enqueue(store, "speed", "9b-brain")
    worker.drain(store, probe=FakeProbe())
    run = store.run(run_id)
    assert run["status"] == "done", run["error"]
    assert run["ctx"] == 8192
    assert run["config"]["profile"] == "9b-brain" and run["config"]["sampler"] == {"seed": 1, "temperature": 0.6,
                                                                                  "top_k": 20}
    assert views.sampler_note(run["config"]) == "seed 1, temperature 0.6, top_k 20 (profile 9b-brain)"
    [listed] = store.runs(ids=[run_id])
    assert compare.provenance(listed)["sampler"] == "seed 1, temperature 0.6, top_k 20 (profile 9b-brain)"
    assert views.result_row(listed)["profile"] == "9b-brain"
    argv, bodies = requests()
    assert argv[argv.index("-c") + 1] == "8192"
    assert argv[-5:] == ["--flash-attn", "on", "-ub", "512", "--no-warmup"]
    assert bodies and all(b["seed"] == 1 for b in bodies)
    for body in bodies:
        _chat_carries_the_profile(body)


def test_a_quality_run_from_a_profile_sends_its_sampler_and_system_prompt(profiled):
    store, requests = profiled
    store.add_suite("tool-use", "quality", {"tests": ["bfcl.simple", "bfcl.irrelevance.text"], "limit": 1})
    store.set_setting("default_sampler", {"temperature": 0.0, "seed": 7})
    run_id = profiles.enqueue(store, "tool-use", "9b-brain")
    worker.drain(store, probe=FakeProbe())
    run = store.run(run_id)
    assert run["status"] == "done", run["error"]
    assert run["config"]["system_prompt"] == "You are the brain. Be brief." and run["config"]["thinking"] == "off"
    _, bodies = requests()
    assert len(bodies) == 2
    for body in bodies:
        _chat_carries_the_profile(body)
    text = next(b for b in bodies if "tools" not in b)  # the JSON-in-text handler keeps its own system prompt
    assert text["messages"][0]["content"].count("You are the brain") == 1 and len(text["messages"][0]["content"]) > 40


def test_a_runs_sampler_is_the_suites_pin_else_the_profiles_over_the_default_else_the_default(store):
    store.add_model("9b", "D:/m.gguf")
    store.add_server("fake", "llamacpp", FAKE, port=1)
    store.set_setting("default_sampler", {"temperature": 0.0, "seed": 1234})
    speed = {"ladder": [20], "output_tokens": 8, "repetitions": 1}
    store.add_suite("speed", "speed", speed)
    store.add_suite("pinned", "speed", {**speed, "sampler": {"temperature": 1.0, "seed": 7}})
    store.add_profile("card", "fake", "9b", sampler={"temperature": 0.6, "top_k": 20})
    store.add_profile("plain", "fake", "9b")

    def sampler(run_id):
        config = store.run(run_id)["config"]
        assert "profile_sampler" not in config
        return config["sampler"], config["sampler_source"], views.sampler_note(config)
    assert sampler(profiles.enqueue(store, "pinned", "card")) == (
        {"temperature": 1.0, "seed": 7}, "suite", "temperature 1.0, seed 7 (the suite's pin)")
    assert sampler(profiles.enqueue(store, "speed", "card")) == (
        {"temperature": 0.6, "seed": 1234, "top_k": 20}, "profile",
        "temperature 0.6, seed 1234, top_k 20 (profile card)")
    assert sampler(profiles.enqueue(store, "speed", "plain")) == (
        {"temperature": 0.0, "seed": 1234}, "default", "temperature 0.0, seed 1234 (the default sampler)")
    assert sampler(worker.enqueue(store, "speed", "fake", "9b"))[1] == "default"  # no profile
    assert sampler(worker.enqueue(store, "pinned", "fake", "9b"))[1] == "suite"
    store.set_setting("default_sampler", dict(request.GREEDY))
    assert sampler(worker.enqueue(store, "speed", "fake", "9b"))[2] == "greedy (the default sampler)"
    with pytest.raises(RunError, match="no profile"):
        profiles.enqueue(store, "speed", "nope")


def test_import_from_the_brain_takes_each_models_ctx(store, tmp_path):
    models = tmp_path / "models.json"
    models.write_text(json.dumps({"profiles": [{"name": "qwen3.5", "ctx": 24576, "file": "D:/m/Q-9B-Q4_K_M.gguf"},
                                               {"name": "lfm", "ctx": 8192, "file": "D:/m/LFM-Q8_0.gguf"}]}),
                      encoding="utf-8")
    store.add_server("llama", "llamacpp", "llama-server.exe", port=8090)
    assert profiles.import_brain(store, models, "llama") == ["qwen3.5", "lfm"]
    p = store.profile("qwen3.5")
    assert (p["server"], p["model"], p["ctx"], p["sampler"]) == ("llama", "qwen3.5", 24576, {})
    assert profiles.import_brain(store, models, "llama") == []  # once


def test_a_profile_with_a_bad_value_is_refused_at_queue_time(store):
    store.add_model("9b", "D:/m.gguf")
    store.add_server("fake", "llamacpp", FAKE, port=1)
    store.add_suite("speed", "speed", {"ladder": [20], "output_tokens": 8, "repetitions": 1})
    store.add_profile("hot", "fake", "9b", sampler={"temperature": 9})  # written past the form
    with pytest.raises(RunError, match="profile 'hot': temperature"):
        profiles.enqueue(store, "speed", "hot")


def test_a_suite_that_needs_more_context_raises_the_runs_ctx_and_says_so(store):
    store.add_model("9b", "D:/m.gguf", ctx=8192)
    store.add_server("fake", "llamacpp", FAKE, port=1)
    store.add_suite("recall", "quality", {"tests": ["ruler.niah_single_2"], "lengths": [4096, 24576],
                                          "max_tokens": 1024})
    store.add_profile("brain", "fake", "9b", ctx=24576)
    run = store.run(profiles.enqueue(store, "recall", "brain"))
    assert run["ctx"] == 25856  # 24576 + 1024 reply tokens + 64, rounded up to 256
    assert views.ctx_note(run) == "ctx 25,856: raised from 24,576 for recall's 24k prompts"


def test_a_raise_above_the_models_trained_context_is_refused(store, tmp_path):
    from test_gguf import write_gguf
    path = tmp_path / "m.gguf"
    write_gguf(path, [("token_embd.weight", 64)], {"general.architecture": (8, "qwen35"),
                                                   "qwen35.context_length": (4, 16384)})
    store.add_model("small", str(path), ctx=8192)
    store.add_server("fake", "llamacpp", FAKE, port=1)
    store.add_suite("recall", "quality", {"tests": ["ruler.niah_single_2"], "lengths": [4096, 24576]})
    store.add_suite("short", "quality", {"tests": ["ruler.niah_single_2"], "lengths": [12288], "max_tokens": 4000})
    with pytest.raises(RunError, match="needs ctx 26,688 for its 24k prompts, above the 16,384 small was trained"):
        worker.enqueue(store, "recall", "fake", "small")
    assert store.run(worker.enqueue(store, "short", "fake", "small"))["ctx"] == 16384  # rounded, held to 16k


def test_a_ctx_given_for_the_run_is_kept(store):
    store.add_model("9b", "D:/m.gguf", ctx=4096)
    store.add_server("fake", "llamacpp", FAKE, port=1)
    store.add_suite("speed", "speed", {"ladder": [512, 12288], "output_tokens": 256, "repetitions": 1})
    store.add_profile("brain", "fake", "9b")
    assert store.run(worker.enqueue(store, "speed", "fake", "9b"))["ctx"] == 12800  # the model's 4096, raised
    kept = store.run(worker.enqueue(store, "speed", "fake", "9b", ctx=8192))
    assert kept["ctx"] == 8192  # 12288 is skipped, as asked, and the run says so
    assert views.ctx_note(kept) == "ctx 8,192: given for the run, too small for speed's 12k prompts (skipped)"
    from modelbench import sweeps
    sweeps.queue(store, "brain", "ctx", ["8k", "16k"], ["speed"])
    assert [store.run(i)["ctx"] for i in store.queued()][-2:] == [8192, 16384]
