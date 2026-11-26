import json

import pytest
from conftest import FAKE, FakeProbe

from modelbench import experiments, manifest, worker
from modelbench.cli import main
from modelbench.runs import RunError


@pytest.fixture
def lab(store, free_port, no_other_servers):
    """A fake llama-server with a greedy and a sampled profile, a fake bmoe-server profile, a speed and a quality
    suite."""
    store.add_model("9b", "D:/models/x/Qwen3.5-9B-Q4_K_M.gguf", ctx=4096)
    store.add_server("fake", "llamacpp", FAKE, port=free_port, flags=["--mode", "llamacpp", "--load-seconds", "0.1"])
    store.add_server("fake-bmoe", "bmoe-server", FAKE, port=free_port, flags=["--mode", "bmoe"])
    store.set_setting("default_sampler", {"temperature": 0.0, "seed": 1234})
    store.add_profile("greedy", "fake", "9b", ctx=8192, start={"ubatch": 512})
    store.add_profile("sampled", "fake", "9b", ctx=8192, sampler={"temperature": 0.6, "top_k": 20})
    store.add_profile("bmoe", "fake-bmoe", "9b", ctx=8192)
    store.add_suite("speed", "speed", {"ladder": [20, 40], "output_tokens": 8, "repetitions": 2, "warmup": False})
    store.add_suite("tool-use", "quality", {"tests": ["bfcl.simple"], "limit": 2})
    return store


def spec(**over):
    data = {"question": "Does -ub 1024 decode faster?", "suites": ["speed"], "repeats": 2, "seed": 500,
            "arms": [{"label": "ub512", "profile": "greedy"},
                     {"label": "ub1024", "profile": "greedy", "changes": {"start": {"ubatch": 1024}}}]}
    return experiments.parse({**data, **over})


def test_two_arms_two_repeats_queue_four_runs_each_naming_its_experiment_arm_and_seed(lab):
    store = lab
    exp_id = experiments.create(store, spec())
    ids = experiments.queue(store, exp_id)
    assert ids == store.queued() and len(ids) == 4
    arms = {a["id"]: a["label"] for a in store.arms(exp_id)}
    runs = [store.run(i) for i in ids]
    assert [(arms[r["arm_id"]], r["config"]["repeat"], r["config"]["seed"]) for r in runs] == [
        ("ub512", 1, 500), ("ub512", 2, 501), ("ub1024", 1, 500), ("ub1024", 2, 501)]  # arm by arm, repeats together
    assert all(r["experiment_id"] == exp_id and r["config"]["sampler"]["seed"] == r["config"]["seed"] for r in runs)
    assert runs[2]["config"]["flags"] == ["-ub", "1024"] and runs[2]["config"]["profile"] == "greedy"
    for r in runs:
        written = json.loads(manifest.path(r["id"]).read_text(encoding="utf-8"))
        assert written["experiment"]["id"] == exp_id and written["experiment"]["question"] == spec()["question"]
        assert (written["arm"]["label"], written["arm"]["seed"]) == (arms[r["arm_id"]], r["config"]["seed"])
    worker.drain(store, probe=FakeProbe())
    assert [store.run(i)["status"] for i in ids] == ["done"] * 4
    finished = manifest.load(store, ids[3])
    assert (finished["arm"]["label"], finished["arm"]["repeat"], finished["arm"]["seed"]) == ("ub1024", 2, 501)
    assert "-ub" in store.run(ids[3])["command"]
    with pytest.raises(RunError, match="queued already"):
        experiments.queue(store, exp_id)


def test_ctx_and_thinking_changes_reach_the_run(lab):
    store = lab
    arms = [{"label": "long", "profile": "greedy", "changes": {"ctx": 16384, "thinking": "off",
                                                              "system_prompt": "Be brief."}}]
    run = store.run(experiments.queue(store, experiments.create(store, spec(repeats=1, arms=arms)))[0])
    assert run["ctx"] == 16384
    assert (run["config"]["thinking"], run["config"]["system_prompt"]) == ("off", "Be brief.")


def test_a_greedy_arm_is_refused_quality_repeats_but_not_speed_repeats(lab):
    store = lab
    with pytest.raises(RunError, match=r"arm 'ub512' is greedy \(the sampler's temperature is 0\).*tool-use"):
        experiments.create(store, spec(suites=["speed", "tool-use"]))
    assert store.experiments() == []
    experiments.create(store, spec(suites=["speed", "tool-use"], repeats={"speed": 3}))  # quality once: fine
    sampled = [{"label": "a", "profile": "sampled"}, {"label": "b", "profile": "sampled",
                                                      "changes": {"sampler": {"temperature": 1.0}}}]
    exp_id = experiments.create(store, spec(suites=["tool-use"], arms=sampled))
    assert len(experiments.queue(store, exp_id)) == 4


def test_bmoe_samples_only_from_its_flags_and_takes_the_seed_as_one(lab):
    store = lab
    one = lambda changes: [{"label": "x", "profile": "bmoe", "changes": changes}]  # noqa: E731
    with pytest.raises(RunError, match="only from its --temp flag"):
        experiments.create(store, spec(suites=["tool-use"], arms=one({})))
    with pytest.raises(RunError, match="bmoe-server takes no start flag for min_p"):
        experiments.create(store, spec(suites=["speed"], arms=one({"sampler": {"temperature": 0.7, "min_p": 0.1}})))
    with pytest.raises(RunError, match="--mtp drafting needs greedy"):
        experiments.create(store, spec(suites=["tool-use"], arms=one({"flags": ["--temp", "0.6", "--mtp"]})))
    exp_id = experiments.create(store, spec(suites=["tool-use"], arms=one({"flags": ["--temp", "0.6",
                                                                                     "--seed", "7"]})))
    flags = [store.run(i)["config"]["flags"] for i in experiments.queue(store, exp_id)]
    assert flags == [["--temp", "0.6", "--seed", "500"], ["--temp", "0.6", "--seed", "501"]]


def test_an_arm_change_the_suite_or_profile_rejects_is_refused_before_queueing(lab):
    store = lab
    for changes, suite, match in (({"suite": {"ladder": [0]}}, "speed", "speed'?: ladder"),
                                  ({"suite": {"edit_format": "zzz"}}, "tool-use", "edit_format"),
                                  ({"suite": {"project": "todo"}}, "speed", "'project' is not a setting of suite"),
                                  ({"start": {"ubatch": "big"}}, "speed", "ubatch"),
                                  ({"sampler": {"temperature": 9}}, "speed", "temperature"),
                                  ({"request": {"parallel_tool_calls": False}}, "speed", "unknown rule 'parallel_"),
                                  ({"tools": ["read"]}, "speed", "ticket 11"),
                                  ({"colour": "red"}, "speed", "not an arm change")):
        arms = [{"label": "bad", "profile": "greedy", "changes": changes}]
        with pytest.raises(RunError, match=match):
            experiments.create(store, spec(suites=[suite], repeats=1, arms=arms))
    assert store.experiments() == []
    exp_id = experiments.create(store, spec(repeats=1, arms=[
        {"label": "short", "profile": "greedy", "changes": {"start": {"ngl": 99}, "suite": {"output_tokens": 4}}}]))
    store.update_profile("greedy", server="fake-bmoe", start={})  # checked again when queued: bmoe has no -ngl
    with pytest.raises(RunError, match="ngl: not a start setting of a bmoe-server"):
        experiments.queue(store, exp_id)
    assert store.queued() == []
    store.update_profile("greedy", server="fake")
    experiments.queue(store, exp_id)
    assert store.run(store.queued()[0])["config"]["output_tokens"] == 4
    store.add_suite("pinned", "speed", {"ladder": [20], "output_tokens": 8, "repetitions": 1,
                                        "sampler": {"temperature": 0.0}})
    with pytest.raises(RunError, match="pins its sampler"):
        experiments.create(store, spec(suites=["pinned"], arms=[
            {"label": "hot", "profile": "sampled", "changes": {"sampler": {"temperature": 1.0}}}]))


def test_new_queue_and_show_round_trip_a_toml_file(tmp_path, monkeypatch, capsys, no_other_servers):
    monkeypatch.setenv("MODELBENCH_HOME", str(tmp_path))
    main(["init"])
    main(["add-model", "9b", "D:/x/Q-9B-Q4_K_M.gguf", "--ctx", "4096"])
    from modelbench.store import Store
    with Store(tmp_path / "modelbench.db") as store:
        store.add_server("fake", "llamacpp", FAKE, port=1)
        store.add_profile("hot", "fake", "9b", sampler={"temperature": 0.7})
        store.add_suite("tiny", "speed", {"ladder": [20], "output_tokens": 8, "repetitions": 1})
    text = """question = "Does a short system prompt cost speed?"
origin = "B117"
notes = "own words"
seed = 42
suites = ["tiny"]
repeats = 2

[[arms]]
label = "plain"
profile = "hot"

[[arms]]
label = "prompt"
profile = "hot"

[arms.changes]
system_prompt = "Be brief."
flags = ["--cache-ram", "0"]
sampler = { top_k = 20 }
"""
    file = tmp_path / "exp.toml"
    file.write_text(text, encoding="utf-8")
    capsys.readouterr()
    main(["experiment", "new", str(file)])
    assert "experiment 1: Does a short system prompt cost speed?" in capsys.readouterr().out
    main(["experiment", "show", "1", "--toml"])
    shown = capsys.readouterr().out
    assert experiments.parse(__import__("tomllib").loads(shown)) == experiments.load(file)
    main(["experiment", "queue", "1"])
    assert "queued runs 1-4 (4)" in capsys.readouterr().out
    main(["experiment", "show", "1"])
    out = capsys.readouterr().out
    assert "experiment 1 (B117): Does a short system prompt cost speed?" in out and "base seed 42" in out
    assert "arm prompt: profile hot" in out and "repeat 2 seed 43" in out
    (tmp_path / "again.toml").write_text(shown, encoding="utf-8")
    main(["experiment", "new", str(tmp_path / "again.toml")])
    main(["experiment", "show", "2", "--toml"])
    assert capsys.readouterr().out.endswith(shown)
    bad = tmp_path / "bad.toml"
    bad.write_text('question = "x"\nsuites = ["tiny"]\n', encoding="utf-8")
    with pytest.raises(SystemExit, match="arms"):
        main(["experiment", "new", str(bad)])


def test_b117_parallel_tool_calls_false_true_and_omitted_is_one_experiment(lab):
    store = lab
    arms = [{"label": "false", "profile": "greedy", "changes": {"request": {"force": {"parallel_tool_calls": False}}}},
            {"label": "true", "profile": "greedy", "changes": {"request": {"force": {"parallel_tool_calls": True}}}},
            {"label": "omitted", "profile": "greedy", "changes": {"request": {"drop": ["parallel_tool_calls"]}}}]
    ids = experiments.queue(store, experiments.create(store, spec(suites=["tool-use"], repeats=1, arms=arms,
                                                                  origin="B117")))
    assert [store.run(i)["config"]["request"] for i in ids] == [
        {"force": {"parallel_tool_calls": False}}, {"force": {"parallel_tool_calls": True}},
        {"drop": ["parallel_tool_calls"]}]
    with pytest.raises(RunError, match="both"):
        experiments.create(store, spec(arms=[{"label": "x", "profile": "greedy", "changes": {"request": {
            "force": {"seed": 1}, "drop": ["seed"]}}}]))
    with pytest.raises(RunError, match="'temperature' is in both"):  # the sampler is forced as well
        experiments.create(store, spec(arms=[{"label": "x", "profile": "greedy", "changes": {
            "sampler": {"temperature": 0.5}, "request": {"drop": ["temperature"]}}}]))


def test_a_sampler_arm_becomes_start_flags_and_forced_request_fields(lab):
    store = lab
    arms = [{"label": "hot", "profile": "greedy", "changes": {"sampler": {"temperature": 1.0, "top_k": 20},
                                                              "request": {"force": {"parallel_tool_calls": True}}}},
            {"label": "bmoe-hot", "profile": "bmoe", "changes": {"sampler": {"temperature": 0.7, "top_p": 0.9}}}]
    ids = experiments.queue(store, experiments.create(store, spec(suites=["tool-use"], repeats=2, arms=arms)))
    runs = [store.run(i) for i in ids]
    assert runs[0]["config"]["flags"] == ["-ub", "512", "--temp", "1.0", "--top-k", "20", "--seed", "500"]
    assert runs[0]["config"]["request"] == {"force": {"parallel_tool_calls": True, "temperature": 1.0, "top_k": 20,
                                                      "seed": 500}}
    assert runs[1]["config"]["request"]["force"]["seed"] == 501
    assert runs[2]["config"]["flags"] == ["--temp", "0.7", "--top-p", "0.9", "--seed", "500"]  # bmoe: flags only
    assert runs[2]["config"]["request"]["force"] == {"temperature": 0.7, "top_p": 0.9, "seed": 500}


def test_a_sampler_arm_on_a_drafting_server_is_refused_before_it_starts(lab):
    store = lab
    store.add_profile("mtp", "fake", "9b", flags=["--mtp"])
    with pytest.raises(RunError, match=r"arm 'hot'.*--mtp.*needs greedy decoding"):
        experiments.create(store, spec(arms=[{"label": "hot", "profile": "mtp",
                                              "changes": {"sampler": {"temperature": 0.8}}}]))
    store.add_profile("poly-mtp", "fake", "9b", flags=["--poly-mtp"])  # PolyStrata's draft model
    with pytest.raises(RunError, match="--poly-mtp"):
        experiments.create(store, spec(arms=[{"label": "hot", "profile": "poly-mtp",
                                              "changes": {"sampler": {"temperature": 0.8}}}]))
    with pytest.raises(RunError, match="--ngram"):
        experiments.create(store, spec(arms=[{"label": "hot", "profile": "greedy",
                                              "changes": {"flags": ["--ngram"], "sampler": {"temperature": 0.8}}}]))
