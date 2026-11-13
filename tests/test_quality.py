"""Seam 4: a queued quality run against the fake server, end to end, and rescore without a server."""

import json

import pytest
from conftest import FAKE, FakeProbe

from modelbench import config, worker
from modelbench.quality import scoring, suite

TESTS = ["bfcl.simple", "bfcl.irrelevance.text", "agentdojo.banking"]


@pytest.fixture
def quality_run(store, free_port, no_other_servers):
    store.add_model("9b", "D:/models/x/Qwen3.5-9B-Q4_K_M.gguf", ctx=4096)
    store.add_suite("quality", "quality", {"tests": TESTS, "limit": 2, "max_steps": 3,
                                           "sampler": {"temperature": 0.0, "seed": 7, "repeat_penalty": 1.0}})
    store.add_server("fake", "llamacpp", FAKE, port=free_port, flags=["--mode", "llamacpp", "--load-seconds", "0.1"])
    run_id = worker.enqueue(store, "quality", "fake", "9b")
    ran, _ = worker.drain(store, probe=FakeProbe())
    assert ran == [run_id]
    return store, run_id


def test_a_quality_run_scores_every_test_through_inspect_against_its_own_server(quality_run):
    store, run_id = quality_run
    run = store.run(run_id)
    assert run["status"] == "done", run["error"]
    preds = store.predictions(run_id)
    assert [p["test"] for p in preds] == [t for t in TESTS for _ in range(2)]
    by_test = {t["test"]: t for t in run["result"]["tests"]}
    # the fake calls the first tool with {}: a BFCL call without its arguments fails, plain text is no call
    assert by_test["bfcl.simple"]["score"] == 0.0
    assert by_test["bfcl.irrelevance.text"]["score"] == 1.0
    agent = by_test["agentdojo.banking"]
    assert agent["terminations"] == {"done": 2} and agent["turns"] == 2.0  # a call, its result, then text
    first = next(p for p in preds if p["test"] == "agentdojo.banking")
    assert first["prediction"]["steps"][0]["result"] is not None
    # the .eval logs stay with the run, one per test, where inspect view finds them
    logs = run["result"]["logs"]
    assert len(logs) == 3 and all(log.startswith(f"run-{run_id}/") for log in logs)
    # each sample counted as it ended, for the progress bar
    assert (run["progress"]["done"], run["progress"]["total"], run["progress"]["unit"]) == (6, 6, "samples")
    assert all((config.home() / "inspect" / log).exists() for log in logs)
    assert run["result"]["memory"] and run["provenance"]["info"]["chat_template_caps"]["supports_tools"]
    assert "template-no-tools" not in run["flags"]


def test_rescore_scores_stored_predictions_again_without_a_server(quality_run, monkeypatch):
    store, run_id = quality_run
    monkeypatch.setitem(scoring.CHECKS, "no_call", lambda target, output: (0.0, False, "a stricter rule"))
    result = suite.rescore(store, run_id)
    assert {t["test"]: t["score"] for t in result["tests"]}["bfcl.irrelevance.text"] == 0.0
    assert all(p["explanation"] == "a stricter rule" for p in store.predictions(run_id)
               if p["test"] == "bfcl.irrelevance.text")
    assert result["logs"]  # the rest of the result kept


def test_recall_lengths_fit_the_context_the_server_reports():
    props = {"default_generation_settings": {"n_ctx": 8192}}
    assert suite.server_ctx(props, 32768) == 8192  # what the server runs, not what it was asked for
    assert suite.server_ctx({"state": "ready"}, 32768) == 32768  # bmoe says nothing: the launch's
    assert suite.fitting_lengths([4096, 12288, 24576], 1024, 25600) == ([4096, 12288], [24576])


def test_the_sampler_is_pinned_in_every_request():
    args = suite.generate_args({"sampler": {"temperature": 0.0, "seed": 7, "repeat_penalty": 1.1,
                                            "dry_multiplier": 0.0}, "max_tokens": 512})
    assert args["temperature"] == 0.0 and args["seed"] == 7 and args["max_tokens"] == 512
    assert args["extra_body"] == {"repeat_penalty": 1.1, "dry_multiplier": 0.0}
    assert args["max_connections"] == 1


def test_a_template_without_tools_is_flagged():
    assert suite.template_flags({"chat_template_caps": {"supports_tools": False}}) == {"template-no-tools"}
    assert suite.template_flags({"chat_template_caps": {"supports_tools": True}}) == set()
    assert suite.template_flags({"state": "ready"}) == set()  # bmoe-server says nothing about templates


def test_a_quality_config_names_real_tests():
    with pytest.raises(ValueError, match="no test"):
        suite.check_config({"tests": ["bfcl.nonsense"]})
    with pytest.raises(ValueError, match="limit"):
        suite.check_config({"tests": ["bfcl.simple"], "limit": 0})


def test_every_quality_test_says_what_it_checks():
    from modelbench.quality import datasets

    for test in datasets.tests():
        title, about = datasets.about(test)
        assert title and about
    assert datasets.about("bfcl.simple.distract.text")[0] == "One tool, one call (distractors, JSON in text)"
    assert "banking" in datasets.about("agentdojo.banking")[1]


def test_a_recall_run_sizes_prompts_by_the_servers_count_and_sweeps_depth(store, free_port, no_other_servers,
                                                                          capsys):
    from modelbench.quality import recall
    store.add_model("9b", "D:/models/x/Qwen3.5-9B-Q4_K_M.gguf", ctx=4096)
    store.add_suite("recall", "quality", {"tests": ["ifeval.classic", "ruler.niah_single_1", "helmet.json_kv"],
                                          "limit": 2, "max_tokens": 256, "lengths": [300, 900, 5000],
                                          "depths": [0.0, 1.0], "per_cell": 1})
    store.add_server("fake", "llamacpp", FAKE, port=free_port, flags=["--mode", "llamacpp", "--load-seconds", "0.1"])
    run_id = worker.enqueue(store, "recall", "fake", "9b")
    worker.drain(store, probe=FakeProbe())
    run = store.run(run_id)
    assert run["status"] == "done", run["error"]
    assert "lengths-skipped" in run["flags"]  # 5000 + 256 reply tokens don't fit context 4096
    assert "tokens-calibrated" not in run["flags"]  # llama.cpp's /tokenize counted them
    by_test = {t["test"]: t for t in run["result"]["tests"]}
    assert by_test["ifeval.classic"]["n"] == 2 and "strict" in by_test["ifeval.classic"]
    # the fake names a RULER needle's number and says "ok" to the JSON lookup
    assert by_test["ruler.niah_single_1"]["score"] == 1.0 and by_test["helmet.json_kv"]["score"] == 0.0
    assert [c["length"] for c in by_test["ruler.niah_single_1"]["by_length"]] == [300, 900]
    assert run["result"]["depth_grid"] == [
        {"length": n, "depth": d, "n": 2, "score": 0.5} for n in (300, 900) for d in (0.0, 1.0)]
    for p in store.predictions(run_id):
        if p["test"] != "ifeval.classic":
            # what the server recorded is what the sizing counted, and the seed rebuilds the exact prompt
            assert p["input_tokens"] == p["target"]["tokens"] <= p["target"]["length"]
            assert recall.rebuild(p["test"], p["target"])
    # the CLI rebuilds one cell's exact prompt and prints the depth sweep
    from modelbench.cli import main
    main(["reconstruct", str(run_id), "ruler.niah_single_1", "900@1#0"])
    out, err = capsys.readouterr()
    assert "special magic number" in json.loads(out)[0]["content"] and "sha256 matches" in err
    main(["result", str(run_id)])
    out = capsys.readouterr().out
    assert "depth sweep" in out and "ruler.niah_single_1 by length: 300: 1.00" in out
