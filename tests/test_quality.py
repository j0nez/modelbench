"""Seam 4: a queued quality run against the fake server, end to end, and rescore without a server."""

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
    monkeypatch.setitem(scoring.CHECKS, "no_call", lambda target, output: (False, "a stricter rule"))
    result = suite.rescore(store, run_id)
    assert {t["test"]: t["score"] for t in result["tests"]}["bfcl.irrelevance.text"] == 0.0
    assert all(p["explanation"] == "a stricter rule" for p in store.predictions(run_id)
               if p["test"] == "bfcl.irrelevance.text")
    assert result["logs"]  # the rest of the result kept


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
