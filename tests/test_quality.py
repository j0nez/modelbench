"""Seam 4: a queued quality run against the fake server, end to end, and rescore without a server."""

import json
from pathlib import Path

import pytest
from conftest import FAKE, FakeProbe

from modelbench import config, worker
from modelbench.quality import datasets, scoring, suite
from modelbench.runs import RunError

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


def test_the_code_suite_needs_no_raised_context():
    # ticket 14: a fixed-set suite's prompts are short, so the run keeps its profile's or model's ctx
    assert suite.needs_ctx({"tests": ["humaneval.plus", "mbpp.plus"]}) is None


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
    run_id = worker.enqueue(store, "recall", "fake", "9b", ctx=4096)  # given: kept, not raised to the suite's need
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


def _row(test, value, sample_id, error=None, length=None, depth=None, tokens=0):
    target = {"kind": "contains", "answers": ["1"], **({"length": length, "depth": depth} if length else {})}
    return {"test": test, "sample_id": sample_id, "epoch": 1, "target": target, "value": value,
            "passed": value >= 1, "error": error, "prediction": {"answer": "1", "error": error,
                                                                "finish_reason": "stop"},
            "metrics": {}, "input_tokens": tokens, "output_tokens": 2 if tokens else 0, "time_s": 1.0}


STOP = "Stopped('cancelled by the owner')"


def test_samples_a_stop_kept_from_running_count_nowhere():
    rows = [_row("ruler.niah_single_2", 1.0, "4096@0#0", length=4096, depth=0.0, tokens=4090),
            _row("ruler.niah_single_2", 0.0, "12288@0#0", STOP, length=12288, depth=0.0),
            _row("helmet.json_kv", 0.0, "4096@0#0", STOP, length=4096, depth=0.0)]
    result = suite.summarize(rows)
    assert (result["score"], result["n"], result["not_run"]) == (1.0, 1, 2)
    niah, helmet = result["tests"]
    assert (niah["n"], niah["not_run"], niah["errors"]) == (1, 1, 0)
    assert niah["by_length"] == [{"length": 4096, "n": 1, "score": 1.0, "prompt_tokens": 4090}]
    assert (helmet["n"], helmet["not_run"], helmet["score"]) == (0, 1, None)
    assert result["depth_grid"] == [{"length": 4096, "depth": 0.0, "n": 1, "score": 1.0}]
    # Compare pairs only samples that ran on both sides
    other = [_row("ruler.niah_single_2", 0.0, "4096@0#0", length=4096, depth=0.0, tokens=4090),
             _row("ruler.niah_single_2", 1.0, "12288@0#0", length=12288, depth=0.0, tokens=12000)]
    from modelbench.compare import quality_deltas
    assert {d["pairs"] for d in quality_deltas(rows, other)} == {1}


def test_thinking_off_is_asked_for_in_every_request():
    args = suite.generate_args({"thinking": "off", "sampler": {"repeat_penalty": 1.0}})
    assert args["extra_body"] == {"repeat_penalty": 1.0, "chat_template_kwargs": {"enable_thinking": False}}
    assert "extra_body" not in suite.generate_args({"thinking": "on", "sampler": {}})
    with pytest.raises(ValueError, match="thinking"):
        suite.check_config({"tests": ["bfcl.simple"], "thinking": "maybe"})


def test_instruction_samples_are_spread_over_the_set():
    samples = datasets.load("ifbench.ood")
    picked = datasets.pick("ifbench.ood", samples, 10)
    assert [s["id"] for s in picked] == [samples[i * 30]["id"] for i in range(10)]
    first = {i for s in samples[:10] for i in s["target"]["instruction_id_list"]}
    assert len({i for s in picked for i in s["target"]["instruction_id_list"]}) > len(first)
    assert datasets.pick("bfcl.simple", list(range(30)), 5) == [0, 1, 2, 3, 4]  # tool use: the first ones
    assert datasets.pick("ifeval.classic", samples[:3], 10) == samples[:3]


def test_a_limit_on_a_suite_of_recall_tests_only_is_refused(store, free_port):
    store.add_model("9b", "D:/models/x/Qwen3.5-9B-Q4_K_M.gguf", ctx=4096)
    store.add_server("fake", "llamacpp", FAKE, port=free_port)
    store.add_suite("recall", "quality", {"tests": ["ruler.niah_single_1", "helmet.json_kv"]})
    with pytest.raises(RunError, match="per_cell"):
        worker.enqueue(store, "recall", "fake", "9b", limit=5)


def test_a_run_with_thinking_off_that_still_thinks_is_flagged(store, free_port, no_other_servers, capsys):
    store.add_model("9b", "D:/models/x/Qwen3.5-9B-Q4_K_M.gguf", ctx=4096)
    store.add_suite("instructions", "quality", {"tests": ["ifeval.classic"], "limit": 2, "thinking": "off"})
    store.add_server("fake", "llamacpp", FAKE, port=free_port,
                     flags=["--mode", "llamacpp", "--load-seconds", "0.1", "--reasoning", "1"])
    run_id = worker.enqueue(store, "instructions", "fake", "9b")
    worker.drain(store, probe=FakeProbe())
    run = store.run(run_id)
    assert run["status"] == "done", run["error"]
    assert "thinking-not-off" in run["flags"]
    from modelbench.cli import main
    main(["result", str(run_id)])
    assert "thinking off; score" in capsys.readouterr().out


def test_a_cut_reply_fails_the_strict_instruction_score_too():
    target = {"kind": "ifeval", "prompt": "No commas.", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]}
    rows = [{**_row("ifeval.classic", 0.0, str(i)), "target": target, "metrics": scoring.score(target, p)["metrics"]}
            for i, p in enumerate([{"answer": "", "reasoning": "hmm", "finish_reason": "max_tokens"},
                                   {"answer": "Cats purr.", "finish_reason": "stop"}])]
    assert suite.summarize(rows)["tests"][0]["strict"] == 0.5


def manifest_of(run_id):
    return json.loads((config.run_dir(run_id) / "run.json").read_text(encoding="utf-8"))


def test_a_quality_run_leaves_a_manifest_that_finds_its_inspect_logs(quality_run):
    store, run_id = quality_run
    m = manifest_of(run_id)
    assert (m["run"]["status"], m["suite"]["name"], m["suite"]["kind"]) == ("done", "quality", "quality")
    assert (m["model"]["name"], m["server"]["name"]) == ("9b", "fake")
    assert len(m["logs"]["inspect"]) == 3 and all(Path(p).is_file() for p in m["logs"]["inspect"])
    assert all(f"run-{run_id}" in p for p in m["logs"]["inspect"])
    assert m["result"]["tests"][0]["test"] == "bfcl.simple" and m["machine"]["label"] == "16 GB 2x8 @2133"


def test_rescoring_rewrites_the_manifest_result(quality_run, monkeypatch):
    store, run_id = quality_run
    monkeypatch.setitem(scoring.CHECKS, "no_call", lambda target, output: (0.0, False, "a stricter rule"))
    result = suite.rescore(store, run_id)
    assert manifest_of(run_id)["result"] == json.loads(json.dumps(result))


def test_a_failed_quality_run_ends_its_manifest(store, free_port, no_other_servers):
    store.add_model("9b", "D:/models/x/Qwen3.5-9B-Q4_K_M.gguf", ctx=4096)
    store.add_suite("quality", "quality", {"tests": TESTS, "limit": 2, "max_steps": 3,
                                           "sampler": {"temperature": 0.0, "seed": 7, "repeat_penalty": 1.0}})
    store.add_server("dying", "llamacpp", FAKE, port=free_port, flags=["--mode", "llamacpp", "--die-while-loading"])
    run_id = worker.enqueue(store, "quality", "dying", "9b")
    worker.drain(store, probe=FakeProbe())
    m = manifest_of(run_id)
    assert (m["run"]["status"], m["run"]["end_reason"]) == ("failed", "failed") and m["run"]["error"]
    assert m["logs"]["inspect"] == [] and m["times"]["ended"]
