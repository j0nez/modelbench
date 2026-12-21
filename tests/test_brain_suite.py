"""Ticket 43: the brain's eval suites as a modelbench suite. A queued run starts the fake llama-server, runs a stub of
the brain's runner (`tests/stub_brain/evals/run.py`, copied into a temp brain folder: never the real brain) against
it, and stores each case as a scored prediction."""

import csv
import hashlib
import json
import shutil
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import psutil
import pytest
from conftest import FAKE, TESTS, FakeProbe

from modelbench import bundle, cli, compare, config, experiments, proxy, worker
from modelbench.quality import brain_evals
from modelbench.runs import RunError
from modelbench.store import Store

SUITES = ["retrieval", "tools", "model-retrieval", "dump"]


@pytest.fixture
def brain_dir(tmp_path, local_toml):
    """A copy of the stub brain in a temp folder, named as the brain_dir and brain_python settings."""
    folder = tmp_path / "brain"
    shutil.copytree(TESTS / "stub_brain", folder, ignore=shutil.ignore_patterns("__pycache__"))
    local_toml({"machine": {"brain_dir": str(folder), "brain_python": sys.executable}})
    return folder


@pytest.fixture
def lab(store, brain_dir, free_port, no_other_servers):
    store.add_model("9b", "D:/models/x/Qwen3.5-9B-Q4_K_M.gguf", ctx=4096)
    store.add_server("fake", "llamacpp", FAKE, port=free_port, flags=["--mode", "llamacpp", "--load-seconds", "0.1"])
    store.add_suite("brain", "brain", {"brain_suites": SUITES, "thinking": "off"})
    return store


def run_brain(store, probe=None, **overrides):
    run_id = worker.enqueue(store, "brain", "fake", "9b", **overrides)
    worker.drain(store, probe=probe or FakeProbe())
    return store.run(run_id)


def stub_call(run_id):
    return json.loads((config.run_dir(run_id) / "brain-evals" / "stub-call.txt").read_text(encoding="utf-8"))


def flag(argv, name):
    return [argv[i + 1] for i, a in enumerate(argv) if a == name]


def test_a_brain_run_stores_each_case_as_a_scored_prediction(lab):
    run = run_brain(lab)
    assert run["status"] == "done", run["error"]
    preds = lab.predictions(run["id"])
    assert [p["test"] for p in preds] == [f"brain.{s}" for s in SUITES for _ in range(4)]
    assert [p["value"] for p in preds] == [1.0, 1.0, 1.0, 0.0] * 4
    assert [p["sample_id"] for p in preds[:2]] == ["r-01", "r-02"] and preds[-1]["sample_id"] == "d-1/d-04"
    assert preds[-1]["prediction"]["miss"] == "missed" and preds[-1]["explanation"] == "missed"
    result = run["result"]
    assert {t["test"]: (t["score"], t["n"]) for t in result["tests"]} == {f"brain.{s}": (0.75, 4) for s in SUITES}
    assert result["score"] == 0.75  # the brain's total: 12 of 16
    stored = config.run_dir(run["id"]) / result["brain"]["results_file"]
    assert json.loads(stored.read_text(encoding="utf-8"))["total"]["passed"] == 12  # the brain's file, kept
    assert "words only" in result["brain"]["embedder"]
    brain = run["provenance"]["brain"]
    assert (brain["commit"], brain["prompts_commit"], brain["dirty"]) == ("c0ffee", "bead00", False)
    assert brain["suites"] == SUITES and result["memory"]


def test_the_runner_gets_the_runs_server_suites_sampler_and_no_real_brain_home(lab, tmp_path, monkeypatch):
    monkeypatch.setenv("BRAIN_HOME", str(tmp_path / "owners-real-brain"))  # the owner's, in this shell: never passed
    run = run_brain(lab, profile_sampler={"temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 7},
                    thinking="on")
    assert run["status"] == "done", run["error"]
    call, folder = stub_call(run["id"]), config.run_dir(run["id"])
    argv = call["argv"]
    endpoint = urlsplit(flag(argv, "--endpoint")[0])
    assert endpoint.hostname == "127.0.0.1" and endpoint.port not in (8080, 8081)
    # the endpoint is the run's request proxy, in front of the server the run started on its own port
    assert run["provenance"]["launch"]["port"] == lab.server("fake")["port"]
    sent = [r for r in proxy.read_log(proxy.log_path(run["id"])) if r["path"] == "/v1/chat/completions"]
    assert sent and sent[0]["status"] == 200
    assert flag(argv, "--suite") == SUITES
    assert (flag(argv, "--temperature"), flag(argv, "--top-p"), flag(argv, "--top-k")) == (["0.6"], ["0.95"], ["20"])
    assert "--think" in argv and flag(argv, "--quant") == ["Q4_K_M"]
    assert Path(flag(argv, "--out")[0]) == folder / "brain-evals"
    assert Path(call["brain_home"]) == folder / "brain-home"
    assert (call["bytecode"], call["git_locks"]) == ("1", "0")
    assert Path(call["cwd"]) == Path(config.machine("brain_dir"))
    assert run["result"]["brain"]["sampler_not_sent"] == ["seed"]  # the runner has no flag for it


def snapshot(folder):
    return {p.relative_to(folder).as_posix(): (p.is_dir(), p.stat().st_mtime_ns,
                                              p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest())
            for p in sorted(folder.rglob("*"))}


def test_a_run_leaves_the_brain_folder_unchanged(lab, brain_dir):
    before = snapshot(brain_dir)
    assert run_brain(lab)["status"] == "done"
    assert snapshot(brain_dir) == before
    assert not list(brain_dir.rglob("__pycache__"))


def test_servers_the_brain_cant_use_are_refused_at_queue_time(lab, free_port):
    lab.add_server("poly", "polystrata", "D:/poly", port=free_port)
    lab.add_server("moe", "bmoe-server", FAKE, port=free_port)
    lab.add_server("studio", "lmstudio", "lms", port=1234)
    with pytest.raises(RunError, match=r"polystrata.*/tokenize"):
        worker.enqueue(lab, "brain", "poly", "9b")
    for server in ("moe", "studio"):
        with pytest.raises(RunError, match="nobody has checked"):
            worker.enqueue(lab, "brain", server, "9b")
    lab.add_server("strata", "prostrata", "D:/ps/unbiased-strata.exe", port=free_port)
    assert lab.run(worker.enqueue(lab, "brain", "strata", "9b"))["status"] == "queued"  # a llama-server front end
    lab.add_server("on-8080", "llamacpp", FAKE, port=8080)
    with pytest.raises(RunError, match="8080 is taken by the brain's llama-server"):
        worker.enqueue(lab, "brain", "on-8080", "9b")
    with pytest.raises(RunError, match="no brain suite 'chat'"):
        worker.enqueue(lab, "brain", "fake", "9b", brain_suites=["tools", "chat"])


@pytest.mark.parametrize(("machine", "refusal"), [
    ({"brain_dir": ""}, "brain_dir is empty"),
    ({"brain_python": ""}, "brain_python is empty"),
    ({"brain_python": "no-such-python-here"}, "no-such-python-here"),
    ({"brain_dir": "{tmp}/not-a-brain"}, "evals/run.py"),
    ({"private_dirs": ["{brain}"]}, "private"),
])
def test_a_brain_suite_without_its_folder_or_interpreter_is_refused(lab, brain_dir, local_toml, tmp_path, machine,
                                                                    refusal):
    (tmp_path / "not-a-brain").mkdir()
    values = {"brain_dir": str(brain_dir), "brain_python": sys.executable}
    for key, value in machine.items():
        values[key] = json.loads(json.dumps(value).replace("{tmp}", tmp_path.as_posix())
                                 .replace("{brain}", brain_dir.as_posix()))
    local_toml({"machine": values})
    with pytest.raises(RunError, match=refusal):
        worker.enqueue(lab, "brain", "fake", "9b")


@pytest.mark.parametrize(("mode", "error"), [("fail", "exited with code 1"), ("no-file", "no results file")])
def test_a_runner_that_fails_fails_the_run_with_its_output_kept(lab, monkeypatch, mode, error):
    monkeypatch.setenv("STUB_BRAIN_MODE", mode)
    run = run_brain(lab)
    assert run["status"] == "failed" and error in run["error"]
    said = [line["text"] for line in lab.lines(run["id"]) if line["source"] == brain_evals.SOURCE]
    assert "retrieval ..." in said  # the runner's output, in the run's log
    if mode == "fail":
        assert "could not be built" in run["error"]  # its last lines in the error too
    assert lab.predictions(run["id"]) == []


def _started(run_id):
    return (config.run_dir(run_id) / "brain-evals" / "stub-call.txt").is_file()


def _gone(pid):
    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


def test_a_cancel_stops_the_runner(lab, monkeypatch):
    monkeypatch.setenv("STUB_BRAIN_MODE", "hang")
    run_id = worker.enqueue(lab, "brain", "fake", "9b")

    def drain():
        with Store(lab.path) as s:
            worker.drain(s, probe=FakeProbe())

    thread = threading.Thread(target=drain)
    thread.start()
    deadline = time.monotonic() + 60
    while not _started(run_id) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert _started(run_id)
    worker.cancel(lab, run_id)
    thread.join(60)
    run = lab.run(run_id)
    assert run["status"] == "cancelled" and _gone(stub_call(run_id)["pid"])


def test_the_memory_guard_stops_the_runner(lab, monkeypatch):
    monkeypatch.setenv("STUB_BRAIN_MODE", "hang")
    run_id = worker.enqueue(lab, "brain", "fake", "9b")
    # RAM is fine until the runner has started, then over the limit
    worker.drain(lab, probe=FakeProbe(ram=lambda n, pid: 95.0 if _started(run_id) else 50.0))
    run = lab.run(run_id)
    assert run["status"] == "aborted-memory" and "RAM at 95.0 %" in run["error"]
    assert _gone(stub_call(run_id)["pid"])


def test_two_brain_runs_compare_per_brain_suite_and_in_total(lab, monkeypatch):
    first = run_brain(lab)
    monkeypatch.setenv("STUB_BRAIN_MODE", "low")
    second = run_brain(lab)
    result = compare.compare(lab, first["id"], [second["id"]])
    other = result["others"][0]
    scores = {d["test"]: (d["base"], d["other"]) for d in other["quality"] if d["metric"] == "score"}
    assert scores == {f"brain.{s}": (0.75, 0.25) for s in SUITES}
    [overall] = [d for d in other["quality_overall"] if d["metric"] == "score"]
    assert (overall["test"], overall["pairs"], overall["base"], overall["other"]) == ("all tests", 16, 0.75, 0.25)
    charted = [set(q["tests"]) for q in result["charts"]["quality"]]
    assert charted == [{f"brain.{s}" for s in SUITES}] * 2
    folder = bundle.bundle_runs(lab, [first["id"], second["id"]], "brain-pair")  # the analysis bundle sees them too
    with open(folder / "predictions.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 32 and {r["test"] for r in rows} == {f"brain.{s}" for s in SUITES}
    assert (folder / "runs" / str(first["id"]) / "brain-evals" / "2026-12-21T120000-stub.json").is_file()


def test_the_brains_gate_repeats_run_as_an_experiment_and_a_greedy_arm_is_refused(lab):
    lab.set_setting("default_sampler", {"temperature": 0.0, "seed": 1234})
    lab.add_profile("greedy", "fake", "9b", ctx=4096)
    lab.add_profile("sampled", "fake", "9b", ctx=4096, sampler={"temperature": 0.6})
    spec = {"question": "Does the 9B hold its tools score at temperature 0.6?", "suites": ["brain"], "repeats": 3,
            "seed": 40}
    with pytest.raises(RunError, match=r"greedy.*3 repeats of brain suite"):
        experiments.create(lab, experiments.parse({**spec, "arms": [{"label": "a", "profile": "greedy"}]}))
    ids = experiments.queue(lab, experiments.create(lab, experiments.parse(
        {**spec, "arms": [{"label": "a", "profile": "sampled"}]})))
    worker.drain(lab, probe=FakeProbe())
    assert [lab.run(i)["status"] for i in ids] == ["done"] * 3
    assert all(flag(stub_call(i)["argv"], "--temperature") == ["0.6"] for i in ids)


def test_the_built_in_brain_suite_is_valid():
    suite = config.load_defaults()["suites"]["brain"]
    assert suite["kind"] == "brain"
    cfg = {k: v for k, v in suite.items() if k not in ("kind", "notes", "measures")}
    assert brain_evals.check_config(cfg)["brain_suites"] == ["retrieval", "tools", "model-retrieval"]
    with pytest.raises(ValueError, match="thinking"):
        brain_evals.check_config({**cfg, "thinking": "maybe"})


def test_the_cli_runs_a_brain_suite_with_its_own_suites_and_wont_rescore_it(lab, capsys):
    cli.main(["run", "brain", "--model", "9b", "--server", "fake", "--brain-suites", "tools,dump"])
    shown = capsys.readouterr().out
    [run] = lab.runs(1)
    assert run["status"] == "done", run["error"]
    assert flag(stub_call(run["id"])["argv"], "--suite") == ["tools", "dump"]
    assert "brain.tools" in shown and "brain.dump" in shown and "commit c0ffee" in shown
    with pytest.raises(SystemExit, match="brain's own runner scored"):
        cli.main(["rescore", str(run["id"])])
