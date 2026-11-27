"""Sessions and loops in a trial (benchmarking ticket 28): the workflow editor's data, a loop of omp TUI sessions run
one after the other on the fake server with a stub omp that plays the TUI as ticket 40 found it (it never exits by
itself; the harness ends it with `/exit`), the pause between sessions, the stop conditions, and the library's loop
workflows. Never a real model; the real omp only in the proof at the end, when MODELBENCH_OMP is set."""

import csv
import json
import os
import re
import sys
import threading
import time
import tomllib
from pathlib import Path

import pytest
from conftest import FAKE, FIXTURES, TESTS, FakeProbe
from nicegui.testing import user_simulation

from modelbench import config, proxy, trial_loop, trial_session, trial_terminal, trials, ui, worker, workflows
from modelbench.store import Store
from modelbench.ui import trial_view

STUB_OMP = TESTS / "stub_omp.py"
BRIEF = "threejs-voxel"  # its workspace has no docs/: the stub's plan session makes them


@pytest.fixture
def served(store, free_port, no_other_servers, monkeypatch):
    """A fake llama-server, a model and a profile on them, the stub omp as the trials' omp, and the end rule's waits
    cut down so a session ends in a second."""
    store.add_model("9b", "D:/models/x/Qwen3.5-9B-Q4_K_M.gguf", ctx=8192)
    store.add_server("fake-llama", "llamacpp", FAKE, port=free_port,
                     flags=["--mode", "llamacpp", "--load-seconds", "0.1"])
    store.add_profile("fake-9b", "fake-llama", "9b", ctx=4096)
    store.set_setting("omp_exe", str(STUB_OMP))
    monkeypatch.setattr(trial_session, "SETTLE", 0.5)
    monkeypatch.setattr(trial_session, "HUNG", 20.0)
    monkeypatch.setattr(trial_session, "EXIT_WAIT", 3.0)
    monkeypatch.setattr(trial_session, "POLL", 0.1)
    monkeypatch.setenv("STUB_TUI_TASKS", "T01,T02,T03")
    yield store
    for term in list(trial_terminal._terminals.values()):
        if term.alive:
            term.stop()
    trial_terminal._terminals.clear()  # run ids start at 1 in every test: no terminal of ours outlives it
    trial_loop._controls.clear()


@pytest.fixture
def anyio_backend():
    return "asyncio"


def loop_workflow(name="t-loop", until=None, limit=0, body_extra=None, first=True, **loop):
    """A loop workflow like deep-game's, saved in the home: plan session, then a work session per open task."""
    step = {"name": "build", "kind": "loop", "task_file": "docs/TASKS.md",
            "until": until or [{"kind": "no-open"}, {"kind": "sessions", "n": 20}],  # a loop must be bounded
            "body": [{"name": "work", "kind": "session", "tools": ["read", "bash"],
                      "prompt": "WORK SESSION. Your task is {task} from docs/TASKS.md.", **(body_extra or {})}]}
    if first:
        step.update(first_name="plan", first_prompt="This is the PLAN SESSION. Follow Plan in @PROMPT.md")
    step.update(loop)
    return workflows.save({"name": name, "description": "test", "time_limit_s": limit, "tools": [], "steps": [step]})


def queue(store, workflow="t-loop", **kw):
    return trials.enqueue(store, BRIEF, "fake-9b", workflow=workflow, ticked=[], **kw)


def status_of(store, run_id):
    with Store(store.path) as other:  # a thread of its own needs its own connection
        return other.run(run_id)["status"]


def run(store, run_id):
    assert worker.drain(store, probe=FakeProbe())[0] == [run_id]
    return store.run(run_id)


def record(run_id):
    return trial_loop.read(config.trial_dir(run_id))


def entry_of(run_id, session):
    """The `session` entry the stub wrote for a session: its command line and the environment it was given."""
    path = config.trial_dir(run_id) / "sessions" / session["session_file"]
    return json.loads(path.read_text(encoding="utf-8").splitlines()[0])


def first_entry(run_id, session):
    return entry_of(run_id, session)["argv"]


def message_of(argv):
    return argv[-1]


# the editor's data

def test_a_workflow_made_in_the_editor_round_trips_to_its_data_file(served):
    made = loop_workflow("round-trip", until=[{"kind": "sessions", "n": 6}, {"kind": "no-open"},
                                              {"kind": "no-commit", "n": 2}, {"kind": "gate"}],
                         body_extra={"max_turns": 30, "stop": "turn"}, limit=3600)
    path = workflows.folder("round-trip") / workflows.FILE
    on_disk = tomllib.loads(path.read_text(encoding="utf-8"))
    assert on_disk["version"] == 1 and made["version"] == 1
    step = on_disk["steps"][0]
    assert step["kind"] == "loop" and step["first_name"] == "plan" and step["task_file"] == "docs/TASKS.md"
    assert [c["kind"] for c in step["until"]] == ["sessions", "no-open", "no-commit", "gate"]
    assert step["body"][0]["tools"] == ["read", "bash"] and step["body"][0]["max_turns"] == 30
    assert workflows.load("round-trip") == made  # what the editor wrote is what a trial reads
    again = workflows.save({**made})  # saved again: a new version, the same steps
    assert again["version"] == 2 and again["steps"] == made["steps"]


@pytest.mark.parametrize("change, message", [
    ({"until": []}, "stop condition"),
    ({"until": [{"kind": "tired"}]}, "not one of"),
    ({"until": [{"kind": "sessions", "n": 0}]}, "whole number"),
    ({"until": [{"kind": "no-commit"}]}, "whole number"),
    ({"body": []}, "one session or more"),
    ({"task_file": ""}, "task_file"),
    ({"task_file": "../x.md"}, "outside"),
    ({"task_file": "C:/x.md"}, "outside"),
    ({"first_name": "work"}, "one of the body's"),
])
def test_a_loop_without_a_way_to_stop_or_with_a_bad_field_is_refused(served, change, message):
    step = loop_workflow("ok")["steps"][0]
    with pytest.raises(ValueError, match=message):
        workflows.save({"name": "bad", "steps": [{**step, **change}]})
    assert "bad" not in workflows.names()


def test_a_session_needs_its_prompt_and_sane_tools_and_budget(served):
    base = {"name": "s", "kind": "session", "prompt": "go"}
    workflows.validate({"name": "w", "steps": [base]})
    for bad, message in (({"prompt": " "}, "prompt"), ({"stop": "never"}, "stop"), ({"tools": ["a b"]}, "tool"),
                         ({"max_turns": -1}, "max_turns"), ({"max_turns": 1.5}, "max_turns")):
        with pytest.raises(ValueError, match=message):
            workflows.validate({"name": "w", "steps": [{**base, **bad}]})


def test_open_tasks_and_prompt_placeholders():
    text = "# Tasks\n\nThe format is `- [ ] T01 x`\n- [x] T01 done\n- [ ] T02 next\n  - [ ] T03 later\n- [!] T04\n"
    assert workflows.open_tasks(text) == ["T02", "T03"]
    assert workflows.render("Your task is {task}, session {n}", "T07", 3) == "Your task is T07, session 3"


def test_the_library_ships_the_deep_game_loop_and_the_workflow_loop(served):
    names = workflows.names()
    assert "deep-game-loop" in names and "workflow-loop" in names
    deep = workflows.load("deep-game-loop")["steps"][0]
    assert deep["kind"] == "loop" and deep["task_file"] == "docs/TASKS.md"
    assert 'Follow "Plan session"' in deep["first_prompt"] and "{task}" in deep["body"][0]["prompt"]
    assert deep["until"] == [{"kind": "sessions", "n": 40}, {"kind": "no-open"}, {"kind": "no-commit", "n": 2}]
    assert deep["body"][0]["tools"] == ["read", "write", "edit", "bash"]  # loop.ps1's --tools


# a loop of sessions on the fake server

def test_a_loop_runs_a_session_per_open_task_each_in_its_own_terminal_ended_by_the_harness(served):
    store = served
    loop_workflow()
    run_id = queue(store)
    seen = []

    def watch():
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline and status_of(store, run_id) in ("queued", "running"):
            term = trial_terminal.get(str(run_id))
            if term is not None and term not in seen:
                seen.append(term)
            time.sleep(0.02)

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    result = run(store, run_id)
    watcher.join(10)
    assert result["status"] == "done", result["error"]
    loop = record(run_id)
    sessions = loop["sessions"]
    assert [(s["n"], s["step"], s["task"]) for s in sessions] == [
        (1, "plan", None), (2, "work", "T01"), (3, "work", "T02"), (4, "work", "T03")]
    assert loop["stopped_by"] == "no-open" and loop["state"] == "ended" and result["result"]["loop"][
        "stopped_by"] == "no-open"
    assert len(seen) == 4  # the page follows one terminal after the other
    assert all(not t.alive for t in seen)
    # every session was ended by the harness through /exit: a clean exit, never an intervention
    assert all(s["end"] == "stop" and s["clean"] and s["exit_code"] == 0 for s in sessions)
    assert result["result"]["intervened"] == 0
    # the first-round prompt, then the next open task id, each reached its session; the brief's system prompt and
    # the step's tools too; no --goal
    messages = [message_of(first_entry(run_id, s)) for s in sessions]
    assert messages[0].startswith("This is the PLAN SESSION")
    assert messages[1:] == [f"WORK SESSION. Your task is {t} from docs/TASKS.md." for t in ("T01", "T02", "T03")]
    argv = first_entry(run_id, sessions[1])
    assert "--goal" not in argv and argv[argv.index("--tools") + 1] == "read,bash" and "--session-dir" in argv
    # every session has its own screen log, replayable after it ended
    for s in sessions:
        log = config.trial_dir(run_id) / s["log"]
        assert log.is_file() and "stub omp: at the prompt" in log.read_text(encoding="utf-8", errors="replace")
    assert len({s["log"] for s in sessions}) == 4
    # the harness committed the leftovers, as loop.ps1 does, and the list says a commit was made
    assert all(s["commit"] for s in sessions) and not any(s["own_commit"] for s in sessions)
    tasks = (config.trial_dir(run_id) / "workspace" / "docs" / "TASKS.md").read_text(encoding="utf-8")
    assert "- [ ]" not in tasks and tasks.count("- [x]") == 3
    log = trial_loop_git(run_id, "log", "--format=%s")
    assert "harness: leftovers after work-T03" in log and "harness: leftovers after plan" in log
    assert len(proxy.read_log(config.trial_dir(run_id) / proxy.FILE)) == 4


def trial_loop_git(run_id, *args):
    import subprocess
    return subprocess.run(["git", *args], cwd=config.trial_dir(run_id) / "workspace", capture_output=True, text=True,
                          check=True).stdout


def test_a_session_that_commits_itself_is_marked_and_the_harness_adds_nothing(served, monkeypatch):
    store = served
    monkeypatch.setenv("STUB_TUI_COMMIT", "1")
    monkeypatch.setenv("STUB_TUI_TASKS", "T01")
    loop_workflow()
    run_id = queue(store)
    assert run(store, run_id)["status"] == "done"
    sessions = record(run_id)["sessions"]
    assert [(s["commit"], s["own_commit"]) for s in sessions] == [(True, True), (True, True)]
    assert "harness: leftovers" not in trial_loop_git(run_id, "log", "--stat", "--format=%s")


# the stop conditions

def test_n_sessions_stops_the_loop_and_is_recorded(served):
    store = served
    loop_workflow(until=[{"kind": "sessions", "n": 2}, {"kind": "no-open"}])
    run_id = queue(store)
    result = run(store, run_id)
    assert result["status"] == "done"
    assert [s["step"] for s in record(run_id)["sessions"]] == ["plan", "work"]  # the plan counts as a session
    assert record(run_id)["stopped_by"] == "sessions" and result["result"]["loop"]["stopped_by"] == "sessions"


def test_sessions_in_a_row_without_a_commit_stop_the_loop(served, monkeypatch):
    store = served
    monkeypatch.setenv("STUB_TUI_IDLE", "T02,T03")  # these sessions change nothing at all
    loop_workflow(until=[{"kind": "no-commit", "n": 2}, {"kind": "no-open"}])
    run_id = queue(store)
    result = run(store, run_id)
    sessions = record(run_id)["sessions"]
    assert [s["commit"] for s in sessions] == [True, True, False, False]
    assert record(run_id)["stopped_by"] == "no-commit" and result["status"] == "done"


def test_the_gate_passing_stops_the_loop(served, monkeypatch):
    store = served
    verdicts = iter([{"ok": False, "checks": []}, {"ok": True, "checks": []}])
    monkeypatch.setattr(trials, "run_gate", lambda folder: next(verdicts, {"ok": True, "checks": []}))
    loop_workflow(until=[{"kind": "gate"}, {"kind": "sessions", "n": 9}])
    run_id = queue(store)
    result = run(store, run_id)
    assert result["status"] == "done"
    assert record(run_id)["stopped_by"] == "gate"
    assert [s.get("gate_ok") for s in record(run_id)["sessions"]][:2] == [False, True]
    assert len(record(run_id)["sessions"]) == 2


def test_a_loop_whose_task_file_has_no_open_task_stops_before_a_session_without_a_task(served, monkeypatch):
    store = served
    monkeypatch.setenv("STUB_TUI_TASKS", "")  # the plan session writes no task
    loop_workflow(until=[{"kind": "sessions", "n": 9}])
    run_id = queue(store)
    result = run(store, run_id)
    assert result["status"] == "done"
    assert [s["step"] for s in record(run_id)["sessions"]] == ["plan"]
    assert record(run_id)["stopped_by"] == "no-open"


# pause between sessions, resume, stop

def wait_for(cond, timeout=60.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = cond()
        if value:
            return value
        time.sleep(0.05)
    return None


def test_pause_after_this_session_holds_the_trial_no_session_runs_resume_goes_on_paused_time_is_not_counted(
        served, monkeypatch):
    store = served
    monkeypatch.setenv("STUB_TUI_TASKS", "T01")
    monkeypatch.setenv("STUB_TUI_WORK", "1.5")
    loop_workflow(limit=9)  # the limit counts running time only
    run_id = queue(store)
    waiting = queue(store)  # another trial in the queue: it must wait
    seen = {}

    def hand():
        folder = config.trial_dir(run_id)
        wait_for(lambda: (r := trial_loop.read(folder)) and r["sessions"])  # the plan session started
        ctrl = wait_for(lambda: trial_loop.control(run_id))
        ctrl.pause_after()
        wait_for(lambda: ctrl.paused)
        seen["state"] = record(run_id)["state"]
        seen["sessions"] = len(record(run_id)["sessions"])
        seen["alive"] = trial_terminal.get(str(run_id)).alive
        time.sleep(11)  # longer than the limit: paused time does not count
        seen["still"] = len(record(run_id)["sessions"])
        seen["status"] = status_of(store, run_id)
        seen["waiting"] = status_of(store, waiting)
        ctrl.resume()

    t = threading.Thread(target=hand, daemon=True)
    t.start()
    assert worker.drain(store, probe=FakeProbe())[0][0] == run_id
    t.join(10)
    result = store.run(run_id)
    assert seen["state"] == "paused" and seen["sessions"] == 1 and seen["still"] == 1 and not seen["alive"]
    assert seen["status"] == "running" and seen["waiting"] == "queued"  # the queue holds
    assert result["status"] == "done" and result["result"]["end"] == "done"  # not cut by the limit
    loop = record(run_id)
    assert [s["step"] for s in loop["sessions"]] == ["plan", "work"]  # resume started the next one
    assert loop["paused_s"] >= 10 and result["result"]["loop"]["paused_s"] >= 10
    assert len(loop["pauses"]) == 1 and loop["pauses"][0]["end"]
    assert result["result"]["intervened"] == 0  # pausing is not intervening
    store.update_run(waiting, status="cancelled")


@pytest.mark.parametrize("when", ["after", "now"])
def test_stop_ends_the_trial_after_the_session_or_now_and_the_gate_judges_what_exists(served, monkeypatch, when):
    store = served
    monkeypatch.setenv("STUB_TUI_WORK", "4")
    loop_workflow()
    run_id = queue(store)

    def hand():
        folder = config.trial_dir(run_id)
        wait_for(lambda: (r := trial_loop.read(folder)) and r["sessions"] and trial_loop.control(run_id))
        time.sleep(1)
        trial_loop.control(run_id).stop(when)

    threading.Thread(target=hand, daemon=True).start()
    started = time.monotonic()
    result = run(store, run_id)
    assert result["status"] == "done" and result["result"]["end"] == "stopped"
    assert result["result"]["loop"]["stopped_by"] == "stopped" and "gate" in result["result"]
    sessions = record(run_id)["sessions"]
    assert len(sessions) == 1  # no second session either way
    assert sessions[0]["end"] == ("stop" if when == "after" else "stopped")
    if when == "now":
        assert time.monotonic() - started < 25


def test_stop_while_paused_ends_the_trial(served, monkeypatch):
    store = served
    loop_workflow()
    run_id = queue(store)

    def hand():
        ctrl = wait_for(lambda: trial_loop.control(run_id))
        ctrl.pause_after()
        wait_for(lambda: ctrl.paused)
        ctrl.stop("after")

    threading.Thread(target=hand, daemon=True).start()
    result = run(store, run_id)
    assert result["status"] == "done" and result["result"]["loop"]["stopped_by"] == "stopped"
    assert len(record(run_id)["sessions"]) == 1


def test_cancelling_a_loop_cancels_the_trial_inside_the_session_that_runs(served, monkeypatch):
    store = served
    monkeypatch.setenv("STUB_TUI_WORK", "5")  # every session runs five seconds: the cancel lands inside the second
    loop_workflow()
    run_id = queue(store)

    def hand():
        wait_for(lambda: (r := trial_loop.read(config.trial_dir(run_id))) and len(r["sessions"]) >= 2)
        with Store(store.path) as other:
            worker.cancel(other, run_id)

    threading.Thread(target=hand, daemon=True).start()
    result = run(store, run_id)
    assert result["status"] == "cancelled" and "gate" not in result["result"]
    first, second = record(run_id)["sessions"]  # the first ended on its own; the second was cut off by the cancel
    assert first["end"] == "stop" and second["end"] == "cancelled" and second["commit"] is None
    assert record(run_id)["stopped_by"] == "cancelled"


# how a session ends (ticket 40's rule)

def test_a_goal_session_that_waits_at_its_prompt_after_its_goal_ends_without_the_time_limit(served, monkeypatch):
    """Run 298: omp met its goal and sat at its prompt. The one-session workflow now ends at `goal-completed`."""
    store = served
    monkeypatch.setenv("STUB_OMP_TUI", "1")
    workflows.load("one-session")
    run_id = trials.enqueue(store, BRIEF, "fake-9b", ticked=[])
    started = time.monotonic()
    result = run(store, run_id)
    assert result["status"] == "done" and result["result"]["end"] == "done"
    assert time.monotonic() - started < 60
    (session,) = record(run_id)["sessions"]
    assert session["end"] == "goal-completed" and session["clean"] and session["exit_code"] == 0
    assert (config.trial_dir(run_id) / "terminal.log").is_file()  # a lone session logs where ticket 20 put it
    assert "gate" in result["result"]


def test_a_session_whose_agent_never_prints_is_hung_and_the_trial_ends_with_that_reason(served, monkeypatch):
    store = served
    monkeypatch.setattr(trial_session, "HUNG", 2.0)
    monkeypatch.setenv("STUB_TUI_HANG", "1")  # no end entry, nothing printed after its first request
    loop_workflow()
    run_id = queue(store)
    result = run(store, run_id)
    assert result["status"] == "done" and result["result"]["end"] == "hung"
    (session,) = record(run_id)["sessions"]
    assert session["end"] == "hung" and result["result"]["loop"]["stopped_by"] == "hung"
    assert not trial_terminal.get(str(run_id)).alive


def test_the_turn_budget_ends_a_session_that_uses_it_up_and_the_loop_goes_on(served, monkeypatch):
    store = served
    monkeypatch.setenv("STUB_TUI_TURNS", "8")  # 8 tool turns, 0.3 s apart, then it would stop
    monkeypatch.setenv("STUB_TUI_TASKS", "T01")
    loop_workflow(until=[{"kind": "sessions", "n": 2}], body_extra={"max_turns": 2})
    run_id = queue(store)
    result = run(store, run_id)
    assert result["status"] == "done"
    sessions = record(run_id)["sessions"]
    assert [s["end"] for s in sessions] == ["stop", "turns"]  # the plan has no budget; the work session has
    assert not sessions[1]["clean"]


def test_an_agent_that_ignores_exit_is_killed_after_the_wait(served, monkeypatch):
    store = served
    monkeypatch.setattr(trial_session, "EXIT_WAIT", 1.0)
    monkeypatch.setenv("STUB_TUI_DEAF", "1")
    monkeypatch.setenv("STUB_TUI_TASKS", "T01")
    loop_workflow(until=[{"kind": "sessions", "n": 1}])
    run_id = queue(store)
    result = run(store, run_id)
    assert result["status"] == "done"
    (session,) = record(run_id)["sessions"]
    assert session["end"] == "stop" and session["clean"] is False  # killed: no session_exit entry
    assert not trial_terminal.get(str(run_id)).alive


def test_an_omp_that_crashes_in_a_loop_ends_the_trial_failed(served, monkeypatch):
    store = served
    monkeypatch.setenv("STUB_OMP_EXIT", "3")  # the one-session stub path exits 3 by itself
    workflows.load("one-session")
    run_id = trials.enqueue(store, BRIEF, "fake-9b", ticked=[])
    result = run(store, run_id)
    assert result["status"] == "failed" and result["error"] == "omp exited with code 3"


def test_the_loops_own_exit_is_not_an_intervention_but_a_typed_line_is(tmp_path):
    term = trial_terminal.start("t28", [sys.executable, "-u", str(TESTS / "stub_agent.py")], cwd=tmp_path,
                                folder=tmp_path / "trial", log_dir=tmp_path / "trial" / "loop" / "01-x")
    try:
        term.send("/exit\r", harness=True)
        assert trial_terminal.intervened(term.folder) == []
        term.send("hi\r")
        assert [m["text"] for m in trial_terminal.intervened(term.folder)] == ["hi\r"]
        assert wait_for(lambda: "tick" in term.log_path.read_text(encoding="utf-8", errors="replace"))
        assert term.log_path == tmp_path / "trial" / "loop" / "01-x" / "terminal.log"
    finally:
        term.stop()
        trial_terminal.forget("t28")


def test_the_session_log_reads_the_end_entries_of_ticket_40(tmp_path):
    log = trial_session.SessionLog(tmp_path)
    assert log.read().ended(goal=False) is None  # no file yet
    path = tmp_path / "s.jsonl"

    def put(*entries):
        with open(path, "a", encoding="utf-8") as f:
            for e in entries:
                f.write(json.dumps(e) + "\n")

    def message(role, stop=None):
        return {"type": "message", "message": {"role": role, "stopReason": stop}}

    put({"type": "session"}, message("user"), message("assistant", "toolUse"), message("toolResult"))
    assert log.read().ended(goal=False) is None and log.assistants == 1
    put(message("assistant", "stop"))
    assert log.read().ended(goal=False) == "stop" and log.ended(goal=True) == "stalled"
    put({"type": "custom", "customType": "goal-completed"})
    assert log.read().ended(goal=True) == "goal-completed"
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"type": "custom", "customType": "session_ex')  # a line omp is still writing
    assert log.read().exited is False
    with open(path, "a", encoding="utf-8") as f:
        f.write('it"}\n')
    assert log.read().exited is True


# the library's loops

def recorded_steps():
    """The step list of the recorded workflow-loop run (D:/game-loop-runs, its metrics.csv): plan, then per task the
    work session and its review."""
    with open(FIXTURES / "loops" / "workflow-loop-metrics.csv", encoding="utf-8", newline="") as f:
        rows = [r["session"] for r in csv.DictReader(f)]
    steps = []
    for name in rows:
        if name == "plan":
            steps.append((0, 0, "plan", None))
        elif m := re.fullmatch(r"task(\d+)(\.review)?", name):
            steps.append((int(m.group(1)), 1 if m.group(2) else 0, "review" if m.group(2) else "work",
                          f"T{int(m.group(1)):02d}"))
    return [(step, task) for _, _, step, task in sorted(steps)]


def test_workflow_loop_as_a_workflow_runs_the_step_list_of_its_recorded_run(served, monkeypatch):
    store = served
    expected = recorded_steps()
    assert expected == [("plan", None), ("work", "T01"), ("review", "T01"), ("work", "T02"), ("review", "T02")]
    monkeypatch.setenv("STUB_TUI_TASKS", "T01,T02")
    run_id = trials.enqueue(store, BRIEF, "fake-9b", workflow="workflow-loop", ticked=[])
    result = run(store, run_id)
    assert result["status"] == "done", result["error"]
    assert [(s["step"], s["task"]) for s in record(run_id)["sessions"]] == expected
    assert record(run_id)["stopped_by"] == "no-open"
    review = first_entry(run_id, record(run_id)["sessions"][2])
    assert review[review.index("--tools") + 1] == "read,bash"  # the reviewer is read-only


def test_deep_game_loop_runs_on_the_deep_game_brief(served, monkeypatch):
    store = served
    monkeypatch.setenv("STUB_TUI_TASKS", "T01,T02")
    run_id = trials.enqueue(store, "deep-game", "fake-9b", workflow="deep-game-loop", ticked=[])
    result = run(store, run_id)
    assert result["status"] == "done", result["error"]
    sessions = record(run_id)["sessions"]
    assert [(s["step"], s["task"]) for s in sessions] == [("plan", None), ("work", "T01"), ("work", "T02")]
    plan = first_entry(run_id, sessions[0])
    assert message_of(plan) == 'This is the PLAN SESSION. Follow "Plan session" in @PROMPT.md'
    assert plan[plan.index("--system-prompt") + 1].endswith("SMALL.txt")  # the brief's system prompt, every session
    work = first_entry(run_id, sessions[2])
    assert message_of(work) == ("This is a WORK SESSION. Your task is T02 from docs/TASKS.md and nothing else. "
                                "Follow your system prompt. Background: @PROMPT.md")
    assert work[work.index("--tools") + 1] == "read,write,edit,bash"
    assert all(entry_of(run_id, s)["env"]["PI_EDIT_VARIANT"] == "replace" for s in sessions)  # loop.ps1 sets it


# the pages

@pytest.mark.anyio
async def test_the_trial_page_lists_the_sessions_and_controls_the_loop(served, monkeypatch):
    from modelbench import telemetry
    from modelbench.ui import system
    store = served
    monitor = telemetry.Monitor(probe=lambda: FakeProbe(), every=0.05)
    monkeypatch.setattr(system, "MONITOR", monitor)
    monkeypatch.setenv("STUB_TUI_TASKS", "T01")
    loop_workflow()
    run_id = queue(store)
    try:
        run(store, run_id)
        async with user_simulation(root=ui.root) as user:
            await user.open(f"/trials/{run_id}")
            await user.should_see("Sessions")
            await user.should_see("plan")
            await user.should_see("work-T01")
            await user.should_see("commit")
            await user.should_see("stopped by no-open")
    finally:
        monitor.stop()


@pytest.mark.anyio
async def test_the_editor_makes_a_loop_workflow_that_round_trips_and_queues(served, monkeypatch):
    from modelbench import telemetry
    from modelbench.ui import system
    store = served
    monitor = telemetry.Monitor(probe=lambda: FakeProbe(), every=0.05)
    monkeypatch.setattr(system, "MONITOR", monitor)
    try:
        async with user_simulation(root=ui.root) as user:
            await user.open("/workflows")
            await user.should_see("Workflows")
            user.find(marker="wf-name").elements.pop().value = "ui-loop"
            user.find(marker="wf-description").elements.pop().value = "made in the editor"
            user.find(marker="wf-add-loop").click()
            await user.should_see(marker="wf-step-0-name")
            user.find(marker="wf-step-0-name").elements.pop().value = "build"
            user.find(marker="wf-step-0-task-file").elements.pop().value = "docs/TASKS.md"
            user.find(marker="wf-step-0-first-name").elements.pop().value = "plan"
            user.find(marker="wf-step-0-first-prompt").elements.pop().value = "PLAN SESSION first"
            user.find(marker="wf-step-0-until-sessions").elements.pop().value = 5
            user.find(marker="wf-step-0-until-no-open").elements.pop().value = True
            user.find(marker="wf-step-0-add-session").click()
            await user.should_see(marker="wf-step-0-0-name")
            user.find(marker="wf-step-0-0-name").elements.pop().value = "work"
            user.find(marker="wf-step-0-0-prompt").elements.pop().value = "WORK SESSION. Your task is {task}"
            user.find(marker="wf-step-0-0-tools").elements.pop().value = "read,bash"
            user.find(marker="wf-step-0-0-max-turns").elements.pop().value = 20
            user.find(marker="wf-save").click()
            await user.should_see("saved workflow ui-loop")
        made = workflows.load("ui-loop")
        step = made["steps"][0]
        assert made["description"] == "made in the editor" and step["kind"] == "loop"
        assert step["until"] == [{"kind": "sessions", "n": 5}, {"kind": "no-open"}]
        assert step["first_prompt"] == "PLAN SESSION first" and step["first_name"] == "plan"
        assert step["body"] == [{"name": "work", "kind": "session", "prompt": "WORK SESSION. Your task is {task}",
                                 "tools": ["read", "bash"], "max_turns": 20, "stop": "turn"}]
        # the editor reads it back the way it was written
        async with user_simulation(root=ui.root) as user:
            await user.open("/workflows?name=ui-loop")
            assert user.find(marker="wf-step-0-first-prompt").elements.pop().value == "PLAN SESSION first"
            assert user.find(marker="wf-step-0-0-tools").elements.pop().value == "read,bash"
        monkeypatch.setenv("STUB_TUI_TASKS", "T01")
        run_id = trials.enqueue(store, BRIEF, "fake-9b", workflow="ui-loop", ticked=[])
        assert run(store, run_id)["status"] == "done"
        assert [s["step"] for s in record(run_id)["sessions"]] == ["plan", "work"]
    finally:
        monitor.stop()


OMP = os.environ.get("MODELBENCH_OMP")


@pytest.mark.skipif(not OMP, reason="runs the real omp: set MODELBENCH_OMP to omp.exe")
def test_proof_the_real_omp_in_a_loop_session_ends_with_exit_on_the_fake_server(store, free_port, tmp_path,
                                                                                  no_other_servers, monkeypatch):
    """The real omp's TUI on the fake server (no model): a plain first message, then the end rule (ticket 40)."""
    script = tmp_path / "script.json"
    script.write_text(json.dumps({"LOOP28": [{"content": "All done."}]}), encoding="utf-8")
    store.add_model("9b", "D:/models/x/Qwen3.5-9B-Q4_K_M.gguf", ctx=8192)
    store.add_server("fake-llama", "llamacpp", FAKE, port=free_port,
                     flags=["--mode", "llamacpp", "--load-seconds", "0.1", "--script", str(script), "--ttft-ms", "5",
                            "--itl-ms", "2"])
    store.add_profile("fake-9b", "fake-llama", "9b", ctx=4096)
    store.set_setting("omp_exe", OMP)
    monkeypatch.setattr(trial_session, "SETTLE", 5.0)
    workflows.save({"name": "proof-loop", "description": "p", "time_limit_s": 300, "tools": [], "steps": [{
        "name": "go", "kind": "loop", "until": [{"kind": "sessions", "n": 2}],
        "body": [{"name": "say", "kind": "session", "prompt": "LOOP28: say done and stop", "tools": ["read"]}]}]})
    run_id = trials.enqueue(store, BRIEF, "fake-9b", workflow="proof-loop", ticked=[])
    result = run(store, run_id)
    assert result["status"] == "done", result["error"]
    sessions = record(run_id)["sessions"]
    assert [s["end"] for s in sessions] == ["stop", "stop"] and all(s["clean"] for s in sessions)


@pytest.mark.anyio
async def test_the_trial_page_follows_a_running_loop_and_its_buttons_pause_and_resume_it(served, monkeypatch):
    from modelbench import telemetry
    from modelbench.ui import system
    store = served
    monitor = telemetry.Monitor(probe=lambda: FakeProbe(), every=0.05)
    monkeypatch.setattr(system, "MONITOR", monitor)
    monkeypatch.setenv("STUB_TUI_TASKS", "T01,T02")
    monkeypatch.setenv("STUB_TUI_WORK", "2")
    monkeypatch.setattr(trial_view, "LIVE_EVERY", 0.3)
    loop_workflow()
    run_id = queue(store)

    def drain():
        with Store(store.path) as mine:
            worker.drain(mine, probe=FakeProbe())

    thread = threading.Thread(target=drain, daemon=True)
    thread.start()
    try:
        assert wait_for(lambda: (r := trial_loop.read(config.trial_dir(run_id))) and r["sessions"])
        async with user_simulation(root=ui.root) as user:
            await user.open(f"/trials/{run_id}")
            await user.should_see("#1 plan")
            await user.should_see("process running")  # the terminal of the session that runs
            user.find(marker="trial-pause").click()
            await user.should_see("it pauses after this session")
            await user.should_see("loop paused: no session runs until you resume", retries=100)
            await user.should_see("#1 plan")
            assert "#2" not in "\n".join(str(t) for t in user.find(marker="trial-sessions").elements)
            user.find(marker="trial-resume").click()
            await user.should_see("#3 work-T02", retries=200)  # the page moved on by itself, and the list grew
            await user.should_see("loop stopped by no-open", retries=200)
    finally:
        thread.join(60)
        monitor.stop()
    assert store.run(run_id)["status"] == "done"


# review fixes: the runner on fake terminals (no process), and the rules the review asked for

class FakeTerm:
    """A terminal that is already gone (its omp ended by itself) unless it is told to stay."""

    def __init__(self, folder, alive=False, deaf=False, code=0):
        self.log_path = Path(folder) / "terminal.log"  # never written: the size is unreadable, as before output
        self._alive, self.deaf, self.code, self.stopped, self.sent = alive, deaf, code, 0, []

    @property
    def alive(self):
        return self._alive

    @property
    def exit_code(self):
        return None if self._alive else self.code

    def stop(self):
        self.stopped += 1
        self._alive = self.deaf  # a deaf one does not die

    def wait_exit(self, timeout=5.0):
        return self.exit_code

    def send(self, data, harness=False):
        self.sent.append(data)


class FakeGit:
    def __init__(self):
        self.n, self.commits = 0, []

    def text(self, cwd, *args):
        return f"h{self.n}"

    def commit_all(self, cwd, message):
        self.commits.append(message)
        self.n += 1


def loop_step(**changes):
    step = {"name": "build", "kind": "loop", "task_file": "docs/TASKS.md", "first_name": "plan",
            "first_prompt": "PLAN SESSION", "until": [{"kind": "sessions", "n": 9}, {"kind": "no-open"}],
            "body": [{"name": "work", "kind": "session", "prompt": "Your task is {task}"}]}
    step.update(changes)
    return step


def plans_and_works(ws, prompt):
    """What the stub omp does to the workspace, without a process."""
    if "PLAN" in prompt:
        (ws / "docs").mkdir(exist_ok=True)
        (ws / "docs" / "TASKS.md").write_text("- [ ] T01 a\n- [ ] T02 b\n", encoding="utf-8")
        (ws / "docs" / "DESIGN.md").write_text("design\n", encoding="utf-8")
    elif m := re.search(r"task is (\S+)", prompt):
        tasks = ws / "docs" / "TASKS.md"
        tasks.write_text(tasks.read_text(encoding="utf-8").replace(f"- [ ] {m.group(1)}", f"- [x] {m.group(1)}"),
                         encoding="utf-8")


def fake_runner(tmp_path, steps=None, starter=plans_and_works, term=None, **kw):
    ws, folder = tmp_path / "ws", tmp_path / "trial"
    ws.mkdir(parents=True, exist_ok=True)
    folder.mkdir(parents=True, exist_ok=True)
    git, prompts = FakeGit(), []

    def start(step, prompt, log_dir, goal, first):
        prompts.append(prompt)
        if starter:
            starter(ws, prompt)
        return term(log_dir) if term else FakeTerm(log_dir)

    workflow = {"name": "w", "steps": steps or [loop_step()]}
    runner = trial_loop.Runner(folder, ws, workflow, start, git, poll=0.01, **kw)
    return runner, ws, git, prompts


@pytest.mark.parametrize("task_id", ["../../x", "src/a.py", "T1:", "a*b", "C:\\x", "..", "a b|c", "x" * 200, "?"])
def test_a_task_id_becomes_a_safe_folder_name(task_id):
    name = trial_loop.folder_name(f"work-{task_id}")
    assert re.fullmatch(r"[A-Za-z0-9_-]{1,60}", name), name
    assert trial_loop.folder_name(task_id) and re.fullmatch(r"[A-Za-z0-9_-]{1,60}", trial_loop.folder_name(task_id))


def test_task_ids_from_the_task_file_cannot_leave_or_break_the_session_folders(served, monkeypatch):
    """The ids are what the model wrote in docs/TASKS.md: `../../x`, `src/a.py`, `T1:` and `a*b` stay as they are in
    the record, and the session folders under `loop/` have names that cannot leave the trial or fail on Windows."""
    store = served
    monkeypatch.setenv("STUB_TUI_TASKS", "../../x,src/a.py,T1:,a*b")
    loop_workflow()
    run_id = queue(store)
    result = run(store, run_id)
    assert result["status"] == "done", result["error"]
    folder = config.trial_dir(run_id)
    sessions = record(run_id)["sessions"]
    assert [s["task"] for s in sessions] == [None, "../../x", "src/a.py", "T1:", "a*b"]  # the raw ids stay
    names = sorted(p.name for p in (folder / "loop").iterdir())
    assert len(names) == 5 and all(re.fullmatch(r"\d\d-[A-Za-z0-9_-]+", n) for n in names), names
    assert all((folder / s["log"]).is_file() and (folder / "loop") in (folder / s["log"]).parents for s in sessions)
    assert not (folder / "x").exists() and not (folder.parent / "x").exists()


@pytest.mark.parametrize("until, limit, ok", [
    ([{"kind": "no-open"}], 0, False),
    ([{"kind": "gate"}], 0, False),
    ([{"kind": "no-open"}, {"kind": "gate"}], 0, False),
    ([{"kind": "no-open"}], 3600, True),
    ([{"kind": "gate"}], 60, True),
    ([{"kind": "no-open"}, {"kind": "sessions", "n": 5}], 0, True),
    ([{"kind": "gate"}, {"kind": "no-commit", "n": 2}], 0, True),
])
def test_a_loop_must_be_bounded_by_sessions_or_no_commit_or_a_time_limit(served, until, limit, ok):
    step = {"name": "build", "kind": "loop", "task_file": "docs/TASKS.md", "until": until,
            "body": [{"name": "work", "kind": "session", "prompt": "Your task is {task}"}]}
    workflow = {"name": "bounded", "description": "", "time_limit_s": limit, "tools": [], "steps": [step]}
    if ok:
        assert workflows.save(workflow)["name"] == "bounded"
    else:
        with pytest.raises(ValueError, match="time limit"):
            workflows.save(workflow)


def test_a_workflow_keeps_its_environment_and_the_plan_condition_and_refuses_a_bad_environment(served):
    from modelbench.ui import workflows as editor
    deep = workflows.load("deep-game-loop")
    assert deep["env"] == {"PI_EDIT_VARIANT": "replace"}  # loop.ps1's
    assert deep["steps"][0]["first_while_missing"] == "docs/DESIGN.md"
    again = editor.workflow_of(editor.draft_of(deep))  # the editor does not lose either
    assert again["env"] == deep["env"] and again["steps"][0]["first_while_missing"] == "docs/DESIGN.md"
    for bad in ({"lower": "x"}, {"A B": "x"}, {"A": 1}):
        with pytest.raises(ValueError, match="env"):
            workflows.save({**deep, "name": "bad-env", "env": bad})
    with pytest.raises(ValueError, match="outside"):
        workflows.save({**deep, "name": "bad-plan", "steps": [{**deep["steps"][0], "first_while_missing": "../x"}]})


def test_the_plan_session_runs_only_while_the_design_file_is_missing(tmp_path):
    """loop.ps1: `$plan = -not (Test-Path docs\\DESIGN.md)` before every session."""
    step = loop_step(first_while_missing="docs/DESIGN.md")
    runner, ws, git, prompts = fake_runner(tmp_path / "fresh", [step])
    out = runner.run()
    assert prompts == ["PLAN SESSION", "Your task is T01", "Your task is T02"] and out["end"] == "done"
    assert runner.stopped_by == "no-open"

    again, ws, git, prompts = fake_runner(tmp_path / "planned", [step])
    (ws / "docs").mkdir()  # the workspace was planned before: no plan session
    (ws / "docs" / "DESIGN.md").write_text("design\n", encoding="utf-8")
    (ws / "docs" / "TASKS.md").write_text("- [ ] T07 left\n", encoding="utf-8")
    again.run()
    assert prompts == ["Your task is T07"]

    stuck, ws, git, prompts = fake_runner(tmp_path / "stuck", [loop_step(
        first_while_missing="docs/DESIGN.md", until=[{"kind": "sessions", "n": 3}])], starter=None)
    stuck.run()  # a plan session that writes no design is run again, as loop.ps1 does, until the loop's own bound
    assert prompts == ["PLAN SESSION"] * 3 and stuck.stopped_by == "sessions"


def test_without_the_condition_the_first_prompt_runs_once(tmp_path):
    runner, ws, git, prompts = fake_runner(tmp_path, [loop_step()])
    runner.run()
    assert prompts.count("PLAN SESSION") == 1


def test_loop_json_is_written_even_when_a_page_holds_it_open(tmp_path, monkeypatch):
    monkeypatch.setattr(trial_loop, "SAVE_WAIT", 0.001)
    monkeypatch.setattr(trial_loop, "SAVE_TRIES", 3)
    runner, ws, git, prompts = fake_runner(tmp_path)
    runner.save()
    path = runner.folder / trial_loop.FILE
    with open(path, "rb"):  # a reader: Windows refuses to replace a file that is open
        with pytest.raises(PermissionError):
            os.replace(path, path.with_name("other"))  # (the hold is real)
        runner.state = "paused"
        runner.save()  # does not raise, and the page's next read has it
    assert trial_loop.read(runner.folder)["state"] == "paused"
    assert not (runner.folder / (trial_loop.FILE + ".tmp")).exists()

    def refuse(self, *a, **kw):
        raise OSError("disk full")
    monkeypatch.setattr(trial_loop.Path, "write_text", refuse)
    runner.state = "ended"
    runner.save()  # never fails the trial: the record is a view of it
    monkeypatch.undo()
    assert trial_loop.read(runner.folder)["state"] == "paused"


def test_a_page_reading_loop_json_never_fails_while_the_runner_rewrites_it(tmp_path):
    """The flake of the cancel test: a reader thread died on `PermissionError` when it met the replace of the file."""
    runner, *_ = fake_runner(tmp_path)
    runner.save()
    done = threading.Event()

    def write():
        for i in range(300):
            runner.state = "paused" if i % 2 else "running"
            runner.save()
        done.set()

    writer = threading.Thread(target=write)
    writer.start()
    reads = 0
    while not done.is_set():
        assert trial_loop.read(runner.folder)["state"] in ("running", "paused")
        reads += 1
    writer.join()
    assert reads > 0


def test_a_session_that_ends_the_trial_is_not_committed_or_stopped_here(tmp_path):
    """Cancelled, the time limit or the owner's stop: omp may still write until `trials._end` stops it, so the harness
    reads no git for that session and does not kill its terminal."""
    flag = {"on": False}
    runner, ws, git, prompts = fake_runner(
        tmp_path, starter=lambda ws, prompt: flag.update(on=True),
        term=lambda d: FakeTerm(d, alive=True), cancelled=lambda: flag["on"])
    out = runner.run()
    assert out["status"] == "cancelled" and out["end"] == "cancelled" and runner.stopped_by == "cancelled"
    (session,) = runner.sessions
    assert session["end"] == "cancelled" and session["commit"] is None and session["own_commit"] is None
    assert git.commits == []  # no leftovers commit
    assert runner.term.stopped == 0 and runner.term.alive  # `trials._end` stops it, after the limits looked
    assert trial_loop.read(runner.folder)["sessions"][0]["commit"] is None


def test_the_memory_guard_stopping_the_terminal_is_aborted_not_exited(tmp_path):
    """The guard stops omp's terminal: the session reads as the guard's, whatever the trial's own state says."""
    holder = {}
    runner, ws, git, prompts = fake_runner(tmp_path, term=lambda d: holder.setdefault("t", FakeTerm(d, alive=True)))
    threading.Timer(0.15, lambda: runner.abort()).start()
    out = runner.run()
    assert out["status"] is None and out["end"] == "aborted" and runner.stopped_by == "aborted"
    assert runner.sessions[0]["end"] == "aborted" and holder["t"].stopped == 1


def test_the_previous_terminal_is_gone_before_the_next_session_starts(tmp_path):
    runner, *_ = fake_runner(tmp_path)
    runner.term = FakeTerm(tmp_path, alive=True)
    runner._retire()
    assert runner.term.stopped == 1 and not runner.term.alive
    runner.term = FakeTerm(tmp_path, alive=True, deaf=True)
    with pytest.raises(RuntimeError, match="does not end"):
        runner._retire()


class FakeLog:
    def __init__(self, assistants, last):
        self.assistants, self.last = assistants, last

    def read(self):
        return self

    def ended(self, goal):
        return trial_session.STOP if self.last == ("assistant", "stop") else None


def test_a_session_that_ends_on_its_last_turn_ends_by_its_end_entry_not_by_the_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(trial_session, "SETTLE", 0.0)
    term = FakeTerm(tmp_path, alive=True)
    ended = trial_session.wait_end(term, FakeLog(2, ("assistant", "stop")), max_turns=2, poll=0.01)
    assert ended == "stop"  # `/exit` follows, the polite end
    assert ended in trial_loop.POLITE
    working = trial_session.wait_end(term, FakeLog(2, ("assistant", "toolUse")), max_turns=2, poll=0.01)
    assert working == "turns"  # still working when the budget is used up: cut off


def test_a_request_open_at_the_proxy_is_not_a_hung_session(tmp_path, monkeypatch):
    monkeypatch.setattr(trial_session, "SETTLE", 0.1)
    monkeypatch.setattr(trial_session, "HUNG", 0.3)
    term = FakeTerm(tmp_path, alive=True)
    t0 = time.monotonic()
    assert trial_session.wait_end(term, FakeLog(0, None), poll=0.02) == "hung"
    quiet = time.monotonic() - t0
    t0 = time.monotonic()
    served_until = t0 + 0.9  # a long prefill: the terminal prints nothing, the server is busy
    ended = trial_session.wait_end(term, FakeLog(0, None), poll=0.02, busy=lambda: time.monotonic() < served_until)
    assert ended == "hung" and time.monotonic() - t0 >= 0.9 + 0.3 - 0.05 and quiet < 0.8


def test_a_silent_session_with_a_slow_request_open_is_not_hung_until_the_request_is_answered(served, monkeypatch):
    """F169: 89 s to a first token. The stub is silent while the fake server takes 4 s to answer its request."""
    store = served
    store.set_server_flags("fake-llama", ["--mode", "llamacpp", "--load-seconds", "0.1", "--delay-ms", "4000"])
    monkeypatch.setattr(trial_session, "HUNG", 1.5)
    monkeypatch.setenv("STUB_TUI_HANG", "1")  # no end entry, nothing printed
    loop_workflow()
    run_id = queue(store)
    result = run(store, run_id)
    (session,) = record(run_id)["sessions"]
    assert result["result"]["end"] == "hung" and session["end"] == "hung"
    assert session["seconds"] >= 4.0 + 1.5 - 0.5, session["seconds"]  # not 1.5 s after the start


def test_paused_time_is_not_counted_toward_the_time_limit(tmp_path):
    runner, *_ = fake_runner(tmp_path, limit=3)
    runner.t0 -= 7.0  # seven seconds since the trial started ...
    runner.paused_s = 5.0  # ... five of them paused
    assert runner.active_seconds() < 3 and runner._interrupt() is None
    runner.t0 -= 2.0  # two seconds more of running
    assert runner._interrupt() == "time"


@pytest.mark.parametrize("how", ["stopped", "time"])
def test_a_session_cut_by_the_limit_or_the_owners_stop_leaves_git_alone(tmp_path, how):
    hook = {}
    runner, ws, git, prompts = fake_runner(tmp_path, term=lambda d: FakeTerm(d, alive=True),
                                           starter=lambda ws, prompt: hook["cut"](), limit=2)

    def spent():
        runner.t0 -= 5  # the limit ran out while the session worked

    hook["cut"] = (lambda: runner.control.stop("now")) if how == "stopped" else spent
    out = runner.run()
    assert out["end"] == how and git.commits == [] and runner.sessions[0]["commit"] is None
    assert runner.term.stopped == 0
