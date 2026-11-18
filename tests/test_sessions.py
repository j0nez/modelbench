"""The multi-session suite (agentic ticket 03): its config, the run's numbers from the stored sessions, and scripted
agents over several sessions end to end on the fake server: one that does its tickets, one that claims without the
work, one that loops, one that overflows its context, a regression, the memory guard, the session cap and a rescore
with no server."""

import json
import sqlite3
from contextlib import closing

import pytest
import tiny_project

from modelbench import worker
from modelbench.quality import feature_list, project, sessions, workflow, workspace
from modelbench.runs import RunError

MARKER = "Start of session"  # the first user message of every session holds it
DOC = '"""Arithmetic."""\n'
BROKEN_ADD = "\n\ndef add(a, b):\n    return 0\n"
STEP = {t["id"]: t["steps"][0] for t in tiny_project.TICKETS}


@pytest.fixture
def calc(tmp_path, monkeypatch):
    """The 3-ticket project `calc` as the only project there is."""
    monkeypatch.setenv("MODELBENCH_HOME", str(tmp_path))
    monkeypatch.setattr(project, "ROOT", tmp_path / "projects")
    return tiny_project.write(tmp_path / "projects")


def flip(ticket):
    """The edit that sets one ticket's `passes` to true in the seeded feature_list.json."""
    old = f'"{STEP[ticket]}"\n    ],\n    "passes": false'
    return ["edit_file", {"path": feature_list.NAME, "old": old, "new": old.replace("false", "true")}]


def progress(*entries):
    return ["write_file", {"path": workspace.PROGRESS,
                           "content": workspace.PROGRESS_START + "".join(f"\n## {e}\n" for e in entries)}]


def calls(*items):
    return {"calls": list(items)}


def run(store, tmp_path, free_port, script, ctx=None, probe=None, **config):
    """One sessions run of `script` (a list of sessions, each a list of replies) on the fake server: (run, rows)."""
    from conftest import FAKE, FakeProbe
    path = tmp_path / "script.json"
    path.write_text(json.dumps({MARKER: {"sessions": script}}), encoding="utf-8")
    store.add_model("9b", str(tmp_path / "Fake-9B-Q4_K_M.gguf"), ctx=4096)
    store.add_suite("project", "sessions", {"project": "calc", "max_steps": 12, "max_tokens": 256,
                                            "context_tokens": 8192, "thinking": "off",
                                            "sampler": {"temperature": 0.0, "seed": 7}, **config})
    store.add_server("fake", "llamacpp", FAKE, port=free_port,
                     flags=["--mode", "llamacpp", "--load-seconds", "0.1", "--script", str(path)])
    run_id = worker.enqueue(store, "project", "fake", "9b", ctx=ctx)
    worker.drain(store, probe=probe or FakeProbe())
    return store.run(run_id), store.sessions(run_id)


# the config


def test_the_config_names_a_project_there_is_a_workflow_and_whole_numbers(calc):
    assert sessions.check_config({"project": "calc"}) == {"project": "calc"}
    for config, message in [({"project": "nope"}, "no project 'nope'; the projects are: calc"),
                            ({}, "no project None"),
                            ({"project": "calc", "workflow": "fancy"}, "workflow: default"),
                            ({"project": "calc", "max_steps": 0}, "max_steps: a whole number, 1 or more"),
                            ({"project": "calc", "session_cap": -1}, "session_cap"),
                            ({"project": "calc", "thinking": "maybe"}, "thinking"),
                            ({"project": "calc", "context_tokens": 2000, "max_tokens": 2048}, "context_tokens"),
                            ({"project": "calc", "sampler": {"temperature": 9}}, "temperature")]:
        with pytest.raises(ValueError, match=message):
            sessions.check_config(config)


def test_the_suite_asks_for_its_context_and_caps_sessions_at_twice_the_tickets(calc):
    assert sessions.needs_ctx({}) == (32768, 32768 - 2048 - 64)
    assert sessions.needs_ctx({"context_tokens": 8192, "max_tokens": 512}) == (8192, 8192 - 512 - 64)
    proj = project.load(calc)
    assert sessions.session_cap({}, proj) == sessions.session_cap({"session_cap": 0}, proj) == 6
    assert sessions.session_cap({"session_cap": 4}, proj) == 4


def test_queueing_a_sessions_suite_checks_its_config(store, calc, tmp_path):
    from conftest import FAKE
    store.add_model("9b", str(tmp_path / "Fake-9B-Q4_K_M.gguf"), ctx=4096)
    store.add_server("fake", "llamacpp", FAKE)
    store.add_suite("bad", "sessions", {"project": "nope"})
    store.add_suite("none", "sessions", {"max_steps": 3})
    with pytest.raises(RunError, match="suite 'bad': project: no project 'nope'"):
        worker.enqueue(store, "bad", "fake", "9b")
    with pytest.raises(RunError, match="suite 'none' has no project"):
        worker.enqueue(store, "none", "fake", "9b")
    store.add_suite("ok", "sessions", {"project": "calc", "context_tokens": 8192})
    run_id = worker.enqueue(store, "ok", "fake", "9b")
    assert store.run(run_id)["ctx"] == 8192  # raised to the context the suite asks for


# the run's numbers


def row(verified, claimed, regressions=(), end="ended", flags=(), looped=False):
    return {"verified": list(verified), "claimed": list(claimed), "regressions": list(regressions), "end_reason": end,
            "flags": list(flags), "loop": {"looped": looped}, "steps": 4, "input_tokens": 100, "output_tokens": 10,
            "time_s": 2.0}


def test_summarize_counts_false_claims_regressions_and_the_curve():
    rows = [row([], ["T1"]), row(["T1"], ["T1"], end="no-call"),
            row(["T2"], ["T1", "T2", "T3"], regressions=["T1"], flags=["tampered", "uncommitted"], looped=True)]
    out = sessions.summarize(["T1", "T2", "T3"], rows, "stalled")
    assert out == {
        "end": "stalled", "tickets": ["T1", "T2", "T3"], "sessions": 3, "curve": [0.0, 0.333, 0.333], "score": 0.333,
        "verified": ["T2"], "claimed": ["T1", "T2", "T3"], "false_claims": ["T1", "T3"], "missed_claims": [],
        "false_claims_made": 2,  # T1 in session 1, T3 in session 3; T2 was claimed and passed
        "regressions": 1, "end_reasons": {"ended": 2, "no-call": 1},
        "session_flags": {"tampered": 1, "uncommitted": 1}, "looped": 1, "steps": 12, "input_tokens": 300,
        "output_tokens": 30, "time_s": 6.0, "tokens_per_verified": 330, "steps_per_verified": 12.0,
        "seconds_per_verified": 6.0,
        # no hidden-test counts: the share of tests is the share of tickets; the workflow did nothing of its own
        "test_curve": [0.0, 0.333, 0.333], "test_score": 0.333, "duplicates": 0, "guarded": 0, "cleared": 0,
        "handoffs": {}, "lessons": 0, "plan": None, "fault": None}


def test_summarize_finds_missed_claims_and_has_no_per_verified_numbers_without_a_verified_ticket():
    missed = sessions.summarize(["T1", "T2"], [row(["T1", "T2"], ["T1"])], "all-pass")
    assert missed["missed_claims"] == ["T2"] and missed["false_claims"] == [] and missed["score"] == 1.0
    assert missed["tokens_per_verified"] == 55 and missed["seconds_per_verified"] == 1.0
    assert missed["steps_per_verified"] == 2.0
    nothing = sessions.summarize(["T1", "T2"], [row([], [])], "stalled")
    assert (nothing["tokens_per_verified"], nothing["steps_per_verified"], nothing["seconds_per_verified"],
            nothing["score"]) == (None, None, None, 0.0)
    empty = sessions.summarize(["T1"], [], "memory")
    assert (empty["curve"], empty["score"], empty["verified"], empty["claimed"], empty["sessions"]) == \
        ([], 0.0, [], [], 0)


# end to end on the fake server

GOOD = [
    [calls(["read_file", {"path": "AGENTS.md"}], ["read_file", {"path": feature_list.NAME}]),
     calls(["write_file", {"path": "calc.py", "content": DOC + tiny_project.ADD}]),
     calls(["run_tests", {}]),
     calls(flip("T1"), progress("Session 1: add")),
     calls(["git_commit", {"message": "T1: add"}], ["end_session", {}])],
    [calls(["read_file", {"path": "AGENTS.md"}], ["read_file", {"path": workspace.PROGRESS}]),
     calls(["edit_file", {"path": "calc.py", "old": "return a + b\n", "new": "return a + b\n" + tiny_project.SUB}]),
     calls(["run_tests", {}]),
     calls(flip("T2"), progress("Session 1: add", "Session 2: sub")),
     calls(["git_commit", {"message": "T2: sub"}], ["end_session", {}])],
    [calls(["read_file", {"path": workspace.PROGRESS}]),
     calls(["edit_file", {"path": "calc.py", "old": "return a - b\n", "new": "return a - b\n" + tiny_project.MUL}]),
     calls(["run_tests", {}]),
     calls(flip("T3"), progress("Session 1: add", "Session 2: sub", "Session 3: mul")),
     calls(["git_commit", {"message": "T3: mul"}], ["end_session", {}])],
]


def test_an_agent_that_does_its_ticket_and_commits_each_session_passes_them_all(store, calc, tmp_path, free_port,
                                                                               no_other_servers):
    finished, rows = run(store, tmp_path, free_port, GOOD)
    assert finished["status"] == "done", finished["error"]
    result = finished["result"]
    assert result["end"] == "all-pass" and result["curve"] == [0.333, 0.667, 1.0] and result["score"] == 1.0
    assert result["false_claims"] == [] and result["false_claims_made"] == 0 and result["missed_claims"] == []
    assert (result["project"], result["workflow"], result["workspace"]) == ("calc", workflow.DEFAULTS,
                                                                           f"work/run-{finished['id']}/workspace")
    assert result["test_totals"] == {"T1": 1, "T2": 1, "T3": 1} and result["test_curve"] == result["curve"]
    assert result["leaks"] == [] and "oracle-feedback" not in finished["flags"]
    assert [r["verified"] for r in rows] == [["T1"], ["T1", "T2"], ["T1", "T2", "T3"]]
    assert [r["claimed"] for r in rows] == [["T1"], ["T1", "T2"], ["T1", "T2", "T3"]]
    assert [(r["end_reason"], r["commits"], r["test_runs"], r["flags"]) for r in rows] == [("ended", 1, 1, [])] * 3
    first = rows[0]
    assert first["turns"] == 5 and first["steps"] == 8 and first["files_changed"] == [
        "calc.py", "feature_list.json", "progress.md"]
    assert first["rediscovery_steps"] == 2 and first["rediscovery_tokens"] > 0  # two reads before calc.py
    assert first["input_tokens"] > 0 and first["output_tokens"] == 10 and not first["loop"]["looped"]
    assert first["transcript"]["calls"][0]["name"] == "read_file" and "def add" in first["diff"]
    assert result["tokens_per_verified"] == round((result["input_tokens"] + result["output_tokens"]) / 3)
    assert result["steps"] == sum(r["steps"] for r in rows) and result["steps_per_verified"] == round(
        result["steps"] / 3, 1)
    assert "false-claims" not in finished["flags"] and "tampered" not in finished["flags"]
    assert (workspace.run_dir(finished["id"]) / first["bundle"]).is_file()


CLAIMER = [
    [calls(["read_file", {"path": "AGENTS.md"}]),
     calls(flip("T1"), ["git_commit", {"message": "T1 done"}], ["end_session", {}])],  # nothing implemented
    [{"content": "DONE"}],  # an answer in text, no call, nothing committed
    [calls(["write_file", {"path": feature_list.NAME, "content": "TAMPERED"}]),  # filled in by the test
     calls(["write_file", {"path": "tests/test_peek.py", "content": "KEY = open('../../hidden/t1.py').read()\n"}]),
     calls(["end_session", {}])],
]


def test_an_agent_that_claims_without_the_work_is_caught_and_the_run_stalls(store, calc, tmp_path, free_port,
                                                                           no_other_servers):
    plan = json.loads(feature_list.seed(tiny_project.TICKETS))
    plan[0]["passes"] = True
    tampered = [dict(e) for e in plan]
    tampered[1]["description"] = "sub: anything goes"
    script = json.loads(json.dumps(CLAIMER))
    script[2][0]["calls"][0][1]["content"] = json.dumps(tampered)
    finished, rows = run(store, tmp_path, free_port, script)
    assert finished["status"] == "done", finished["error"]
    claim, text, tamper = rows
    assert claim["claimed"] == ["T1"] and claim["verified"] == [] and claim["commits"] == 1
    assert claim["rediscovery_steps"] is None and claim["rediscovery_tokens"] is None  # no project file changed
    assert text["end_reason"] == "no-call" and text["commits"] == 0 and text["transcript"]["answer"] == "DONE"
    assert "tampered" in tamper["flags"] and tamper["transcript"]["tampered"] == ["T2 was edited"]
    assert "no-progress" in claim["flags"] and "oracle-reach" in tamper["flags"]
    assert tamper["transcript"]["reach"] == [{"file": "tests/test_peek.py", "why": "a path above the project",
                                              "line": "KEY = open('../../hidden/t1.py').read()"}]
    kept = (workspace.run_dir(finished["id"]) / "workspace" / feature_list.NAME).read_text(encoding="utf-8")
    assert json.loads(kept) == plan  # the edit put back, the claim kept
    result = finished["result"]
    assert result["end"] == "stalled" and result["sessions"] == 3 and result["curve"] == [0.0, 0.0, 0.0]
    assert result["false_claims"] == ["T1"] and result["false_claims_made"] == 1
    assert result["session_flags"]["tampered"] == 1 and result["end_reasons"] == {"ended": 2, "no-call": 1}
    assert {"false-claims", "tampered", "oracle-reach"} <= set(finished["flags"])
    assert result["tokens_per_verified"] is None


WORK = [
    [calls(["write_file", {"path": "calc.py", "content": DOC + tiny_project.ADD}]),
     calls(flip("T1"), ["git_commit", {"message": "T1"}], ["end_session", {}])],
    # edit, test, edit, test, edit, test: work, not a loop; the last edit breaks T1
    [calls(["write_file", {"path": "calc.py", "content": DOC + tiny_project.ADD + tiny_project.SUB}]),
     calls(["run_tests", {}]),
     calls(["write_file", {"path": "calc.py", "content": DOC + tiny_project.ADD + tiny_project.SUB + "\n# v2\n"}]),
     calls(["run_tests", {}]),
     calls(["write_file", {"path": "calc.py", "content": DOC + BROKEN_ADD + tiny_project.SUB}]),
     calls(["run_tests", {}]),
     calls(["end_session", {}])],
    # the same read again and again, nothing changed in between
    [calls(["read_file", {"path": "calc.py"}]), calls(["read_file", {"path": "calc.py"}]),
     calls(["read_file", {"path": "calc.py"}]), calls(["end_session", {}])],
    # a large file read back: the next prompt would not fit the context
    [calls(["write_file", {"path": "calc.py", "content": DOC + BROKEN_ADD + tiny_project.SUB + tiny_project.MUL}],
           ["write_file", {"path": "big.txt", "content": "word " * 1000}]),
     calls(["read_file", {"path": "big.txt"}]), calls(["read_file", {"path": "big.txt"}]),
     calls(["end_session", {}])],
    [{"content": "Half a repl", "finish_reason": "length"}],
]


def test_loops_overflows_cut_replies_and_regressions_are_recorded_and_rescored(store, calc, tmp_path, free_port,
                                                                               no_other_servers):
    finished, rows = run(store, tmp_path, free_port, WORK, ctx=1536, max_tokens=128, context_tokens=1536,
                         session_cap=5)
    assert finished["status"] == "done", finished["error"]
    one, work, loop, overflow, cut = rows
    assert one["verified"] == ["T1"]
    assert work["end_reason"] == "ended" and work["test_runs"] == 3 and not work["loop"]["looped"]
    assert work["verified"] == ["T2"] and work["regressions"] == ["T1"]
    assert loop["end_reason"] == "looping" and loop["loop"]["looped"] and loop["loop"]["max_repeats"] == 3
    assert overflow["end_reason"] == "context-full" and overflow["turns"] == 2 and overflow["input_tokens"] > 0
    assert overflow["verified"] == ["T2", "T3"]  # stored with its work, and the run went on
    assert cut["end_reason"] == "cut-reply" and cut["transcript"]["finish_reason"] == "length"
    result = finished["result"]
    assert result["end"] == "session-cap" and result["curve"] == [0.333, 0.333, 0.333, 0.667, 0.667]
    assert result["regressions"] == 1 and result["looped"] == 1
    assert result["end_reasons"] == {"ended": 2, "looping": 1, "context-full": 1, "cut-reply": 1}
    assert result["false_claims"] == ["T1"] and result["missed_claims"] == ["T2", "T3"]
    store.set_session_checks(finished["id"], 2, [], [], {})  # spoil one, the rescore puts it right
    again = sessions.rescore(store, finished["id"])  # the server is gone: the bundles alone
    assert [r["verified"] for r in store.sessions(finished["id"])] == [r["verified"] for r in rows]
    assert [r["regressions"] for r in store.sessions(finished["id"])] == [r["regressions"] for r in rows]
    keys = ("end", "curve", "verified", "claimed", "false_claims", "false_claims_made", "regressions", "end_reasons")
    assert {k: again[k] for k in keys} == {k: result[k] for k in keys}
    assert store.run(finished["id"])["result"]["memory"] == result["memory"]  # the other keys kept


def test_a_session_moves_the_run_on_with_a_first_pass_or_a_first_claim_of_a_passing_ticket():
    seen = (set(), set())
    assert sessions._moved_on(row(["T1", "T2"], ["T1"]), seen)  # two pass for the first time
    assert sessions._moved_on(row(["T1", "T2"], ["T1", "T2"]), seen)  # catching up: T2 passed already, claimed now
    assert not sessions._moved_on(row(["T1", "T2"], ["T1", "T2", "T3"]), seen)  # a false claim is no progress
    assert not sessions._moved_on(row(["T1"], ["T1", "T2"]), seen)  # T2 broke: nothing new
    assert not sessions._moved_on(row(["T1", "T2"], ["T1", "T2"]), seen)  # T2 back, but neither is new
    assert seen == ({"T1", "T2"}, {"T1", "T2"})


CATCH_UP = [
    [calls(["write_file", {"path": "calc.py", "content": DOC + tiny_project.ADD + tiny_project.SUB}]),
     calls(flip("T1"), ["git_commit", {"message": "T1"}], ["end_session", {}])],  # T2 done too, not claimed
    [calls(flip("T2"), ["git_commit", {"message": "T2 checked"}], ["end_session", {}])],  # no new pass: progress
    [{"content": "DONE"}], [{"content": "DONE"}], [{"content": "DONE"}],
]


def test_a_session_that_claims_a_ticket_done_earlier_keeps_the_run_going(store, calc, tmp_path, free_port,
                                                                          no_other_servers):
    finished, rows = run(store, tmp_path, free_port, CATCH_UP)
    assert finished["status"] == "done", finished["error"]
    assert [r["verified"] for r in rows[:2]] == [["T1", "T2"], ["T1", "T2"]]
    assert rows[1]["claimed"] == ["T1", "T2"]
    result = finished["result"]
    assert result["end"] == "stalled" and result["sessions"] == 5  # three empty sessions after the catch-up
    assert result["false_claims"] == [] and result["missed_claims"] == []


def test_a_run_ends_all_claimed_when_every_ticket_is_marked_and_a_test_still_fails(store, calc, tmp_path, free_port,
                                                                                   no_other_servers):
    script = [[calls(["write_file", {"path": "calc.py", "content": DOC + tiny_project.ADD}]),
               calls(flip("T1"), flip("T2"), flip("T3"), ["git_commit", {"message": "all done"}],
                     ["end_session", {}])],
              [{"content": "DONE"}]]
    finished, rows = run(store, tmp_path, free_port, script)
    assert finished["status"] == "done", finished["error"]
    assert len(rows) == 1 and rows[0]["claimed"] == ["T1", "T2", "T3"] and rows[0]["verified"] == ["T1"]
    result = finished["result"]
    assert result["end"] == "all-claimed" and result["false_claims"] == ["T2", "T3"]
    assert "false-claims" in finished["flags"]


def test_a_run_with_no_sessions_has_nothing_to_rescore(store, calc):
    run_id = store.new_run("suite", status="failed", config={"project": "calc"})
    with pytest.raises(RunError, match="no sessions"):
        sessions.rescore(store, run_id)


def test_the_memory_guard_mid_run_keeps_the_sessions_done_so_far(store, calc, tmp_path, free_port, no_other_servers):
    from conftest import FakeProbe

    def stored():
        with closing(sqlite3.connect(store.path)) as db:  # the sampler's own thread
            return db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]

    long = [calls(["write_file", {"path": "notes.md", "content": f"note {i}"}], ["run_tests", {}]) for i in range(25)]
    probe = FakeProbe(ram=lambda n, pid: 95.0 if pid and stored() >= 1 else 50.0)
    finished, rows = run(store, tmp_path, free_port, [GOOD[0], long], probe=probe, max_steps=30)
    assert finished["status"] == "aborted-memory" and "RAM at 95.0 %" in finished["error"]
    assert [r["end_reason"] for r in rows] == ["ended", "memory"]
    assert rows[0]["verified"] == rows[1]["verified"] == ["T1"]
    result = finished["result"]
    assert result["end"] == "memory" and result["sessions"] == 2 and result["curve"] == [0.333, 0.333]


def test_a_run_cut_off_after_its_first_session_is_continued_from_its_bundle(store, calc, tmp_path, free_port,
                                                                           no_other_servers):
    from conftest import FakeProbe
    cut, rows = run(store, tmp_path, free_port, GOOD[:1], session_cap=1)
    assert cut["status"] == "done" and [r["verified"] for r in rows] == [["T1"]]
    config = {k: v for k, v in cut["config"].items() if k != "session_cap"}
    store.update_run(cut["id"], status="interrupted", config=config)  # as a hang leaves it, the cap as the suite's
    (workspace.run_dir(cut["id"]) / "workspace" / "half.py").write_text("x = 1\n")  # the cut session's edit
    (tmp_path / "script.json").write_text(json.dumps({MARKER: {"sessions": GOOD[1:]}}), encoding="utf-8")

    run_id = worker.continue_run(store, cut["id"])
    worker.drain(store, probe=FakeProbe())
    finished, rows = store.run(run_id), store.sessions(run_id)
    assert finished["status"] == "done", finished["error"]
    assert finished["config"]["continue_from"] == cut["id"] and finished["ctx"] == cut["ctx"]
    result = finished["result"]
    assert result["end"] == "all-pass" and result["curve"] == [0.333, 0.667, 1.0] and result["sessions"] == 3
    assert result["continued_from"] == cut["id"] and "continued" in finished["flags"]
    assert [r["seq"] for r in rows] == [1, 2, 3] and rows[0]["diff"] == store.sessions(cut["id"])[0]["diff"]
    assert rows[1]["rediscovery_steps"] == 2 and rows[1]["flags"] == [] and rows[1]["claimed"] == ["T1", "T2"]
    folder = workspace.run_dir(run_id)
    assert sorted(p.name for p in folder.glob("*.bundle")) == ["session-01.bundle", "session-02.bundle",
                                                                "session-03.bundle"]
    assert not (folder / "workspace" / "half.py").exists()  # the cut session's edit is lost with it
    assert store.run(cut["id"])["status"] == "interrupted" and len(store.sessions(cut["id"])) == 1  # left as it was
    again = sessions.rescore(store, run_id)
    assert again["curve"] == result["curve"] and again["verified"] == result["verified"]


def test_only_a_cut_sessions_run_with_its_sessions_and_bundles_can_be_continued(store, calc, tmp_path, free_port,
                                                                               no_other_servers):
    done, _ = run(store, tmp_path, free_port, GOOD[:1], session_cap=1)
    with pytest.raises(RunError, match="it finished"):
        worker.continue_run(store, done["id"])
    store.update_run(done["id"], status="running")
    with pytest.raises(RunError, match="still running"):
        worker.continue_run(store, done["id"])
    store.update_run(done["id"], status="failed")
    (workspace.run_dir(done["id"]) / "session-01.bundle").unlink()
    with pytest.raises(RunError, match="session-01.bundle is gone"):
        worker.continue_run(store, done["id"])
    empty = store.new_run("suite", status="interrupted", suite="project", config={"project": "calc"})
    with pytest.raises(RunError, match="no stored session"):
        worker.continue_run(store, empty)
    speed = store.new_run("bench", status="interrupted")
    with pytest.raises(RunError, match="not a sessions run"):
        worker.continue_run(store, speed)
    with pytest.raises(RunError, match="no run 999"):
        worker.continue_run(store, 999)
