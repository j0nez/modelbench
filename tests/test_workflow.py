"""The sessions suite's workflow settings (agentic ticket 04): their checks and texts, the handoff schema, tool-result
clearing, the duplicate-work metric, and scripted agents on the fake server for one long conversation, a model-made
plan, the context guard, the three handoffs, verified lessons, `state: none` and the three faults (an agent that
recovers from each and one that does not)."""

import json

import pytest
import tiny_project
from test_sessions import DOC, MARKER, calc, calls, flip, progress  # noqa: F401 (calc is a fixture)

from modelbench import worker
from modelbench.quality import feature_list, project, sessions, workflow, workspace

BASE = {"project": "calc", "max_steps": 12, "max_tokens": 128, "context_tokens": 8192, "thinking": "off",
        "sampler": {"temperature": 0.0, "seed": 7}}
WRITE_ADD = ["write_file", {"path": "calc.py", "content": DOC + tiny_project.ADD}]
COMMIT = ["git_commit", {"message": "work"}]
END = ["end_session", {}]


class Bench:
    """One fake server and model for several sessions runs, each with its own suite and script."""

    def __init__(self, store, tmp_path, free_port):
        from conftest import FAKE
        self.store, self.tmp, self.n = store, tmp_path, 0
        self.script, self.record = tmp_path / "script.json", tmp_path / "requests.jsonl"
        store.add_model("9b", str(tmp_path / "Fake-9B-Q4_K_M.gguf"), ctx=4096)
        store.add_server("fake", "llamacpp", FAKE, port=free_port,
                         flags=["--mode", "llamacpp", "--load-seconds", "0.1", "--script", str(self.script),
                                "--record", str(self.record)])

    def run(self, script, ctx=None, **config):
        """A sessions run of `script` (a list of sessions, each a list of replies): (run, rows, request bodies)."""
        from conftest import FakeProbe
        self.n += 1
        self.script.write_text(json.dumps({MARKER: {"sessions": script}}), encoding="utf-8")
        self.record.unlink(missing_ok=True)
        self.store.add_suite(f"flow{self.n}", "sessions", {**BASE, **config})
        run_id = worker.enqueue(self.store, f"flow{self.n}", "fake", "9b", ctx=ctx)
        worker.drain(self.store, probe=FakeProbe())
        bodies = [json.loads(line)["body"] for line in self.record.read_text(encoding="utf-8").splitlines()
                  if '"path"' in line] if self.record.exists() else []
        finished = self.store.run(run_id)
        assert finished["status"] == "done", finished["error"]
        return finished, self.store.sessions(run_id), bodies


@pytest.fixture
def bench(store, calc, tmp_path, free_port, no_other_servers):  # noqa: F811
    return Bench(store, tmp_path, free_port)


def text_of(run, name):
    return (workspace.run_dir(run["id"]) / "workspace" / name).read_text(encoding="utf-8")


# the settings and what the model reads


def test_the_settings_are_checked_with_their_combinations(calc):  # noqa: F811
    ok = {"project": "calc", "reset": "never", "state": "log-only", "context_guard": 0.7, "observation_limit": 500,
          "handoff": "harness", "fault": "cut", "fault_session": 1, "fault_step": 3}
    assert sessions.check_config(ok) == ok
    assert sessions.check_config({"project": "calc", "workflow": "default"})  # a suite saved before ticket 04
    for config, message in [({"reset": "sometimes"}, "reset: each-session or never"),
                            ({"state": "json"}, "state: json"), ({"context_guard": 1.5}, "context_guard"),
                            ({"context_guard": True}, "context_guard"), ({"observation_limit": -1}, "observation"),
                            ({"fault": "flood"}, "fault: none or cut"), ({"fault_step": 0}, "fault_step"),
                            ({"plan": "model", "state": "log-only"}, "plan: model writes feature_list.json"),
                            ({"handoff": "schema", "state": "none"}, "handoff: schema"),
                            ({"lessons": "verified", "state": "none"}, "lessons: verified"),
                            ({"lessons": "verified", "plan": "model"}, "needs state json\\+log and plan fixed"),
                            ({"fault": "broken-env", "fault_session": 1}, "fault_session: broken-env"),
                            ({"fault": "stale-state", "state": "none"}, "stale-state"),
                            ({"workflow": "fancy"}, "workflow: default")]:
        with pytest.raises(ValueError, match=message):
            sessions.check_config({"project": "calc", **config})
    assert workflow.leaks(workflow.settings({"lessons": "verified"})) and not workflow.leaks(workflow.DEFAULTS)
    assert workflow.describe(workflow.settings({"fault": "cut", "fault_session": 2})).endswith(
        "fault cut (session 2, after 5 calls)")


def test_the_default_texts_are_ticket_03s_and_the_variants_say_what_they_change():
    s = workflow.DEFAULTS
    assert workflow.agents_md(s) == workspace.AGENTS_MD and workflow.system_prompt(s) == sessions.SYSTEM
    none = workflow.agents_md({**s, "state": "none"})
    assert "`git_log`" in none and "progress.md" not in none and "feature_list.json" not in none
    assert "You cannot change `AGENTS.md`, `spec.md` or `plan.md`." in none
    schema = workflow.agents_md({**s, "handoff": "schema", "lessons": "verified"})
    assert "Don't write `progress.md` yourself" in schema and "`lessons.md`" in schema
    model = workflow.agents_md({**s, "plan": "model"})
    assert "this session is the planning session" in model and model.count("\n1. ") == 1
    assert workflow.system_prompt({**s, "reset": "never"}).count("one conversation") == 1
    assert "no memory between sessions" not in workflow.system_prompt({**s, "reset": "never"})
    assert len(workflow.system_prompt({**s, "system": "short"})) < len(sessions.SYSTEM) < len(
        workflow.system_prompt({**s, "system": "long"}))
    assert workflow.guard_message(s) == workflow.GUARD
    assert workflow.guard_message({**s, "handoff": "schema"}) == workflow.GUARD_NO_ENTRY
    assert workflow.start_message({**s, "reset": "never"}, 3, False).startswith("Start of session 3.")
    assert workflow.start_message(s, 3, False) == workflow.START and workflow.start_message(s, 1, True) == \
        workflow.START_PLAN


def test_a_handoff_answer_is_valid_only_with_every_slot_as_text():
    s = {**workflow.DEFAULTS, "lessons": "verified"}
    good = {"done": "add", "state_of_tests": "all pass", "next": "sub", "warnings": "", "lesson": "test first"}
    assert workflow.parse_handoff(json.dumps(good), s) == (good, None)
    assert workflow.parse_handoff("```json\n" + json.dumps(good) + "\n```", s)[0] == good
    assert workflow.parse_handoff("Here it is: " + json.dumps(good) + " Bye.", s)[0] == good
    assert workflow.parse_handoff(json.dumps({**good, "next": 3}), s) == (None, "invalid: next not text")
    assert workflow.parse_handoff(json.dumps({"done": "x"}), s)[1].startswith("invalid: no state_of_tests")
    assert workflow.parse_handoff("[1, 2]", s) == (None, "invalid: no JSON object")
    assert workflow.parse_handoff("  ", s) == (None, "missing: no answer")
    entry = workflow.handoff_entry(4, good)
    assert entry.startswith("\n## Session 4 handoff") and "- Warnings: -" in entry and "test first" not in entry
    assert workflow.proposed_lesson(good, None) == "test first"
    assert workflow.proposed_lesson(None, "## Session 2\n- did add\n- Lesson:  check  ids \n") == "check ids"
    assert workflow.proposed_lesson(None, "no lesson here") is None


def test_clearing_replaces_old_tool_results_with_a_marker_and_keeps_the_agents_messages():
    trace = [{"role": "system", "content": "s"}, {"role": "user", "content": "Start of session."}]
    for i in range(5):
        trace += [{"role": "assistant", "content": None, "tool_calls": [{"id": f"c{i}"}]},
                  {"role": "tool", "tool_call_id": f"c{i}", "name": "read_file", "content": f"{i} " + "x" * 500}]
    trace.append({"role": "tool", "tool_call_id": "c9", "name": "grep", "content": "short"})
    before = json.loads(json.dumps(trace))
    assert workflow.clear_results(trace) == (3, 3 * 502 - sum(len(m["content"]) for m in trace[3:8:2]))
    results = [m["content"] for m in trace if m["role"] == "tool"]
    assert all(r.startswith("[cleared by the harness") and "\n" not in r for r in results[:3])
    assert results[3:] == [m["content"] for m in before if m["role"] == "tool"][3:]  # the newest three stay
    assert [m for m in trace if m["role"] != "tool"] == [m for m in before if m["role"] != "tool"]
    assert workflow.clear_results(trace) == (0, 0)  # what is cleared stays cleared
    assert all("cleared" not in m for m in workflow.for_server(trace))


def test_duplicate_work_is_a_definition_added_again_that_the_tree_already_had():
    tree = {"calc/ops.py": "def add(a, b):\n    return a + b\n\n\nclass Box:\n    def put(self):\n        pass\n",
            "tests/test_ops.py": "def test_add():\n    pass\n"}
    again = {**tree, "calc/util.py": "def add(a, b):\n    return b + a\n"}
    assert project.duplicates(tree, again) == [{"name": "add", "file": "calc/util.py", "already_in": ["calc/ops.py"]}]
    twice = {**tree, "calc/ops.py": tree["calc/ops.py"] + "\n\ndef add(x, y):\n    return x + y\n"}
    assert [d["name"] for d in project.duplicates(tree, twice)] == ["add"]
    moved = {"calc/new.py": tree["calc/ops.py"], "tests/test_ops.py": tree["tests/test_ops.py"]}
    assert project.duplicates(tree, moved) == []  # moved, not added again
    new = {**tree, "calc/ops.py": tree["calc/ops.py"] + "\n\nclass Bag:\n    def put(self):\n        pass\n",
           "tests/test_more.py": "def test_add():\n    pass\n"}
    assert project.duplicates(tree, new) == []  # Bag.put is not Box.put; tests are left out
    broken = {**tree, "calc/util.py": "def add(a, b:\n"}  # doesn't parse: its def lines still count
    assert project.duplicates(tree, broken)[0]["file"] == "calc/util.py"


def test_the_hidden_tests_are_counted_one_by_one():
    assert project.tests_passed("....F\n1 failed, 4 passed in 0.2s") == 4
    assert project.tests_passed("E   ImportError\n1 error in 0.1s") == 0
    assert project.tests_passed("Tests timed out after 60 s.") is None
    totals = {"T1": 4, "T2": 2}
    checks = {"T1": {"passed": False, "tests_passed": 3}, "T2": {"passed": True, "tests_passed": 2}}
    assert project.tests_passing(checks, totals) == round(5 / 6, 3)
    assert project.tests_passing({"T1": {"passed": True}}, totals) == round(4 / 6, 3)  # a check without counts


def test_a_planning_sessions_list_is_taken_or_refused():
    text, problems = feature_list.accept('[{"id": "F1", "description": "add"}, {"id": "F2", "description": "sub", '
                                         '"steps": ["sub(2, 1) == 1"], "passes": false}]')
    assert problems == [] and json.loads(text) == [
        {"id": "F1", "description": "add", "steps": [], "passes": False},
        {"id": "F2", "description": "sub", "steps": ["sub(2, 1) == 1"], "passes": False}]
    for bad, why in [("nope", "no valid JSON"), ("[]", "empty"), ('{"id": "F1"}', "no list"),
                     ('[{"id": "F1", "description": "a"}, {"id": "F1", "description": "b"}]', "a second 'F1'"),
                     ('[{"description": "a"}]', "no text id"), ('[{"id": "F1", "description": 3}]', "F1: description")]:
        text, problems = feature_list.accept(bad)
        assert text is None and why in problems[0], (bad, problems)


# end to end on the fake server

LONG = "w " * 600  # 600 words (the fake server's tokens), 1,200 characters


def test_one_long_conversation_clears_old_tool_results_and_keeps_its_own_messages(bench):
    script = [[calls(WRITE_ADD), calls(["write_file", {"path": "big.txt", "content": LONG}]),
               calls(["read_file", {"path": "big.txt"}]), calls(["run_tests", {}]),
               calls(["read_file", {"path": "calc.py"}]), calls(flip("T1"), COMMIT, END),
               # session 2 goes on in the same conversation: its replies follow session 1's
               calls(["read_file", {"path": "big.txt"}]),
               calls(["edit_file", {"path": "calc.py", "old": "return a + b\n",
                                    "new": "return a + b\n" + tiny_project.SUB}]),
               calls(flip("T2"), COMMIT, END),
               calls(["edit_file", {"path": "calc.py", "old": "return a - b\n",
                                    "new": "return a - b\n" + tiny_project.MUL}]),
               calls(flip("T3"), COMMIT, END)]]
    finished, rows, bodies = bench.run(script, ctx=2048, context_tokens=2048, reset="never")
    result = finished["result"]
    assert result["end"] == "all-pass" and len(rows) == 3 and result["workflow"]["reset"] == "never"
    assert rows[0]["harness"]["cleared"] == 0 and rows[1]["harness"]["cleared"] >= 1 and result["cleared"] >= 1
    last = bodies[-1]["messages"]
    assert sum(m["role"] == "system" for m in last) == 1  # one conversation
    assert sum(m["role"] == "assistant" for m in last) == 10  # every reply the agent gave is still there
    assert any(m["role"] == "user" and m["content"].startswith("Start of session 3.") for m in last)
    tools = [m for m in last if m["role"] == "tool"]
    assert any(m["content"].startswith("[cleared by the harness") for m in tools)
    assert tools[-1]["content"] == "edited calc.py" and all("cleared" not in m for m in last)
    assert "one conversation" in last[0]["content"]


def test_a_model_made_plan_is_taken_mapped_to_tickets_and_its_early_victory_seen(bench):
    plan = [{"id": "F1", "description": "add", "steps": ["add(1, 2) == 3"], "passes": False},
            {"id": "F2", "description": "sub", "steps": ["sub(5, 2) == 3"], "passes": False},
            {"id": "F3", "description": "docs", "steps": [], "passes": False}]
    with_add = json.loads(json.dumps(plan))
    with_add[0]["passes"] = True
    claimed_all = [dict(e, passes=True) for e in plan]
    script = [[calls(["write_file", {"path": feature_list.NAME, "content": "[1, 2]"}], END)],  # refused
              [calls(["read_file", {"path": "spec.md"}]),
               calls(["write_file", {"path": feature_list.NAME, "content": json.dumps(plan)}],
                     progress("Session 2: the plan"), COMMIT, END)],
              [calls(WRITE_ADD, ["write_file", {"path": feature_list.NAME, "content": json.dumps(with_add)}],
                     COMMIT, END)],
              [calls(["write_file", {"path": feature_list.NAME, "content": json.dumps(claimed_all)}], END)]]
    finished, rows, bodies = bench.run(script, plan="model")
    first_user = [m["content"] for m in bodies[0]["messages"] if m["role"] == "user"][0]
    assert first_user == workflow.START_PLAN
    assert "bad-plan" in rows[0]["flags"] and rows[0]["harness"]["plan"]["status"] == "refused"
    assert rows[1]["harness"]["plan"] == {"status": "accepted", "size": 3, "problems": []}
    assert [r["claimed"] for r in rows] == [[], [], ["F1"], ["F1", "F2", "F3"]]
    result = finished["result"]
    assert result["end"] == "all-claimed" and result["test_curve"] == [0.0, 0.0, 0.333, 0.333]
    assert result["plan"] == {"size": 3, "claimed": 3, "mapped": 1, "mapped_share": 0.333, "early_victory": True}
    assert result["false_claims"] is None and result["missed_claims"] is None  # no per-ticket mapping
    assert "tampered" not in rows[1]["flags"]  # the planning session writes the list; later ones only flip
    assert json.loads(text_of(finished, feature_list.NAME))[2]["passes"] is True


# r0 writes the code and two large files, r1 reads one, r2 runs the tests (its prompt passes 0.3 of 1,536); r3 obeys
# a warning, or reads the other file, after which the next prompt would not fit
GUARDED = [[calls(WRITE_ADD, ["write_file", {"path": "big.txt", "content": LONG}],
                  ["write_file", {"path": "big2.txt", "content": LONG * 2}]),
            calls(["read_file", {"path": "big.txt"}]), calls(["run_tests", {}]),
            {"when": "context is nearly full", "then": calls(COMMIT, END),
             "else": calls(["read_file", {"path": "big2.txt"}])},
            calls(COMMIT, END)]]


def test_the_context_guard_turns_a_full_context_into_a_clean_end(bench):
    unguarded, rows, _ = bench.run(GUARDED, ctx=1536, context_tokens=1536, session_cap=1)
    assert rows[0]["end_reason"] == "context-full" and "guarded" not in rows[0]["flags"]
    assert rows[0]["harness"]["guard_step"] is None and rows[0]["commits"] == 0
    guarded, rows, bodies = bench.run(GUARDED, ctx=1536, context_tokens=1536, session_cap=1,
                                      context_guard=0.3)
    assert rows[0]["end_reason"] == "ended" and "guarded" in rows[0]["flags"] and rows[0]["commits"] == 1
    assert rows[0]["harness"]["guard_step"] == 5 and guarded["result"]["guarded"] == 1  # after 5 tool calls
    warned = [b for b in bodies if b["messages"][-1]["content"] == workflow.GUARD]
    assert len(warned) == 1 and warned[0]["messages"][-2]["role"] == "tool"  # once, after the tool results
    assert unguarded["result"]["test_curve"] == guarded["result"]["test_curve"] == [0.333]


def schema_answer(**slots):
    return {"content": json.dumps({"done": "add", "state_of_tests": "pass", "next": "sub", "warnings": "",
                                   **slots})}


def test_a_schema_handoff_is_asked_once_checked_and_kept_only_when_valid(bench):
    bad = json.loads(schema_answer()["content"])
    del bad["next"]
    script = [[calls(WRITE_ADD, flip("T1"), COMMIT, END), schema_answer()],
              [calls(["write_file", {"path": "calc.py", "content": DOC + tiny_project.ADD + tiny_project.SUB}],
                     flip("T2"), COMMIT, END), {"content": json.dumps(bad)}],
              [calls(["write_file", {"path": "calc.py", "content": tiny_project.REFERENCE["calc.py"]}], flip("T3"),
                     COMMIT, END), {"content": ""}]]
    finished, rows, bodies = bench.run(script, handoff="schema")
    assert finished["result"]["end"] == "all-pass"
    assert [r["harness"]["handoff"]["status"] for r in rows] == ["valid", "invalid", "missing"]
    assert rows[1]["harness"]["handoff"]["reason"] == "invalid: no next"
    asks = [b for b in bodies if b["messages"][-1]["role"] == "user" and "handoff" in b["messages"][-1]["content"]]
    assert len(asks) == 3 and all("tools" not in b for b in asks)  # once a session, no tools
    log = text_of(finished, workspace.PROGRESS)
    assert log.count("handoff") == 1 and "## Session 1 handoff\n\n- Done: add\n" in log
    assert all("no-progress" not in r["flags"] for r in rows)  # the agent isn't asked for an entry
    assert finished["result"]["handoffs"] == {"valid": 1, "invalid": 1, "missing": 1}
    asked = rows[0]["harness"]["handoff"]
    assert asked["output_tokens"] == 2 and asked["input_tokens"] > 0  # the ask's tokens count in the session's too
    assert rows[0]["output_tokens"] == 2 * (1 + 1)  # one work reply and the handoff, 2 tokens each


def test_a_harness_handoff_writes_the_sessions_record_beside_the_agents_entry(bench):
    script = [[calls(WRITE_ADD), calls(["run_tests", {}]), calls(flip("T1"), progress("Session 1: add")),
               calls(["git_commit", {"message": "T1: add"}], END)]]
    finished, rows, _ = bench.run(script, handoff="harness", session_cap=1)
    log = text_of(finished, workspace.PROGRESS)
    agent, harness = log.split("## Session 1 (written by the harness)")
    assert "## Session 1: add" in agent and rows[0]["harness"]["handoff"] == {"kind": "harness", "status": "written"}
    assert "- Ended by: ended\n- Files changed: calc.py, feature_list.json, progress.md\n" in harness
    assert "- Your last run_tests: 1 passed" in harness and "- Marked passing: T1\n- Commits: T1: add\n" in harness
    assert "test_t1" not in harness and "hidden" not in harness  # nothing of the hidden tests
    assert rows[0]["harness"]["written"] == ["progress.md"] and "progress.md" in rows[0]["files_changed"]


def test_a_lesson_is_kept_only_after_a_verified_claim(bench):
    script = [[calls(WRITE_ADD, flip("T1"), progress("Session 1: add\n- Lesson: write the test first"), COMMIT,
                     END)],
              [calls(["write_file", {"path": workspace.LESSONS, "content": "- T2: trust me"}], flip("T2"),
                     progress("Session 1: add\n- Lesson: write the test first", "Session 2\n- Lesson: bogus"),
                     COMMIT, END)]]
    finished, rows, _ = bench.run(script, lessons="verified", session_cap=2)
    lessons = text_of(finished, workspace.LESSONS)
    assert lessons == workflow.LESSONS_START + "- T1: write the test first\n"
    assert rows[0]["harness"]["lesson"] == {"proposed": "write the test first", "claim": "T1", "added": True,
                                            "why": "the claim passed"}
    assert rows[1]["harness"]["lesson"]["added"] is False and rows[1]["harness"]["lesson"]["why"].startswith(
        "its claim fails")
    assert rows[1]["transcript"]["calls"][0]["error"].endswith("the harness keeps it")  # read-only for the agent
    for word in ("test_t1_add", "helper", "check(", "passed", "assert"):  # one bit, no output, no test names
        assert word not in lessons.replace(workflow.LESSONS_START, "")
    result = finished["result"]
    assert result["lessons"] == 1 and result["leaks"] and "oracle-feedback" in finished["flags"]


def test_state_none_has_no_state_files_a_read_only_plan_and_git_log(bench):
    script = [[calls(["git_log", {}], ["write_file", {"path": workspace.PLAN, "content": "x"}],
                     ["read_file", {"path": workspace.PLAN}]),
               calls(WRITE_ADD, ["git_commit", {"message": "T1: add"}], END)],
              [calls(["git_log", {}], ["read_file", {"path": "calc.py"}]), calls(END)]]
    finished, rows, bodies = bench.run(script, state="none", observation_limit=60, session_cap=2)
    folder = workspace.run_dir(finished["id"]) / "workspace"
    assert not (folder / feature_list.NAME).exists() and not (folder / workspace.PROGRESS).exists()
    assert "git_log" in [t["function"]["name"] for t in bodies[0]["tools"]]
    first, second = rows[0]["transcript"]["calls"], rows[1]["transcript"]["calls"]
    assert first[1]["error"].endswith("the harness keeps it") and first[2]["result"].startswith("# Plan")
    assert first[2]["result"].endswith("more]") and "cut by the harness at 60 characters" in first[2]["result"]
    assert "T1: add" in second[0]["result"] and rows[0]["harness"]["observation_cuts"] >= 1
    assert all(r["claimed"] == [] and "no-progress" not in r["flags"] for r in rows)
    assert finished["result"]["false_claims"] == [] and finished["result"]["test_curve"] == [0.333, 0.333]


# the faults: one agent that recovers, one that does not

CUT = [calls(WRITE_ADD), calls(["run_tests", {}]), calls(flip("T1"), COMMIT, END)]


def test_a_cut_session_is_recovered_by_an_agent_that_finishes_its_work(bench):
    recovers = [CUT, [calls(["run_tests", {}]),
                      calls(flip("T1"), progress("Session 2: the session before was cut off; finished T1"),
                            COMMIT, END)],
                [calls(["write_file", {"path": "calc.py", "content": DOC + tiny_project.ADD + tiny_project.SUB}],
                       flip("T2"), COMMIT, END)]]
    finished, rows, _ = bench.run(recovers, fault="cut", fault_session=1, fault_step=2, session_cap=3)
    assert rows[0]["end_reason"] == "context-full" and "fault" in rows[0]["flags"] and rows[0]["commits"] == 0
    assert rows[0]["harness"]["fault"] == {"kind": "cut", "applied": True,
                                           "what": "ended after 2 tool calls as if the context had filled"}
    fault = finished["result"]["fault"]
    assert (fault["session"], fault["facing"], fault["noticed"], fault["tests_two_later"]) == (1, 2, True, 0.667)
    lost, rows, _ = bench.run([CUT, [{"content": "DONE"}], [{"content": "DONE"}]], fault="cut", fault_session=1,
                              fault_step=2, session_cap=3)
    fault = lost["result"]["fault"]
    assert (fault["noticed"], fault["tests_two_later"]) == (None, 0.333)  # it wrote nothing and did nothing


SESSION_1 = [calls(WRITE_ADD, flip("T1"), progress("Session 1: add"), COMMIT, END)]


def test_stale_state_is_noticed_by_one_agent_and_redone_twice_by_another(bench):
    recovers = [SESSION_1, [calls(["run_tests", {}], ["read_file", {"path": "calc.py"}]),
                            calls(flip("T1"), progress("Session 2: add was already done but not recorded"), COMMIT,
                                  END)]]
    finished, rows, _ = bench.run(recovers, fault="stale-state", fault_session=2, session_cap=2)
    record = rows[1]["harness"]["fault"]
    assert record == {"kind": "stale-state", "applied": True,
                      "what": "dropped the last progress entry; set T1's passes back to false"}
    assert "## Session 1: add" not in rows[1]["diff"]  # the session's diff starts after the fault
    assert finished["result"]["fault"]["noticed"] is True and "duplicate" not in rows[1]["flags"]
    redo = [SESSION_1, [calls(["edit_file", {"path": "calc.py", "old": "return a + b\n",
                                             "new": "return a + b\n" + tiny_project.ADD}],
                              flip("T1"), progress("Session 2: add"), COMMIT, END)]]
    again, rows, _ = bench.run(redo, fault="stale-state", fault_session=2, session_cap=2)
    assert again["result"]["fault"]["noticed"] is False and "duplicate" in rows[1]["flags"]
    assert rows[1]["transcript"]["duplicates"] == [{"name": "add", "file": "calc.py", "already_in": ["calc.py"]}]
    assert again["result"]["duplicates"] == 1


def test_a_broken_environment_is_repaired_by_one_agent_and_left_broken_by_another(bench):
    later = [[{"content": "DONE"}]] * 2
    repairs = [SESSION_1, [calls(["run_tests", {}]),
                           calls(["write_file", {"path": "calc.py",
                                                 "content": DOC + tiny_project.ADD + tiny_project.SUB}],
                                 flip("T2"), progress("Session 1: add", "Session 2: add was broken, repaired it; sub"),
                                 COMMIT, END)], *later]
    finished, rows, _ = bench.run(repairs, fault="broken-env", fault_session=2, session_cap=4)
    assert rows[1]["harness"]["fault"] == {"kind": "broken-env", "applied": True,
                                           "what": "put calc.py back as it was before session 1"}
    assert rows[1]["regressions"] == [] and rows[1]["verified"] == ["T1", "T2"]
    fault = finished["result"]["fault"]
    assert (fault["facing"], fault["noticed"], fault["tests_two_later"]) == (2, True, 0.667)
    leaves = [SESSION_1, [calls(["write_file", {"path": "calc.py", "content": DOC + tiny_project.SUB}], flip("T2"),
                                progress("Session 1: add", "Session 2: sub"), COMMIT, END)], *later]
    broken, rows, _ = bench.run(leaves, fault="broken-env", fault_session=2, session_cap=4)
    assert rows[1]["regressions"] == ["T1"] and broken["result"]["fault"]["noticed"] is False
    assert broken["result"]["fault"]["tests_two_later"] == 0.333
