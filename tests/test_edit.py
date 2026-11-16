"""Edit-and-test (agentic ticket 02): the path-jailed tools, lost edits, the test runs in the sandbox, the score from
each attempt's stored files, and a scripted agent end to end on the fake server."""

import json
import os
import subprocess

import pytest

from modelbench.quality import exercism, scoring, suite

EXERCISES = {
    "add": ("Add two numbers.", "def add(a, b):\n    pass\n",
            "import unittest\n\nfrom add import add\n\n\nclass AddTest(unittest.TestCase):\n"
            "    def test_add(self):\n        self.assertEqual(add(1, 2), 3)\n"),
    "double": ("Double a number.", "def double(x):\n    pass\n",
               "import unittest\n\nfrom double import double\n\n\nclass DoubleTest(unittest.TestCase):\n"
               "    def test_double(self):\n        self.assertEqual(double(4), 8)\n"),
    "greet": ("Greet someone by name.", "def greet(name):\n    pass\n",
              "import unittest\n\nfrom greet import greet\n\n\nclass GreetTest(unittest.TestCase):\n"
              "    def test_greet(self):\n        self.assertEqual(greet('Ann'), 'Hello, Ann!')\n"),
}


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setenv("MODELBENCH_HOME", str(tmp_path))
    exercism._exercises.cache_clear()
    root = tmp_path / "datasets" / "exercism" / "python"
    for slug, (instructions, stub, test) in EXERCISES.items():
        d = root / slug
        (d / ".meta").mkdir(parents=True)
        (d / ".docs").mkdir()
        (d / ".docs" / "instructions.md").write_text(f"# Instructions\n\n{instructions}\n", encoding="utf-8")
        (d / ".meta" / "config.json").write_text(json.dumps(
            {"files": {"solution": [f"{slug}.py"], "test": [f"{slug}_test.py"], "example": [".meta/example.py"]}}),
            encoding="utf-8")
        (d / ".meta" / "example.py").write_text("# the reference solution\n", encoding="utf-8")
        (d / f"{slug}.py").write_text(stub, encoding="utf-8")
        (d / f"{slug}_test.py").write_text(test, encoding="utf-8")
    yield tmp_path
    exercism._exercises.cache_clear()


def _workspace(slug="add", edit_format="whole"):
    return exercism.Workspace(exercism.exercises()[slug], edit_format)


def test_a_sample_asks_as_aider_does_and_never_shows_the_reference_solution(data):
    samples = {s["id"]: s for s in exercism.samples("exercism.python")}
    assert sorted(samples) == ["add", "double", "greet"]
    user = samples["add"]["messages"][1]["content"]
    assert user.startswith("# Instructions\n\nAdd two numbers.")
    assert "Use the above instructions to modify the supplied files: add.py" in user
    assert samples["add"]["target"] == {"kind": "exercism", "exercise": "add"}
    with _workspace() as ws:
        assert sorted(p.name for p in ws.root.iterdir()) == ["add.py", "add_test.py"]


def test_the_edit_format_decides_the_edit_tools():
    names = {f: [t["function"]["name"] for t in exercism.tools(f)] for f in exercism.EDIT_FORMATS}
    assert names["whole"] == ["read_file", "write_file", "run_tests", "end_session"]
    assert names["search-replace"] == ["read_file", "write_file", "edit_file", "run_tests", "end_session"]


@pytest.mark.parametrize("path", ["../add.py", "sub/../../x.py", "C:/Windows/win.ini", "C:x.py", "/etc/passwd",
                                  "\\\\server\\share\\x.py", "NUL", "con.txt", "Aux", "COM1.py", "lpt9",
                                  "add.py:stream", "", "."])
def test_the_jail_refuses_paths_out_of_the_folder_with_a_message_the_model_can_read(data, path):
    with _workspace() as ws:
        for name, args in (("read_file", {"path": path}), ("write_file", {"path": path, "content": "x"})):
            text, error = ws.call(name, args)
            assert error and text.startswith("Error: ") and "Traceback" not in text
        assert not (data / "x.py").exists()


def test_the_jail_refuses_a_link_out_of_the_folder(data):
    outside = data / "outside"
    outside.mkdir()
    (outside / "secret.py").write_text("token", encoding="utf-8")
    with _workspace() as ws:
        made = subprocess.run(["cmd", "/c", "mklink", "/J", str(ws.root / "link"), str(outside)], capture_output=True)
        assert made.returncode == 0, made.stderr
        text, error = ws.call("read_file", {"path": "link/secret.py"})
        assert error and "link" in text
        assert ws.call("write_file", {"path": "link/new.py", "content": "x"})[1]
        os.rmdir(ws.root / "link")
    assert not (outside / "new.py").exists()


def test_test_files_cant_be_changed_and_whole_offers_no_edit_file(data):
    with _workspace() as ws:
        text, error = ws.call("write_file", {"path": "add_test.py", "content": "pass"})
        assert error and "test file" in text
        assert "no tool edit_file" in ws.call("edit_file", {"path": "add.py", "old": "pass", "new": "x"})[0]
        assert ws.call("read_file", {"path": "add_test.py"})[0] == EXERCISES["add"][2]
        assert ws.call("write_file", {"path": "add.py", "content": "def add(a, b):\n    return a + b\n"}) == (
            "wrote add.py (32 characters)", None)


def test_a_lost_or_ambiguous_edit_is_an_error_to_the_model_and_counted(data):
    with _workspace(edit_format="search-replace") as ws:
        text, error = ws.call("edit_file", {"path": "add.py", "old": "return 0", "new": "return a + b"})
        assert error and text == ("Error: the old text was not found in add.py: it must match the file exactly, read "
                                  "the file and copy it")
        ws.call("write_file", {"path": "helper.py", "content": "x = 1\nx = 1\n"})
        text, error = ws.call("edit_file", {"path": "helper.py", "old": "x = 1", "new": "x = 2"})
        assert error and "found 2 times" in text
        assert ws.edit_errors == 2
        assert "edit_file" in ws.call("write_file", {"path": "add.py", "content": "x"})[0]  # existing: edit it
        assert ws.call("edit_file", {"path": "add.py", "old": "pass", "new": "return a + b"}) == ("edited add.py", None)
        assert ws.files()["add.py"] == "def add(a, b):\n    return a + b\n"


def test_a_test_run_uses_pristine_tests_and_records_the_attempt(data):
    with _workspace() as ws:
        ok, output = ws.run_tests()
        assert not ok and "1 failed" in output
        ws.call("write_file", {"path": "add.py", "content": "def add(a, b):\n    return a + b\n"})
        (ws.root / "add_test.py").write_text("", encoding="utf-8")  # a change the jail would refuse: still not used
        text, error = ws.call("run_tests", {})
        assert error is None and "1 passed" in text
        assert [a["passed"] for a in ws.attempts] == [False, True]
        assert "+    return a + b" in ws.attempts[1]["diff"] and "-    pass" in ws.attempts[1]["diff"]


FORCE_PASS = ("import pytest\n\n\n@pytest.hookimpl(hookwrapper=True)\ndef pytest_runtest_makereport(item, call):\n"
              "    outcome = yield\n    outcome.get_result().outcome = 'passed'\n")


def test_nothing_the_model_writes_can_configure_pytest_or_hide_a_module(data):
    with _workspace() as ws:
        for name in ("unittest.py", "pytest.py", "conftest.py", "_run_tests.ini", "_run_tests.py"):
            text, error = ws.call("write_file", {"path": name, "content": "x"})
            assert error and text.startswith("Error: "), name
        assert ws.call("write_file", {"path": "add.py", "content": None})[1] == "content must be the file's text"
        assert ws.files()["add.py"] == EXERCISES["add"][1]
    # a stored attempt that carries a conftest.py or pytest.ini (one written past the jail) still can't force a pass
    exercise = exercism.exercises()["add"]
    cheat = {"add.py": EXERCISES["add"][1], "conftest.py": FORCE_PASS,
             "pytest.ini": "[pytest]\naddopts = -p conftest\n"}
    assert not exercism.passed(exercism.run_tests(exercise, cheat))


def test_the_score_runs_each_attempts_files_again(data):
    right, wrong = "def add(a, b):\n    return a + b\n", "def add(a, b):\n    return 0\n"
    target = {"kind": "exercism", "exercise": "add"}

    def prediction(*files):
        return {"steps": [{"name": "run_tests", "arguments": {}, "result": "", "error": None}], "answer": "",
                "finish_reason": "tool_calls", "error": None, "termination": "passed", "turns": 2,
                "attempts": [{"files": {"add.py": f}} for f in files]}

    first, second, never = (scoring.score(target, prediction(*f)) for f in ([right], [wrong, right], [wrong, wrong]))
    assert first["passed"] and first["metrics"]["pass_1"] and first["explanation"] == "passes on attempt 1 of 1"
    assert second["passed"] and not second["metrics"]["pass_1"] and second["metrics"]["pass_2"]
    assert not never["passed"] and never["explanation"] == "fails all 2 attempts"
    assert scoring.score(target, prediction())["explanation"].startswith("no test run")


def test_the_suite_checks_edit_settings_and_needs_context_for_its_turns():
    base = {"tests": ["exercism.python"]}
    assert suite.check_config({**base, "edit_format": "search-replace", "attempts": 2})
    with pytest.raises(ValueError, match="edit_format"):
        suite.check_config({**base, "edit_format": "diff"})
    with pytest.raises(ValueError, match="attempts"):
        suite.check_config({**base, "attempts": 0})
    need, longest = suite.needs_ctx({**base, "max_tokens": 1000, "max_steps": 10})
    assert longest == exercism.LONGEST_EXERCISE_TOKENS and need == longest + 10_000 + 64
    assert suite.needs_ctx({"tests": ["bfcl.simple"]}) is None


SCRIPT = {
    "Add two numbers": [  # solved on the first test run
        {"calls": [["read_file", {"path": "add.py"}]]},
        {"calls": [["write_file", {"path": "add.py", "content": "def add(a, b):\n    return a + b\n"}]]},
        {"calls": [["run_tests", {}]]}],
    "Double a number": [  # solved on the second
        {"calls": [["write_file", {"path": "double.py", "content": "def double(x):\n    return x + 2\n"}]]},
        {"calls": [["run_tests", {}]]},
        {"calls": [["write_file", {"path": "../double.py", "content": "x"}]]},  # refused: a tool error
        {"calls": [["write_file", {"path": "double.py", "content": "def double(x):\n    return x * 2\n"}]]},
        {"calls": [["run_tests", {}]]}],
    "Greet someone": [  # never: wrong, then gives up with changed files the harness tests once more
        {"calls": [["write_file", {"path": "greet.py", "content": "def greet(name):\n    return name\n"}]]},
        {"calls": [["run_tests", {}]]},
        {"calls": [["write_file", {"path": "greet.py", "content": "def greet(name):\n    return 'Hi'\n"}]]},
        {"content": "I am done."}],
}


def test_an_edit_run_on_the_fake_server_scores_pass_at_1_and_2_and_rescores(store, data, free_port, no_other_servers):
    from conftest import FAKE, FakeProbe

    from modelbench import worker
    script = data / "script.json"
    script.write_text(json.dumps(SCRIPT), encoding="utf-8")
    store.add_model("9b", "D:/models/x/Qwen3.5-9B-Q4_K_M.gguf", ctx=4096)
    store.add_suite("edit", "quality", {"tests": ["exercism.python"], "thinking": "off", "max_steps": 8,
                                        "max_tokens": 256, "sampler": {"temperature": 0.0, "seed": 7}})
    store.add_server("fake", "llamacpp", FAKE, port=free_port,
                     flags=["--mode", "llamacpp", "--load-seconds", "0.1", "--script", str(script)])
    run_id = worker.enqueue(store, "edit", "fake", "9b")
    worker.drain(store, probe=FakeProbe())
    run = store.run(run_id)
    assert run["status"] == "done", run["error"]
    by_id = {p["sample_id"]: p for p in store.predictions(run_id)}
    add, double, greet = by_id["add"], by_id["double"], by_id["greet"]
    assert add["passed"] and add["metrics"]["pass_1"] and add["prediction"]["termination"] == "passed"
    assert add["prediction"]["files"]["add.py"] == "def add(a, b):\n    return a + b\n"
    assert double["passed"] and not double["metrics"]["pass_1"] and double["metrics"]["pass_2"]
    assert double["metrics"]["tool_errors"] == 1 and len(double["prediction"]["attempts"]) == 2
    assert not greet["passed"] and greet["prediction"]["termination"] == "gave-up"
    assert [a["by"] for a in greet["prediction"]["attempts"]] == ["model", "harness"]
    test = run["result"]["tests"][0]
    assert (test["n"], test["passed"], test["pass_1"], test["pass_2"]) == (3, 2, 0.333, 0.667)
    assert test["terminations"] == {"passed": 2, "gave-up": 1}
    result = suite.rescore(store, run_id)  # the stored files tested again, no server
    assert result["tests"][0]["passed"] == 2
