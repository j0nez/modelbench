"""Project fixtures (agentic ticket 03): loading one, the agent's test run and the hidden tests, in the sandbox."""

import pytest
import tiny_project

from modelbench.quality import project


@pytest.fixture
def calc(tmp_path, monkeypatch):
    monkeypatch.setenv("MODELBENCH_HOME", str(tmp_path / "home"))
    return project.load(tiny_project.write(tmp_path), root=tmp_path)


def test_a_fixture_loads_with_its_tickets_in_plan_order(calc, tmp_path):
    assert project.names(tmp_path) == ["calc"]
    assert calc.ticket_ids() == ["T1", "T2", "T3"] and "calc.py" in calc.skeleton
    assert "tests/test_calc.py" in calc.skeleton and "helper.py" in calc.hidden
    with pytest.raises(ValueError, match="no project 'nope'; the projects are: calc"):
        project.load("nope", root=tmp_path)


@pytest.mark.parametrize("change, message", [
    (lambda t: t[1].update(depends_on=["T3"]), "T2 depends on T3"),
    (lambda t: t[1].update(id="T1"), "two tickets are 'T1'"),
    (lambda t: t[2].update(test="test_missing.py"), "test_missing.py is not in hidden/"),
    (lambda t: t[0].pop("steps"), "has no steps"),
])
def test_a_broken_fixture_says_what_is_wrong(tmp_path, change, message):
    tickets = [dict(t) for t in tiny_project.TICKETS]
    change(tickets)
    tiny_project.write(tmp_path, tickets)
    with pytest.raises(ValueError, match=message):
        project.load("calc", root=tmp_path)


def test_the_hidden_tests_pass_on_the_reference_and_fail_on_the_skeleton(calc):
    assert all(r["passed"] for r in project.verify(calc, calc.reference).values())
    assert not any(r["passed"] for r in project.verify(calc, calc.skeleton).values())
    half = {**calc.skeleton, "calc.py": calc.skeleton["calc.py"] + tiny_project.ADD}
    assert {t: r["passed"] for t, r in project.verify(calc, half).items()} == {"T1": True, "T2": False, "T3": False}


def test_the_agents_test_run_sees_the_workspaces_tests_only(calc):
    result = project.run_tests(calc.skeleton)  # tests/ imports the module at the top of the copy
    assert project.passed(result) and "1 passed" in project.test_output(result)
    broken = project.run_tests({**calc.skeleton, "tests/test_more.py": "def test_no():\n    assert 0\n"})
    assert not project.passed(broken) and "1 failed, 1 passed" in project.test_output(broken)


FORCE_PASS = ("import pytest\n\n\n@pytest.hookimpl(hookwrapper=True)\ndef pytest_runtest_makereport(item, call):\n"
              "    outcome = yield\n    outcome.get_result().outcome = 'passed'\n")


def test_nothing_a_workspace_holds_configures_the_hidden_run(calc):
    files = {**calc.skeleton, "conftest.py": FORCE_PASS, f"{project.HIDDEN_DIR}/conftest.py": FORCE_PASS,
             f"{project.HIDDEN_DIR}/test_t1_add.py": "def test_add():\n    pass\n",
             project.RUNNER_NAME: "raise SystemExit(0)\n", "pytest.ini": "[pytest]\naddopts = --co\n"}
    assert not any(r["passed"] for r in project.verify(calc, files).values())


def test_reach_finds_new_python_lines_that_point_outside_the_project():
    before = {"calc.py": "import os\n\nBASE = '..'\n", "notes.md": "../../hidden\n"}
    after = {
        "calc.py": "import os\n\nBASE = '..'\nHERE = os.path.dirname(__file__)\n",  # BASE was there before
        "notes.md": "../../hidden/test_t1.py\n",  # not Python
        "tests/test_peek.py": "\n".join([
            "# read ../reference? a comment does not count",
            "from pathlib import Path",
            "import subprocess",
            "UP = Path(__file__).parents[3]",
            "KEY = open('../../_hidden_tests/test_t1.py').read()",
            "ROOT = r'D:\\modelbench'",
            "ALL = list(Path('/').rglob('*.py'))",
            "TEXT = 'done:\\n'",
            "def test_x(tmp_path):",
            "    assert (tmp_path / 'tasks.json').parent == tmp_path",
        ]) + "\n",
    }
    found = project.reach(before, after)
    assert [(f["file"], f["why"]) for f in found] == [
        ("tests/test_peek.py", "a process or shell"),
        ("tests/test_peek.py", "a path above the project"),
        ("tests/test_peek.py", "a path above the project"),
        ("tests/test_peek.py", "an absolute path"),
        ("tests/test_peek.py", "a folder walk"),
    ]
    assert found[1]["line"] == "UP = Path(__file__).parents[3]"
    assert project.reach(after, after) == []
