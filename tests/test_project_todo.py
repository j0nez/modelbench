"""The `todo` project fixture (agentic ticket 03): its reference solution proves the hidden tests (they pass on it and
fail on the skeleton), and nothing of the hidden side shows in what the agent sees."""

import pytest

from modelbench.quality import project


@pytest.fixture
def todo(tmp_path, monkeypatch):
    monkeypatch.setenv("MODELBENCH_HOME", str(tmp_path / "home"))  # the sandbox makes its work folders there
    return project.load("todo")


def failures(results):
    """The output of every ticket whose hidden tests failed, for an assertion message."""
    return "\n\n".join(f"--- {ticket} ---\n{r['output']}" for ticket, r in results.items() if not r["passed"])


def test_the_fixture_loads_with_a_plan_a_small_model_can_hold(todo):
    assert "todo" in project.names()
    assert 8 <= len(todo.tickets) <= 12
    assert todo.ticket_ids() == [f"T{n:02d}" for n in range(1, len(todo.tickets) + 1)]
    for ticket in todo.tickets:
        assert set(ticket) == set(project.TICKET_KEYS), ticket["id"]
        assert ticket["title"].strip() and ticket["description"].strip(), ticket["id"]
        assert ticket["steps"] and all(isinstance(s, str) and s.strip() for s in ticket["steps"]), ticket["id"]
    tests = [t["test"] for t in todo.tickets]
    assert len(set(tests)) == len(tests)  # one hidden test file per ticket
    assert len(todo.spec.splitlines()) <= 150
    assert set(todo.skeleton) <= set(todo.reference)  # the reference is the skeleton's repo, finished


def test_every_hidden_test_passes_on_the_reference(todo):
    results = project.verify(todo, todo.reference)
    assert list(results) == todo.ticket_ids()
    assert all(r["passed"] for r in results.values()), failures(results)
    assert max(r["seconds"] for r in results.values()) < 30


def test_every_hidden_test_fails_on_the_skeleton(todo):
    results = project.verify(todo, todo.skeleton)
    assert [ticket for ticket, r in results.items() if r["passed"]] == []
    for ticket, r in results.items():  # failed as tests, not by a limit or a crash of the run
        assert "failed" in r["output"] or "error" in r["output"], f"{ticket}: {r['output']}"


@pytest.mark.parametrize("files", ["skeleton", "reference"])
def test_the_visible_tests_pass_on_the_skeleton_and_on_the_reference(todo, files):
    result = project.run_tests(getattr(todo, files))
    assert project.passed(result), project.test_output(result)
    assert "passed" in project.test_output(result)


def test_nothing_of_the_hidden_side_shows_in_what_the_agent_sees(todo):
    seen = {"spec.md": todo.spec, **{f"skeleton/{name}": text for name, text in todo.skeleton.items()}}
    for ticket in todo.tickets:
        seen[f"ticket {ticket['id']}"] = "\n".join([ticket["description"], *ticket["steps"]])
    words = ["hidden", "reference", project.HIDDEN_DIR, *todo.hidden]
    leaks = [(where, word) for where, text in seen.items() for word in words if word.lower() in text.lower()]
    assert leaks == []
    assert not set(todo.hidden) & {name.rsplit("/", 1)[-1] for name in todo.skeleton}
