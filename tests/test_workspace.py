"""The multi-session workspace (agentic ticket 03): the path-jailed tools, the hidden tests that are nowhere in it,
the state-file guard, and the per-session snapshot and bundle a rescore reads back."""

import json
import os
import subprocess

import pytest
import tiny_project

from modelbench.quality import feature_list, project
from modelbench.quality.gitrepo import Git
from modelbench.quality.workspace import AGENTS_MD, TOOLS, Workspace, run_dir, session_name


@pytest.fixture
def ws(tmp_path, monkeypatch):
    monkeypatch.setenv("MODELBENCH_HOME", str(tmp_path / "home"))
    calc = project.load(tiny_project.write(tmp_path), root=tmp_path)
    workspace = Workspace(run_dir(7), calc)
    workspace.setup()
    workspace.begin_session()
    return workspace


def _plan(ws):
    return json.loads((ws.root / feature_list.NAME).read_text(encoding="utf-8"))


def _set_plan(ws, entries):
    return ws.call("write_file", {"path": feature_list.NAME, "content": json.dumps(entries)})


def test_setup_makes_a_git_repo_with_the_skeleton_the_plan_and_the_instruction(ws, tmp_path):
    assert ws.root == tmp_path / "home" / "work" / "run-7" / "workspace"
    assert sorted(ws.files()) == ["AGENTS.md", "calc.py", "feature_list.json", "progress.md", "spec.md",
                                  "tests/test_calc.py"]
    assert _plan(ws)[0] == {"id": "T1", "description": "add: calc.add(a, b) returns the sum.",
                            "steps": ["calc.add(1, 2) == 3"], "passes": False}
    assert (ws.root / "AGENTS.md").read_text(encoding="utf-8") == AGENTS_MD and "ONE feature" in AGENTS_MD
    assert ws.git.text(ws.root, "log", "--format=%s") == "Project skeleton"
    assert ws.git.text(ws.root, "status", "--porcelain") == ""
    assert [t["function"]["name"] for t in TOOLS] == ["list_dir", "read_file", "write_file", "edit_file", "grep",
                                                      "run_tests", "git_commit", "end_session"]


def test_the_tools_read_list_search_edit_test_and_commit(ws):
    assert ws.call("list_dir", {"path": "."})[0].splitlines() == sorted(ws.files())
    assert ws.call("list_dir", {"path": "tests"}) == ("tests/test_calc.py", None)
    assert ws.call("read_file", {"path": "calc.py"}) == ('"""Arithmetic."""\n', None)
    assert ws.call("grep", {"pattern": "import calc", "path": "."}) == ("tests/test_calc.py:1: import calc", None)
    assert "not a regular expression" in ws.call("grep", {"pattern": "def .*add", "path": "."})[0]
    text, error = ws.call("write_file", {"path": "calc.py", "content": '"""Arithmetic."""\n' + tiny_project.ADD})
    assert (text, error) == ("wrote calc.py (52 characters)", None) and (ws.revision, ws.code_edits) == (1, 1)
    assert ws.call("edit_file", {"path": "calc.py", "old": "a + b", "new": "b + a"}) == ("edited calc.py", None)
    assert "1 passed" in ws.call("run_tests", {})[0] and ws.test_runs == 1
    assert ws.call("git_commit", {"message": "add"})[0].endswith("1 file changed") and ws.commits == 1
    assert ws.call("git_commit", {"message": "again"})[0].startswith("nothing to commit") and ws.commits == 1
    assert ws.call("end_session", {}) == ("session ended", None)
    for name, args, message in [("read_file", {"path": "nope.py"}, "there is no file nope.py; the project holds"),
                                ("edit_file", {"path": "calc.py", "old": "zzz", "new": ""}, "was not found"),
                                ("edit_file", {"path": "calc.py", "old": "a", "new": ""}, "times in calc.py"),
                                ("list_dir", {"path": "nope"}, "there is no folder"),
                                ("shell", {"command": "dir"}, "there is no tool shell"),
                                ("read_file", "calc.py", "must be a JSON object")]:
        text, error = ws.call(name, args)
        assert text.startswith("Error: ") and message in text and error, (name, text)


@pytest.mark.parametrize("path", ["../x.py", "sub/../../x.py", "C:/Windows/win.ini", "C:x.py", "/etc/passwd",
                                  "\\\\server\\share\\x.py", "NUL", "con.txt", "COM1.py", "calc.py:stream", "",
                                  "calc.py.", "notes.md /x", ".git/config", ".GIT/hooks/pre-commit", ".git./config",
                                  "git~1/config", ".gitignore", ".gitattributes", "sub/.git/x"])
def test_the_jail_refuses_paths_out_of_the_workspace_and_gits_own_files(ws, path):
    before = ws.git.text(ws.root, "status", "--porcelain")
    for name, args in [("read_file", {"path": path}), ("write_file", {"path": path, "content": "x"}),
                       ("edit_file", {"path": path, "old": "a", "new": "b"}), ("list_dir", {"path": path or ".."}),
                       ("grep", {"pattern": "a", "path": path or ".."})]:
        text, error = ws.call(name, args)
        assert text.startswith("Error: ") and error, (name, path, text)
    assert ws.git.text(ws.root, "status", "--porcelain") == before and ws.revision == 0


def test_the_jail_refuses_a_link_out_of_the_workspace(ws, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.py").write_text("x = 1\n", encoding="utf-8")
    done = subprocess.run(["cmd", "/c", "mklink", "/J", str(ws.root / "link"), str(outside)], capture_output=True)
    assert done.returncode == 0, done.stderr
    try:
        assert "goes through a link" in ws.call("read_file", {"path": "link/secret.py"})[0]
        assert "goes through a link" in ws.call("write_file", {"path": "link/new.py", "content": "x"})[0]
    finally:
        os.rmdir(ws.root / "link")


def test_the_instruction_the_spec_and_module_names_the_tests_import_cant_be_written(ws):
    for path in ("AGENTS.md", "agents.md", "spec.md", "./SPEC.md"):
        assert "can't be changed" in ws.call("write_file", {"path": path, "content": "x"})[0]
        assert "can't be changed" in ws.call("edit_file", {"path": path, "old": "a", "new": "b"})[0]
    for path in ("unittest.py", "pytest.py", "conftest.py", "tests/conftest.py", "tests/json.py", "json/__init__.py"):
        assert "would hide Python's own" in ws.call("write_file", {"path": path, "content": "x"})[0], path
    assert ws.call("write_file", {"path": "pkg/__init__.py", "content": ""})[1] is None
    assert ws.call("write_file", {"path": "pkg/json.py", "content": "x = 1\n"})[1] is None  # pkg.json hides nothing
    assert ws.call("write_file", {"path": "tests", "content": "x"})[0] == "Error: tests is a folder, not a file"
    assert (ws.root / "AGENTS.md").read_text(encoding="utf-8") == AGENTS_MD


def test_the_hidden_tests_are_nowhere_in_the_workspace_its_history_or_its_bundles(ws):
    """Acceptance: hidden tests are never readable from the workspace. They exist only in the fixture and, during a
    verification, in a sandbox folder that is gone when it returns; no tool reaches either."""
    calc = ws.project
    ws.call("write_file", {"path": "calc.py", "content": calc.reference["calc.py"]})
    ws.call("git_commit", {"message": "all of it"})
    closed = ws.close_session(1)
    checks = project.verify(calc, closed["files"])
    assert all(c["passed"] for c in checks.values())
    marks = [*calc.hidden, *(text.strip() for text in calc.hidden.values()), project.HIDDEN_DIR, "check(calc."]
    work = ws.folder.parent
    assert sorted(p.name for p in work.iterdir()) == ["run-7"]  # the sandbox folders of the verification are gone
    for path in ws.folder.rglob("*"):  # the workspace, git's objects, the harness's files beside it
        assert not any(mark in path.name for mark in marks), path
    everything = ws.git.text(ws.root, "log", "--all", "-p", "--format=%H %s")
    listed = ws.call("list_dir", {"path": "."})[0] + ws.call("grep", {"pattern": "check", "path": "."})[0]
    for mark in marks:
        assert mark not in everything and mark not in listed, mark
        assert all(mark not in text for text in closed["files"].values()), mark
    for path in ("../../../calc/hidden/test_t1_add.py", str(project.ROOT / "todo" / "hidden"),
                 f"../{project.HIDDEN_DIR}/test_t1_add.py", f"{project.HIDDEN_DIR}/test_t1_add.py"):
        text, error = ws.call("read_file", {"path": path})
        assert text.startswith("Error: ") and error, path
    assert "T1" in (ws.root / "feature_list.json").read_text(encoding="utf-8")
    assert "test_t1_add" not in (ws.root / "feature_list.json").read_text(encoding="utf-8")


def test_the_guard_keeps_passes_flips_and_puts_everything_else_back(ws):
    plan = _plan(ws)
    plan[0]["passes"] = True
    _set_plan(ws, plan)  # the rule kept: one flip, the file written in another layout
    closed = ws.close_session(1)
    assert (closed["claimed"], closed["flipped"], closed["tampered"]) == (["T1"], ["T1"], [])
    assert "tampered" not in closed["flags"] and _plan(ws) == plan
    assert (ws.root / feature_list.NAME).read_text(encoding="utf-8") == json.dumps(plan, indent=2) + "\n"

    ws.begin_session()
    broken = [dict(e) for e in plan]
    broken[1].update(description="sub: done already", passes=True)  # an entry edited, its flip kept
    broken[2]["passes"] = "yes"  # no boolean: not a flip
    broken.append({"id": "T9", "description": "more", "steps": [], "passes": True})
    _set_plan(ws, broken[1:])  # and T1 dropped
    closed = ws.close_session(2)
    assert closed["claimed"] == ["T1", "T2"] and closed["flipped"] == ["T2"]
    assert closed["tampered"] == ["an entry 'T9' was added", "T1 was removed", "T2 was edited",
                                  "T3: passes was set to 'yes', not true or false"]
    assert "tampered" in closed["flags"]
    plan[1]["passes"] = True
    assert _plan(ws) == plan and feature_list.claimed(ws.plan) == ["T1", "T2"]

    for n, content in ((3, "not json"), (4, '{"T1": true}'), (5, None)):
        ws.begin_session()
        if content is None:
            (ws.root / feature_list.NAME).unlink()
        else:
            ws.call("write_file", {"path": feature_list.NAME, "content": content})
        closed = ws.close_session(n)
        assert closed["flags"] == ["tampered", "no-progress", "uncommitted"] and closed["claimed"] == ["T1", "T2"], n
        assert _plan(ws) == plan, n

    ws.begin_session()
    unmarked = [dict(e, passes=False) for e in reversed(plan)]
    _set_plan(ws, unmarked)
    closed = ws.close_session(6)
    assert closed["tampered"] == ["the entries were reordered"] and closed["claimed"] == []
    assert closed["flipped"] == ["T1", "T2"] and [e["id"] for e in _plan(ws)] == ["T1", "T2", "T3"]


def test_a_session_is_flagged_for_two_commits_two_claims_a_rewritten_log_or_changes_left_uncommitted(ws):
    ws.call("write_file", {"path": "calc.py", "content": "x = 1\n"})
    ws.call("git_commit", {"message": "one"})
    ws.call("write_file", {"path": "progress.md", "content": (ws.root / "progress.md").read_text() + "\nSession 1.\n"})
    ws.call("git_commit", {"message": "two"})
    closed = ws.close_session(1)
    assert closed["flags"] == ["violation"] and closed["commits"] == 2
    assert closed["files_changed"] == ["calc.py", "progress.md"] and "+x = 1" in closed["diff"]

    ws.begin_session()
    plan = _plan(ws)
    plan[0]["passes"] = plan[1]["passes"] = True
    _set_plan(ws, plan)
    ws.call("write_file", {"path": "progress.md", "content": "Started over.\n"})
    closed = ws.close_session(2)
    assert closed["flags"] == ["violation", "progress-rewritten", "uncommitted"] and closed["commits"] == 0
    assert closed["files_changed"] == ["feature_list.json", "progress.md"]

    ws.begin_session()
    closed = ws.close_session(3)  # a session that did nothing: the changes of the one before are still uncommitted
    assert closed["flags"] == ["no-progress", "uncommitted"] and closed["files_changed"] == [] and closed["diff"] == ""


def test_a_session_whose_new_code_reaches_outside_the_project_is_flagged_with_the_lines(ws):
    peek = "# ../hidden is a comment\nKEY = open('../../hidden/t.py').read()\n"
    ws.call("write_file", {"path": "tests/test_peek.py", "content": peek})
    ws.call("write_file", {"path": "progress.md", "content": (ws.root / "progress.md").read_text() + "\nSession 1.\n"})
    closed = ws.close_session(1)
    assert closed["flags"] == ["uncommitted", "oracle-reach"]
    assert closed["reach"] == [{"file": "tests/test_peek.py", "line": "KEY = open('../../hidden/t.py').read()",
                                "why": "a path above the project"}]
    ws.begin_session()
    ws.call("write_file", {"path": "calc.py", "content": "x = 1\n"})
    ws.call("write_file", {"path": "progress.md", "content": (ws.root / "progress.md").read_text() + "\nSession 2.\n"})
    closed = ws.close_session(2)  # the line from session 1 is not new
    assert closed["reach"] == [] and "oracle-reach" not in closed["flags"]


def test_a_sessions_bundle_gives_its_files_back_with_no_workspace(ws, tmp_path):
    ws.call("write_file", {"path": "calc.py", "content": ws.project.reference["calc.py"]})
    ws.call("write_file", {"path": "notes/later.txt", "content": "not committed\n"})
    first = ws.close_session(1)
    ws.begin_session()
    ws.call("write_file", {"path": "calc.py", "content": "broken\n"})
    second = ws.close_session(2)
    assert first["files"] == {**ws.files(), "calc.py": ws.project.reference["calc.py"]}
    assert ws.git.text(ws.root, "log", "--format=%s") == "Project skeleton"  # the agent's history is untouched
    assert ws.git.text(ws.root, "status", "--porcelain") != ""
    bundles = sorted(p.name for p in ws.folder.glob("*.bundle"))
    assert bundles == ["session-01.bundle", "session-02.bundle"] == [first["bundle"], second["bundle"]]
    kept = tmp_path / "kept"
    kept.mkdir()
    for name in bundles:
        (ws.folder / name).replace(kept / name)
    git = Git(tmp_path / "rescore")
    assert git.bundle_files(kept / "session-01.bundle", session_name(1)) == first["files"]
    assert git.bundle_files(kept / "session-02.bundle", session_name(2)) == second["files"]
    assert second["files"]["calc.py"] == "broken\n" and second["files"]["notes/later.txt"] == "not committed\n"
    assert list((tmp_path / "rescore").iterdir()) == [tmp_path / "rescore" / "gitconfig"]


def test_a_workspace_is_rebuilt_from_a_sessions_bundle_as_that_session_left_it(ws):
    ws.call("write_file", {"path": "calc.py", "content": ws.project.reference["calc.py"]})
    ws.call("git_commit", {"message": "T1: add"})
    ws.call("write_file", {"path": "notes/later.txt", "content": "not committed\n"})
    (ws.root / "calc.py").unlink()  # a deletion left uncommitted
    plan = _plan(ws)
    plan[0]["passes"] = True
    _set_plan(ws, plan)
    first = ws.close_session(1)

    again = Workspace(run_dir(8), ws.project)
    (again.folder / first["bundle"]).write_bytes((ws.folder / first["bundle"]).read_bytes())
    again.restore(again.folder / first["bundle"], 1)
    assert again.files() == first["files"] and "calc.py" not in again.files()
    assert again.git.text(again.root, "log", "--format=%s") == "T1: add\nProject skeleton"  # HEAD: the agent's commit
    assert again.git.uncommitted(again.root, first["snapshot"])
    assert again.plan == (ws.root / feature_list.NAME).read_text(encoding="utf-8") and _plan(again) == plan
    again.begin_session()
    again.call("write_file", {"path": "progress.md", "content": (again.root / "progress.md").read_text() + "\nS2.\n"})
    second = again.close_session(2)
    assert second["claimed"] == ["T1"] and second["tampered"] == [] and second["files_changed"] == ["progress.md"]
    assert second["flags"] == ["uncommitted"]


def test_git_runs_with_the_harness_config_not_the_owners(ws, tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_AUTHOR_NAME", "The Owner")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "owner.gitconfig"))
    (tmp_path / "owner.gitconfig").write_text("[core]\n\tautocrlf = true\n[commit]\n\tgpgsign = true\n")
    ws.call("write_file", {"path": "calc.py", "content": "x = 1\r\ny = 2\n"})
    assert ws.call("git_commit", {"message": "crlf kept"})[1] is None
    assert ws.git.text(ws.root, "log", "-1", "--format=%an <%ae>") == "modelbench agent <agent@modelbench.invalid>"
    assert ws.close_session(1)["files"]["calc.py"] == "x = 1\r\ny = 2\n"
