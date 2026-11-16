"""Edit-and-test (agentic ticket 02): Exercism's Python practice exercises, which Aider's edit leaderboard scores
(`exercism.python`, 133 exercises). The model gets an exercise's instructions, edits its stub with tools, runs the
tests, sees the failures and tries again.

- Data: exercism/python's `exercises/practice` at commit RELEASE (the last before 2023-06-01, when it held the 133
  exercises Aider's first benchmark ran; MIT), fetched by `modelbench fetch-data` into
  `<MODELBENCH_HOME>/datasets/exercism/python/<slug>/`, unchanged. An exercise's `.meta/config.json` names its
  solution and test files; `.meta/example.py` (the reference solution) never reaches the model.
- Prompt: Aider's benchmark prompt: the exercise's introduction, instructions and appendix, then its addendum
  naming the files to change; a failed test run is answered with the output and Aider's `test_failures` note.
- Tools, path-jailed to the exercise's own work directory (spec decision 2): `read_file`, `write_file`, `edit_file`
  (search/replace), `run_tests`, `end_session`. `edit_format` decides which edit tools there are: `whole` (the model
  rewrites a file with `write_file`, no `edit_file`) or `search-replace` (`edit_file`; `write_file` only makes new
  files). A refused path, a lost edit (`old` not found, or found more than once) or a test file written to is an
  error the model reads, never a crash.
- Tests: pytest on the solution files and pristine copies of the test files (the model cannot change what it is
  scored on), in the sandbox (sandbox.py), a fixed command, Aider's 3 minutes.
- Attempts: each `run_tests` is one; pass@1 is the first, pass@2 passes by the second (Aider's `pass_rate_2`). The
  session ends when the tests pass or the attempts are used up. A session that ends otherwise with files the tests
  have not seen yet gets one more run by the harness, while attempts remain.
- Score: every attempt's stored files run again (`check`), so `rescore` needs no model; the value is whether any
  attempt passed.
"""

import difflib
import json
import re
import shutil
import sys
import time
import uuid
from functools import cache
from pathlib import Path, PureWindowsPath

from . import recall, sandbox

# exercism/python, the last commit before 2023-06-01: 133 practice exercises, as Aider's edit leaderboard
RELEASE = "cb75dfa7dfb936f75dbd44bffdc08767ecf42054"
SHA256 = "167427304e1509d14fb1b2de14471d5f23c616b93233c6a7a8c4c3ae9f588ddf"  # GitHub's zip of that commit
URL = f"https://codeload.github.com/exercism/python/zip/{RELEASE}"
TESTS = {"exercism.python": "python"}
EDIT_FORMATS = ("whole", "search-replace")
TIME_LIMIT_S = 180  # per test run (Aider's run_unit_tests)
# beer-song, the longest exercise: 31,219 characters of instructions, stub and tests, at 3 characters a token
LONGEST_EXERCISE_TOKENS = 10_500
# pytest alone: no third-party plugins of this app's environment (langsmith's, inspect's) loaded into the run
RUNNER = ("import os\nimport sys\nos.environ['PYTEST_DISABLE_PLUGIN_AUTOLOAD'] = '1'\nimport pytest\n"
          "sys.exit(pytest.main(['-q', '--tb=short', '-p', 'no:cacheprovider', '--noconftest', '-c', "
          "'_run_tests.ini', '--rootdir', '.']))\n")
RUNNER_NAME = "_run_tests.py"
# its own ini file, no conftest.py and the run's folder as rootdir: nothing the model writes configures pytest
RUNNER_FILES = {RUNNER_NAME: RUNNER, "_run_tests.ini": "[pytest]\n"}
RESERVED = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$", *(f"COM{i}" for i in range(1, 10)),
            *(f"LPT{i}" for i in range(1, 10))}

SYSTEM = ("You are an expert Python programmer working on an exercise in a folder of its own. Use the tools to read "
          "and change the files, then call run_tests to check your work. The tests are correct: change the code, "
          "never the tests. When you are done, call end_session.")
# benchmark/prompts.py of Aider-AI/aider
ADDENDUM = """
####

Use the above instructions to modify the supplied files: {file_list}
Don't change the names of existing functions or classes, as they may be referenced from other code like unit tests, etc.
Only use standard libraries, don't suggest installing any packages.
"""
TEST_FAILURES = """
####

See the testing errors above.
The tests are correct, don't try and change them.
Fix the code in {file_list} to resolve the errors.
"""


def folder():
    return recall.datasets_dir() / "exercism" / "python"


@cache
def _exercises(root):
    out = {}
    for d in sorted(Path(root).iterdir()):
        config = d / ".meta" / "config.json"
        if not config.exists():
            continue
        files = json.loads(config.read_text(encoding="utf-8"))["files"]
        docs = [d / ".docs" / n for n in ("introduction.md", "instructions.md", "instructions.append.md")]
        # every file the exercise's folder holds for the model: its stub, tests and helpers (paasio's test_utils.py)
        given = {p.name: p.read_text(encoding="utf-8") for p in sorted(d.iterdir()) if p.is_file()
                 and not p.name.startswith(".")}
        out[d.name] = {"slug": d.name, "solution": files["solution"], "test": files["test"], "files": given,
                       "instructions": "".join(p.read_text(encoding="utf-8") for p in docs if p.exists())}
    return out


def exercises():
    """{slug: {slug, solution, test, files, instructions}} of the fetched exercises, by name."""
    root = folder()
    if not root.exists():
        raise recall.MissingData(f"{root} is missing: run `modelbench fetch-data` once")
    return _exercises(str(root))


def prompt(exercise):
    return exercise["instructions"] + ADDENDUM.format(file_list=" ".join(exercise["solution"]))


def samples(test):
    return [{"id": slug, "test": test, "tools": [],
             "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt(e)}],
             "target": {"kind": "exercism", "exercise": slug}}
            for slug, e in exercises().items()]


def _tool(name, description, **params):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": {k: {"type": "string", "description": v}
                                                        for k, v in params.items()},
                       "required": list(params)}}}


def tools(edit_format):
    """The OpenAI tool schemas an edit format offers."""
    path = "a file in the exercise folder, relative to it, e.g. two_fer.py"
    write = (_tool("write_file", "Write a whole file: its complete new content replaces what is there.", path=path,
                   content="the file's complete content")
             if edit_format == "whole" else
             _tool("write_file", "Create a new file. An existing file is changed with edit_file.", path=path,
                   content="the new file's content"))
    out = [_tool("read_file", "Read a file of the exercise folder.", path=path), write]
    if edit_format == "search-replace":
        out.append(_tool("edit_file", "Replace one piece of a file: `old` must appear in the file exactly once, "
                         "character for character; include enough lines around the change to make it unique.",
                         path=path, old="the exact text to replace", new="the text to put in its place"))
    return [*out, _tool("run_tests", "Run the exercise's tests and see their output."),
            _tool("end_session", "End the session: you are done.")]


class ToolError(Exception):
    """A tool call the model got wrong: its message goes back to the model."""


def jailed(root, path):
    """`path` under `root`, or ToolError: absolute paths, drive letters, `..`, streams, reserved device names and
    links out are refused."""
    if not isinstance(path, str) or not path.strip():
        raise ToolError("path is empty: give a file name relative to the exercise folder, e.g. two_fer.py")
    pure = PureWindowsPath(path.strip())
    if pure.drive or pure.root:
        raise ToolError(f"{path!r} is absolute: give a path relative to the exercise folder, e.g. two_fer.py")
    parts = [p for p in pure.parts if p != "."]
    if not parts:
        raise ToolError(f"{path!r} is the folder itself, not a file")
    for part in parts:
        if part == "..":
            raise ToolError(f"{path!r} leaves the exercise folder: '..' is not allowed")
        if ":" in part:
            raise ToolError(f"{path!r}: ':' is not allowed in a file name")
        if part.split(".")[0].rstrip(" ").upper() in RESERVED:
            raise ToolError(f"{path!r}: {part} is a reserved device name on Windows")
    full = Path(root).joinpath(*parts)
    for p in [full, *full.parents]:
        if p == Path(root):
            break
        if p.is_symlink() or p.is_junction():
            raise ToolError(f"{path!r} goes through a link, which is not allowed")
    if not full.resolve().is_relative_to(Path(root).resolve()):
        raise ToolError(f"{path!r} leaves the exercise folder")
    return full


def run_tests(exercise, files):
    """pytest on `files` ({name: text}, the solution's side) with the exercise's pristine tests: a sandbox Result."""
    tests = {n: exercise["files"][n] for n in exercise["test"]}
    return sandbox.run_python({**files, **tests, **RUNNER_FILES}, RUNNER_NAME, time_limit_s=TIME_LIMIT_S)


def test_output(result):
    """What the model reads of a test run."""
    if result.timed_out:
        return f"Tests timed out after {TIME_LIMIT_S} s."
    if result.over_memory:
        return f"Tests stopped: over the sandbox's {sandbox.MEMORY_MIB} MiB."
    return (result.stdout + result.stderr).strip() or f"pytest exited with {result.exit_code} and printed nothing"


def passed(result):
    return result.exit_code == 0 and not result.timed_out


def diff(before, after):
    """A unified diff of two {name: text} file sets."""
    out = []
    for name in sorted(set(before) | set(after)):
        out += difflib.unified_diff((before.get(name) or "").splitlines(keepends=True),
                                    (after.get(name) or "").splitlines(keepends=True), f"a/{name}", f"b/{name}")
    return "".join(out)


class Workspace:
    """An exercise's work directory and the tools on it; use as a context manager (the directory goes on exit)."""

    def __init__(self, exercise, edit_format):
        self.exercise, self.edit_format = exercise, edit_format
        self.root = sandbox.work_root() / f"edit-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
        self.root.mkdir(parents=True)
        for name, text in exercise["files"].items():
            (self.root / name).write_text(text, encoding="utf-8", newline="\n")
        self.attempts, self.edit_errors = [], 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        shutil.rmtree(self.root, ignore_errors=True)

    def files(self):
        """The solution's side of the folder: every file but the tests, {relative name: text}."""
        tests = set(self.exercise["test"])
        return {p.relative_to(self.root).as_posix(): p.read_text(encoding="utf-8", errors="replace")
                for p in sorted(self.root.rglob("*")) if p.is_file() and p.name not in tests}

    def _writable(self, path):
        full = jailed(self.root, path)
        if full.name in self.exercise["test"] or full.name in RUNNER_FILES:
            raise ToolError(f"{path} is a test file: the tests are correct and can't be changed")
        module = full.name.split(".")[0]
        if not full.exists() and (module in sys.stdlib_module_names or module in ("pytest", "_pytest", "conftest")):
            # the tests import stdlib modules (unittest) and pytest: a file of that name would replace them
            raise ToolError(f"{path} would hide Python's own {module} module: choose another name")
        return full

    def read_file(self, path):
        full = jailed(self.root, path)
        if not full.is_file():
            names = ", ".join(sorted(p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file()))
            raise ToolError(f"there is no file {path}; the folder holds: {names}")
        return full.read_text(encoding="utf-8", errors="replace")

    def write_file(self, path, content):
        full = self._writable(path)
        if not isinstance(content, str):
            raise ToolError("content must be the file's text")
        if self.edit_format == "search-replace" and full.exists():
            raise ToolError(f"{path} exists: change it with edit_file")
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(content, encoding="utf-8", newline="\n")
        return f"wrote {path} ({len(content)} characters)"

    def edit_file(self, path, old, new):
        full = self._writable(path)
        if not full.is_file():
            raise ToolError(f"there is no file {path} to edit")
        text = full.read_text(encoding="utf-8", errors="replace")
        count = text.count(old) if old else 0
        if count != 1:
            self.edit_errors += 1
            raise ToolError(f"the old text was not found in {path}: it must match the file exactly, read the file "
                            "and copy it" if count == 0 else
                            f"the old text was found {count} times in {path}: include more lines to make it unique")
        full.write_text(text.replace(old, new or ""), encoding="utf-8", newline="\n")
        return f"edited {path}"

    def run_tests(self, by="model"):
        """One attempt: the folder's files tested; (passed, what the model reads)."""
        files = self.files()
        result = run_tests(self.exercise, files)
        output = test_output(result)
        before = self.attempts[-1]["files"] if self.attempts else {n: self.exercise["files"][n]
                                                                    for n in self.exercise["solution"]}
        self.attempts.append({"by": by, "passed": passed(result), "files": files, "diff": diff(before, files),
                              "output": output, "seconds": result.seconds})
        return passed(result), output

    def call(self, name, args):
        """Run one tool call: (the text the model reads, error or None)."""
        try:
            if not isinstance(args, dict):
                raise ToolError("the arguments must be a JSON object")
            if name == "read_file":
                return self.read_file(args.get("path")), None
            if name == "write_file":
                return self.write_file(args.get("path"), args.get("content")), None
            if name == "edit_file" and self.edit_format == "search-replace":
                return self.edit_file(args.get("path"), args.get("old"), args.get("new")), None
            if name == "run_tests":
                ok, output = self.run_tests()
                return (output if ok else output + TEST_FAILURES.format(
                    file_list=" ".join(self.exercise["solution"]))), None
            if name == "end_session":
                return "session ended", None
            raise ToolError(f"there is no tool {name}")
        except ToolError as exc:
            return f"Error: {exc}", str(exc)
        except OSError as exc:  # a name Windows refuses for a reason the jail doesn't know
            return f"Error: {exc.strerror or exc}", str(exc)

    def untested(self):
        """Whether the files changed since the last test run (or none ran)."""
        return not self.attempts or self.attempts[-1]["files"] != self.files()


def check(target, output):
    """(value, passed, explanation, metrics): every attempt's stored files tested again, with no model."""
    exercise = exercises()[target["exercise"]]
    attempts = output.get("attempts") or []
    results = [passed(run_tests(exercise, a["files"])) for a in attempts]
    steps = output.get("steps") or []
    metrics = {"pass_1": bool(results[:1] and results[0]), "pass_2": any(results[:2]), "attempts": len(results),
               "tool_errors": sum(1 for s in steps if s.get("error")), "edit_errors": output.get("edit_errors", 0)}
    if not results:
        return 0.0, False, "no test run: the session ended before any file was tested", metrics
    first = next((i for i, ok in enumerate(results) if ok), None)
    why = (f"passes on attempt {first + 1} of {len(results)}" if first is not None else
           f"fails all {len(results)} attempts")
    return float(first is not None), first is not None, why, metrics


CONTEXT_FULL = re.compile(r"exceed|context (size|length|window)|too long|n_ctx", re.I)


def context_full(exc):
    """Whether a failed request says the prompt no longer fits the context (llama.cpp's exceed_context_size_error)."""
    return bool(CONTEXT_FULL.search(str(exc)))
