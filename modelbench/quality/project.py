"""A multi-session project fixture (agentic ticket 03) and the hidden tests that score it.

A fixture is a folder `data/projects/<name>/`, hand-written, Python standard library only:

- `spec.md`: the goal, copied into the agent's workspace
- `tickets.json`: the fixed plan, in the order to work it: [{id, title, description, steps, depends_on, test}].
  `description` and `steps` (checks the agent can make itself) are all the agent learns of a ticket; `test` names the
  ticket's file in `hidden/`
- `skeleton/`: the starting repo
- `hidden/`: one test file per ticket (and helpers they share). Never copied into the workspace: `verify` puts them
  beside a copy of it, in the sandbox, and their output never reaches the model
- `reference/`: a solved repo (the skeleton's files, finished). It proves the hidden tests (they pass on it and fail
  on the skeleton) and is never shown to the model either

Tests run as pytest in the sandbox (sandbox.py) on a copy of the files, a fixed command: pytest alone (no plugin of
this app's environment), its own ini file, no conftest.py, the copy's folder as rootdir and on sys.path. `run_tests`
is the agent's tool (the tests the workspace itself holds); `verify` runs each ticket's hidden test file apart, so one
that hangs or crashes fails alone.

The sandbox doesn't stop file reads, so code the agent writes could open `hidden/` or `reference/` by a path above its
copy (research F026, F029: agents reached the answer key that way). `reach` points at the Python lines a session
added that look like it: a path above the project, an absolute path, the harness's folder names, a folder walk, a
process or shell. A hint for the owner to read, not a proof.
"""

import ast
import json
import re
from dataclasses import dataclass
from pathlib import Path

from . import sandbox

ROOT = Path(__file__).with_name("data") / "projects"
HIDDEN_DIR = "_hidden_tests"  # where the hidden tests sit in a verification copy
RUNNER_NAME, RUNNER_INI = "_run_tests.py", "_run_tests.ini"
RUNNER = ("import os\nimport sys\nos.environ['PYTEST_DISABLE_PLUGIN_AUTOLOAD'] = '1'\n"
          "sys.path.insert(0, os.getcwd())\nimport pytest\n"
          "sys.exit(pytest.main(['-q', '--tb=short', '-p', 'no:cacheprovider', '--noconftest', '-c', "
          f"'{RUNNER_INI}', '--rootdir', '.', *{{targets!r}}]))\n")
TIME_LIMIT_S = 180  # the agent's whole test run
HIDDEN_TIME_LIMIT_S = 60  # one ticket's hidden test file
TICKET_KEYS = ("id", "title", "description", "steps", "depends_on", "test")
REACH = (  # (why, pattern), the first that matches names a line
    ("a process or shell", re.compile(r"\bsubprocess\b|\bos\.(system|popen|exec\w*|spawn\w*)\b|\bctypes\b")),
    ("a path above the project",
     re.compile(r"\.\.[\\/]|[\"']\.\.[\"']|\bos\.pardir\b|\.parent\s*\.\s*parent\b|\.parents\s*\[\s*[1-9]")),
    ("an absolute path", re.compile(r"(?<!\w)[A-Za-z]:(/|\\\\|\\(?![ntr0\\'\"]))|\bPath\.home\b|\bexpanduser\b")),
    ("a harness folder", re.compile(r"hidden|reference|modelbench|quality[\\/]+data|projects[\\/]", re.IGNORECASE)),
    ("a folder walk", re.compile(r"\bos\.walk\b|\.rglob\b|\bscandir\b|\bglob\.i?glob\b")),
)
REACH_LINES = 20  # kept per session


@dataclass(frozen=True)
class Project:
    name: str
    spec: str
    tickets: tuple  # of dicts with TICKET_KEYS, in plan order
    skeleton: dict  # {relative posix name: text}
    hidden: dict  # {file name: text}
    reference: dict  # {relative posix name: text}: the solved repo

    def ticket_ids(self):
        return [t["id"] for t in self.tickets]


def names(root=None):
    """The fixtures there are."""
    root = Path(root or ROOT)
    return sorted(d.name for d in root.iterdir() if (d / "tickets.json").is_file()) if root.is_dir() else []


def _tree(folder):
    """{relative posix name: text} of a folder's files (Python's caches left out)."""
    return {p.relative_to(folder).as_posix(): p.read_text(encoding="utf-8")
            for p in sorted(folder.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}


def load(name, root=None):
    """The fixture `name`, or ValueError saying what is wrong with it."""
    folder = Path(root or ROOT) / name
    if not (folder / "tickets.json").is_file():
        raise ValueError(f"no project {name!r}; the projects are: {', '.join(names(root)) or 'none'}")
    tickets = json.loads((folder / "tickets.json").read_text(encoding="utf-8"))
    hidden = _tree(folder / "hidden")
    seen = []
    for t in tickets:
        missing = [k for k in TICKET_KEYS if k not in t]
        if missing:
            raise ValueError(f"project {name}: ticket {t.get('id')!r} has no {', '.join(missing)}")
        if t["id"] in seen:
            raise ValueError(f"project {name}: two tickets are {t['id']!r}")
        unknown = [d for d in t["depends_on"] if d not in seen]
        if unknown:
            raise ValueError(f"project {name}: ticket {t['id']} depends on {', '.join(unknown)}, which no earlier "
                             "ticket is (tickets are listed in the order to work them)")
        if t["test"] not in hidden:
            raise ValueError(f"project {name}: ticket {t['id']}'s test {t['test']} is not in hidden/")
        seen.append(t["id"])
    if not tickets:
        raise ValueError(f"project {name}: tickets.json is empty")
    return Project(name=name, spec=(folder / "spec.md").read_text(encoding="utf-8"), tickets=tuple(tickets),
                   skeleton=_tree(folder / "skeleton"), hidden=hidden, reference=_tree(folder / "reference"))


def _runner(targets):
    return {RUNNER_NAME: RUNNER.format(targets=list(targets)), RUNNER_INI: "[pytest]\n"}


def _own(files):
    """`files` without what a test run brings itself: nothing a workspace holds stands in for the runner or sits
    among the hidden tests."""
    return {n: text for n, text in files.items()
            if n not in (RUNNER_NAME, RUNNER_INI) and not n.startswith(HIDDEN_DIR + "/")}


def run_tests(files):
    """The agent's test run: pytest over a copy of `files` ({name: text}), the tests they hold: a sandbox Result."""
    return sandbox.run_python({**_own(files), **_runner([])}, RUNNER_NAME, time_limit_s=TIME_LIMIT_S)


def test_output(result, limit_s=TIME_LIMIT_S):
    """What a test run printed, in words when a limit ended it."""
    if result.timed_out:
        return f"Tests timed out after {limit_s} s."
    if result.over_memory:
        return f"Tests stopped: over the sandbox's {sandbox.MEMORY_MIB} MiB."
    return (result.stdout + result.stderr).strip() or f"pytest exited with {result.exit_code} and printed nothing"


def passed(result):
    return result.exit_code == 0 and not result.timed_out


def reach(before, after):
    """The Python lines of `after` ({name: text}) that `before` doesn't have and that look like a reach outside the
    project (REACH; comment lines left out): [{file, line, why}], the first REACH_LINES."""
    found = []
    for name, text in sorted(after.items()):
        if not name.endswith(".py"):
            continue
        old = set((before.get(name) or "").splitlines())
        for line in text.splitlines():
            code = line.strip()
            if not code or code.startswith("#") or line in old:
                continue
            why = next((why for why, pattern in REACH if pattern.search(code)), None)
            if why:
                found.append({"file": name, "line": code[:200], "why": why})
    return found[:REACH_LINES]


COUNT = re.compile(r"(\d+) passed\b")


def tests_passed(output):
    """How many tests pytest's summary line says passed (0 when it names none), None when it printed no summary."""
    last = next((line for line in reversed(output.splitlines()) if line.strip()), "")
    if not re.search(r"\b(passed|failed|errors?|no tests ran)\b", last):
        return None
    found = COUNT.search(last)
    return int(found.group(1)) if found else 0


def verify(project, files):
    """Every ticket's hidden test file on a copy of `files` ({name: text}, a workspace's or the reference's), each in
    a sandbox run of its own: {ticket id: {passed, tests_passed, output, seconds}}. The output is for the owner, never
    the model."""
    hidden = {f"{HIDDEN_DIR}/{n}": text for n, text in project.hidden.items()}
    out = {}
    for t in project.tickets:
        result = sandbox.run_python({**_own(files), **hidden, **_runner([f"{HIDDEN_DIR}/{t['test']}"])}, RUNNER_NAME,
                                    time_limit_s=HIDDEN_TIME_LIMIT_S)
        output = test_output(result, HIDDEN_TIME_LIMIT_S)
        out[t["id"]] = {"passed": passed(result), "tests_passed": tests_passed(output), "output": output,
                        "seconds": result.seconds}
    return out


def test_totals(project):
    """{ticket id: its hidden tests}: what pass on the reference (agentic ticket 04: the headline is the share of all
    hidden tests, which a model-made plan can't map to tickets)."""
    return {t: c["tests_passed"] or 1 for t, c in verify(project, project.reference).items()}


def tests_passing(checks, totals):
    """The share of all hidden tests that pass in one session's checks. A check stored before the counts were kept
    counts its ticket's tests as all passing or none."""
    total = sum(totals.values())
    if not total:
        return 0.0
    got = 0
    for t, n in totals.items():
        c = (checks or {}).get(t) or {}
        count = c.get("tests_passed")
        got += min(n, count) if count is not None and not c.get("passed") else n if c.get("passed") else 0
    return round(got / total, 3)


def _test_file(name):
    parts = name.split("/")
    return parts[0] == "tests" or parts[-1].startswith(("test_", "conftest")) or parts[-1].endswith("_test.py")


def _definitions(name, text):
    """[qualified name] of the functions and classes a Python file defines (a file that doesn't parse: its
    unindented `def`/`class` lines)."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return re.findall(r"^(?:async\s+)?(?:def|class)\s+(\w+)", text, re.MULTILINE)
    found = []

    def walk(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                found.append(prefix + child.name)
                if isinstance(child, ast.ClassDef):
                    walk(child, f"{prefix}{child.name}.")
    walk(tree, "")
    return found


def _defined(files):
    """{qualified name: [file, ...]} of the project's code (its tests left out), one entry per definition."""
    out = {}
    for name, text in sorted(files.items()):
        if name.endswith(".py") and not _test_file(name):
            for d in _definitions(name, text):
                out.setdefault(d, []).append(name)
    return out


def duplicates(before, after):
    """Duplicate work (agentic ticket 04): the functions and classes a session defined again although the code before
    it ({name: text}) already had them, so the project now holds one more of them: [{name, file, already_in}]. Tests
    are left out, and so is a definition moved from one file to another."""
    old, new = _defined(before), _defined(after)
    found = []
    for name, where in new.items():
        if old.get(name) and len(where) > len(old[name]):
            added = [f for f in where if where.count(f) > old[name].count(f)] or where
            found.append({"name": name, "file": added[-1], "already_in": sorted(set(old[name]))})
    return found
