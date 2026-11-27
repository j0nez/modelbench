"""Workflows (benchmarking ticket 22): the steps from an idea to the end product, with the tools the agent gets.

A workflow is `<home>/workflows/<name>/workflow.toml`: name, version, description, steps, tools (library tool names
every trial of it gets ticked), and a time limit (`time_limit_s`, 0 for none; the library's is 2 h, ticket 34: the
trial stops there with the end "time"; the time a loop is paused does not count). The library (`library/workflows`)
seeds the ones the home lacks. A trial keeps the copy it ran with; the editor (ticket 28) writes new versions
(`save`). Step kinds:

- `omp-session`: one omp session in goal mode with its `goal` text (ticket 22).
- `session` (ticket 28): one omp session in the TUI with a first message `prompt`, the omp `tools` it gets (default
  `read, write, edit, bash`), a turn budget `max_turns` (0 for none: the session is ended after that many assistant
  messages) and its `stop` condition: `turn` (the first message's turn is over, the plain session of `loop.ps1`) or
  `goal` (omp's goal mode, the prompt is the goal, the session is over at `goal-completed`). `trial_session` ends it.
- `loop` (ticket 28): `body`, a list of session steps, run round after round until one of the `until` conditions
  holds: `{kind = "sessions", n}` (n sessions run), `{kind = "no-open"}` (no `- [ ]` line left in `task_file`),
  `{kind = "no-commit", n}` (n sessions in a row left the workspace as it was) and `{kind = "gate"}` (the brief's gate
  passes); `sessions` and `no-commit` are looked at after every session, `no-open` and `gate` when a round is over
  (a review in the body follows its work session). `first_prompt` (named `first_name`, default "first") is one
  session that stands for the whole first round (deep-game's plan session); with `first_while_missing = "<file>"` it
  runs in every round for as long as that workspace file does not exist (loop.ps1: the plan session while
  docs/DESIGN.md is missing). A loop must end: one with no `sessions` or `no-commit` condition needs a time limit.
  `env` (a table at the top) is added to omp's environment in every session (`PI_EDIT_VARIANT = "replace"`).
  In a prompt `{task}` is the next open task id of `task_file`, fixed for the round, and `{n}` the session's number.

Not the sessions suite's harness settings (`quality/workflow.py`), which the glossary does not call a workflow.
"""

import re
import shutil
import tomllib

import tomli_w

from . import config, gates, tools

LIBRARY = gates.LIBRARY / "workflows"
STEP_KINDS = ("omp-session", "session", "loop")
STOPS = ("turn", "goal")  # how a session step is over
CONDITIONS = ("sessions", "no-open", "no-commit", "gate")
BOUNDS = ("sessions", "no-commit")  # the conditions that end any loop; the others depend on the agent's work
DEFAULT_TOOLS = ("read", "write", "edit", "bash")  # loop.ps1's four
OPEN_TASK = re.compile(r"^[ \t]*-[ \t]*\[ \][ \t]*(\S+)", re.MULTILINE)
FILE = "workflow.toml"


def root():
    return config.home() / "workflows"


def seed_library():
    for src in sorted(p for p in LIBRARY.iterdir() if (p / FILE).exists()):
        if not (root() / src.name).exists():
            shutil.copytree(src, root() / src.name)


def names():
    seed_library()
    return sorted(p.name for p in root().iterdir() if (p / FILE).exists())


def folder(name):
    return root() / name


def _whole(value, what, least=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < least:
        raise ValueError(f"{what} is a whole number of {least} or more, not {value!r}")


def _inside(file, what):
    """ValueError for a workspace file name that leads outside the workspace."""
    file = str(file or "")
    if file and (file.startswith(("/", "\\")) or ":" in file or ".." in file.replace("\\", "/").split("/")):
        raise ValueError(f"{what} {file!r} leads outside the workspace")


def _check_session(step, inside=""):
    where = f"{inside}step {step.get('name')!r}"
    if not gates.NAME.match(str(step.get("name", ""))):
        raise ValueError(f"{where}: a step's name is lower-case letters, digits and dashes")
    if step.get("kind", "session") != "session":
        raise ValueError(f"{where}: a loop's body holds session steps only")
    if not str(step.get("prompt") or "").strip():
        raise ValueError(f"{where}: a session needs its prompt")
    if step.get("stop", "turn") not in STOPS:
        raise ValueError(f"{where}: stop {step.get('stop')!r} is not one of {', '.join(STOPS)}")
    for tool in step.get("tools", list(DEFAULT_TOOLS)):
        if not isinstance(tool, str) or not re.fullmatch(r"[\w.-]+", tool):
            raise ValueError(f"{where}: tool {tool!r} is not an omp tool name")
    _whole(step.get("max_turns", 0), f"{where}: max_turns")


def _check_loop(step):
    where = f"step {step.get('name')!r}"
    body = step.get("body") or []
    if not body:
        raise ValueError(f"{where}: a loop has one session or more in its body")
    for s in body:
        _check_session(s, f"{where}, ")
    if len({s["name"] for s in body}) < len(body):
        raise ValueError(f"{where}: each session of the body has its own name")
    until = step.get("until") or []
    if not until:
        raise ValueError(f"{where}: a loop needs a stop condition ({', '.join(CONDITIONS)}) or it never ends")
    for cond in until:
        kind = cond.get("kind")
        if kind not in CONDITIONS:
            raise ValueError(f"{where}: stop condition {kind!r} is not one of {', '.join(CONDITIONS)}")
        if kind in ("sessions", "no-commit"):
            _whole(cond.get("n"), f"{where}: {kind} n", least=1)
    if step.get("first_prompt") and not gates.NAME.match(str(step.get("first_name") or "first")):
        raise ValueError(f"{where}: first_name is lower-case letters, digits and dashes")
    if step.get("first_prompt") and (step.get("first_name") or "first") in {s["name"] for s in body}:
        raise ValueError(f"{where}: the first session's name is one of the body's")
    file = str(step.get("task_file") or "")
    if (any(c["kind"] == "no-open" for c in until) or any("{task}" in s["prompt"] for s in body)) and not file.strip():
        raise ValueError(f"{where}: `no-open` and `{{task}}` read a workspace file: name it as task_file")
    for key in ("task_file", "first_while_missing"):
        _inside(step.get(key), f"{where}: {key}")
    if step.get("first_while_missing") and not step.get("first_prompt"):
        raise ValueError(f"{where}: first_while_missing needs a first_prompt")


def _check_step(step):
    kind = step.get("kind")
    if kind not in STEP_KINDS:
        raise ValueError(f"step {step.get('name')!r}: kind {kind!r} is not one of {', '.join(STEP_KINDS)}")
    if not gates.NAME.match(str(step.get("name", ""))):
        raise ValueError(f"step {step.get('name')!r}: a step's name is lower-case letters, digits and dashes")
    if kind == "omp-session":
        if not str(step.get("goal") or "").strip():
            raise ValueError(f"step {step.get('name')!r}: an omp session needs its goal")
    elif kind == "session":
        _check_session(step)
    else:
        _check_loop(step)


def validate(workflow):
    """ValueError naming the first thing wrong with a workflow."""
    if not gates.NAME.match(str(workflow.get("name", ""))):
        raise ValueError(f"workflow name {workflow.get('name')!r}: lower-case letters, digits and dashes")
    steps = workflow.get("steps") or []
    if not steps:
        raise ValueError("a workflow has one step or more")
    for step in steps:
        _check_step(step)
    limit = workflow.get("time_limit_s", 0)
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError(f"time_limit_s is whole seconds, 0 for none, not {limit!r}")
    if len({s.get("name") for s in steps}) < len(steps):
        raise ValueError("each step has its own name")
    for step in steps:
        if step["kind"] == "loop" and limit == 0 and not any(c["kind"] in BOUNDS for c in step["until"]):
            raise ValueError(f"step {step['name']!r}: a loop with no time limit needs a `sessions` or `no-commit` "
                             "stop condition: `no-open` and `gate` alone can leave it running for ever")
    env = workflow.get("env") or {}
    if not isinstance(env, dict) or not all(
            re.fullmatch(r"[A-Z_][A-Z0-9_]*", str(k)) and isinstance(v, str) for k, v in env.items()):
        raise ValueError("env is a table of NAME = \"text\" omp's process gets")
    for name in workflow.get("tools") or []:
        tools.load(name)  # KeyError for a tool the library lacks


def load(name):
    """The workflow as a dict. KeyError when there is none."""
    seed_library()
    path = folder(name) / FILE
    if not path.exists():
        raise KeyError(f"no workflow {name}")
    workflow = tomllib.loads(path.read_text(encoding="utf-8"))
    workflow.setdefault("tools", [])
    workflow.setdefault("time_limit_s", 0)
    validate(workflow)
    return workflow


def _clean(value):
    """TOML has no None: a key whose value is None is left out."""
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return value


def save(workflow):
    """Write a workflow made in the editor: `<home>/workflows/<name>/workflow.toml`, its version one more than the one
    there (1 for a new one). ValueError when it is not valid. Returns the workflow as `load` gives it."""
    seed_library()
    workflow = {"tools": [], "time_limit_s": 0, "description": "", **workflow}
    validate(workflow)
    path = folder(workflow["name"]) / FILE
    before = tomllib.loads(path.read_text(encoding="utf-8")).get("version", 0) if path.exists() else 0
    workflow["version"] = before + 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(tomli_w.dumps(_clean(workflow), multiline_strings=True), encoding="utf-8")
    return load(workflow["name"])


# the data side of a loop; `trial_loop` runs it

def open_tasks(text):
    """The ids of the open `- [ ] <id>` lines of a task file's text, in order."""
    return OPEN_TASK.findall(text or "")


def render(prompt, task=None, n=0):
    """A session prompt with `{task}` (the round's next open task) and `{n}` (the session's number) filled in."""
    return prompt.replace("{task}", task or "").replace("{n}", str(n))


def sessions_of(step):
    """The session steps a top-level step runs: itself for a session, its body (and first session) for a loop."""
    if step["kind"] != "loop":
        return [step]
    first = [{"name": step.get("first_name") or "first", "kind": "session", "prompt": step["first_prompt"]}] \
        if step.get("first_prompt") else []
    return [*first, *step["body"]]
