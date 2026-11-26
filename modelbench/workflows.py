"""Workflows (benchmarking ticket 22): the steps from an idea to the end product, with the tools the agent gets.

A workflow is `<home>/workflows/<name>/workflow.toml`: name, version, description, steps, tools (library tool names
every trial of it gets ticked), and a time limit (`time_limit_s`, 0 for none; the library's is 2 h, ticket 34: the
trial stops there with the end "time"). The library (`library/workflows`) seeds the ones the home
lacks. Step kinds so far: `omp-session`, one omp session in goal mode with its `goal` text. A trial keeps the copy it
ran with; the editor (ticket 28) makes new versions.

Not the sessions suite's harness settings (`quality/workflow.py`), which the glossary does not call a workflow.
"""

import shutil
import tomllib

from . import config, gates, tools

LIBRARY = gates.LIBRARY / "workflows"
STEP_KINDS = ("omp-session",)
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


def validate(workflow):
    """ValueError naming the first thing wrong with a workflow."""
    if not gates.NAME.match(str(workflow.get("name", ""))):
        raise ValueError(f"workflow name {workflow.get('name')!r}: lower-case letters, digits and dashes")
    steps = workflow.get("steps") or []
    if not steps:
        raise ValueError("a workflow has one step or more")
    for step in steps:
        if step.get("kind") not in STEP_KINDS:
            raise ValueError(f"step {step.get('name')!r}: kind {step.get('kind')!r} is not one of "
                             f"{', '.join(STEP_KINDS)}")
        if step["kind"] == "omp-session" and not str(step.get("goal") or "").strip():
            raise ValueError(f"step {step.get('name')!r}: an omp session needs its goal")
    limit = workflow.get("time_limit_s", 0)
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError(f"time_limit_s is whole seconds, 0 for none, not {limit!r}")
    if len({s.get("name") for s in steps}) < len(steps):
        raise ValueError("each step has its own name")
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

