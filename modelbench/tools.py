"""The tool library (benchmarking ticket 22): the tools a trial's agent can be given.

A tool is a folder `library/tools/<name>/`: `tool.toml` (name, kind, a one-line `description` for the launcher's
checklist, the `definition` the model sees, the `files` behind it) and those files. Its hash covers all of them. Kinds
so far: `script`, a file put in the workspace that the agent runs with bash, its definition joining the prompt (harness
tools, the brain's among them, are ticket 36). Library tools are generic and deterministic: they work on any project
of their kind (any browser game), never on one brief. The loop scripts in `experiments/` read `shot.mjs` from here, so
the repo keeps one copy.
"""

import hashlib
import shutil
import tomllib
from pathlib import Path

LIBRARY = Path(__file__).parent / "library" / "tools"
KINDS = ("script",)
FILE = "tool.toml"


def tree_hash(folder):
    """sha256 over every file under `folder` (its relative path and bytes), so a changed, added or removed file
    changes it."""
    digest = hashlib.sha256()
    folder = Path(folder)
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        digest.update(path.relative_to(folder).as_posix().encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def names():
    return sorted(p.name for p in LIBRARY.iterdir() if (p / FILE).is_file())


def load(name):
    """The tool as a dict with its folder and hash. KeyError when there is none."""
    folder = LIBRARY / name
    if not (folder / FILE).is_file():
        raise KeyError(f"no tool {name}; the library has {', '.join(names())}")
    tool = tomllib.loads((folder / FILE).read_text(encoding="utf-8"))
    if tool.get("kind") not in KINDS:
        raise ValueError(f"tool {name}: kind {tool.get('kind')!r} is not one of {', '.join(KINDS)}")
    return {**tool, "folder": folder, "hash": tree_hash(folder)}


def copy(name, target):
    """The tool's folder copied to `target` (the trial's copy): its hash."""
    shutil.copytree(load(name)["folder"], target)
    return tree_hash(target)


def place(tool, workspace):
    """A script tool's files into the workspace's root: the names placed."""
    for name in tool["files"]:
        shutil.copy2(Path(tool["folder"]) / name, Path(workspace) / name)
    return list(tool["files"])


def prompt_section(chosen):
    """The tools' definitions as the part of PROMPT.md the model reads, or '' with no tool."""
    if not chosen:
        return ""
    return "\n\n## Tools in this folder\n\n" + "\n".join(f"- {t['definition'].strip()}" for t in chosen) + "\n"
