"""The tool library (benchmarking ticket 22): the tools a trial's agent can be given.

A tool is a folder `library/tools/<name>/`: `tool.toml` (name, kind, a one-line `description` for the launcher's
checklist, the `definition` the model sees, the `files` behind it) and those files. Its hash covers all of them. Kinds
so far: `script`, a file put in the workspace that the agent runs with bash, its definition joining the prompt; and
`harness` (ticket 36), a Pi/omp extension that registers real tools, put in the trial's own agent folder (never the
owner's) and listed in its `extensions`: `entry` is the extension's file, `files` the files behind it, or `source` a
folder outside the library read in place, never copied or changed, its hash recorded (the brain's tools, in the
brain's `brain-pi` folder, with `brain = true` and `repo` the brain's folder, where `python -m brain` runs: such a trial
needs a fake `BRAIN_HOME`, see `trial_isolation`). `source` and `repo` may name a `[machine]` setting as `{key}`
(`{brain_dir}/brain-pi`), filled from defaults.toml and local.toml when the tool is loaded; with the setting empty the
tool is there but refused for a trial, its `unset` naming the setting. The same
ability can come as a script or as a harness tool, which an experiment compares. Library tools are generic and
deterministic: they work on any project
of their kind (any browser game), never on one brief. The loop scripts in `experiments/` read `shot.mjs` from here, so
the repo keeps one copy.
"""

import hashlib
import re
import shutil
import tomllib
from pathlib import Path

import tomli_w

from . import config

LIBRARY = Path(__file__).parent / "library" / "tools"
KINDS = ("script", "harness")
FILE = "tool.toml"


# Left out of the hash of a source read in place: installed dependencies and caches are not the source's own code (the
# brain's tools may get a node_modules or __pycache__ without the code changing), and can be huge.
SOURCE_SKIP = ("node_modules", "__pycache__", ".git")
PLACEHOLDER = re.compile(r"\{(\w+)\}")  # `{brain_dir}`: a [machine] setting


def tree_hash(folder, skip=()):
    """sha256 over every file under `folder` (its relative path and bytes), so a changed, added or removed file
    changes it; files under a folder named in `skip` are left out."""
    digest = hashlib.sha256()
    folder = Path(folder)
    for path in sorted(p for p in folder.rglob("*") if p.is_file()
                       and not set(p.relative_to(folder).parts) & set(skip)):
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
    if tool["kind"] == "harness" and not tool.get("entry"):
        raise ValueError(f"tool {name}: a harness tool names the extension's `entry` file")
    out = {**tool, "folder": folder, "hash": tree_hash(folder)}
    unset = []
    for key in ("source", "repo"):
        if isinstance(tool.get(key), str):
            out[key], missing = _expand(tool[key])
            unset += [m for m in missing if m not in unset]
            if missing and key == "repo":
                out[key] = ""  # no brain folder: a brain trial is refused (`trial_isolation.brain_home_for`)
    if unset:
        out["unset"] = unset
    if out.get("source") and unset and PLACEHOLDER.search(out["source"]):
        out["source_hash"] = None  # its folder is not configured: the trial is refused
    elif out.get("source"):  # read in place: the hash of what was there (None: not there, the trial is refused)
        source = Path(out["source"])
        out["source_hash"] = tree_hash(source, SOURCE_SKIP) if source.is_dir() else None
    return out


def _expand(text):
    """(`text` with each `{key}` replaced by that `[machine]` setting, the keys that are unset): an unset one stays
    as written."""
    missing = []

    def value(match):
        found = str(config.machine(match[1], "") or "").strip()
        if not found:
            missing.append(match[1])
            return match[0]
        return found.rstrip("/\\")
    return PLACEHOLDER.sub(value, text), missing


def save_script(name, description, definition, files):
    """Make or change a script tool in the library (ticket 28's editor): `files` is {file name: text}, the files the
    tool puts in the workspace's root. A harness tool is not edited here. ValueError for a bad name or file name."""
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name or ""):
        raise ValueError(f"tool name {name!r}: lower-case letters, digits and dashes")
    if not files:
        raise ValueError("a script tool has one file or more")
    if (LIBRARY / name / FILE).is_file() and load(name)["kind"] != "script":
        raise ValueError(f"tool {name} is a {load(name)['kind']} tool: only script tools are edited here")
    for filename in files:
        if Path(filename).name != filename or filename in (FILE, ".", ".."):
            raise ValueError(f"tool file {filename!r}: a plain file name, not tool.toml")
    folder = LIBRARY / name
    folder.mkdir(parents=True, exist_ok=True)
    for old in set(tomllib.loads((folder / FILE).read_text(encoding="utf-8")).get("files", [])
                   if (folder / FILE).is_file() else []) - set(files):
        (folder / old).unlink(missing_ok=True)  # a file the tool no longer has
    for filename, text in files.items():
        (folder / filename).write_text(text, encoding="utf-8", newline="\n")
    (folder / FILE).write_text(tomli_w.dumps({"name": name, "kind": "script", "description": description,
                                              "files": list(files), "definition": definition},
                                             multiline_strings=True), encoding="utf-8")
    return load(name)


def copy(name, target):
    """The tool's folder copied to `target` (the trial's copy): its hash."""
    shutil.copytree(load(name)["folder"], target)
    return tree_hash(target)


def place(tool, workspace):
    """A script tool's files into the workspace's root: the names placed (none for a harness tool)."""
    if tool["kind"] != "script":
        return []
    for name in tool["files"]:
        shutil.copy2(Path(tool["folder"]) / name, Path(workspace) / name)
    return list(tool["files"])


def prompt_section(chosen):
    """The tools' definitions as the part of PROMPT.md the model reads, or '' with no tool."""
    chosen = [t for t in chosen if t["kind"] == "script" or t.get("definition")]  # a harness tool says itself
    if not chosen:
        return ""
    return "\n\n## Tools in this folder\n\n" + "\n".join(f"- {t['definition'].strip()}" for t in chosen) + "\n"


def harness(chosen):
    """The harness tools among the chosen ones."""
    return [t for t in chosen if t["kind"] == "harness"]


def needs_brain(chosen):
    """Whether a chosen tool is one of the brain's: the trial then needs a fake `BRAIN_HOME`."""
    return any(t.get("brain") for t in harness(chosen))


def entry(tool):
    """The extension file of a harness tool, where it is read from: its `source` in place, else its folder."""
    return Path(tool.get("source") or tool["folder"]) / tool["entry"]
