"""Briefs: the idea a trial builds from (ticket 21).

A brief is a folder `<home>/briefs/<name>/`: `brief.toml` (name, prompt, the gate it uses, network on or off, links),
`references/` (files and reference screenshots) and `assets/` (libraries such as three.js, so no CDN is needed). The
launcher (ticket 22) copies references into the workspace's `references/` and each asset to `assets/<name>`, or to the
path `asset_paths` gives it (the path the prompt imports it from). Optional (ticket 22): `system_prompt`, a file in the
brief's folder given to omp as `--system-prompt`; `workspace/`, files copied into the workspace as they lie (starting
`docs/` files and the like); `tools`, the library tools ticked for its trials. Two workflows on one brief are
judged by the same gate because the gate belongs to the brief. The library (`modelbench/library/briefs`) seeds briefs
the home does not have yet.
"""

import os
import shutil
import tomllib
from pathlib import Path

import tomli_w

from . import config, gates

LIBRARY = gates.LIBRARY / "briefs"
FOLDERS = ("references", "assets")
WORKSPACE = "workspace"  # files copied into the workspace as they lie


def root():
    return config.home() / "briefs"


def seed_library():
    for src in sorted(p for p in LIBRARY.iterdir() if (p / "brief.toml").exists()):
        if not (root() / src.name).exists():
            shutil.copytree(src, root() / src.name)


def names():
    seed_library()
    return sorted(p.name for p in root().iterdir() if (p / "brief.toml").exists())


def load(name):
    """The brief as a dict, with `references` and `assets` listing the files in its folders. KeyError when absent."""
    seed_library()
    path = root() / name / "brief.toml"
    if not path.exists():
        raise KeyError(f"no brief {name}")
    brief = tomllib.loads(path.read_text(encoding="utf-8"))
    brief.setdefault("network", False)
    brief.setdefault("links", [])
    brief.setdefault("system_prompt", None)
    brief.setdefault("tools", [])
    brief.setdefault("asset_paths", {})
    for folder in FOLDERS:
        d = root() / name / folder
        brief[folder] = sorted(p.name for p in d.iterdir() if p.is_file()) if d.exists() else []
    d = root() / name / WORKSPACE
    brief[WORKSPACE] = sorted(p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file()) if d.exists() else []
    check_paths(brief, root() / name)
    return brief


def _inside(base, rel, what):
    """`rel` as a path inside `base`; ValueError when it is absolute or leads outside (`..`, a drive)."""
    base = Path(base).resolve()
    target = (base / str(rel)).resolve()
    if not str(rel).strip() or Path(str(rel)).is_absolute() or Path(str(rel)).drive or not target.is_relative_to(base) \
            or target == base:
        raise ValueError(f"{what} {rel!r} leads outside {base.name}: a brief's paths stay inside it and the workspace")
    return target


def check_paths(brief, folder):
    """ValueError when a path the brief names would lead outside its folder or the trial's workspace: the system
    prompt file, each asset's name and target (`asset_paths`), and links among its workspace files (copying would
    follow them)."""
    folder = Path(folder)
    if brief.get("system_prompt"):
        _inside(folder, brief["system_prompt"], "system_prompt")
    workspace = folder / "a-workspace"  # stands for the trial's: only the relative path matters
    for name, target in (brief.get("asset_paths") or {}).items():
        if Path(name).name != name or name in (".", ".."):
            raise ValueError(f"asset_paths: {name!r} leads outside the brief's assets: give an asset's file name")
        _inside(workspace, target, f"asset_paths[{name!r}]")
    ws = folder / WORKSPACE
    for top, dirs, files in os.walk(ws):
        for entry in [*dirs, *files]:
            path = Path(top) / entry
            if path.is_symlink() or path.is_junction():
                raise ValueError(f"workspace file {path.relative_to(ws).as_posix()!r} is a link: it would lead "
                                 "outside the brief's folder")


def asset_path(brief, name):
    """Where asset `name` goes in the workspace, relative to it."""
    return brief["asset_paths"].get(name, f"assets/{name}")


TEXT_PLACES = ("workspace", "references", "assets")  # where the editor reads, writes and removes files (ticket 28)


def _place(name, rel):
    """The file `rel` of brief `name` ('<place>/<path>' or its `system_prompt` file): its path, ValueError when it
    leads outside the brief's folder or into a place the editor does not touch."""
    target = _inside(root() / name, rel, "file")
    top = target.relative_to((root() / name).resolve()).parts[0]
    if top not in TEXT_PLACES and target.name != (load(name).get("system_prompt") or "\0"):
        raise ValueError(f"file {rel!r}: the editor reads and writes {', '.join(TEXT_PLACES)} and the system prompt")
    return target


def read_text(name, rel):
    """A text file of a brief for the editor: its text. ValueError for a path outside the brief or a binary file."""
    path = _place(name, rel)
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"file {rel!r} is not a text file that can be read here: {exc}") from None


def remove(name, rel):
    """Remove one file of a brief (a reference, an asset, a workspace file)."""
    path = _place(name, rel)
    if not path.is_file():
        raise ValueError(f"no file {rel!r} in brief {name}")
    path.unlink()


def save(brief, files=None, text_files=None):
    """Write a brief's `brief.toml` and add `files` ({"references"|"assets": {filename: bytes}}) and `text_files`
    ({"<place>/<path>" or the system prompt's file name: text}, the editor's text files: workspace files, the system
    prompt). ValueError when the name is not a plain name or its gate does not exist, or a path leads outside."""
    name = brief.get("name", "")
    if not gates.NAME.match(name):
        raise ValueError(f"brief name {name!r}: lower-case letters, digits and dashes")
    if not brief.get("prompt", "").strip():
        raise ValueError("a brief needs a prompt")
    gates.load(brief["gate"], brief.get("gate_version"))  # KeyError for a gate that does not exist
    seed_library()
    target = root() / name
    check_paths(brief, target)
    target.mkdir(parents=True, exist_ok=True)
    data = {"name": name, "gate": brief["gate"], "network": bool(brief.get("network", False)),
            "links": [link for link in brief.get("links", []) if link], "prompt": brief["prompt"]}
    if brief.get("gate_version") is not None:
        data["gate_version"] = int(brief["gate_version"])
    for key in ("system_prompt", "tools", "asset_paths"):
        if brief.get(key):
            data[key] = brief[key]
    for rel in (text_files or {}):  # checked before anything is written
        _inside(target, rel, "file")
    (target / "brief.toml").write_text(tomli_w.dumps(data, multiline_strings=True), encoding="utf-8")
    for rel, text in (text_files or {}).items():
        path = _inside(target, rel, "file")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    for kind, named in (files or {}).items():
        if kind not in FOLDERS:
            raise ValueError(f"files go to {' or '.join(FOLDERS)}, not {kind}")
        (target / kind).mkdir(exist_ok=True)
        for filename, content in named.items():
            safe = Path(filename).name
            (target / kind / safe).write_bytes(content)
    return load(name)


def gate(brief):
    """The brief's gate, resolved: what a trial of it is judged by."""
    return gates.resolve(brief["gate"], brief.get("gate_version"))
