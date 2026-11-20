"""Briefs: the idea a trial builds from (ticket 21).

A brief is a folder `<home>/briefs/<name>/`: `brief.toml` (name, prompt, the gate it uses, network on or off, links),
`references/` (files and reference screenshots) and `assets/` (libraries such as three.js, so no CDN is needed). The
launcher (ticket 22) copies references and assets into the workspace. Two workflows on one brief are judged by the
same gate because the gate belongs to the brief. The library (`modelbench/library/briefs`) seeds briefs the home does
not have yet.
"""

import shutil
import tomllib
from pathlib import Path

import tomli_w

from . import config, gates

LIBRARY = gates.LIBRARY / "briefs"
FOLDERS = ("references", "assets")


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
    for folder in FOLDERS:
        d = root() / name / folder
        brief[folder] = sorted(p.name for p in d.iterdir() if p.is_file()) if d.exists() else []
    return brief


def folder(name):
    return root() / name


def save(brief, files=None):
    """Write a brief's `brief.toml` and add `files` ({"references"|"assets": {filename: bytes}}). ValueError when the
    name is not a plain name or its gate does not exist."""
    name = brief.get("name", "")
    if not gates.NAME.match(name):
        raise ValueError(f"brief name {name!r}: lower-case letters, digits and dashes")
    if not brief.get("prompt", "").strip():
        raise ValueError("a brief needs a prompt")
    gates.load(brief["gate"], brief.get("gate_version"))  # KeyError for a gate that does not exist
    seed_library()
    target = root() / name
    target.mkdir(parents=True, exist_ok=True)
    data = {"name": name, "gate": brief["gate"], "network": bool(brief.get("network", False)),
            "links": [link for link in brief.get("links", []) if link], "prompt": brief["prompt"]}
    if brief.get("gate_version") is not None:
        data["gate_version"] = int(brief["gate_version"])
    (target / "brief.toml").write_text(tomli_w.dumps(data, multiline_strings=True), encoding="utf-8")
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
