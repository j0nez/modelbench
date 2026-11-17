"""The path jail of the agent tools (spec decision 2): a path the model gives names a file inside the tool's own
folder, or the call is refused with a ToolError the model reads. Refused: absolute paths, drive letters (`C:x` too),
UNC paths, `..`, `:` (NTFS streams), Windows' reserved device names (`NUL`, `con.txt`, `COM1.py`), names ending in a dot
or a space (Windows drops them, so `notes.md.` would be `notes.md` under another name), any path through a link or
junction, and with `git` set, git's own files (`.git`, `.gitignore`, the short name `GIT~1`): the harness runs git in
that folder, and its config and hooks run commands.

It jails the tools, not the code the tests run (sandbox.py says what that is held by).
"""

import re
import sys
from pathlib import Path, PureWindowsPath

RESERVED = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$", *(f"COM{i}" for i in range(1, 10)),
            *(f"LPT{i}" for i in range(1, 10))}
GIT_PART = re.compile(r"\.git.*|git~\d+", re.IGNORECASE)
TEST_MODULES = ("pytest", "_pytest", "conftest")


class ToolError(Exception):
    """A tool call the model got wrong: its message goes back to the model."""


def jailed(root, path, folder="the exercise folder", example="two_fer.py", allow_root=False, git=False):
    """`path` under `root`, or ToolError. `folder` and `example` are what the message calls the root and shows as a
    good path; `allow_root` lets `.` name the root itself (a folder to list)."""
    if not isinstance(path, str) or not path.strip():
        raise ToolError(f"path is empty: give a file name relative to {folder}, e.g. {example}")
    pure = PureWindowsPath(path.strip())
    if pure.drive or pure.root:
        raise ToolError(f"{path!r} is absolute: give a path relative to {folder}, e.g. {example}")
    parts = [p for p in pure.parts if p != "."]
    if not parts:
        if allow_root:
            return Path(root)
        raise ToolError(f"{path!r} is the folder itself, not a file")
    for part in parts:
        if part == "..":
            raise ToolError(f"{path!r} leaves {folder}: '..' is not allowed")
        if ":" in part:
            raise ToolError(f"{path!r}: ':' is not allowed in a file name")
        if part != part.rstrip(". "):
            raise ToolError(f"{path!r}: a name can't end with a dot or a space")
        if part.split(".")[0].rstrip(" ").upper() in RESERVED:
            raise ToolError(f"{path!r}: {part} is a reserved device name on Windows")
        if git and GIT_PART.fullmatch(part):
            raise ToolError(f"{path!r}: {part} belongs to git, which only git_commit touches")
    full = Path(root).joinpath(*parts)
    for p in [full, *full.parents]:
        if p == Path(root):
            break
        if p.is_symlink() or p.is_junction():
            raise ToolError(f"{path!r} goes through a link, which is not allowed")
    if not full.resolve().is_relative_to(Path(root).resolve()):
        raise ToolError(f"{path!r} leaves {folder}")
    return full


def hidden_module(name):
    """The module a new file or folder `name` would hide from the tests (they import the standard library and
    pytest: a `unittest.py` of the model's could fake a pass), or None."""
    module = name.split(".")[0]
    return module if module in sys.stdlib_module_names or module in TEST_MODULES else None
