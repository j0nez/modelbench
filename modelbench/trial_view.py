"""What a trial's live view shows (benchmarking ticket 24), read from the trial's folder and run: the latest screenshot
and the history with repeated frames marked, the workspace's folder tree and a file of it, the request log, the stats
and gate verdict, and the settings with how they differ from the owner's live omp config. A running trial and a
finished one are read the same way; the stored `result.stats` of a finished trial is used when there is one, a running
trial's numbers are collected from its session logs and request log as they are. Reads only: nothing here writes into
a trial folder."""

import hashlib
import json
from pathlib import Path

from . import config, proxy, trial_isolation, trial_stats

SCREENS = Path("screens")  # in the workspace: the page tools save `<label>.png` here, a copy of each in `history/`
HIDDEN = {".git", "node_modules"}  # left out of the folder tree
MAX_FILE = 200_000  # bytes of a file the viewer shows
MAX_TREE = 2000
LOG_ROWS = 200


def folder(run_id):
    return config.trial_dir(run_id)


def screens(trial):
    """{latest, history}: `latest` the newest screenshot's name in `workspace/screens/` (else the last history frame;
    None when there is none), `history` [{name, repeat}] in order, `repeat` True for a frame whose content an earlier
    frame has."""
    base = Path(trial) / "workspace" / SCREENS
    top = sorted((p for p in base.glob("*.png") if p.is_file()), key=lambda p: p.stat().st_mtime) \
        if base.is_dir() else []
    seen, history = set(), []
    for path in sorted((base / "history").glob("*.png")) if (base / "history").is_dir() else []:
        digest = hashlib.sha1(path.read_bytes()).hexdigest()
        history.append({"name": path.name, "repeat": digest in seen})
        seen.add(digest)
    latest = top[-1].name if top else (history[-1]["name"] if history else None)
    return {"latest": latest, "history": history}


def screen_path(trial, name, history=False):
    """The file of screenshot `name` (a bare file name; ValueError otherwise), or None when it is not there."""
    if not name or name != Path(name).name or not name.endswith(".png"):
        raise ValueError(f"not a screenshot name: {name!r}")
    path = Path(trial) / "workspace" / SCREENS / ("history" if history else "") / name
    return path if path.is_file() else None


def tree(workspace, limit=MAX_TREE):
    """The workspace's files and folders in tree order (a folder, then what is in it; folders first): [{path (with
    /), name, depth, dir}], without `.git` and `node_modules`, links not followed."""
    out = []

    def walk(directory, depth):
        try:
            entries = sorted(directory.iterdir(), key=lambda p: (not (p.is_dir() and not p.is_symlink()),
                                                                 p.name.lower()))
        except OSError:
            return
        for entry in entries:
            if len(out) >= limit:
                return
            if entry.name in HIDDEN:
                continue
            is_dir = entry.is_dir() and not entry.is_symlink()
            out.append({"path": entry.relative_to(workspace).as_posix(), "name": entry.name, "depth": depth,
                        "dir": is_dir})
            if is_dir:
                walk(entry, depth + 1)

    workspace = Path(workspace)
    if workspace.is_dir():
        walk(workspace, 0)
    return out


def read_file(workspace, rel):
    """A workspace file for the viewer: {text (None for a binary file), binary, size, truncated}. ValueError when
    `rel` leads out of the workspace or is not a file."""
    root = Path(workspace).resolve()
    if Path(rel).is_absolute() or Path(rel).drive:
        raise ValueError(f"{rel!r} is not a path inside the workspace")
    path = (root / rel).resolve()
    if root != path and root not in path.parents:
        raise ValueError(f"{rel!r} is not a path inside the workspace")
    if not path.is_file():
        raise ValueError(f"{rel!r} is not a file")
    size = path.stat().st_size
    with open(path, "rb") as f:
        data = f.read(MAX_FILE)
    if b"\x00" in data[:8000]:
        return {"text": None, "binary": True, "size": size, "truncated": False}
    return {"text": data.decode("utf-8", errors="replace"), "binary": False, "size": size,
            "truncated": size > MAX_FILE}


_LOGS = {}  # path -> ((size, mtime), rows): a running trial's log is parsed again only when it grew


def request_log(trial, limit=LOG_ROWS):
    """{total, rows}: the last `limit` requests of the trial's proxy log, as [{utc, method, path, status,
    prompt_tokens, completion_tokens, tool_bytes, ms, changed (what the proxy changed, in words)}]."""
    path = Path(trial) / proxy.FILE
    try:
        stat = path.stat()
    except OSError:
        return {"total": 0, "rows": []}
    key = (stat.st_size, stat.st_mtime)
    if _LOGS.get(str(path), (None,))[0] != key:
        try:
            rows = proxy.read_log(path)
        except ValueError:  # cut off mid-write
            rows = _LOGS.get(str(path), (None, []))[1]
        _LOGS.clear()
        _LOGS[str(path)] = (key, rows)
    rows = _LOGS[str(path)][1]
    keep = ("utc", "method", "path", "status", "prompt_tokens", "completion_tokens", "tool_bytes", "ms")
    return {"total": len(rows), "rows": [{**{k: r.get(k) for k in keep},
                                          "changed": proxy._changes(r.get("received"), r.get("forwarded"))}
                                         for r in rows[-limit:]]}


def stats(store, run_id):
    """A trial's numbers: the stored ones of a finished trial, else collected now from what it has so far."""
    run = store.run(run_id)
    stored = (run.get("result") or {}).get("stats")
    if stored is not None and run["status"] not in ("running", "queued"):
        return stored
    return trial_stats.collect(store, run_id)


def gate(run):
    """The gate's verdict {ok, checks: [{id, kind, level, ok, detail}]} once it ran, else None."""
    return (run.get("result") or {}).get("gate")


def settings(run):
    """The trial's settings for the page: the arm (models per step, changes, tools with their kind, network mark,
    flags) and whether it ran on its own omp settings with how they differ from the owner's live config
    (`live_diff`: [{key, trial, live}], None when there is no live config; `live_error` when it could not be read)."""
    trial = folder(run["id"])
    cfg = run.get("config") or {}
    arm = cfg.get("arm") or {}
    copies = {}
    try:
        copies = json.loads((trial / "copies.json").read_text(encoding="utf-8")).get("tools", {})
    except (OSError, ValueError):
        pass
    info = {"models": arm.get("models") or {}, "changes": arm.get("changes") or {}, "flags": cfg.get("flags") or [],
            "request": cfg.get("request") or {}, "network": proxy.network_mark(bool(cfg.get("network"))),
            "tools": [{"name": n, "kind": (copies.get(n) or {}).get("kind")} for n in arm.get("tools") or []],
            "time_limit_s": cfg.get("time_limit_s"), "live_diff": None}
    state = trial_isolation.separation(trial)
    info["separated"], info["note"] = state["separated"], state["note"]
    if state["separated"]:
        info["agent_dir"] = state["record"]["agent_dir"]
        try:
            info["live_diff"] = trial_isolation.live_diff(info["agent_dir"])
        except (trial_isolation.Refused, OSError, ValueError) as exc:
            info["live_error"] = str(exc)
    return info
