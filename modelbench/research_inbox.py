"""Every finished trial reaches research (benchmarking ticket 41).

When a trial ends (done, time limit, cancelled, interrupted, failed) `deliver` writes its analysis bundle (ticket 13)
and copies it into the research inbox `<research_dir>/inbox/trials/<date>-<trial id>-<brief>/`, then appends one line
to `index.md` there: id, brief, workflow, model, verdict, ended, folder, `processed: no`. The research folder's
AGENTS.md names no inbox, so this folder and name are modelbench's own choice. A research agent marks a line
processed by editing it; modelbench only ever appends and never rewrites a line.

The copy goes under a temporary name (`.<folder>.tmp`, hidden from the agent) and is renamed into place. Nothing here
raises: a failure is kept on the run (`result["inbox"]`) for the trial page, which offers `retry`. The `research_inbox`
setting turns it off ("off"; on by default).

Hook for ticket 28 (a loop's session list): `extra_files` returns files to add to the delivered folder; the loop's
session list joins there once it exists.
"""

import os
import re
import shutil
import time
from pathlib import Path

from . import bundle, research

SETTING = "research_inbox"
OFF = ("off", "no", "false", "0")
INDEX = "index.md"


def enabled(store):
    value = store.setting(SETTING, "on")
    return not (value is False or str(value).strip().lower() in OFF)


def inbox_dir(store):
    return Path(store.setting("research_dir") or research.DEFAULT_DIR) / "inbox" / "trials"


def extra_files(store, run):
    """Ticket 28's hook: {name inside the delivered folder: source file} to add (the loop's session list). None yet."""
    return {}


def _verdict(run):
    result = run["result"] or {}
    if run["status"] != "done":
        return run["status"]
    gate = result.get("gate")
    verdict = "no-gate" if not gate else "no-verdict" if gate.get("ok") is None else "pass" if gate["ok"] else "fail"
    return f"{verdict} (time limit)" if result.get("end") == "time" else verdict


def _stamp(t):
    return time.strftime("%Y-%m-%d", time.localtime(t))


def _name(run):
    brief = re.sub(r"[^A-Za-z0-9._-]+", "-", str(run["config"].get("brief") or "trial")).strip("-") or "trial"
    return f"{_stamp(run['ended_at'] or time.time())}-{run['id']}-{brief}"


def _line(store, run, folder):
    cfg = run["config"]
    model = store.model_by_id(run["model_id"])["name"] if run["model_id"] else "-"
    ended = time.strftime("%Y-%m-%d %H:%M", time.localtime(run["ended_at"])) if run["ended_at"] else "-"
    return (f"- id {run['id']} | brief {cfg.get('brief')} | workflow {cfg.get('workflow')} | model {model} | "
            f"verdict {_verdict(run)} | ended {ended} | folder {folder} | processed: no")


def _listed(index, run_id):
    if not index.is_file():
        return False
    prefix = f"- id {run_id} |"
    return any(line.startswith(prefix) for line in index.read_text(encoding="utf-8").splitlines())


def _append(index, line):
    """Add one line, never touching what is there (a missing final newline is completed first)."""
    lead = ""
    if index.is_file() and index.stat().st_size:
        with open(index, "rb") as f:
            f.seek(-1, os.SEEK_END)
            lead = "" if f.read(1) == b"\n" else "\n"
    with open(index, "a", encoding="utf-8", newline="\n") as f:
        f.write(lead + line + "\n")


def _copy(store, run):
    root = inbox_dir(store)
    root.mkdir(parents=True, exist_ok=True)
    name = _name(run)
    made = bundle.bundle_run(store, run["id"])
    temp, old = root / f".{name}.tmp", root / f".{name}.old"
    shutil.rmtree(temp, ignore_errors=True)
    try:
        shutil.copytree(made, temp)
        for rel, source in extra_files(store, run).items():
            shutil.copy2(source, temp / rel)
        bundle._put_in_place(temp, root / name, old)
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    if not _listed(root / INDEX, run["id"]):  # a retry of a delivered trial replaces the folder, adds no line
        _append(root / INDEX, _line(store, run, name))
    return name


def _keep(store, run_id, info):
    try:
        run = store.run(run_id)
        store.update_run(run_id, result={**(run["result"] or {}), "inbox": {**info, "at": time.time()}})
    except Exception:
        pass


def deliver(store, run_id):
    """Put a finished trial's bundle in the inbox. Never raises; the outcome is kept on the run and returned (None
    when the setting is off)."""
    try:
        if not enabled(store):
            return None
        run = store.run(run_id)
        if run is None or run["kind"] != "trial":
            return None
        try:
            info = {"status": "copied", "folder": _copy(store, run)}
        except Exception as exc:
            info = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        _keep(store, run_id, info)
        return info
    except Exception:
        return None


def retry(store, run_id):
    """Deliver again (the trial page's retry), even with the setting off: the owner asked."""
    run = store.run(run_id)
    try:
        info = {"status": "copied", "folder": _copy(store, run)}
    except Exception as exc:
        info = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
    _keep(store, run_id, info)
    return info
