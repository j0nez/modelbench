"""Every finished trial reaches research (benchmarking ticket 41).

When a trial ends (done, time limit, cancelled, interrupted by Ctrl+C or by an app restart, failed) the bundle of
ticket 13 is built straight into the research inbox `<research_dir>/inbox/trials/<date>-<trial id>-<brief>/` (under a
hidden temporary name, renamed into place) and one line is appended to `index.md` there: id, brief, workflow, model,
verdict, ended, folder, `processed: no`. The research folder's AGENTS.md names no inbox, so this folder and name are
modelbench's own choice. A research agent marks a line processed by editing it; modelbench only ever appends and never
rewrites a line.

`deliver_async` (what the trial's end and the restart recovery call) runs the delivery on a background thread so the
queue goes on with the next trial; `wait` joins the running ones. Nothing here raises: a failure is kept on the run
(`result["inbox"]`) for the trial page, which offers `retry`. The `research_inbox` setting turns it off ("off"; on by
default), and so does having no research folder at all (no `research_dir` anywhere): a retry then records why.

Hook for ticket 28 (a loop's session list): `extra_files` returns files to add to the delivered folder; the loop's
session list joins there once it exists.
"""

import logging
import os
import re
import threading
import time
from pathlib import Path

from . import bundle, research
from .store import Store

log = logging.getLogger("modelbench")

SETTING = "research_inbox"
OFF = ("off", "no", "false", "0")
INDEX = "index.md"
LOCK_FILE = ".index.lock"
BRIEF_MAX = 60  # characters of the brief in the folder name: a Windows path stays well under MAX_PATH
LOCK_STALE_S = 600

_lock = threading.RLock()  # one delivery at a time in this process; the lock file does the same across processes
_threads = []


def enabled(store):
    value = store.setting(SETTING, "on")
    return not (value is False or str(value).strip().lower() in OFF)


def inbox_dir(store):
    """`<research folder>/inbox/trials`, or None without a research folder."""
    folder = research.folder(store)
    return Path(folder) / "inbox" / "trials" if folder else None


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


def _field(value):
    """A value for one index line: one line, no `|` (the field separator), no control characters."""
    return re.sub(r"[\x00-\x1f\x7f|]+", " ", str(value)).strip() or "-"


def _name(run):
    brief = re.sub(r"[^A-Za-z0-9._-]+", "-", str(run["config"].get("brief") or "trial"))[:BRIEF_MAX].strip("-. ")
    day = time.strftime("%Y-%m-%d", time.localtime(run["ended_at"] or time.time()))
    return f"{day}-{run['id']}-{brief or 'trial'}"


def _line(store, run, folder):
    cfg = run["config"]
    model = store.model_by_id(run["model_id"])["name"] if run["model_id"] else "-"
    ended = time.strftime("%Y-%m-%d %H:%M", time.localtime(run["ended_at"])) if run["ended_at"] else "-"
    return (f"- id {run['id']} | brief {_field(cfg.get('brief'))} | workflow {_field(cfg.get('workflow'))} | "
            f"model {_field(model)} | verdict {_field(_verdict(run))} | ended {ended} | folder {folder} | "
            f"processed: no")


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


class _FileLock:
    """The inbox's lock file, for a retry from another process; a lock left by a killed process goes stale."""

    def __init__(self, path):
        self.path = Path(path)

    def __enter__(self):
        deadline = time.monotonic() + 60
        while True:
            try:
                os.close(os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                return self
            except FileExistsError:
                try:
                    if time.time() - self.path.stat().st_mtime > LOCK_STALE_S:
                        self.path.unlink()
                        continue
                except OSError:
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError(f"{self.path} stays locked") from None
                time.sleep(0.05)

    def __exit__(self, *exc):
        try:
            self.path.unlink()
        except OSError:
            pass


def _copy(store, run, root):
    """Build the bundle in `root`, the inbox, under its folder name (one copy) and list it once: the folder name."""
    root.mkdir(parents=True, exist_ok=True)
    name = _name(run)
    with _lock, _FileLock(root / LOCK_FILE):
        bundle.bundle_runs(store, [run["id"]], name, root=root, extra=extra_files(store, run))
        if not _listed(root / INDEX, run["id"]):  # a retry of a delivered trial replaces the folder, adds no line
            _append(root / INDEX, _line(store, run, name))
    return name


def _keep(store, run_id, info):
    try:
        run = store.run(run_id)
        store.update_run(run_id, result={**(run["result"] or {}), "inbox": {**info, "at": time.time()}})
    except Exception:
        log.exception("research inbox: could not store the outcome of trial %s: %s", run_id, info)


def _attempt(store, run_id, asked=False):
    """Deliver trial `run_id` and keep how it went on the run; the outcome. Any failure is an outcome, never raised.
    Without a research folder: nothing (None), unless the owner `asked` (a retry), when that is the failure kept."""
    try:
        root = inbox_dir(store)
        if root is None and not asked:
            return None
        if root is None:
            raise ValueError("no research folder: set research_dir on the Settings page or in local.toml")
        info = {"status": "copied", "folder": _copy(store, store.run(run_id), root)}
    except Exception as exc:
        info = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
    _keep(store, run_id, info)
    return info


def _trial(store, run_id):
    run = store.run(run_id)
    if run is None or run["kind"] != "trial":
        raise ValueError(f"no trial {run_id}")
    return run


def deliver(store, run_id):
    """Put a finished trial's bundle in the inbox now. Never raises; the outcome is kept on the run and returned (None
    when the setting is off, there is no research folder or no such trial)."""
    try:
        if not enabled(store):
            return None
        _trial(store, run_id)
        return _attempt(store, run_id)
    except Exception:
        log.exception("research inbox: delivery of trial %s failed", run_id)
        return None


def deliver_async(store, run_id):
    """`deliver` on a background thread with its own connection, so the queue is not held up. Never raises."""
    path = store.path

    def work():
        try:
            with Store(path) as own:
                deliver(own, run_id)
        except Exception:
            log.exception("research inbox: delivery of trial %s failed", run_id)

    try:
        thread = threading.Thread(target=work, name=f"research-inbox-{run_id}")
        _threads.append(thread)
        thread.start()
    except Exception:
        log.exception("research inbox: could not start the delivery of trial %s", run_id)


def wait(timeout=None):
    """Join the deliveries still running (tests; a CLI that is about to exit)."""
    while _threads:
        _threads.pop().join(timeout)


def retry(store, run_id):
    """Deliver again (the trial page's retry), even with the setting off: the owner asked. ValueError for a run that
    is not a trial."""
    _trial(store, run_id)
    return _attempt(store, run_id, asked=True)
