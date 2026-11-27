"""A trial's steps run in omp's TUI, one session after the other (benchmarking ticket 28).

`Runner.run` walks a workflow's steps: a `session` or `omp-session` step is one omp session under the trial's terminal
(ticket 20), a `loop` step repeats its body until a stop condition holds (`workflows` describes the data). Every
session is ended by the harness the way ticket 40 found (`trial_session`: an end entry in omp's session file and a
silent terminal, then `/exit`); after it the harness commits leftovers, as deep-game's `loop.ps1` does, and notes
whether a commit was made.

The trial folder gets `loop.json`: the sessions so far (number, step, task, start, seconds, end, commit, the terminal
log of each: `loop/<NN>-<label>/terminal.log`, which the trial page replays), the state (running, paused, ended), what
stopped the loop and the paused seconds. The owner's hand on a running trial is a `Control` (pause after this session,
resume, stop after this session or now); pausing is not intervening, and the time paused does not count toward the time
limit. While paused no session runs, so no model work runs; the trial's server stays up and idle.
"""

import json
import logging
import re
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

from . import trial_session, workflows
from .trial_session import ABORTED, CANCELLED, EXITED, GOAL_COMPLETED, HUNG_END, STALLED, STOP, STOPPED, TIME

log = logging.getLogger(__name__)

FILE = "loop.json"
LOOP_DIR = "loop"
SAVE_TRIES, SAVE_WAIT = 40, 0.05  # `loop.json` is replaced under a page that may be reading it (Windows refuses
# the replace of a file that is open, and the read of one being replaced): both sides try again, for 2 s
TERMINAL_ENDS = (CANCELLED, ABORTED, TIME, HUNG_END, STOPPED)  # a session that ends the whole trial
TRIAL_ENDS = (CANCELLED, TIME, STOPPED)  # the trial ends with this session: `trials._end` stops omp, after the
# process limits recorded what omp left running (ticket 35). omp may still write until then, so the harness does not
# look at git for such a session, and leaves its terminal as it is
POLITE = (GOAL_COMPLETED, STALLED, STOP, HUNG_END)  # omp waits at its prompt: `/exit` ends it (ticket 40)
SESSION_CONDITIONS = ("sessions", "no-commit")  # looked at after every session; the others after a round
_controls = {}


class Control:
    """The owner's requests to a running trial. Read by the runner between and during sessions."""

    def __init__(self):
        self.pause_requested = False
        self.stop_requested = None  # "after" (when the session ends) or "now"
        self.paused = False
        self.wake = threading.Event()

    def pause_after(self):
        """Let the running session finish and start no next one."""
        self.pause_requested = True

    def resume(self):
        self.pause_requested = False
        self.wake.set()

    def stop(self, when="after"):
        if when not in ("after", "now"):
            raise ValueError(f"stop after this session or now, not {when!r}")
        self.stop_requested = when
        self.wake.set()


def control(run_id):
    return _controls.get(str(run_id))


def register(run_id):
    _controls[str(run_id)] = Control()
    return _controls[str(run_id)]


def forget(run_id):
    _controls.pop(str(run_id), None)


def read(folder):
    """The loop's record of a trial folder (`loop.json`), or None for a trial without one. The runner replaces the
    file while pages and tests read it: Windows refuses the read of a file being replaced, so that is retried."""
    path = Path(folder) / FILE
    for _ in range(SAVE_TRIES):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (PermissionError, ValueError):  # being replaced just now, or written in place and not whole yet
            time.sleep(SAVE_WAIT)
    return None


def _now():
    return datetime.now(UTC).isoformat(timespec="seconds")


def folder_name(label):
    """A label (a step's name, with the task id the model wrote in its task file) as one folder name: letters, digits,
    `_` and `-` only, so `../../x`, `src/a.py`, `T1:` or `a*b` cannot leave or break the path."""
    return re.sub(r"[^A-Za-z0-9_-]+", "_", label)[:60].strip("_") or "session"


class Runner:
    """Runs a workflow's steps in a trial.

    `start(step, prompt, log_dir, goal, first)` starts the session's terminal and returns it (the launcher builds
    omp's command line there); `git` is the harness's `Git`, `gate()` judges the workspace (the `gate` stop
    condition), `cancelled()` says the run was cancelled, `busy()` that the model server works on a request of the
    trial (not a hung session). The memory guard calls `abort()`."""

    def __init__(self, folder, workspace, workflow, start, git, gate=None, control=None, cancelled=lambda: False,
                 busy=lambda: False, limit=0, poll=None):
        self.folder, self.workspace, self.workflow = Path(folder), Path(workspace), workflow
        self.start, self.git, self.gate_fn, self.control = start, git, gate, control or Control()
        self.cancelled, self.busy, self.limit = cancelled, busy, limit
        self.poll = trial_session.POLL if poll is None else poll
        self.sessions = []
        self.state, self.stopped_by, self.pauses, self.paused_s = "running", None, [], 0.0
        self.t0 = time.monotonic()
        self.term = None
        self._abort = False
        steps = workflow["steps"]
        self.single = len(steps) == 1 and steps[0]["kind"] != "loop"  # a lone session logs where ticket 20 put it

    # the record

    def save(self):
        data = {"state": self.state, "stopped_by": self.stopped_by, "paused_s": round(self.paused_s, 1),
                "pauses": self.pauses, "pause_requested": self.control.pause_requested,
                "stop_requested": self.control.stop_requested, "sessions": self.sessions}
        text = json.dumps(data, indent=1, ensure_ascii=False)
        target = self.folder / FILE
        try:
            tmp = self.folder / (FILE + ".tmp")
            tmp.write_text(text, encoding="utf-8")
            for _ in range(SAVE_TRIES):
                try:
                    tmp.replace(target)
                    return
                except PermissionError:  # a page is reading it just now: Windows will not replace an open file
                    time.sleep(SAVE_WAIT)
            target.write_text(text, encoding="utf-8")  # in place: a reader may see a moment of it half written
            tmp.unlink(missing_ok=True)
        except OSError as exc:  # the record is a view of the trial: it never fails the trial; the next save tries again
            log.warning("loop.json not written: %s", exc)

    def active_seconds(self):
        """Time the trial ran, without the time it was paused: what the limit counts."""
        return time.monotonic() - self.t0 - self.paused_s

    @property
    def guard_stopped(self):
        return self._abort

    def abort(self):
        """The memory guard ended the trial: stop the terminal of the session that runs."""
        self._abort = True
        if self.term is not None:
            self.term.stop()

    # what ends a session early

    def _interrupt(self):
        if self._abort:
            return ABORTED
        if self.cancelled():
            return CANCELLED
        if self.control.stop_requested == "now":
            return STOPPED
        if self.limit and self.active_seconds() >= self.limit:
            return TIME
        return None

    # git

    def head(self):
        return self.git.text(self.workspace, "rev-parse", "HEAD")

    def _retire(self):
        """The previous session's omp is gone before the next starts (the registry refuses a second live terminal)."""
        term = self.term
        if term is not None and term.alive:
            term.stop()
            term.wait_exit()
            if term.alive:
                raise RuntimeError("the previous session's omp does not end")

    def _session(self, step, prompt, label, task):
        if reason := self._interrupt():  # between sessions: cancelled, stopped, the guard or the limit
            self.stopped_by = reason
            return None
        self._retire()
        n = len(self.sessions) + 1
        log_dir = self.folder if self.single else self.folder / LOOP_DIR / f"{n:02d}-{folder_name(label)}"
        goal = step["kind"] == "omp-session" or step.get("stop") == "goal"
        record = {"n": n, "step": step["name"], "label": label, "task": task, "started": _now(), "end": None,
                  "log": None if self.single else (log_dir / "terminal.log").relative_to(self.folder).as_posix(),
                  "session_file": None}
        self.sessions.append(record)
        self.save()
        before = self.head()
        log = trial_session.SessionLog(self.folder / "sessions")
        t0 = time.monotonic()
        self.term = term = self.start(step, prompt, log_dir, goal, first=n == 1)
        reason = trial_session.wait_end(term, log, goal=goal, max_turns=step.get("max_turns", 0),
                                        interrupt=self._interrupt, poll=self.poll, busy=self.busy)
        if reason in POLITE:
            closed = trial_session.close(term, log)
        else:  # gone already, or cut off: nothing to say to omp
            if term.alive and reason not in TRIAL_ENDS:
                term.stop()  # the budget ran out: the loop goes on
            code = term.wait_exit() if not term.alive else None
            log.read()
            closed = {"exit_code": code, "clean": False}
        own = after = None  # unknown when the trial ends here: omp may still write until `trials._end` stops it
        if reason not in TRIAL_ENDS:
            own = self.head()
            if not self.single:  # a lone session's files stay as it left them (ticket 22); a loop's go into git
                try:
                    self.git.commit_all(self.workspace, f"harness: leftovers after {label}")
                except Exception as exc:  # the workspace may be gone or git broken: the session still ended
                    record["git_error"] = f"{type(exc).__name__}: {exc}"
            after = self.head()
        record.update(end=reason, ended=_now(), seconds=round(time.monotonic() - t0, 1),
                      exit_code=closed["exit_code"], clean=closed["clean"],
                      own_commit=None if own is None else own != before,
                      commit=None if after is None else after != before,
                      session_file=log.path.name if log.path else None)
        self.save()
        return record

    # steps

    def run(self):
        """Run every step. {status, error, end, loop}: status 'done', 'failed' (omp crashed), 'cancelled', or None when
        the memory guard ended it (the launcher reads the trial's own state then)."""
        self.save()
        out = {"status": "done", "error": None, "end": "done"}
        for step in self.workflow["steps"]:
            stop = self._loop(step) if step["kind"] == "loop" else self._once(step)
            if stop:
                break
        last = self.sessions[-1] if self.sessions else None
        reason = self.stopped_by
        if reason == CANCELLED:
            out.update(status="cancelled", error="cancelled while it ran", end=CANCELLED)
        elif reason == ABORTED:
            out.update(status=None, end=ABORTED)
        elif reason in (TIME, HUNG_END, STOPPED):
            out["end"] = reason
        elif reason == "failed":
            out.update(status="failed", error=f"omp exited with code {last['exit_code']}", end="failed")
        self.state = "ended"
        if out["end"] == TIME:
            out["time_limit_s"] = self.limit
        self.save()
        out["omp_exit_code"] = last["exit_code"] if last else None
        out["loop"] = {"sessions": len(self.sessions), "stopped_by": self.stopped_by,
                       "paused_s": round(self.paused_s, 1),
                       "commits": sum(1 for s in self.sessions if s.get("commit"))}
        return out

    def _once(self, step):
        """A session step: stop reason (truthy) when the trial must end now."""
        label = step["name"]
        record = self._session(step, step.get("goal") or step["prompt"], label, None)
        return record is None or self._after(record)

    def _after(self, record):
        """What follows a session: a crash or an interrupt ends the trial. True when the trial ends."""
        reason = record["end"] if record["end"] in TERMINAL_ENDS else None
        if record["end"] == EXITED and record["exit_code"] not in (0, None):
            reason = "failed"
        if reason:
            self.stopped_by = reason
            return True
        if self.control.stop_requested:  # "after this session": the session ended by itself
            self.stopped_by = STOPPED
            return True
        return False

    def _open_task(self, file):
        path = self.workspace / file
        if not path.is_file():
            return None
        found = workflows.open_tasks(path.read_text(encoding="utf-8", errors="replace"))
        return found[0] if found else None

    def _condition(self, cond, loop, count, stalls):
        kind = cond["kind"]
        if kind == "sessions":
            return count >= cond["n"]
        if kind == "no-open":
            return self._open_task(loop["task_file"]) is None
        if kind == "no-commit":
            return stalls >= cond["n"]
        if kind == "gate":
            if self.gate_fn is None:
                return False
            verdict = self.gate_fn()
            self.sessions[-1]["gate_ok"] = verdict.get("ok")
            self.save()
            return verdict.get("ok") is True
        return False

    def _loop(self, loop):
        """Run a loop step. True when the trial ends (an interrupt, a crash, the owner's stop)."""
        count = stalls = rounds = 0
        wants_task = any("{task}" in s["prompt"] for s in loop["body"])
        missing = loop.get("first_while_missing")
        while True:
            if not loop.get("first_prompt"):
                first = False
            elif missing:  # loop.ps1's plan session: while docs/DESIGN.md does not exist
                first = not (self.workspace / missing).exists()
            else:
                first = rounds == 0
            task = self._open_task(loop["task_file"]) if loop.get("task_file") else None
            if first:
                batch = [({"name": loop.get("first_name") or "first", "kind": "session",
                           "prompt": loop["first_prompt"]}, None)]
            else:
                if wants_task and task is None:
                    self.stopped_by = "no-open"
                    return False
                batch = [(s, task) for s in loop["body"]]
            for at, (step, task_id) in enumerate(batch):
                number = len(self.sessions) + 1
                label = f"{step['name']}-{task_id}" if task_id else step["name"]
                record = self._session(step, workflows.render(step["prompt"], task_id, number), label, task_id)
                if record is None:
                    return True
                count += 1
                stalls = 0 if record["commit"] else stalls + 1  # (a session that ends the trial is not looked at)
                if self._after(record):
                    return True
                for cond in loop["until"]:
                    if cond["kind"] not in SESSION_CONDITIONS and at < len(batch) - 1:
                        continue  # the others are looked at when the round is over (a review follows its work)
                    if self._condition(cond, loop, count, stalls):
                        self.stopped_by = cond["kind"]
                        return False
                if self._hold():
                    return True
            rounds += 1

    def _hold(self):
        """After a session: stay paused while the owner asks it. True when the trial ends meanwhile."""
        if self.control.stop_requested:
            self.stopped_by = STOPPED
            return True
        if not self.control.pause_requested:
            return False
        self.state = "paused"
        began = time.monotonic()
        pause = {"start": _now(), "end": None}
        self.pauses.append(pause)
        self.save()
        self.control.paused = True  # after the record says so: whoever sees it paused reads "paused" in loop.json
        try:
            while self.control.pause_requested and not self.control.stop_requested:
                if self._abort:
                    self.stopped_by = ABORTED
                    return True
                if self.cancelled():
                    self.stopped_by = CANCELLED
                    return True
                self.control.wake.wait(self.poll)
                self.control.wake.clear()
        finally:
            self.paused_s += time.monotonic() - began
            pause["end"] = _now()
            self.state = "running"
            self.save()
            self.control.paused = False
        if self.control.stop_requested:
            self.stopped_by = STOPPED
            return True
        return False
