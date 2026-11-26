"""Process limits (ticket 35, Q47): a Windows Job Object around everything an agent starts (omp under a trial's
terminal, the gate's product checks, and later the products the play page starts). Called by trials and, later, the
play page.

- Kill on close: closing the limits (the trial ended) terminates every process in the job, grandchildren included.
  Children inherit the job, and breakaway is not allowed, so nothing escapes. A grandchild is only contained when the
  parent is assigned before it spawns: `add` right after the spawn; omp takes seconds to start its own children.
- Memory cap: a Windows job memory limit only makes allocations fail, it kills nothing. So a watcher thread sums the
  processes' private bytes (commit, the number the commit limit is about) every `poll` seconds and, over the cap,
  records each process (pid, name, memory) and terminates the job. The job's own hard limit sits 256 MiB above the cap
  as the backstop for an allocation that outruns the poll. A watcher that cannot read the processes `WATCH_FAILURES`
  times in a row says so in `record()["watch_errors"]` and the log: the cap is then not enforced.
- Records: `record()` is what a trial stores: the cap, every kill with its reason and the memory at the kill. Each
  kill is also appended to `log` (a .jsonl file) as it happens, so a crash does not lose it.

Default cap, `default_cap`: the machine may use 85 % of its RAM; whatever is in use at the trial's start (the model
server loaded, Windows, the owner's programs) is already spent, so the budget is 85 % of total RAM minus the RAM in
use then. It is also bounded by the commit headroom (commit limit, RAM + page file, minus what is committed, minus a
margin): the crashes on this PC came from commit running out. A budget under `MIN_CAP` is refused (`NoRoom`), not
raised to the minimum: that would push the PC past 85 %.
"""

import ctypes
import json
import logging
import threading
import time
from ctypes import wintypes
from pathlib import Path

import psutil
import win32api
import win32con
import win32job

log = logging.getLogger(__name__)

MIB = 1 << 20
RAM_SHARE = 0.85
MIN_CAP = 1024 * MIB  # a budget under this would kill the agent's own shells at once
COMMIT_MARGIN = 1024 * MIB  # kept free below the commit limit
HARD_HEADROOM = 256 * MIB  # the job's own limit sits this far above the cap
WATCH_FAILURES = 3


class NoRoom(Exception):
    """The PC has no memory budget left for an agent: it is already near 85 % RAM (or its commit limit)."""


class _PerformanceInfo(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("CommitTotal", ctypes.c_size_t), ("CommitLimit", ctypes.c_size_t),
                ("CommitPeak", ctypes.c_size_t), ("PhysicalTotal", ctypes.c_size_t),
                ("PhysicalAvailable", ctypes.c_size_t), ("SystemCache", ctypes.c_size_t),
                ("KernelTotal", ctypes.c_size_t), ("KernelPaged", ctypes.c_size_t),
                ("KernelNonpaged", ctypes.c_size_t), ("PageSize", ctypes.c_size_t),
                ("HandleCount", wintypes.DWORD), ("ProcessCount", wintypes.DWORD),
                ("ThreadCount", wintypes.DWORD)]


def commit():
    """(commit limit, committed) in bytes, from Windows' GetPerformanceInfo."""
    info = _PerformanceInfo()
    info.cb = ctypes.sizeof(info)
    if not ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(info), info.cb):
        raise OSError("GetPerformanceInfo failed")
    return info.CommitLimit * info.PageSize, info.CommitTotal * info.PageSize


def default_cap(total=None, used=None, commit_limit=None, committed=None):
    """The bytes the agent's processes may hold together so the machine stays under 85 % RAM and short of its commit
    limit: min(85 % of total RAM - RAM in use now, commit limit - committed - margin); called with the server loaded.
    NoRoom when that is under MIN_CAP."""
    mem = psutil.virtual_memory()
    total = mem.total if total is None else total
    used = mem.used if used is None else used
    if commit_limit is None or committed is None:
        commit_limit, committed = commit()
    cap = min(int(RAM_SHARE * total) - used, commit_limit - committed - COMMIT_MARGIN)
    if cap < MIN_CAP:
        raise NoRoom(f"PC already near 85 % RAM: {max(cap, 0) // MIB} MiB left for the agent "
                     f"(under the {MIN_CAP // MIB} MiB minimum)")
    return cap


class ProcessLimits:
    def __init__(self, cap_bytes, poll=1.0, log=None):
        self.cap_bytes = int(cap_bytes)
        self.poll = poll
        self.kills = []
        self.watch_errors = []
        self._log_path = Path(log) if log else None
        self._lock = threading.Lock()  # kills and errors
        self._close_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._closed = False
        self._job = win32job.CreateJobObject(None, "")
        info = win32job.QueryInformationJobObject(self._job, win32job.JobObjectExtendedLimitInformation)
        info["BasicLimitInformation"]["LimitFlags"] = (win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                                                       | win32job.JOB_OBJECT_LIMIT_JOB_MEMORY)
        info["JobMemoryLimit"] = self.cap_bytes + HARD_HEADROOM
        win32job.SetInformationJobObject(self._job, win32job.JobObjectExtendedLimitInformation, info)

    def add(self, pid):
        """Put a process (and with it everything it starts from now on) in the job."""
        handle = win32api.OpenProcess(win32con.PROCESS_SET_QUOTA | win32con.PROCESS_TERMINATE, False, pid)
        try:
            win32job.AssignProcessToJobObject(self._job, handle)
        finally:
            win32api.CloseHandle(handle)

    def pids(self):
        return list(win32job.QueryInformationJobObject(self._job, win32job.JobObjectBasicProcessIdList))

    def _snapshot(self):
        """[(pid, name, private bytes)] of the job's live processes."""
        rows = []
        for pid in self.pids():
            try:
                p = psutil.Process(pid)
                rows.append((pid, p.name(), p.memory_info().private))
            except psutil.Error:
                continue
        return rows

    def watch(self):
        """Start the memory watcher."""
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def _run(self):
        failures = 0
        while not self._stop.wait(self.poll):
            try:
                rows = self._snapshot()
                failures = 0
                if sum(r[2] for r in rows) > self.cap_bytes:
                    self._kill(rows, "memory cap")
                    return
            except Exception as exc:  # a vanished process is skipped in _snapshot; this is the job itself failing
                failures += 1
                if failures == WATCH_FAILURES:
                    message = f"the memory cap is not enforced: reading the job failed {failures} times: " \
                              f"{type(exc).__name__}: {exc}"
                    log.error(message)
                    with self._lock:
                        self.watch_errors.append(message)

    def _kill(self, rows, reason):
        now = time.time()
        entries = [{"pid": pid, "name": name, "memory_bytes": mem, "reason": reason, "time": now}
                   for pid, name, mem in rows]
        with self._lock:
            self.kills += entries
        if self._log_path is not None:
            try:
                with open(self._log_path, "a", encoding="utf-8") as f:
                    f.writelines(json.dumps(e) + "\n" for e in entries)
            except OSError as exc:
                log.error("process limits: could not write %s: %s", self._log_path, exc)
        try:
            win32job.TerminateJobObject(self._job, 1)
        except Exception:
            pass

    def record(self):
        """What a trial stores: the cap, every kill, and a watcher that could not read the job."""
        with self._lock:
            return {"cap_bytes": self.cap_bytes, "kills": list(self.kills), "watch_errors": list(self.watch_errors)}

    def close(self):
        """The trial ended: kill whatever still runs in the job, grandchildren included, and release it. Safe to call
        again and from several threads; the handle is closed only once the watcher is gone."""
        with self._close_lock:
            if self._closed:
                return
            self._stop.set()
            if self._thread is not None and self._thread is not threading.current_thread():
                self._thread.join(timeout=10)
                if self._thread.is_alive():  # still inside a query: the job is terminated, the handle left to the OS
                    self._kill(self._snapshot(), "trial ended")
                    self._closed = True
                    return
            rows = self._snapshot()
            if rows:
                self._kill(rows, "trial ended")
            self._closed = True
            self._job.Close()
