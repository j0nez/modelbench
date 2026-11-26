"""Process limits (ticket 35, Q47): a Windows Job Object around everything an agent starts (omp under a trial's
terminal, and later the products the play page starts). Called by trials and, later, the play page.

- Kill on close: closing the limits (the trial ended) terminates every process in the job, grandchildren included.
  Children inherit the job, and breakaway is not allowed, so nothing escapes. A grandchild is only contained when the
  parent is assigned before it spawns: `add` right after the spawn; omp takes seconds to start its own children.
- Memory cap: a Windows job memory limit only makes allocations fail, it kills nothing. So a watcher thread sums the
  processes' private bytes (commit, the number the commit limit is about) every `poll` seconds and, over the cap,
  records each process (pid, name, memory) and terminates the job. The job's own hard limit sits 256 MiB above the cap
  as the backstop for an allocation that outruns the poll.
- Records: `record()` is what a trial stores: the cap, and every kill with its reason and the memory at the kill.

Default cap, `default_cap`: the machine may use 85 % of its RAM; whatever is in use at the trial's start (the model
server loaded, Windows, the owner's programs) is already spent, so the agent's budget is 85 % of total RAM minus the
RAM in use then, never below `MIN_CAP`.
"""

import threading
import time

import psutil
import win32api
import win32con
import win32job

MIB = 1 << 20
RAM_SHARE = 0.85
MIN_CAP = 1024 * MIB  # a budget under this would kill the agent's own shells at once
HARD_HEADROOM = 256 * MIB  # the job's own limit sits this far above the cap


def default_cap(total=None, used=None):
    """The bytes the agent's processes may hold together so the machine stays under 85 % RAM: 85 % of total RAM
    minus what is in use now (called with the server loaded)."""
    mem = psutil.virtual_memory()
    total = mem.total if total is None else total
    used = mem.used if used is None else used
    return max(int(RAM_SHARE * total) - used, MIN_CAP)


class ProcessLimits:
    def __init__(self, cap_bytes, poll=1.0):
        self.cap_bytes = int(cap_bytes)
        self.poll = poll
        self.kills = []
        self._lock = threading.Lock()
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
        if self._closed:
            return []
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
        while not self._stop.wait(self.poll):
            try:
                rows = self._snapshot()
                if sum(r[2] for r in rows) > self.cap_bytes:
                    self._kill(rows, "memory cap")
                    return
            except Exception:  # the watcher must not die on a vanished process
                continue

    def _kill(self, rows, reason):
        now = time.time()
        with self._lock:
            self.kills += [{"pid": pid, "name": name, "memory_bytes": mem, "reason": reason, "time": now}
                           for pid, name, mem in rows]
        try:
            win32job.TerminateJobObject(self._job, 1)
        except Exception:
            pass

    def record(self):
        """What a trial stores: the cap and every kill."""
        with self._lock:
            return {"cap_bytes": self.cap_bytes, "kills": list(self.kills)}

    def close(self):
        """The trial ended: kill whatever still runs in the job, grandchildren included, and release it."""
        if self._closed:
            return
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=5)
        rows = self._snapshot()
        if rows:
            self._kill(rows, "trial ended")
        self._closed = True
        self._job.Close()
