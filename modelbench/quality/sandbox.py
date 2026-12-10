"""The sandbox model-written code runs in (the code tests now, the agent tickets' exercises and projects later).

`run_python(files, main)` writes `files` into a fresh directory under `<MODELBENCH_HOME>/work/` and runs `main` there
with this app's Python (`-I`: no user site, no PYTHON* variables, the script's folder not on sys.path) and:

- a scrubbed environment: only what Windows and Python need to start (SYSTEMROOT, a PATH of Python's folder and
  System32), TEMP, TMP and the home folders pointed at the work directory; none of the owner's variables (no tokens,
  no proxies)
- no stdin, stdout and stderr into files (a child that keeps a pipe open can't hang the run), their tails returned
- a wall-clock limit, and a Windows Job Object holding the process and everything it starts: a memory limit for the
  whole tree (an allocation past it fails), a CPU-time limit, no crash dialog, and on the way out every process in it
  killed, whatever happened
- the directory deleted afterwards

It limits accidents; it does not jail the code. The process runs as the owner, so it can still read and write files
outside the work directory, and open network connections. That residual risk is the spec's decision 3.

The memory guard sees the sandbox's memory as it sees everything: it watches the machine's RAM and commit.
"""

import ctypes
import os
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

import win32api
import win32con
import win32file
import win32job

from .. import config

TAIL = 4000  # characters of stdout and stderr kept
MEMORY_MIB = 4096  # EvalPlus's default limit per solution (EVALPLUS_MAX_MEMORY_BYTES)
CREATE_SUSPENDED = 0x4
ASSOCIATE_COMPLETION_PORT = 7  # JobObjectAssociateCompletionPortInformation
# job notifications (winnt.h): the job's CPU time ran out, a process or the job hit the memory limit
END_OF_JOB_TIME, PROCESS_MEMORY_LIMIT, JOB_MEMORY_LIMIT = 1, 9, 10


@dataclass(frozen=True)
class Result:
    exit_code: int | None  # None when a limit killed it
    stdout: str
    stderr: str
    timed_out: bool  # the wall-clock or CPU-time limit
    over_memory: bool  # the job's memory limit refused an allocation
    peak_mib: float  # the whole tree's peak committed memory (Windows counts a refused allocation in it)
    seconds: float

    def as_dict(self):
        return asdict(self)


def work_root():
    """Where each run's fresh directory is made."""
    return config.home() / "work"


def environment(work):
    """The child's whole environment."""
    root = os.environ.get("SYSTEMROOT", r"C:\Windows")
    return {"SYSTEMROOT": root, "WINDIR": root, "PATH": os.pathsep.join([str(Path(sys.executable).parent),
                                                                          str(Path(root) / "System32")]),
            "TEMP": str(work), "TMP": str(work), "USERPROFILE": str(work), "HOME": str(work)}


class _Job:
    """A Job Object whose processes die with it, with a completion port for its notifications."""

    def __init__(self, memory_mib, cpu_s):
        self.handle, self.port = win32job.CreateJobObject(None, ""), None
        try:
            self._limit(memory_mib, cpu_s)
        except BaseException:
            self.close()
            raise

    def _limit(self, memory_mib, cpu_s):
        info = win32job.QueryInformationJobObject(self.handle, win32job.JobObjectExtendedLimitInformation)
        info["BasicLimitInformation"]["LimitFlags"] = (
            win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | win32job.JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION
            | win32job.JOB_OBJECT_LIMIT_JOB_MEMORY | win32job.JOB_OBJECT_LIMIT_JOB_TIME)
        info["BasicLimitInformation"]["PerJobUserTimeLimit"] = int(cpu_s * 10_000_000)  # 100 ns units
        info["JobMemoryLimit"] = memory_mib << 20
        win32job.SetInformationJobObject(self.handle, win32job.JobObjectExtendedLimitInformation, info)
        self.port = win32file.CreateIoCompletionPort(win32file.INVALID_HANDLE_VALUE, None, 0, 1)
        # pywin32 can't set this class: JOBOBJECT_ASSOCIATE_COMPLETION_PORT {CompletionKey, CompletionPort}
        port = (ctypes.c_void_p * 2)(1, int(self.port))
        if not ctypes.windll.kernel32.SetInformationJobObject(
                ctypes.c_void_p(int(self.handle)), ASSOCIATE_COMPLETION_PORT, port, ctypes.sizeof(port)):
            raise ctypes.WinError()

    def adopt(self, proc):
        """Put a suspended process in the job, then let it run: nothing it starts can escape the job."""
        win32job.AssignProcessToJobObject(self.handle, int(proc._handle))
        if ctypes.windll.ntdll.NtResumeProcess(int(proc._handle)) != 0:
            raise OSError("could not resume the sandboxed process")

    def kill(self, wait_s=5.0):
        """Kill every process in the job and wait until none is left; a process that outlives the wait raises."""
        win32job.TerminateJobObject(self.handle, 1)
        deadline = time.monotonic() + wait_s
        while (left := self.active()) and time.monotonic() < deadline:
            time.sleep(0.02)
        if left:
            raise OSError(f"{left} sandboxed process(es) still running {wait_s} s after the job was killed")

    def active(self):
        """How many processes the job still holds."""
        return win32job.QueryInformationJobObject(
            self.handle, win32job.JobObjectBasicAccountingInformation)["ActiveProcesses"]

    def peak_mib(self):
        info = win32job.QueryInformationJobObject(self.handle, win32job.JobObjectExtendedLimitInformation)
        return round(info["PeakJobMemoryUsed"] / 2**20, 1)

    def messages(self):
        """The notifications the job has queued."""
        # by ctypes: a job message's OVERLAPPED is a process id, which pywin32 would dereference
        out = set()
        message, key, pid = ctypes.c_ulong(), ctypes.c_size_t(), ctypes.c_void_p()
        while ctypes.windll.kernel32.GetQueuedCompletionStatus(
                ctypes.c_void_p(int(self.port)), ctypes.byref(message), ctypes.byref(key), ctypes.byref(pid), 0):
            out.add(message.value)
        return out

    def close(self):
        if self.port is not None:
            win32api.CloseHandle(self.port)
        win32api.CloseHandle(self.handle)


def _tail(path):
    """The last TAIL characters of a file the code wrote (only its end is read: it may have written gigabytes)."""
    if not path.exists():
        return ""
    with open(path, "rb") as f:
        f.seek(max(0, f.seek(0, os.SEEK_END) - TAIL * 4))
        return f.read().decode("utf-8", "replace")[-TAIL:]


def run_python(files, main, time_limit_s, memory_mib=MEMORY_MIB):
    """Run `main` of `files` ({name: text}) in a fresh work directory under the sandbox's limits: a Result."""
    work = work_root() / f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
    work.mkdir(parents=True)
    try:
        for name, text in files.items():
            (work / name).parent.mkdir(parents=True, exist_ok=True)
            (work / name).write_text(text, encoding="utf-8", newline="\n")
        job = _Job(memory_mib, cpu_s=time_limit_s)
        try:
            with open(work / ".stdout", "wb") as out, open(work / ".stderr", "wb") as err:
                started = time.monotonic()
                proc = subprocess.Popen([sys.executable, "-I", "-B", "-X", "utf8", main], cwd=work,
                                        env=environment(work), stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                        creationflags=CREATE_SUSPENDED | win32con.CREATE_NO_WINDOW)
                try:
                    job.adopt(proc)
                    exit_code, timed_out = proc.wait(timeout=time_limit_s), False
                except subprocess.TimeoutExpired:
                    exit_code, timed_out = None, True
                finally:
                    job.kill()
                    if proc.poll() is None:  # never adopted (still suspended, outside the job)
                        proc.kill()
                    proc.wait()
                seconds = time.monotonic() - started
            messages = job.messages()
            timed_out = timed_out or END_OF_JOB_TIME in messages
            over_memory = bool(messages & {PROCESS_MEMORY_LIMIT, JOB_MEMORY_LIMIT})
            return Result(exit_code=None if timed_out else exit_code, stdout=_tail(work / ".stdout"),
                          stderr=_tail(work / ".stderr"), timed_out=timed_out, over_memory=over_memory,
                          peak_mib=job.peak_mib(), seconds=round(seconds, 3))
        finally:
            job.close()
    finally:
        shutil.rmtree(work, ignore_errors=True)
