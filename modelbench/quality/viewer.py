"""inspect view on the quality runs' .eval logs: one process the app starts the first time a run page asks, serving
`<MODELBENCH_HOME>/inspect` on 127.0.0.1, and stops when the app stops. A run's log opens at `#/logs/<path>`."""

import socket
import subprocess
import sys
import threading
import time
from urllib.parse import quote

from .. import procs
from ..adapters import NO_WINDOW
from .suite import logs_root

DEFAULT_PORT = 7575  # inspect's own default
_lock = threading.Lock()
_proc = None


def _listening(port):
    with socket.socket() as s:
        s.settimeout(0.2)
        return s.connect_ex(("127.0.0.1", port)) == 0


def command(port):
    return [sys.executable, "-m", "inspect_ai", "view", "--log-dir", str(logs_root()), "--host", "127.0.0.1",
            "--port", str(port), "--recursive", "--display", "plain"]


def url(port, log):
    """Where inspect view shows `log` (a path under the logs folder, as a run's result lists it)."""
    return f"http://127.0.0.1:{port}/#/logs/{quote(log)}"


def ensure(port=DEFAULT_PORT, timeout=30):
    """Start inspect view unless ours runs; wait until it listens. RuntimeError when the port is someone else's or
    the viewer doesn't come up."""
    global _proc
    with _lock:
        if _proc is not None and _proc.poll() is None:
            return
        if _listening(port):
            raise RuntimeError(f"port {port} is taken by another program; set inspect_view_port to a free one")
        logs_root().mkdir(parents=True, exist_ok=True)
        _proc = subprocess.Popen(command(port), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL, creationflags=NO_WINDOW)
        deadline = time.monotonic() + timeout
        while not _listening(port):
            if _proc.poll() is not None or time.monotonic() > deadline:
                stop_locked()
                raise RuntimeError("inspect view did not start; try `uv run inspect view --log-dir "
                                   f"{logs_root()}` in a terminal for its error")
            time.sleep(0.2)


def stop_locked():
    global _proc
    if _proc is not None:
        procs.stop_tree(_proc, timeout=5)
        _proc = None


def stop():
    with _lock:
        stop_locked()
