"""The local app: the JSON API and the UI on one server at 127.0.0.1:<ui_port>, opened in an Edge app window, with
the run queue's worker on a thread of its own and the servers the owner starts from the UI.

A second `modelbench ui` finds the port taken by the running app and opens a window on it instead.
"""

import logging
import os
import shutil
import subprocess
import threading
from pathlib import Path

import httpx
from fastapi import APIRouter, HTTPException

from . import config, machine, views, worker
from .procs import Busy, port_taken
from .store import Store

HOST = "127.0.0.1"
EDGE_PATHS = [Path(os.environ.get(var, "")) / "Microsoft" / "Edge" / "Application" / "msedge.exe"
              for var in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA")]
# ports that belong to others on this PC: never the UI's, never a server's of ours
RESERVED_PORTS = {8080: "the brain's llama-server", 8081: "the brain's embeddings server",
                  8765: "bmoe-server's default and the brain's dashboard", 9931: "this llama.cpp build's default"}
QUEUE_EVERY = 2.0  # seconds between two looks at the queue while it is idle
STOP_WAIT = 30  # seconds the app's shutdown waits for a cancelled run to end

log = logging.getLogger("modelbench")


def store():
    """A connection for the calling thread (SQLite connections stay on the thread that opened them)."""
    return Store(config.db_path())


# the JSON API: read-only, for the UI's live views and anything else on this PC

API = APIRouter(prefix="/api")


@API.get("/health")
def health():
    return {"app": "modelbench", "pid": os.getpid()}


@API.get("/runs")
def api_runs(limit: int = 200):
    """The results table: one row per run, newest first."""
    with store() as s:
        return [views.result_row(r) for r in s.runs(limit)]


def _run(s, run_id):
    run = s.run(run_id)
    if run is None:
        raise HTTPException(404, f"no run {run_id}")
    return run


@API.get("/runs/{run_id}")
def api_run(run_id: int):
    with store() as s:
        return _run(s, run_id)


@API.get("/runs/{run_id}/log")
def api_log(run_id: int, grep: str | None = None, kind: str | None = None, after: int | None = None):
    """A run's log lines; `grep` searches raw lines and parsed fields, `after` a seq for a live tail."""
    with store() as s:
        _run(s, run_id)
        return s.lines(run_id, grep=grep, kind=kind, after=after)


@API.get("/runs/{run_id}/telemetry")
def api_telemetry(run_id: int, after: int | None = None):
    with store() as s:
        _run(s, run_id)
        return s.telemetry(run_id, after=after)


@API.get("/runs/{run_id}/samples")
def api_samples(run_id: int):
    with store() as s:
        _run(s, run_id)
        return s.samples(run_id)


# starting the app

def open_edge(url):
    """Open `url` in a new Edge app window."""
    edge = shutil.which("msedge") or next((str(p) for p in EDGE_PATHS if p.is_file()), None)
    if edge is None:
        raise Busy(f"Microsoft Edge was not found; open {url} in a browser")
    subprocess.Popen([edge, f"--app={url}"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL)


def _is_modelbench(port):
    try:
        return httpx.get(f"http://{HOST}:{port}/api/health", timeout=2, trust_env=False).json().get(
            "app") == "modelbench"
    except (httpx.HTTPError, ValueError, AttributeError):
        return False


def launch(port, open_window=open_edge, serve=None):
    """Serve the app on `port`, or, when the app already runs there, open a window on it: "served" or "opened".
    Busy when something else holds the port, or the port belongs to another program on this PC."""
    if port in RESERVED_PORTS:
        raise Busy(f"port {port} is taken by {RESERVED_PORTS[port]}; choose another ui_port")
    if port_taken(HOST, port):
        if not _is_modelbench(port):
            raise Busy(f"something else listens on {HOST}:{port}; set another ui_port (`modelbench ui --port`)")
        open_window(f"http://{HOST}:{port}/")
        return "opened"
    (serve or _serve)(port)
    return "served"


class QueueWorker:
    """Runs the queue on a thread of its own while the app is up: whenever runs wait, no server the owner started
    from the UI is up, and no other process is the worker."""

    def __init__(self, paused=lambda: False, every=QUEUE_EVERY):
        self.paused, self.every = paused, every
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="queue-worker", daemon=True)

    def start(self):
        self._thread.start()

    def _loop(self):
        while not self._stop.wait(self.every):
            if self.paused():
                continue
            try:
                with store() as s:
                    if s.next_queued() is not None and not worker.worker(s):
                        worker.drain(s, stop=self._stop.is_set)
            except Exception:  # a bug in one run: it is stored failed with its reason; keep serving the queue
                log.exception("the queue worker hit an error")

    def stop(self):
        """Stop taking runs; a running run is cancelled (the server stopped within a second) and waited for. No
        parameters: NiceGUI hands a shutdown handler that takes one the App."""
        self._stop.set()
        with store() as s:
            for run in s.runs(limit=10, status=("running",)):
                if run["kind"] in worker.QUEUED_KINDS and (holder := worker.worker(s)) and holder["pid"] == os.getpid():
                    worker.cancel(s, run["id"])
        self._thread.join(STOP_WAIT)


def _open_or_say(url):
    try:
        open_edge(url)
    except Busy as exc:  # no Edge: the app still serves
        print(f"modelbench: {exc}")


def _serve(port, open_window=_open_or_say):
    """Run the API and the UI until stopped (Ctrl+C), the queue worker beside them; Edge opens once it listens."""
    from nicegui import app, background_tasks, run, ui

    from . import ui as pages
    from .quality import viewer

    with store() as s:
        s.import_defaults(config.load_defaults())  # settings added since this database was made
        worker.recover(s)
    app.include_router(API)
    queue = QueueWorker(paused=pages.SESSIONS.any_running)
    app.on_startup(queue.start)
    # the machine's label takes seconds to read the first time: read it now, so /overview opens at once
    app.on_startup(lambda: background_tasks.create(run.io_bound(machine.facts)))
    app.on_startup(lambda: open_window(f"http://{HOST}:{port}/"))
    app.on_shutdown(queue.stop)
    app.on_shutdown(pages.SESSIONS.stop_all)
    app.on_shutdown(viewer.stop)
    app.on_shutdown(pages.MONITOR.stop)
    ui.run(pages.root, host=HOST, port=port, title="modelbench", reload=False, show=False,
           show_welcome_message=False, favicon="📊")
