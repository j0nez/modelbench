"""A run from start to stored result: its row, its captured log, its provenance, and what its log says (summary,
backend, flags). `check` starts a server, waits until it is ready, warms it up and stops it; `cli_run` runs bmoe-cli
once; `import_log` stores a log saved elsewhere; `reparse` re-reads a run's stored lines with the current parsers.
"""

import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from . import config, hwinfo, procs, telemetry
from .adapters import NO_WINDOW, BmoeServer, Launch, LlamaServer, NotReady, ServerExited, argv_of, run_bmoe_cli
from .capture import LogCapture
from .parse import detect_backend, parse_line, summarize
from .procs import Busy
from .store import Store

ADAPTERS = {"llamacpp": LlamaServer, "bmoe-server": BmoeServer}
FAMILIES = {"llamacpp": "llamacpp", "bmoe-server": "bmoe", "bmoe-cli": "bmoe"}
CHECK_PROMPT = "Name three primary colours, one word each."
DEFAULT_CTX = 4096
DERIVED_FLAGS = {"backend-unknown", "log-errors"}


class RunError(RuntimeError):
    """A run can't start: an unknown model or server, or a server of the wrong kind."""


def server_version(argv):
    """The first line `<exe> --version` prints (both streams), or None."""
    try:
        done = subprocess.run([*argv, "--version"], capture_output=True, text=True, timeout=30,
                              creationflags=NO_WINDOW, encoding="utf-8", errors="replace")
    except (OSError, subprocess.SubprocessError):
        return None
    lines = [line.strip() for line in (done.stdout + "\n" + done.stderr).splitlines() if line.strip()]
    return lines[0] if lines else None


def finalize(store, run_id):
    """Fold the run's parsed log lines into its summary, backend and flags."""
    events = [(line["kind"], line["fields"], line["text"]) for line in store.lines(run_id) if line["kind"]]
    summary = summarize(events)
    backend, evidence = detect_backend(events)
    flags = [f for f in store.run(run_id)["flags"] if f not in DERIVED_FLAGS]
    if backend is None:
        flags.append("backend-unknown")
    if summary.get("error"):
        flags.append("log-errors")
    store.update_run(run_id, summary=summary, backend=backend, backend_evidence=evidence, flags=flags)
    return store.run(run_id)


def resolve(store, server_name, model_name, kinds):
    server, model = store.server(server_name), store.model(model_name)
    if server is None:
        raise RunError(f"no server {server_name!r}; `modelbench servers` lists them")
    if model is None:
        raise RunError(f"no model {model_name!r}; `modelbench models` lists them")
    if server["kind"] not in kinds:
        raise RunError(f"server {server_name!r} is a {server['kind']}, this needs one of: {', '.join(kinds)}")
    return server, model


def make_adapter(server, argv, launch, capture):
    """The adapter for a server row (bmoe-server gets the app's own settings folder)."""
    extra = (config.home() / "bmoe-data",) if server["kind"] == "bmoe-server" else ()
    return ADAPTERS[server["kind"]](argv, launch, capture, *extra)


def provenance(store, server, model, argv, launch, info=None):
    return {"model": store.model_provenance(model),
            "server": {"name": server["name"], "kind": server["kind"], "exe": server["exe"],
                       "version": server_version(argv)},
            "launch": {"ctx": launch.ctx, "host": launch.host, "port": launch.port, "flags": launch.flags},
            "info": info}


class Stopped(RuntimeError):
    """The memory guard or a cancel stopped a suite run between two requests."""


class MemoryGuard(RuntimeError):
    """The memory guard stopped a server while it loaded."""


class Session:
    """A server the app starts with a model and keeps running until `stop`, stored as a run of `kind` (`serve` for
    the owner's own use from the UI, `check` for a check) with its log. A `watch`ed session is sampled like a suite
    run: a baseline before the start, telemetry every tick, and the memory guard, which stops the server when RAM or
    commit reach their limit. Each call opens its own database connection, so start and stop may come from different
    threads."""

    def __init__(self, db_path, server_name, model_name, ctx=None, port=None, flags=(), kind="serve", watch=True,
                 probe=None):
        self.db_path, self.kind, self.watch, self.probe = db_path, kind, watch, probe
        with Store(db_path) as store:
            self.server, self.model = resolve(store, server_name, model_name, ADAPTERS)
        self.argv = argv_of(self.server["exe"])
        self.launch = Launch(Path(self.model["path"]), ctx or self.model["ctx"] or DEFAULT_CTX, self.server["host"],
                             port or self.server["port"], [*self.server["flags"], *flags])
        self.run_id = self.adapter = self.capture = self.info = self.sampler = None
        self._own_probe = False
        self._stop_lock = threading.Lock()

    @property
    def running(self):
        """Whether the server process is alive (loading or ready)."""
        return self.adapter is not None and self.adapter.proc is not None and self.adapter.proc.poll() is None

    @property
    def loading(self):
        return self.running and self.info is None

    @property
    def pid(self):
        return self.adapter and self.adapter.pid

    @property
    def tripped(self):
        """(status, message) once the memory guard stopped the server, else None."""
        return self.sampler and self.sampler.tripped

    def start(self, timeout=None):
        """Start the server and wait until it is ready. Busy (no run kept) when another model server runs or the port
        is taken; when the server fails to come up the run is stored `failed` and the error raised."""
        family = FAMILIES[self.server["kind"]]
        with Store(self.db_path) as store:
            self.run_id = store.new_run(self.kind, family=family, model_id=self.model["id"],
                                        server_id=self.server["id"], ctx=self.launch.ctx)
            self.capture = LogCapture(self.db_path, self.run_id, family)
            self.adapter = make_adapter(self.server, self.argv, self.launch, self.capture)
            store.update_run(self.run_id, command=self.adapter.command())
            timeout = timeout or store.setting("ready_timeout_s", 600)
            if self.watch:
                self._own_probe = self.probe is None
                self.probe = self.probe or telemetry.Probe(
                    hwinfo_pattern=store.setting("hwinfo_pattern", hwinfo.PATTERN))
                adapter = self.adapter
                self.sampler = telemetry.Sampler(self.db_path, self.run_id, self.probe.read, pid=lambda: adapter.pid,
                                                 ram_limit_pct=store.setting("ram_limit_pct", 85),
                                                 commit_limit_pct=store.setting("commit_limit_pct", 90),
                                                 on_trip=lambda status: adapter.kill())
        try:
            if self.sampler:
                procs.refuse_if_busy(self.launch.host, self.launch.port)  # before a baseline that would be wasted
                with Store(self.db_path) as store:
                    store.update_run(self.run_id, baseline=self.sampler.baseline(store))
                self.sampler.start()
            self.adapter.ensure_loaded()
            ready_s = self.adapter.wait_ready(timeout)
            self.info = self.adapter.info()
            if self.sampler:
                self.sampler.steady()
        except Busy:
            self._close_watch()
            self.capture.close()
            with Store(self.db_path) as store:
                store.delete_run(self.run_id)
            self.adapter = self.run_id = None
            raise
        except KeyboardInterrupt:
            self.stop("interrupted", "stopped by the owner")
            raise
        except BaseException as exc:  # whatever went wrong, the server we started doesn't outlive it
            self.stop("failed", str(exc) or type(exc).__name__)
            if self.tripped:
                raise MemoryGuard(self.tripped[1]) from exc
            raise
        with Store(self.db_path) as store:
            store.update_run(self.run_id, ready_s=ready_s)

    def _close_watch(self):
        if self.sampler:
            self.sampler.stop()
        if self._own_probe:
            self.probe.close()
            self._own_probe = False

    def stop(self, status="done", error=None):
        """Stop the server and store the run as `status` (the memory guard's verdict when it stopped it). Only the
        first call does anything."""
        with self._stop_lock:
            adapter, self.adapter = self.adapter, None
        if adapter is None:
            return
        if self.sampler:
            self.sampler.stopping()
        code = adapter.stop()
        self._close_watch()
        self.capture.close()
        if self.tripped:
            status, error = self.tripped
        with Store(self.db_path) as store:
            prov = provenance(store, self.server, self.model, self.argv, self.launch, self.info)
            if self.sampler and hasattr(self.probe, "facts"):
                prov["gpu"] = self.probe.facts()
            store.finish_run(self.run_id, status, exit_code=code, error=error, provenance=prov)
            finalize(store, self.run_id)


def check(store, server_name, model_name, ctx=None, port=None, flags=(), prompt=CHECK_PROMPT, timeout=None):
    """Start a server with a model, wait until it is ready, warm it up, stop it: the run's id. Busy (no run kept)
    when another model server runs or the port is taken."""
    session = Session(store.path, server_name, model_name, ctx=ctx, port=port, flags=flags, kind="check",
                      watch=False)
    try:
        session.start(timeout)
    except (ServerExited, NotReady, httpx.HTTPError, ValueError, OSError):
        return session.run_id  # stored failed, with the reason
    status, error = "failed", None
    try:
        session.adapter.warmup([{"role": "user", "content": prompt}], max_tokens=16)
        status = "done"
    except (httpx.HTTPError, ValueError, OSError) as exc:
        error = str(exc)
    except KeyboardInterrupt:
        session.stop("interrupted", "stopped by the owner")
        raise
    session.stop(status, error)
    return session.run_id


def cli_run(store, server_name, model_name, prompt, n_predict=256, ctx=None, flags=()):
    """Run bmoe-cli once on `prompt`: the run's id. Busy (no run kept) when another model server runs."""
    server, model = resolve(store, server_name, model_name, ("bmoe-cli",))
    argv = argv_of(server["exe"])
    launch = Launch(Path(model["path"]), ctx or model["ctx"] or DEFAULT_CTX, flags=[*server["flags"], *flags])
    run_id = store.new_run("cli", family="bmoe", model_id=model["id"], server_id=server["id"], ctx=launch.ctx,
                           command=[*argv, "-m", str(launch.model), "--ctx-size", str(launch.ctx), "-n",
                                    str(n_predict), "-p", prompt, *launch.flags])
    capture = LogCapture(store.path, run_id, "bmoe")
    status, code, error = "failed", None, None
    try:
        code = run_bmoe_cli(argv, launch, prompt, n_predict, capture)
        status = "done" if code == 0 else "failed"
        error = None if code == 0 else f"bmoe-cli exited with code {code}"
    except Busy:
        capture.close()
        store.delete_run(run_id)
        raise
    except KeyboardInterrupt:
        status, error = "interrupted", "stopped by the owner"
        raise
    finally:
        if store.run(run_id):
            capture.close()
            store.finish_run(run_id, status, exit_code=code, error=error,
                             provenance=provenance(store, server, model, argv, launch))
            finalize(store, run_id)
    return run_id


def import_log(store, path, family, model_name=None, source="import"):
    """Store a log saved elsewhere (a console copy, a server's log file) as a run: lines parsed, raw kept. Its lines
    have no timestamps of their own, so they get the import's and the run is flagged `imported`."""
    model = store.model(model_name) if model_name else None
    if model_name and model is None:
        raise RunError(f"no model {model_name!r}")
    text = Path(path).read_bytes().decode("utf-8", errors="replace")
    run_id = store.new_run("import", family=family, model_id=model and model["id"])
    capture = LogCapture(store.path, run_id, family)
    for line in text.splitlines():
        capture.add(source, "stdout", line)
    capture.close()
    store.finish_run(run_id, "done", flags=["imported"], provenance={"file": str(Path(path).resolve())})
    return finalize(store, run_id)["id"]


def reparse(store, run_id, family=None):
    """Parse a run's stored lines again (after a parser change, or with another `family`) and refold its summary."""
    run = store.run(run_id)
    if run is None:
        raise RunError(f"no run {run_id}")
    family = family or run["family"]
    parsed = []
    for line in store.lines(run_id):
        kind, fields = parse_line(line["text"], family) or (None, None)
        parsed.append((line["seq"], kind, fields))
    store.set_parsed(run_id, parsed)
    store.update_run(run_id, family=family)
    return finalize(store, run_id)


@dataclass
class SuiteRun:
    """What a suite's measuring step gets: the run's config, its started server and the sampler watching it."""
    config: dict
    launch: Launch
    adapter: object
    capture: LogCapture
    sampler: telemetry.Sampler
    info: dict | None

    def stop_reason(self):
        """Why the run must end now (the memory guard or a cancel), or None."""
        return self.sampler.tripped[1] if self.sampler.tripped else None


def execute_suite(store, run_id, measure, conclude, probe=None):
    """Run a queued suite run end to end: telemetry baseline with the server stopped, start, ready, `measure`, stop,
    provenance, result; its final status. `measure(suite: SuiteRun)` does the suite's requests and returns the flags
    they earn; `conclude(store, run_id, finished_run)` returns the run's (result, flags). The memory guard
    (telemetry.Sampler) stops the server from its own thread when RAM or commit reach their limit, which also ends a
    request in flight. `probe` reads telemetry (default: this machine)."""
    run = store.run(run_id)
    config = run["config"]
    server, model = store.server_by_id(run["server_id"]), store.model_by_id(run["model_id"])
    argv = argv_of(server["exe"])
    launch = Launch(Path(model["path"]), run["ctx"], server["host"], config.get("port") or server["port"],
                    [*server["flags"], *config.get("flags", [])])
    capture = LogCapture(store.path, run_id, run["family"])
    adapter = make_adapter(server, argv, launch, capture)
    store.update_run(run_id, status="running", started_at=time.time(), command=adapter.command())
    own_probe = probe is None
    probe = probe or telemetry.Probe(hwinfo_pattern=store.setting("hwinfo_pattern", hwinfo.PATTERN))
    sampler = telemetry.Sampler(store.path, run_id, probe.read, pid=lambda: adapter.pid,
                                ram_limit_pct=store.setting("ram_limit_pct", 85),
                                commit_limit_pct=store.setting("commit_limit_pct", 90),
                                on_trip=lambda status: adapter.kill())
    status, error, info, interrupted, flags = "failed", None, None, False, set()
    try:
        store.set_progress(run_id, phase="baseline")
        baseline = sampler.baseline(store)
        store.update_run(run_id, baseline=baseline)
        sampler.start()
        store.set_progress(run_id, phase="loading")
        adapter.ensure_loaded()
        store.update_run(run_id, ready_s=adapter.wait_ready(store.setting("ready_timeout_s", 600)))
        sampler.steady()
        store.set_progress(run_id, phase="measuring", measuring_at=time.time())
        info = adapter.info()
        flags = set(measure(SuiteRun(config, launch, adapter, capture, sampler, info)))
        status = "done"
    except (Busy, ServerExited, NotReady, Stopped, httpx.HTTPError, ValueError, OSError) as exc:
        error = str(exc) or type(exc).__name__
    except KeyboardInterrupt:
        status, error, interrupted = "interrupted", "stopped by the owner", True
    except BaseException as exc:  # a bug or a SystemExit: the run still says why it failed, and it still raises
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        store.set_progress(run_id, phase="stopping")
        sampler.stopping()
        code = adapter.stop()
        sampler.stop()
        capture.close()
        if sampler.tripped:  # whatever the request in flight raised, the guard or the cancel is the reason
            status, error = sampler.tripped
        prov = provenance(store, server, model, argv, launch, info)
        prov["gpu"] = probe.facts() if hasattr(probe, "facts") else None
        if own_probe:
            probe.close()
        store.finish_run(run_id, status, exit_code=code, error=error, provenance=prov)
        finished = finalize(store, run_id)
        result, more = conclude(store, run_id, finished)
        flags |= set(more)
        store.update_run(run_id, result=result, flags=[*finished["flags"], *sorted(flags - set(finished["flags"]))])
    if interrupted:
        raise KeyboardInterrupt
    return status
