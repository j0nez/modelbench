"""A run from start to stored result: its row, its captured log, its provenance, and what its log says (summary,
backend, flags). `check` starts a server, waits until it is ready, warms it up and stops it; `cli_run` runs bmoe-cli
once; `bench` runs llama-bench once and stores its reference rows; `import_log` stores a log saved elsewhere; `reparse`
re-reads a run's stored lines with the current parsers.
"""

import json
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from . import chat_template, config, hwinfo, machine, manifest, procs, proxy, telemetry
from .adapters import (
    NO_WINDOW,
    BmoeServer,
    Launch,
    LemonadeServer,
    LlamaServer,
    LmStudioServer,
    NotReady,
    OllamaServer,
    PolyStrataServer,
    ProStrataServer,
    ServerExited,
    argv_of,
    bmoe_cli_command,
    llama_bench_command,
    run_cli,
)
from .capture import LogCapture
from .parse import detect_backend, parse_line, summarize
from .procs import Busy
from .store import Store

ADAPTERS = {"llamacpp": LlamaServer, "bmoe-server": BmoeServer, "ollama": OllamaServer, "lmstudio": LmStudioServer,
            "lemonade": LemonadeServer, "polystrata": PolyStrataServer,
            "prostrata": ProStrataServer}
FAMILIES = {"llamacpp": "llamacpp", "bmoe-server": "bmoe", "bmoe-cli": "bmoe", "ollama": "llamacpp",
            "lmstudio": "llamacpp", "lemonade": "llamacpp", "llama-bench": "llamacpp",
            "polystrata": "llamacpp",  # PolyStrata's server stands in for llama-server's API and log
            "prostrata": "llamacpp"}  # Pro-Strata's front end is a llama-server
VERSION_ARGS = {"lmstudio": ["version"]}  # `lms version`; the others take --version
CHECK_PROMPT = "Name three primary colours, one word each."
DEFAULT_CTX = 4096
DERIVED_FLAGS = {"backend-unknown", "log-errors"}


class RunError(RuntimeError):
    """A run can't start: an unknown model or server, or a server of the wrong kind."""


def server_version(argv, kind=None):
    """The first line `<exe> --version` prints (both streams), or None; PolyStrata's from its engine's BUILD.json."""
    if kind == "polystrata":
        return PolyStrataServer.version(argv[0])
    if kind == "prostrata":  # no --version: the release folder names it
        return ProStrataServer.version(argv[0])
    try:
        done = subprocess.run([*argv, *VERSION_ARGS.get(kind, ["--version"])], capture_output=True, text=True,
                              timeout=30, creationflags=NO_WINDOW, encoding="utf-8", errors="replace")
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


def served_name(model, kind):
    """What a server of `kind` that serves many models calls `model`: its `served_as` entry, else the model's name."""
    return (model.get("served_as") or {}).get(kind) or model["name"]


def start_flags(server, flags):
    """The flags a start of `server` gets: its own, then the run's. Pro-Strata's are merged so its front-end and
    engine halves stay on their sides of one `--`."""
    if server["kind"] == "prostrata":
        return ProStrataServer.merge(server["flags"], flags)
    return [*server["flags"], *flags]


def make_adapter(server, model, argv, launch, capture):
    """The adapter for a server row: bmoe-server gets the app's own settings folder, a server that serves many models
    the model's name there."""
    kind, cls = server["kind"], ADAPTERS[server["kind"]]
    if kind == "bmoe-server":
        return cls(argv, launch, capture, config.home() / "bmoe-data")
    if kind == "polystrata":  # its configs, engine logs and tokenizers in the app's folder; the model's served name
        return cls(argv, launch, capture, config.home() / "polystrata", served_name(model, kind))
    if kind == "prostrata":  # LOCALAPPDATA (its packs and caches) in the app's folder unless --ps-data names one
        return cls(argv, launch, capture, config.home() / "prostrata")
    if cls.serves_many:
        return cls(argv, launch, capture, served_name(model, kind))
    return cls(argv, launch, capture)


def provenance(store, server, model, argv, launch, info=None):
    return {"model": store.model_provenance(model),
            "server": {"name": server["name"], "kind": server["kind"], "exe": server["exe"],
                       "version": server_version(argv, server["kind"])},
            "launch": {"ctx": launch.ctx, "host": launch.host, "port": launch.port, "flags": launch.flags},
            "info": info, "machine": machine.facts()}


class Stopped(RuntimeError):
    """The memory guard or a cancel stopped a suite run between two requests."""


class MemoryGuard(RuntimeError):
    """The memory guard stopped a server while it loaded."""


class Session:
    """A server the app starts with a model and keeps running until `stop`, stored as a run of `kind` (`serve` for
    the owner's own use from the UI, `check` for a check) with its log. A `watch`ed session is sampled like a suite
    run: an idle reading before the start, telemetry every tick, and the memory guard, which stops the server when RAM
    or commit reach their limit. Each call opens its own database connection, so start and stop may come from different
    threads.

    A `system_prompt` (llama.cpp only: the server has no flag for it) goes to every client that sends none: the
    model's chat template wrapped with it (`chat_template`) is written to the run's folder and the server starts with
    `--jinja --chat-template-file` it. `profile` names the profile the values came from, for the pages."""

    def __init__(self, db_path, server_name, model_name, ctx=None, port=None, flags=(), kind="serve", watch=True,
                 probe=None, system_prompt=None, profile=None):
        self.db_path, self.kind, self.watch, self.probe, self.profile = db_path, kind, watch, probe, profile
        with Store(db_path) as store:
            self.server, self.model = resolve(store, server_name, model_name, ADAPTERS)
        self.argv = argv_of(self.server["exe"])
        self.launch = Launch(Path(self.model["path"]), ctx or self.model["ctx"] or DEFAULT_CTX, self.server["host"],
                             port or self.server["port"], start_flags(self.server, flags))
        self.system_prompt, self.template, self.template_file = system_prompt or None, None, None
        if self.system_prompt:
            if self.server["kind"] != "llamacpp":
                raise RunError("a server's system prompt works only on llama.cpp (through its chat template); "
                               f"{server_name} is a {self.server['kind']}")
            if own := [f for f in self.launch.flags if f in chat_template.FLAGS]:
                raise RunError(f"the system prompt brings its own chat template: drop {own[0]} from the flags")
            try:
                self.template = chat_template.for_model(self.launch.model, self.system_prompt)
            except ValueError as exc:
                raise RunError(str(exc)) from exc
        self.run_id = self.adapter = self.capture = self.info = self.sampler = None
        self._own_probe = False
        self._stop_lock = threading.Lock()

    @property
    def running(self):
        """Whether the server process is alive (loading or ready)."""
        return self.adapter is not None and self.adapter.alive()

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
                                        server_id=self.server["id"], ctx=self.launch.ctx,
                                        **({"config": {"profile": self.profile}} if self.profile else {}))
            self.capture = LogCapture(self.db_path, self.run_id, family)
            if self.template:
                self.template_file = config.run_dir(self.run_id) / chat_template.FILE
                self.template_file.parent.mkdir(parents=True, exist_ok=True)
                self.template_file.write_text(self.template, encoding="utf-8", newline="")
                self.launch.flags = [*self.launch.flags, "--jinja", "--chat-template-file", str(self.template_file)]
            self.adapter = make_adapter(self.server, self.model, self.argv, self.launch, self.capture)
            store.update_run(self.run_id, command=self.adapter.command())
            manifest.record(store, self.run_id)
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
                self.adapter.refuse_if_busy()  # before an idle reading that would be wasted
                with Store(self.db_path) as store:
                    store.update_run(self.run_id, idle_reading=self.sampler.idle_reading(store))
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
            shutil.rmtree(config.run_dir(self.run_id), ignore_errors=True)  # its manifest, its template
            self.adapter = self.run_id = self.template_file = None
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

    def command(self):
        """The command a start runs, without starting (a system prompt's chat-template flags join at the start)."""
        adapter = make_adapter(self.server, self.model, self.argv, self.launch, None)
        try:
            return adapter.command()
        finally:
            adapter.client.close()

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
            if self.template_file:
                prov["system_prompt"] = {"text": self.system_prompt, "template_file": str(self.template_file)}
            store.finish_run(self.run_id, status, exit_code=code, error=error, provenance=prov)
            finalize(store, self.run_id)
            manifest.record(store, self.run_id)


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
    command = bmoe_cli_command(argv, launch, prompt, n_predict)
    run_id = store.new_run("cli", family="bmoe", model_id=model["id"], server_id=server["id"], ctx=launch.ctx,
                           command=command)
    manifest.record(store, run_id)
    capture = LogCapture(store.path, run_id, "bmoe")
    status, code, error = "failed", None, None
    try:
        code = run_cli(command, "bmoe-cli", capture)
        status = "done" if code == 0 else "failed"
        error = None if code == 0 else f"bmoe-cli exited with code {code}"
    except Busy:
        capture.close()
        store.delete_run(run_id)
        shutil.rmtree(config.run_dir(run_id), ignore_errors=True)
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
            manifest.record(store, run_id)
    return run_id


FA = {"on": 1, "off": 0, "auto": -1, "true": 1, "false": 0}


def _flash_attn(value):
    """llama-bench's flash_attn as 1 on, 0 off, -1 auto (a bool in older builds, a number or a word in newer)."""
    if isinstance(value, bool | int):
        return int(value)
    return FA.get(str(value).strip().lower())


def bench_rows(records, model):
    """llama-bench's JSON records as bench_rows columns: the model, its quant and the offload they ran with."""
    return [{"model_id": model["id"], "quant": model["quant"], "ngl": r.get("n_gpu_layers"),
             "fa": _flash_attn(r.get("flash_attn")), "ub": r.get("n_ubatch"), "n_prompt": r.get("n_prompt"),
             "n_gen": r.get("n_gen"), "avg_ts": r.get("avg_ts"), "stddev_ts": r.get("stddev_ts"), "raw": r}
            for r in records]


def bench(store, server_name, model_name, flags=(), probe=None):
    """Run llama-bench once on a model with `flags` (`-p 512,4096 -n 128 -ngl 99 -fa on -ub 512 -r 3`): its JSON
    rows stored as the model's reference rows; the run's id. In-process numbers, no HTTP: the row a server's speed run
    is read against. Busy (no run kept) when another model server runs. The memory guard watches it like a suite run
    and stops it when RAM or commit reach their limit."""
    server, model = resolve(store, server_name, model_name, ("llama-bench",))
    argv = argv_of(server["exe"])
    command = llama_bench_command(argv, model["path"], [*server["flags"], *flags])
    procs.refuse_if_busy()  # before an idle reading that would be wasted
    run_id = store.new_run("bench", family="llamacpp", model_id=model["id"], server_id=server["id"], command=command)
    manifest.record(store, run_id)
    capture = LogCapture(store.path, run_id, "llamacpp")
    own_probe = probe is None
    probe = probe or telemetry.Probe(hwinfo_pattern=store.setting("hwinfo_pattern", hwinfo.PATTERN))
    running = {}
    sampler = telemetry.Sampler(store.path, run_id, probe.read, pid=lambda: running.get("pid"),
                                ram_limit_pct=store.setting("ram_limit_pct", 85),
                                commit_limit_pct=store.setting("commit_limit_pct", 90),
                                on_trip=lambda status: running.get("proc") and procs.stop_tree(running["proc"], 5))
    status, code, error, rows = "failed", None, None, []
    try:
        store.update_run(run_id, idle_reading=sampler.idle_reading(store))
        sampler.start()
        sampler.steady()
        code = run_cli(command, "llama-bench", capture,
                       started=lambda proc: running.update(proc=proc, pid=proc.pid))
        if code != 0:
            error = f"llama-bench exited with code {code}"
        else:
            capture.close()  # every stdout line stored
            out = "\n".join(line["text"] for line in store.lines(run_id)
                            if line["source"] == "llama-bench" and line["stream"] == "stdout")
            try:
                rows = bench_rows(json.loads(out[out.index("["):]), model)
                status = "done"
            except ValueError as exc:
                error = f"llama-bench's output is not its JSON: {exc}"
    except Busy:
        sampler.stop()
        capture.close()
        store.delete_run(run_id)
        shutil.rmtree(config.run_dir(run_id), ignore_errors=True)
        raise
    except KeyboardInterrupt:
        status, error = "interrupted", "stopped by the owner"
        raise
    finally:
        if store.run(run_id):
            sampler.stopping()
            sampler.stop()
            capture.close()
            if sampler.tripped:
                status, error = sampler.tripped
            store.add_bench_rows(run_id, rows if status == "done" else [])
            prov = provenance(store, server, model, argv, Launch(Path(model["path"]), None, flags=list(flags)))
            prov["gpu"] = probe.facts() if hasattr(probe, "facts") else None
            if own_probe:
                probe.close()
            store.finish_run(run_id, status, exit_code=code, error=error, provenance=prov)
            finalize(store, run_id)
            store.update_run(run_id, result={"rows": len(rows), "memory": telemetry.peaks(
                store.telemetry(run_id), store.run(run_id)["idle_reading"])})
            manifest.record(store, run_id)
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
    finalize(store, run_id)
    manifest.record(store, run_id)
    return run_id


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
    run = finalize(store, run_id)
    manifest.record(store, run_id)
    return run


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
    """Run a queued suite run end to end: the idle reading (telemetry with the server stopped), start, ready, `measure`,
    stop, provenance, result; its final status. `measure(suite: SuiteRun)` does the suite's requests and returns the
    flags they earn; `conclude(store, run_id, finished_run)` returns the run's (result, flags). The memory guard
    (telemetry.Sampler) stops the server from its own thread when RAM or commit reach their limit, which also ends a
    request in flight. `probe` reads telemetry (default: this machine)."""
    run = store.run(run_id)
    config = run["config"]
    server, model = store.server_by_id(run["server_id"]), store.model_by_id(run["model_id"])
    argv = argv_of(server["exe"])
    launch = Launch(Path(model["path"]), run["ctx"], server["host"], config.get("port") or server["port"],
                    start_flags(server, config.get("flags", [])))
    capture = LogCapture(store.path, run_id, run["family"])
    adapter = make_adapter(server, model, argv, launch, capture)
    store.update_run(run_id, status="running", started_at=time.time(), command=adapter.command())
    manifest.record(store, run_id)
    own_probe = probe is None
    probe = probe or telemetry.Probe(hwinfo_pattern=store.setting("hwinfo_pattern", hwinfo.PATTERN))
    sampler = telemetry.Sampler(store.path, run_id, probe.read, pid=lambda: adapter.pid,
                                ram_limit_pct=store.setting("ram_limit_pct", 85),
                                commit_limit_pct=store.setting("commit_limit_pct", 90),
                                on_trip=lambda status: adapter.kill())
    status, error, info, interrupted, flags, relay = "failed", None, None, False, set(), None
    try:
        store.set_progress(run_id, phase="idle")
        idle_reading = sampler.idle_reading(store)
        store.update_run(run_id, idle_reading=idle_reading)
        sampler.start()
        store.set_progress(run_id, phase="loading")
        adapter.ensure_loaded()
        store.update_run(run_id, ready_s=adapter.wait_ready(store.setting("ready_timeout_s", 600)))
        relay = proxy.RequestProxy(adapter.root, config.get("request") or {}, proxy.log_path(run_id)).start()
        adapter.proxy_root = relay.root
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
        if relay:
            relay.stop()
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
        manifest.record(store, run_id)
    if interrupted:
        raise KeyboardInterrupt
    return status
