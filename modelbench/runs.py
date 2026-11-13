"""A run from start to stored result: its row, its captured log, its provenance, and what its log says (summary,
backend, flags). `check` starts a server, waits until it is ready, warms it up and stops it; `cli_run` runs bmoe-cli
once; `import_log` stores a log saved elsewhere; `reparse` re-reads a run's stored lines with the current parsers.
"""

import subprocess
from pathlib import Path

import httpx

from . import config
from .adapters import NO_WINDOW, BmoeServer, Launch, LlamaServer, NotReady, ServerExited, argv_of, run_bmoe_cli
from .capture import LogCapture
from .parse import detect_backend, parse_line, summarize
from .procs import Busy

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


def check(store, server_name, model_name, ctx=None, port=None, flags=(), prompt=CHECK_PROMPT, timeout=None):
    """Start a server with a model, wait until it is ready, warm it up, stop it: the run's id. Busy (no run kept)
    when another model server runs or the port is taken."""
    server, model = resolve(store, server_name, model_name, ADAPTERS)
    argv = argv_of(server["exe"])
    launch = Launch(Path(model["path"]), ctx or model["ctx"] or DEFAULT_CTX, server["host"], port or server["port"],
                    [*server["flags"], *flags])
    family = FAMILIES[server["kind"]]
    run_id = store.new_run("check", family=family, model_id=model["id"], server_id=server["id"], ctx=launch.ctx)
    capture = LogCapture(store.path, run_id, family)
    adapter = make_adapter(server, argv, launch, capture)
    store.update_run(run_id, command=adapter.command())
    status, error, info, interrupted = "failed", None, None, False
    try:
        adapter.ensure_loaded()
        store.update_run(run_id, ready_s=adapter.wait_ready(timeout or store.setting("ready_timeout_s", 600)))
        info = adapter.info()
        adapter.warmup([{"role": "user", "content": prompt}], max_tokens=16)
        status = "done"
    except Busy:
        capture.close()
        store.delete_run(run_id)
        raise
    except (ServerExited, NotReady, httpx.HTTPError, ValueError, OSError) as exc:
        error = str(exc)
    except KeyboardInterrupt:
        status, error, interrupted = "interrupted", "stopped by the owner", True
    finally:
        if store.run(run_id):
            code = adapter.stop()
            capture.close()
            store.finish_run(run_id, status, exit_code=code, error=error,
                             provenance=provenance(store, server, model, argv, launch, info))
            finalize(store, run_id)
    if interrupted:
        raise KeyboardInterrupt
    return run_id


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
