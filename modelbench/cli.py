"""modelbench's command line: the database, models and servers, and runs from it (later the UI uses the same calls)."""

import argparse
import json
import sys
import time

from . import config, runs
from .procs import Busy
from .store import Store

EPILOG = ("check and bmoe-cli pass everything after a lone -- to the server or runner as flags. MODELBENCH_HOME "
          "sets where the database lives (default: data/ in the repo).")


def _when(t):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t)) if t else "-"


def _show_run(store, run_id, as_json=False):
    run = store.run(run_id)
    if as_json:
        print(json.dumps(run, indent=2, ensure_ascii=False))
        return
    model = store.model_by_id(run["model_id"]) if run["model_id"] else None
    print(f"run {run['id']} ({run['kind']}): {run['status']}" + (f": {run['error']}" if run["error"] else ""))
    print(f"  model    {model['name'] if model else '-'}")
    print(f"  started  {_when(run['started_at'])}, ended {_when(run['ended_at'])}, exit code {run['exit_code']}")
    if run["ready_s"] is not None:
        print(f"  load     {run['ready_s']:.2f} s to ready")
    print(f"  backend  {run['backend'] or 'undetermined'}")
    for line in run["backend_evidence"][:6]:
        print(f"           | {line.strip()}")
    print(f"  flags    {', '.join(run['flags']) or '-'}")
    for kind, fields in run["summary"].items():
        if kind == "buffer":
            for b in fields:
                print(f"  buffer   {b['device']:<12} {b['what']:<8} {b['mib']:>10.2f} MiB")
        elif kind == "error":
            for e in fields:
                print(f"  error    {e['message']}")
        elif isinstance(fields, dict):
            print(f"  {kind:<8} " + ", ".join(f"{k} {v}" for k, v in fields.items()))
        elif kind in ("ubatch_cache", "plan_device"):
            for f in fields:
                print(f"  {kind:<8} " + ", ".join(f"{k} {v}" for k, v in f.items()))
    print(f"  log      {len(store.lines(run_id))} lines: modelbench log {run_id}")


def cmd_init(store, args):
    servers, settings = store.import_defaults(config.load_defaults())
    interrupted = store.mark_interrupted()
    print(f"{store.path}: {servers} servers and {settings} settings added from {config.DEFAULTS.name}"
          + (f"; runs {interrupted} marked interrupted" if interrupted else ""))


def cmd_models(store, args):
    for m in store.models():
        size = f"{m['size_bytes'] / 2**30:.2f} GiB" if m["size_bytes"] else "file missing"
        print(f"{m['name']:<40} {m['quant'] or '-':<8} ctx {m['ctx'] or '-':<6} {size:<12} "
              f"{'hashed' if m['sha256'] else ''}  {m['path']}")


def cmd_import_models(store, args):
    added = store.import_brain_models(args.models_json)
    print(f"added {len(added)}: {', '.join(added)}" if added else "nothing new")


def cmd_add_model(store, args):
    m = store.add_model(args.name, args.path, ctx=args.ctx)
    print(f"added {m['name']} ({m['quant'] or 'quant unknown'}, {m['size_bytes'] or 0} bytes)")


def cmd_hash(store, args):
    print(store.hash_model(args.model))


def cmd_servers(store, args):
    for s in store.servers():
        where = f"{s['host']}:{s['port']}" if s["port"] else "(runner)"
        print(f"{s['name']:<14} {s['kind']:<12} {where:<16} {s['exe']}  {' '.join(s['flags'])}")


def cmd_check(store, args):
    run_id = runs.check(store, args.server, args.model, ctx=args.ctx, port=args.port, flags=args.flags,
                        timeout=args.timeout)
    _show_run(store, run_id)


def cmd_bmoe_cli(store, args):
    run_id = runs.cli_run(store, args.server, args.model, args.prompt, n_predict=args.n, ctx=args.ctx,
                          flags=args.flags)
    _show_run(store, run_id)


def cmd_import_log(store, args):
    _show_run(store, runs.import_log(store, args.file, args.family, model_name=args.model))


def cmd_runs(store, args):
    for r in store.runs(args.limit):
        print(f"{r['id']:>4} {_when(r['started_at'])} {r['kind']:<6} {r['status']:<11} {r['server'] or '-':<12} "
              f"{r['model'] or '-':<30} {r['backend'] or '?':<7} {','.join(r['flags'])}")


def cmd_show(store, args):
    _show_run(store, args.run, as_json=args.json)


def cmd_log(store, args):
    lines = store.lines(args.run, grep=args.grep, kind=args.kind)
    for line in lines[-args.tail:] if args.tail else lines:
        parsed = f"  [{line['kind']}] {json.dumps(line['fields'], ensure_ascii=False)}" if args.parsed and \
            line["kind"] else ""
        print(f"{line['t_rel']:9.3f} {line['stream']:<6} {line['text']}{parsed}")


def cmd_reparse(store, args):
    _show_run(store, runs.reparse(store, args.run, args.family)["id"])


def parser():
    p = argparse.ArgumentParser(prog="modelbench", description=__doc__, epilog=EPILOG)
    sub = p.add_subparsers(dest="command", required=True)

    def command(name, func, help):
        c = sub.add_parser(name, help=help, description=help)
        c.set_defaults(func=func)
        return c

    command("init", cmd_init, "create the database and add the servers and settings of defaults.toml")
    command("models", cmd_models, "list the models")
    c = command("import-models", cmd_import_models, "add the brain's model profiles (scripts/models.json)")
    c.add_argument("models_json", nargs="?", default="D:/brain/scripts/models.json")
    c = command("add-model", cmd_add_model, "add a model file")
    c.add_argument("name")
    c.add_argument("path")
    c.add_argument("--ctx", type=int)
    c = command("hash", cmd_hash, "SHA-256 a model's file (a 15 GB file takes a minute)")
    c.add_argument("model")
    command("servers", cmd_servers, "list the servers and runners")

    c = command("check", cmd_check, "start a server with a model, wait until it is ready, warm it up, stop it, and "
                                    "show what its log says (loads a real model: owner's call)")
    c.add_argument("server")
    c.add_argument("model")
    c.add_argument("--ctx", type=int)
    c.add_argument("--port", type=int)
    c.add_argument("--timeout", type=float, help="seconds to ready (default: the ready_timeout_s setting)")

    c = command("bmoe-cli", cmd_bmoe_cli, "run bmoe-cli once on a prompt (loads a real model: owner's call)")
    c.add_argument("model")
    c.add_argument("prompt")
    c.add_argument("-n", type=int, default=256, help="tokens to generate (default 256: 32 is mostly cache warm-up)")
    c.add_argument("--ctx", type=int)
    c.add_argument("--server", default="bmoe-cli")

    c = command("import-log", cmd_import_log, "store a saved log as a run, parsed")
    c.add_argument("file")
    c.add_argument("--family", choices=["llamacpp", "bmoe"], required=True)
    c.add_argument("--model")
    c = command("runs", cmd_runs, "list the latest runs")
    c.add_argument("--limit", type=int, default=30)
    c = command("show", cmd_show, "one run: status, load time, backend and its evidence, flags, parsed summary")
    c.add_argument("run", type=int)
    c.add_argument("--json", action="store_true")
    c = command("log", cmd_log, "a run's log lines (seconds since start, stream, raw text)")
    c.add_argument("run", type=int)
    c.add_argument("--grep")
    c.add_argument("--kind", help="only lines parsed as this kind (buffer, error, generation, ...)")
    c.add_argument("--tail", type=int)
    c.add_argument("--parsed", action="store_true", help="show the parsed fields beside each line")
    c = command("reparse", cmd_reparse, "parse a run's stored lines again with the current parsers")
    c.add_argument("run", type=int)
    c.add_argument("--family", choices=["llamacpp", "bmoe"])
    return p


def main(argv=None):
    """Everything after a lone `--` goes to the server or runner as flags (`check` and `bmoe-cli`)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    flags = argv[argv.index("--") + 1:] if "--" in argv else []
    args = parser().parse_args(argv[:len(argv) - len(flags) - 1] if "--" in argv else argv)
    args.flags = flags
    try:
        with Store(config.db_path()) as store:
            args.func(store, args)
    except (runs.RunError, Busy) as exc:
        sys.exit(f"modelbench: {exc}")
    except KeyboardInterrupt:
        sys.exit("modelbench: stopped; the run is stored as interrupted")


if __name__ == "__main__":
    main()
