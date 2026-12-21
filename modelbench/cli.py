"""modelbench's command line: the database, models and servers, and runs from it (later the UI uses the same calls)."""

import argparse
import json
import sys
import time
from pathlib import Path

from . import (
    app,
    bundle,
    config,
    experiments,
    gates,
    gguf,
    hwinfo,
    machine,
    manifest,
    profiles,
    proxy,
    runs,
    trial_stats,
    trials,
    views,
    worker,
)
from .procs import Busy
from .quality import brain_evals, sessions
from .quality import suite as quality
from .store import Store

EPILOG = ("run, check, bmoe-cli and bench pass everything after a lone -- to the server or runner as flags; "
          "server-flags stores them as the server's own. MODELBENCH_HOME "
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
        if kind == "buffer":  # one line per device and kind: bmoe maps its experts in 100+ buffers
            totals = {}
            for b in fields:
                n, mib = totals.get((b["device"], b["what"]), (0, 0.0))
                totals[b["device"], b["what"]] = (n + 1, mib + b["mib"])
            for (device, what), (n, mib) in totals.items():
                print(f"  buffer   {device:<12} {what:<8} {mib:>10.2f} MiB" + (f" in {n} buffers" if n > 1 else ""))
        elif kind == "error":
            for e in fields:
                print(f"  error    {e['message']}")
        elif isinstance(fields, dict):
            print(f"  {kind:<8} " + ", ".join(f"{k} {v}" for k, v in fields.items()))
        elif kind in ("kv_cache", "ubatch_cache", "plan_device"):
            for f in fields:
                print(f"  {kind:<8} " + ", ".join(f"{k} {v}" for k, v in f.items()))
    print(f"  log      {len(store.lines(run_id))} lines: modelbench log {run_id}")
    if run["kind"] == "suite":
        _show_result(store, run)
    if run["kind"] == "bench":
        _show_bench(store.bench_rows(run_id=run_id))


def _show_manifest(store, run_id, as_json=False):
    """The run manifest (`run.json`; built from the database for a run that has none): names beside ids."""
    if store.run(run_id) is None:
        raise runs.RunError(f"no run {run_id}")
    m = manifest.load(store, run_id)
    if as_json:
        print(json.dumps(m, indent=2, ensure_ascii=False))
        return
    r, model, server, t, logs = m["run"], m["model"], m["server"], m["times"], m["logs"]
    print(f"run {r['id']} ({r['kind']}): {r['status']}" + (f", {r['end_reason']}" if r["end_reason"] not in
                                                           (None, r["status"]) else "") +
          (f": {r['error']}" if r["error"] else "") + ("  [backfilled from the database]" if r["backfilled"] else ""))
    print(f"  model    {model['name'] or '-'} (id {model['id']}), {model['path'] or '-'}, "
          f"quant {model['quant'] or '-'}, sha256 {model['sha256'] or '-'}")
    print(f"  server   {server['name'] or '-'} (id {server['id']}), {server['kind']}, {server['exe']}, "
          f"{server['version'] or 'version unknown'}")
    print(f"  command  {' '.join(str(a) for a in m['command']) if m['command'] else '-'}")
    for what in ("profile", "suite"):
        if m[what]:
            print(f"  {what:<8} {m[what]['name']} (version {m[what]['version'] or 'none'})")
    print(f"  machine  {m['machine']['label'] if m['machine'] else '-'}")
    for what in ("started", "ready", "ended"):
        print(f"  {what:<8} " + (f"{t[what]['local']} (UTC {t[what]['utc']})" if t[what] else "-"))
    h = m["hwinfo"]
    print("  hwinfo   " + (f"{h['path']}, rows {h['first_row']} to {h['last_row']} ({h['rows']})" if h else "-"))
    print("  at start " + (", ".join(f"{k} {v}" for k, v in m["at_start"].items()) if m["at_start"] else "-"))
    print("  idle     " + (", ".join(f"{k} {v:g}" for k, v in m["idle_reading"].items()) if m["idle_reading"] else "-"))
    print(f"  log      {logs['server_log']['lines']} lines in the database: {logs['server_log']['show']}")
    for path in logs["inspect"]:
        print(f"  inspect  {path}")
    print(f"  proxy    {logs['request_proxy'] or '-'}")
    for field, why in m["unknown"].items():
        print(f"  unknown  {field}: {why}")


def _show_bench(rows):
    """llama-bench rows as its own table: pp512 / tg128 per offload."""
    for r in rows:
        test = "+".join(([f"pp{r['n_prompt']}"] if r["n_prompt"] else []) + ([f"tg{r['n_gen']}"] if r["n_gen"]
                                                                            else [])) or "-"
        ngl, fa, ub = (str(r[k]) for k in ("ngl", "fa", "ub"))  # None when a build doesn't write the field
        print(f"  bench    {r['quant'] or '-':<8} ngl {ngl:<3} fa {fa:<2} ub {ub:<5} {test:<12} "
              f"{_fmt(r['avg_ts'], 2):>9} ± {_fmt(r['stddev_ts'], 2)} tok/s")


def _fmt(value, digits=1):
    return "-" if value is None else f"{value:.{digits}f}"


def _p(dist, key="p50", digits=1):
    return _fmt(dist and dist.get(key), digits)


def _show_quality(run):
    """A quality run's result: one line per test."""
    result, cfg = run["result"], run["config"]
    n, not_run = result.get("n", 0), result.get("not_run", 0)
    ran = f"{n} of {n + not_run} samples ran (a stop kept {not_run} from running)" if not_run else f"{n} samples"
    print(f"  suite    {run['suite']}: {len(cfg.get('tests', []))} tests, thinking {cfg.get('thinking', 'on')}; "
          f"score {_fmt(result.get('score'), 3)} over {ran}")
    print(f"  {'test':<28} {'n':>3} {'score':>6} {'errors':>6} {'cut':>4} {'loops':>6} {'text loops':>10} "
          f"{'turns':>5}  ends")
    for t in result.get("tests", []):
        ends = ", ".join(f"{k} {v}" for k, v in t["terminations"].items())
        print(f"  {t['test']:<28} {t['n']:>3} {_fmt(t['score'], 3):>6} {t['errors']:>6} {t.get('cut', 0):>4} "
              f"{_fmt(t['loop_rate'], 2):>6} {_fmt(t['text_loop_rate'], 2):>10} {_fmt(t['turns']):>5}  {ends}"
              + (f"  ({t['not_run']} not run)" if t.get("not_run") else ""))
    if any(t.get("cut") for t in result.get("tests", [])):
        print("  cut: replies that hit max_tokens before any answer (thinking out of room: raise max_tokens, or "
              "thinking off)")
    for t in result.get("tests", []):
        if t.get("strict") is not None:
            print(f"  {t['test']}: loose {_fmt(t['score'], 3)}, strict {_fmt(t['strict'], 3)}")
        if t.get("by_length"):
            cells = ", ".join(f"{c['length']}: {_fmt(c['score'], 2)} (n {c['n']}, {_fmt(c['prompt_tokens'], 0)} "
                              "tokens recorded)" for c in t["by_length"])
            print(f"  {t['test']} by length: {cells}")
    grid = result.get("depth_grid") or []
    if grid:
        depths = sorted({c["depth"] for c in grid})
        print("  depth sweep, score by length (rows) and depth (columns, 0 = start of the context):")
        print("  " + " " * 8 + "".join(f"{d:>7g}" for d in depths))
        for length in sorted({c["length"] for c in grid}):
            row = {c["depth"]: c["score"] for c in grid if c["length"] == length}
            print(f"  {length:>8}" + "".join(f"{_fmt(row.get(d), 2):>7}" for d in depths))
    if result.get("logs"):
        print(f"  logs     {len(result['logs'])} .eval files in {quality.logs_root() / f'run-{run['id']}'} "
              "(the run page opens them in inspect view)")


def _show_result(store, run):
    """A suite run's result: one line per prompt size, then the timing check, memory and spill."""
    result = run["result"]
    config = run["config"]
    if config.get("profile"):
        print(f"  profile  {config['profile']}" + (", with a system prompt" if config.get("system_prompt") else ""))
    if note := views.sampler_note(config):
        print(f"  sampler  {note}")
    kind = (store.suite(run["suite"]) or {}).get("kind")
    if kind == "quality":
        _show_quality(run)
        return
    if kind == brain_evals.KIND:
        _show_brain(run)
        _show_memory(run["result"] or {})
        return
    if kind == "sessions":
        _show_sessions(store, run)
        _show_memory(run["result"] or {})
        return
    print(f"  suite    {run['suite']}: ladder {config.get('ladder')}, {config.get('output_tokens')} output tokens, "
          f"{config.get('repetitions')} repetitions" + (f", {result.get('failed')} failed requests"
                                                       if result.get("failed") else ""))
    if not result.get("rungs"):
        print("  no measured requests")
    else:
        print(f"  {'prompt':>7} {'n':>2} {'TTFT p50':>9} {'p90':>8} {'TTST p50':>9} {'prefill t/s':>11} "
              f"{'decode t/s':>10} {'ITL p50':>8} {'p99':>7} {'E2E p50':>9}")
        for r in result["rungs"]:
            print(f"  {_fmt(r['prompt_tokens'], 0):>7} {r['n']:>2} {_p(r['ttft_ms']):>9} {_p(r['ttft_ms'], 'p90'):>8} "
                  f"{_p(r['ttst_ms']):>9} {_p(r['prefill_tps']):>11} {_p(r['decode_tps']):>10} "
                  f"{_p(r['itl_ms'], 'p50', 2):>8} {_p(r['itl_ms'], 'p99', 2):>7} {_p(r['e2e_ms'], 'p50', 0):>9}")
        print("           times in ms; prompt and output are real token counts (medians)")
    for metric, c in result.get("timing_check", {}).items():
        print(f"  check    {metric}: client {c['client']}, server {c['server']} ({c['diff_pct']:+} %)")
    _show_memory(result)


def _show_sessions(store, run):
    """A sessions run's result: the summary, the progress curve, one line per session."""
    rows = store.sessions(run["id"])
    cfg = {**sessions.DEFAULTS, **(run["config"] or {})}
    summary = views.session_summary(run, rows)
    print(f"  suite    {run['suite']}: project {cfg.get('project')}, thinking {cfg['thinking']}, "
          f"{cfg['max_steps']} turns per session")
    print(f"  workflow {summary['workflow_text']}")
    for leak in summary["leaks"]:
        print(f"  oracle   {leak}")
    print(f"  end      {summary['text']}")
    print("  curve    " + (" ".join(f"{v:.2f}" for v in summary["chart"]) or "-")
          + "  (share of the hidden tests passing after each session)")
    if summary["workspace"]:
        print(f"  folder   {summary['workspace']}")
    print(f"  {'#':>3} {'ended by':<13} {'turns/calls':>11} {'passing':>8}  {'new':<14} {'regressed':<10} "
          f"{'claimed':<14} {'rediscovery':<23} {'tokens in/out':<15} {'time':>9}  flags")
    for r in views.session_rows(run, rows):
        print(f"  {r['seq']:>3} {r['end']:<13} {r['turns']:>11} {r['passing']:>8}  {r['new']:<14} "
              f"{r['regressed']:<10} {r['claimed']:<14} {r['rediscovery']:<23} {r['tokens']:<15} {r['time']:>9}  "
              f"{r['flags']}")


def _show_memory(result):
    """A suite run's memory peaks and spill check."""
    mem = result.get("memory", {})
    if mem:
        def gib(key):
            return "-" if mem.get(key) is None else f"{mem[key] / 1024:.2f} GiB"
        print(f"  memory   RAM peak {_fmt(mem.get('ram_pct'))} % ({gib('ram_used_mib_net')} over idle), "
              f"commit peak {_fmt(mem.get('commit_pct'))} % ({gib('commit_mib_net')} over idle)")
        print(f"  vram     card peak {gib('gpu_used_mib')} ({gib('gpu_used_mib_net')} over idle), server "
              f"dedicated {gib('proc_dedicated_mib')}, shared {gib('proc_shared_mib')}; server working set "
              f"{gib('proc_ws_mib')}, private {gib('proc_private_mib')}")
    spill = result.get("spill")
    print("  spill    " + (f"yes: {spill}" if spill else "no"))


def cmd_init(store, args):
    servers, settings, suites = store.import_defaults(config.load_defaults())
    interrupted = worker.recover(store)
    print(f"{store.path}: {servers} servers, {settings} settings and {suites} suites added from "
          f"{config.DEFAULTS.name}" + (f"; runs {interrupted} marked interrupted" if interrupted else ""))


def cmd_models(store, args):
    for m in store.models():
        size = f"{m['size_bytes'] / 2**30:.2f} GiB" if m["size_bytes"] else "file missing"
        print(f"{m['name']:<40} {m['quant'] or '-':<8} ctx {m['ctx'] or '-':<6} {size:<12} "
              f"{'hashed' if m['sha256'] else ''}  {m['path']}")


def cmd_import_models(store, args):
    try:
        added = store.import_brain_models(args.models_json or config.setting("brain_models_json", store))
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    print(f"added {len(added)}: {', '.join(added)}" if added else "nothing new")


def cmd_add_model(store, args):
    m = store.add_model(args.name, args.path, ctx=args.ctx)
    print(f"added {m['name']} ({m['quant'] or 'quant unknown'}, {m['size_bytes'] or 0} bytes)")


def cmd_served_as(store, args):
    model = store.model(args.model)
    if model is None:
        raise runs.RunError(f"no model {args.model!r}; `modelbench models` lists them")
    served = {k: v for k, v in {**model["served_as"], args.kind: args.name}.items() if v}
    store.update_model(args.model, served_as=served)
    print(f"{args.model} on {args.kind}: {args.name or model['name'] + ' (its own name)'}")


def cmd_hash(store, args):
    print(store.hash_model(args.model))


def cmd_machine(store, args):
    m = machine.facts()
    print(m["label"] + (f"  (read failed: {m['error']})" if m.get("error") else ""))
    for stick in m["modules"]:
        print(f"  {stick['slot']:<24} {stick['mib'] // 1024} GB  {stick['mts']} MT/s (SPD {stick['spd_mts']})  "
              f"{stick['part']}")
    print(f"  CPU: {m['cpu']}")
    print(f"  commit limit: {m['commit_limit_mib'] / 1024:.1f} GiB (RAM + page file)")


def cmd_servers(store, args):
    for s in store.servers():
        where = f"{s['host']}:{s['port']}" if s["port"] else "(runner)"
        print(f"{s['name']:<14} {s['kind']:<12} {where:<16} {s['exe']}  {' '.join(s['flags'])}")


def cmd_server_flags(store, args):
    before = store.server(args.server)
    if before is None:
        raise runs.RunError(f"no server {args.server!r}; `modelbench servers` lists them")
    after = store.set_server_flags(args.server, args.flags)
    print(f"{args.server}: {' '.join(before['flags']) or '(none)'}\n  now: {' '.join(after['flags']) or '(none)'}")


def cmd_check(store, args):
    run_id = runs.check(store, args.server, args.model, ctx=args.ctx, port=args.port, flags=args.flags,
                        timeout=args.timeout)
    _show_run(store, run_id)


def cmd_bmoe_cli(store, args):
    run_id = runs.cli_run(store, args.server, args.model, args.prompt, n_predict=args.n, ctx=args.ctx,
                          flags=args.flags)
    _show_run(store, run_id)


def cmd_bench(store, args):
    _show_run(store, runs.bench(store, args.server, args.model, flags=args.flags))


def cmd_import_log(store, args):
    _show_run(store, runs.import_log(store, args.file, args.family, model_name=args.model))


def cmd_runs(store, args):
    for r in store.runs(args.limit):
        print(f"{r['id']:>4} {_when(r['started_at'])} {r['kind']:<6} {r['status']:<11} {r['server'] or '-':<12} "
              f"{r['model'] or '-':<30} {r['backend'] or '?':<7} {','.join(r['flags'])}")


def cmd_show(store, args):
    """`show <id>`: the run's log and summary; `show run <id>`: its manifest."""
    words = args.run
    try:
        if len(words) == 2 and words[0] == "run":
            return _show_manifest(store, int(words[1]), as_json=args.json)
        if len(words) == 1:
            return _show_run(store, int(words[0]), as_json=args.json)
    except ValueError:
        pass
    raise runs.RunError("usage: modelbench show <run id>, or modelbench show run <run id> for its manifest")


def cmd_manifest(store, args):
    written, kept = manifest.backfill(store)
    print(f"wrote {written} manifest{'s' * (written != 1)}, kept {kept} (a run that has one keeps it)")


def cmd_log(store, args):
    lines = store.lines(args.run, grep=args.grep, kind=args.kind)
    for line in lines[-args.tail:] if args.tail else lines:
        parsed = f"  [{line['kind']}] {json.dumps(line['fields'], ensure_ascii=False)}" if args.parsed and \
            line["kind"] else ""
        print(f"{line['t_rel']:9.3f} {line['stream']:<6} {line['text']}{parsed}")


def cmd_requests(store, args):
    rows = proxy.read_log(proxy.log_path(args.run))
    if not rows:
        raise SystemExit(f"run {args.run} has no request proxy log (only suite runs since ticket 04 have one)")
    print(json.dumps(rows, indent=1, ensure_ascii=False) if args.json else proxy.as_text(rows, bodies=args.bodies))


def cmd_reparse(store, args):
    _show_run(store, runs.reparse(store, args.run, args.family)["id"])


def cmd_suites(store, args):
    suites = {s["name"]: s for s in store.suites()}
    for s in suites.values():
        origin = "built-in" if s["builtin"] else f"yours, from {s['template']}" if s["template"] else "yours"
        print(f"{s['name']:<14} {views.measures(s, suites)} ({origin}): {s['notes']}")
        print(f"{'':<15}{views.ctx_need(s)}")
        print(f"{'':<15}{json.dumps(s['config'])}")
    print("built-in suites stay as the app ships them; make your own on the app's Suites page")
    print(f"quality tests: {', '.join(quality.datasets.tests())}")


def _drain(store):
    ran, holder = worker.drain(store)
    if holder:
        print(f"the worker in process {holder['pid']} runs the queue; this run waits its turn there "
              "(`modelbench queue` shows where it is)")
    return ran or []


def cmd_profiles(store, args):
    """Each profile: its server, model and ctx, the flags a start adds, its sampler and system prompt."""
    saved = store.profiles()
    for p in saved:
        ctx = p["ctx"] or "the model's"
        print(f"{p['name']:<20} {p['server']} · {p['model']} · ctx {ctx}"
              + (f" · thinking {p['thinking']}" if p["thinking"] else ""))
        print(f"{'':<20} flags   {views.flags_text(profiles.flags(p)) or '-'}")
        if p["sampler"]:
            print(f"{'':<20} sampler " + ", ".join(f"{k} {v}" for k, v in p["sampler"].items()))
        if p["system_prompt"]:
            print(f"{'':<20} system  {p['system_prompt'][:100]!r}")
    if not saved:
        print("no profiles yet: the Profiles page makes them")


def cmd_run(store, args):
    ladder = [int(x) for x in args.ladder.split(",")] if args.ladder else None
    overrides = {"ladder": ladder, "repetitions": args.reps, "output_tokens": args.output_tokens,
                 "warmup": False if args.no_warmup else None, "limit": args.limit,
                 "tests": args.tests.split(",") if args.tests else None, "thinking": args.thinking,
                 "per_cell": args.per_cell, "port": args.port,
                 "brain_suites": args.brain_suites.split(",") if args.brain_suites else None}
    if args.profile:
        if args.model or args.server or args.ctx or args.flags:
            sys.exit("modelbench: --profile brings its own model, server, ctx and flags")
        run_id = profiles.enqueue(store, args.suite, args.profile, **overrides)
    elif not (args.model and args.server):
        sys.exit("modelbench: a run needs --model and --server, or --profile")
    else:
        run_id = worker.enqueue(store, args.suite, args.server, args.model, ctx=args.ctx, flags=args.flags,
                                **overrides)
    print(f"queued run {run_id}" + (f": {note}" if (note := views.ctx_note(store.run(run_id))) else ""))
    if args.queue_only:
        return
    for ran in _drain(store):
        if ran != run_id:
            print(f"ran queued run {ran}: {store.run(ran)['status']}")
    if store.run(run_id)["status"] not in ("queued", "running"):
        _show_run(store, run_id)


def cmd_continue(store, args):
    run_id = worker.continue_run(store, args.run)
    print(f"queued run {run_id}: run {args.run} from after its session {len(store.sessions(args.run))}")
    if args.queue_only:
        return
    _drain(store)
    if store.run(run_id)["status"] not in ("queued", "running"):
        _show_run(store, run_id)


def cmd_resume(store, args):
    ran = _drain(store)
    print(f"ran {ran}" if ran else "nothing queued")


def cmd_queue(store, args):
    holder = worker.worker(store)
    print(f"worker: process {holder['pid']}" if holder else "worker: none (`modelbench resume` runs the queue)")
    for r in reversed(store.runs(limit=100, status=("running", "queued"))):
        print(f"{r['id']:>4} {r['status']:<8} {r['suite'] or r['kind']:<10} {r['server'] or '-':<12} "
              f"{r['model'] or '-':<30} "
              f"queued {_when(r['queued_at'])}" + ("  cancel requested" if r["cancel_requested"] else ""))


def cmd_experiment_new(store, args):
    try:
        experiment = experiments.load(args.file)
    except (ValueError, OSError) as exc:
        raise runs.RunError(str(exc)) from None
    experiment_id = experiments.create(store, experiment)
    print(f"experiment {experiment_id}: {experiment['question']} "
          f"(`modelbench experiment queue {experiment_id}` queues it)")


def cmd_experiment_queue(store, args):
    ids = experiments.queue(store, args.experiment)
    print(f"experiment {args.experiment}: queued runs {ids[0]}-{ids[-1]} ({len(ids)}); `modelbench resume` runs "
          "the queue")


def cmd_experiment_show(store, args):
    if args.toml:
        sys.stdout.write(experiments.to_toml(experiments.stored(store, args.experiment)))
        return
    exp = experiments.show(store, args.experiment)
    if args.json:
        print(json.dumps(exp, indent=2, ensure_ascii=False))
        return
    print(f"experiment {exp['id']} ({exp['origin']}): {exp['question']}")
    print(f"  created  {_when(exp['created_at'])}, base seed {exp['seed']}")
    print("  suites   " + ", ".join(f"{s} x{exp['repeats'][s]}" for s in exp["suites"]))
    if exp["notes"]:
        print(f"  notes    {exp['notes']}")
    for arm in exp["arms"]:
        changes = json.dumps(arm["changes"], ensure_ascii=False) if arm["changes"] else "no changes"
        print(f"  arm {arm['label']}: profile {arm['profile']}, {changes}")
        for r in arm["runs"]:
            print(f"    run {r['id']:>4} {r['status']:<10} {r['suite']:<12} repeat {r['repeat']} seed {r['seed']}")
        if not arm["runs"]:
            print("    not queued")


def _step_models(pairs):
    """`--model step=name` (or a bare name for the first step) as {step: name}; the bare form needs the step name."""
    out = {}
    for pair in pairs or []:
        step, sep, name = pair.partition("=")
        if not sep:
            raise runs.RunError(f"--model {pair}: give it as <step>=<model>, e.g. session={pair}")
        out[step.strip()] = name.strip()
    return out


def cmd_trial(store, args):
    try:
        changes = json.loads(args.changes) if args.changes else None
    except ValueError as exc:
        raise runs.RunError(f"--changes is not JSON: {exc}") from None
    chosen = None if args.tools is None else [t for t in args.tools.split(",") if t.strip()]
    run_id = trials.enqueue(store, args.brief, args.profile, workflow=args.workflow,
                            models=_step_models(args.model), changes=changes, ticked=chosen, notes=args.notes or "",
                            tags=args.tag or [])
    run = store.run(run_id)
    print(f"queued trial run {run_id}: brief {args.brief}, workflow {args.workflow}, tools "
          f"{', '.join(run['config']['arm']['tools']) or 'none'}")
    if args.queue_only:
        return
    _drain(store)
    print(f"trial run {run_id}: {store.run(run_id)['status']}; its folder {config.trial_dir(run_id)}")


def cmd_trial_stats(store, args):
    if store.run(args.run) is None:
        raise runs.RunError(f"no run {args.run}")
    stats = trial_stats.collect(store, args.run)
    print(json.dumps(stats, indent=1) if args.json else "\n".join(trial_stats.render(stats)))


def cmd_trial_add(store, args):
    trials.add_intervened(store, args.run)
    print(f"trial run {args.run} joins comparisons (it still records that it was typed into)")


def _calibration(args):
    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    for case in cases:  # a stored trial's folder: a bare number is a run id of this home
        if str(case["folder"]).isdigit():
            case["folder"] = config.trial_dir(int(case["folder"]))
    return gates.calibrate(gates.resolve(args.gate), cases)


def cmd_gate_calibrate(store, args):
    report = _calibration(args)
    for cid, entry in report["checks"].items():
        print(f"{cid}: {'agrees' if entry['agrees'] else 'DISAGREES'} on {len(entry['cases'])} trials")
        for c in entry["cases"]:
            print(f"  {c['case']}: expected {c['expected']}, got {c['got']}" + ("" if c["agrees"] else "  <-- wrong"))
    if not report["agrees"]:
        raise runs.RunError("the replays disagree with the known verdicts; a check that does so is not promoted")


def cmd_gate_promote(store, args):
    version = gates.promote(args.gate, args.check, _calibration(args))
    print(f"{args.gate} v{version}: {args.check} now decides the verdict (fail)")


def cmd_cancel(store, args):
    run = worker.cancel(store, args.run)
    print(f"run {run['id']}: " + ("cancelled" if run["status"] == "cancelled" else
                                   "asked to stop; its worker stops the server within a second"))


def cmd_result(store, args):
    run = store.run(args.run)
    if run is None or run["kind"] != "suite":
        raise runs.RunError(f"run {args.run} is not a suite run")
    if args.json:
        print(json.dumps(run["result"], indent=2))
    else:
        _show_result(store, run)


def _show_brain(run):
    """A brain-suite run's result (ticket 43): one line per brain suite, the total, the brain's commit."""
    result, prov = run["result"] or {}, (run["provenance"] or {}).get("brain") or {}
    print(f"  suite    {run['suite']}: the brain's {', '.join(prov.get('suites') or [])}; score "
          f"{_fmt(result.get('score'), 3)} over {result.get('n', 0)} cases")
    for t in result.get("tests", []):
        print(f"  {t['test']:<28} {t['passed']:>3}/{t['n']:<3} {_fmt(t['score'], 3):>6}"
              + (f"  ({t['errors']} errors)" if t.get("errors") else ""))
    if prov.get("commit"):
        print(f"  brain    commit {prov['commit'][:10]}{' (dirty)' if prov.get('dirty') else ''}, prompts "
              f"{(prov.get('prompts_commit') or '-')[:10]}")
    brain = result.get("brain") or {}
    if brain.get("results_file"):
        print(f"  file     {brain['results_file']} in the run's folder; embedder {brain.get('embedder')}")


def cmd_rescore(store, args):
    run = store.run(args.run)
    if run and run["suite"] and (store.suite(run["suite"]) or {}).get("kind") == brain_evals.KIND:
        raise runs.RunError(f"run {args.run} is a brain-suite run: the brain's own runner scored its cases; queue it "
                            "again to score them again")
    if run and run["suite"] and (store.suite(run["suite"]) or {}).get("kind") == "sessions":
        sessions.rescore(store, args.run)
        _show_sessions(store, store.run(args.run))
        return
    quality.rescore(store, args.run)
    _show_quality(store.run(args.run))


def cmd_fetch_data(store, args):
    from .quality import fetch
    fetch.fetch(args.only.split(",") if args.only else fetch.SETS)


def cmd_reconstruct(store, args):
    from .quality import recall
    found = [p for p in store.predictions(args.run) if p["test"] == args.test and p["sample_id"] == args.sample
             and p["epoch"] == args.epoch]
    if not found:
        raise runs.RunError(f"run {args.run} has no sample {args.sample!r} of {args.test}")
    target = found[0]["target"]
    try:
        messages = recall.rebuild(args.test, target)
    except (KeyError, ValueError) as exc:
        raise runs.RunError(f"can't rebuild {args.test} {args.sample}: {exc}") from None
    text = json.dumps(messages, ensure_ascii=False, indent=1)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
    else:
        print(text)
    how = (f"seed {target['seed']}, {target['units']} units, depth {target['depth']:g}" if "seed" in target
           else f"row {target['row']} of the fetched data")
    print(f"{args.test} {args.sample}: {how}; {target['tokens']} tokens counted when built, "
          f"{found[0]['input_tokens']} recorded by the server; sha256 matches", file=sys.stderr)


def cmd_hwinfo(store, args):
    path, count = hwinfo.attach(store, args.run, args.file)
    manifest.record(store, args.run)
    print(f"{count} rows of {path} attached to run {args.run}")
    for field, c in hwinfo.compare(store, args.run).items():
        print(f"  {field:<22} app {c['app']:>9}  HWiNFO {c['hwinfo']:>9}  |diff| mean {c['mean_abs_diff']:>7} "
              f"max {c['max_abs_diff']:>7}  ({c['n']} rows, {c['column']})")


def cmd_ui(store, args):
    store.import_defaults(config.load_defaults())  # settings added since this database was made
    port = args.port or store.setting("ui_port", 8790)
    store.close()  # the app opens its own connections, one per thread
    if app.launch(port) == "opened":
        print(f"modelbench already runs on {app.HOST}:{port}; opened a window on it")


def cmd_moe_size(store, args):
    model = store.model(args.model)
    if model is None:
        raise runs.RunError(f"no model {args.model!r}; `modelbench models` lists them")
    vram = args.vram_mib
    if vram is None:
        from .telemetry import Probe
        probe = Probe()
        vram = probe.read(None).get("gpu_total_mib")
        probe.close()
        if vram is None:
            raise runs.RunError("no NVIDIA card found; give --vram-mib")
    plan = gguf.moe_offload(model["path"], round(vram), reserve_mib=args.reserve_mib, kv_mib=args.kv_mib)
    print(f"{model['name']}: {plan['layers']} MoE layers, experts {plan['expert_mib_per_layer']} MiB per layer "
          f"({plan['expert_mib']} MiB in all), everything else {plan['other_mib']} MiB")
    print(f"  card {plan['vram_mib']} MiB - reserve {plan['reserve_mib']} - KV {plan['kv_mib']} - everything else "
          f"{plan['other_mib']} = {plan['room_mib']} MiB for experts: {plan['gpu_expert_layers']} layers on the GPU")
    print(f"  --n-cpu-moe {plan['n_cpu_moe']}  (GPU about {plan['gpu_mib']} MiB of weights, CPU {plan['cpu_mib']} "
          "MiB); check the run's load_tensors buffer lines (`modelbench show <run>`)")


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
    c.add_argument("models_json", nargs="?", help="default: the brain_models_json setting")
    c = command("add-model", cmd_add_model, "add a model file")
    c.add_argument("name")
    c.add_argument("path")
    c.add_argument("--ctx", type=int)
    c = command("served-as", cmd_served_as, "what a server that serves many models (ollama, lmstudio, lemonade) "
                                            "calls a model: its Ollama tag, LM Studio key or Lemonade name; on "
                                            "polystrata, the name the server reports for it (omp asks for it)")
    c.add_argument("model")
    c.add_argument("kind", choices=[k for k, cls in runs.ADAPTERS.items() if cls.serves_many or cls.names_model])
    c.add_argument("name", nargs="?", default="", help="leave out to use the model's own name")
    c = command("hash", cmd_hash, "SHA-256 a model's file (a 15 GB file takes a minute)")
    c.add_argument("model")
    command("machine", cmd_machine, "the RAM sticks, speed, CPU and commit limit every new run records")
    command("servers", cmd_servers, "list the servers and runners")
    c = command("server-flags", cmd_server_flags, "replace the flags a server or runner gets at every start with "
                                                  "everything after a lone -- (nothing after it clears them)")
    c.add_argument("server")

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

    c = command("bench", cmd_bench, "run llama-bench once on a model and store its rows as the model's reference "
                                    "rows; flags after -- (-p 512,4096 -n 128 -ngl 99 -fa on -ub 512 -r 3) "
                                    "(loads a real model: owner's call)")
    c.add_argument("model")
    c.add_argument("--server", default="llama-bench")

    c = command("import-log", cmd_import_log, "store a saved log as a run, parsed")
    c.add_argument("file")
    c.add_argument("--family", choices=["llamacpp", "bmoe"], required=True)
    c.add_argument("--model")
    c = command("runs", cmd_runs, "list the latest runs")
    c.add_argument("--limit", type=int, default=30)
    c = command("show", cmd_show, "one run: status, load time, backend and its evidence, flags, parsed summary; "
                                  "`show run <id>`: its manifest (what served it, where its logs are)")
    c.add_argument("run", nargs="+", metavar="run id", help="`<id>`, or `run <id>` for the manifest")
    c.add_argument("--json", action="store_true", help="the database row, or with `run` the manifest file")
    c = command("manifest", cmd_manifest, "write run.json for every finished run that has none, from the database "
                                          "(safe to run twice)")
    c.add_argument("--backfill", action="store_true", required=True)
    c = command("log", cmd_log, "a run's log lines (seconds since start, stream, raw text)")
    c.add_argument("run", type=int)
    c.add_argument("--grep")
    c.add_argument("--kind", help="only lines parsed as this kind (buffer, error, generation, ...)")
    c.add_argument("--tail", type=int)
    c.add_argument("--parsed", action="store_true", help="show the parsed fields beside each line")
    c = command("requests", cmd_requests, "a suite run's request proxy log: per request its time, path, status, "
                                          "tokens, tool-definition bytes and what the proxy changed")
    c.add_argument("run", type=int)
    c.add_argument("--bodies", action="store_true", help="also the body received and the body forwarded")
    c.add_argument("--json", action="store_true", help="the log's rows as JSON")
    c = command("reparse", cmd_reparse, "parse a run's stored lines again with the current parsers")
    c.add_argument("run", type=int)
    c.add_argument("--family", choices=["llamacpp", "bmoe"])

    command("suites", cmd_suites, "list the suites and their config")
    command("profiles", cmd_profiles, "list the profiles: saved server, model, flags, sampler and system prompt")
    c = command("run", cmd_run, "queue a suite run and run the queue (one run at a time), then print the result "
                                "(loads a real model: owner's call)")
    c.add_argument("suite")
    c.add_argument("--profile", help="a saved profile: its server, model, ctx, flags, sampler, thinking and system "
                                     "prompt (`modelbench profiles` lists them)")
    c.add_argument("--model")
    c.add_argument("--server")
    c.add_argument("--ctx", type=int)
    c.add_argument("--port", type=int)
    c.add_argument("--ladder", help="prompt sizes in tokens, comma-separated (default: the suite's)")
    c.add_argument("--reps", type=int, help="repetitions per prompt size")
    c.add_argument("--output-tokens", type=int, help="tokens per decode (256+ for a valid decode measurement)")
    c.add_argument("--no-warmup", action="store_true")
    c.add_argument("--tests", help="quality: test names, comma-separated (default: the suite's)")
    c.add_argument("--limit", type=int, help="quality: samples per fixed-set test (tool use, instructions); "
                                             "the recall tests take --per-cell instead")
    c.add_argument("--per-cell", type=int, help="recall: samples per length and depth")
    c.add_argument("--thinking", choices=["on", "off"], help="quality: let the model think (default: the suite's)")
    c.add_argument("--brain-suites", help="brain: the brain's suites, comma-separated (default: the suite's): "
                                          + ", ".join(brain_evals.BRAIN_SUITES))
    c.add_argument("--queue-only", action="store_true", help="queue it and return; `resume` runs the queue")
    command("resume", cmd_resume, "run what is queued (after a restart, or runs queued with --queue-only)")
    c = command("continue", cmd_continue, "carry a sessions run that a hang, a stop, an error or the memory guard cut "
                                          "off on from its last stored session, as a new run (loads a real model: "
                                          "owner's call)")
    c.add_argument("run", type=int)
    c.add_argument("--queue-only", action="store_true", help="queue it and return; `resume` runs the queue")
    command("queue", cmd_queue, "the worker, the running run and what waits")
    e = command("experiment", None, "a question answered by runs: its arms (a profile plus changes), suites and "
                                    "repeats").add_subparsers(dest="action", required=True)
    for name, func, help in (
            ("new", cmd_experiment_new, "check and store an experiment from a TOML file (question, origin, seed, "
                                        "suites, repeats, [[arms]] with label, profile and changes)"),
            ("queue", cmd_experiment_queue, "add an experiment's runs to the queue: arm by arm, repeats together"),
            ("show", cmd_experiment_show, "an experiment, its arms and their runs")):
        c = e.add_parser(name, help=help, description=help)
        c.set_defaults(func=func)
        c.add_argument("file" if name == "new" else "experiment", type=str if name == "new" else int)
        if name == "show":
            c.add_argument("--toml", action="store_true", help="as the TOML file `experiment new` reads")
            c.add_argument("--json", action="store_true")
    c = command("trial", cmd_trial, "queue a trial: a brief carried out by a workflow with an arm (profile, model "
                                    "per step, changes, ticked tools), then run the queue (loads a real model and "
                                    "starts omp: owner's call)")
    c.add_argument("brief", help="a brief's name (the Briefs page lists them)")
    c.add_argument("--profile", required=True, help="the arm's profile: server, model, ctx, flags, sampler")
    c.add_argument("--workflow", default="one-session")
    c.add_argument("--model", action="append", metavar="STEP=MODEL", help="a step's model (default: the profile's)")
    c.add_argument("--tools", help="the ticked tools, comma-separated; '' for none (default: what the brief and the "
                                   "workflow name)")
    c.add_argument("--changes", help="the arm's changes as JSON: start, flags, ctx, sampler, request, omp")
    c.add_argument("--notes")
    c.add_argument("--tag", action="append")
    c.add_argument("--queue-only", action="store_true", help="queue it and return; `resume` runs the queue")
    c = command("trial-stats", cmd_trial_stats, "a trial's numbers: turns, tool errors, aborts, loop-guard hits, "
                                                "screenshots, draft tokens, RAM at start, HWiNFO rows, gate verdict")
    c.add_argument("run", type=int)
    c.add_argument("--json", action="store_true")
    c = command("trial-add", cmd_trial_add, "let a trial the owner typed into join comparisons")
    c.add_argument("run", type=int)
    c = command("gate-calibrate", cmd_gate_calibrate, "replay a gate's checks on stored trials with a known verdict "
                                                      "(cases: a JSON list of {name, folder, expect: {check: "
                                                      "fail|pass}}; folder may be a run id)")
    c.add_argument("gate")
    c.add_argument("cases", help="the JSON file")
    c = command("gate-promote", cmd_gate_promote, "promote a check from warn to fail, after a calibration that "
                                                  "agrees; the gate records when (a new gate version)")
    c.add_argument("gate")
    c.add_argument("check")
    c.add_argument("cases", help="the calibration cases, as for gate-calibrate")
    c = command("cancel", cmd_cancel, "cancel a queued run, or stop a running one")
    c.add_argument("run", type=int)
    c = command("result", cmd_result, "a suite run's percentiles, timing check, memory and spill")
    c.add_argument("run", type=int)
    c.add_argument("--json", action="store_true")
    c = command("rescore", cmd_rescore, "score a quality run's stored predictions again with the current scorer, or "
                                        "run a sessions run's hidden tests again on each session's git bundle (no "
                                        "server, no model)")
    c.add_argument("run", type=int)
    c = command("fetch-data", cmd_fetch_data, "download the recall, code and edit tests' fixed data once (LongBench "
                                              "v1, openai/mrcr, HumanEval+ and MBPP+, Exercism's Python exercises; "
                                              "about 1.5 GB read, a few MB kept) "
                                              "into MODELBENCH_HOME/datasets")
    c.add_argument("--only", help="longbench, mrcr, evalplus, exercism, comma-separated (default all)")
    c = command("reconstruct", cmd_reconstruct, "rebuild the exact prompt one recall sample sent, from its stored "
                                                "seed and size (or its fetched row), checked against its hash")
    c.add_argument("run", type=int)
    c.add_argument("test")
    c.add_argument("sample", help="the sample id, e.g. 12288@0.5#0")
    c.add_argument("--epoch", type=int, default=1)
    c.add_argument("--out", help="write the messages (JSON) to this file instead of printing them")
    c = command("hwinfo", cmd_hwinfo, "attach the HWiNFO rows (the newest CSV matching the hwinfo_pattern setting, "
                                      "read-only) that cover a run, and compare them with the app's telemetry")
    c.add_argument("run", type=int)
    c.add_argument("--file", help="this CSV instead of the newest")
    c = command("bundle", cmd_bundle, "write a folder under MODELBENCH_HOME/bundles an agent can analyse without the "
                                      "database: manifests, logs, predictions.csv, the HWiNFO rows that cover the runs")
    c.add_argument("action", choices=("run", "experiment"))
    c.add_argument("id", type=int)
    c.add_argument("--sessions", action="store_true", help="a trial's session log too")
    c = command("ui", cmd_ui, "start the app (API and UI on 127.0.0.1) and open an Edge window; when it already "
                              "runs, open a window on it")
    c.add_argument("--port", type=int, help="default: the ui_port setting")
    c = command("moe-size", cmd_moe_size, "--n-cpu-moe for a MoE GGUF from its tensor sizes (reads the header only)")
    c.add_argument("model")
    c.add_argument("--vram-mib", type=float, help="the card's memory (default: NVML's total)")
    c.add_argument("--reserve-mib", type=int, default=1024, help="CUDA context and compute buffers (default 1024)")
    c.add_argument("--kv-mib", type=int, default=0, help="the KV cache at the run's context")
    return p


def cmd_bundle(store, args):
    if args.action == "run":
        folder = bundle.bundle_run(store, args.id, sessions=args.sessions)
    else:
        folder = bundle.bundle_experiment(store, args.id, sessions=args.sessions)
    print(f"bundle of {args.action} {args.id}: {folder}")


def main(argv=None):
    """Everything after a lone `--` goes to the server or runner as flags (`run`, `check`, `bmoe-cli`, `bench`)."""
    sys.stdout.reconfigure(errors="replace")  # log lines may hold characters the console's code page lacks
    argv = list(sys.argv[1:] if argv is None else argv)
    flags = argv[argv.index("--") + 1:] if "--" in argv else []
    args = parser().parse_args(argv[:len(argv) - len(flags) - 1] if "--" in argv else argv)
    args.flags = flags
    try:
        with Store(config.db_path()) as store:
            args.func(store, args)
    except (runs.RunError, Busy, FileNotFoundError) as exc:
        sys.exit(f"modelbench: {exc}")
    except KeyboardInterrupt:
        sys.exit("modelbench: stopped; the run is stored as interrupted")


if __name__ == "__main__":
    main()
