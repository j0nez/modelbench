"""What the UI shows, shaped from store rows without the UI: a results-table row per run and per quality test, flags
as one editable line, the machine's memory against the abort limits, a run's timings and progress, the speed a
server's log reports per request, and a sessions run's summary, timeline and sessions."""

import json
import shlex
import subprocess
import time

from . import request, worker
from .config import home
from .quality import sessions as session_suite
from .quality import workflow

NEAR_POINTS = 5  # a reading this close under its limit shows as near


def _round(value, digits=1):
    return None if value is None else round(value, digits)


def _per_rung(rungs, metric, digits):
    """'59.4 / 58.4': a metric's p50 per prompt size, smallest prompt first."""
    values = [(r.get(metric) or {}).get("p50") for r in rungs]
    return " / ".join("-" if v is None else f"{v:.{digits}f}" for v in values)


def _gib(mib):
    return None if mib is None else round(mib / 1024, 1)


def machine_label(prov):
    """The machine a run was measured on (`16 GB 2x8 @2133`), `(inferred)` for a run from before it was recorded."""
    m = prov.get("machine") or {}
    return m.get("label") and m["label"] + (" (inferred)" if m.get("inferred") else "")


RUNNERS = {"speed": "Speed", "quality": "Tests", "sessions": "Sessions",  # a suite's kind, in words
           "brain": "The brain's evals"}


def measures(suite, suites):
    """What a suite measures, in words (UI redesign ticket 10): its own label, else its template's, else its runner's.
    `suites`: every suite by name."""
    template = suites.get(suite.get("template") or "") or {}
    return suite.get("measures") or template.get("measures") or RUNNERS.get(suite["kind"], suite["kind"])


def suite_labels(store):
    """Each suite's name with what it measures, for a picker: {name: 'tool-use · Tool calls'}."""
    suites = {s["name"]: s for s in store.suites()}
    return {name: f"{name} · {measures(s, suites)}" for name, s in suites.items()}


SAMPLER_SOURCES = {"suite": "the suite's pin", "default": "the default sampler",
                   "server": "the server's own"}  # server: a run from before ticket 10 that sent none


def sampler_values(sampler):
    """A sampler in words: `greedy`, `temperature 0.6, top_k 20`, or `none sent`."""
    if not sampler:
        return "none sent"
    return "greedy" if sampler == request.GREEDY else ", ".join(f"{k} {v}" for k, v in sampler.items())


def sampler_note(config):
    """A suite run's sampler and where it came from (`worker.run_sampler`): `temperature 0.6, top_k 20 (profile X)`,
    `greedy (the default sampler)`; None for a run that records none (a CLI run, an import)."""
    source = config.get("sampler_source")
    if source is None:
        return None
    where = f"profile {config.get('profile')}" if source == "profile" else SAMPLER_SOURCES[source]
    return f"{sampler_values(config.get('sampler'))} ({where})"


def ctx_note(run):
    """`ctx 25,856: raised from 24,576 for recall's 24k prompts` when queueing raised the run's ctx, or what a ctx
    given for the run is too small for (worker.enqueue); else None."""
    config = run.get("config") or {}
    if "project" in config:  # a sessions run: nothing is skipped, its sessions end sooner (context-full)
        if config.get("ctx_raised"):
            return f"ctx {run['ctx']:,}: raised from {config['ctx_raised']['from']:,} to the context its suite asks for"
        if config.get("ctx_short"):
            return (f"ctx {run['ctx']:,}: given for the run, below the context its suite asks for (its sessions end "
                    "sooner, context-full)")
        return None
    if raised := config.get("ctx_raised"):
        return f"ctx {run['ctx']:,}: raised from {raised['from']:,} for {raised['for']}"
    if short := config.get("ctx_short"):
        return f"ctx {run['ctx']:,}: given for the run, too small for {short} (skipped)"
    return None


def ctx_need(suite):
    """What context a suite needs, in words (worker.needs_ctx)."""
    need = worker.needs_ctx(suite["kind"], suite["config"])
    if need is None:
        return "context: no need of its own (its prompts are short)"
    if suite["kind"] == "sessions":
        return (f"context: needs {need[0]:,} tokens: a session's conversation may grow to {need[1]:,} beside its "
                f"reply; a run with less gets {worker.rounded_ctx(need[0]):,}, unless a ctx is given for it (its "
                "sessions then end sooner, context-full)")
    return (f"context: needs {need[0]:,} tokens for its {worker.tokens_text(need[1])} prompts and the reply: a run "
            f"with less gets {worker.rounded_ctx(need[0]):,}, unless a ctx is given for it")


def result_row(run):
    """One results-table row for a run as `Store.runs` returns it: provenance, backend, flags, speed, peak memory."""
    prov = run.get("provenance") or {}
    result = run.get("result") or {}
    rungs = result.get("rungs") or []
    mem = result.get("memory") or {}
    first = (rungs[0].get("decode_tps") or {}).get("p50") if rungs else None
    return {
        "id": run["id"], "started": time.strftime("%Y-%m-%d %H:%M", time.localtime(run["started_at"])),
        "kind": run["kind"], "suite": run.get("suite"), "status": run["status"], "error": run.get("error"),
        "model": run.get("model"), "quant": (prov.get("model") or {}).get("quant"),
        "sha256": ((prov.get("model") or {}).get("sha256") or "")[:8],
        "server": run.get("server"), "build": (prov.get("server") or {}).get("version"),
        "backend": run.get("backend"), "ctx": run.get("ctx"),
        "launch": flags_text((prov.get("launch") or {}).get("flags") or []),
        "flags": ", ".join(run.get("flags") or []), "driver": (prov.get("gpu") or {}).get("driver"),
        "machine": machine_label(prov), "profile": (run.get("config") or {}).get("profile"),
        "sampler": sampler_note(run.get("config") or {}),
        "load_s": _round(run.get("ready_s"), 2), "took_s": _round(took(run), 0),
        "gpu_temp": _round(mem.get("gpu_temp_c"), 0), "cpu_temp": _round(mem.get("cpu_temp_c"), 0),
        "prompts": " / ".join(f"{r['prompt_tokens']:.0f}" if r.get("prompt_tokens") else "-" for r in rungs),
        "decode_tps": _per_rung(rungs, "decode_tps", 1), "decode_first": first,
        "prefill_tps": _per_rung(rungs, "prefill_tps", 0), "ttft_ms": _per_rung(rungs, "ttft_ms", 0),
        "ram_pct": _round(mem.get("ram_pct")), "commit_pct": _round(mem.get("commit_pct")),
        "vram_gib": _gib(mem.get("gpu_used_mib")), "ram_net_gib": _gib(mem.get("ram_used_mib_net")),
        "commit_net_gib": _gib(mem.get("commit_mib_net")),
        "spill": ("yes" if result.get("spill") else "no") if result else "",
        "quality": _round(result.get("score"), 3), "tests": len(result.get("tests") or []) or None,
    }


def quality_rows(run):
    """The results-table rows of a quality run, one per test: the test, its model and server with their provenance,
    and its score with the pass rate's 95 % interval (over problems), a code test's base-only score, an edit test's
    pass@1, pass@2 and tool-call errors per sample, loop rates and
    how its samples ended."""
    base = result_row(run)
    keep = ("id", "started", "status", "model", "quant", "sha256", "server", "build", "backend", "ctx", "launch",
            "flags", "machine")
    return [{**{k: base[k] for k in keep}, "test": t["test"], "n": t["n"], "score": t["score"], "passed": t["passed"],
             "interval": "{:.0%} to {:.0%}".format(*t["interval"]) if t.get("interval") else None,
             "base": t.get("base"), "pass_1": t.get("pass_1"), "pass_2": t.get("pass_2"),
             "tool_errors": t.get("tool_errors"), "errors": t["errors"], "loop_rate": t["loop_rate"],
             "text_loop_rate": t["text_loop_rate"],
             "turns": t["turns"], "ends": ", ".join(f"{k} {v}" for k, v in t["terminations"].items()),
             "output_tokens": t["output_tokens"], "time_s": _round(t["time_s"], 2)}
            for t in (run.get("result") or {}).get("tests") or []]


def flags_text(flags):
    """Flags as one line the owner can edit (Windows quoting)."""
    return subprocess.list2cmdline(flags)


def flag_groups(flags):
    """Flags as one text per option with its values ("-ngl 99", "--no-mmap"), for chips; a negative number is a
    value, not an option."""
    groups = []
    for flag in flags:
        option = flag.startswith("-") and not flag.lstrip("-").replace(".", "", 1).isdigit()
        if option or not groups:
            groups.append([flag])
        else:
            groups[-1].append(flag)
    return [flags_text(group) for group in groups]


def parse_flags(text):
    """The flags in an edited line: split on spaces outside double quotes, backslashes kept (Windows paths)."""
    return [part[1:-1] if len(part) > 1 and part[0] == part[-1] == '"' else part
            for part in shlex.split(text, posix=False)]


def _level(pct, limit):
    if pct is None:
        return "ok"
    return "over" if pct >= limit else "near" if pct >= limit - NEAR_POINTS else "ok"


def memory_status(tick, ram_limit, commit_limit):
    """RAM % and commit against the abort limits for a telemetry tick: {ram: {...}, commit: {...}}, each with its
    level (ok, near: within 5 points, over)."""
    ram, commit = tick.get("ram_pct"), tick.get("commit_pct")
    return {"ram": {"pct": _round(ram), "limit": ram_limit, "level": _level(ram, ram_limit)},
            "commit": {"pct": _round(commit), "limit": commit_limit, "level": _level(commit, commit_limit),
                       "gib": _gib(tick.get("commit_mib")), "limit_gib": _gib(tick.get("commit_limit_mib"))}}


def compact_json(value):
    """Parsed log fields on one line."""
    return json.dumps(value, ensure_ascii=False, separators=(", ", ": "))


def took(run, now=None):
    """Seconds from the run's start to its end, or to `now` while it runs; None for a run still queued."""
    if run.get("status") == "queued" or not run.get("started_at"):
        return None
    end = run.get("ended_at") or (now if now is not None else time.time())
    return max(0.0, end - run["started_at"])


def duration(seconds):
    """'38 s', '4 m 12 s', '1 h 03 m'."""
    if seconds is None:
        return "-"
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds} s"
    if seconds < 3600:
        return f"{seconds // 60} m {seconds % 60:02d} s"
    return f"{seconds // 3600} h {seconds % 3600 // 60:02d} m"


def clock(t):
    return "-" if not t else time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))


def run_times(run, now=None):
    """A run's timeline as labelled text: queued, started, ended, how long it took (or has run), the load, the
    measuring and the wait in the queue."""
    now = time.time() if now is None else now
    measuring_at = (run.get("progress") or {}).get("measuring_at")
    measured = ((run.get("ended_at") or now) - measuring_at) if measuring_at else None
    waited = run["started_at"] - run["queued_at"] if run.get("queued_at") and run.get("status") != "queued" else None
    return {"queued": clock(run.get("queued_at")), "started": clock(run["started_at"]) if run["status"] != "queued"
            else "-", "ended": clock(run.get("ended_at")),
            "took": duration(took(run, now)) + (" so far" if run["status"] == "running" else ""),
            "load": duration(run.get("ready_s")) if run.get("ready_s") is not None else "-",
            "measuring": duration(measured), "waited": duration(waited)}


PHASES = {"idle": "measuring the idle machine", "loading": "loading the model", "measuring": "measuring",
          "stopping": "stopping the server"}


def progress(run, now=None):
    """Where a run is: {phase (words), done, total, unit, fraction 0..1 or None, eta_s, current}. The ETA assumes the
    rest goes at the pace so far."""
    now = time.time() if now is None else now
    p = run.get("progress") or {}
    done, total = p.get("done"), p.get("total")
    fraction = min(1.0, done / total) if total and done is not None else None
    eta = None
    if fraction and fraction < 1 and p.get("measuring_at") and run.get("status") == "running":
        eta = (now - p["measuring_at"]) / done * (total - done)
    phase = run["status"] if run.get("status") not in ("running",) else PHASES.get(p.get("phase"), "starting")
    return {"phase": phase, "done": done, "total": total, "unit": p.get("unit") or "steps", "fraction": fraction,
            "eta_s": eta, "current": p.get("current")}


def request_speed(line):
    """(decode tok/s, prefill tok/s) a server's log reports for one request, from a parsed log line, or None: llama-
    server prints the prefill and the decode on two lines, bmoe-server both on its answer line."""
    kind, f = line.get("kind"), line.get("fields") or {}
    if kind == "eval_timing":
        return f.get("tps"), None
    if kind == "prompt_timing":
        return None, f.get("tps")
    if kind == "answer":
        prefill = f["prompt_tokens"] / f["prefill_s"] if f.get("prefill_s") and f.get("prompt_tokens") else f.get(
            "prefill_tps")
        return f.get("tps"), prefill
    return None


def queued_what(config):
    """What a queued run does, in a few words: its tests, its project or its ladder."""
    if config.get("brief"):  # a trial (ticket 22)
        tools = ", ".join(config["arm"]["tools"]) or "no tools"
        return f"trial of brief {config['brief']}, workflow {config['workflow']}, {tools}"
    if config.get("tests"):
        if config.get("limit") is None and config.get("per_cell") is not None:  # recall: samples per length and depth
            return f"{len(config['tests'])} tests, {config['per_cell']} samples per cell"
        return f"{len(config['tests'])} tests, {config.get('limit')} samples each"
    if config.get("project"):
        cap = config.get("session_cap") or 0
        return f"project {config['project']}, " + (f"at most {cap} sessions" if cap > 0 else
                                                    "at most twice its tickets in sessions")
    return f"ladder {config.get('ladder')}"


# a sessions run (quality/sessions.py)

def _ids(ids, none="-"):
    return ", ".join(ids) if ids else none


def _count(n):
    return "-" if n is None else f"{n:,}"


def _tickets(run, sessions):
    """The run's ticket ids: the result's, else the hidden tests' of the last stored session (in plan order)."""
    tickets = (run.get("result") or {}).get("tickets")
    if tickets:
        return list(tickets)
    return list((sessions[-1]["checks"] or {}) if sessions else [])


def session_summary(run, sessions):
    """A sessions run's numbers (sessions.summarize's): the stored result once the run has its summary, else counted
    from the sessions stored so far; with `cap` (the most sessions it gets), `workspace` (the folder's absolute path,
    or None before it is set up) and `text`, the summary in one line."""
    result, config = run.get("result") or {}, run.get("config") or {}
    tickets = _tickets(run, sessions)
    out = {**result} if "curve" in result else {**result, **session_suite.summarize(
        tickets, sessions, result.get("end"), result.get("test_totals"), config)}
    flow = workflow.settings({**session_suite.DEFAULTS, **config})
    tests = out.get("test_score", out.get("score", 0.0))
    cap = config.get("session_cap") or 0  # as sessions.session_cap: 0 is twice the tickets
    cap = cap if cap > 0 else 2 * len(tickets) if tickets else (run.get("progress") or {}).get("total")
    end = out.get("end") or ("running" if run.get("status") in ("queued", "running") else run.get("status"))
    steps = out.get("steps_per_verified")  # not in a result stored before agentic ticket 11
    per = (f"{out['tokens_per_verified']:,} tokens" + (f", {steps} tool calls" if steps is not None else "")
           + f" and {out['seconds_per_verified']} s per verified ticket"
           if out.get("tokens_per_verified") is not None else "no verified ticket")
    claims = ("" if out.get("false_claims") is None and flow["plan"] == "model" else
              f" · false claims {_ids(out['false_claims'], 'none')} · missed claims "
              f"{_ids(out['missed_claims'], 'none')}")
    text = (f"{end} after {out['sessions']}" + (f" of at most {cap}" if cap else "") + " sessions: "
            f"{round(100 * tests)} % of the hidden tests passing, {len(out['verified'])} of {len(tickets)} tickets "
            f"verified{claims} · {out['regressions']} regression{'' if out['regressions'] == 1 else 's'} · {per}")
    return {**out, "tickets": tickets, "cap": cap, "text": text, "workflow_text": workflow.describe(flow),
            "leaks": workflow.leaks(flow), "chart": out.get("test_curve") or out.get("curve") or [],
            "workspace": str(home() / result["workspace"]) if result.get("workspace") else None}


SESSION_COLUMNS = (("seq", "Session"), ("end", "Ended by"), ("turns", "Turns / calls"), ("passing", "Tests passing"),
                   ("new", "Newly passing"), ("regressed", "Regressed"), ("claimed", "Claimed"), ("flags", "Flags"),
                   ("rediscovery", "Before the first change"), ("tokens", "Tokens in / out"), ("time", "Time"),
                   ("commits", "Commits"), ("test_runs", "Test runs"), ("handoff", "Handoff"),
                   ("harness", "Harness"))


def _handoff_cell(record):
    """How the session's handoff went (agentic ticket 04): agent (its own prose), the schema's status, harness."""
    record = record or {}
    if record.get("kind") != "schema":
        return record.get("kind") or "agent"
    status = record.get("status") or "-"
    return f"schema: {status}" + (f" ({record['reason']})" if status != "valid" and record.get("reason") else "")


def _harness_cell(harness):
    """What the harness did in the session, in words; '-' for nothing."""
    h, parts = harness or {}, []
    if (plan := h.get("plan")) is not None:
        parts.append(f"plan {plan['status']}" + (f" ({plan['size']} features)" if plan.get("size") else ""))
    if h.get("guard_step") is not None:
        parts.append(f"guard at call {h['guard_step']}")
    if h.get("cleared"):
        parts.append(f"cleared {h['cleared']} results")
    if h.get("observation_cuts"):
        parts.append(f"cut {h['observation_cuts']} results")
    if fault := h.get("fault"):
        parts.append(f"fault {fault['kind']}: {fault['what']}" if fault.get("applied") else
                     f"fault {fault['kind']} not applied: {fault['what']}")
    if (lesson := h.get("lesson")) is not None:
        parts.append(f"lesson added for {lesson['claim']}" if lesson.get("added") else f"no lesson: {lesson['why']}")
    return "; ".join(parts) or "-"


def session_rows(run, sessions):
    """The timeline: a row per stored session (SESSION_COLUMNS), each with its tickets passing against the session
    before (newly passing, regressed) and what it cost to find its way back in (tool calls and prompt tokens before
    its first change to a project file; '-' when it changed none)."""
    tickets = _tickets(run, sessions)
    rows, before = [], []
    for s in sessions:
        verified = s["verified"] or []
        rows.append({
            "seq": s["seq"], "end": s["end_reason"], "turns": f"{s['turns']} / {s['steps']}",
            "passing": f"{len(verified)} of {len(tickets)}", "new": _ids([t for t in verified if t not in before]),
            "regressed": _ids(s["regressions"] or []), "claimed": _ids(s["claimed"] or []),
            "flags": _ids(s["flags"] or []),
            "rediscovery": "-" if s["rediscovery_steps"] is None else
            f"{s['rediscovery_steps']} calls, {_count(s['rediscovery_tokens'])} tokens",
            "tokens": f"{_count(s['input_tokens'])} / {_count(s['output_tokens'])}", "time": duration(s["time_s"]),
            "commits": s["commits"], "test_runs": s["test_runs"],
            "handoff": _handoff_cell((s.get("harness") or {}).get("handoff")),
            "harness": _harness_cell(s.get("harness"))})
        before = verified
    return rows


CALL_TEXT = 300  # characters of a call's arguments and result the session's call list shows


def _short(text, limit=CALL_TEXT):
    text = text if isinstance(text, str) else compact_json(text)
    return text if len(text) <= limit else text[:limit] + " …"


def session_detail(session):
    """One session opened up: its diff, its tool calls (arguments and result cut short), the hidden tests that fail
    after it with their output, the lines it added that look like a reach outside the project, its last answer and
    error."""
    transcript = session["transcript"] or {}
    return {"diff": session["diff"] or "", "bundle": session["bundle"],
            "calls": [{"turn": c.get("turn"), "name": c.get("name"), "arguments": _short(c.get("arguments")),
                       "result": _short(c.get("result") or ""), "error": c.get("error") or ""}
                      for c in transcript.get("calls") or []],
            "failing": [(t, c.get("output") or "") for t, c in (session["checks"] or {}).items()
                        if not c.get("passed")],
            "reach": [f"{r.get('file')}: {r.get('line')} ({r.get('why')})" for r in transcript.get("reach") or []],
            "answer": transcript.get("answer") or "", "error": transcript.get("error")}
