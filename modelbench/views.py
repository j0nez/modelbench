"""What the UI shows, shaped from store rows without the UI: a results-table row per run and per quality test, flags
as one editable line, the machine's memory against the abort limits, a run's timings and progress, and the speed a
server's log reports per request."""

import json
import shlex
import subprocess
import time

from . import worker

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


def sampler_note(config):
    """`sampler: profile X` when a run's sampler is its profile's, not its suite's (profiles.enqueue); else None."""
    return f"sampler: profile {config.get('profile')}" if config.get("profile_sampler") else None


def ctx_note(run):
    """`ctx 25,856: raised from 24,576 for recall's 24k prompts` when queueing raised the run's ctx, or what a ctx
    given for the run is too small for (worker.enqueue); else None."""
    config = run.get("config") or {}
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


PHASES = {"baseline": "measuring the idle machine", "loading": "loading the model", "measuring": "measuring",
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
