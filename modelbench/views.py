"""What the UI shows, shaped from store rows without the UI: a results-table row per run and per quality test, flags
as one editable line, and the machine's memory against the abort limits."""

import json
import shlex
import subprocess
import time

NEAR_POINTS = 5  # a reading this close under its limit shows as near


def _round(value, digits=1):
    return None if value is None else round(value, digits)


def _per_rung(rungs, metric, digits):
    """'59.4 / 58.4': a metric's p50 per prompt size, smallest prompt first."""
    values = [(r.get(metric) or {}).get("p50") for r in rungs]
    return " / ".join("-" if v is None else f"{v:.{digits}f}" for v in values)


def _gib(mib):
    return None if mib is None else round(mib / 1024, 1)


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
        "load_s": _round(run.get("ready_s"), 2),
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
    and its score, loop rates and how its samples ended."""
    base = result_row(run)
    keep = ("id", "started", "status", "model", "quant", "sha256", "server", "build", "backend", "ctx", "launch",
            "flags")
    return [{**{k: base[k] for k in keep}, "test": t["test"], "n": t["n"], "score": t["score"], "passed": t["passed"],
             "errors": t["errors"], "loop_rate": t["loop_rate"], "text_loop_rate": t["text_loop_rate"],
             "turns": t["turns"], "ends": ", ".join(f"{k} {v}" for k, v in t["terminations"].items()),
             "output_tokens": t["output_tokens"], "time_s": _round(t["time_s"], 2)}
            for t in (run.get("result") or {}).get("tests") or []]


def flags_text(flags):
    """Flags as one line the owner can edit (Windows quoting)."""
    return subprocess.list2cmdline(flags)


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
