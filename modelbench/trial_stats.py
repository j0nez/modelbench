"""Run stats of a trial (benchmarking ticket 23): the numbers an agent or the owner reads instead of opening omp's
session log. One module, used by the CLI (`modelbench trial-stats`), the trial's end and the page.

`session_stats` reads omp's session logs (`<trial folder>/sessions/*.jsonl`) and the screenshot history the harness
tool keeps in the workspace (`screens/history/*.png`); it is the port of `run-stats.py` of the research data, so the
two agree on the same log. `collect` adds what the rest of the trial recorded: the draft tokens the server's log prints,
RAM and VRAM at the start, the rows of the HWiNFO log that cover the trial, and the gate's verdict per check. Every time
in it is UTC (ISO text) next to unix seconds, so a log line, a HWiNFO row and a proxy request line up.

Reading only: nothing here writes, loads a model or touches a server.
"""

import datetime
import glob
import hashlib
import json
import os
import re
from pathlib import Path

from . import config, hwinfo, proxy

# a server log's draft statistics: llama.cpp prints "draft acceptance rate = 0.34 (  29 accepted /   84 generated)"
DRAFT = re.compile(r"(\d+)\s+accepted\s*/\s*(\d+)\s+(?:generated|drafted)", re.I)
SHOT = "shot.mjs"  # the harness tool that screenshots the page; its runs print RESULT: and, for trouble, WARNING


def _blocks(message, kind):
    content = message.get("content")
    return [c for c in content if isinstance(c, dict) and c.get("type") == kind] if isinstance(content, list) else []


def _text(message):
    content = message.get("content")
    if isinstance(content, str):
        return content
    return "".join(c.get("text", "") for c in content or [] if isinstance(c, dict))


def utc(seconds):
    """ISO text in UTC (millisecond precision, a Z) of unix seconds; None stays None."""
    if seconds is None:
        return None
    return datetime.datetime.fromtimestamp(seconds, datetime.UTC).isoformat(timespec="milliseconds") \
        .replace("+00:00", "Z")


def unix(text):
    """Unix seconds of an ISO time (a Z or an offset; no offset counts as UTC); None for text that is no time."""
    try:
        when = datetime.datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=datetime.UTC)
    return when.timestamp()


def session_logs(folder):
    """The session logs of a trial folder, oldest first."""
    return sorted(glob.glob(os.path.join(str(folder), "sessions", "*.jsonl")))


def _rows(path):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                row = json.loads(line)
            except ValueError:  # a log cut off mid-write
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def frames(history):
    """(how many screenshots the history folder holds, how many are distinct) by content."""
    files = sorted(glob.glob(os.path.join(str(history), "*.png"))) if history else []
    return len(files), len({hashlib.sha1(Path(f).read_bytes()).hexdigest() for f in files})


def session_stats(logs, history=None):
    """The stats of omp session logs (a list of files, or a trial folder): {} when there is no session or no turn;
    else turns, aborts, loop_guard (turns the loop guard ended with an error), longest_reasoning (characters of
    thinking in one turn), output_tokens, tool_calls and tool_errors (by tool), shot_runs, screenshot_reads,
    shot_warnings (shot runs that printed a WARNING), warning_then_edit (of those, answered by an edit or write before
    any screenshot was read), frames and repeat_frames (screenshots in `history` that repeat an earlier one) and the
    time span (`started`/`ended` unix seconds, `started_utc`/`ended_utc`)."""
    if isinstance(logs, (str, Path)):
        logs = session_logs(logs)
    msgs, stamps = [], []
    for path in logs:
        for row in _rows(path):
            stamp = unix(row.get("timestamp"))
            if stamp is not None:
                stamps.append(stamp)
            if row.get("type") == "message" and isinstance(row.get("message"), dict):
                msgs.append(row["message"])
    asst = [m for m in msgs if m.get("role") == "assistant"]
    if not asst:
        return {}
    stats = {
        "sessions": len(logs),
        "turns": len(asst),
        "aborts": sum(1 for m in asst if m.get("stopReason") == "aborted"),
        "loop_guard": sum(1 for m in asst if m.get("stopReason") == "error"
                          and "loop" in (m.get("errorMessage") or "").lower()),
        "longest_reasoning": max(sum(len(c.get("thinking", "")) for c in _blocks(m, "thinking")) for m in asst),
        "output_tokens": sum((m.get("usage") or {}).get("output", 0) for m in asst),
    }
    names, calls, errors = {}, {}, {}
    shot_runs = shot_warn = ignored = reads = 0
    pending = False  # a WARNING was shown and no screenshot has been read since
    for m in msgs:
        if m.get("role") == "assistant":
            for c in _blocks(m, "toolCall"):
                args = c.get("arguments") or {}
                names[c.get("id")] = c.get("name")
                calls[c.get("name")] = calls.get(c.get("name"), 0) + 1
                path = str(args.get("path", ""))
                if c.get("name") == "read" and "screens" in path and path.endswith(".png"):
                    reads, pending = reads + 1, False
                elif c.get("name") in ("edit", "write") and pending:
                    ignored, pending = ignored + 1, False
                if c.get("name") == "bash" and SHOT in str(args.get("command", "")):
                    shot_runs += 1
        elif m.get("role") == "toolResult":
            tool = m.get("toolName") or names.get(m.get("toolCallId"))
            if m.get("isError"):
                errors[tool] = errors.get(tool, 0) + 1
            if tool in ("bash", "wait"):  # a shot run's result comes as a bash result, or a wait result when run
                text = _text(m)  # in the background; RESULT: at a line start excludes reading shot.mjs itself
                if re.search(r"^RESULT: ", text, re.M) and "WARNING" in text:
                    shot_warn, pending = shot_warn + 1, True
    seen, distinct = frames(history)
    stats.update(tool_calls=calls, tool_errors=errors, shot_runs=shot_runs, screenshot_reads=reads,
                 shot_warnings=shot_warn, warning_then_edit=ignored, frames=seen, repeat_frames=seen - distinct)
    if stamps:
        stats.update(started=min(stamps), ended=max(stamps), started_utc=utc(min(stamps)), ended_utc=utc(max(stamps)))
    return stats


def draft_tokens(lines):
    """(accepted, drafted) summed over the server-log lines (texts) that print draft statistics; None when none do."""
    found = [DRAFT.search(line) for line in lines]
    found = [m for m in found if m]
    if not found:
        return None
    return sum(int(m.group(1)) for m in found), sum(int(m.group(2)) for m in found)


def _verdicts(gate):
    """The gate's result per check: {id: {level, ok, detail}} and the verdict (None when the gate did not run)."""
    if not gate or not gate.get("checks"):
        return None, {}
    return gate.get("ok"), {c["id"]: {"level": c["level"], "ok": c["ok"], "detail": c["detail"]}
                            for c in gate["checks"]}


def collect(store, run_id):
    """Everything known about trial run `run_id`: `session_stats`, `proxy` (requests and their first/last UTC time),
    `server` (the server run's draft tokens and RAM, VRAM at its first telemetry tick), `hwinfo` (the rows covering the
    trial) and the `gate` (verdict, and level, ok and detail per check). Parts that did not happen are left out."""
    run = store.run(run_id)
    folder = config.trial_dir(run_id)
    result = run.get("result") or {}
    out = session_stats(folder, folder / "workspace" / "screens" / "history")
    log = proxy.read_log(folder / proxy.FILE) if (folder / proxy.FILE).exists() else []
    if log:
        stamps = [unix(r.get("utc")) for r in log]
        stamps = [s for s in stamps if s is not None]
        out["proxy"] = {"requests": len(log), "first_utc": utc(min(stamps)) if stamps else None,
                        "last_utc": utc(max(stamps)) if stamps else None}
    server = result.get("server_run")
    if server:
        info = {}
        tokens = draft_tokens(line["text"] for line in store.lines(server, grep="accepted"))
        if tokens:
            info["draft_accepted"], info["draft_drafted"] = tokens
        first = store.first_telemetry(server)
        if first:
            info.update(ram_pct_at_start=first.get("ram_pct"), ram_used_mib_at_start=first.get("ram_used_mib"),
                        vram_used_mib_at_start=first.get("gpu_used_mib"), vram_total_mib=first.get("gpu_total_mib"))
        if info:
            out["server"] = info
    if run.get("started_at"):
        path = hwinfo.newest(hwinfo.configured(store))
        span = hwinfo.span(run, path) if path else None
        if span:
            out["hwinfo"] = {**span, "first_utc": utc(span["first_t"]), "last_utc": utc(span["last_t"])}
    ok, checks = _verdicts(result.get("gate"))
    if checks:
        out["gate"] = {"ok": ok, "checks": checks}
    return out



def _num(value, spec):
    """A reading for the summary: formatted when it is a number, as stored otherwise."""
    return format(value, spec) if isinstance(value, (int, float)) else str(value)

def render(stats):
    """The stats as text lines, for the CLI and the page; 'no session' for an empty result."""
    if not stats:
        return ["no session log with a turn"]
    lines = [f"turns {stats.get('turns', 0)}, aborts {stats.get('aborts', 0)}, loop-guard hits "
             f"{stats.get('loop_guard', 0)}, longest reasoning turn {stats.get('longest_reasoning', 0)} characters, "
             f"output tokens {stats.get('output_tokens', 0)}"]
    errors = stats.get("tool_errors") or {}
    lines.append("tool errors: " + (", ".join(f"{k} {v}" for k, v in sorted(errors.items())) or "none"))
    lines.append(f"screenshots: {stats.get('shot_runs', 0)} shot runs, {stats.get('screenshot_reads', 0)} read, "
                 f"{stats.get('shot_warnings', 0)} runs with a warning ({stats.get('warning_then_edit', 0)} answered "
                 f"by an edit first), {stats.get('repeat_frames', 0)} repeat frames of {stats.get('frames', 0)}")
    if "started_utc" in stats:
        lines.append(f"session {stats['started_utc']} to {stats['ended_utc']} (UTC)")
    if p := stats.get("proxy"):
        lines.append(f"proxy: {p['requests']} requests, {p['first_utc']} to {p['last_utc']}")
    if s := stats.get("server"):
        if "draft_drafted" in s:
            lines.append(f"drafting: {s['draft_accepted']} accepted of {s['draft_drafted']} drafted tokens")
        if "ram_pct_at_start" in s:
            lines.append(f"at start: RAM {_num(s['ram_pct_at_start'], '.1f')} % "
                         f"({_num(s['ram_used_mib_at_start'], ',.0f')} MiB), VRAM "
                         f"{_num(s['vram_used_mib_at_start'], ',.0f')} of {_num(s['vram_total_mib'], ',.0f')} MiB")
    if h := stats.get("hwinfo"):
        lines.append(f"HWiNFO {h['path']}: rows {h['first_row']} to {h['last_row']} "
                     f"({h['first_utc']} to {h['last_utc']})")
    if g := stats.get("gate"):
        lines.append("gate: " + ("passes" if g["ok"] else "fails") + "; " + ", ".join(
            f"{cid} {'ok' if c['ok'] else 'FAIL'} ({c['level']})" for cid, c in g["checks"].items()))
    return lines
