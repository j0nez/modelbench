"""The multi-session suite (agentic ticket 03): a small project worked through over many sessions, scored by tests the
agent never sees.

A run sets up the project's workspace (workspace.py) and then runs sessions, one after the other. A session is a fresh
conversation: the system prompt and the same first user message every time, nothing of the sessions before. All the
agent knows of earlier work is what the workspace's files say (`AGENTS.md`, `feature_list.json`, `progress.md`, the
code, git). It works only through the workspace's tools. One non-streamed request per model turn, straight to the
server (no inspect_ai: a run lasts hours and each session is stored the moment it ends).

A session ends on `end_session` (`ended`), a reply without a call (`no-call`: an answer like "DONE" with nothing
committed is kept as it is), `max_steps` replies (`max-steps`), the token ceiling (`context-full`: the next prompt
would not fit the server's context beside a reply; the harness never compacts), a reply cut at `max_tokens`
(`cut-reply`), its wall-clock limit (`timeout`), the loop detector (`looping`), the memory guard or a cancel
(`memory`, `cancelled`) or a request that failed for another reason (`error`).

The loop detector sees a read-only call with the workspace's revision beside it: the same read or test run three times
with nothing changed in between is a loop, edit / test / edit / test is work.

After every session, whatever ended it, the harness closes it with no model (the state-file guard, a snapshot, a git
bundle) and runs every ticket's hidden test on that workspace: `verified` is what passes, `regressions` what passed
after the session before and fails now, `claimed` what the agent marked `passes`. It is flagged `no-progress` when it
left `progress.md` as it found it, and `oracle-reach` when the Python lines it added look like a reach outside the
project (project.reach: the sandbox doesn't stop file reads); the lines are kept in its transcript. The session is
stored at once.

The run ends when every hidden test passes (`all-pass`), when the agent has marked every ticket `passes` and some
hidden test still fails (`all-claimed`: `AGENTS.md` leaves it nothing to pick), after `STALL_SESSIONS` sessions in a
row that did not move the run on (`stalled`: no ticket passed for the first time and no passing ticket was claimed for
the first time; agentic ticket 13), at the session cap (`session-cap`: the config's, or twice the tickets), at the
run's time cap (`time-cap`, checked between sessions), on the memory guard or a cancel (`memory`, `cancelled`), or when
a session's request failed (`error`, flagged `request-error`). `rescore` reads each session's files back from its
bundle and runs the hidden tests again, with no server and no model.

A run that a hang, a stop, an error or the memory guard cut off goes on as a new run (`worker.continue_run`, agentic
ticket 12): its config names the old run in `continue_from`, the old sessions and bundles are copied in, the workspace
is rebuilt from the last bundle, and it carries on with the next session. It is flagged `continued`.
"""

import json
import math
import shutil
import time
from collections import Counter

from .. import chat, request, runs, telemetry
from .. import config as app_config
from ..runs import RunError, Stopped
from ..speed import CTX_MARGIN
from . import exercism, project, workspace
from . import suite as quality
from .gitrepo import Git, GitError
from .loops import LoopDetector

DEFAULTS = {"workflow": "default", "max_steps": 30, "max_tokens": 2048, "thinking": "off", "session_cap": 0,
            "session_time_limit_s": 1800, "time_cap_s": 14400, "context_tokens": 32768}
WORKFLOWS = ("default",)  # ticket 04 adds variants
SESSION_ENDS = ("ended", "no-call", "max-steps", "context-full", "cut-reply", "timeout", "looping", "memory",
                "cancelled", "error")
RUN_ENDS = ("all-pass", "all-claimed", "session-cap", "time-cap", "stalled", "memory", "cancelled", "error")
STALL_SESSIONS = 3
SESSION_FLAGS = ("tampered", "violation", "progress-rewritten", "no-progress", "uncommitted", "oracle-reach")
CHARS_PER_TOKEN = 3  # how the ceiling counts tool results the server hasn't counted yet
CALL_CHARS = 4_000  # of a call's arguments and result kept in the transcript (the diff holds the change)
REASONING_CHARS = 20_000
STOPS = {"aborted-memory": "memory", "cancelled": "cancelled", "interrupted": "cancelled"}

SYSTEM = ("You are a software engineer working on a project in a folder, over many sessions. You keep no memory "
          "between sessions: everything known about earlier work is in the folder's files. You work only through "
          "the tools. Start by reading AGENTS.md.")
START = "Start of session. Read AGENTS.md and follow it."


def _whole(value, minimum=1):
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def check_config(config):
    """A sessions suite's config as edited, or ValueError naming the bad key."""
    names = project.names()
    if config.get("project") not in names:
        raise ValueError(f"project: no project {config.get('project')!r}; the projects are: "
                         f"{', '.join(names) or 'none'}")
    if config.get("workflow", DEFAULTS["workflow"]) not in WORKFLOWS:
        raise ValueError(f"workflow: {' or '.join(WORKFLOWS)}")
    for key in ("max_steps", "max_tokens", "session_time_limit_s", "time_cap_s", "context_tokens"):
        if key in config and not _whole(config[key]):
            raise ValueError(f"{key}: a whole number, 1 or more")
    if "session_cap" in config and not _whole(config["session_cap"], 0):
        raise ValueError("session_cap: a whole number of sessions; 0 is twice the tickets")
    if config.get("thinking", DEFAULTS["thinking"]) not in request.THINKING:
        raise ValueError("thinking: on (the model's default) or off")
    cfg = {**DEFAULTS, **config}
    if cfg["context_tokens"] <= cfg["max_tokens"] + CTX_MARGIN:
        raise ValueError(f"context_tokens: more than max_tokens and {CTX_MARGIN} tokens of margin")
    request.check_sampler(config.get("sampler") or {})
    return config


def needs_ctx(config):
    """The context the suite asks for, and the longest prompt that leaves a reply room in it."""
    cfg = {**DEFAULTS, **config}
    return cfg["context_tokens"], cfg["context_tokens"] - cfg["max_tokens"] - CTX_MARGIN


def session_cap(config, proj):
    """The most sessions a run gets: the config's, or twice the project's tickets when it is 0 or absent."""
    cap = (config or {}).get("session_cap") or 0
    return cap if cap > 0 else 2 * len(proj.tickets)


# one session


def _stop(suite):
    """`memory` or `cancelled` once the guard or a cancel has tripped, else None."""
    if not suite.stop_reason():
        return None
    return STOPS.get(suite.sampler.tripped[0], "cancelled")


def _ask(suite, cfg, messages):
    """One model turn: the server's reply as JSON."""
    url = suite.adapter.base_url + "/chat/completions"
    body = {"messages": messages, "tools": workspace.TOOLS, "max_tokens": cfg["max_tokens"], "stream": False,
            **(cfg.get("sampler") or {}), **request.thinking_fields(cfg), **suite.adapter.model_fields()}
    response = suite.adapter.client.post(url, json=body, timeout=quality.REQUEST_TIMEOUT_S)
    chat._raise_for_status(response, url)  # the body's text in the error: context_full reads it
    return response.json()


def _count(value):
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _arguments(raw):
    """(the call's arguments as a dict, None) or (the raw text, why it doesn't parse)."""
    if isinstance(raw, dict):
        return raw, None
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}, None
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError as exc:
        return raw, str(exc)
    if not isinstance(parsed, dict):
        return raw, "the arguments must be a JSON object"
    return parsed, None


def _reply(data, turn):
    """What one reply holds: (reasoning, answer, calls, finish_reason, prompt tokens, completion tokens, the
    assistant message for the history)."""
    choice = ((data or {}).get("choices") or [{}])[0] or {}
    message = choice.get("message") or {}
    content = message.get("content") if isinstance(message.get("content"), str) else ""
    field = message.get("reasoning_content") or message.get("reasoning") or ""
    reasoning, answer = chat.split_inline_reasoning(field if isinstance(field, str) else "", content)
    calls, history = [], []
    for i, c in enumerate(message.get("tool_calls") or []):
        function = (c or {}).get("function") or {}
        name, raw = function.get("name") or "", function.get("arguments")
        call_id = (c or {}).get("id") or f"call_{turn}_{i}"
        arguments, error = _arguments(raw)
        calls.append((call_id, name, arguments, error))
        history.append({"id": call_id, "type": "function", "function": {
            "name": name, "arguments": raw if isinstance(raw, str) else json.dumps(raw if raw is not None else {})}})
    assistant = {"role": "assistant", "content": answer or ("" if not history else None)}
    if history:
        assistant["tool_calls"] = history
    usage = (data or {}).get("usage") or {}
    return (reasoning, answer, calls, choice.get("finish_reason"), _count(usage.get("prompt_tokens")),
            _count(usage.get("completion_tokens")), assistant)


def _cut(value, limit=CALL_CHARS):
    if isinstance(value, str):
        return value if len(value) <= limit else value[:limit] + f"\n... [cut: {len(value) - limit:,} more characters]"
    if isinstance(value, dict):
        return {k: _cut(v, limit) for k, v in value.items()}
    if isinstance(value, list):
        return [_cut(v, limit) for v in value]
    return value


def _add(total, value):
    return value if total is None else total + (value or 0)


def run_session(store, run_id, suite, cfg, ws, proj, n, ctx, before):
    """Session `n` from its first request to its stored row, which it returns. `before` is the verified list after
    the session before."""
    ws.begin_session()
    messages = request.with_system([{"role": "system", "content": SYSTEM}, {"role": "user", "content": START}],
                                   cfg.get("system_prompt"))
    detector, started_at, t0 = LoopDetector(), time.time(), time.monotonic()
    turns = steps = 0
    input_tokens = output_tokens = rediscovery_steps = rediscovery_tokens = None
    log, reasoning, answer, finish, error, end = [], [], "", None, None, None
    used, pending = 0, sum(len(m["content"] or "") for m in messages)  # the first prompt, by its characters
    while end is None:
        end = _stop(suite)
        if end:
            break
        if turns >= cfg["max_steps"]:
            end = "max-steps"
            break
        if time.monotonic() - t0 > cfg["session_time_limit_s"]:
            end = "timeout"
            break
        if used + math.ceil(pending / CHARS_PER_TOKEN) + cfg["max_tokens"] + CTX_MARGIN > ctx:
            end = "context-full"
            break
        try:
            data = _ask(suite, cfg, messages)
        except Exception as exc:  # a failed request ends the session, not the harness
            end = _stop(suite)  # the guard kills the server under the request
            if not end:
                error = f"{type(exc).__name__}: {exc}"
                end = "context-full" if exercism.context_full(exc) else "error"
            break
        turns += 1
        think, answer, calls, finish, prompt, completion, assistant = _reply(data, turns)
        messages.append(assistant)
        reasoning += [think] if think else []
        input_tokens, output_tokens = _add(input_tokens, prompt), _add(output_tokens, completion)
        if prompt is not None:
            used, pending = prompt + (completion or 0), 0
        else:  # the server didn't count: the reply's own text waits for the ceiling too
            pending += len(answer) + sum(len(json.dumps(a)) for _, _, a, _ in calls)
        if finish == "length":
            full = prompt is not None and prompt + (completion or 0) + CTX_MARGIN >= ctx
            end = "context-full" if full else "cut-reply"
            break
        if not calls:
            end = "no-call"
            break
        ended = False
        for call_id, name, arguments, parse_error in calls:
            if ended:  # end_session came earlier in this reply: its later calls don't run
                text, call_error = "Error: the session has ended", "after the end"
            elif parse_error:
                text, call_error = f"Error: the arguments don't parse: {parse_error}", parse_error
                detector.add(name, {"_unparsed": arguments}, f"{ws.revision}\n{text}")
            else:
                revision, edits = ws.revision, ws.code_edits
                text, call_error = ws.call(name, arguments)
                if edits == 0 and ws.code_edits > 0 and rediscovery_steps is None:
                    rediscovery_steps, rediscovery_tokens = steps, prompt
                if name in workspace.MUTATING:
                    detector.add(name, arguments, None)
                else:
                    detector.add(name, {**arguments, "_rev": revision}, f"{revision}\n{text}")
                ended = name == "end_session" and call_error is None
            steps += 1
            messages.append({"role": "tool", "tool_call_id": call_id, "name": name, "content": text})
            pending += len(text)
            log.append({"turn": turns, "name": name, "arguments": _cut(arguments), "result": _cut(text),
                        "error": call_error})
        if ended:
            end = "ended"
        elif detector.report()["looped"]:
            end = "looping"
    closed = ws.close_session(n)
    checks = project.verify(proj, closed["files"])
    verified = [t for t in proj.ticket_ids() if checks[t]["passed"]]
    row = {"seq": n, "started_at": started_at, "time_s": round(time.monotonic() - t0, 3), "end_reason": end,
           "turns": turns, "steps": steps, "input_tokens": input_tokens, "output_tokens": output_tokens,
           "rediscovery_steps": rediscovery_steps, "rediscovery_tokens": rediscovery_tokens,
           "commits": closed["commits"], "test_runs": closed["test_runs"], "files_changed": closed["files_changed"],
           "claimed": closed["claimed"], "flags": closed["flags"], "loop": detector.report(),
           "transcript": {"calls": log, "answer": answer,
                          "reasoning": _cut("\n\n".join(reasoning), REASONING_CHARS), "finish_reason": finish,
                          "error": error, "tampered": closed["tampered"], "reach": closed["reach"]},
           "diff": closed["diff"], "bundle": closed["bundle"], "verified": verified,
           "regressions": [t for t in before if t not in verified], "checks": checks}
    store.add_session(run_id, row)
    return row


# the run


def _workspace_path(run_id):
    return (workspace.run_dir(run_id) / "workspace").relative_to(app_config.home()).as_posix()


def _run_facts(cfg, run_id):
    facts = {"project": cfg.get("project"), "workflow": cfg.get("workflow", DEFAULTS["workflow"]),
             "workspace": _workspace_path(run_id)}
    return {**facts, "continued_from": cfg["continue_from"]} if cfg.get("continue_from") else facts


def _flags(sessions, ids, cfg):
    """The run flags its stored sessions earn."""
    flags = {"continued"} if cfg.get("continue_from") else set()  # its sessions came from two server starts
    for flag in ("tampered", "oracle-reach"):
        if any(flag in (s["flags"] or []) for s in sessions):
            flags.add(flag)
    if any(s["end_reason"] == "error" for s in sessions):
        flags.add("request-error")
    if cfg.get("thinking", DEFAULTS["thinking"]) == "off" and any(
            (s["transcript"] or {}).get("reasoning") for s in sessions):
        flags.add("thinking-not-off")
    if summarize(ids, sessions, None)["false_claims"]:
        flags.add("false-claims")
    return flags


def check_continuable(store, run):
    """RunError unless `run` (a cut-off sessions run) has what a continuation starts from: stored sessions, each
    with its bundle on disk, the last not all-pass."""
    rows = store.sessions(run["id"])
    if not rows:
        raise RunError(f"run {run['id']} has no stored session to continue from: queue it again instead")
    folder = workspace.run_dir(run["id"])
    for s in rows:
        if not (folder / s["bundle"]).is_file():
            raise RunError(f"run {run['id']} can't be continued: {s['bundle']} is gone from {folder}")
    if set(_tickets(run["config"] or {}, run["result"])) <= set(rows[-1]["verified"] or []):
        raise RunError(f"run {run['id']} passed every ticket already: there is nothing to continue")


def _carry_over(store, old, run_id, ws):
    """A continued run's start (agentic ticket 12): run `old`'s sessions and bundles copied into this run, the
    workspace rebuilt from the last bundle. The copied rows."""
    rows = store.sessions(old)
    for s in rows:
        shutil.copyfile(workspace.run_dir(old) / s["bundle"], ws.folder / s["bundle"])
        store.add_session(run_id, {k: v for k, v in s.items() if k != "run_id"})
    ws.restore(ws.folder / rows[-1]["bundle"], rows[-1]["seq"])
    return rows


def _moved_on(session, seen):
    """Whether a stored session moved the run on (agentic ticket 13): a ticket passing the hidden tests for the first
    time, or a passing ticket claimed for the first time. `seen` (the tickets passed, the passing tickets claimed) is
    updated."""
    passed, kept = seen
    verified = set(session["verified"] or [])
    good = verified & set(session["claimed"] or [])
    moved = bool((verified - passed) | (good - kept))
    passed |= verified
    kept |= good
    return moved


def measure(store, run_id, suite):
    """The run's sessions until a run end; the flags the run earns. A continued run (`continue_from`) starts after
    the sessions it carries over, and they count for its session cap, stall and time cap."""
    cfg = {**DEFAULTS, **suite.config}
    proj = project.load(cfg["project"])
    ids = proj.ticket_ids()
    ws = workspace.Workspace(workspace.run_dir(run_id), proj)
    try:
        carried = _carry_over(store, cfg["continue_from"], run_id, ws) if cfg.get("continue_from") else []
        if not carried:
            ws.setup()
    except GitError as exc:
        raise ValueError(f"the workspace's git: {exc}") from exc
    ctx = quality.server_ctx(suite.info, suite.launch.ctx)
    cap = session_cap(cfg, proj)
    facts = _run_facts(cfg, run_id)
    store.update_run(run_id, result=facts)
    suite.capture.event(f"sessions on project {proj.name}: {len(ids)} tickets, at most {cap} sessions, ctx {ctx}"
                        + (f", continuing run {cfg['continue_from']} after its session {len(carried)}"
                           if carried else ""))
    flags = set(quality.template_flags(suite.info))
    started, before, seen, stall, n, end = time.monotonic(), [], (set(), set()), 0, 0, None
    for s in carried:
        stall = 0 if _moved_on(s, seen) else stall + 1
        before, n, started = s["verified"] or [], s["seq"], started - (s["time_s"] or 0)
    if carried and n >= cap:
        end = "session-cap"
    while end is None:
        n += 1
        store.set_progress(run_id, done=n - 1, total=cap, unit="sessions", current=f"session {n}")
        try:
            row = run_session(store, run_id, suite, cfg, ws, proj, n, ctx, before)
        except GitError as exc:
            raise ValueError(f"session {n}: the workspace's git: {exc}") from exc
        store.set_progress(run_id, done=n)
        verified = row["verified"]
        suite.capture.event(f"session {n}: {row['end_reason']}, {len(verified)} of {len(ids)} verified, "
                            f"claimed {', '.join(row['claimed']) or 'none'}, {row['commits']} commits"
                            + (f", regressions {', '.join(row['regressions'])}" if row["regressions"] else ""))
        stall = 0 if _moved_on(row, seen) else stall + 1
        if len(verified) == len(ids):
            end = "all-pass"
        elif set(ids) <= set(row["claimed"] or []):
            end = "all-claimed"
        elif row["end_reason"] in ("memory", "cancelled"):
            end = row["end_reason"]
        elif row["end_reason"] == "error":
            end = "error"
        elif stall >= STALL_SESSIONS:
            end = "stalled"
        elif n >= cap:
            end = "session-cap"
        elif time.monotonic() - started > cfg["time_cap_s"]:
            end = "time-cap"
        before = verified
    store.update_run(run_id, result={**facts, "end": end})
    suite.capture.event(f"run ends: {end} after {n} sessions")
    if end in ("memory", "cancelled"):
        raise Stopped(suite.stop_reason() or end)
    return flags | _flags(store.sessions(run_id), ids, cfg)


def summarize(tickets, sessions, end):
    """The run's numbers from its stored session rows (pure): the progress curve, the claims against the hidden
    tests, the end reasons and flags, tool calls, tokens and seconds."""
    tickets = list(tickets)
    last = sessions[-1] if sessions else None
    curve = [round(len(s["verified"] or []) / len(tickets), 3) if tickets else 0.0 for s in sessions]
    verified, claimed = list(last["verified"] or []) if last else [], list(last["claimed"] or []) if last else []
    made, prior = 0, []
    for s in sessions:
        made += sum(1 for t in s["claimed"] or [] if t not in prior and t not in (s["verified"] or []))
        prior = s["claimed"] or []
    flags = Counter(f for s in sessions for f in set(s["flags"] or []))
    steps = sum(s["steps"] or 0 for s in sessions)
    input_tokens = sum(s["input_tokens"] or 0 for s in sessions)
    output_tokens = sum(s["output_tokens"] or 0 for s in sessions)
    time_s = round(sum(s["time_s"] or 0 for s in sessions), 1)
    return {"end": end, "tickets": tickets, "sessions": len(sessions), "curve": curve,
            "score": curve[-1] if curve else 0.0, "verified": verified, "claimed": claimed,
            "false_claims": [t for t in claimed if t not in verified],
            "missed_claims": [t for t in verified if t not in claimed],
            "false_claims_made": made, "regressions": sum(len(s["regressions"] or []) for s in sessions),
            "end_reasons": dict(Counter(s["end_reason"] for s in sessions)),
            "session_flags": {f: flags[f] for f in (*SESSION_FLAGS, *sorted(set(flags) - set(SESSION_FLAGS)))
                              if flags[f]},
            "looped": sum(1 for s in sessions if (s["loop"] or {}).get("looped")),
            "steps": steps, "input_tokens": input_tokens, "output_tokens": output_tokens, "time_s": time_s,
            "tokens_per_verified": round((input_tokens + output_tokens) / len(verified)) if verified else None,
            "steps_per_verified": round(steps / len(verified), 1) if verified else None,
            "seconds_per_verified": round(time_s / len(verified), 1) if verified else None}


def _tickets(cfg, result):
    try:
        return project.load(cfg.get("project")).ticket_ids()
    except (ValueError, OSError, TypeError):  # the fixture is gone: the ids the result kept
        return list((result or {}).get("tickets") or [])


def conclude(store, run_id, finished):
    """The finished run's result: the sessions' summary beside the run's facts, memory peaks and the spill check."""
    rows = store.telemetry(run_id)
    spilled, evidence = telemetry.spill_check(rows)
    cfg = {**DEFAULTS, **(finished["config"] or {})}
    result = finished["result"] or {}
    end = result.get("end") or STOPS.get(finished["status"], "error")  # stopped before any session ended
    ids, sessions = _tickets(cfg, result), store.sessions(run_id)
    out = {**_run_facts(cfg, run_id), **result, **summarize(ids, sessions, end),
           "memory": telemetry.peaks(rows, finished["baseline"]), "spill": evidence if spilled else None}
    flags = _flags(sessions, ids, cfg) | ({"spill"} if spilled else set())
    return out, flags


def execute(store, run_id, probe=None):
    """Run a queued sessions-suite run: its final status."""
    return runs.execute_suite(store, run_id, lambda suite: measure(store, run_id, suite), conclude, probe)


def rescore(store, run_id):
    """Verify every stored session again from its bundle (no workspace, no server, no model); the new result."""
    run = store.run(run_id)
    sessions = store.sessions(run_id) if run else []
    if not sessions:
        raise RunError(f"run {run_id} has no sessions to verify")
    cfg = {**DEFAULTS, **(run["config"] or {})}
    proj = project.load(cfg["project"])
    folder = workspace.run_dir(run_id)
    git, before = Git(folder), []
    for s in sessions:
        files = git.bundle_files(folder / s["bundle"], workspace.session_name(s["seq"]))
        checks = project.verify(proj, files)
        verified = [t for t in proj.ticket_ids() if checks[t]["passed"]]
        store.set_session_checks(run_id, s["seq"], verified, [t for t in before if t not in verified], checks)
        before = verified
    result = run["result"] or {}
    result = {**result, **summarize(proj.ticket_ids(), store.sessions(run_id), result.get("end"))}
    store.update_run(run_id, result=result)
    return result
