"""The multi-session suite (agentic tickets 03 and 04): a small project worked through over many sessions, scored by
tests the agent never sees, under a workflow the suite's config sets (workflow.py).

A run sets up the project's workspace (workspace.py) and then runs sessions, one after the other. With `reset:
each-session` a session is a fresh conversation: the system prompt and the same first user message every time,
nothing of the sessions before; all the agent knows of earlier work is what the workspace's files say. With `reset:
never` the whole run is one conversation: a session ends as before and the next one goes on in the same messages
after a user message that opens it; once the prompt would pass workflow.CLEAR_AT of the context, every tool result
but the newest few is replaced by a one-line marker (the agent's own messages stay), the harness's only compaction.
With `plan: model` the first session is a planning session: its own first message, and the list it writes is checked
and taken as the plan (a refused list is put back to `[]` and the next session plans again). The agent works only
through the workspace's tools. One non-streamed request per model turn, straight to the server (no inspect_ai: a run
lasts hours and each session is stored the moment it ends).

A session ends on `end_session` (`ended`), a reply without a call (`no-call`: an answer like "DONE" with nothing
committed is kept as it is), `max_steps` replies (`max-steps`), the token ceiling (`context-full`: the next prompt
would not fit the server's context beside a reply; the harness compacts only under `reset: never`), a reply cut at
`max_tokens` (`cut-reply`), its wall-clock limit (`timeout`), the loop detector (`looping`), the memory guard or a
cancel (`memory`, `cancelled`) or a request that failed for another reason (`error`). With `fault: cut` session
`fault_session` ends as `context-full` after `fault_step` tool calls. With a `context_guard`, the first reply whose
prompt (the server's count) passes that share of the context gets one user message after its tool results telling
the agent to wrap up (the session is flagged `guarded`, the tool calls before it are kept).

The loop detector sees a read-only call with the workspace's revision beside it: the same read or test run three times
with nothing changed in between is a loop, edit / test / edit / test is work.

After every session, whatever ended it: with `handoff: schema` the harness asks once (no tools) for a JSON object of
fixed slots; the workspace settles what the agent left (the state-file guard, the flags, a snapshot); every ticket's
hidden test runs on it: `verified` is what passes, `regressions` what passed after the session before and fails now,
`claimed` what the agent marked `passes`. Then the harness writes its own part: a valid schema handoff as a progress
entry, with `handoff: harness` an entry from the session's record, with `lessons: verified` the agent's proposed lesson
when its claim passed. It is flagged `no-progress` when it left `progress.md` as it found it (and was asked to write
there), `oracle-reach` when the Python lines it added look like a reach outside the project (project.reach), and
`duplicate` when it defined a function or class again that the code already had (project.duplicates). The session is
stored at once, what the harness did in its `harness` column.

The run ends when every hidden test passes (`all-pass`), when the agent has marked every entry of the plan `passes`
and some hidden test still fails (`all-claimed`: `AGENTS.md` leaves it nothing to pick; with `plan: model` this is the
early victory), after `STALL_SESSIONS` sessions in a row that did not move the run on (`stalled`: no ticket passed for
the first time, no passing ticket was claimed for the first time and no plan was taken; agentic ticket 13), at the
session cap (`session-cap`: the config's, or twice the tickets), at the run's time cap (`time-cap`, checked between
sessions), when the one conversation of `reset: never` has no room left (`context-full`), on the memory guard or a
cancel (`memory`, `cancelled`), or when a session's request failed (`error`, flagged `request-error`). `rescore` reads
each session's files back from its bundle and runs the hidden tests again, with no server and no model.

The headline is the share of all hidden tests passing (`test_curve`, `test_score`; project.test_totals counts them on
the reference), for every workflow: a model-made plan has no per-ticket mapping. The per-ticket curve, claims and
false claims stay for `plan: fixed`.

A run that a hang, a stop, an error or the memory guard cut off goes on as a new run (`worker.continue_run`, agentic
ticket 12): its config names the old run in `continue_from`, the old sessions and bundles are copied in, the workspace
is rebuilt from the last bundle, and it carries on with the next session (with `reset: never`, in a new
conversation). It is flagged `continued`.
"""

import json
import math
import shutil
import time
from collections import Counter

from .. import chat, manifest, request, runs, telemetry
from .. import config as app_config
from ..runs import RunError, Stopped
from ..speed import CTX_MARGIN
from . import exercism, project, workflow, workspace
from . import suite as quality
from .gitrepo import Git, GitError
from .loops import LoopDetector

DEFAULTS = {"max_steps": 30, "max_tokens": 2048, "thinking": "off", "session_cap": 0, "session_time_limit_s": 1800,
            "time_cap_s": 14400, "context_tokens": 32768, **workflow.DEFAULTS}
WORKFLOWS = ("default",)  # the `workflow` key of a suite saved before agentic ticket 04; its settings replace it
SESSION_ENDS = ("ended", "no-call", "max-steps", "context-full", "cut-reply", "timeout", "looping", "memory",
                "cancelled", "error")
RUN_ENDS = ("all-pass", "all-claimed", "session-cap", "time-cap", "stalled", "context-full", "memory", "cancelled",
            "error")
STALL_SESSIONS = 3
SESSION_FLAGS = ("tampered", "violation", "progress-rewritten", "no-progress", "uncommitted", "oracle-reach",
                 "duplicate", "guarded", "fault", "bad-plan")
CHARS_PER_TOKEN = 3  # how the ceiling counts tool results the server hasn't counted yet
CALL_CHARS = 4_000  # of a call's arguments and result kept in the transcript (the diff holds the change)
REASONING_CHARS = 20_000
STOPS = {"aborted-memory": "memory", "cancelled": "cancelled", "interrupted": "cancelled"}
NO_HANDOFF = ("memory", "cancelled", "error")  # session ends after which no handoff is asked for

SYSTEM = workflow.SYSTEMS["default"]
START = workflow.START


def _whole(value, minimum=1):
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def check_config(config):
    """A sessions suite's config as edited, or ValueError naming the bad key."""
    names = project.names()
    if config.get("project") not in names:
        raise ValueError(f"project: no project {config.get('project')!r}; the projects are: "
                         f"{', '.join(names) or 'none'}")
    if config.get("workflow", "default") not in WORKFLOWS:
        raise ValueError(f"workflow: {' or '.join(WORKFLOWS)} (the settings reset, state, plan ... replace it)")
    for key in ("max_steps", "max_tokens", "session_time_limit_s", "time_cap_s", "context_tokens"):
        if key in config and not _whole(config[key]):
            raise ValueError(f"{key}: a whole number, 1 or more")
    if "session_cap" in config and not _whole(config["session_cap"], 0):
        raise ValueError("session_cap: a whole number of sessions; 0 is twice the tickets")
    if config.get("thinking", DEFAULTS["thinking"]) not in request.THINKING:
        raise ValueError("thinking: on (the model's default) or off")
    workflow.check(config)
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


class Talk:
    """A conversation and what the ceiling knows of its size: `used` is the server's count of the last prompt and
    reply, `pending` the characters added since."""

    def __init__(self):
        self.messages, self.used, self.pending = [], 0, 0

    def say(self, message):
        self.messages.append(message)
        self.pending += len(message.get("content") or "")

    def estimate(self):
        return self.used + math.ceil(self.pending / CHARS_PER_TOKEN)

    def counted(self, prompt, completion, uncounted):
        """A reply arrived: the server's count when it gave one, else `uncounted` characters more to estimate."""
        if prompt is not None:
            self.used, self.pending = prompt + (completion or 0), 0
        else:
            self.pending += uncounted

    def clear(self):
        """workflow.clear_results on the messages: how many results went."""
        cleared, gone = workflow.clear_results(self.messages)
        taken = min(self.pending, gone)
        self.pending -= taken
        self.used = max(0, self.used - math.ceil((gone - taken) / CHARS_PER_TOKEN))
        return cleared


def _stop(suite):
    """`memory` or `cancelled` once the guard or a cancel has tripped, else None."""
    if not suite.stop_reason():
        return None
    return STOPS.get(suite.sampler.tripped[0], "cancelled")


def _ask(suite, cfg, messages, tools):
    """One model turn: the server's reply as JSON. `tools` None: a request without any (the schema handoff)."""
    url = suite.adapter.base_url + "/chat/completions"
    body = {"messages": workflow.for_server(messages), **({"tools": tools} if tools else {}),
            "max_tokens": cfg["max_tokens"], "stream": False, **(cfg.get("sampler") or {}),
            **request.thinking_fields(cfg), **suite.adapter.model_fields()}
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


def _observe(text, limit):
    """A tool result as the model reads it under `observation_limit`."""
    if not limit or len(text) <= limit:
        return text
    return text[:limit] + f"\n... [cut by the harness at {limit:,} characters: {len(text) - limit:,} more]"


def _handoff(suite, cfg, flow, talk, end, ctx):
    """`handoff: schema`: ask once for the handoff, no tools. (the slots' texts or None, the record, prompt tokens,
    completion tokens)."""
    record = {"kind": "schema"}
    if end in NO_HANDOFF:
        return None, {**record, "status": "not asked", "reason": f"the session ended by {end}"}, None, None
    question = workflow.handoff_prompt(flow)
    if talk.estimate() + math.ceil(len(question) / CHARS_PER_TOKEN) + cfg["max_tokens"] + CTX_MARGIN > ctx:
        return None, {**record, "status": "not asked", "reason": "no room left in the context"}, None, None
    talk.say({"role": "user", "content": question})
    try:
        data = _ask(suite, cfg, talk.messages, None)
    except Exception as exc:  # recorded, not retried
        return None, {**record, "status": "missing", "reason": f"{type(exc).__name__}: {exc}"}, None, None
    _, answer, _, _, prompt, completion, assistant = _reply(data, 0)
    talk.messages.append(assistant)
    talk.counted(prompt, completion, len(answer))
    entry, why = workflow.parse_handoff(answer, flow)
    status = "valid" if entry else why.split(":")[0]
    return entry, {**record, "status": status, "reason": why, "answer": _cut(answer, workflow.ANSWER_CHARS),
                   "input_tokens": prompt, "output_tokens": completion}, prompt, completion


def _lesson(agent, handoff, verified):
    """`lessons: verified` (a fixed plan only: workflow.check): the line to append to lessons.md (or None) and its
    record. Kept only when a ticket the session marked `passes` passes its own hidden test."""
    proposed = workflow.proposed_lesson(handoff, agent["added"])
    claims = [i for i in agent["flipped"] if i in agent["claimed"]]
    passing = [i for i in claims if i in verified]
    record = {"proposed": proposed, "claim": passing[0] if passing else None, "added": False}
    if not claims:
        return None, {**record, "why": "no claim this session"}
    if not passing:
        return None, {**record, "why": "its claim fails the hidden tests"}
    if not proposed:
        return None, {**record, "why": "no lesson proposed"}
    return workflow.lesson_line(passing[0], proposed), {**record, "added": True, "why": "the claim passed"}


def run_session(store, run_id, suite, cfg, ws, proj, n, ctx, before, talk=None, fault=None):
    """Session `n` from its first request to its stored row, which it returns. `before` is the verified list after
    the session before; `talk` the run's one conversation under `reset: never` (None: a fresh one); `fault` the
    workflow's fault when it falls on this session."""
    flow = workflow.settings(cfg)
    planning = ws.planning
    fault_record = ws.begin_session(n, fault if fault in ("stale-state", "broken-env") else None)
    if talk is None or not talk.messages:
        talk = talk or Talk()
        for m in request.with_system([{"role": "system", "content": workflow.system_prompt(flow)},
                                      {"role": "user", "content": workflow.start_message(flow, n, planning)}],
                                     cfg.get("system_prompt")):
            talk.say(m)
    else:
        talk.say({"role": "user", "content": workflow.start_message(flow, n, planning)})
    detector, started_at, t0 = LoopDetector(), time.time(), time.monotonic()
    turns = steps = cleared = cuts = 0
    input_tokens = output_tokens = rediscovery_steps = rediscovery_tokens = guard_step = None
    log, reasoning, answer, finish, error, end = [], [], "", None, None, None
    guard = flow["context_guard"]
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
        if flow["reset"] == "never" and talk.estimate() + cfg["max_tokens"] > workflow.CLEAR_AT * ctx:
            cleared += talk.clear()
        if talk.estimate() + cfg["max_tokens"] + CTX_MARGIN > ctx:
            end = "context-full"
            break
        try:
            data = _ask(suite, cfg, talk.messages, ws.tools)
        except Exception as exc:  # a failed request ends the session, not the harness
            end = _stop(suite)  # the guard kills the server under the request
            if not end:
                error = f"{type(exc).__name__}: {exc}"
                end = "context-full" if exercism.context_full(exc) else "error"
            break
        turns += 1
        think, answer, calls, finish, prompt, completion, assistant = _reply(data, turns)
        talk.messages.append(assistant)  # its size: the server's count, or its text and calls when it gave none
        reasoning += [think] if think else []
        input_tokens, output_tokens = _add(input_tokens, prompt), _add(output_tokens, completion)
        talk.counted(prompt, completion, len(answer) + sum(len(json.dumps(a)) for _, _, a, _ in calls))
        if finish == "length":
            full = prompt is not None and prompt + (completion or 0) + CTX_MARGIN >= ctx
            end = "context-full" if full else "cut-reply"
            break
        if not calls:
            end = "no-call"
            break
        warn = guard != "off" and guard_step is None and prompt is not None and prompt >= guard * ctx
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
            seen = _observe(text, flow["observation_limit"])
            cuts += seen != text
            steps += 1
            talk.say({"role": "tool", "tool_call_id": call_id, "name": name, "content": seen})
            log.append({"turn": turns, "name": name, "arguments": _cut(arguments), "result": _cut(seen),
                        "error": call_error})
        if ended:
            end = "ended"
        elif detector.report()["looped"]:
            end = "looping"
        elif fault == "cut" and steps >= flow["fault_step"]:
            end = "context-full"
            fault_record = {"kind": "cut", "applied": True,
                            "what": f"ended after {steps} tool calls as if the context had filled"}
        elif warn:
            talk.say({"role": "user", "content": workflow.guard_message(flow)})
            guard_step = steps
    if fault == "cut" and fault_record is None:
        fault_record = {"kind": "cut", "applied": False,
                        "what": f"the session ended ({end}) before {flow['fault_step']} tool calls"}
    entry, handoff = None, {"kind": flow["handoff"]}
    if flow["handoff"] == "schema":
        entry, handoff, prompt, completion = _handoff(suite, cfg, flow, talk, end, ctx)
        input_tokens, output_tokens = _add(input_tokens, prompt), _add(output_tokens, completion)
    agent = ws.settle(n, expect_entry=workflow.writes_entry(flow))
    checks = project.verify(proj, agent["files"])
    verified = [t for t in proj.ticket_ids() if checks[t]["passed"]]
    writes = {workspace.PROGRESS: (workflow.handoff_entry(n, entry) if entry else "") + (
        workflow.harness_entry(n, end, agent["changed"], ws.last_tests,
                               [i for i in agent["flipped"] if i in agent["claimed"]], ws.messages)
        if flow["handoff"] == "harness" else "")}
    lesson = None
    if flow["lessons"] == "verified":
        writes[workspace.LESSONS], lesson = _lesson(agent, entry, verified)
    if flow["handoff"] == "harness":
        handoff["status"] = "written"
    closed = ws.seal(n, agent, writes)
    flags = closed["flags"] + (["guarded"] if guard_step is not None else []) + (
        ["fault"] if fault_record and fault_record["applied"] else [])
    harness = {"handoff": handoff, "guard_step": guard_step, "cleared": cleared, "observation_cuts": cuts,
               "fault": fault_record, "lesson": lesson, "plan": agent["plan"], "written": closed["written"],
               "added": _cut(agent["added"], workflow.ANSWER_CHARS) if agent["added"] else None}
    row = {"seq": n, "started_at": started_at, "time_s": round(time.monotonic() - t0, 3), "end_reason": end,
           "turns": turns, "steps": steps, "input_tokens": input_tokens, "output_tokens": output_tokens,
           "rediscovery_steps": rediscovery_steps, "rediscovery_tokens": rediscovery_tokens,
           "commits": closed["commits"], "test_runs": closed["test_runs"], "files_changed": closed["files_changed"],
           "claimed": closed["claimed"], "flags": flags, "loop": detector.report(),
           "transcript": {"calls": log, "answer": answer,
                          "reasoning": _cut("\n\n".join(reasoning), REASONING_CHARS), "finish_reason": finish,
                          "error": error, "tampered": closed["tampered"], "reach": closed["reach"],
                          "duplicates": closed["duplicates"]},
           "diff": closed["diff"], "bundle": closed["bundle"], "verified": verified,
           "regressions": [t for t in before if t not in verified], "checks": checks, "harness": harness}
    store.add_session(run_id, row)
    return row


# the run


def _workspace_path(run_id):
    return (workspace.run_dir(run_id) / "workspace").relative_to(app_config.home()).as_posix()


def _run_facts(cfg, run_id):
    flow = workflow.settings(cfg)
    facts = {"project": cfg.get("project"), "workflow": flow, "leaks": workflow.leaks(flow),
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
    if summarize(ids, sessions, None, flow=cfg)["false_claims"]:
        flags.add("false-claims")
    if workflow.leaks(workflow.settings(cfg)):
        flags.add("oracle-feedback")  # lessons: verified tells the agent which claims passed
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
    time, a passing ticket claimed for the first time, or a model-made plan taken. `seen` (the tickets passed, the
    passing tickets claimed) is updated."""
    passed, kept = seen
    verified = set(session["verified"] or [])
    good = verified & set(session["claimed"] or [])
    planned = ((session.get("harness") or {}).get("plan") or {}).get("status") == "accepted"
    moved = bool((verified - passed) | (good - kept)) or planned
    passed |= verified
    kept |= good
    return moved


def _all_claimed(ws, ids, claimed):
    """Whether every entry of the plan is marked `passes`: the project's tickets, or a model-made list once taken."""
    if ws.flow["plan"] == "fixed":
        return set(ids) <= set(claimed or [])
    entries = json.loads(ws.plan or "[]")
    return bool(entries) and {e["id"] for e in entries} <= set(claimed or [])


def measure(store, run_id, suite):
    """The run's sessions until a run end; the flags the run earns. A continued run (`continue_from`) starts after
    the sessions it carries over, and they count for its session cap, stall and time cap."""
    cfg = {**DEFAULTS, **suite.config}
    flow = workflow.settings(cfg)
    proj = project.load(cfg["project"])
    ids = proj.ticket_ids()
    ws = workspace.Workspace(workspace.run_dir(run_id), proj, flow)
    try:
        carried = _carry_over(store, cfg["continue_from"], run_id, ws) if cfg.get("continue_from") else []
        if not carried:
            ws.setup()
    except GitError as exc:
        raise ValueError(f"the workspace's git: {exc}") from exc
    ctx = quality.server_ctx(suite.info, suite.launch.ctx)
    cap = session_cap(cfg, proj)
    facts = {**_run_facts(cfg, run_id), "test_totals": project.test_totals(proj)}
    store.update_run(run_id, result=facts)
    suite.capture.event(f"sessions on project {proj.name}: {len(ids)} tickets, at most {cap} sessions, ctx {ctx}, "
                        f"workflow {workflow.describe(flow)}"
                        + (f", continuing run {cfg['continue_from']} after its session {len(carried)}"
                           if carried else ""))
    flags = set(quality.template_flags(suite.info))
    talk = Talk() if flow["reset"] == "never" else None
    started, before, seen, stall, n, end = time.monotonic(), [], (set(), set()), 0, 0, None
    for s in carried:
        stall = 0 if _moved_on(s, seen) else stall + 1
        before, n, started = s["verified"] or [], s["seq"], started - (s["time_s"] or 0)
    if carried and n >= cap:
        end = "session-cap"
    while end is None:
        n += 1
        store.set_progress(run_id, done=n - 1, total=cap, unit="sessions", current=f"session {n}")
        fault = flow["fault"] if flow["fault"] != "none" and n == flow["fault_session"] else None
        try:
            row = run_session(store, run_id, suite, cfg, ws, proj, n, ctx, before, talk, fault)
        except GitError as exc:
            raise ValueError(f"session {n}: the workspace's git: {exc}") from exc
        store.set_progress(run_id, done=n)
        verified = row["verified"]
        suite.capture.event(f"session {n}: {row['end_reason']}, {len(verified)} of {len(ids)} verified, "
                            f"claimed {', '.join(row['claimed']) or 'none'}, {row['commits']} commits"
                            + (f", regressions {', '.join(row['regressions'])}" if row["regressions"] else ""))
        stall = 0 if _moved_on(row, seen) else stall + 1
        fault_met = (row["harness"] or {}).get("fault") or {}
        cut = fault_met.get("kind") == "cut" and fault_met.get("applied")  # the harness's cut, not a real one
        if len(verified) == len(ids):
            end = "all-pass"
        elif _all_claimed(ws, ids, row["claimed"]):
            end = "all-claimed"
        elif row["end_reason"] in ("memory", "cancelled"):
            end = row["end_reason"]
        elif row["end_reason"] == "error":
            end = "error"
        elif talk is not None and row["end_reason"] == "context-full" and not cut:
            end = "context-full"  # the one conversation has no room left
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


def _harness(s):
    return s.get("harness") or {}


def _plan_numbers(sessions, curve):
    """`plan: model`: the list's size, the share of its features whose first claim came with a ticket passing for
    the first time (the feature maps to a real ticket), and whether every feature was marked while hidden tests
    still failed (an early victory)."""
    size, passed, first, mapped = 0, set(), {}, set()
    for i, s in enumerate(sessions):
        plan = _harness(s).get("plan") or {}
        if plan.get("status") == "accepted":
            size = plan["size"]
        new = set(s["verified"] or []) - passed
        passed |= set(s["verified"] or [])
        for f in s["claimed"] or []:
            if f not in first:
                first[f] = i
                if new:
                    mapped.add(f)
    early = any(size and len(set(s["claimed"] or [])) >= size and curve[i] < 1 for i, s in enumerate(sessions))
    return {"size": size, "claimed": len(first), "mapped": len(mapped),
            "mapped_share": round(len(mapped) / size, 3) if size else None, "early_victory": early}


def _fault_numbers(sessions, test_curve):
    """The fault's record, whether the session that met it said so in its progress entry, and the share of hidden
    tests passing two sessions after it."""
    for s in sessions:
        fault = _harness(s).get("fault")
        if not fault:
            continue
        meets = workflow.facing(fault["kind"], s["seq"])
        facing = next((x for x in sessions if x["seq"] == meets), None)
        later = next((test_curve[j] for j, x in enumerate(sessions) if x["seq"] == s["seq"] + 2), None)
        return {**fault, "session": s["seq"], "facing": meets,
                "noticed": workflow.noticed(fault["kind"], _harness(facing).get("added")) if facing else None,
                "tests_two_later": later}
    return None


def summarize(tickets, sessions, end, totals=None, flow=None):
    """The run's numbers from its stored session rows (pure): the share of all hidden tests passing after each
    session (`test_curve`; with no `totals`, the per-ticket curve), the per-ticket curve, the claims against the hidden
    tests (fixed plan only), the end reasons and flags, tool calls, tokens and seconds, and what the workflow did."""
    tickets, flow = list(tickets), workflow.settings(flow or {})
    fixed = flow["plan"] == "fixed"
    last = sessions[-1] if sessions else None
    curve = [round(len(s["verified"] or []) / len(tickets), 3) if tickets else 0.0 for s in sessions]
    test_curve = [project.tests_passing(s.get("checks"), totals) for s in sessions] if totals else list(curve)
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
    handoffs = Counter(_harness(s).get("handoff", {}).get("status") for s in sessions
                       if _harness(s).get("handoff", {}).get("status"))
    return {"end": end, "tickets": tickets, "sessions": len(sessions), "curve": curve,
            "score": curve[-1] if curve else 0.0, "test_curve": test_curve,
            "test_score": test_curve[-1] if test_curve else 0.0, "verified": verified, "claimed": claimed,
            "false_claims": [t for t in claimed if t not in verified] if fixed else None,
            "missed_claims": [t for t in verified if t not in claimed] if fixed else None,
            "false_claims_made": made if fixed else None,
            "regressions": sum(len(s["regressions"] or []) for s in sessions),
            "end_reasons": dict(Counter(s["end_reason"] for s in sessions)),
            "session_flags": {f: flags[f] for f in (*SESSION_FLAGS, *sorted(set(flags) - set(SESSION_FLAGS)))
                              if flags[f]},
            "looped": sum(1 for s in sessions if (s["loop"] or {}).get("looped")),
            "steps": steps, "input_tokens": input_tokens, "output_tokens": output_tokens, "time_s": time_s,
            "tokens_per_verified": round((input_tokens + output_tokens) / len(verified)) if verified else None,
            "steps_per_verified": round(steps / len(verified), 1) if verified else None,
            "seconds_per_verified": round(time_s / len(verified), 1) if verified else None,
            "duplicates": sum(len((s.get("transcript") or {}).get("duplicates") or []) for s in sessions),
            "guarded": sum(1 for s in sessions if _harness(s).get("guard_step") is not None),
            "cleared": sum(_harness(s).get("cleared") or 0 for s in sessions),
            "handoffs": dict(handoffs),
            "lessons": sum(1 for s in sessions if (_harness(s).get("lesson") or {}).get("added")),
            "plan": None if fixed else _plan_numbers(sessions, test_curve),
            "fault": _fault_numbers(sessions, test_curve)}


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
    out = {**_run_facts(cfg, run_id), **result,
           **summarize(ids, sessions, end, result.get("test_totals"), cfg),
           "memory": telemetry.peaks(rows, finished["idle_reading"]), "spill": evidence if spilled else None}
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
    totals = result.get("test_totals") or project.test_totals(proj)
    result = {**result, "test_totals": totals,
              **summarize(proj.ticket_ids(), store.sessions(run_id), result.get("end"), totals, cfg)}
    store.update_run(run_id, result=result)
    manifest.record(store, run_id)
    return result
