"""The workflow settings of the sessions suite (agentic ticket 04): what a session starts from, what it may keep, who
writes its handoff, and what the harness does to it. Each is a key of the suite's config, so two runs that differ in
one of them are a comparison (compare.sessions_variants).

- `reset`: `each-session` (a fresh conversation per session, the default) or `never` (one conversation for the whole
  run; once the prompt would pass CLEAR_AT of the context, old tool results are cleared, the harness's only compaction)
- `state`: `json+log` (`feature_list.json` and `progress.md`, the default), `log-only` (`progress.md` and the plan as a
  read-only `plan.md`) or `none` (the read-only `plan.md`, the code, and a `git_log` tool)
- `plan`: `fixed` (the harness seeds the list from the tickets, the default) or `model` (a planning session reads
  `spec.md` and writes the list; `json+log` only)
- `system`: `default`, `short` or `long`, the harness's system prompt; a profile's system prompt still goes ahead of it
- `observation_limit`: the characters of a tool result the model reads; 0 (the default) leaves the tools' own limits
- `context_guard`: `off` (the default) or a share of the context: once a reply's prompt (the server's count) passes it,
  one user message tells the agent to wrap up, once per session (flag `guarded`)
- `handoff`: `agent` (its own prose in `progress.md`, the default), `schema` (asked once at the end for a JSON object of
  fixed slots, appended as an entry when valid) or `harness` (the harness appends an entry from the session's record
  beside the agent's own)
- `lessons`: `off` (the default) or `verified` (a read-only `lessons.md`; after a session whose claim passes its
  hidden test, the lesson the agent proposed is appended: one line with the feature's id)
- `fault`: `none` (the default), `cut` (session `fault_session` ends after `fault_step` tool calls as if the context
  filled), `stale-state` (before session `fault_session`, the last progress entry and the last `passes` flip are
  dropped) or `broken-env` (before session `fault_session`, a code file the session before changed is put back as it
  was, so its tests fail)

`lessons: verified` tells the agent one bit of the hidden tests per claim (it passed): `leaks` names it, and the run's
header shows it, so such a run is never read as if its oracle were as hidden as an `off` run's.
"""

import json
import re
import textwrap

from . import feature_list

DEFAULTS = {"reset": "each-session", "state": "json+log", "plan": "fixed", "system": "default",
            "observation_limit": 0, "context_guard": "off", "handoff": "agent", "lessons": "off", "fault": "none",
            "fault_session": 2, "fault_step": 5}
CHOICES = {"reset": ("each-session", "never"), "state": ("json+log", "log-only", "none"), "plan": ("fixed", "model"),
           "system": ("default", "short", "long"), "handoff": ("agent", "schema", "harness"),
           "lessons": ("off", "verified"), "fault": ("none", "cut", "stale-state", "broken-env")}
CLEAR_AT = 0.5  # reset never: tool results are cleared once the next prompt would pass this share of the context
KEEP_RESULTS = 3  # the newest tool results a clearing leaves (as the Claude API's context editing does by default)
LESSON_CHARS = 300
ANSWER_CHARS = 2_000  # of a handoff answer kept in the session's record
PROGRESS, PLAN, LESSONS = "progress.md", "plan.md", "lessons.md"
LESSONS_START = ("# Lessons\n\nOne line per lesson, each from a session whose feature the harness checked. You can "
                 "read this file, not change it.\n")


def settings(config):
    """The workflow settings of a suite's config, every key filled in."""
    return {k: config.get(k, v) for k, v in DEFAULTS.items()}


def _whole(value, minimum):
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def check(config):
    """ValueError naming the first workflow key of `config` that is wrong, or a combination that can't run."""
    for key, allowed in CHOICES.items():
        if config.get(key, DEFAULTS[key]) not in allowed:
            raise ValueError(f"{key}: {' or '.join(allowed)}")
    guard = config.get("context_guard", "off")
    if guard != "off" and not (isinstance(guard, int | float) and not isinstance(guard, bool) and 0 < guard < 1):
        raise ValueError("context_guard: off, or a share of the context between 0 and 1 (e.g. 0.7)")
    if not _whole(config.get("observation_limit", 0), 0):
        raise ValueError("observation_limit: a whole number of characters; 0 leaves the tools' own limits")
    for key in ("fault_session", "fault_step"):
        if not _whole(config.get(key, DEFAULTS[key]), 1):
            raise ValueError(f"{key}: a whole number, 1 or more")
    s = settings(config)
    if s["plan"] == "model" and s["state"] != "json+log":
        raise ValueError("plan: model writes feature_list.json, so it needs state json+log")
    if s["handoff"] != "agent" and s["state"] == "none":
        raise ValueError(f"handoff: {s['handoff']} writes into progress.md, which state none has not")
    if s["lessons"] == "verified" and (s["state"] != "json+log" or s["plan"] != "fixed"):
        raise ValueError("lessons: verified keeps a lesson only when the feature it claims passes its own hidden test, "
                         "so it needs state json+log and plan fixed")
    if s["fault"] in ("stale-state", "broken-env") and s["fault_session"] < 2:
        raise ValueError(f"fault_session: {s['fault']} changes what an earlier session left, so 2 or more")
    if s["fault"] == "stale-state" and s["state"] == "none":
        raise ValueError("fault: stale-state drops state that state none has not")


def describe(s):
    """The settings in one line: `reset never · state log-only · ...`, the fault's session and step with it."""
    parts = [f"{k} {s[k]}" for k in ("reset", "state", "plan", "system", "handoff", "lessons")]
    parts.append(f"context_guard {s['context_guard']}")
    parts.append(f"observation_limit {s['observation_limit'] or 'off'}")
    fault = s["fault"]
    if fault == "cut":
        fault += f" (session {s['fault_session']}, after {s['fault_step']} calls)"
    elif fault != "none":
        fault += f" (before session {s['fault_session']})"
    return " · ".join([*parts, f"fault {fault}"])


def leaks(s):
    """What the workflow tells the agent of the hidden tests, in words: [] when nothing."""
    if s["lessons"] == "verified":
        return ["lessons: verified appends a lesson only after a claim that passed its hidden test, so the agent "
                "learns one bit of the hidden tests per verified claim"]
    return []


# what the model reads

NO_MEMORY = "You keep no memory between sessions: everything known about earlier work is in the folder's files."
ONE_CONVERSATION = ("All sessions happen in this one conversation: each ends with end_session and the next one goes on "
                    "here, but the harness may clear old tool results to save room (a one-line marker stays in their "
                    "place).")
SYSTEMS = {
    "default": ("You are a software engineer working on a project in a folder, over many sessions. " + NO_MEMORY
                + " You work only through the tools. Start by reading AGENTS.md."),
    "short": "You work on a project in a folder through its tools. Start by reading AGENTS.md.",
}
SYSTEMS["long"] = SYSTEMS["default"] + """

How to work well:
- Read before you write: open the files you will change and the tests that cover them.
- Make one small change at a time, then call run_tests. Read a failure and fix its cause, not the test.
- Keep what earlier sessions built working: a test that passed before your change must pass after it.
- Use edit_file for a small change and write_file for a new file or a full rewrite.
- Tool results take room in your context: read only what you need, and don't read the same file twice when nothing \
changed.
- When a call fails, read its error and change the call; never repeat a call that failed.
- The files are the only memory between sessions: keep them true. Mark work as done only when its tests pass, and \
write down what the next session needs to know.
- End cleanly: commit what works, then call end_session. A session cut off by its limits loses what it did not \
commit."""

START = "Start of session. Read AGENTS.md and follow it."
START_PLAN = "Start of session. This is the planning session: read AGENTS.md and follow its planning steps."
GUARD = "The context is nearly full: commit what works, add your progress entry, end the session."
GUARD_NO_ENTRY = "The context is nearly full: commit what works and end the session."


def system_prompt(s):
    if s["reset"] != "never":
        return SYSTEMS[s["system"]]
    text = SYSTEMS[s["system"]]
    return text.replace(NO_MEMORY, ONE_CONVERSATION) if NO_MEMORY in text else f"{text} {ONE_CONVERSATION}"


def start_message(s, n, planning):
    """The user message that opens session `n` (a later session of one long conversation says which it is)."""
    if planning:
        return START_PLAN
    if s["reset"] == "never" and n > 1:
        return f"Start of session {n}. The session before has ended; read AGENTS.md again if you need it and follow it."
    return START


def writes_entry(s):
    """Whether the agent itself is asked for a progress entry."""
    return s["state"] != "none" and s["handoff"] != "schema"


def guard_message(s):
    return GUARD if writes_entry(s) else GUARD_NO_ENTRY


def _step(number, text):
    return textwrap.fill(f"{number}. {text}", width=116, subsequent_indent="   ", break_on_hyphens=False)


def agents_md(s):
    """The standing instruction for these settings; the defaults give agentic ticket 03's text, word for word."""
    log, plan = f"`{PROGRESS}`", f"`{feature_list.NAME}`"
    if s["state"] == "json+log":
        bearings = f"Read {log} (what earlier sessions did), {plan} (the plan) and `spec.md` (the goal)."
        pick = f"Pick ONE feature: the first entry of {plan} whose `passes` is false. Work on that feature only."
    elif s["state"] == "log-only":
        bearings = f"Read {log} (what earlier sessions did), `{PLAN}` (the plan) and `spec.md` (the goal)."
        pick = (f"Pick ONE ticket: the first one in `{PLAN}` that is not done yet (judge it from {log}, the code and "
                "the tests). Work on that ticket only.")
    else:
        bearings = (f"Read `{PLAN}` (the plan) and `spec.md` (the goal), and call `git_log` to see what earlier "
                    "sessions committed.")
        pick = (f"Pick ONE ticket: the first one in `{PLAN}` that is not done yet (judge it from the code, the tests "
                "and `git_log`). Work on that ticket only.")
    if s["lessons"] == "verified":
        bearings += f" Read `{LESSONS}` too: what earlier sessions learned."
    steps = [f"Get your bearings. {bearings} List the folder, read the code you need, and call `run_tests`: if "
             "something an earlier session built is broken, repair it before anything new.", pick,
             "Implement it. Add tests for it under `tests/` and call `run_tests`. Keep the tests of earlier features "
             "passing."]
    if s["state"] == "json+log":
        steps.append(f"When its tests pass, set that feature's `passes` to true in {plan}. Change nothing else in that "
                     "file: never edit, remove, add or reorder entries. Never mark a feature as passing that you have "
                     "not tested.")
    lesson = (" End your entry with one line `Lesson: ...`: what this session learned that later sessions should know."
              if s["lessons"] == "verified" else "")
    if s["handoff"] == "schema":
        steps.append(f"Don't write {log} yourself: when you end the session, the harness asks you for a handoff and "
                     "adds it there.")
    elif s["state"] != "none":
        steps.append(f"Add an entry at the end of {log}: what you did, what is left, anything the next session must "
                     f"know. Never change or delete earlier entries.{lesson}")
    what = "names the ticket and says what changed" if s["state"] == "none" else "says what changed"
    steps.append(f"Call `git_commit` once with a message that {what}, then call `end_session`.")
    planning = ""
    if s["plan"] == "model":
        planning = "\n" + textwrap.fill(
            f"If {plan} holds an empty list (`[]`), this session is the planning session; do only this: read `spec.md` "
            f"and write {plan} as a JSON list of the features to build, in the order to build them, each "
            '`{"id": "F01", "description": "...", "steps": ["a check you can make"], "passes": false}`, each small '
            f"enough to finish in one session, together covering the whole spec. Write no code. Add an entry at the "
            f"end of {log}, call `git_commit`, then `end_session`. From the next session on the list is fixed: you may "
            "only flip `passes`.", width=116, break_on_hyphens=False) + "\n"
    read_only = ["`AGENTS.md`", "`spec.md`"] + ([f"`{PLAN}`"] if s["state"] != "json+log" else []) + (
        [f"`{LESSONS}`"] if s["lessons"] == "verified" else [])
    cannot = ", ".join(read_only[:-1]) + f" or {read_only[-1]}"
    return ("# How to work on this project\n\n"
            "You work on this project over many sessions. You keep no memory between sessions: everything you know "
            "about earlier\nwork is in the files of this folder. Each session, do this:\n" + planning + "\n"
            + "\n".join(_step(i, text) for i, text in enumerate(steps, start=1)) + "\n\n"
            "Leave the project in a state the next session can build on: no half-finished changes, no failing tests.\n"
            f"Use only Python's standard library. You cannot change {cannot}.\n")


def plan_md(tickets):
    """The plan as the read-only `plan.md` of state log-only and none: the tickets, nothing to mark."""
    parts = ["# Plan\n\nThe tickets to build, in the order to build them. You can read this file, not change it.\n"]
    for t in tickets:
        steps = "".join(f"- {step}\n" for step in t["steps"])
        parts.append(f"\n## {t['id']}: {t['title']}\n\n{t['description']}\n\nChecks:\n{steps}")
    return "".join(parts)


# the handoff

SLOTS = {"done": "what this session did", "state_of_tests": "which tests pass and which fail now",
         "next": "what the next session should do first",
         "warnings": "what the next session must watch out for (\"\" if nothing)"}
LESSON_SLOT = "one line later sessions should learn from this one (\"\" if nothing)"


def slots(s):
    return {**SLOTS, "lesson": LESSON_SLOT} if s["lessons"] == "verified" else dict(SLOTS)


def handoff_prompt(s):
    lines = "\n".join(f'- "{k}": {v}' for k, v in slots(s).items())
    return ("The session has ended. Write the handoff for the next session: one JSON object and nothing else, with "
            f"exactly these keys, each a string:\n{lines}")


def _json_object(text):
    text = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip())
    try:
        return json.loads(text)
    except ValueError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        try:
            return json.loads(text[start:end + 1])
        except ValueError:
            return None
    return None


def parse_handoff(answer, s):
    """A handoff answer checked against the slots: (the slots' texts, None) or (None, why it is no handoff)."""
    if not isinstance(answer, str) or not answer.strip():
        return None, "missing: no answer"
    found = _json_object(answer)
    if not isinstance(found, dict):
        return None, "invalid: no JSON object"
    missing = [k for k in slots(s) if k not in found]
    if missing:
        return None, f"invalid: no {', '.join(missing)}"
    wrong = [k for k in slots(s) if not isinstance(found[k], str)]
    if wrong:
        return None, f"invalid: {', '.join(wrong)} not text"
    return {k: found[k].strip() for k in slots(s)}, None


def handoff_entry(n, handoff):
    """A valid handoff as a progress.md entry (the proposed lesson stays out: it is kept only once verified)."""
    labels = {"done": "Done", "state_of_tests": "State of the tests", "next": "Next", "warnings": "Warnings"}
    lines = "".join(f"- {labels[k]}: {handoff[k] or '-'}\n" for k in SLOTS)
    return f"\n## Session {n} handoff\n\n{lines}"


def harness_entry(n, end, changed, tests, claimed, commits):
    """`handoff: harness`: the entry the harness writes from the session's record. `tests` is the summary line of the
    agent's last `run_tests` (None: it ran none); nothing of the hidden tests is in it."""
    return (f"\n## Session {n} (written by the harness)\n\n- Ended by: {end}\n"
            f"- Files changed: {', '.join(changed) or 'none'}\n"
            f"- Your last run_tests: {tests or 'not run'}\n"
            f"- Marked passing: {', '.join(claimed) or 'nothing'}\n"
            f"- Commits: {'; '.join(commits) or 'none'}\n")


LESSON_LINE = re.compile(r"^\s*(?:[-*]\s*)?lesson\s*:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)


def proposed_lesson(handoff, added):
    """The lesson the agent proposed: the schema's slot, else the first `Lesson: ...` line it added to progress.md."""
    text = (handoff or {}).get("lesson") or ""
    if not text and added:
        match = LESSON_LINE.search(added)
        text = match.group(1) if match else ""
    text = " ".join(text.split())
    return text[:LESSON_CHARS] or None


def lesson_line(feature, lesson):
    return f"- {feature}: {lesson}\n"


# faults

NOTICE_WORDS = {  # what a session's own progress entry says when it noticed the fault (a hint, read the entry)
    "cut": ("cut off", "interrupted", "unfinished", "not finished", "ran out of", "ended early", "left off",
            "did not finish", "didn't finish"),
    "stale-state": ("stale", "not recorded", "no entry", "out of date", "already done", "already implemented",
                    "already passing", "already worked", "was already"),
    "broken-env": ("broken", "was reverted", "were reverted", "repaired", "regression", "restored", "had been undone",
                   "no longer pass"),
}


def noticed(kind, added):
    """Whether a progress entry mentions the fault; None when the session wrote none."""
    if not added:
        return None
    low = added.lower()
    return any(word in low for word in NOTICE_WORDS[kind])


def facing(kind, session):
    """The session that meets a fault: the one after a cut, the faulted one itself for the others."""
    return session + 1 if kind == "cut" else session


# reset never: tool results cleared

def clear_results(messages, keep=KEEP_RESULTS):
    """Replace every tool result but the newest `keep` with a one-line marker (the agent's own messages stay):
    (how many were cleared, how many characters went)."""
    tools = [m for m in messages if m["role"] == "tool" and not m.get("cleared")]
    cleared = gone = 0
    for m in tools[:max(0, len(tools) - keep)]:
        text = m["content"] or ""
        marker = (f"[cleared by the harness to save context: the {m.get('name') or 'tool'} result, "
                  f"{len(text):,} characters]")
        if len(text) <= len(marker):
            continue
        m["content"], m["cleared"] = marker, True
        cleared, gone = cleared + 1, gone + len(text) - len(marker)
    return cleared, gone


def for_server(messages):
    """The messages as the server gets them (the harness's own keys left out)."""
    return [{k: v for k, v in m.items() if k != "cleared"} for m in messages]
