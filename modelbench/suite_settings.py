"""Each runner's settings, described once (UI redesign ticket 10): key, label, type, help, section, when the field or
section shows, and the common values its dropdown offers. The Suites page draws its form, its settings window and its
changed marks from this; saving goes through the runner's own `check_config`.

The runner is the suite's `kind`: `speed`, `quality` (the tests runner: tool-use, instructions, recall, code and edit
are all one runner with different tests), `sessions` and `brain` (the brain's own eval runner, ticket 43).
"""

import re
from dataclasses import dataclass
from dataclasses import field as dc_field

from . import speed
from .quality import brain_evals, datasets, exercism, project, sessions, workflow
from .quality import suite as quality

TYPED = ("number", "numbers", "guard")  # typed as text (`parse`), with common values to pick


def _always(_config):
    return True


@dataclass(frozen=True)
class Field:
    """One setting. `type`: number (whole), numbers (a list, each an `item`), choice (`choices`: value -> label, or a
    function giving them), switch, tests (several picked: `choices`' keys, else the quality tests), guard (off, or a
    share of the context). `common`: (text, label) pairs the
    dropdown offers beside the typed value."""
    key: str
    label: str
    type: str
    help: str = ""
    choices: object = dc_field(default_factory=dict)
    common: tuple = ()
    item: type = int
    shows: object = _always

    def options(self):
        return self.choices() if callable(self.choices) else self.choices


@dataclass(frozen=True)
class Section:
    title: str
    fields: tuple
    help: str = ""
    shows: object = _always


def _common(*values, unit=""):
    """(text, label) pairs: numbers, each with a label (`32k tokens`, `15 min`)."""
    def label(v):
        if unit == "tokens":
            return f"{v // 1024}k tokens" if v >= 1024 else f"{v} tokens"
        if unit == "seconds":
            return f"{v // 3600} h" if v >= 3600 and v % 3600 == 0 else f"{v // 60} min"
        return ""
    return tuple((str(v), label(v)) for v in values)


def _tests(predicate):
    return lambda config: any(predicate(t) for t in config.get("tests") or [])


THINKING = {"on": "on (the model's default)", "off": "off (answer straight away)"}
_TOKENS_PER_REPLY = _common(512, 1024, 2048, 4096, 8192, 16384, unit="tokens")

SETTINGS = {
    "speed": (
        Section("What it runs", (
            Field("ladder", "Prompt sizes (tokens)", "numbers",
                  "Queueing raises the run's context to fit the largest.",
                  common=(("512, 4096, 12288", "the default"), ("512, 2048, 8192, 32768", "up to 32k"),
                          ("4096", "one size"))),
            Field("output_tokens", "Output tokens", "number",
                  f"{speed.MIN_DECODE} or more; shorter is flagged short-decode.",
                  common=_common(128, 256, 512, 1024, unit="tokens")),
            Field("repetitions", "Repetitions", "number", common=_common(1, 3, 5, 10)),
            Field("warmup", "Warmup per prompt size", "switch",
                  "One discarded request per size before its repetitions."),
        )),
    ),
    "quality": (
        Section("Tests", (
            Field("tests", "Tests", "tests", ".text: calls as JSON in the answer; .distract: three similar tools "
                  "added"),
        )),
        Section("Answers", (
            Field("limit", "Samples per test", "number", "The first N of each set, the same on every run (recall's "
                  "generated tests take Samples per length and depth instead).", common=_common(10, 25, 50, 100, 200)),
            Field("max_tokens", "Tokens per reply", "number", "A thinking model needs room before its answer.",
                  common=_TOKENS_PER_REPLY),
            Field("thinking", "Thinking", "choice", choices=THINKING),
            Field("logprobs", "Logprobs (entropy)", "switch", "The top-5 logprobs of every token, for the entropy "
                  "metric (llama.cpp gives them)."),
        )),
        Section("Agent loop", (
            Field("max_steps", "Model turns", "number", common=_common(10, 25, 50, 100)),
            Field("max_errors", "Failed tool calls", "number", common=_common(5, 10, 20),
                  shows=_tests(datasets.is_agent)),
            Field("sample_time_limit_s", "Seconds per sample", "number",
                  common=_common(300, 600, 900, 1800, unit="seconds")),
        ), "The ceilings of a multi-step task.", shows=_tests(lambda t: datasets.is_agent(t) or datasets.is_edit(t))),
        Section("Long prompts", (
            Field("lengths", "Prompt sizes (tokens)", "numbers", "Queueing raises the run's context to fit the "
                  "longest.", common=(("4096, 12288, 24576", "the default"), ("4096, 16384, 32768, 65536", "up to 64k"),
                                      ("8192", "one size"))),
            Field("depths", "Depths (0 start, 1 end)", "numbers", item=float,
                  common=(("0, 0.25, 0.5, 0.75, 1", "five"), ("0, 0.5, 1", "three"), ("0.5", "the middle"))),
            Field("per_cell", "Samples per length and depth", "number", common=_common(1, 2, 4)),
            Field("recall_seed", "Seed", "number", "Where the needles go.", common=_common(1234, 42)),
        ), shows=_tests(datasets.is_sized)),
        Section("Fixing code", (
            Field("edit_format", "Edit format", "choice", choices=dict(zip(exercism.EDIT_FORMATS, (
                "whole file (write_file)", "search/replace (edit_file)"), strict=True))),
            Field("attempts", "Test runs (pass@1, pass@2)", "number", common=_common(1, 2, 3)),
        ), shows=_tests(datasets.is_edit)),
    ),
    "sessions": (
        Section("Project", (
            Field("project", "Project", "choice", choices=lambda: {n: n for n in project.names()}),
            Field("thinking", "Thinking", "choice", choices=THINKING),
        )),
        Section("Workflow", (
            Field("reset", "Reset", "choice", "never: one conversation; old tool results cleared at half the "
                  "context.", choices={v: v for v in workflow.CHOICES["reset"]}),
            Field("state", "State the agent keeps", "choice", choices={v: v for v in workflow.CHOICES["state"]}),
            Field("plan", "Plan", "choice", "model: a first session writes the feature list.",
                  choices={v: v for v in workflow.CHOICES["plan"]}),
            Field("handoff", "Handoff", "choice", choices={v: v for v in workflow.CHOICES["handoff"]}),
            Field("lessons", "Lessons", "choice", "verified leaks one bit of the hidden tests per ticket.",
                  choices={v: v for v in workflow.CHOICES["lessons"]}),
            Field("system", "System prompt", "choice", choices={v: v for v in workflow.CHOICES["system"]}),
            Field("context_guard", "Context guard", "guard", "off, or a share of the context like 0.7.",
                  common=(("off", ""), ("0.5", "half"), ("0.7", ""), ("0.8", ""))),
            Field("observation_limit", "Tool result characters", "number", "0: the tools' own limits.",
                  common=(("0", "the tools' own"), ("2000", ""), ("4000", ""), ("8000", ""))),
        ), "How one session hands over to the next. The defaults are the plain harness."),
        Section("Fault", (
            Field("fault", "Fault", "choice", choices={v: v for v in workflow.CHOICES["fault"]}),
            Field("fault_session", "Session it hits", "number", common=_common(1, 2, 3, 5),
                  shows=lambda c: c.get("fault", "none") != "none"),
            Field("fault_step", "Cut after tool calls", "number", common=_common(3, 5, 10),
                  shows=lambda c: c.get("fault") == "cut"),
        ), "Break one session on purpose to see whether the next recovers."),
        Section("Limits", (
            Field("max_steps", "Model turns per session", "number", common=_common(15, 30, 60)),
            Field("max_tokens", "Tokens per reply", "number", common=_common(1024, 2048, 4096, 8192, unit="tokens")),
            Field("session_cap", "Sessions at most", "number", "0: twice the tickets.",
                  common=(("0", "twice the tickets"), ("10", ""), ("20", ""), ("30", ""))),
            Field("session_time_limit_s", "Seconds per session", "number",
                  common=_common(900, 1800, 3600, unit="seconds")),
            Field("time_cap_s", "Seconds per run", "number", common=_common(3600, 7200, 14400, 28800, unit="seconds")),
            Field("context_tokens", "Context a session may fill", "number",
                  common=_common(16384, 32768, 65536, 131072, unit="tokens")),
        )),
    ),
}
SETTINGS[brain_evals.KIND] = (
    Section("What it runs", (
        Field("brain_suites", "The brain's suites", "tests", "retrieval needs no model; dump takes about 4 minutes, "
              "summary a few.", choices=dict.fromkeys(brain_evals.BRAIN_SUITES)),
        Field("thinking", "Thinking", "choice", choices=THINKING),
    )),
)
CHECKS = {"speed": speed.check_config, "quality": quality.check_config, "sessions": sessions.check_config,
          brain_evals.KIND: brain_evals.check_config}


def empty(kind):
    """The config of a suite started empty: the runner's defaults, no tests, no sampler pinned. A key a config leaves
    out has this value."""
    if kind == "speed":
        return dict(speed.DEFAULTS)
    if kind == "quality":
        return {**quality.DEFAULTS, "tests": []}
    if kind == brain_evals.KIND:
        return {**brain_evals.DEFAULTS, "brain_suites": list(brain_evals.DEFAULTS["brain_suites"])}
    names = project.names()
    return {**sessions.DEFAULTS, "project": names[0] if names else "todo"}


def fields(kind):
    return [f for section in SETTINGS[kind] for f in section.fields]


def field(kind, key):
    return next(f for f in fields(kind) if f.key == key)


def sections(kind, config):
    """The sections and fields that mean something for `config`: [(section, [field, ...]), ...]."""
    cfg = {**empty(kind), **config}
    out = []
    for section in SETTINGS[kind]:
        if section.shows(cfg):
            out.append((section, [f for f in section.fields if f.shows(cfg)]))
    return out


def value(kind, config, key):
    """A setting's value in `config`, or the runner's default where it doesn't say."""
    return {**empty(kind), **config}.get(key)


def text(f, v):
    """A value as its input shows it: `512, 4096`, `0, 0.25`, `0.7`."""
    if f.type == "numbers":
        return ", ".join(f"{x:g}" for x in v or [])
    return "" if v is None else str(v)


def parse(f, typed):
    """What the owner typed into `f`'s input, as its value; ValueError naming the key. A choice, switch or test list
    comes as its value already."""
    if f.type not in TYPED:
        return typed
    t = str(typed).strip()
    try:
        if f.type == "number":
            return int(t)
        if f.type == "guard":
            return "off" if t == "off" else float(t)
        items = [x for x in re.split(r"[,\s]+", t) if x]
        if not items:
            raise ValueError
        return [f.item(x) for x in items]
    except ValueError:
        what = {"number": "a whole number", "guard": "off, or a share like 0.7"}.get(
            f.type, "numbers separated by commas")
        raise ValueError(f"{f.key}: {what}") from None


def changes(kind, config, base):
    """What `config` changes from `base` (its template's config, or the runner's defaults): {key: (was, now)}, over
    the described settings and the sampler."""
    out = {f.key: (value(kind, base, f.key), value(kind, config, f.key)) for f in fields(kind)}
    out["sampler"] = (base.get("sampler"), config.get("sampler"))
    return {k: (was, now) for k, (was, now) in out.items() if was != now}


def check(kind, config):
    """The runner's `check_config`: the config as it saves, or ValueError naming the bad key."""
    return CHECKS[kind](config)
