"""Suites: the speed, quality and sessions suites a run runs."""

from nicegui import ui

from .. import app, speed, views
from ..quality import datasets as quality_tests
from ..quality import project, sessions, workflow
from ..quality import suite as quality_suite
from .shared import QUALITY_ABOUT, THINKING, _notify_error, _sampler_inputs, _sampler_values, _speed_about, _test_list

SUITE_KINDS = {"speed": "speed", "quality": "quality: scored answers", "sessions": "sessions: a project over many "
               "sessions"}


def suites_page():
    ui.label("Suites").classes("text-xl")
    ui.label("A suite is what a run does: its tests and their settings. To make your own, copy a suite, give it a name "
             "and a description, and change what it runs. A suite that has runs can be renamed (its runs follow) but "
             "not deleted.").classes("text-sm text-gray-600 max-w-[60rem]")
    with ui.dialog() as dialog, ui.card().classes("w-96") as box:  # the page's one, outside the cards a change redraws
        pass

    def ask(title, name, on_ok):
        """A suite name to type (or, with `name` None, a yes); `on_ok(name)` says whether it worked."""
        box.clear()
        with box:
            ui.label(title).classes("font-bold")
            field = name is not None and ui.input("name", value=name).classes("w-full").mark("suite-name")

            def ok():
                if on_ok(field.value.strip() if field else None):
                    dialog.close()
            with ui.row():
                ui.button("OK", on_click=ok).mark("suite-ok")
                ui.button("Cancel", on_click=dialog.close).props("flat")
        dialog.open()

    def change(action, done):
        """A store change on the suites: say what happened and redraw the cards; whether it worked."""
        try:
            with app.store() as s:
                action(s)
        except ValueError as exc:
            _notify_error(exc)
            return False
        ui.notify(done)
        cards.refresh()
        return True

    def copy(name):
        ask(f"Copy {name} as", f"{name}-copy",
             lambda new: change(lambda s: s.copy_suite(name, new), f"{new} made from {name}"))

    def rename(name):
        ask(f"Rename {name}", name, lambda new: change(lambda s: s.rename_suite(name, new), f"{name} is now {new}"))

    def delete(name):
        ask(f"Delete the suite {name}?", None, lambda _: change(lambda s: s.delete_suite(name), f"{name} deleted"))

    @ui.refreshable
    def cards():
        with app.store() as s:
            suites = s.suites()
        for suite in suites:
            name = suite["name"]
            with ui.card().classes("w-full"):
                with ui.row().classes("items-center gap-2 w-full"):
                    ui.label(name).classes("font-bold text-lg")
                    ui.badge(SUITE_KINDS.get(suite["kind"], suite["kind"])).props("outline")
                    ui.space()
                    for label, icon, act in (("Copy", "content_copy", copy), ("Rename", "edit", rename),
                                             ("Delete", "delete", delete)):
                        ui.button(label, icon=icon, on_click=lambda n=name, act=act: act(n)).props(
                            "flat dense").mark(f"{name}-{label.lower()}")
                notes = ui.textarea("description: what this suite checks and how long it takes",
                                    value=suite["notes"]).props("autogrow").classes("w-full").mark(f"{name}-notes")
                ui.label(views.ctx_need(suite)).classes("text-sm text-gray-600").mark(f"{name}-ctx")
                CARDS.get(suite["kind"], _speed_suite_card)(suite, notes)

    cards()


def _save_suite(name, new, check, notes, note=""):
    try:
        new = check(new)
    except ValueError as exc:
        _notify_error(f"not saved: {exc}")
        return
    with app.store() as s:
        s.update_suite(name, new)
        s.set_suite_notes(name, notes.value.strip())
    ui.notify(f"{name} saved" + note)


def _speed_suite_card(suite, notes):
    cfg, name = suite["config"], suite["name"]
    with ui.row().classes("items-end gap-4"):
        ladder = ui.input("ladder: prompt tokens", value=", ".join(str(n) for n in cfg.get("ladder", []))
                          ).classes("w-64").mark(f"{name}-ladder")
        reps = ui.input("repetitions", value=str(cfg.get("repetitions", ""))).classes("w-28").mark(
            f"{name}-repetitions")
        out = ui.input("output tokens (256+)", value=str(cfg.get("output_tokens", ""))).classes(
            "w-40").mark(f"{name}-output")
        warm = ui.checkbox("warmup per prompt size", value=cfg.get("warmup", True))
    knobs = _sampler_inputs(name, cfg.get("sampler") or {})
    with ui.expansion("What this suite does", icon="help_outline").classes("w-full"):
        ui.label(_speed_about({"config": cfg})).classes("text-sm max-w-[60rem]")

    def save():
        try:
            new = {**cfg, "ladder": [int(x) for x in ladder.value.replace(",", " ").split()],
                   "repetitions": int(reps.value), "output_tokens": int(out.value), "warmup": warm.value,
                   "sampler": _sampler_values(knobs)}
        except ValueError as exc:
            _notify_error(f"not saved: {exc}")
            return
        _save_suite(name, new, speed.check_config, notes, "; under 256 output tokens a run is flagged short-decode"
                    if new["output_tokens"] < speed.MIN_DECODE else "")

    ui.button("Save", on_click=save).mark(f"{name}-save")


QUALITY_NUMBERS = {"limit": "samples per test (tool use, instructions)", "max_tokens": "tokens per reply",
                   "max_steps": "agent: model turns",
                   "max_errors": "agent: failed tool calls", "sample_time_limit_s": "agent: seconds per sample",
                   "per_cell": "recall: samples per length and depth", "recall_seed": "recall: seed",
                   "attempts": "edit: test runs (pass@1, pass@2)"}
# edit tests: how the model changes a file
EDIT_FORMATS = {"whole": "whole file (write_file)", "search-replace": "search/replace (edit_file)"}
# recall: lists edited as comma-separated text -> (label, parse one item)
QUALITY_LISTS = {"lengths": ("recall: prompt sizes (tokens)", int),
                 "depths": ("recall: depths (0 start - 1 end)", float)}


def _quality_suite_card(suite, notes):
    cfg, name = suite["config"], suite["name"]
    tests = ui.select(quality_tests.tests(), label="tests (.text: calls as JSON in the answer; .distract: 3 similar "
                      "tools added)", multiple=True, value=cfg.get("tests", [])).props("use-chips").classes(
        "w-full").mark(f"{name}-tests")
    with ui.row().classes("items-end gap-4"):
        numbers = {key: ui.input(label, value=str(cfg.get(key, quality_suite.DEFAULTS[key]))).classes("w-40").mark(
            f"{name}-{key}") for key, label in QUALITY_NUMBERS.items()}
        logprobs = ui.checkbox("logprobs (entropy)", value=cfg.get("logprobs", False))
        thinking = ui.select(THINKING, label="thinking", value=cfg.get("thinking", "on")).classes("w-56").mark(
            f"{name}-thinking")
        edit_format = ui.select(EDIT_FORMATS, label="edit: edit format", value=cfg.get(
            "edit_format", quality_suite.DEFAULTS["edit_format"])).classes("w-56").mark(f"{name}-edit_format")
    with ui.row().classes("items-end gap-4"):
        lists = {key: ui.input(label, value=", ".join(f"{v:g}" for v in cfg.get(key, quality_suite.DEFAULTS[key])))
                 .classes("w-64").mark(f"{name}-{key}") for key, (label, _) in QUALITY_LISTS.items()}
    knobs = _sampler_inputs(name, cfg.get("sampler") or {})
    with ui.expansion("What each test checks", icon="help_outline").classes("w-full"):
        ui.label(QUALITY_ABOUT).classes("text-sm max-w-[60rem]")
        _test_list(quality_tests.tests())

    def save():
        try:
            new = {**cfg, "tests": list(tests.value or []), "logprobs": logprobs.value, "thinking": thinking.value,
                   "edit_format": edit_format.value,
                   **{k: int(w.value) for k, w in numbers.items()}, "sampler": _sampler_values(knobs),
                   **{k: [QUALITY_LISTS[k][1](x) for x in w.value.split(",") if x.strip()] for k, w in lists.items()}}
        except ValueError as exc:
            _notify_error(f"not saved: {exc}")
            return
        _save_suite(name, new, quality_suite.check_config, notes)

    ui.button("Save", on_click=save).mark(f"{name}-save")


SESSIONS_NUMBERS = {"max_steps": "model turns per session", "max_tokens": "tokens per reply",
                    "session_cap": "sessions at most (0: twice the tickets)",
                    "session_time_limit_s": "seconds per session", "time_cap_s": "seconds per run",
                    "context_tokens": "context a session may fill (tokens)"}
SESSIONS_FLOW = {"reset": "reset (a fresh conversation each session, or never)",
                 "state": "state the agent keeps", "plan": "plan (fixed tickets, or the model's)",
                 "system": "system prompt", "handoff": "handoff", "lessons": "lessons", "fault": "fault"}
SESSIONS_FLOW_NUMBERS = {"observation_limit": "tool result characters (0: no limit)",
                         "context_guard": "context guard (off, or a share like 0.7)",
                         "fault_session": "fault's session", "fault_step": "cut after tool calls"}
SESSIONS_ABOUT = ("The model works through a small project (a fixed plan of tickets, or one it writes) over many "
                  "sessions, by default each a fresh conversation: all it knows of earlier work is what the "
                  "project's files and git say. It works only through the project's tools. After every session the "
                  "harness runs each ticket's hidden tests, which the model never sees: the score is the share of "
                  "hidden tests passing at the end, and what the model marked as passing is checked against them. "
                  "The workflow settings change how sessions hand over (one conversation, less state, a model-made "
                  "plan, a JSON handoff or one the harness writes, checked lessons) and can break one session on "
                  "purpose (a cut, a stale state, a broken file) to see whether the next one recovers. A session "
                  "ends when the model ends it, stops calling tools, runs out of turns, context or time, or loops; "
                  "the run ends when every test passes, when the model has marked every ticket as passing, at the "
                  f"session cap or the run's time cap, or after {sessions.STALL_SESSIONS} sessions in a row in which "
                  "no ticket newly passed and no passing ticket was newly marked.")


def _sessions_suite_card(suite, notes):
    cfg, name = suite["config"], suite["name"]
    names = project.names()
    flow = workflow.settings(cfg)
    with ui.row().classes("items-end gap-4"):
        proj = ui.select(names, label="project", value=cfg.get("project") if cfg.get("project") in names else None
                         ).classes("w-48").mark(f"{name}-project")
        thinking = ui.select(THINKING, label="thinking", value=cfg.get("thinking", sessions.DEFAULTS["thinking"])
                             ).classes("w-56").mark(f"{name}-thinking")
    with ui.row().classes("items-end gap-4"):
        numbers = {key: ui.input(label, value=str(cfg.get(key, sessions.DEFAULTS[key]))).classes("w-48").mark(
            f"{name}-{key}") for key, label in SESSIONS_NUMBERS.items()}
    with ui.row().classes("items-end gap-4"):
        choices = {key: ui.select(list(workflow.CHOICES[key]), label=label, value=flow[key]).classes("w-56").mark(
            f"{name}-{key}") for key, label in SESSIONS_FLOW.items()}
    with ui.row().classes("items-end gap-4"):
        flow_numbers = {key: ui.input(label, value=str(flow[key])).classes("w-56").mark(f"{name}-{key}")
                        for key, label in SESSIONS_FLOW_NUMBERS.items()}
    knobs = _sampler_inputs(name, cfg.get("sampler") or {})
    with ui.expansion("What this suite does", icon="help_outline").classes("w-full"):
        ui.label(SESSIONS_ABOUT).classes("text-sm max-w-[60rem]")

    def save():
        try:
            guard = flow_numbers["context_guard"].value.strip()
            new = {**{k: v for k, v in cfg.items() if k != "workflow"}, "project": proj.value,
                   "thinking": thinking.value, **{k: int(w.value) for k, w in numbers.items()},
                   **{k: w.value for k, w in choices.items()},
                   **{k: int(w.value) for k, w in flow_numbers.items() if k != "context_guard"},
                   "context_guard": guard if guard == "off" else float(guard), "sampler": _sampler_values(knobs)}
        except ValueError as exc:
            _notify_error(f"not saved: {exc}")
            return
        _save_suite(name, new, sessions.check_config, notes)

    ui.button("Save", on_click=save).mark(f"{name}-save")


CARDS = {"speed": _speed_suite_card, "quality": _quality_suite_card, "sessions": _sessions_suite_card}
