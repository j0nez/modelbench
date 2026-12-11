"""The trial launcher (ticket 22): a brief, a workflow and the arm (profile, model per step, changes, the ticked tools),
notes and tags, queued as a trial run. The same call as `modelbench trial`, so both give the same record."""

import json

from nicegui import ui

from .. import app, briefs, tools, trials, workflows
from ..runs import RunError
from . import style

CSS = """
.mb-terms{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;width:100%}
@media (max-width:900px){.mb-terms{grid-template-columns:minmax(0,1fr)}}
.mb-term{display:flex;gap:10px;align-items:flex-start}
.mb-term .q-icon{color:var(--accent);margin-top:2px}
.mb-term .t{font-weight:600}
.mb-tools{display:grid;grid-template-columns:max-content minmax(0,1fr) max-content;column-gap:14px;row-gap:2px;
  align-items:center;width:100%}
.mb-tools .q-checkbox__label{font-weight:600}
.mb-tools .d{color:var(--text-2);font-size:13px;line-height:1.45}
"""

EXAMPLE = '{\n  "ctx": 32768,\n  "sampler": {"temperature": 0.6},\n  "omp": {"compaction": {"enabled": true}}\n}'


def _terms():
    """What a trial, a brief and a workflow are: one sentence each."""
    with ui.element("div").classes("mb-card mb-terms"):
        for icon, term, text, href in (
                ("rocket_launch", "Trial", "One coding agent (omp) on a local model, building a brief by a workflow. "
                 "It waits in the Queue, then runs in its own terminal.", None),
                ("lightbulb", "Brief", "What to build: a prompt, its files, and the gate that checks the result.",
                 "/briefs"),
                ("account_tree", "Workflow", "How the agent works: one session, or a loop of sessions until the "
                 "tasks are done.", "/workflows")):
            with ui.element("div").classes("mb-term"):
                ui.icon(icon, size="20px")
                with ui.column().classes("gap-0 min-w-0"):
                    with ui.row().classes("items-baseline gap-2"):
                        ui.label(term).classes("t")
                        if href:
                            ui.link("Edit →", href).classes("mb-more")
                    ui.label(text).classes("mb-hint")


def trial_launch_page(clone_id: str | None = None):
    ui.add_css(CSS)
    page = ui.column().classes("mb-page")
    spec = None
    if clone_id is not None:  # a clone: the form starts as the stored trial was (ticket 24)
        with app.store() as s:
            source = s.run(int(clone_id)) if clone_id.isascii() and clone_id.isdigit() else None
        if source is None or source["kind"] != trials.KIND:
            with page:
                style.header("Clone a trial")
                style.empty("search_off", f"No trial {clone_id} to clone.")
            return
        spec = trials.clone_spec(source)
    with page:
        _form(spec, clone_id)


def _form(spec, clone_id):
    title = f"Clone of trial {clone_id}" if spec else "New trial"
    subtitle = ("Everything is filled in as that trial ran; change what you want to try, then queue." if spec else
                "Give a coding agent a brief to build, on a model of yours, and watch it work in its own terminal.")
    with style.header(title, subtitle):
        ui.button("All trials", icon="list", on_click=lambda: ui.navigate.to("/trials"), color=None).props("flat")
    _terms()
    with app.store() as s:
        profile_rows = {p["name"]: p for p in s.profiles()}
        model_names = [m["name"] for m in s.models()]
    names = briefs.names()
    with ui.element("div").classes("mb-cards2 mt-3"):
        with style.card():
            ui.label("What to build").classes("text-subtitle1 text-weight-medium")
            style.hint("The brief is the task; the workflow decides how many sessions the agent gets for it.")
            with ui.row().classes("w-full no-wrap gap-3"):
                brief = ui.select(names, label="Brief",
                                  value=spec["brief"] if spec else names[0] if names else None).classes(
                    "flex-1 min-w-0").mark("trial-brief")
                flow = ui.select(workflows.names(), label="Workflow",
                                 value=spec["workflow"] if spec else "one-session").classes("flex-1 min-w-0").mark(
                    "trial-workflow")
        with style.card():
            ui.label("Who builds it").classes("text-subtitle1 text-weight-medium")
            style.hint("The profile is the server and its settings; each step of the workflow can use its own model.")
            profile = ui.select(list(profile_rows), label="Profile",
                                value=spec["profile"] if spec else next(iter(profile_rows), None)).classes(
                "w-full").mark("trial-profile")
            steps_box = ui.column().classes("w-full gap-3")
    step_models = {}

    def show_steps():
        steps_box.clear()
        step_models.clear()
        default = (profile_rows.get(profile.value) or {}).get("model")
        with steps_box:
            for step in workflows.load(flow.value)["steps"]:
                step_models[step["name"]] = ui.select(model_names, label=f"Model for step {step['name']}",
                                                      value=(spec["models"].get(step["name"]) if spec else None)
                                                      or default).classes("w-full").mark(
                    f"trial-model-{step['name']}")

    style.section("Tools")
    ticks = {}
    with style.card():
        style.hint("Only the ticked tools go into the workspace. The ones the brief and the workflow name are ticked "
                   "to start with.")
        with ui.element("div").classes("mb-tools"):
            for name in tools.names():
                tool = tools.load(name)
                ticks[name] = ui.checkbox(name).props("dense").mark(f"trial-tool-{name}")
                ui.label(tool["description"]).classes("d")
                style.pill(tool["kind"], "primary" if tool["kind"] == "script" else "grey").tooltip(
                    "A script the agent runs with bash" if tool["kind"] == "script" else
                    "Built into the agent's harness")

    def default_ticks():
        if spec:  # a clone ticks what the stored trial had
            for name, box in ticks.items():
                box.value = name in spec["ticked"]
        elif brief.value and flow.value:
            chosen = trials.default_tools(briefs.load(brief.value), workflows.load(flow.value))
            for name, box in ticks.items():
                box.value = name in chosen

    brief.on_value_change(lambda _: default_ticks() if not spec else None)
    flow.on_value_change(lambda _: (show_steps(), default_ticks() if not spec else None))
    profile.on_value_change(lambda _: show_steps())
    show_steps()
    default_ticks()
    style.section("Notes")
    with style.card():
        notes = ui.textarea("Notes", value=spec["notes"] if spec else "",
                            placeholder="What this trial tries, for when you compare it later").props(
            'autogrow stack-label input-style="min-height: 3rem"').classes("w-full").mark("trial-notes")
        tags = ui.input("Tags", value=", ".join(spec["tags"]) if spec else "", placeholder="comma-separated").classes(
            "w-full").style("max-width: 28rem").mark("trial-tags")
    with ui.expansion("Advanced: changes to the arm (JSON)", icon="data_object",
                      value=bool(spec and spec["changes"])).classes("w-full mt-4"):
        with ui.column().classes("w-full gap-2 px-4 pb-4"):
            style.hint("Optional. Overrides for this trial only, as a JSON object with any of: start, flags, ctx, "
                       "sampler, request, omp. Leave empty to run the profile as it is.")
            changes = ui.textarea("Changes", placeholder=EXAMPLE).props(
                'autogrow stack-label input-class=mb-mono input-style="min-height: 7rem"').classes(
                "w-full").mark("trial-changes")
    if spec and spec["changes"]:
        changes.value = json.dumps(spec["changes"], ensure_ascii=False)
    with ui.row().classes("items-center gap-4 mt-4"):
        ui.button("Queue trial", icon="playlist_add", on_click=lambda: queue()).mark("trial-queue")
        said = ui.row().classes("items-center gap-3")

    def queue():
        said.clear()
        try:
            arm = json.loads(changes.value) if (changes.value or "").strip() else None
        except ValueError as exc:
            ui.notify(f"changes are not JSON: {exc}", type="negative")
            return
        try:
            with app.store() as s:
                run_id = trials.enqueue(s, brief.value, profile.value, workflow=flow.value,
                                        models={k: v.value for k, v in step_models.items() if v.value},
                                        changes=arm, ticked=[n for n, box in ticks.items() if box.value],
                                        notes=notes.value or "",
                                        tags=[t.strip() for t in (tags.value or "").split(",") if t.strip()])
        except RunError as exc:
            ui.notify(str(exc), type="negative")
            return
        with said:
            ui.label(f"queued trial run {run_id}").classes("mb-pill positive")
            ui.link("its terminal, once it starts", f"/trials/{run_id}/terminal")
            ui.link("the Queue", "/queue")
