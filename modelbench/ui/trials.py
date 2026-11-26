"""The trial launcher (ticket 22): a brief, a workflow and the arm (profile, model per step, changes, the ticked tools),
notes and tags, queued as a trial run. The same call as `modelbench trial`, so both give the same record."""

import json

from nicegui import ui

from .. import app, briefs, tools, trials, workflows
from ..runs import RunError


def trial_launch_page():
    ui.label("New trial").classes("text-h5")
    ui.label("A trial is a brief carried out by a workflow, with its settings: the profile, the model for each step, "
             "changes, and the tools the agent gets. It waits in the Queue like a suite run and opens in its own "
             "terminal when it starts; typing into that terminal marks it intervened.").classes("text-sm")
    with app.store() as s:
        profile_rows = {p["name"]: p for p in s.profiles()}
        model_names = [m["name"] for m in s.models()]
    names = briefs.names()
    brief = ui.select(names, label="brief", value=names[0] if names else None).classes("w-64").mark("trial-brief")
    flow = ui.select(workflows.names(), label="workflow", value="one-session").classes("w-64").mark(
        "trial-workflow")
    profile = ui.select(list(profile_rows), label="profile",
                        value=next(iter(profile_rows), None)).classes("w-64").mark("trial-profile")
    steps_box = ui.column().classes("gap-1")
    step_models = {}

    def show_steps():
        steps_box.clear()
        step_models.clear()
        default = (profile_rows.get(profile.value) or {}).get("model")
        with steps_box:
            for step in workflows.load(flow.value)["steps"]:
                step_models[step["name"]] = ui.select(model_names, label=f"model for step {step['name']}",
                                                      value=default).classes("w-64").mark(
                    f"trial-model-{step['name']}")

    ui.label("Tools: only the ticked ones go into the workspace (the brief's and the workflow's are ticked first)."
             ).classes("text-sm")
    ticks = {}
    for name in tools.names():
        ticks[name] = ui.checkbox(f"{name}: {tools.load(name)['description']}").mark(f"trial-tool-{name}")

    def default_ticks():
        if brief.value and flow.value:
            chosen = trials.default_tools(briefs.load(brief.value), workflows.load(flow.value))
            for name, box in ticks.items():
                box.value = name in chosen

    brief.on_value_change(lambda _: default_ticks())
    flow.on_value_change(lambda _: (show_steps(), default_ticks()))
    profile.on_value_change(lambda _: show_steps())
    show_steps()
    default_ticks()
    changes = ui.textarea("changes (JSON: start, flags, ctx, sampler, request, omp)",
                          placeholder='{"omp": {"compaction": {"enabled": true}}}').classes("w-full").mark(
        "trial-changes")
    notes = ui.textarea("notes").classes("w-full").mark("trial-notes")
    tags = ui.input("tags (comma-separated)").classes("w-64").mark("trial-tags")
    said = ui.column()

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
            ui.label(f"queued trial run {run_id}").classes("text-sm")
            ui.link("its terminal, once it starts", f"/trials/{run_id}/terminal")
            ui.link("the Queue", "/queue")

    ui.button("Queue trial", on_click=queue).mark("trial-queue")
