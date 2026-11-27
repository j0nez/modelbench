"""The workflow editor (benchmarking ticket 28): a workflow as a list of steps, made without touching a folder. It
writes the same `workflow.toml` the trial launcher and `modelbench trial` read (`workflows.save`, a new version each
time); opening a workflow with `?name=` fills the form in from its file.

Step kinds: a session (prompt, omp tools, turn budget, stop condition) and a loop (a body of sessions, an optional
first-round session, the task file and the stop conditions). A goal session (`omp-session`, ticket 22) is shown by its
goal and kept as it is."""

from nicegui import ui

from .. import tools, workflows

STOPS = workflows.STOPS


def _whole(value):
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def draft_session(step=None):
    step = step or {}
    return {"name": step.get("name", ""), "prompt": step.get("prompt", ""),
            "tools": ",".join(step.get("tools", workflows.DEFAULT_TOOLS)), "max_turns": step.get("max_turns", 0),
            "stop": step.get("stop", "turn")}


def draft_of(workflow):
    """The editor's form state for a workflow as `workflows.load` gives it."""
    steps = []
    for step in workflow["steps"]:
        if step["kind"] == "omp-session":
            steps.append({"kind": "omp-session", "name": step["name"], "goal": step["goal"]})
        elif step["kind"] == "session":
            steps.append({"kind": "session", **draft_session(step)})
        else:
            until = {c["kind"]: c for c in step["until"]}
            steps.append({"kind": "loop", "name": step["name"], "task_file": step.get("task_file", ""),
                          "first_name": step.get("first_name", "plan") if step.get("first_prompt") else "plan",
                          "first_prompt": step.get("first_prompt", ""),
                          "first_while_missing": step.get("first_while_missing", ""),
                          "sessions": until.get("sessions", {}).get("n", 0), "no_open": "no-open" in until,
                          "no_commit": until.get("no-commit", {}).get("n", 0), "gate": "gate" in until,
                          "body": [draft_session(s) for s in step["body"]]})
    return {"name": workflow["name"], "description": workflow.get("description", ""),
            "time_limit_s": workflow.get("time_limit_s", 0), "tools": list(workflow.get("tools", [])),
            "env": " ".join(f"{k}={v}" for k, v in workflow.get("env", {}).items()), "steps": steps}


def _session_of(d):
    return {"name": d["name"].strip(), "kind": "session", "prompt": d["prompt"], "stop": d["stop"],
            "tools": [t.strip() for t in d["tools"].split(",") if t.strip()], "max_turns": _whole(d["max_turns"])}


def workflow_of(draft):
    """The workflow dict the form describes (not yet validated: `workflows.save` does that)."""
    steps = []
    for d in draft["steps"]:
        if d["kind"] == "omp-session":
            steps.append({"name": d["name"].strip(), "kind": "omp-session", "goal": d["goal"]})
        elif d["kind"] == "session":
            steps.append(_session_of(d))
        else:
            until = []
            if _whole(d["sessions"]):
                until.append({"kind": "sessions", "n": _whole(d["sessions"])})
            if d["no_open"]:
                until.append({"kind": "no-open"})
            if _whole(d["no_commit"]):
                until.append({"kind": "no-commit", "n": _whole(d["no_commit"])})
            if d["gate"]:
                until.append({"kind": "gate"})
            step = {"name": d["name"].strip(), "kind": "loop", "until": until,
                    "body": [_session_of(s) for s in d["body"]]}
            if d["task_file"].strip():
                step["task_file"] = d["task_file"].strip()
            if d["first_prompt"].strip():
                step.update(first_name=d["first_name"].strip() or "first", first_prompt=d["first_prompt"])
                if d["first_while_missing"].strip():
                    step["first_while_missing"] = d["first_while_missing"].strip()
            steps.append(step)
    workflow = {"name": draft["name"].strip(), "description": draft["description"], "tools": draft["tools"],
                "time_limit_s": _whole(draft["time_limit_s"]), "steps": steps}
    env = {}
    for word in draft.get("env", "").split():
        key, eq, value = word.partition("=")
        if not eq:
            raise ValueError(f"environment: {word!r} is not NAME=value")
        env[key] = value
    if env:
        workflow["env"] = env
    return workflow


def workflows_page(name: str | None = None):
    ui.label("Workflows").classes("text-h5")
    ui.label("A workflow is the steps from an idea to the end product: sessions of omp, and loops that repeat "
             "sessions until a condition holds. Saving writes a new version of its file; a trial keeps the copy it "
             "ran with.").classes("text-sm")
    existing = workflows.names()
    with ui.row().classes("items-end gap-2"):
        ui.select(existing, label="open a workflow", value=name, clearable=True,
                  on_change=lambda e: ui.navigate.to(f"/workflows?name={e.value}") if e.value and e.value != name
                  else None).classes("w-64").mark("wf-open")
        ui.link("new workflow", "/workflows")
    try:
        draft = draft_of(workflows.load(name)) if name else {
            "name": "", "description": "", "time_limit_s": 0, "tools": [], "env": "", "steps": []}
    except (KeyError, ValueError) as exc:
        ui.label(f"Cannot open {name}: {exc}").classes("text-sm text-negative")
        return

    def bind(widget, target, key, cast=None):
        widget.on_value_change(lambda e: target.__setitem__(key, cast(e.value) if cast else e.value))
        return widget

    bind(ui.input("name", value=draft["name"], placeholder="lower-case-with-dashes").classes("w-64").mark("wf-name"),
         draft, "name")
    bind(ui.input("description", value=draft["description"]).classes("w-full").mark("wf-description"), draft,
         "description")
    bind(ui.number("time limit in seconds of running time (0: none; paused time does not count)",
                   value=draft["time_limit_s"], min=0, precision=0).classes("w-96").mark("wf-time-limit"),
         draft, "time_limit_s", _whole)
    bind(ui.input("environment for omp (NAME=value, separated by spaces; deep-game: PI_EDIT_VARIANT=replace)",
                  value=draft["env"]).classes("w-full").mark("wf-env"), draft, "env")
    bind(ui.select(tools.names(), label="tools every trial of it gets ticked", multiple=True, value=draft["tools"])
         .classes("w-96").mark("wf-tools"), draft, "tools", list)

    def session_form(d, prefix, remove=None):
        with ui.column().classes("w-full gap-1 border p-2"):
            bind(ui.input("session name", value=d["name"]).classes("w-48").mark(f"{prefix}-name"), d, "name")
            bind(ui.textarea("prompt (the first message; {task} is the round's next open task, {n} the number)",
                             value=d["prompt"]).classes("w-full").mark(f"{prefix}-prompt"), d, "prompt")
            with ui.row().classes("items-end gap-2"):
                bind(ui.input("omp tools (comma-separated)", value=d["tools"]).classes("w-64").mark(
                    f"{prefix}-tools"), d, "tools")
                bind(ui.number("turn budget (assistant messages, 0: none)", value=d["max_turns"], min=0,
                               precision=0).classes("w-64").mark(f"{prefix}-max-turns"), d, "max_turns", _whole)
                bind(ui.select(list(STOPS), label="stop condition", value=d["stop"]).classes("w-40").mark(
                    f"{prefix}-stop"), d, "stop")
                if remove:
                    ui.button("remove session", on_click=remove).props("flat dense no-caps")

    @ui.refreshable
    def steps_view():
        for i, d in enumerate(draft["steps"]):
            with ui.card().classes("w-full"):
                with ui.row().classes("items-center gap-2"):
                    ui.label(f"Step {i + 1}: {d['kind']}").classes("text-h6")
                    ui.button("remove step", on_click=lambda _, i=i: (draft["steps"].pop(i), steps_view.refresh())
                              ).props("flat dense no-caps")
                    ui.button("move up", on_click=lambda _, i=i: (
                        draft["steps"].insert(i - 1, draft["steps"].pop(i)), steps_view.refresh()) if i else None
                              ).props("flat dense no-caps")
                p = f"wf-step-{i}"
                if d["kind"] == "omp-session":
                    bind(ui.input("name", value=d["name"]).mark(f"{p}-name"), d, "name")
                    bind(ui.textarea("goal", value=d["goal"]).classes("w-full").mark(f"{p}-goal"), d, "goal")
                elif d["kind"] == "session":
                    session_form(d, p)
                else:
                    bind(ui.input("loop name", value=d["name"]).classes("w-48").mark(f"{p}-name"), d, "name")
                    bind(ui.input("task file in the workspace (its `- [ ] <id>` lines are the open tasks)",
                                  value=d["task_file"], placeholder="docs/TASKS.md").classes("w-96").mark(
                        f"{p}-task-file"), d, "task_file")
                    with ui.row().classes("items-end gap-2"):
                        bind(ui.input("first session's name", value=d["first_name"]).classes("w-48").mark(
                            f"{p}-first-name"), d, "first_name")
                        bind(ui.input("run it in every round while this workspace file is missing (empty: first round "
                                      "only)", value=d["first_while_missing"], placeholder="docs/DESIGN.md").classes(
                            "w-96").mark(f"{p}-first-while-missing"), d, "first_while_missing")
                    bind(ui.textarea("first-round prompt (one session in place of the first round; leave empty for "
                                     "none)", value=d["first_prompt"]).classes("w-full").mark(
                        f"{p}-first-prompt"), d, "first_prompt")
                    ui.label("Stop when any of these holds (0 or unticked: not used)").classes("text-sm")
                    with ui.row().classes("items-end gap-4"):
                        bind(ui.number("N sessions", value=d["sessions"], min=0, precision=0).classes("w-32").mark(
                            f"{p}-until-sessions"), d, "sessions", _whole)
                        bind(ui.checkbox("no open task left", value=d["no_open"]).mark(f"{p}-until-no-open"), d,
                             "no_open")
                        bind(ui.number("K sessions in a row with no commit", value=d["no_commit"], min=0,
                                       precision=0).classes("w-64").mark(f"{p}-until-no-commit"), d, "no_commit",
                             _whole)
                        bind(ui.checkbox("the gate passes", value=d["gate"]).mark(f"{p}-until-gate"), d, "gate")
                    ui.label("Body: the sessions of each round, in order").classes("text-sm font-bold")
                    for j, s in enumerate(d["body"]):
                        session_form(s, f"{p}-{j}", remove=lambda _, d=d, j=j: (d["body"].pop(j), steps_view.refresh()))
                    ui.button("add session to the body", on_click=lambda _, d=d: (
                        d["body"].append(draft_session()), steps_view.refresh())).props("dense no-caps").mark(
                        f"{p}-add-session")

    steps_view()
    with ui.row().classes("gap-2"):
        ui.button("Add session step", on_click=lambda: (
            draft["steps"].append({"kind": "session", **draft_session()}), steps_view.refresh())).props(
            "dense no-caps").mark("wf-add-session")
        ui.button("Add loop step", on_click=lambda: (
            draft["steps"].append({"kind": "loop", "name": "", "task_file": "", "first_name": "plan",
                                   "first_prompt": "", "first_while_missing": "", "sessions": 0,
                                   "no_open": False, "no_commit": 0,
                                   "gate": False, "body": []}), steps_view.refresh())).props(
            "dense no-caps").mark("wf-add-loop")

    def save():
        try:
            saved = workflows.save(workflow_of(draft))
        except (ValueError, KeyError) as exc:
            ui.notify(str(exc), type="negative")
            return
        ui.notify(f"saved workflow {saved['name']} (version {saved['version']})", type="positive")
        said.text = f"saved workflow {saved['name']} (version {saved['version']})"

    ui.button("Save workflow", on_click=save).mark("wf-save")
    said = ui.label().classes("text-sm").mark("wf-said")
