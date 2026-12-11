"""The workflow editor (benchmarking ticket 28): a workflow as a list of steps, made without touching a folder. It
writes the same `workflow.toml` the trial launcher and `modelbench trial` read (`workflows.save`, a new version each
time); opening a workflow with `?name=` fills the form in from its file.

Step kinds: a session (prompt, omp tools, turn budget, stop condition) and a loop (a body of sessions, an optional
first-round session, the task file and the stop conditions). A goal session (`omp-session`, ticket 22) is shown by its
goal and kept as it is."""

from nicegui import ui

from .. import tools, workflows
from . import style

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


CSS = """
.mb-row{flex-wrap:nowrap}
.mb-row .name{white-space:nowrap}
.mb-row .meta{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.mb-step-head{display:flex;align-items:center;gap:8px;width:100%}
.mb-session{border:1px solid var(--border);background:var(--surface-2);border-radius:8px;padding:12px;width:100%}
"""

KINDS = {"session": ("Session", "chat", "One omp session: a prompt, the tools it gets, and when it is over."),
         "loop": ("Loop", "repeat", "Repeats its body of sessions, one round per open task, until a stop condition "
                  "holds."),
         "omp-session": ("Goal session", "flag", "An omp session given a goal (kept as it is).")}


def _hint(widget, text):
    widget.props["hint"] = text
    return widget


def _steps_text(workflow):
    return " → ".join(f"{s['name']} ({KINDS.get(s['kind'], (s['kind'],))[0].lower()})" for s in workflow["steps"])


def workflows_page(name: str | None = None):
    ui.add_css(CSS)
    with ui.column().classes("mb-page"):
        _workflows(name)


def _workflows(name):
    existing = workflows.names()
    with style.header("Workflows", "A workflow is how the agent works through a brief: sessions of omp, and loops "
                      "that repeat sessions until a condition holds."):
        ui.select(existing, label="Open a workflow", value=name, clearable=True,
                  on_change=lambda e: ui.navigate.to(f"/workflows?name={e.value}") if e.value and e.value != name
                  else None).classes("w-56").mark("wf-open")
        if name:
            ui.button("New workflow", icon="add", on_click=lambda: ui.navigate.to("/workflows"))
    style.section("Library")
    with ui.column().classes("mb-card mb-rows"):
        if not existing:
            with ui.element("div").classes("p-4"):
                style.empty("account_tree", "No workflow yet. Make one with the editor below.")
        for n in existing:
            try:
                w = workflows.load(n)
            except (KeyError, ValueError):
                w = {"steps": [], "description": "(cannot be read)"}
            with ui.element("div").classes("mb-row" + (" on" if n == name else "")):
                ui.label(n).classes("name")
                meta = w.get("description") or _steps_text(w)
                ui.label(meta).classes("meta").tooltip(meta)
                style.pill(f"{len(w['steps'])} step" + ("" if len(w["steps"]) == 1 else "s"), "grey")
                with ui.element("div").classes("acts"):
                    ui.link("Edit", f"/workflows?name={n}").classes("mb-more")
    try:
        draft = draft_of(workflows.load(name)) if name else {
            "name": "", "description": "", "time_limit_s": 0, "tools": [], "env": "", "steps": []}
    except (KeyError, ValueError) as exc:
        ui.label(f"Cannot open {name}: {exc}").classes("text-sm text-negative")
        return

    def bind(widget, target, key, cast=None):
        widget.on_value_change(lambda e: target.__setitem__(key, cast(e.value) if cast else e.value))
        return widget

    style.section(f"Edit workflow {name}" if name else "New workflow")
    with style.card():
        style.hint("Saving writes a new version of its file; a trial keeps the copy it ran with.")
        with ui.row().classes("w-full gap-3 no-wrap"):
            bind(ui.input("Name", value=draft["name"], placeholder="lower-case-with-dashes").classes("w-64").mark(
                "wf-name"), draft, "name")
            bind(ui.input("Description", value=draft["description"]).classes("flex-1 min-w-0").mark(
                "wf-description"), draft, "description")
        with ui.row().classes("w-full gap-3 items-start no-wrap"):
            bind(_hint(ui.number("Time limit (s)", value=draft["time_limit_s"], min=0, precision=0),
                       "Running time; 0 for none. Paused time does not count.").classes("w-72").mark(
                "wf-time-limit"), draft, "time_limit_s", _whole)
            bind(_hint(ui.input("Environment for omp", value=draft["env"], placeholder="PI_EDIT_VARIANT=replace"),
                       "NAME=value, separated by spaces").classes("flex-1 min-w-0").mark("wf-env"), draft, "env")
            bind(ui.select(tools.names(), label="Tools every trial of it gets ticked", multiple=True,
                           value=draft["tools"]).props("use-chips").classes("w-72").mark("wf-tools"),
                 draft, "tools", list)

    def session_form(d, prefix, remove=None):
        with ui.column().classes("mb-session gap-3"):
            with ui.row().classes("w-full items-center gap-3 no-wrap"):
                bind(ui.input("Session name", value=d["name"]).classes("w-56").mark(f"{prefix}-name"), d, "name")
                ui.space()
                if remove:
                    ui.button(icon="close", on_click=remove, color=None).props("flat dense round").tooltip(
                        "Remove this session")
            bind(_hint(ui.textarea("Prompt", value=d["prompt"]).props("autogrow"),
                       "The first message. {task} is the round's next open task, {n} its number.").classes(
                "w-full").mark(f"{prefix}-prompt"), d, "prompt")
            with ui.row().classes("w-full items-start gap-3 no-wrap"):
                bind(_hint(ui.input("omp tools", value=d["tools"]), "comma-separated").classes("flex-1 min-w-0").mark(
                    f"{prefix}-tools"), d, "tools")
                bind(_hint(ui.number("Turn budget", value=d["max_turns"], min=0, precision=0),
                           "assistant messages; 0 for none").classes("w-48").mark(f"{prefix}-max-turns"), d,
                     "max_turns", _whole)
                bind(_hint(ui.select(list(STOPS), label="Stop condition", value=d["stop"]),
                           "turn: when a turn ends; goal: when omp says the goal is met").classes("w-56").mark(
                    f"{prefix}-stop"), d, "stop")

    @ui.refreshable
    def steps_view():
        if not draft["steps"]:
            with style.card():
                style.empty("account_tree", "No steps yet. Add a session or a loop below.")
        for i, d in enumerate(draft["steps"]):
            title, icon, about = KINDS.get(d["kind"], (d["kind"], "help", ""))
            with style.card():
                with ui.element("div").classes("mb-step-head"):
                    ui.icon(icon, size="20px").classes("text-primary")
                    ui.label(f"Step {i + 1}: {title}").classes("mb-ctitle")
                    ui.label(about).classes("mb-small min-w-0")
                    ui.space()
                    if i:
                        ui.button(icon="arrow_upward", color=None, on_click=lambda _, i=i: (
                            draft["steps"].insert(i - 1, draft["steps"].pop(i)), steps_view.refresh())).props(
                            "flat dense round").tooltip("Move up")
                    ui.button(icon="delete", color=None, on_click=lambda _, i=i: (
                        draft["steps"].pop(i), steps_view.refresh())).props("flat dense round").tooltip(
                        "Remove this step")
                p = f"wf-step-{i}"
                if d["kind"] == "omp-session":
                    bind(ui.input("Name", value=d["name"]).classes("w-56").mark(f"{p}-name"), d, "name")
                    bind(ui.textarea("Goal", value=d["goal"]).props("autogrow").classes("w-full").mark(f"{p}-goal"),
                         d, "goal")
                elif d["kind"] == "session":
                    session_form(d, p)
                else:
                    with ui.row().classes("w-full items-start gap-3 no-wrap"):
                        bind(ui.input("Loop name", value=d["name"]).classes("w-56").mark(f"{p}-name"), d, "name")
                        bind(_hint(ui.input("Task file", value=d["task_file"], placeholder="docs/TASKS.md"),
                                   "In the workspace; its `- [ ] <id>` lines are the open tasks").classes(
                            "flex-1 min-w-0").mark(f"{p}-task-file"), d, "task_file")
                    ui.label("First round").classes("mb-ctitle mt-2")
                    with ui.row().classes("w-full items-start gap-3 no-wrap"):
                        bind(ui.input("First session's name", value=d["first_name"]).classes("w-56").mark(
                            f"{p}-first-name"), d, "first_name")
                        bind(_hint(ui.input("Repeat while missing", value=d["first_while_missing"],
                                            placeholder="docs/DESIGN.md"),
                                   "Run it in every round while this workspace file is missing; empty: first round "
                                   "only").classes("flex-1 min-w-0").mark(f"{p}-first-while-missing"), d,
                             "first_while_missing")
                    bind(_hint(ui.textarea("First-round prompt", value=d["first_prompt"]).props("autogrow"),
                               "One session in place of the first round; leave empty for none").classes(
                        "w-full").mark(f"{p}-first-prompt"), d, "first_prompt")
                    ui.label("Stop when any of these holds").classes("mb-ctitle mt-2")
                    style.hint("0 or unticked: not used.")
                    with ui.row().classes("items-center gap-4"):
                        bind(ui.number("N sessions", value=d["sessions"], min=0, precision=0).classes("w-32").mark(
                            f"{p}-until-sessions"), d, "sessions", _whole)
                        bind(ui.checkbox("no open task left", value=d["no_open"]).mark(f"{p}-until-no-open"), d,
                             "no_open")
                        bind(ui.number("K sessions in a row with no commit", value=d["no_commit"], min=0,
                                       precision=0).classes("w-64").mark(f"{p}-until-no-commit"), d, "no_commit",
                             _whole)
                        bind(ui.checkbox("the gate passes", value=d["gate"]).mark(f"{p}-until-gate"), d, "gate")
                    ui.label("Body: the sessions of each round, in order").classes("mb-ctitle mt-2")
                    if not d["body"]:
                        style.empty("chat", "No session in the body yet.")
                    for j, s in enumerate(d["body"]):
                        session_form(s, f"{p}-{j}", remove=lambda _, d=d, j=j: (d["body"].pop(j), steps_view.refresh()))
                    ui.button("Add session to the body", icon="add", color=None, on_click=lambda _, d=d: (
                        d["body"].append(draft_session()), steps_view.refresh())).props("outline dense").mark(
                        f"{p}-add-session")

    style.section("Steps")
    with ui.column().classes("w-full gap-3"):
        steps_view()
    with ui.row().classes("w-full items-center gap-2 mt-4"):
        ui.button("Add session step", icon="chat", color=None, on_click=lambda: (
            draft["steps"].append({"kind": "session", **draft_session()}), steps_view.refresh())).props(
            "outline").mark("wf-add-session")
        ui.button("Add loop step", icon="repeat", color=None, on_click=lambda: (
            draft["steps"].append({"kind": "loop", "name": "", "task_file": "", "first_name": "plan",
                                   "first_prompt": "", "first_while_missing": "", "sessions": 0,
                                   "no_open": False, "no_commit": 0,
                                   "gate": False, "body": []}), steps_view.refresh())).props(
            "outline").mark("wf-add-loop")
        ui.space()
        said = ui.label().classes("mb-small").mark("wf-said")
        ui.button("Save workflow", icon="save", on_click=lambda: save()).mark("wf-save")

    def save():
        try:
            saved = workflows.save(workflow_of(draft))
        except (ValueError, KeyError) as exc:
            ui.notify(str(exc), type="negative")
            return
        ui.notify(f"saved workflow {saved['name']} (version {saved['version']})", type="positive")
        said.text = f"saved workflow {saved['name']} (version {saved['version']})"
