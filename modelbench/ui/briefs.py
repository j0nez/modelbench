"""Briefs and tools: the ideas trials build from, with the gate each is judged by, and the script tools an agent can be
given. A simple form (ticket 21), the full editor with ticket 28: open a brief with its edit link and change every
part of it (prompt, gate, network, links, the system prompt's file and text, the ticked tools, asset paths, and its
workspace, reference and asset files: add, edit as text, remove). Script tools are edited below the briefs (name,
description, the definition the model reads, the files it puts in the workspace)."""

from nicegui import events, ui

from .. import briefs, gates, tools
from . import style

GROW = 'autogrow input-style="min-height: 4rem"'  # a textarea that grows, four rows to start
TALL = 'autogrow input-style="min-height: 6rem"'
CODE = GROW + " input-class=mb-mono"

CSS = """
.mb-upload{width:100%}
.mb-upload .q-uploader__header{background:var(--surface-2);color:var(--text)}
.mb-upload .q-uploader__list{min-height:44px;background:var(--sunken)}
"""


def _paths_text(paths):
    return "\n".join(f"{k} = {v}" for k, v in (paths or {}).items())


def _paths_of(text):
    out = {}
    for line in (text or "").splitlines():
        if line.strip():
            key, sep, value = line.partition("=")
            if not sep or not key.strip() or not value.strip():
                raise ValueError(f"asset path {line!r}: write `<asset file> = <path in the workspace>`")
            out[key.strip()] = value.strip()
    return out


def _title(text, hint=None):
    ui.label(text).classes("mb-ctitle")
    if hint:
        style.hint(hint)


def briefs_page(name: str | None = None):
    ui.add_css(CSS)
    with ui.column().classes("mb-page"):
        _briefs(name)


def _briefs(name):
    current = briefs.load(name) if name and name in briefs.names() else None
    with style.header("Briefs", "A brief is what a trial builds: a prompt, its files, and the gate that gives the "
                      "verdict. Two workflows on one brief are judged by the same gate."):
        if current:
            ui.button("New brief", icon="add", on_click=lambda: ui.navigate.to("/briefs"))
    style.section("Library")
    listing = ui.column().classes("mb-card mb-rows")

    def show_list():
        listing.clear()
        with listing:
            if not briefs.names():
                with ui.element("div").classes("p-4"):
                    style.empty("lightbulb", "No brief yet. Make one with the form below.")
            for n in briefs.names():
                b = briefs.load(n)
                gate = briefs.gate(b)
                fails = sum(c["level"] == "fail" for c in gate["checks"])
                with ui.element("div").classes("mb-row" + (" on" if n == name else "")):
                    ui.label(n).classes("name")
                    ui.label(f"gate {gate['name']} v{gate['version']} · {len(gate['checks'])} checks, {fails} "
                             f"decide · {len(b['references'])} references · {len(b['assets'])} assets").classes(
                        "meta").tooltip("A deciding check fails the gate when it fails; the others are reported only")
                    style.pill("network on" if b["network"] else "network off",
                               "warning" if b["network"] else "grey")
                    with ui.element("div").classes("acts"):
                        ui.link("Edit", f"/briefs?name={n}").classes("mb-more").mark(f"brief-edit-{n}")

    show_list()
    style.section(f"Edit brief {name}" if current else "New brief")
    b = current or {"name": "", "gate": "web-game", "network": False, "links": [], "prompt": "", "system_prompt": None,
                    "tools": [], "asset_paths": {}}
    with ui.element("div").classes("mb-cards2"):
        with style.card():
            _title("Brief", "Its name, the gate that judges the result, and whether the agent may reach the internet.")
            with ui.row().classes("w-full no-wrap gap-3"):
                name_in = ui.input("Name", value=b["name"], placeholder="lower-case-with-dashes").classes(
                    "flex-1 min-w-0").mark("brief-name")
                if current:
                    name_in.props("readonly")
                gate = ui.select(gates.names(), label="Gate", value=b["gate"]).classes("flex-1 min-w-0").mark(
                    "brief-gate")
            network = ui.switch("Network on (default off)", value=b["network"])
            links = ui.textarea("Links", value="\n".join(b["links"]), placeholder="one per line").props(
                "autogrow").classes("w-full")
        with style.card():
            _title("Tools and assets", "Tools ticked here start ticked for its trials. Assets (libraries such as "
                   "three.js) are copied into the workspace; references are files the agent may read.")
            ticked = ui.select(tools.names(), label="Tools ticked for its trials", multiple=True,
                               value=b["tools"]).props("use-chips").classes("w-full").mark("brief-tools")
            asset_paths = ui.textarea("Asset paths", value=_paths_text(b["asset_paths"]),
                                      placeholder="three.module.js = lib/three.module.js").props(
                "autogrow stack-label").classes("w-full").mark("brief-asset-paths").tooltip(
                "One per line: <asset file> = <path in the workspace>. An asset not listed goes to assets/<name>.")
    style.section("Prompt")
    with style.card():
        prompt = ui.textarea("Prompt", value=b["prompt"], placeholder="What the agent should build").props(
            TALL).classes("w-full").style("max-height: 28rem; overflow: auto").mark("brief-prompt")
        system_name = ui.input("System prompt file", value=b["system_prompt"] or "", placeholder="SYSTEM.txt").classes(
            "w-full").style("max-width: 28rem").mark("brief-system-name")
        system_name.props["hint"] = "A file in the brief's folder; leave empty for omp's own system prompt"
        system_text = ui.textarea("System prompt text", value=(
            briefs.read_text(name, b["system_prompt"]) if current and b["system_prompt"] else "")).props(
            GROW).classes("w-full").style("max-height: 28rem; overflow: auto").mark("brief-system-text")
    pending = {"references": {}, "assets": {}}

    def keep(kind):
        async def uploaded(e: events.UploadEventArguments):
            pending[kind][e.file.name] = await e.file.read()
        return uploaded

    style.section("Upload files")
    with style.card():
        style.hint("Files picked here are added when you save the brief.")
        with ui.element("div").classes("mb-cards2"):
            for kind in briefs.FOLDERS:
                ui.upload(label=kind.capitalize(), multiple=True, auto_upload=True, on_upload=keep(kind)).props(
                    "flat bordered").classes("mb-upload")

    def save():
        text_files = {}
        if system_name.value.strip():
            text_files[system_name.value.strip()] = system_text.value or ""
        try:
            data = {"name": name_in.value.strip(), "gate": gate.value, "network": network.value,
                    "links": [s.strip() for s in (links.value or "").splitlines()], "prompt": prompt.value or "",
                    "system_prompt": system_name.value.strip() or None, "tools": list(ticked.value or []),
                    "asset_paths": _paths_of(asset_paths.value)}
            if current and current.get("gate_version") is not None and current["gate"] == gate.value:
                data["gate_version"] = current["gate_version"]
            briefs.save(data, files=pending, text_files=text_files)
        except (ValueError, KeyError) as e:
            ui.notify(str(e), type="negative")
            return
        ui.notify(f"saved brief {name_in.value.strip()}")
        show_list()
        if current:
            files_view.refresh()

    ui.button("Save brief", icon="save", on_click=save).classes("mt-4")

    @ui.refreshable
    def files_view():
        """The brief's files: pick one to edit as text, add a text file, remove one."""
        if not current:
            return
        fresh = briefs.load(name)
        every = [f"{place}/{f}" for place, found in (("workspace", fresh["workspace"]), ("references",
                                                                                         fresh["references"]),
                                                      ("assets", fresh["assets"])) for f in found]
        style.section("Files of the brief")
        with style.card():
            style.hint("Pick a file to edit it as text, or give a new path to add one. Workspace files are where the "
                       "agent starts; references and assets are described above.")
            with ui.row().classes("w-full gap-3"):
                pick = ui.select(every, label="File", clearable=True).classes("flex-1 min-w-0").style(
                    "max-width: 28rem").mark("brief-file-pick")
                target = ui.input("Path to save", placeholder="workspace/<path>, references/<file> or "
                                  "assets/<file>").classes("flex-1 min-w-0").style("max-width: 28rem").mark(
                    "brief-file-path")
            text = ui.textarea("Its text").props(CODE).classes("w-full").style(
                "max-height: 28rem; overflow: auto").mark("brief-file-text")

            def load_it(e):
                if not e.value:
                    return
                target.value = e.value
                try:
                    text.value = briefs.read_text(name, e.value)
                except ValueError as exc:
                    text.value = ""
                    ui.notify(str(exc), type="warning")

            pick.on_value_change(load_it)

            def save_file():
                try:
                    briefs.save({**briefs.load(name), "name": name},
                                text_files={target.value.strip(): text.value or ""})
                except (ValueError, KeyError) as exc:
                    ui.notify(str(exc), type="negative")
                    return
                ui.notify(f"saved {target.value.strip()}")
                files_view.refresh()

            def remove_file():
                try:
                    briefs.remove(name, pick.value)
                except (ValueError, KeyError, TypeError) as exc:
                    ui.notify(str(exc), type="negative")
                    return
                ui.notify(f"removed {pick.value}")
                files_view.refresh()
                show_list()

            with ui.row().classes("gap-2"):
                ui.button("Save file", icon="save", on_click=save_file, color=None).props("outline").mark(
                    "brief-file-save")
                ui.button("Remove the picked file", icon="delete", on_click=remove_file, color=None).props(
                    "flat text-color=negative").mark("brief-file-remove")

    files_view()
    tools_editor()


def tools_editor():
    """Script tools: the library's, edited or made new."""
    style.section("Script tools")
    scripts = [n for n in tools.names() if tools.load(n)["kind"] == "script"]
    state = {"files": {}}
    with style.card():
        style.hint("A script tool is a file put in the workspace that the agent runs with bash; its definition joins "
                   "the prompt. Harness tools are not edited here.")
        with ui.row().classes("w-full gap-3"):
            pick = ui.select(scripts, label="Open a tool", clearable=True).classes("w-64").mark("tool-open")
            name = ui.input("Name", placeholder="lower-case-with-dashes").classes("w-64").mark("tool-name")
        description = ui.input("Description", placeholder="one line, shown in the launcher's tool list").classes(
            "w-full").mark("tool-description")
        definition = ui.textarea("Definition", placeholder="What the model reads about it").props(
            GROW).classes(
            "w-full").mark("tool-definition")
        ui.label("Its files").classes("mb-ctitle mt-2")
        listed = ui.label().classes("mb-small").mark("tool-files")
        file_name = ui.input("File name", placeholder="tool.mjs").classes("w-64").mark("tool-file-name")
        file_text = ui.textarea("File text").props(CODE).classes("w-full").mark(
            "tool-file-text")

    def show_files():
        listed.text = "files: " + (", ".join(state["files"]) or "none yet")

    def open_tool(e):
        if not e.value:
            return
        t = tools.load(e.value)
        name.value, description.value, definition.value = t["name"], t.get("description", ""), t.get(
            "definition", "")
        state["files"] = {f: (t["folder"] / f).read_text(encoding="utf-8") for f in t.get("files", [])}
        show_files()

    pick.on_value_change(open_tool)

    def add_file():
        if not file_name.value.strip():
            ui.notify("give the file a name", type="warning")
            return
        state["files"][file_name.value.strip()] = file_text.value or ""
        show_files()

    def save_tool():
        try:
            saved = tools.save_script(name.value.strip(), description.value or "", definition.value or "",
                                      state["files"])
        except (ValueError, KeyError) as exc:
            ui.notify(str(exc), type="negative")
            return
        ui.notify(f"saved tool {saved['name']}")

    with ui.row().classes("gap-2 mt-3"):
        ui.button("Add or change this file", icon="note_add", on_click=add_file, color=None).props("outline").mark(
            "tool-file-add")
        ui.button("Save tool", icon="save", on_click=save_tool).mark("tool-save")
    show_files()
