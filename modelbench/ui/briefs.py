"""Briefs and tools: the ideas trials build from, with the gate each is judged by, and the script tools an agent can be
given. A simple form (ticket 21), the full editor with ticket 28: open a brief with its edit link and change every
part of it (prompt, gate, network, links, the system prompt's file and text, the ticked tools, asset paths, and its
workspace, reference and asset files: add, edit as text, remove). Script tools are edited below the briefs (name,
description, the definition the model reads, the files it puts in the workspace)."""

from nicegui import events, ui

from .. import briefs, gates, tools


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


def briefs_page(name: str | None = None):
    ui.label("Briefs").classes("text-h5")
    ui.label("A brief is the idea a trial builds from: a prompt, its references and assets, and the gate that gives "
             "the final verdict. Two workflows on one brief are judged by the same gate.").classes("text-sm")
    listing = ui.column().classes("w-full gap-1")

    def show_list():
        listing.clear()
        with listing:
            for n in briefs.names():
                b = briefs.load(n)
                gate = briefs.gate(b)
                fails = sum(c["level"] == "fail" for c in gate["checks"])
                with ui.row().classes("items-center gap-2"):
                    ui.label(f"{n}: gate {gate['name']} v{gate['version']} ({len(gate['checks'])} checks, {fails} "
                             f"decide), {len(b['references'])} references, {len(b['assets'])} assets, network "
                             f"{'on' if b['network'] else 'off'}").classes("text-sm")
                    ui.link("edit", f"/briefs?name={n}").mark(f"brief-edit-{n}")

    show_list()
    ui.separator()
    current = briefs.load(name) if name and name in briefs.names() else None
    ui.label(f"Edit brief {name}" if current else "New brief").classes("text-h6")
    if current:
        ui.link("new brief instead", "/briefs")
    b = current or {"name": "", "gate": "web-game", "network": False, "links": [], "prompt": "", "system_prompt": None,
                    "tools": [], "asset_paths": {}}
    name_in = ui.input("name", value=b["name"], placeholder="lower-case-with-dashes").mark("brief-name")
    if current:
        name_in.props("readonly")
    gate = ui.select(gates.names(), label="gate", value=b["gate"]).mark("brief-gate")
    network = ui.switch("network on (default off)", value=b["network"])
    links = ui.input("links (one per line)", value="\n".join(b["links"])).props("type=textarea autogrow")
    prompt = ui.textarea("prompt", value=b["prompt"]).classes("w-full").mark("brief-prompt")
    system_name = ui.input("system prompt file (a file in the brief's folder; empty for omp's own)",
                           value=b["system_prompt"] or "", placeholder="SYSTEM.txt").classes("w-96").mark(
        "brief-system-name")
    system_text = ui.textarea("system prompt text", value=(
        briefs.read_text(name, b["system_prompt"]) if current and b["system_prompt"] else "")).classes(
        "w-full").mark("brief-system-text")
    ticked = ui.select(tools.names(), label="tools ticked for its trials", multiple=True, value=b["tools"]).classes(
        "w-96").mark("brief-tools")
    asset_paths = ui.textarea("asset paths (`<asset file> = <path in the workspace>`, one per line)",
                              value=_paths_text(b["asset_paths"])).classes("w-full").mark("brief-asset-paths")
    pending = {"references": {}, "assets": {}}

    def keep(kind):
        async def uploaded(e: events.UploadEventArguments):
            pending[kind][e.file.name] = await e.file.read()
        return uploaded

    with ui.row():
        for kind in briefs.FOLDERS:
            ui.upload(label=kind, multiple=True, auto_upload=True, on_upload=keep(kind))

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

    ui.button("Save brief", on_click=save)

    @ui.refreshable
    def files_view():
        """The brief's files: pick one to edit as text, add a text file, remove one."""
        if not current:
            return
        fresh = briefs.load(name)
        every = [f"{place}/{f}" for place, found in (("workspace", fresh["workspace"]), ("references",
                                                                                         fresh["references"]),
                                                      ("assets", fresh["assets"])) for f in found]
        ui.label("Files of the brief").classes("text-h6")
        pick = ui.select(every, label="file", clearable=True).classes("w-96").mark("brief-file-pick")
        text = ui.textarea("its text").classes("w-full").mark("brief-file-text")
        target = ui.input("path to save (workspace/<path>, references/<file> or assets/<file>)").classes(
            "w-96").mark("brief-file-path")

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
                briefs.save({**briefs.load(name), "name": name}, text_files={target.value.strip(): text.value or ""})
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

        with ui.row():
            ui.button("Save file", on_click=save_file).props("dense no-caps").mark("brief-file-save")
            ui.button("Remove the picked file", on_click=remove_file).props("dense no-caps color=negative").mark(
                "brief-file-remove")

    files_view()
    ui.separator()
    tools_editor()


def tools_editor():
    """Script tools: the library's, edited or made new."""
    ui.label("Tools").classes("text-h6")
    ui.label("A script tool is a file put in the workspace that the agent runs with bash; its definition joins the "
             "prompt. Harness tools are not edited here.").classes("text-sm")
    scripts = [n for n in tools.names() if tools.load(n)["kind"] == "script"]
    state = {"files": {}}
    pick = ui.select(scripts, label="open a tool", clearable=True).classes("w-64").mark("tool-open")
    name = ui.input("name", placeholder="lower-case-with-dashes").classes("w-64").mark("tool-name")
    description = ui.input("description (one line, for the launcher's checklist)").classes("w-full").mark(
        "tool-description")
    definition = ui.textarea("definition (what the model reads about it)").classes("w-full").mark("tool-definition")
    file_name = ui.input("file name").classes("w-64").mark("tool-file-name")
    file_text = ui.textarea("file text").classes("w-full").mark("tool-file-text")
    listed = ui.label().classes("text-sm").mark("tool-files")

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

    with ui.row():
        ui.button("Add or change this file", on_click=add_file).props("dense no-caps").mark("tool-file-add")
        ui.button("Save tool", on_click=save_tool).props("dense no-caps").mark("tool-save")
    show_files()
