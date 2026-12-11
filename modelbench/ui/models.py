"""Models and servers: the files to load and the servers that load them. One page with two tabs ("Models &
servers") or two pages, as the models_layout setting says; /servers opens the Servers tab in one-page mode."""

import asyncio
from collections import Counter
from urllib.parse import quote

from nicegui import run, ui

from .. import app, config, profiles, views
from ..procs import Busy
from ..runs import ADAPTERS
from . import style
from .profiles import TABLE_CSS
from .shared import SESSIONS, _int, _notify_error, _other_servers, models_layout, start_dialog

MODELS_ABOUT = "The GGUF model files modelbench can start and benchmark."
SERVERS_ABOUT = "The programs that load a model and serve it, with their port and the flags they always get."
BOTH_ABOUT = "The model files to test and the server programs that load them."

GLOSSARY = [
    ("Model", "A GGUF file on this PC: one LLM's weights, compressed to a quant (Q4_K_M keeps about 4.5 bits a "
              "weight). Its context (ctx) is how many tokens a start holds at once, unless a profile says otherwise."),
    ("Server", "A program that loads a model and answers over HTTP: llama.cpp's llama-server, bmoe-server, LM Studio, "
               "PolyStrata and others. Its flags go to every start, before a profile's own."),
    ("Runner", "A server without a port, run once per job and gone again: llama-bench, bmoe-cli."),
    ("Profile", "A server and a model saved with their start settings, sampler and system prompt, to start or "
                "benchmark in one click (the Profiles page)."),
    ("Hash", "A SHA-256 of the file, so a result names exactly the file it measured (about a minute per 15 GB)."),
    ("Hands off", "Model servers this app didn't start are listed with a lock: modelbench never stops or benchmarks "
                  "them, and refuses to start one of its own while they run."),
]

KIND_ABOUT = {
    "llamacpp": "llama.cpp's llama-server: an OpenAI-compatible HTTP server",
    "bmoe-server": "bmoe's HTTP server",
    "bmoe-cli": "bmoe's command line: runs once per job",
    "ollama": "Ollama's server",
    "lmstudio": "LM Studio's server, driven through its lms command",
    "lemonade": "the Lemonade server",
    "llama-bench": "llama.cpp's speed benchmark: runs once per job",
    "polystrata": "PolyStrata's server",
    "prostrata": "Pro-Strata's server",
}

PAGE_CSS = TABLE_CSS + """
.mb-tb{width:100%;display:flex;align-items:center;gap:8px;margin:4px 0 10px;flex-wrap:wrap}
.mb-tb .mb-hint{flex:1;min-width:16rem}
.mb-start{width:100%;background:var(--sunken);border:1px solid var(--border);border-radius:7px;padding:10px 12px;
  display:flex;flex-direction:column;gap:8px}
.mb-start .q-field__control{background:var(--field)}
.mb-srv{gap:8px}
.mb-srv .mb-path{max-width:100%}
.mb-foreign-row{border:1px solid color-mix(in srgb,var(--warn) 40%,var(--border));background:color-mix(in srgb,
  var(--warn) 6%,var(--surface));border-radius:8px;padding:8px 12px}
"""


def pick_file(title, pattern="GGUF models\0*.gguf\0All files\0*.*\0"):
    """Windows' own open-file dialog (this app runs on the PC it serves): the chosen path, or None."""
    import win32con
    import win32gui
    try:
        return win32gui.GetOpenFileNameW(Filter=pattern, Title=title, Flags=win32con.OFN_FILEMUSTEXIST)[0]
    except win32gui.error:
        return None  # cancelled


def _about():
    """What a model, a server and a profile are: collapsed, under the page's header."""
    with ui.expansion("How models, servers and profiles fit together", icon="help_outline").classes(
            "w-full mb-about mb-3"):
        style.kv(GLOSSARY)


def _icon_button(icon, tip, on_click, mark=None, colour=None):
    button = ui.button(icon=icon, on_click=on_click, color=None).props(
        "flat dense round size=sm" + (f" text-color={colour}" if colour else "")).tooltip(tip)
    if mark:
        button.mark(mark)
    return button


def _toolbar(text):
    """A tab's own row in one-page mode: what the tab holds, and its actions on the right (returned)."""
    with ui.element("div").classes("mb-tb"):
        style.hint(text)
        actions = ui.row().classes("items-center gap-2 ml-auto")
    return actions


def models_page(tab: str = "models"):
    """Models, or in one-page mode Models & servers with the tab `tab` open."""
    ui.add_css(PAGE_CSS)
    with ui.column().classes("mb-page"):
        if models_layout() == "two":
            actions = style.header("Models", MODELS_ABOUT)
            _about()
            _models(actions)
            return
        with app.store() as s:
            n_models, n_servers = len(s.models()), len(s.servers())
        style.header("Models & servers", BOTH_ABOUT)
        _about()
        tab = tab if tab in ("models", "servers") else "models"
        with ui.tabs(value=tab).props("dense no-caps align=left").classes("w-full").mark("models-tabs") as tabs:
            ui.tab("models", f"Models · {n_models}")
            ui.tab("servers", f"Servers · {n_servers}")
        ui.separator().classes("mb-3")
        with ui.tab_panels(tabs, value=tab).props("keep-alive").classes("w-full bg-transparent"):
            with ui.tab_panel("models").classes("p-0 gap-3"):
                _models(_toolbar(MODELS_ABOUT))
            with ui.tab_panel("servers").classes("p-0 gap-3"):
                _servers(_toolbar(SERVERS_ABOUT))


# models

def _models(actions):
    open_start = start_dialog()

    def import_brain():
        with app.store() as s:
            source = config.setting("brain_models_json", s)
            try:
                added = s.import_brain_models(source)
            except (OSError, ValueError, KeyError) as exc:
                _notify_error(f"{source}: {exc}")
                return
        ui.notify(f"added {', '.join(added)}" if added else f"nothing new in {source}")
        listing.refresh()

    with actions:
        ui.button("Import from brain", icon="download", on_click=import_brain, color=None).props(
            "flat no-caps").tooltip("Add the models the brain's models.json names (the brain_models_json setting) "
                                    "that aren't here yet")
        ui.button("Add model", icon="add", on_click=lambda: edit(None)).props("unelevated no-caps").mark(
            "model-add-open")

    @ui.refreshable
    def listing():
        with app.store() as s:
            models = s.models()
            used = Counter(p["model"] for p in s.profiles())
        with ui.column().classes("mb-card mb-flush gap-0"):
            if not models:
                with ui.element("div").classes("p-4"):
                    style.empty("view_in_ar", "No models yet. Add a GGUF file with Add model.")
                return
            with ui.element("table").classes("mb-ptable").mark("model-table"):
                with ui.element("thead"), ui.element("tr"):
                    for head, cls, tip in (
                            ("Model", "", "The name modelbench knows it by, and the file's path"),
                            ("Quant", "", "How the weights are compressed: Q4_K_M keeps about 4.5 bits a weight, "
                                          "Q8_0 about 8.5. Lower is smaller and faster, and loses some quality"),
                            ("Size", "r", "The file's size on disk; roughly the memory its weights take"),
                            ("Context", "r", "ctx: the tokens a start holds at once (prompt and answer). A profile "
                                             "can set its own"),
                            ("Profiles", "r", "The saved profiles that start this model"),
                            ("Hash", "", "Whether the file's SHA-256 is recorded, so results name the exact file"),
                            ("", "", None)):
                        with ui.element("th").classes(cls):
                            label = ui.label(head)
                            if tip:
                                label.classes("mb-tip").tooltip(tip)
                with ui.element("tbody"):
                    for m in models:
                        _model_row(m, used[m["name"]], open_start, edit, hash_, remove)

    async def hash_(m):
        ui.notify(f"hashing {m['name']} ({(m['size_bytes'] or 0) / 2**30:.1f} GiB: about a minute per 15 GB)")

        def work():
            with app.store() as s:
                return s.hash_model(m["name"])
        try:
            digest = await run.io_bound(work)
        except OSError as exc:
            _notify_error(exc)
            return
        ui.notify(f"{m['name']}: {digest[:16]}…")
        listing.refresh()

    def remove(m):
        try:
            with app.store() as s:
                s.delete_model(m["name"])
        except ValueError as exc:
            _notify_error(exc)
            return
        listing.refresh()

    def edit(m):
        """The model's dialog: a new model (m None) or a change to one."""
        m = m or {"name": "", "path": "", "ctx": None, "notes": ""}
        new = not m["name"]
        with ui.dialog() as dialog, ui.card().classes("w-[44rem] max-w-full gap-3"):
            ui.label("Add a model" if new else f"Model {m['name']}").classes("text-lg font-semibold")
            style.hint("A GGUF file on this PC. The name is how pages, profiles and results refer to it; the "
                       "size and quant are read from the file.")
            name = ui.input("name", value=m["name"]).classes("w-full").mark("model-name")
            with ui.row().classes("w-full items-start gap-2 no-wrap"):
                path = ui.input("GGUF path", value=m["path"]).classes("flex-grow").mark("model-path")

                async def browse():
                    chosen = await run.io_bound(pick_file, "Choose a GGUF model")
                    if chosen:
                        path.value = chosen

                ui.button("Browse…", icon="folder_open", on_click=browse, color=None).props(
                    "outline no-caps").classes("h-10")
            ctx = ui.number("context (ctx)", value=m["ctx"], format="%d").classes("w-56").props(
                'hint="tokens it holds at once"')
            notes = ui.textarea("notes", value=m["notes"]).props("autogrow").classes("w-full")

            def save():
                if not name.value or not path.value:
                    _notify_error("a model needs a name and a path")
                    return
                try:
                    with app.store() as s:
                        if new:
                            s.add_model(name.value.strip(), path.value.strip().strip('"'), ctx=_int(ctx.value),
                                        notes=notes.value or "")
                        else:
                            s.update_model(m["name"], name=name.value.strip(), path=path.value.strip().strip('"'),
                                           ctx=_int(ctx.value), notes=notes.value)
                except Exception as exc:  # sqlite3.IntegrityError: the name is taken
                    _notify_error(f"not {'added' if new else 'saved'}: {exc}")
                    return
                dialog.close()
                listing.refresh()

            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Cancel", on_click=dialog.close, color=None).props("flat no-caps")
                ui.button("Add" if new else "Save", on_click=save).mark("model-add" if new else "model-save")
        dialog.open()

    listing()


def _model_row(m, n, open_start, edit, hash_, remove):
    name = m["name"]
    with ui.element("tr"):
        with ui.element("td").classes("grow"):
            ui.label(name).classes("font-semibold mb-trunc")
            ui.label(m["path"]).classes("mb-small mb-mono mb-trunc").tooltip(m["path"])
            if m["notes"]:
                ui.label(m["notes"]).classes("mb-small mb-trunc").tooltip(m["notes"])
        with ui.element("td"):
            if m["quant"]:
                style.pill(m["quant"], "primary")
            else:
                ui.label("-").classes("mb-small").tooltip("Not read from the file name")
        with ui.element("td").classes("r"):
            if m["size_bytes"]:
                ui.label(f"{m['size_bytes'] / 2**30:.2f} GiB").classes("mb-mono")
            else:
                style.pill("file missing", "negative").tooltip("No file at this path: Edit points it at one")
        with ui.element("td").classes("r"):
            ui.label(f"{m['ctx']:,}" if m["ctx"] else "-").classes("mb-mono")
        with ui.element("td").classes("r"):
            text = f"{n} profile{'' if n == 1 else 's'}"
            if n:
                ui.link(text, "/profiles")
            else:
                ui.label(text).classes("mb-small")
        with ui.element("td"):
            if m["sha256"]:
                style.pill("hashed", "positive").tooltip(f"sha256 {m['sha256']}")
            else:
                style.pill("not hashed", "grey").tooltip("Hash records the file's SHA-256")
        with ui.element("td").classes("act"), ui.row().classes("items-center gap-1 no-wrap justify-end"):
            ui.button("Start", icon="play_arrow", on_click=lambda: open_start(name), color="primary").props(
                "outline dense no-caps").classes("px-2").tooltip("Start a server with this model").mark(
                f"{name}-start")
            _icon_button("science", "Benchmark: open the Queue with this model",
                         lambda: ui.navigate.to(f"/queue?model={quote(name)}"), f"{name}-test")
            _icon_button("edit", "Edit name, path, context and notes", lambda: edit(m), f"{name}-edit")
            _icon_button("fingerprint", "Hash: record the file's SHA-256 (about a minute per 15 GB)",
                         lambda: hash_(m), f"{name}-hash")
            _icon_button("delete", "Remove from modelbench (the file stays on disk)", lambda: remove(m),
                         f"{name}-remove", "negative")


# servers

KINDS = ["llamacpp", "bmoe-server", "bmoe-cli", "ollama", "lmstudio", "lemonade", "llama-bench", "polystrata",
         "prostrata"]


def servers_page():
    """Servers, or in one-page mode Models & servers with the Servers tab open."""
    if models_layout() == "one":
        models_page("servers")
        return
    ui.add_css(PAGE_CSS)
    with ui.column().classes("mb-page"):
        actions = style.header("Servers", SERVERS_ABOUT)
        _about()
        _servers(actions)


def _servers(actions):
    with actions:
        ui.button("Add server", icon="add", on_click=lambda: edit()).props("unelevated no-caps").mark("server-add")

    @ui.refreshable
    def others():
        running = _other_servers()
        if not running:
            return
        with ui.column().classes("w-full gap-2 mb-3"):
            style.hint("Model servers this app didn't start: it never touches them, and a start is refused while "
                       "they run.")
            for n, pid in running:
                with ui.row().classes("mb-foreign-row w-full items-center gap-3 no-wrap").mark("foreign-server"):
                    ui.icon("lock", size="16px").classes("text-[var(--warn)]")
                    ui.label(n).classes("font-semibold")
                    ui.label(f"pid {pid}").classes("mb-small")
                    ui.space()
                    style.pill("not modelbench's · hands off", "warning")
    others()
    refusal = ui.label("").classes("text-negative")
    refusal.bind_visibility_from(refusal, "text")  # no gap while there is nothing to say

    @ui.refreshable
    def listing():
        with app.store() as s:
            servers, models = s.servers(), [m["name"] for m in s.models()]
            saved = s.profiles()
        if not servers:
            with style.card():
                style.empty("dns", "No servers yet. Add server names a program, its port and the flags it always "
                                   "gets.")
        for srv in servers:
            with ui.column().classes("mb-card mb-srv"):
                _server_head(srv, edit, remove)
                if srv["kind"] not in ADAPTERS:
                    continue
                session = SESSIONS.by_server.get(srv["name"])
                if session:
                    _session_row(srv, session, stop)
                    continue
                with ui.element("div").classes("mb-start"):
                    with ui.row().classes("items-center gap-2"):
                        ui.label("Start by hand").classes("mb-lab")
                        ui.label("pick a profile, or a model and its context; benchmarks go through the Queue"
                                 ).classes("mb-small")
                    with ui.row().classes("items-start gap-3 w-full"):
                        own = {p["name"]: p for p in saved if p["server"] == srv["name"]}
                        form = {}  # this server's system prompt box, made below the row
                        profile = ui.select({"": "none", **{n: n for n in own}}, label="profile", value="").classes(
                            "w-48").mark(f"profile-{srv['name']}").tooltip(
                            "A saved profile of this server fills in the rest")
                        model = ui.select(models, label="model", with_input=True).classes("w-64").mark(
                            f"model-{srv['name']}")
                        ctx = ui.number("ctx", format="%d").classes("w-28").mark(f"ctx-{srv['name']}").tooltip(
                            "Context length in tokens; empty: the model's")
                        extra = ui.input("extra flags").classes("flex-grow min-w-[10rem]").props(
                            "input-class=font-mono").mark(f"extra-{srv['name']}").tooltip(
                            "Added after the server's own flags, for this start only")

                        def fill(e, own=own, model=model, ctx=ctx, extra=extra, form=form):  # the profile's values
                            if e.value in own:
                                p = own[e.value]
                                model.value, ctx.value = p["model"], p["ctx"]
                                extra.value = views.flags_text(profiles.flags(p))
                                if "system" in form:
                                    form["system"].value = p["system_prompt"]
                        profile.on_value_change(fill)
                        ui.button("Start", icon="play_arrow",
                                  on_click=lambda n=srv["name"], m=model, c=ctx, e=extra, form=form:
                                  start(n, m.value, c.value, e.value, form["system"].value if form else None)
                                  ).props("unelevated no-caps").classes("h-10").mark(f"start-{srv['name']}")
                    if srv["kind"] == "llamacpp":
                        form["system"] = ui.textarea("system prompt: for every client that sends none (through the "
                                                     "model's chat template)").props("autogrow rows=1").classes(
                            "w-full").mark(f"system-{srv['name']}")
                    else:
                        ui.label("A system prompt reaches only modelbench's own requests here (a profile's, in its "
                                 "runs): this server has no chat template to carry it to other clients.").classes(
                            "mb-small").mark(f"system-note-{srv['name']}")

    async def start(server_name, model_name, ctx, extra, system_prompt=None):
        if not model_name:
            _notify_error("choose a model first")
            return
        refusal.text = ""
        ui.notify(f"starting {server_name} with {model_name}…")
        client = ui.context.client  # the refresh below deletes the Start button this handler runs under
        task = asyncio.create_task(run.io_bound(SESSIONS.start, server_name, model_name, _int(ctx),
                                                views.parse_flags(extra or ""), (system_prompt or "").strip()))
        await asyncio.sleep(0.5)  # registered and loading: the page shows it with its Stop button
        listing.refresh()
        with client:
            try:
                await task
            except Busy as exc:
                refusal.text = f"Not started: {exc}"
            except Exception as exc:
                _notify_error(f"{server_name} did not come up: {exc}")
            listing.refresh()
            others.refresh()

    async def stop(server_name):
        await run.io_bound(SESSIONS.stop, server_name)
        listing.refresh()
        others.refresh()

    def remove(srv):
        try:
            with app.store() as s:
                s.delete_server(srv["name"])
        except ValueError as exc:
            _notify_error(exc)
            return
        listing.refresh()

    def edit(srv=None):
        srv = srv or {"name": "", "kind": "llamacpp", "exe": "", "host": "127.0.0.1", "port": None, "flags": [],
                      "notes": ""}
        with ui.dialog() as dialog, ui.card().classes("w-[48rem] max-w-full gap-3"):
            ui.label(f"Server {srv['name']}" if srv["name"] else "Add a server").classes("text-lg font-semibold")
            style.hint("A program that loads a model: its kind tells modelbench how to start it, talk to it and read "
                       "its log. Leave the port empty for a runner, which runs once per job (llama-bench, bmoe-cli).")
            with ui.row().classes("w-full gap-3 no-wrap"):
                name = ui.input("name", value=srv["name"]).classes("flex-grow")
                kind = ui.select({k: k for k in KINDS}, label="kind", value=srv["kind"]).classes("w-56")
            with ui.row().classes("w-full items-start gap-2 no-wrap"):
                exe = ui.input("executable", value=srv["exe"]).classes("flex-grow").props("input-class=font-mono")

                async def browse():
                    chosen = await run.io_bound(pick_file, "Choose the server", "Programs\0*.exe\0All files\0*.*\0")
                    if chosen:
                        exe.value = chosen

                ui.button("Browse…", icon="folder_open", on_click=browse, color=None).props(
                    "outline no-caps").classes("h-10")
            with ui.row().classes("w-full gap-3 no-wrap"):
                host = ui.input("host", value=srv["host"]).classes("w-56")
                port = ui.number("port (none for a runner)", value=srv["port"], format="%d").classes("w-56")
            flags = ui.input("flags at every start", value=views.flags_text(srv["flags"])).classes(
                "w-full").props("input-class=font-mono").props(
                'hint="as on the command line, e.g. -ngl 99 -fa on; a profile adds its own after these"')
            notes = ui.textarea("notes", value=srv["notes"]).props("autogrow").classes("w-full")

            def save():
                values = {"name": name.value.strip(), "kind": kind.value, "exe": exe.value.strip().strip('"'),
                          "host": host.value.strip(), "port": _int(port.value),
                          "flags": views.parse_flags(flags.value or ""), "notes": notes.value}
                if values["port"] in app.RESERVED_PORTS:
                    _notify_error(f"port {values['port']} is taken by {app.RESERVED_PORTS[values['port']]}")
                    return
                try:
                    with app.store() as s:
                        if srv["name"]:
                            s.update_server(srv["name"], **values)
                        else:
                            s.add_server(values.pop("name"), values.pop("kind"), values.pop("exe"), **values)
                except Exception as exc:
                    _notify_error(f"not saved: {exc}")
                    return
                dialog.close()
                listing.refresh()

            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Cancel", on_click=dialog.close, color=None).props("flat no-caps")
                ui.button("Save", on_click=save).mark("server-save")
        dialog.open()

    listing()
    ui.timer(5.0, others.refresh)
    ui.timer(5.0, lambda: listing.refresh() if SESSIONS.by_server else None)  # loading -> running, or guard-stopped


def _server_head(srv, edit, remove):
    """A server's first lines: name, kind, address, actions; its program; the flags every start gets."""
    runner = not srv["port"]
    with ui.row().classes("w-full items-center gap-2 no-wrap"):
        ui.icon("terminal" if runner else "dns", size="18px").classes("text-[var(--text-3)]")
        ui.label(srv["name"]).classes("text-base font-semibold mb-trunc")
        style.pill(srv["kind"], "primary").tooltip(KIND_ABOUT.get(srv["kind"], srv["kind"]))
        if runner:
            style.pill("runner", "grey").tooltip("No port: runs once per job, then exits")
        else:
            ui.label(f"{srv['host']}:{srv['port']}").classes("mb-mono text-[var(--text-2)]").tooltip(
                "Where it listens: host and port")
        ui.space()
        _icon_button("edit", "Edit path, port, flags and notes", lambda: edit(srv), f"server-{srv['name']}-edit")
        _icon_button("delete", "Remove from modelbench (the program stays on disk)", lambda: remove(srv),
                     f"server-{srv['name']}-remove", "negative")
    if srv["exe"]:
        ui.label(srv["exe"]).classes("mb-small mb-mono mb-trunc mb-path").tooltip(srv["exe"])
    with ui.row().classes("gap-1 items-center w-full"):
        ui.label("flags").classes("mb-lab mb-tip mr-1").tooltip(
            "Passed at every start of this server, before a profile's own flags")
        for group in views.flag_groups(srv["flags"]):
            chip = ui.label(group).classes("mb-chip")
            if len(group) > 40:
                chip.tooltip(group)
        if not srv["flags"]:
            ui.label("none of its own").classes("mb-small")
    if srv["notes"]:
        ui.label(srv["notes"]).classes("mb-small line-clamp-2").tooltip(srv["notes"])


def _session_row(srv, session, stop):
    """A server modelbench started: its state, model, address and run, with Stop (or Close once it stopped)."""
    with ui.element("div").classes("mb-start"):
        with ui.row().classes("items-center gap-3 w-full"):
            if not session.running:  # the memory guard stopped it
                style.pill("stopped", "negative")
                ui.label(session.tripped[1] if session.tripped else "the server exited").classes("text-negative")
                ui.link(f"run {session.run_id} (log)", f"/run/{session.run_id}")
                ui.space()
                ui.button("Close", on_click=lambda n=srv["name"]: stop(n), color=None).props("outline no-caps")
            else:
                state = "loading" if session.loading else "running"
                style.pill(state, "warning" if session.loading else "positive")
                ui.label(session.model["name"]).classes("font-semibold")
                ui.label(f"pid {session.pid}").classes("mb-small")
                ui.label(f"http://{session.launch.host}:{session.launch.port}").classes("mb-mono")
                ui.link(f"run {session.run_id} (log, telemetry)", f"/run/{session.run_id}")
                ui.space()
                ui.button("Stop", icon="stop", on_click=lambda n=srv["name"]: stop(n), color=None).props(
                    "outline no-caps color=negative")
