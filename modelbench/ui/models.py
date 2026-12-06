"""Models and servers: the files to load and the servers that load them. One page with two tabs ("Models &
servers") or two pages, as the models_layout setting says; /servers opens the Servers tab in one-page mode."""

import asyncio
from collections import Counter
from urllib.parse import quote

from nicegui import run, ui

from .. import app, profiles, views
from ..procs import Busy
from ..runs import ADAPTERS
from .shared import SESSIONS, _int, _notify_error, _other_servers, models_layout, start_dialog

MODELS_ABOUT = "The GGUF files modelbench knows."
SERVERS_ABOUT = "The programs that serve models: paths, ports and their own flags."


def pick_file(title, pattern="GGUF models\0*.gguf\0All files\0*.*\0"):
    """Windows' own open-file dialog (this app runs on the PC it serves): the chosen path, or None."""
    import win32con
    import win32gui
    try:
        return win32gui.GetOpenFileNameW(Filter=pattern, Title=title, Flags=win32con.OFN_FILEMUSTEXIST)[0]
    except win32gui.error:
        return None  # cancelled


def models_page(tab: str = "models"):
    """Models, or in one-page mode Models & servers with the tab `tab` open."""
    if models_layout() == "two":
        ui.label("Models").classes("text-xl")
        ui.label(MODELS_ABOUT).classes("text-sm text-gray-500")
        _models()
        return
    with app.store() as s:
        n_models, n_servers = len(s.models()), len(s.servers())
    ui.label("Models & servers").classes("text-xl")
    ui.label(f"{MODELS_ABOUT} {SERVERS_ABOUT}").classes("text-sm text-gray-500")
    tab = tab if tab in ("models", "servers") else "models"
    with ui.tabs(value=tab).props("dense no-caps align=left").classes("mb-2").mark("models-tabs") as tabs:
        ui.tab("models", f"Models · {n_models}")
        ui.tab("servers", f"Servers · {n_servers}")
    with ui.tab_panels(tabs, value=tab).props("keep-alive").classes("w-full bg-transparent"):
        with ui.tab_panel("models").classes("p-0 gap-4"):
            _models()
        with ui.tab_panel("servers").classes("p-0 gap-4"):
            _servers()


def _models():
    open_start = start_dialog()

    with ui.card().classes("w-full").props("flat bordered"):
        with ui.row().classes("items-end gap-4 w-full"):
            name = ui.input("name").classes("w-48").mark("model-name")
            path = ui.input("GGUF path").classes("flex-grow").mark("model-path")

            async def browse(target=path):
                chosen = await run.io_bound(pick_file, "Choose a GGUF model")
                if chosen:
                    target.value = chosen

            ui.button("Browse…", on_click=browse).props("flat")
            ctx = ui.number("ctx", format="%d").classes("w-28")

        def add():
            if not name.value or not path.value:
                _notify_error("a model needs a name and a path")
                return
            try:
                with app.store() as s:
                    s.add_model(name.value.strip(), path.value.strip().strip('"'), ctx=_int(ctx.value))
            except Exception as exc:  # sqlite3.IntegrityError: the name is taken
                _notify_error(f"not added: {exc}")
                return
            name.value = path.value = ""
            listing.refresh()

        with ui.row():
            ui.button("Add", on_click=add).mark("model-add")

            def import_brain():
                with app.store() as s:
                    source = s.setting("brain_models_json", "D:/brain/scripts/models.json")
                    try:
                        added = s.import_brain_models(source)
                    except (OSError, ValueError, KeyError) as exc:
                        _notify_error(f"{source}: {exc}")
                        return
                ui.notify(f"added {', '.join(added)}" if added else f"nothing new in {source}")
                listing.refresh()

            ui.button("Import the brain's models.json", on_click=import_brain).props("flat")

    @ui.refreshable
    def listing():
        with app.store() as s:
            models = s.models()
            used = Counter(p["model"] for p in s.profiles())
        for m in models:
            with ui.card().classes("w-full").props("flat bordered"):
                with ui.row().classes("items-center gap-4 w-full"):
                    ui.label(m["name"]).classes("font-bold w-56")
                    size = f"{m['size_bytes'] / 2**30:.2f} GiB" if m["size_bytes"] else "file missing"
                    ui.label(f"{m['quant'] or '-'} · ctx {m['ctx'] or '-'} · {size}")
                    ui.label(f"sha256 {m['sha256'][:12]}…" if m["sha256"] else "not hashed").classes("text-sm")
                    n = used[m["name"]]
                    ui.link(f"{n} profile{'' if n == 1 else 's'}", "/profiles").classes("text-sm")
                    ui.space()
                    ui.button("Start", icon="play_arrow", on_click=lambda m=m: open_start(m["name"])).props(
                        "dense unelevated no-caps").mark(f"{m['name']}-start")
                    ui.button("Test", icon="science",
                              on_click=lambda m=m: ui.navigate.to(f"/queue?model={quote(m['name'])}")).props(
                        "dense flat no-caps").tooltip("Queue a benchmark of this model").mark(f"{m['name']}-test")
                    ui.button("Edit", on_click=lambda m=m: edit(m)).props("flat dense")
                    ui.button("Hash", on_click=lambda m=m: hash_(m)).props("flat dense")
                    ui.button("Remove", on_click=lambda m=m: remove(m)).props("flat dense color=negative")
                ui.label(m["path"]).classes("text-xs text-gray-500")
                if m["notes"]:
                    ui.label(m["notes"]).classes("text-xs")
        if not models:
            ui.label("No models yet.")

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
        with ui.dialog() as dialog, ui.card().classes("w-[48rem]"):
            new_name = ui.input("name", value=m["name"]).classes("w-full")
            with ui.row().classes("w-full items-end"):
                new_path = ui.input("path", value=m["path"]).classes("flex-grow")

                async def browse():
                    chosen = await run.io_bound(pick_file, "Choose a GGUF model")
                    if chosen:
                        new_path.value = chosen

                ui.button("Browse…", on_click=browse).props("flat")
            new_ctx = ui.number("ctx", value=m["ctx"], format="%d")
            notes = ui.textarea("notes", value=m["notes"]).classes("w-full")

            def save():
                try:
                    with app.store() as s:
                        s.update_model(m["name"], name=new_name.value.strip(), path=new_path.value.strip().strip('"'),
                                       ctx=_int(new_ctx.value), notes=notes.value)
                except Exception as exc:
                    _notify_error(f"not saved: {exc}")
                    return
                dialog.close()
                listing.refresh()

            with ui.row():
                ui.button("Save", on_click=save)
                ui.button("Close", on_click=dialog.close).props("flat")
        dialog.open()

    listing()


# servers

KINDS = ["llamacpp", "bmoe-server", "bmoe-cli", "ollama", "lmstudio", "lemonade", "llama-bench", "polystrata",
         "prostrata"]


def servers_page():
    """Servers, or in one-page mode Models & servers with the Servers tab open."""
    if models_layout() == "one":
        models_page("servers")
        return
    ui.label("Servers").classes("text-xl")
    ui.label(SERVERS_ABOUT).classes("text-sm text-gray-500")
    _servers()


def _servers():
    @ui.refreshable
    def others():
        running = _other_servers()
        if not running:
            return
        ui.label("Model servers this app didn't start: it never touches them, and a start is refused while they "
                 "run.").classes("text-warning text-sm")
        for n, pid in running:
            with ui.card().classes("w-full py-2").props("flat bordered").mark("foreign-server"):
                with ui.row().classes("items-center gap-3 w-full"):
                    ui.icon("lock", size="16px")
                    ui.label(n).classes("font-bold")
                    ui.label(f"pid {pid}").classes("text-sm text-gray-500")
                    ui.space()
                    ui.badge("not modelbench's · hands off").props("outline")
    others()
    refusal = ui.label("").classes("text-negative")

    @ui.refreshable
    def listing():
        with app.store() as s:
            servers, models = s.servers(), [m["name"] for m in s.models()]
            saved = s.profiles()
        for srv in servers:
            with ui.card().classes("w-full").props("flat bordered"):
                with ui.row().classes("items-center gap-4 w-full"):
                    ui.label(srv["name"]).classes("font-bold w-40")
                    ui.label(f"{srv['kind']} · " + (f"{srv['host']}:{srv['port']}" if srv["port"] else "runner"))
                    ui.space()
                    ui.button("Edit", on_click=lambda srv=srv: edit(srv)).props("flat dense")
                    ui.button("Remove", on_click=lambda srv=srv: remove(srv)).props("flat dense color=negative")
                ui.label(srv["exe"]).classes("text-xs text-gray-500")
                with ui.row().classes("gap-1 items-center"):
                    for group in views.flag_groups(srv["flags"]):
                        ui.badge(group).props("outline").classes("font-mono")
                    if not srv["flags"]:
                        ui.label("(no flags of its own)").classes("text-xs text-gray-500")
                if srv["kind"] not in ADAPTERS:
                    continue
                session = SESSIONS.by_server.get(srv["name"])
                with ui.row().classes("items-end gap-4"):
                    if session and not session.running:  # the memory guard stopped it
                        ui.label(f"stopped: {session.tripped[1] if session.tripped else 'the server exited'}"
                                 ).classes("text-negative")
                        ui.link(f"run {session.run_id} (log)", f"/run/{session.run_id}")
                        ui.button("Close", on_click=lambda n=srv["name"]: stop(n)).props("flat")
                    elif session:
                        state = "loading" if session.loading else "running"
                        ui.label(f"{state}: {session.model['name']}, pid {session.pid}, "
                                 f"http://{session.launch.host}:{session.launch.port}")
                        ui.link(f"run {session.run_id} (log, telemetry)", f"/run/{session.run_id}")
                        ui.button("Stop", on_click=lambda n=srv["name"]: stop(n)).props("color=negative")
                    else:
                        own = {p["name"]: p for p in saved if p["server"] == srv["name"]}
                        form = {}  # this server's system prompt box, made below the row
                        profile = ui.select({"": "none", **{n: n for n in own}}, label="profile", value="").classes(
                            "w-48").mark(f"profile-{srv['name']}")
                        model = ui.select(models, label="model", with_input=True).classes("w-64").mark(
                            f"model-{srv['name']}")
                        ctx = ui.number("ctx", format="%d").classes("w-28").mark(f"ctx-{srv['name']}")
                        extra = ui.input("extra flags").classes("w-64").mark(f"extra-{srv['name']}")

                        def fill(e, own=own, model=model, ctx=ctx, extra=extra, form=form):  # the profile's values
                            if e.value in own:
                                p = own[e.value]
                                model.value, ctx.value = p["model"], p["ctx"]
                                extra.value = views.flags_text(profiles.flags(p))
                                if "system" in form:
                                    form["system"].value = p["system_prompt"]
                        profile.on_value_change(fill)
                        ui.button("Start", on_click=lambda n=srv["name"], m=model, c=ctx, e=extra, form=form:
                                  start(n, m.value, c.value, e.value, form["system"].value if form else None)
                                  ).mark(f"start-{srv['name']}")
                if session:
                    continue
                if srv["kind"] == "llamacpp":
                    form["system"] = ui.textarea("system prompt: for every client that sends none (through the "
                                                 "model's chat template)").props("autogrow").classes("w-full").mark(
                        f"system-{srv['name']}")
                else:
                    ui.label("A system prompt reaches only modelbench's own requests here (a profile's, in its runs): "
                             "this server has no chat template to carry it to other clients.").classes(
                        "text-xs text-gray-500").mark(f"system-note-{srv['name']}")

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
        with ui.dialog() as dialog, ui.card().classes("w-[48rem]"):
            name = ui.input("name", value=srv["name"]).classes("w-full")
            kind = ui.select(KINDS, label="kind", value=srv["kind"])
            with ui.row().classes("w-full items-end"):
                exe = ui.input("executable", value=srv["exe"]).classes("flex-grow")

                async def browse():
                    chosen = await run.io_bound(pick_file, "Choose the server", "Programs\0*.exe\0All files\0*.*\0")
                    if chosen:
                        exe.value = chosen

                ui.button("Browse…", on_click=browse).props("flat")
            with ui.row():
                host = ui.input("host", value=srv["host"])
                port = ui.number("port (none for a runner)", value=srv["port"], format="%d")
            flags = ui.input("flags at every start", value=views.flags_text(srv["flags"])).classes("w-full font-mono")
            notes = ui.textarea("notes", value=srv["notes"]).classes("w-full")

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

            with ui.row():
                ui.button("Save", on_click=save)
                ui.button("Close", on_click=dialog.close).props("flat")
        dialog.open()

    ui.button("Add a server", on_click=lambda: edit()).props("flat")
    listing()
    ui.timer(5.0, others.refresh)
    ui.timer(5.0, lambda: listing.refresh() if SESSIONS.by_server else None)  # loading -> running, or guard-stopped
