"""Profiles: a server and a model with their start settings, sampler, thinking and system prompt. The list is a
table or cards (the profile_view setting, switched on the page); a profile's page shows its settings, its command
and the runs that used it."""

import time
from urllib.parse import quote

from nicegui import ui

from .. import app, config, gguf, profiles, views
from ..runs import ADAPTERS
from .shared import (
    SESSIONS,
    STATUS_BADGE,
    THINKING,
    _int,
    _notify_error,
    _sampler_inputs,
    _sampler_values,
    _server_state,
    _sweep_form,
    _table_columns,
    command_line,
    start_server,
)

VIEWS = {"table": "Table", "cards": "Cards"}
RUN_COLUMNS = [("id", "#", "left"), ("started", "started", "left"), ("suite", "suite", "left"),
               ("status", "status", "left"), ("server", "server", "left"), ("decode_first", "decode tok/s", "right"),
               ("quality", "quality", "right"), ("took_s", "took", "right")]
PAGE_CSS = """
.mb-ptable{width:100%;border-collapse:collapse;font-size:13px}
.mb-ptable th{text-align:left;font-weight:600;font-size:12px;color:var(--text-3);padding:8px 10px;
  border-bottom:1px solid var(--border)}
.mb-ptable td{padding:8px 10px;border-bottom:1px solid var(--border);vertical-align:middle}
.mb-ptable tr:last-child td{border-bottom:0}
.mb-ptable td.r,.mb-ptable th.r{text-align:right}
.mb-pcards{display:grid;gap:12px;grid-template-columns:repeat(auto-fill,minmax(20rem,1fr))}
.mb-pcmd{font-family:Consolas,monospace;font-size:12px;background:var(--sunken);border:1px solid var(--border);
  border-radius:6px;padding:8px 10px;word-break:break-all}
"""

PROFILES_ABOUT = ("A profile is a server and a model with their start settings, sampler, thinking and system prompt, "
                  "saved to queue again (here, on the Queue page, or `modelbench run SUITE --profile NAME`). A run "
                  "copies the profile's values, so a later edit doesn't change it. Its sampler overrides the suite's "
                  "only where set; the run then says 'sampler: profile X', since suites pin the sampler so that loop "
                  "rates rank models, not samplers. Empty fields keep the server's or the suite's value.")


def _text(value):
    return "" if value is None else str(value)


def _known_values(values, current):
    """A dropdown's options: empty (the default), the known values, and the current one if it isn't among them."""
    options = ["", *(str(v) for v in values)]
    return options + ([str(current)] if current is not None and str(current) not in options else [])


def _copy(name):
    """A copy of the profile under the first free name `name`-copy, -copy2, …: its name, or None (refused)."""
    with app.store() as s:
        new = next(n for n in (f"{name}-copy", *(f"{name}-copy{i}" for i in range(2, 100))) if not s.profile(n))
        try:
            s.copy_profile(name, new)
        except ValueError as exc:
            _notify_error(exc)
            return None
    ui.notify(f"{new} made from {name}: change what differs")
    return new


def _form(after):
    """The page's profile dialog: `edit(name)` (None: a new profile) is today's form, `delete(name)` asks first.
    `after(name)` runs once a change is stored, with the profile's name now (None once deleted)."""
    with ui.dialog() as dialog, ui.card().classes("w-[60rem] max-w-full") as box:  # the page's one, outside the cards
        pass

    def delete(name):
        box.clear()
        with box:
            ui.label(f"Delete the profile {name}?").classes("font-bold")

            def ok():
                try:
                    with app.store() as s:
                        s.delete_profile(name)
                except ValueError as exc:
                    _notify_error(exc)
                    return
                ui.notify(f"{name} deleted")
                dialog.close()
                after(None)
            with ui.row():
                ui.button("OK", on_click=ok).mark("profile-ok")
                ui.button("Cancel", on_click=dialog.close).props("flat")
        dialog.open()

    def edit(name=None):
        with app.store() as s:
            servers = {x["name"]: x["kind"] for x in s.servers() if x["kind"] in ADAPTERS}
            models = {m["name"]: m["path"] for m in s.models()}
            p = s.profile(name) if name else None
        p = p or {"name": "", "server": next(iter(servers), None), "model": None, "ctx": None, "start": {},
                  "flags": [], "sampler": {}, "thinking": "", "system_prompt": "", "notes": ""}
        box.clear()
        with box:
            ui.label(f"Profile {name}" if name else "New profile").classes("font-bold")
            with ui.row().classes("items-end gap-4 w-full"):
                title = ui.input("name", value=p["name"]).classes("w-56").mark("profile-name")
                server = ui.select(list(servers), label="server", value=p["server"]).classes("w-48").mark(
                    "profile-server")
                model = ui.select(list(models), label="model", value=p["model"], with_input=True).classes(
                    "w-64").mark("profile-model")
                ctx = ui.select(_known_values(profiles.ctx_choices(), p["ctx"]), value=_text(p["ctx"]),
                                label="ctx (empty: the model's)", new_value_mode="add-unique").classes("w-48").mark(
                    "profile-ctx")

            def trained_ctx():  # 4k up to the GGUF's trained length
                trained = gguf.trained_ctx(models[model.value]) if model.value in models else None
                ctx.set_options(_known_values(profiles.ctx_choices(trained), _int(ctx.value)), value=ctx.value)
            model.on_value_change(trained_ctx)
            trained_ctx()

            start = {}

            @ui.refreshable
            def start_settings():
                start.clear()
                known = profiles.START.get(servers.get(server.value), {})
                if not known:
                    ui.label("This server takes ctx and extra flags only.").classes("text-sm text-gray-600")
                    return
                ui.label("server start (empty: the server's default)").classes("text-sm mt-2")
                with ui.row().classes("items-end gap-4"):
                    for key, setting in known.items():
                        value = p["start"].get(key)
                        if setting.kind == "switch":
                            field = ui.checkbox(setting.label, value=bool(value))
                        elif setting.kind == "choice":
                            field = ui.select({"": "default", **{v: v for v in setting.values}}, label=setting.label,
                                              value=value or "")
                        else:
                            field = ui.select(_known_values(setting.values, value), value=_text(value),
                                              label=setting.label, new_value_mode="add-unique")
                        start[key] = field.classes("w-56").mark(f"profile-{key}")
            server.on_value_change(start_settings.refresh)
            start_settings()
            flags = ui.input("extra flags", value=views.flags_text(p["flags"])).classes("w-full font-mono").mark(
                "profile-flags")
            knobs = _sampler_inputs("profile", p["sampler"],
                                    "sampler, set over the default sampler (a suite that pins one sends its own)")
            thinking = ui.select({"": "the suite's", **THINKING}, label="thinking", value=p["thinking"]).classes(
                "w-56").mark("profile-thinking")
            system = ui.textarea("system prompt: the first message of every request of a run", value=p["system_prompt"]
                                 ).props("autogrow").classes("w-full").mark("profile-system")
            notes = ui.textarea("notes", value=p["notes"]).props("autogrow").classes("w-full")

            def start_values():
                known = profiles.START.get(servers.get(server.value), {})
                out = {}
                for key, field in start.items():
                    if known[key].kind == "switch":
                        if field.value:
                            out[key] = True
                    elif known[key].kind == "choice":
                        if field.value:
                            out[key] = field.value
                    elif text := str(field.value or "").strip():
                        try:
                            out[key] = int(text)
                        except ValueError:
                            raise ValueError(f"{key}: a whole number, not {text!r}") from None
                return out

            def save():
                new_name = title.value.strip()
                try:
                    values = {"server": server.value, "model": model.value, "ctx": _int(ctx.value),
                              "start": start_values(), "flags": views.parse_flags(flags.value or ""),
                              "sampler": _sampler_values(knobs), "thinking": thinking.value or "",
                              "system_prompt": system.value.strip(), "notes": notes.value}
                    if not values["server"] or not values["model"]:
                        raise ValueError("choose a server and a model")
                    profiles.check({**values, "server_kind": servers[values["server"]]})
                    with app.store() as s:
                        if not name:
                            s.add_profile(new_name, **values)
                        else:
                            if new_name != name:
                                s.rename_profile(name, new_name)
                            s.update_profile(new_name, **values)
                except ValueError as exc:
                    _notify_error(f"not saved: {exc}")
                    return
                ui.notify(f"{new_name} saved")
                dialog.close()
                after(new_name)

            with ui.row():
                ui.button("Save", on_click=save).mark("profile-save")
                ui.button("Close", on_click=dialog.close).props("flat")
        dialog.open()

    return edit, delete


def _actions(name, edit, delete, copy):
    """A profile's buttons: Start, Test (queue a benchmark), Edit, Duplicate, Delete."""
    async def start():
        await start_server(None, None, name)

    ui.button("Start", icon="play_arrow", on_click=start).props("dense unelevated no-caps").mark(f"{name}-start")
    ui.button("Test", icon="science", on_click=lambda: ui.navigate.to(f"/queue?profile={quote(name)}")).props(
        "dense flat no-caps").tooltip("Queue a benchmark with this profile").mark(f"{name}-test")
    for label, icon, act, mark in (("Edit", "edit", edit, "edit"), ("Duplicate", "content_copy", copy, "copy"),
                                   ("Delete", "delete", delete, "delete")):
        ui.button(icon=icon, on_click=lambda act=act: act(name)).props("dense flat round").tooltip(label).mark(
            f"{name}-{mark}")


def _used(use, name):
    """(runs under the profile's name, the day the latest started or 'never')."""
    n, last = use.get(name, (0, None))
    return n, time.strftime("%Y-%m-%d", time.localtime(last)) if last else "never"


def _running(name):
    """The state of a server the app started from this profile, or None."""
    session = SESSIONS.of_profile(name)
    return session and _server_state(session)


def profiles_page():
    """Every profile, as a table or as cards, each with Start, Test, Edit, Duplicate and Delete; then the sweeps."""
    ui.add_css(PAGE_CSS)
    with app.store() as s:
        chosen = s.setting("profile_view", "table")
    view = {"view": chosen if chosen in VIEWS else "table"}
    edit, delete = _form(lambda _name: listing.refresh())

    def copy(name):
        if new := _copy(name):
            listing.refresh()
            edit(new)

    def switch(e):
        view["view"] = e.value
        with app.store() as s:
            s.set_setting("profile_view", e.value)
        listing.refresh()

    def import_brain():
        with app.store() as s:
            models_json = config.setting("brain_models_json", s)
            servers = [x["name"] for x in s.servers() if x["kind"] == "llamacpp"]
        if not servers:
            _notify_error("add a llama.cpp server first")
            return
        try:
            with app.store() as s:
                added = profiles.import_brain(s, models_json, servers[0])
        except (OSError, ValueError, KeyError) as exc:
            _notify_error(f"not imported from {models_json}: {exc}")
            return
        ui.notify(f"added {', '.join(added)} on {servers[0]}: type their sampling values in" if added
                  else "every brain profile is here already")
        listing.refresh()

    with ui.row().classes("w-full items-center gap-2"):
        with ui.column().classes("gap-0"):
            ui.label("Profiles").classes("text-xl")
            ui.label("Saved ways to start a model: server, model, start settings, sampler and system prompt.").classes(
                "text-sm text-gray-500")
        ui.space()
        ui.toggle(VIEWS, value=view["view"], on_change=switch).props("dense no-caps").mark("profile-view")
        ui.button("Import from brain", on_click=import_brain).props("flat no-caps").tooltip(
            "a profile per model of the brain's models.json, with its ctx; type the sampling values in")
        ui.button("New profile", icon="add", on_click=lambda: edit()).props("unelevated no-caps").mark("profile-add")
    with ui.expansion("What a profile is").classes("w-full text-sm"):
        ui.label(PROFILES_ABOUT).classes("text-sm text-gray-600 max-w-[60rem]")

    @ui.refreshable
    def listing():
        with app.store() as s:
            rows, use = s.profiles(), s.profile_use()
        if not rows:
            ui.label("No profiles yet. A profile saves how to start a model, to start or benchmark it in one click."
                     ).classes("text-gray-500")
            return
        if view["view"] == "cards":
            with ui.element("div").classes("mb-pcards w-full").mark("profile-cards"):
                for p in rows:
                    _card(p, use, edit, delete, copy)
            return
        with ui.card().classes("w-full p-0").props("flat bordered"):
            with ui.element("table").classes("mb-ptable").mark("profile-table"):
                with ui.element("thead"), ui.element("tr"):
                    for head, cls in (("Name", ""), ("Model", ""), ("Server", ""), ("ctx", "r"), ("Settings", ""),
                                      ("Runs", "r"), ("Last used", ""), ("", "")):
                        with ui.element("th").classes(cls):
                            ui.label(head)
                with ui.element("tbody"):
                    for p in rows:
                        _row(p, use, edit, delete, copy)

    listing()
    _sweep_form()


def _row(p, use, edit, delete, copy):
    name = p["name"]
    n, when = _used(use, name)
    with ui.element("tr"):
        with ui.element("td"), ui.row().classes("items-center gap-2 no-wrap"):
            ui.link(name, f"/profiles/{quote(name)}").classes("font-bold").mark(f"{name}-open")
            if state := _running(name):
                ui.badge(state).props("outline")
        with ui.element("td"):
            ui.label(p["model"])
        with ui.element("td"):
            ui.label(p["server"])
        with ui.element("td").classes("r"):
            ui.label(f"{p['ctx']:,}" if p["ctx"] else "model's").classes("font-mono")
        with ui.element("td"):
            ui.label(views.flags_text(profiles.flags(p)) or "-").classes(
                "text-xs font-mono text-gray-500 max-w-[22rem] truncate")
        with ui.element("td").classes("r"):
            ui.label(str(n)).classes("font-mono")
        with ui.element("td"):
            ui.label(when).classes("text-gray-500")
        with ui.element("td"), ui.row().classes("items-center gap-1 no-wrap justify-end"):
            _actions(name, edit, delete, copy)


def _card(p, use, edit, delete, copy):
    name = p["name"]
    n, when = _used(use, name)
    with ui.card().classes("w-full gap-2").props("flat bordered"):
        with ui.row().classes("w-full items-center gap-2 no-wrap"):
            ui.link(name, f"/profiles/{quote(name)}").classes("font-bold text-base").mark(f"{name}-open")
            ui.space()
            if state := _running(name):
                ui.badge(state).props("outline")
        ui.label(p["model"]).classes("text-sm text-gray-500")
        with ui.row().classes("items-center gap-2 text-sm"):
            ui.icon("dns", size="16px")
            ui.label(p["server"])
            ui.label(f"· ctx {p['ctx']:,}" if p["ctx"] else "· the model's ctx").classes("text-gray-500")
        with ui.row().classes("gap-1"):
            for group in views.flag_groups(profiles.flags(p)):
                ui.badge(group).props("outline").classes("font-mono")
        if p["system_prompt"]:
            ui.label(f"\u201c{p['system_prompt'][:140]}\u201d").classes("text-xs text-gray-500")
        ui.label(f"{n} run{'' if n == 1 else 's'} · last used {when}").classes("text-xs text-gray-500")
        with ui.row().classes("w-full items-center gap-1 mt-1"):
            _actions(name, edit, delete, copy)


def _facts(pairs):
    """Label and value pairs as a two-column list, or that nothing is set."""
    if not pairs:
        ui.label("server defaults").classes("text-sm text-gray-500")
        return
    with ui.grid(columns="auto 1fr").classes("gap-x-6 gap-y-1 text-sm"):
        for label, value in pairs:
            ui.label(label).classes("text-gray-500")
            ui.label(value).classes("font-mono")


def profile_page(name: str, edit: str = ""):
    """One profile: its start settings, sampling, command, system prompt and the runs that used it; `edit` (the
    query ?edit=1, after Duplicate) opens its form."""
    ui.add_css(PAGE_CSS)
    with app.store() as s:
        p = s.profile(name)
        runs = s.runs(limit=200, profile=name) if p else []
        use = s.profile_use()
    if p is None:
        ui.label(f"No profile named {name}.").classes("text-lg")
        ui.link("All profiles", "/profiles")
        return
    edit_, delete = _form(lambda now: ui.navigate.to(f"/profiles/{quote(now)}" if now else "/profiles"))

    def copy(old):
        if new := _copy(old):
            ui.navigate.to(f"/profiles/{quote(new)}?edit=1")

    n, when = _used(use, name)
    with ui.row().classes("w-full items-center gap-2"):
        with ui.column().classes("gap-0"):
            ui.label(name).classes("text-xl")
            ui.label(f"{p['model']} · {p['server']} · {n} run{'' if n == 1 else 's'} · last used {when}").classes(
                "text-sm text-gray-500")
        ui.space()
        if state := _running(name):
            ui.badge(state).props("outline")
        _actions(name, edit_, delete, copy)

    known = profiles.START.get(p["server_kind"], {})
    with ui.grid(columns="repeat(auto-fit, minmax(22rem, 1fr))").classes("w-full gap-4"):
        with ui.card().classes("gap-2").props("flat bordered"):
            ui.label("Start settings").classes("font-bold")
            _facts([("context", f"{p['ctx']:,}" if p["ctx"] else "the model's"),
                    *((known[k].label if k in known else k, "on" if v is True else str(v))
                      for k, v in p["start"].items()),
                    *([("extra flags", views.flags_text(p["flags"]))] if p["flags"] else [])])
        with ui.card().classes("gap-2").props("flat bordered"):
            ui.label("Sampling").classes("font-bold")
            _facts([("thinking", THINKING.get(p["thinking"], "the suite's")),
                    *((k, str(v)) for k, v in p["sampler"].items())])
    with ui.card().classes("w-full gap-2").props("flat bordered"):
        ui.label("Command").classes("font-bold")
        ui.label(command_line(p["server"], p["model"], name)).classes("mb-pcmd w-full").mark("profile-command")
    with ui.card().classes("w-full gap-2").props("flat bordered"):
        ui.label("System prompt").classes("font-bold")
        ui.label(p["system_prompt"] or "none").classes(
            "text-sm whitespace-pre-wrap" + ("" if p["system_prompt"] else " text-gray-500"))
    if p["notes"]:
        with ui.card().classes("w-full gap-2").props("flat bordered"):
            ui.label("Notes").classes("font-bold")
            ui.label(p["notes"]).classes("text-sm whitespace-pre-wrap")
    with ui.card().classes("w-full gap-2").props("flat bordered"):
        ui.label("Runs with this profile").classes("font-bold")
        if not runs:
            ui.label("None yet: Test queues one.").classes("text-sm text-gray-500")
        else:
            table = ui.table(columns=_table_columns(RUN_COLUMNS), rows=[views.result_row(r) for r in runs],
                             row_key="id", pagination=20).props("flat dense").classes("w-full").mark("profile-runs")
            table.add_slot("body-cell-status", STATUS_BADGE)
            table.on("rowClick", lambda e: ui.navigate.to(f"/run/{e.args[1]['id']}"))
    if edit:
        edit_(name)
