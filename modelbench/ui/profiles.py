"""Profiles: a server and a model with their start settings, sampler, thinking and system prompt. The list is a
table or cards (the profile_view setting, switched on the page); a profile's page shows its settings, its command
and the runs that used it."""

import time
from urllib.parse import quote

from nicegui import ui

from .. import app, config, gguf, profiles, views
from ..runs import ADAPTERS
from . import style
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
# what the list sorts by: (label, whether its first click sorts descending)
SORTS = {"name": ("Name", False), "model": ("Model", False), "server": ("Server", False), "ctx": ("ctx", True),
         "runs": ("Runs", True), "used": ("Last used", True)}
RUN_COLUMNS = [("id", "#", "left"), ("started", "started", "left"), ("suite", "suite", "left"),
               ("status", "status", "left"), ("server", "server", "left"), ("decode_first", "decode tok/s", "right"),
               ("quality", "quality", "right"), ("took_s", "took", "right")]

# the setup pages' lists (this page's profiles, the Models page's models): a plain table whose cells keep to one line
TABLE_CSS = """
.mb-ptable{width:100%;border-collapse:collapse;font-size:13px}
.mb-ptable th{text-align:left;font-weight:650;font-size:12px;color:var(--text-3);
  padding:9px 12px;border-bottom:1px solid var(--border);white-space:nowrap}
.mb-ptable td{padding:8px 12px;border-bottom:1px solid var(--border);vertical-align:middle;white-space:nowrap}
.mb-ptable tbody tr:hover>td{background:color-mix(in srgb,var(--text) 3%,transparent)}
.mb-ptable tbody tr:last-child td{border-bottom:0}
.mb-ptable td.r,.mb-ptable th.r{text-align:right}
.mb-ptable td.grow{width:60%;max-width:0}
.mb-ptable td.cap .mb-trunc{max-width:13rem}
.mb-ptable .mb-pill{width:max-content}
.mb-card.mb-flush{container-type:inline-size}
@container (max-width:1000px){.mb-ptable .opt{display:none}}
.mb-ptable td.act{width:1%}
.mb-ptable th.sort{cursor:pointer;user-select:none}
.mb-ptable th.sort:hover,.mb-ptable th.on{color:var(--text)}
.mb-ptable .q-btn__content{flex-wrap:nowrap}
.mb-ptable a{text-decoration:none}
.mb-ptable a:hover{text-decoration:underline}
.mb-about .q-item{min-height:40px;font-size:13px;color:var(--text-2)}
.mb-about .mb-kv,.mb-about .mb-hint{padding:2px 16px 14px;max-width:110ch}
.mb-about .mb-kv>.k{font-weight:600;color:var(--text-2)}
.mb-about .mb-kv>.v{font-size:12.5px;color:var(--text-2);line-height:1.55}
"""
PAGE_CSS = TABLE_CSS + """
.mb-pcards{display:grid;gap:12px;grid-template-columns:repeat(auto-fill,minmax(20rem,1fr))}
.mb-pcards .mb-card{gap:8px;padding:14px}
.mb-pcards a{text-decoration:none}
.mb-pcards .q-btn__content{flex-wrap:nowrap}
.mb-pkv .mb-kv>.v{font-family:"Cascadia Mono",Consolas,monospace;font-size:12.5px}
.mb-pgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(22rem,1fr));column-gap:16px;width:100%}
.mb-pgrid>*{min-width:0}
.mb-dlg .mb-lab{margin-top:6px}
.mb-pfilters{display:grid;grid-template-columns:minmax(14rem,1.2fr) repeat(2,minmax(12rem,1fr)) auto;gap:10px;
  align-items:end;width:100%}
@media (max-width:1100px){.mb-pfilters{grid-template-columns:repeat(2,minmax(0,1fr))}}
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
    with ui.dialog() as dialog, ui.card().classes("w-[60rem] max-w-full gap-2 mb-dlg") as box:  # the page's one
        pass

    def delete(name):
        box.clear()
        with box:
            ui.label(f"Delete the profile {name}?").classes("text-lg font-semibold")
            style.hint("Runs that used it keep their own copy of its values. A profile with a queued or running run "
                       "stays.")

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
            with ui.row().classes("w-full justify-end gap-2 mt-2"):
                ui.button("Cancel", on_click=dialog.close, color=None).props("flat no-caps")
                ui.button("Delete", icon="delete", on_click=ok, color="negative").props("unelevated no-caps").mark(
                    "profile-ok")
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
            ui.label(f"Profile {name}" if name else "New profile").classes("text-lg font-semibold")
            style.hint("Empty fields keep the server's or the suite's value. A run copies these values, so a later "
                       "edit doesn't change the runs already made.")
            ui.label("Server and model").classes("mb-lab")
            with ui.row().classes("items-start gap-3 w-full"):
                title = ui.input("name", value=p["name"]).classes("w-56").mark("profile-name")
                server = ui.select(list(servers), label="server", value=p["server"]).classes("w-48").mark(
                    "profile-server")
                model = ui.select(list(models), label="model", value=p["model"], with_input=True).classes(
                    "w-64").mark("profile-model")
                ctx = ui.select(_known_values(profiles.ctx_choices(), p["ctx"]), value=_text(p["ctx"]),
                                label="ctx (empty: the model's)", new_value_mode="add-unique").classes("w-48").mark(
                    "profile-ctx").tooltip("Context length in tokens: up to what the model was trained on")

            def trained_ctx():  # 4k up to the GGUF's trained length
                trained = gguf.trained_ctx(models[model.value]) if model.value in models else None
                ctx.set_options(_known_values(profiles.ctx_choices(trained), _int(ctx.value)), value=ctx.value)
            model.on_value_change(trained_ctx)
            trained_ctx()

            start = {}

            ui.label("Server start").classes("mb-lab")

            @ui.refreshable
            def start_settings():
                start.clear()
                known = profiles.START.get(servers.get(server.value), {})
                if not known:
                    ui.label("This server takes ctx and extra flags only.").classes("mb-small")
                    return
                ui.label("Empty: the server's default.").classes("mb-small")
                with ui.row().classes("items-start gap-3"):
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
            flags = ui.input("extra flags", value=views.flags_text(p["flags"])).classes("w-full").props(
                "input-class=font-mono").mark("profile-flags").props(
                'hint="as on the command line; added after the server\'s own flags"')
            ui.label("Sampling").classes("mb-lab")
            knobs = _sampler_inputs("profile", p["sampler"],
                                    "Set over the default sampler; a suite that pins one sends its own.")
            thinking = ui.select({"": "the suite's", **THINKING}, label="thinking", value=p["thinking"]).classes(
                "w-56").mark("profile-thinking")
            ui.label("Prompt and notes").classes("mb-lab")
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

            with ui.row().classes("w-full justify-end gap-2 mt-2"):
                ui.button("Cancel", on_click=dialog.close, color=None).props("flat no-caps")
                ui.button("Save", on_click=save).mark("profile-save")
        dialog.open()

    return edit, delete


def shown(rows, use, typed="", models=(), servers=(), by="name", desc=False):
    """The profiles the filters keep, sorted by `by` (a SORTS key), ties by name. `typed` keeps the profiles whose
    name, model, server or settings hold every word of it; `models` and `servers`, when given, keep only theirs."""
    words = typed.lower().split()

    def keep(p):
        text = " ".join((p["name"], p["model"], p["server"], views.flags_text(profiles.flags(p)))).lower()
        return (all(w in text for w in words) and (not models or p["model"] in models)
                and (not servers or p["server"] in servers))

    def key(p):
        n, last = use.get(p["name"], (0, None))
        return {"name": p["name"].lower(), "model": p["model"].lower(), "server": p["server"].lower(),
                "ctx": p["ctx"] or 0, "runs": n, "used": last or 0}[by]
    by_name = sorted(filter(keep, rows), key=lambda p: p["name"].lower())
    return sorted(by_name, key=key, reverse=desc)  # a stable sort: equal keys stay in name order


def _actions(name, edit, delete, copy, big=False):
    """A profile's buttons: Start, Test (queue a benchmark), Edit, Duplicate, Delete; `big` on its own page."""
    async def start():
        await start_server(None, None, name)

    ui.button("Start", icon="play_arrow", on_click=start, color="primary").props(
        "unelevated no-caps" if big else "outline dense no-caps").classes("" if big else "px-2").tooltip(
        "Start its server with this profile").mark(f"{name}-start")
    if big:
        ui.button("Test", icon="science", on_click=lambda: ui.navigate.to(f"/queue?profile={quote(name)}"),
                  color=None).props("outline no-caps").tooltip("Queue a benchmark with this profile").mark(
            f"{name}-test")
    else:
        ui.button(icon="science", on_click=lambda: ui.navigate.to(f"/queue?profile={quote(name)}"), color=None).props(
            "flat dense round size=sm").tooltip("Benchmark: queue a test with this profile").mark(f"{name}-test")
    for label, icon, act, mark in (("Edit", "edit", edit, "edit"), ("Duplicate", "content_copy", copy, "copy"),
                                   ("Delete", "delete", delete, "delete")):
        ui.button(icon=icon, on_click=lambda act=act: act(name), color=None).props(
            "flat dense round" + ("" if big else " size=sm") + (" text-color=negative" if mark == "delete" else "")
        ).tooltip(label).mark(f"{name}-{mark}")


def _used(use, name):
    """(runs under the profile's name, the day the latest started or 'never')."""
    n, last = use.get(name, (0, None))
    return n, time.strftime("%Y-%m-%d", time.localtime(last)) if last else "never"


def _running(name):
    """The state of a server the app started from this profile, or None."""
    session = SESSIONS.of_profile(name)
    return session and _server_state(session)


def _state_pill(state):
    style.pill(state, {"ready": "positive", "loading": "warning"}.get(state, "negative"))


def profiles_page():
    """Every profile, as a table or as cards, each with Start, Test, Edit, Duplicate and Delete; then the sweeps."""
    ui.add_css(PAGE_CSS)
    with app.store() as s:
        chosen, order = s.setting("profile_view", "table"), s.setting("profile_sort") or {}
    view = {"view": chosen if chosen in VIEWS else "table"}
    order = {"by": order.get("by") if order.get("by") in SORTS else "name", "desc": bool(order.get("desc"))}
    syncing = {"on": False}  # while the listing prunes a filter's options, its change doesn't refresh again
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

    def sort(by, desc=None):
        """Sort by `by`; `desc` None flips the direction when it already sorts by it, else takes its default."""
        order["desc"] = (not order["desc"] if by == order["by"] else SORTS[by][1]) if desc is None else desc
        order["by"] = by
        with app.store() as s:
            s.set_setting("profile_sort", order)
        sort_in.set_value(by)  # sort_chosen then sees it unchanged
        direction.props(f"icon={'arrow_downward' if order['desc'] else 'arrow_upward'}")
        listing.refresh()

    def sort_chosen(e):
        if e.value != order["by"]:
            sort(e.value, SORTS[e.value][1])

    def refilter():
        if not syncing["on"]:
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

    with ui.column().classes("mb-page"):
        with style.header("Profiles", "Saved ways to start a model, to start or benchmark it in one click."):
            ui.toggle(VIEWS, value=view["view"], on_change=switch).props("dense no-caps").mark("profile-view")
            ui.button("Import from brain", icon="download", on_click=import_brain, color=None).props(
                "flat no-caps").tooltip("A profile per model of the brain's models.json, with its ctx; type the "
                                        "sampling values in")
            ui.button("New profile", icon="add", on_click=lambda: edit()).props("unelevated no-caps").mark(
                "profile-add")
        with ui.expansion("What a profile is", icon="help_outline").classes("w-full mb-about mb-3"):
            style.hint(PROFILES_ABOUT)
        with ui.element("div").classes("mb-pfilters mb-3") as bar:
            search = ui.input("Search", placeholder="name, model, server or a setting").props(
                "clearable").mark("profile-search")
            with search.add_slot("prepend"):
                ui.icon("search", size="18px")
            model_in = ui.select([], label="model", multiple=True, with_input=True).props(
                "use-chips clearable").mark("profile-model")
            server_in = ui.select([], label="server", multiple=True).props("use-chips clearable").mark(
                "profile-server")
            with ui.row().classes("items-end gap-1 no-wrap"):
                sort_in = ui.select({k: label for k, (label, _) in SORTS.items()}, label="sort by",
                                    value=order["by"], on_change=sort_chosen).classes("w-36").mark("profile-sort")
                direction = ui.button(icon="arrow_downward" if order["desc"] else "arrow_upward",
                                      on_click=lambda: sort(order["by"]), color=None).props(
                    "flat round dense").tooltip("Ascending or descending").mark("profile-sort-direction")

        @ui.refreshable
        def listing():
            with app.store() as s:
                every, use = s.profiles(), s.profile_use()
            bar.visible = bool(every)
            syncing["on"] = True
            for select, field in ((model_in, "model"), (server_in, "server")):  # a deleted profile's model goes
                options = sorted({p[field] for p in every}, key=str.lower)
                select.set_options(options, value=[v for v in select.value or () if v in options])
            syncing["on"] = False
            if not every:
                with style.card():
                    style.empty("tune", "No profiles yet. A profile saves how to start a model, to start or "
                                        "benchmark it in one click.")
                return
            rows = shown(every, use, search.value or "", model_in.value or (), server_in.value or (), **order)
            ui.label(f"{len(rows)} of {len(every)} profiles" if len(rows) < len(every)
                     else f"{len(every)} profile{'' if len(every) == 1 else 's'}").classes("mb-small mb-1").mark(
                "profile-count")
            if not rows:
                with style.card():
                    style.empty("filter_alt_off", "No profile matches these filters.")
                return
            if view["view"] == "cards":
                with ui.element("div").classes("mb-pcards w-full").mark("profile-cards"):
                    for p in rows:
                        _card(p, use, edit, delete, copy)
                return
            with ui.column().classes("mb-card mb-flush gap-0"):
                with ui.element("table").classes("mb-ptable").mark("profile-table"):
                    with ui.element("thead"), ui.element("tr"):
                        for head, cls, tip, by in (
                                ("Name", "", None, "name"),
                                ("Model · server", "", "The model it loads and the server that loads it", "model"),
                                ("ctx", "r", "Context length in tokens; the model's own when the profile sets none",
                                 "ctx"),
                                ("Settings", "opt", "Its start settings and extra flags, as on the command line",
                                 None),
                                ("Runs", "r", "Runs queued with this profile", "runs"),
                                ("Last used", "", "The day its latest run started", "used"),
                                ("", "", None, None)):
                            th = ui.element("th").classes(cls)
                            if by:  # a click sorts by it, a second click the other way
                                th.classes("sort" + (" on" if by == order["by"] else "")).on(
                                    "click", lambda by=by: sort(by)).mark(f"profile-th-{by}")
                            with th:
                                label = ui.label(head + (("  ↓" if order["desc"] else "  ↑")
                                                         if by == order["by"] else ""))
                                if tip:
                                    label.classes("mb-tip").tooltip(tip)
                    with ui.element("tbody"):
                        for p in rows:
                            _row(p, use, edit, delete, copy)

        listing()
        for control in (search, model_in, server_in):
            control.on_value_change(refilter)
        _sweep_form()


def _row(p, use, edit, delete, copy):
    name = p["name"]
    n, when = _used(use, name)
    with ui.element("tr"):
        with ui.element("td").classes("cap"), ui.row().classes("items-center gap-2 no-wrap"):
            ui.link(name, f"/profiles/{quote(name)}").classes("font-semibold mb-trunc").mark(f"{name}-open")
            if state := _running(name):
                _state_pill(state)
        with ui.element("td").classes("cap"):
            ui.label(p["model"]).classes("mb-trunc").tooltip(p["model"])
            ui.label(p["server"]).classes("mb-small mb-trunc")
        with ui.element("td").classes("r"):
            ui.label(f"{p['ctx']:,}" if p["ctx"] else "model's").classes("mb-mono")
        with ui.element("td").classes("grow opt"):
            settings = views.flags_text(profiles.flags(p))
            label = ui.label(settings or "-").classes("mb-mono mb-trunc text-[var(--text-2)]")
            if settings:
                label.tooltip(settings)
        with ui.element("td").classes("r"):
            ui.label(str(n)).classes("mb-mono")
        with ui.element("td"):
            ui.label(when).classes("mb-small")
        with ui.element("td").classes("act"), ui.row().classes("items-center gap-1 no-wrap justify-end"):
            _actions(name, edit, delete, copy)


def _card(p, use, edit, delete, copy):
    name = p["name"]
    n, when = _used(use, name)
    with ui.column().classes("mb-card"):
        with ui.row().classes("w-full items-center gap-2 no-wrap"):
            ui.link(name, f"/profiles/{quote(name)}").classes("font-semibold text-base mb-trunc").mark(
                f"{name}-open")
            ui.space()
            if state := _running(name):
                _state_pill(state)
        ui.label(p["model"]).classes("text-[13px] mb-trunc w-full").tooltip(p["model"])
        with ui.row().classes("items-center gap-2 mb-small"):
            ui.icon("dns", size="15px")
            ui.label(p["server"])
            ui.label(f"· ctx {p['ctx']:,}" if p["ctx"] else "· the model's ctx")
        groups = views.flag_groups(profiles.flags(p))
        if groups:
            with ui.row().classes("gap-1 w-full"):
                for group in groups:
                    chip = ui.label(group).classes("mb-chip")
                    if len(group) > 40:
                        chip.tooltip(group)
        if p["system_prompt"]:
            ui.label(f"“{p['system_prompt'][:140]}”").classes("mb-small")
        ui.space()
        ui.label(f"{n} run{'' if n == 1 else 's'} · last used {when}").classes("mb-small")
        with ui.row().classes("w-full items-center gap-1 no-wrap"):
            _actions(name, edit, delete, copy)


def _facts(pairs, none="server defaults"):
    """Label and value pairs as a two-column list, or that nothing is set."""
    if not pairs:
        ui.label(none).classes("mb-small")
        return
    with ui.element("div").classes("mb-pkv"):
        style.kv(pairs)


def profile_page(name: str, edit: str = ""):
    """One profile: its start settings, sampling, command, system prompt and the runs that used it; `edit` (the
    query ?edit=1, after Duplicate) opens its form."""
    ui.add_css(PAGE_CSS)
    with app.store() as s:
        p = s.profile(name)
        runs = s.runs(limit=200, profile=name) if p else []
        use = s.profile_use()
    page = ui.column().classes("mb-page")
    if p is None:
        with page:
            with style.header("Profile not found", f"No profile named {name}."):
                ui.button("All profiles", icon="arrow_back", on_click=lambda: ui.navigate.to("/profiles"),
                          color=None).props("outline no-caps")
        return
    edit_, delete = _form(lambda now: ui.navigate.to(f"/profiles/{quote(now)}" if now else "/profiles"))

    def copy(old):
        if new := _copy(old):
            ui.navigate.to(f"/profiles/{quote(new)}?edit=1")

    n, when = _used(use, name)
    known = profiles.START.get(p["server_kind"], {})
    with page:
        with style.header(name, f"A profile of {p['model']} · {n} run{'' if n == 1 else 's'} · last used {when}"):
            if state := _running(name):
                _state_pill(state)
            _actions(name, edit_, delete, copy, big=True)

        with ui.element("div").classes("mb-pgrid"):
            with ui.column().classes("gap-0"):
                style.section("Start settings")
                with style.card().classes("flex-1"):
                    _facts([("model", p["model"]), ("server", p["server"]),
                            ("context", f"{p['ctx']:,}" if p["ctx"] else "the model's"),
                            *((known[k].label if k in known else k, "on" if v is True else str(v))
                              for k, v in p["start"].items()),
                            *([("extra flags", views.flags_text(p["flags"]))] if p["flags"] else [])])
            with ui.column().classes("gap-0"):
                style.section("Sampling")
                with style.card().classes("flex-1"):
                    _facts([("thinking", THINKING.get(p["thinking"], "the suite's")),
                            *((k, str(v)) for k, v in p["sampler"].items())])
                    if not p["sampler"]:
                        style.hint("No sampler values of its own: each run uses the suite's.")

        style.section("Command")
        with style.card().classes("gap-2"):
            style.hint("What a start runs, with the server's flags, then this profile's.")
            ui.label(command_line(p["server"], p["model"], name)).classes("mb-cmd w-full").mark("profile-command")

        style.section("System prompt")
        with style.card():
            if p["system_prompt"]:
                ui.label(p["system_prompt"]).classes("text-sm whitespace-pre-wrap")
            else:
                style.empty("chat_bubble_outline", "None set.")
        if p["notes"]:
            style.section("Notes")
            with style.card():
                ui.label(p["notes"]).classes("text-sm whitespace-pre-wrap")

        style.section("Runs with this profile")
        if not runs:
            with style.card():
                style.empty("science", "None yet: Test queues one.")
        else:
            table = ui.table(columns=_table_columns(RUN_COLUMNS), rows=[views.result_row(r) for r in runs],
                             row_key="id", pagination=20).props("flat dense").classes("w-full").mark("profile-runs")
            table.add_slot("body-cell-status", STATUS_BADGE)
            table.on("rowClick", lambda e: ui.navigate.to(f"/run/{e.args[1]['id']}"))
    if edit:
        edit_(name)
