"""Suites (UI redesign ticket 10): the built-in suites, fixed as the app ships them, and the owner's own, made from a
built-in (its template) or empty. Both in one list, or both as cards; a settings window shows a suite, and a wizard
makes or edits one of the owner's. The settings come from `suite_settings`, saving goes through the runner's check."""

from nicegui import ui

from .. import app, request, speed, suite_settings, views
from ..quality import datasets, sessions
from .shared import QUALITY_ABOUT, _notify_error, _sampler_inputs, _sampler_values, _speed_about, _test_list

VIEWS = {"list": "List", "cards": "Cards"}
GROUPS = {"all": "All", "builtin": "Built-in", "yours": "Yours"}
EMPTY = {"speed": "Speed: prompts of set sizes, timed", "quality": "Tests: scored answers",
         "sessions": "Sessions: a project over many sessions"}
SESSIONS_ABOUT = ("The model works through a small project (a fixed plan of tickets, or one it writes) over many "
                  "sessions, by default each a fresh conversation: all it knows of earlier work is what the "
                  "project's files and git say. It works only through the project's tools. After every session the "
                  "harness runs each ticket's hidden tests, which the model never sees: the score is the share of "
                  "hidden tests passing at the end, and what the model marked as passing is checked against them. "
                  "The workflow settings change how sessions hand over (one conversation, less state, a model-made "
                  "plan, a JSON handoff or one the harness writes, checked lessons) and can break one session on "
                  "purpose (a cut, a stale state, a broken file) to see whether the next one recovers. A session "
                  "ends when the model ends it, stops calling tools, runs out of turns, context or time, or loops; "
                  "the run ends when every test passes, when the model has marked every ticket as passing, at the "
                  f"session cap or the run's time cap, or after {sessions.STALL_SESSIONS} sessions in a row in which "
                  "no ticket newly passed and no passing ticket was newly marked.")


def _shown(f, v):
    """A setting's value as the settings window shows it."""
    if f.type == "switch":
        return "on" if v else "off"
    if f.type == "tests":
        return ", ".join(v or []) or "none"
    if f.type == "choice":
        return str(f.options().get(v, v))
    return suite_settings.text(f, v)


def _pin_text(pin):
    return f"{views.sampler_values(pin)} (pinned)" if pin else "the profile's, else the default sampler"


def _base(suite, suites):
    """What one of the owner's suites (or a draft of one) is compared with: its template's config now, or {} (the
    runner's defaults)."""
    return (suites.get(suite["template"] or "") or {}).get("config") or {}


def _change_texts(kind, changed):
    """`repetitions 3 → 2`, `tests 2 → 3`, `sampler pinned` per changed setting."""
    out = []
    for key, (was, now) in changed.items():
        if key == "sampler":
            out.append("sampler pinned" if now and not was else "sampler not pinned" if not now else "sampler")
            continue
        f = suite_settings.field(kind, key)
        if f.type == "tests":
            out.append(f"tests {len(was or [])} → {len(now or [])}")
        else:
            out.append(f"{key} {_shown(f, was)} → {_shown(f, now)}")
    return out


def _about(kind, cfg):
    if kind == "speed":
        ui.label(_speed_about({"config": cfg})).classes("text-sm max-w-[60rem]")
    elif kind == "sessions":
        ui.label(SESSIONS_ABOUT).classes("text-sm max-w-[60rem]")
    else:
        ui.label(QUALITY_ABOUT).classes("text-sm max-w-[60rem]")
        _test_list(cfg.get("tests") or [])


def _setting_input(f, raw, redraw):
    """One setting's input, keeping what is typed or picked in `raw`; a test list or choice redraws the form (other
    fields show by them)."""
    def keep(e):
        raw[f.key] = e.value
        if f.type in ("tests", "choice"):
            redraw.refresh()

    mark = f"wizard-{f.key}"
    if f.type == "tests":
        field = ui.select(datasets.tests(), label=f.label, multiple=True, value=list(raw[f.key] or []),
                          on_change=keep).props("use-chips").classes("w-full").mark(mark)
    elif f.type == "choice":
        options = f.options()
        field = ui.select(options, label=f.label, value=raw[f.key] if raw[f.key] in options else None,
                          on_change=keep).classes("w-56").mark(mark)
    elif f.type == "switch":
        field = ui.switch(f.label, value=bool(raw[f.key]), on_change=keep).mark(mark)
    else:  # typed, with the common values in a menu beside it
        field = ui.input(f.label, value=raw[f.key], on_change=keep).classes("w-56").mark(mark)
        if f.common:
            with field.add_slot("append"), ui.icon("arrow_drop_down").classes("cursor-pointer"), ui.menu():
                for text, label in f.common:
                    ui.menu_item(f"{text} · {label}" if label else text, on_click=lambda t=text: field.set_value(t))
    if f.help:
        field.tooltip(f.help)


def suites_page():
    ui.label("Suites").classes("text-xl")
    ui.label("A suite is what a run does: its tests and their settings. The built-in suites stay as the app ships "
             "them (an update may improve them); make your own from one of them, or empty, and change any setting. "
             "A suite of your own that has runs can be renamed (its runs follow) but not deleted.").classes(
        "text-sm text-gray-600 max-w-[60rem]")
    with app.store() as s:
        chosen = s.setting("suites_view", "list")
    state = {"filter": "", "group": "all", "view": chosen if chosen in VIEWS else "list"}
    # the page's dialogs, outside the listing a change redraws
    with ui.dialog() as ask_dialog, ui.card().classes("w-96") as ask_box:
        pass
    with ui.dialog() as view_dialog, ui.card().classes("w-[48rem] max-w-full") as view_box:
        pass
    with ui.dialog() as edit_dialog, ui.card().classes("w-[60rem] max-w-full") as edit_box:
        pass

    def ask(title, name, on_ok):
        """A suite name to type (or, with `name` None, a yes); `on_ok(name)` says whether it worked."""
        view_dialog.close()
        ask_box.clear()
        with ask_box:
            ui.label(title).classes("font-bold")
            field = name is not None and ui.input("name", value=name).classes("w-full").mark("suite-name")

            def ok():
                if on_ok(field.value.strip() if field else None):
                    ask_dialog.close()
            with ui.row():
                ui.button("OK", on_click=ok).mark("suite-ok")
                ui.button("Cancel", on_click=ask_dialog.close).props("flat")
        ask_dialog.open()

    def change(action, done):
        """A store change on the suites: say what happened and redraw the listing; whether it worked."""
        try:
            with app.store() as s:
                action(s)
        except ValueError as exc:
            _notify_error(exc)
            return False
        ui.notify(done)
        listing.refresh()
        return True

    def delete(name):
        ask(f"Delete the suite {name}?", None, lambda _: change(lambda s: s.delete_suite(name), f"{name} deleted"))

    def run(name):
        ui.navigate.to(f"/queue?suite={name}")

    def actions(suite, prefix):
        name = suite["name"]
        ui.button("Run…", icon="play_arrow", on_click=lambda: run(name)).props("flat dense").mark(f"{prefix}-run")
        if prefix != "view":
            ui.button("Settings", icon="tune", on_click=lambda: show(name)).props("flat dense").mark(
                f"{prefix}-open")
        if suite["builtin"]:
            ui.button("Make my own", icon="content_copy", on_click=lambda: wizard(start=f"from:{name}")).props(
                "flat dense").mark(f"{prefix}-make")
            return
        ui.button("Edit", icon="edit", on_click=lambda: wizard(editing=name)).props("flat dense").mark(
            f"{prefix}-edit")
        if prefix == "view":
            ui.button("Copy", icon="content_copy", on_click=lambda: wizard(start=f"from:{name}")).props(
                "flat dense").mark("view-copy")
            ui.button("Delete", icon="delete", on_click=lambda: delete(name)).props("flat dense").mark("view-delete")

    def keep_view(e):
        state["view"] = e.value
        with app.store() as s:
            s.set_setting("suites_view", e.value)
        listing.refresh()

    def keep_filter(e):
        state["filter"] = e.value or ""
        listing.refresh()

    def keep_group(e):
        state["group"] = e.value
        listing.refresh()

    with ui.row().classes("items-end gap-4 w-full"):
        ui.input("filter: name, what it measures, description", on_change=keep_filter).props(
            "clearable dense outlined").classes("w-80").mark("suites-filter")
        ui.toggle(GROUPS, value="all", on_change=keep_group).mark("suites-group")
        ui.space()
        ui.toggle(VIEWS, value=state["view"], on_change=keep_view).mark("suites-view")
        ui.button("New suite", icon="add", on_click=lambda: wizard()).props("unelevated").mark("suite-new")

    @ui.refreshable
    def listing():
        with app.store() as s:
            suites = {x["name"]: x for x in s.suites()}
            stats = s.suite_runs()
        typed = state["filter"].strip().lower()
        group = state["group"]
        shown = sorted((x for x in suites.values() if (not typed or typed in " ".join(
            (x["name"], views.measures(x, suites), x["notes"])).lower())
            and group in ("all", "builtin" if x["builtin"] else "yours")), key=lambda x: (not x["builtin"], x["name"]))
        if not shown:
            ui.label("No suite matches the filter.").classes("text-sm text-gray-600")
            return
        rows = [{"suite": x, "measures": views.measures(x, suites), "sampler": _pin_text(x["config"].get("sampler")),
                 "changes": [] if x["builtin"] else _change_texts(x["kind"], suite_settings.changes(
                     x["kind"], x["config"], _base(x, suites))),
                 "runs": stats.get(x["name"], {}).get("runs", 0),
                 "took": views.duration(stats.get(x["name"], {}).get("took_s"))} for x in shown]
        for builtin, title in ((True, "Built-in: fixed as the app ships them"),
                               (False, "Yours: made from a built-in, or empty")):
            group_rows = [r for r in rows if bool(r["suite"]["builtin"]) == builtin]
            if group_rows:
                ui.label(title).classes("font-bold mt-2")
                (_cards if state["view"] == "cards" else _list)(group_rows, actions)

    def show(name):
        """The suite's settings window: every setting that means something for it, the owner's changes marked."""
        with app.store() as s:
            suites = {x["name"]: x for x in s.suites()}
        suite = suites[name]
        kind, cfg = suite["kind"], suite["config"]
        changed = {} if suite["builtin"] else suite_settings.changes(kind, cfg, _base(suite, suites))
        view_box.clear()
        with view_box:
            with ui.row().classes("items-center gap-2 w-full"):
                ui.label(name).classes("font-bold text-lg")
                ui.badge(views.measures(suite, suites)).props("outline")
                ui.space()
                ui.button(icon="close", on_click=view_dialog.close).props("flat dense round")
            ui.label("built-in: it stays as the app ships it; make your own from it to change anything"
                     if suite["builtin"] else f"yours, {_origin(suite)}").classes("text-sm text-gray-600")
            if suite["notes"]:
                ui.label(suite["notes"]).classes("text-sm")
            ui.label(views.ctx_need(suite)).classes("text-sm text-gray-600")
            for section, fields in suite_settings.sections(kind, cfg):
                ui.label(section.title).classes("font-bold mt-2")
                with ui.grid(columns="minmax(12rem, auto) 1fr").classes("gap-x-6 gap-y-1 w-full"):
                    for f in fields:
                        ui.label(f.label).classes("text-sm text-gray-600")
                        value = _shown(f, suite_settings.value(kind, cfg, f.key))
                        if f.key in changed:
                            ui.label(f"{value} (was {_shown(f, changed[f.key][0])})").classes("text-sm font-bold")
                        else:
                            ui.label(value).classes("text-sm")
            ui.label("Sampler").classes("font-bold mt-2")
            ui.label(_pin_text(cfg.get("sampler"))).classes("text-sm" + (" font-bold" if "sampler" in changed else ""))
            with ui.expansion("What this suite does", icon="help_outline").classes("w-full"):
                _about(kind, cfg)
            with ui.row():
                actions(suite, "view")
        view_dialog.open()

    def wizard(start=None, editing=None):
        """Make one of the owner's suites, from `start` (`from:<suite>`, a built-in or one of the owner's, or
        `empty:<kind>`), or edit `editing`: Start from, Name, What it runs, Sampler, Review."""
        view_dialog.close()
        with app.store() as s:
            suites = {x["name"]: x for x in s.suites()}
            copies = {n: s.copy_of(n) for n in suites}
            unused = {n: s.unused_suite_name(n) for n in (*(f"{x}-mine" for x in suites), *(
                f"my-{kind}" for kind in EMPTY))}
            from_profiles = {p["name"]: p["sampler"] for p in s.profiles() if p["sampler"]}
            default = s.setting("default_sampler") or {}
        ordered = sorted(suites.values(), key=lambda x: (not x["builtin"], x["name"]))
        starts = {**{f"from:{x['name']}": f"{x['name']} · {views.measures(x, suites)}"
                     + ("" if x["builtin"] else " (yours)") for x in ordered},
                  **{f"empty:{kind}": f"Empty: {label}" for kind, label in EMPTY.items()}}
        draft = {}

        def begin(choice):
            """The draft from the start chosen (or the suite edited)."""
            if editing:
                suite = suites[editing]
                kind, cfg, template = suite["kind"], suite["config"], suite["template"]
                name, notes, measures = editing, suite["notes"], suite["measures"]
            elif choice.startswith("from:"):
                source = choice.split(":", 1)[1]
                start_from = copies[source]
                kind, cfg, notes = start_from["kind"], start_from["config"], start_from["notes"]
                template, measures, name = start_from["template"], start_from["measures"], unused[f"{source}-mine"]
            else:
                kind, template, notes, measures = choice.split(":", 1)[1], None, "", ""
                cfg, name = suite_settings.empty(kind), unused[f"my-{kind}"]
            raw = {f.key: suite_settings.text(f, v) if f.type in suite_settings.TYPED else v
                   for f in suite_settings.fields(kind) for v in [suite_settings.value(kind, cfg, f.key)]}
            draft.update(kind=kind, config=dict(cfg), template=template, name=name, notes=notes, measures=measures)
            draft.setdefault("raw", {}).clear()  # in place: an input not yet redrawn still writes to it
            draft["raw"].update(raw)

        begin(start or next(iter(starts)))

        def collect():
            """The suite's full config from the form: the start's, with every setting shown as typed (a later
            change of a runner's defaults doesn't change it); ValueError naming a bad one."""
            kind, raw = draft["kind"], draft["raw"]
            cfg = {k: v for k, v in draft["config"].items() if k != "sampler"}
            for _section, fields in suite_settings.sections(kind, raw):
                for f in fields:
                    cfg[f.key] = suite_settings.parse(f, raw[f.key])
            if pin.value:
                try:
                    cfg["sampler"] = _sampler_values(knobs)
                except ValueError as exc:
                    raise ValueError(f"sampler: {exc}") from None
                if not cfg["sampler"]:
                    raise ValueError("sampler: pinned, but no value set")
            return cfg

        def restart(choice):
            begin(choice)
            name_in.value, notes_in.value, measures_in.value = draft["name"], draft["notes"], draft["measures"]
            fill(draft["config"].get("sampler") or {})
            pin.value = bool(draft["config"].get("sampler"))
            form.refresh()

        def fill(values):
            for key, field in knobs.items():
                field.value = "" if values.get(key) is None else str(values[key])

        def save():
            kind = draft["kind"]
            name, notes, measures = name_in.value.strip(), notes_in.value.strip(), measures_in.value.strip()
            try:
                cfg = suite_settings.check(kind, collect())
                with app.store() as s:
                    if editing is None:
                        s.make_suite(name, kind, cfg, notes=notes, template=draft["template"], measures=measures)
                    else:
                        if name != editing:
                            s.rename_suite(editing, name)
                        s.update_suite(name, cfg)
                        s.set_suite_notes(name, notes)
                        s.set_suite_measures(name, measures)
            except ValueError as exc:
                _notify_error(f"not saved: {exc}")
                return
            short = kind == "speed" and cfg["output_tokens"] < speed.MIN_DECODE
            ui.notify(f"{name} saved" + (f"; under {speed.MIN_DECODE} output tokens a run is flagged short-decode"
                                         if short else ""))
            edit_dialog.close()
            listing.refresh()

        @ui.refreshable
        def form():
            for section, fields in suite_settings.sections(draft["kind"], draft["raw"]):
                ui.label(section.title).classes("font-bold mt-2")
                if section.help:
                    ui.label(section.help).classes("text-sm text-gray-600")
                with ui.row().classes("items-end gap-4 w-full"):
                    for f in fields:
                        _setting_input(f, draft["raw"], form)

        @ui.refreshable
        def review():
            try:
                cfg = collect()
            except ValueError as exc:
                ui.label(f"to fix before saving: {exc}").classes("text-negative")
                return
            base = _base(draft, suites)
            changed = _change_texts(draft["kind"], suite_settings.changes(draft["kind"], cfg, base))
            what = f"the built-in {draft['template']}" if draft["template"] else "the runner's defaults"
            ui.label(f"Changes from {what}:" if changed else f"The same as {what}.").classes("text-sm")
            for text in changed:
                ui.label(text).classes("text-sm font-mono")

        edit_box.clear()
        with edit_box:
            with ui.row().classes("items-center w-full"):
                ui.label(f"Edit {editing}" if editing else "New suite").classes("font-bold text-lg")
                ui.space()
                ui.button(icon="close", on_click=edit_dialog.close).props("flat dense round")
            with ui.stepper(on_value_change=lambda: review.refresh()).props("vertical").classes(
                    "w-full") as stepper:

                def nav(first=False, last=False):
                    with ui.stepper_navigation():
                        if last:
                            ui.button("Save", on_click=save).props("unelevated").mark("wizard-save")
                        else:
                            ui.button("Next", on_click=stepper.next)
                        if not first:
                            ui.button("Back", on_click=stepper.previous).props("flat")

                if not editing:
                    with ui.step("Start from"):
                        ui.label("A built-in suite as a template, or empty: either way you can change any setting "
                                 "after.").classes("text-sm text-gray-600")
                        ui.select(starts, label="start from", value=start or next(iter(starts)),
                                  on_change=lambda e: restart(e.value)).classes("w-96").mark("wizard-start")
                        nav(first=True)
                with ui.step("Name"):
                    name_in = ui.input("name", value=draft["name"]).classes("w-64").mark("wizard-name")
                    measures_in = ui.input("what it measures (empty: its template's)", value=draft["measures"]
                                           ).classes("w-64").mark("wizard-measures")
                    notes_in = ui.textarea("description: what this suite checks and how long it takes",
                                           value=draft["notes"]).props("autogrow").classes("w-full").mark(
                        "wizard-notes")
                    nav(first=bool(editing))
                with ui.step("What it runs"):
                    form()
                    nav()
                with ui.step("Sampler"):
                    ui.label("Not pinned (the usual): a run takes its profile's sampler, else the default sampler "
                             "(Settings), so each model can run at its own. Pinned: every run of this suite sends "
                             "these values, whatever the profile says. Two models compare only at the same sampler."
                             ).classes("text-sm text-gray-600 max-w-[50rem]")
                    pin = ui.switch("pin a sampler for this suite", value=bool(draft["config"].get("sampler"))
                                    ).mark("wizard-pin")
                    with ui.column().classes("w-full") as pinned:
                        knobs = _sampler_inputs("wizard", draft["config"].get("sampler") or {},
                                                "the sampler every run of it sends")
                        with ui.row().classes("items-end gap-4"):
                            ui.button("Fill: greedy", on_click=lambda: fill(request.GREEDY)).props("flat dense")
                            if from_profiles:
                                ui.select(list(from_profiles), label="fill from a profile",
                                          on_change=lambda e: e.value and fill({**default, **from_profiles[e.value]})
                                          ).classes("w-56")
                    pinned.bind_visibility_from(pin, "value")
                    nav()
                with ui.step("Review"):
                    review()
                    nav(last=True)
            if editing:
                stepper.value = "Name"
        edit_dialog.open()

    listing()


def _origin(suite):
    return f"from {suite['template']}" if suite["template"] else "started empty"


def _list(rows, actions):
    with ui.column().classes("w-full gap-0"):
        with ui.row().classes("w-full items-center gap-4 text-xs text-gray-500 px-2"):
            for title, width in (("suite", "w-44"), ("measures", "w-40"), ("changes", "flex-1"),
                                 ("sampler", "w-56"), ("time", "w-20"), ("runs", "w-12")):
                ui.label(title).classes(width)
            ui.label("").classes("w-80")
        for row in rows:
            suite = row["suite"]
            with ui.row().classes("w-full items-center gap-4 px-2 py-1 border-t border-gray-500/20 no-wrap"):
                with ui.row().classes("w-44 items-center gap-1"):
                    if suite["builtin"]:
                        ui.icon("lock", size="xs").tooltip("built-in: fixed as the app ships it")
                    ui.label(suite["name"]).classes("font-bold")
                    if not suite["builtin"]:
                        ui.label(_origin(suite)).classes("text-xs text-gray-500 w-full")
                ui.label(row["measures"]).classes("w-40 text-sm")
                with ui.row().classes("flex-1 gap-1"):
                    for text in row["changes"]:
                        ui.badge(text).props("outline")
                ui.label(row["sampler"]).classes("w-56 text-sm")
                ui.label(row["took"]).classes("w-20 text-sm")
                ui.label(str(row["runs"])).classes("w-12 text-sm")
                with ui.row().classes("w-80 gap-1 justify-end no-wrap"):
                    actions(suite, suite["name"])


def _cards(rows, actions):
    with ui.element("div").classes("grid gap-4 w-full").style(
            "grid-template-columns: repeat(auto-fill, minmax(22rem, 1fr))"):
        for row in rows:
            suite = row["suite"]
            with ui.card().classes("gap-1"):
                with ui.row().classes("items-center gap-2 w-full"):
                    if suite["builtin"]:
                        ui.icon("lock", size="xs").tooltip("built-in: fixed as the app ships it")
                    ui.label(suite["name"]).classes("font-bold text-lg")
                    if not suite["builtin"]:
                        ui.label(_origin(suite)).classes("text-xs text-gray-500")
                    ui.space()
                    ui.badge(row["measures"]).props("outline")
                if suite["notes"]:
                    ui.label(suite["notes"]).classes("text-sm line-clamp-3")
                with ui.row().classes("gap-1"):
                    for text in row["changes"]:
                        ui.badge(text).props("outline")
                ui.label(f"sampler: {row['sampler']}").classes("text-sm text-gray-600")
                ui.label(f"{row['runs']} runs · typical time {row['took']}").classes("text-sm text-gray-600")
                with ui.row().classes("gap-1"):
                    actions(suite, suite["name"])
