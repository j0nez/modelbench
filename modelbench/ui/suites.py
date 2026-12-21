"""Suites (UI redesign ticket 10): the built-in suites, fixed as the app ships them, and the owner's own, made from a
built-in (its template) or empty. Both in one list, or both as cards; a settings window shows a suite, and a wizard
makes or edits one of the owner's. The settings come from `suite_settings`, saving goes through the runner's check."""

from nicegui import ui

from .. import app, request, speed, suite_settings, views
from ..quality import brain_evals, datasets, sessions
from . import style
from .shared import QUALITY_ABOUT, _notify_error, _sampler_inputs, _sampler_values, _speed_about, _test_list

VIEWS = {"list": "List", "cards": "Cards"}
GROUPS = {"all": "All", "builtin": "Built-in", "yours": "Yours"}
EMPTY = {"speed": "Speed: prompts of set sizes, timed", "quality": "Tests: scored answers",
         "sessions": "Sessions: a project over many sessions",
         brain_evals.KIND: "The brain's evals: its own tasks, scored by its runner"}
KIND_ICONS = {"speed": "speed", "quality": "fact_check", "sessions": "event_repeat", brain_evals.KIND: "psychology"}
BRAIN_ABOUT = ("The brain's own eval runner (evals/run.py in the brain_dir setting, on the brain_python interpreter) "
               "scores the model on the brain's fixture cases, never on real data, against the server this run "
               "starts on its own port. Each case is a scored sample (brain.<suite>), so runs compare like test "
               "runs. The run's temperature, top_p and top_k reach the pipeline suites (dump, duplicates, digest, "
               "summary, categorize); tools, model-retrieval and agent-loop ask for temperature 0 themselves. "
               "Without an embedding server the retrieval suites search by words only. llama.cpp and Pro-Strata "
               "servers only.")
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
HOW = ("A suite is what a run does: which tests, how many samples, at what settings. A run is one suite on one model "
       "and server, queued from the Queue page (or a suite's Run…). The built-in suites stay as the app ships them "
       "(an update may improve them). To change one, make your own from it, or start empty: yours can change any "
       "setting, and the list shows what it changes from its template. A suite of your own that has runs can be "
       "renamed (its runs follow) but not deleted.")
SAMPLER_HOW = ("The sampler (temperature, top_p and so on) is not part of a suite unless the suite pins one: a run "
               "takes its profile's sampler, else the default sampler from Settings, so each model can run at its "
               "own. A pinned sampler is sent on every run of the suite. Two models compare only at the same "
               "sampler.")

CSS = """
.mb-suites{container-type:inline-size;width:100%}
.mb-slist{padding:0;gap:0;overflow:hidden}
.mb-srow{display:grid;grid-template-columns:12.5rem 10rem minmax(0,1fr) 6.5rem 3.5rem 18.5rem;column-gap:16px;
  align-items:center;padding:10px 14px;width:100%}
.mb-srow+.mb-srow{border-top:1px solid var(--border)}
.mb-srow>*{min-width:0}
.mb-srow.head{padding-top:8px;padding-bottom:8px;background:var(--surface-2)}
.mb-srow.head>*{font-size:12px;font-weight:650;color:var(--text-3);
  white-space:nowrap}
.mb-srow .num{text-align:right;font-variant-numeric:tabular-nums}
.mb-srow .acts{display:flex;justify-content:flex-end;gap:2px;flex-wrap:nowrap}
.mb-srow:not(.head):hover{background:color-mix(in srgb,var(--text) 3%,transparent)}
@container (max-width:1150px){
  .mb-srow{grid-template-columns:11rem 9rem minmax(0,1fr) 6rem 3rem 7rem}
  .mb-srow .acts .q-btn .block{font-size:0;max-width:0;overflow:hidden}  /* Quasar's .block is a layered !important */
  .mb-srow .acts .q-btn .q-icon{margin:0}
}
@container (max-width:760px){
  .mb-srow{grid-template-columns:minmax(0,1fr) 7rem;row-gap:6px}
  .mb-srow>:nth-child(2),.mb-srow>:nth-child(4),.mb-srow>:nth-child(5){display:none}
  .mb-srow>:nth-child(3){grid-column:1/-1;grid-row:2}
}
.mb-sname{font-weight:650;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.mb-sdesc{color:var(--text-2);font-size:12.5px;line-height:1.45;display:-webkit-box;-webkit-line-clamp:2;
  -webkit-box-orient:vertical;overflow:hidden}
.mb-chips{display:flex;flex-wrap:wrap;gap:4px;margin-top:4px;width:100%;min-width:0}
.mb-chips .mb-pill{line-height:18px;max-width:100%;overflow:hidden;text-overflow:ellipsis}
.mb-scards{display:grid;grid-template-columns:repeat(auto-fill,minmax(19rem,1fr));gap:14px;width:100%}
.mb-scard{display:flex;flex-direction:column;gap:8px;padding:14px 16px 8px}
.mb-scard .mb-sdesc{-webkit-line-clamp:3}
.mb-scard>*{max-width:100%}
.mb-scard .foot{width:100%;margin-top:auto;border-top:1px solid var(--border);padding-top:6px;display:flex;
  align-items:center;gap:2px;flex-wrap:wrap}
.mb-sstats{display:flex;gap:16px;color:var(--text-3);font-size:12px;font-variant-numeric:tabular-nums}
.mb-sstats span{display:inline-flex;align-items:center;gap:4px}
.mb-skv{grid-template-columns:13rem minmax(0,1fr)}
.mb-changed{color:var(--accent);font-weight:600}
"""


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
            out.append(f"{key} {len(was or [])} → {len(now or [])}")
        else:
            out.append(f"{key} {_shown(f, was)} → {_shown(f, now)}")
    return out


def _about(kind, cfg):
    if kind == "speed":
        style.hint(_speed_about({"config": cfg}))
    elif kind == "sessions":
        style.hint(SESSIONS_ABOUT)
    elif kind == brain_evals.KIND:
        style.hint(BRAIN_ABOUT)
    else:
        style.hint(QUALITY_ABOUT)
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
        field = ui.select(list(f.options() or {}) or datasets.tests(), label=f.label, multiple=True,
                          value=list(raw[f.key] or []),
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
    ui.add_css(CSS)
    with app.store() as s:
        chosen = s.setting("suites_view", "list")
    state = {"filter": "", "group": "all", "view": chosen if chosen in VIEWS else "list"}
    page = ui.column().classes("mb-page")
    # the page's dialogs, outside the listing a change redraws
    with ui.dialog() as ask_dialog, ui.card().classes("w-96") as ask_box:
        pass
    with ui.dialog() as view_dialog, ui.card().classes("w-[48rem] max-w-full gap-2") as view_box:
        pass
    with ui.dialog() as edit_dialog, ui.card().classes("w-[60rem] max-w-full") as edit_box:
        pass

    def ask(title, name, on_ok):
        """A suite name to type (or, with `name` None, a yes); `on_ok(name)` says whether it worked."""
        view_dialog.close()
        ask_box.clear()
        with ask_box:
            ui.label(title).classes("text-base font-semibold")
            field = name is not None and ui.input("name", value=name).classes("w-full").mark("suite-name")

            def ok():
                if on_ok(field.value.strip() if field else None):
                    ask_dialog.close()
            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Cancel", on_click=ask_dialog.close).props("flat")
                ui.button("OK", on_click=ok).mark("suite-ok")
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

        def button(text, icon, on_click, mark, tip):
            ui.button(text, icon=icon, on_click=on_click, color=None).props("flat dense").tooltip(tip).mark(mark)

        button("Run…", "play_arrow", lambda: run(name), f"{prefix}-run", "Queue a run of this suite")
        if prefix != "view":
            button("Settings", "tune", lambda: show(name), f"{prefix}-open", "Every setting of this suite")
        if suite["builtin"]:
            button("Make my own", "content_copy", lambda: wizard(start=f"from:{name}"), f"{prefix}-make",
                   "A suite of your own, starting from this one")
            return
        button("Edit", "edit", lambda: wizard(editing=name), f"{prefix}-edit", "Change this suite")
        if prefix == "view":
            button("Copy", "content_copy", lambda: wizard(start=f"from:{name}"), "view-copy",
                   "A new suite of your own, starting from this one")
            button("Delete", "delete", lambda: delete(name), "view-delete", "Delete this suite (only one without runs)")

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

    with page:
        with style.header("Suites", "The benchmarks a run can do: what each measures, how long it takes, and how "
                                    "often it has run here."):
            ui.button("New suite", icon="add", on_click=lambda: wizard()).mark("suite-new")
        with ui.expansion("How suites work", icon="help_outline").classes("w-full"):
            with ui.column().classes("gap-2 px-4 pb-3"):
                style.hint(HOW)
                style.hint(SAMPLER_HOW)
        with ui.row().classes("items-center gap-3 w-full mt-4"):
            ui.input(placeholder="Filter: name, what it measures, description", on_change=keep_filter).props(
                "clearable").classes("w-80").mark("suites-filter").add_slot("prepend", '<q-icon name="search" />')
            ui.toggle(GROUPS, value="all", on_change=keep_group).mark("suites-group")
            ui.space()
            ui.toggle(VIEWS, value=state["view"], on_change=keep_view).mark("suites-view")
        body = ui.column().classes("mb-suites gap-0")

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
            with ui.column().classes("mb-card mt-4"):
                style.empty("search_off", "No suite matches the filter.")
            return
        rows = []
        for x in shown:
            pin = x["config"].get("sampler")
            changes = [] if x["builtin"] else _change_texts(x["kind"], suite_settings.changes(
                x["kind"], x["config"], _base(x, suites)))
            if pin and "sampler pinned" not in changes:
                changes.append("sampler pinned")
            rows.append({"suite": x, "measures": views.measures(x, suites), "sampler": _pin_text(pin),
                         "changes": changes, "runs": stats.get(x["name"], {}).get("runs", 0),
                         "took": views.duration(stats.get(x["name"], {}).get("took_s"))})
        for builtin, title, hint in (
                (True, "Built-in", "Fixed as the app ships them. Make your own from one to change anything."),
                (False, "Yours", "Made from a built-in (the chips say what changed) or empty. Unless a suite pins a "
                                 "sampler, a run takes its profile's, else the default sampler.")):
            group_rows = [r for r in rows if bool(r["suite"]["builtin"]) == builtin]
            if group_rows:
                style.section(f"{title} · {len(group_rows)}")
                style.hint(hint).classes("mb-2")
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
            with ui.row().classes("items-center gap-2 w-full no-wrap"):
                ui.icon(KIND_ICONS.get(kind, "science"), size="20px").classes("text-[var(--text-3)]")
                ui.label(name).classes("text-lg font-semibold")
                style.pill(views.measures(suite, suites), "primary")
                style.pill("built-in" if suite["builtin"] else "yours", "grey")
                ui.space()
                ui.button(icon="close", on_click=view_dialog.close, color=None).props("flat dense round")
            style.hint("built-in: it stays as the app ships it; make your own from it to change anything"
                       if suite["builtin"] else f"yours, {_origin(suite)}; changed settings are marked")
            if suite["notes"]:
                ui.label(suite["notes"]).classes("text-[13px] leading-relaxed")
            with ui.row().classes("items-center gap-2 no-wrap"):
                ui.icon("straighten", size="16px").classes("text-[var(--text-3)]")
                ui.label(views.ctx_need(suite)).classes("mb-small")
            for section, fields in suite_settings.sections(kind, cfg):
                style.section(section.title)
                with ui.element("div").classes("mb-kv mb-skv w-full"):
                    for f in fields:
                        ui.label(f.label).classes("k")
                        value = _shown(f, suite_settings.value(kind, cfg, f.key))
                        if f.key in changed:
                            ui.label(f"{value} (was {_shown(f, changed[f.key][0])})").classes("v mb-changed")
                        else:
                            ui.label(value).classes("v")
            style.section("Sampler")
            with ui.element("div").classes("mb-kv mb-skv w-full"):
                ui.label("sampler").classes("k")
                ui.label(_pin_text(cfg.get("sampler"))).classes("v" + (" mb-changed" if "sampler" in changed else ""))
            with ui.expansion("What this suite does", icon="help_outline").classes("w-full mt-3"):
                with ui.column().classes("px-4 pb-3"):
                    _about(kind, cfg)
            with ui.row().classes("gap-1 w-full pt-2 border-t border-[var(--border)]"):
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
                ui.label(section.title).classes("mb-lab mt-3")
                if section.help:
                    style.hint(section.help)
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
            with ui.element("div").classes("mb-chips"):
                for text in changed:
                    style.pill(text, "primary")

        edit_box.clear()
        with edit_box:
            with ui.row().classes("items-center w-full"):
                ui.label(f"Edit {editing}" if editing else "New suite").classes("text-lg font-semibold")
                ui.space()
                ui.button(icon="close", on_click=edit_dialog.close, color=None).props("flat dense round")
            style.hint("Five steps: where to start, a name, what it runs, the sampler, and a review of what changes. "
                       "Hover a setting for what it does.")
            with ui.stepper(on_value_change=lambda: review.refresh()).props("vertical flat").classes(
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
                        style.hint("A built-in suite as a template, or empty: either way you can change any setting "
                                   "after.")
                        ui.select(starts, label="start from", value=start or next(iter(starts)),
                                  on_change=lambda e: restart(e.value)).classes("w-96").mark("wizard-start")
                        nav(first=True)
                with ui.step("Name"):
                    name_in = ui.input("name", value=draft["name"]).classes("w-64").mark("wizard-name")
                    measures_in = ui.input("what it measures (empty: its template's)", value=draft["measures"]
                                           ).classes("w-80").mark("wizard-measures")
                    notes_in = ui.textarea("description: what this suite checks and how long it takes",
                                           value=draft["notes"]).props("autogrow").classes("w-full").mark(
                        "wizard-notes")
                    nav(first=bool(editing))
                with ui.step("What it runs"):
                    form()
                    nav()
                with ui.step("Sampler"):
                    style.hint("Not pinned (the usual): a run takes its profile's sampler, else the default sampler "
                               "(Settings), so each model can run at its own. Pinned: every run of this suite sends "
                               "these values, whatever the profile says. Two models compare only at the same "
                               "sampler.")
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

    with body:
        listing()


def _origin(suite):
    return f"from {suite['template']}" if suite["template"] else "started empty"


def _name_cell(suite):
    with ui.column().classes("gap-0 min-w-0"):
        with ui.row().classes("items-center gap-1 no-wrap min-w-0"):
            if suite["builtin"]:
                ui.icon("lock", size="14px").classes("text-[var(--text-3)]").tooltip(
                    "built-in: fixed as the app ships it")
            ui.label(suite["name"]).classes("mb-sname").tooltip(suite["name"])
        if not suite["builtin"]:
            ui.label(_origin(suite)).classes("mb-small")


def _chips(row):
    if not row["changes"]:
        return
    with ui.element("div").classes("mb-chips"):
        for text in row["changes"]:
            chip = style.pill(text, "primary")
            chip.tooltip(row["sampler"] if text.startswith("sampler") else text)


def _description(row):
    notes = row["suite"]["notes"]
    ui.label(notes or "No description.").classes("mb-sdesc").tooltip(notes or "")


def _list(rows, actions):
    with ui.column().classes("mb-card mb-slist"):
        with ui.element("div").classes("mb-srow head"):
            for title, tip in (("suite", "Its name; a lock marks a built-in"),
                               ("measures", "What the suite measures"),
                               ("description", "What it checks and how; the chips: what a suite of yours changes "
                                               "from its template"),
                               ("typical run", "The median time of its finished runs on this PC"),
                               ("runs", "How many runs of it are stored"),
                               ("", None)):
                label = ui.label(title).classes("num" if title in ("runs",) else "")
                if tip:
                    label.tooltip(tip)
        for row in rows:
            suite = row["suite"]
            with ui.element("div").classes("mb-srow"):
                _name_cell(suite)
                ui.label(row["measures"]).classes("text-[13px]")
                with ui.column().classes("gap-0 min-w-0"):
                    _description(row)
                    _chips(row)
                ui.label(row["took"]).classes("text-[13px] tabular-nums")
                ui.label(str(row["runs"])).classes("num text-[13px]")
                with ui.element("div").classes("acts"):
                    actions(suite, suite["name"])


def _cards(rows, actions):
    with ui.element("div").classes("mb-scards"):
        for row in rows:
            suite = row["suite"]
            with ui.column().classes("mb-card mb-scard"):
                with ui.row().classes("items-start gap-2 w-full no-wrap"):
                    with ui.column().classes("gap-0 min-w-0 flex-1"):
                        with ui.row().classes("items-center gap-1 no-wrap min-w-0"):
                            if suite["builtin"]:
                                ui.icon("lock", size="14px").classes("text-[var(--text-3)]").tooltip(
                                    "built-in: fixed as the app ships it")
                            ui.label(suite["name"]).classes("mb-sname text-base")
                        if not suite["builtin"]:
                            ui.label(_origin(suite)).classes("mb-small")
                    style.pill(row["measures"], "primary")
                _description(row)
                _chips(row)
                with ui.element("div").classes("mb-sstats"):
                    with ui.element("span").tooltip("The median time of its finished runs on this PC"):
                        ui.icon("schedule", size="14px")
                        ui.label(f"typical run {row['took']}")
                    with ui.element("span").tooltip("How many runs of it are stored"):
                        ui.icon("history", size="14px")
                        ui.label(f"{row['runs']} runs")
                with ui.element("div").classes("foot"):
                    actions(suite, suite["name"])
