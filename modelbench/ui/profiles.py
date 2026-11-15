"""Profiles: a server and a model with their start settings, sampler, thinking and system prompt."""

from nicegui import ui

from .. import app, gguf, profiles, views
from ..runs import ADAPTERS
from .shared import THINKING, _int, _notify_error, _sampler_inputs, _sampler_values, _sweep_form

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


def profiles_page(name: str | None = None):
    """The profiles; `name` (the route /profiles/{name}) opens that profile's form."""
    ui.label("Profiles").classes("text-xl")
    ui.label(PROFILES_ABOUT).classes("text-sm text-gray-600 max-w-[60rem]")
    with ui.dialog() as dialog, ui.card().classes("w-[60rem] max-w-full") as box:  # the page's one, outside the cards
        pass

    def change(action, done):
        """A store change: say what happened and redraw the cards; whether it worked."""
        try:
            with app.store() as s:
                action(s)
        except ValueError as exc:
            _notify_error(exc)
            return False
        ui.notify(done)
        cards.refresh()
        return True

    def delete(name):
        box.clear()
        with box:
            ui.label(f"Delete the profile {name}?").classes("font-bold")

            def ok():
                if change(lambda s: s.delete_profile(name), f"{name} deleted"):
                    dialog.close()
            with ui.row():
                ui.button("OK", on_click=ok).mark("profile-ok")
                ui.button("Cancel", on_click=dialog.close).props("flat")
        dialog.open()

    def copy(name):
        with app.store() as s:
            new = next(n for n in (f"{name}-copy", *(f"{name}-copy{i}" for i in range(2, 100))) if not s.profile(n))
        if change(lambda s: s.copy_profile(name, new), f"{new} made from {name}: change what differs"):
            edit(new)

    def import_brain():
        with app.store() as s:
            models_json = s.setting("brain_models_json")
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
        cards.refresh()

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
            knobs = _sampler_inputs("profile", p["sampler"], "sampler (empty: the suite's)")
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
                cards.refresh()

            with ui.row():
                ui.button("Save", on_click=save).mark("profile-save")
                ui.button("Close", on_click=dialog.close).props("flat")
        dialog.open()

    @ui.refreshable
    def cards():
        with app.store() as s:
            rows = s.profiles()
        for p in rows:
            name = p["name"]
            with ui.card().classes("w-full"):
                with ui.row().classes("items-center gap-2 w-full"):
                    ui.label(name).classes("font-bold text-lg")
                    ctx = p["ctx"] or "the model's"
                    ui.label(f"{p['server']} · {p['model']} · ctx {ctx}")
                    ui.space()
                    for label, icon, act in (("Edit", "edit", edit), ("Copy", "content_copy", copy),
                                             ("Delete", "delete", delete)):
                        ui.button(label, icon=icon, on_click=lambda n=name, act=act: act(n)).props(
                            "flat dense").mark(f"{name}-{label.lower()}")
                ui.label(views.flags_text(profiles.flags(p)) or "(no flags)").classes("text-xs font-mono")
                said = [p["sampler"] and "sampler " + ", ".join(f"{k} {v}" for k, v in p["sampler"].items()),
                        p["thinking"] and f"thinking {p['thinking']}",
                        p["system_prompt"] and f"system prompt: {p['system_prompt'][:120]}"]
                if any(said):
                    ui.label(" · ".join(x for x in said if x)).classes("text-sm text-gray-600")
                if p["notes"]:
                    ui.label(p["notes"]).classes("text-sm")
        if not rows:
            ui.label("No profiles yet.")

    with ui.row():
        ui.button("Add a profile", on_click=lambda: edit()).props("flat").mark("profile-add")
        ui.button("Import from brain", on_click=import_brain).props("flat").tooltip(
            "a profile per model of the brain's models.json, with its ctx; type the sampling values in")
    cards()
    _sweep_form()
    if name:
        with app.store() as s:
            known = s.profile(name) is not None
        if known:
            edit(name)
        else:
            _notify_error(f"no profile named {name}")
