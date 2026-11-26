"""Settings: the colours, and the limits and paths the app runs with."""

from nicegui import ui

from .. import app, config, request
from . import theme
from .shared import _notify_error, _sampler_inputs, _sampler_values

SETTINGS = {
    "ram_limit_pct": "abort a run when RAM reaches this % (85 keeps a margin under the 90 % pc.md calls the limit)",
    "commit_limit_pct": "abort a run when commit reaches this % of the commit limit (RAM + page file)",
    "ready_timeout_s": "seconds a server may take from start to ready",
    "ui_port": "this app's port (not 8080/8081, 8765 or 9931); takes effect at the next start",
    "inspect_view_port": "inspect view's port, where a quality run's page opens its logs",
    "brain_models_json": "the brain's model profiles, for Import",
    "research_dir": "the research program's vault (plan/backlog.md and its notes), read by the Research page",
    "research_inbox": "on (default) or off: a finished trial's bundle is copied into research_dir/inbox/trials",
    "hwinfo_pattern": "HWiNFO's CSV logs, newest first (read-only)",
}


def _look():
    """Theme, accent and background tone: stored, then the page reloads in them."""
    chosen = theme.look()
    ui.label("Colours").classes("text-lg")
    with ui.row().classes("items-end gap-4"):
        mode = ui.select(list(theme.THEMES), label="theme", value=chosen["theme"]).classes("w-40").mark("look-theme")
        named = chosen["accent"] in theme.ACCENTS
        accent = ui.select([*theme.ACCENTS, "custom"], label="accent", value=chosen["accent"] if named else "custom"
                           ).classes("w-40").mark("look-accent")
        custom = ui.color_input("custom accent", value="" if named else chosen["accent"]).classes("w-48").mark(
            "look-custom")
        custom.bind_visibility_from(accent, "value", value="custom")
        tone = ui.select(list(theme.TONES), label="background tone", value=chosen["tone"]).classes("w-40").mark(
            "look-tone")

    def save():
        try:
            theme.save(theme=mode.value, tone=tone.value,
                       accent=(custom.value or "").strip() if accent.value == "custom" else accent.value)
        except ValueError as exc:
            _notify_error(f"not saved: {exc}")
            return
        ui.navigate.reload()  # the page and its charts take the colours when built

    ui.button("Apply colours", on_click=save).mark("look-save")


LAYOUTS = {"models_layout": ("models and servers", {"one": "one page, two tabs", "two": "two pages"}, "one"),
           "profile_view": ("profile list", {"table": "table", "cards": "cards"}, "table"),
           "suites_view": ("suite list", {"list": "list", "cards": "cards"}, "list")}


def _layout():
    """Models and servers on one page or two (the sidebar follows at the reload), the profile list as a table or
    cards; stored at once."""
    ui.label("Layout").classes("text-lg")
    with app.store() as s:
        chosen = {key: s.setting(key, default) for key, (_, _, default) in LAYOUTS.items()}

    def keep(key, e):
        with app.store() as s:
            s.set_setting(key, e.value)
        if key == "models_layout":
            ui.navigate.reload()  # the sidebar takes it when built

    with ui.row().classes("items-end gap-4"):
        for key, (label, options, default) in LAYOUTS.items():
            ui.select(options, label=label, value=chosen[key] if chosen[key] in options else default,
                      on_change=lambda e, key=key: keep(key, e)).classes("w-48").mark(
                f"layout-{key.split('_')[0]}")


def _default_sampler():
    """The sampler a run sends when its suite pins none and it has no profile; a profile's is set over it (UI
    redesign ticket 10). Stored at once on Save."""
    ui.label("Default sampler").classes("text-lg")
    ui.label("What a run sends when its suite pins no sampler and it has no profile; a profile's sampler is set over "
             "it key by key. Greedy as shipped: the same answer every time.").classes("text-sm text-gray-600")
    with app.store() as s:
        knobs = _sampler_inputs("default-sampler", s.setting("default_sampler") or {}, "empty: not sent")

    def save():
        try:
            sampler = _sampler_values(knobs)
            request.check_sampler(sampler)
        except ValueError as exc:
            _notify_error(f"not saved: {exc}")
            return
        with app.store() as s:
            s.set_setting("default_sampler", sampler)
        ui.notify("default sampler saved; it applies to runs queued from now")

    ui.button("Save the default sampler", on_click=save).mark("default-sampler-save")


def settings_page():
    ui.label("Settings").classes("text-xl")
    _look()
    _layout()
    _default_sampler()
    ui.label("Limits and paths").classes("text-lg")
    ui.label(f"Database: {config.db_path()} (MODELBENCH_HOME sets where it lives)").classes("text-sm")
    with app.store() as s:
        values = {key: s.setting(key) for key in SETTINGS}
    inputs = {}
    for key, help_text in SETTINGS.items():
        with ui.row().classes("items-end gap-4"):
            inputs[key] = ui.input(key, value="" if values[key] is None else str(values[key])).classes(
                "w-96").mark(f"setting-{key}")
            ui.label(help_text).classes("text-sm text-gray-500")

    def save():
        changed = {}
        try:
            for key, field in inputs.items():
                text = field.value.strip()
                if key.endswith(("_pct", "_s", "_port")):
                    value = float(text)
                    value = int(value) if value.is_integer() else value
                    if key.endswith("_pct") and not 0 < value <= 100:
                        raise ValueError(f"{key}: a percentage between 0 and 100")
                    if key == "ui_port" and value in app.RESERVED_PORTS:
                        raise ValueError(f"ui_port: {value} is taken by {app.RESERVED_PORTS[value]}")
                else:
                    value = text
                changed[key] = value
        except ValueError as exc:
            _notify_error(f"not saved: {exc}")
            return
        with app.store() as s:
            for key, value in changed.items():
                s.set_setting(key, value)
        ui.notify("saved; the limits apply from the next run")

    ui.button("Save", on_click=save).mark("settings-save")
