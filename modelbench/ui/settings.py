"""Settings: the limits and paths the app runs with."""

from nicegui import ui

from .. import app, config
from .shared import SETTINGS, _notify_error


def settings_page():
    ui.label("Settings").classes("text-xl")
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
