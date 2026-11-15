"""The Brain app's placeholder, reached through the app menu: the brain's own dashboard comes here later.

It reads nothing of the brain beyond what modelbench already sees (the model server processes it didn't start, the
ports it keeps free); results still reach the brain only through the export file."""

from nicegui import ui

from .. import app
from .shared import _other_servers

PLANNED = (("modelbench inbox", "the export file the brain reads modelbench's results from"),
           ("Memory", "the brain's memory, browsed here"), ("Notes", "the brain's notes"))


def brain_page():
    ui.label("Brain").classes("text-xl")
    ui.label("A placeholder: the brain's dashboard will open inside this window. Nothing of the brain is read here "
             "beyond what modelbench already sees.").classes("text-sm text-gray-500 max-w-[60rem]")
    with ui.card().props("flat bordered").classes("p-3 gap-1 w-full max-w-[60rem]"):
        ui.label("Model servers").classes("font-medium")
        others = _other_servers()
        for name, pid in others:
            ui.label(f"{name} (pid {pid}) · not modelbench's · hands off").classes("text-sm").mark("brain-server")
        if not others:
            ui.label("No model server runs that modelbench didn't start.").classes("text-sm")
        ui.label("Ports kept free for it: " + ", ".join(f"{port} ({what})" for port, what in
                                                        app.RESERVED_PORTS.items())).classes("text-xs text-gray-500")
    with ui.card().props("flat bordered").classes("p-3 gap-1 w-full max-w-[60rem]"):
        ui.label("Planned").classes("font-medium")
        for title, about in PLANNED:
            with ui.row().classes("items-center gap-2"):
                ui.badge("planned").props("outline")
                ui.label(f"{title}: {about}").classes("text-sm")
