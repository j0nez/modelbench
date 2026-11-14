"""The app's frame: the header nav and the sub-page routes."""

from nicegui import ui

from .compare import compare_page
from .models import models_page, servers_page
from .overview import overview_page
from .profiles import profiles_page
from .queue import queue_page, sweep_page
from .results import results_page, run_page
from .settings import settings_page
from .shared import _dark, _set_dark
from .suites import suites_page
from .system import system_page


def _nav(dark):
    with ui.header().classes("items-center gap-4 py-2"):
        ui.label("modelbench").classes("text-lg font-bold")
        for label, path in (("Results", "/"), ("Overview", "/overview"), ("Compare", "/compare"), ("Queue", "/queue"),
                            ("System", "/system"), ("Models", "/models"), ("Servers", "/servers"),
                            ("Profiles", "/profiles"), ("Suites", "/suites"), ("Settings", "/settings")):
            ui.link(label, path).classes("text-white no-underline")
        ui.space()
        ui.button(icon="light_mode" if dark else "dark_mode", on_click=lambda: _set_dark(not dark)).props(
            "flat round dense color=white").tooltip("light mode" if dark else "dark mode").mark("dark-mode")


def root():
    dark = _dark()
    ui.dark_mode(dark)
    _nav(dark)
    ui.sub_pages({"/": results_page, "/overview": overview_page, "/run/{run_id}": run_page, "/compare": compare_page,
                  "/compare/{ids}": compare_page, "/queue": queue_page, "/system": system_page, "/models": models_page,
                  "/servers": servers_page, "/profiles": profiles_page, "/sweep/{sweep_id}": sweep_page,
                  "/suites": suites_page,
                  "/settings": settings_page}).classes("w-full")
