"""The Brain app's placeholder, reached through the app menu: the brain's own dashboard comes here later.

It reads nothing of the brain beyond what modelbench already sees (the model server processes it didn't start, the
ports it keeps free); results still reach the brain only through the export file."""

from nicegui import ui

from .. import app
from . import style
from .shared import _other_servers

PLANNED = (("modelbench inbox", "move_to_inbox", "the export file the brain reads modelbench's results from"),
           ("Memory", "psychology", "the brain's memory, browsed here"),
           ("Notes", "sticky_note_2", "the brain's notes"))

CSS = """
.mb-brain-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,260px),1fr));gap:16px;width:100%}
.mb-brain-grid>*{min-width:0}
.mb-plan{gap:8px!important}
.mb-plan .top{display:flex;align-items:center;gap:10px;width:100%}
.mb-plan .ic{width:32px;height:32px;border-radius:8px;display:grid;place-items:center;flex:none;
  background:var(--sunken);border:1px solid var(--border);color:var(--text-2)}
.mb-plan .name{font-weight:600;flex:1;min-width:0}
.mb-flow{display:flex;align-items:center;gap:10px;flex-wrap:wrap;width:100%}
.mb-flow .step{border:1px solid var(--border);background:var(--sunken);border-radius:8px;padding:8px 12px;
  display:flex;align-items:center;gap:8px;font-weight:550}
.mb-flow .step .q-icon{color:var(--text-3)}
.mb-flow .arrow{color:var(--text-3)}
.mb-srv{display:flex;align-items:center;gap:10px;width:100%;padding:6px 0;border-top:1px solid var(--border)}
.mb-srv:first-child{border-top:0}
"""


def brain_page():
    ui.add_css(CSS)
    with ui.column().classes("mb-page"):
        with style.header("Brain", "A placeholder: the brain's dashboard will open inside this window. Nothing of the "
                                   "brain is read here beyond what modelbench already sees."):
            style.pill("planned", "primary")

        style.section("How results reach the brain")
        with style.card():
            with ui.element("div").classes("mb-flow"):
                for i, (icon, text) in enumerate((("speed", "modelbench runs"), ("description", "export file"),
                                                  ("psychology", "the brain's inbox"))):
                    if i:
                        ui.icon("arrow_forward", size="18px").classes("arrow")
                    with ui.element("div").classes("step"):
                        ui.icon(icon, size="17px")
                        ui.label(text)
            style.hint("The brain is a separate program on this PC with its own model servers. modelbench never "
                       "talks to it over the network: results leave as a file the brain reads when it chooses.")

        with ui.element("div").classes("mb-brain-grid"):
            with ui.column().classes("gap-0 min-w-0"):
                style.section("Model servers not started here")
                with style.card().classes("gap-1"):
                    others = _other_servers()
                    for name, pid in others:
                        with ui.element("div").classes("mb-srv"):
                            ui.icon("dns", size="18px").classes("text-[var(--text-3)]")
                            ui.label(f"{name} (pid {pid}) · not modelbench's · hands off").classes(
                                "flex-1 min-w-0").mark("brain-server")
                            style.pill("hands off", "warning")
                    if not others:
                        style.empty("check_circle_outline", "No model server runs that modelbench didn't start.")
                    style.hint("modelbench never stops, restarts or benchmarks a server it didn't start, and "
                               "refuses to start one while another runs.").classes("mt-2")
            with ui.column().classes("gap-0 min-w-0"):
                style.section("Ports kept free")
                with style.card().classes("gap-2"):
                    style.kv([(str(port), what) for port, what in app.RESERVED_PORTS.items()])
                    style.hint("modelbench never starts a server, or itself, on these ports.")

        style.section("Planned")
        with ui.element("div").classes("mb-brain-grid"):
            for title, icon, about in PLANNED:
                with style.card().classes("mb-plan"):
                    with ui.element("div").classes("top"):
                        with ui.element("div").classes("ic"):
                            ui.icon(icon, size="18px")
                        ui.label(title).classes("name")
                        style.pill("planned")
                    ui.label(about[0].upper() + about[1:] + ".").classes("mb-hint")
