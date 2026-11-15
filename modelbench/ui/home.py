"""Home: what the PC is doing. For now the servers the app started; ticket 03 builds the full page."""

from nicegui import ui

from .shared import SESSIONS, _other_servers, _server_state


def home_page():
    ui.label("Home").classes("text-xl")
    sessions = dict(SESSIONS.by_server)
    if not sessions:
        ui.label("No server running.").classes("text-sm")
        ui.link("Start one on the Servers page", "/servers").classes("text-sm")
    for name, session in sessions.items():
        with ui.card().props("flat bordered").classes("p-3 gap-1 min-w-[20rem]"):
            state = _server_state(session)
            ui.label(session.model["name"]).classes("font-medium")
            ui.label(f"{name} · {state} · http://{session.launch.host}:{session.launch.port}").classes("text-sm")
            if session.run_id:
                ui.link(f"run {session.run_id} (log, telemetry)", f"/run/{session.run_id}").classes("text-sm")
    others = _other_servers()
    if others:
        ui.label("Not modelbench's, hands off: " + ", ".join(f"{n} (pid {pid})" for n, pid in others)).classes(
            "text-sm text-gray-500")
