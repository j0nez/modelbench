"""A trial's terminal page (ticket 20): omp's TUI in the browser, over the pseudo-terminal the app process owns. Closing
the page leaves the process running; opening it again redraws the current screen and goes on live. Trials start from
the launcher (`/trials/new`, ticket 22), which replaced ticket 20's stopgap start form."""

import json

from nicegui import core, ui

from .. import config, trial_isolation, trial_terminal
from . import style


def _value(value):
    return "(omp's default)" if value is None else json.dumps(value, ensure_ascii=False)


def trial_settings(folder):
    """Whether the trial ran on its own omp settings (ticket 19) and how they differ from the owner's live config."""
    state = trial_isolation.separation(folder)
    if not state["separated"]:
        with ui.row().classes("items-start gap-2 no-wrap mt-2"):
            ui.icon("warning", size="18px").classes("text-warning")
            ui.label(state["note"]).classes("text-sm text-warning").mark("trial-settings")
        return
    agent = state["record"]["agent_dir"]
    with ui.row().classes("items-start gap-2 no-wrap mt-2"):
        ui.icon("verified_user", size="18px").classes("text-positive")
        ui.label(f"Ran on its own omp settings: {agent}").classes("text-sm").mark("trial-settings")
    try:
        rows = trial_isolation.live_diff(agent)
    except (trial_isolation.Refused, OSError, ValueError) as exc:
        ui.label(f"No comparison with the live config: {exc}").classes("text-sm")
        return
    live = trial_isolation.live_config()
    if rows is None:
        ui.label(f"No live omp config at {live} to compare with." if live else
                 "No live omp config to compare with (the omp_live_config setting is empty).").classes("text-sm")
        return
    with ui.expansion(f"{len(rows)} setting(s) differ from your live config ({live})",
                      value=True).classes("w-full mt-2"):
        for r in rows:
            ui.label(f"{r['key']}: trial {_value(r['trial'])}, live {_value(r['live'])}").classes("mb-mono")


def trial_terminal_page(trial_id: str):
    term = trial_terminal.get(trial_id)
    folder = config.trial_dir(trial_id)
    with ui.column().classes("mb-page"):
        with style.header(f"Trial {trial_id}", "The agent's terminal, live. What you type goes to the agent and "
                          "marks the trial as intervened."):
            if trial_id.isascii() and trial_id.isdigit():
                ui.button("Trial page", icon="open_in_new", on_click=lambda: ui.navigate.to(f"/trials/{trial_id}"),
                          color=None).props("flat")
        with style.card():
            if term is None:
                style.empty("terminal", "No terminal for this trial in this app session (it ends with the app).")
                if (folder / "terminal.log").exists():
                    ui.label("Its session log:").classes("mb-small")
                    ui.label(str(folder / "terminal.log")).classes("mb-cmd w-full")
            else:
                terminal_panel(term)
        trial_settings(folder)


def terminal_panel(term, height="70vh"):
    """The terminal's state line and xterm for the live terminal `term` (the live view puts it beside the trial's
    other panels)."""
    state = ui.label().classes("mb-small").mark("trial-state")

    def refresh():
        marks = trial_terminal.intervened(term.folder)
        process = "running" if term.alive else f"exited with code {term.exit_code}"
        state.text = f"process {process}; " + (
            f"intervened {len(marks)} time(s), first at {marks[0]['time']}" if marks else "not intervened")

    refresh()
    ui.timer(1.0, refresh)
    xterm = ui.xterm({"cursorBlink": True, "scrollback": 5000}).classes("w-full").style(f"height: {height}")
    attached = []

    def live(data):  # runs on the reader thread: hand the write to the event loop
        def write():
            if not xterm.is_deleted:
                xterm.write(data)

        core.loop.call_soon_threadsafe(write)

    def attach(cols=None, rows=None):
        """Once, at the page's own size: resize, redraw the screen, then follow live output."""
        if attached:
            return
        attached.append(True)
        if cols and rows:
            term.resize(cols, rows)
        xterm.write(term.snapshot())
        term.subscribe(live)

    xterm.on_data(lambda e: term.send(e.data))
    xterm.on_resize(lambda e: attach(e.cols, e.rows) if not attached else term.resize(e.cols, e.rows))
    ui.timer(0.3, xterm.fit, once=True)
    ui.timer(2.0, attach, once=True)  # in case the browser never reports a size
    ui.context.client.on_disconnect(lambda: term.unsubscribe(live))
