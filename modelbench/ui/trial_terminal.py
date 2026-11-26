"""A trial's terminal page (ticket 20): omp's TUI in the browser, over the pseudo-terminal the app process owns. Closing
the page leaves the process running; opening it again redraws the current screen and goes on live. Also a stopgap start
form until the trial launcher (ticket 22) starts trials from briefs."""

import json
import shutil
from datetime import datetime
from pathlib import Path

from nicegui import core, ui

from .. import config, trial_isolation, trial_terminal


def trial_start_page():
    ui.label("Start omp on a goal").classes("text-h5")
    ui.label("A stopgap until the trial launcher (ticket 22) starts trials from briefs: runs omp in goal mode on a "
             "workspace folder and opens its terminal. Typing into the terminal marks the trial intervened.").classes(
        "text-sm")
    workspace = ui.input("workspace folder", placeholder="D:/some/folder").classes("w-full").mark("trial-workspace")
    goal = ui.textarea("goal").classes("w-full").mark("trial-goal")
    omp = ui.input("omp executable", value="omp").classes("w-full").mark("trial-omp")
    note = ui.label().classes("text-sm")

    def start():
        folder = Path(workspace.value.strip())
        if not folder.is_dir():
            note.text = f"no such folder: {folder}"
            return
        if not goal.value.strip():
            note.text = "write the goal first"
            return
        exe = shutil.which(omp.value.strip() or "omp")
        if exe is None:
            note.text = f"{omp.value!r} not found on PATH"
            return
        trial_id = datetime.now().strftime("t%Y%m%d-%H%M%S")
        trial_dir = config.trial_dir(trial_id)
        argv = trial_terminal.omp_goal_argv(exe, folder, goal.value.strip(), trial_dir / "sessions")
        trial_terminal.start(trial_id, argv, folder, folder=trial_dir)
        ui.navigate.to(f"/trials/{trial_id}/terminal")

    ui.button("Start", on_click=start).mark("trial-start")


def _value(value):
    return "(omp's default)" if value is None else json.dumps(value, ensure_ascii=False)


def trial_settings(folder):
    """Whether the trial ran on its own omp settings (ticket 19) and how they differ from the owner's live config."""
    state = trial_isolation.separation(folder)
    if not state["separated"]:
        ui.label(state["note"]).classes("text-sm text-warning").mark("trial-settings")
        return
    agent = state["record"]["agent_dir"]
    ui.label(f"Ran on its own omp settings: {agent}").classes("text-sm").mark("trial-settings")
    try:
        rows = trial_isolation.live_diff(agent)
    except (trial_isolation.Refused, OSError, ValueError) as exc:
        ui.label(f"No comparison with the live config: {exc}").classes("text-sm")
        return
    if rows is None:
        ui.label(f"No live omp config at {trial_isolation.LIVE_CONFIG} to compare with.").classes("text-sm")
        return
    with ui.expansion(f"{len(rows)} setting(s) differ from your live config ({trial_isolation.LIVE_CONFIG})",
                      value=True).classes("w-full"):
        for r in rows:
            ui.label(f"{r['key']}: trial {_value(r['trial'])}, live {_value(r['live'])}").classes("text-sm font-mono")


def trial_terminal_page(trial_id: str):
    term = trial_terminal.get(trial_id)
    folder = config.trial_dir(trial_id)
    ui.label(f"Trial {trial_id}").classes("text-h5")
    trial_settings(folder)
    if term is None:
        ui.label("No terminal for this trial in this app session (it ends with the app).").classes("text-sm")
        if (folder / "terminal.log").exists():
            ui.label(f"Its session log: {folder / 'terminal.log'}").classes("text-sm")
        return
    state = ui.label().classes("text-sm").mark("trial-state")

    def refresh():
        marks = trial_terminal.intervened(term.folder)
        process = "running" if term.alive else f"exited with code {term.exit_code}"
        state.text = f"process {process}; " + (
            f"intervened {len(marks)} time(s), first at {marks[0]['time']}" if marks else "not intervened")

    refresh()
    ui.timer(1.0, refresh)
    xterm = ui.xterm({"cursorBlink": True, "scrollback": 5000}).classes("w-full").style("height: 70vh")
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
