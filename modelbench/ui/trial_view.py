"""A trial's live view and the trials list (benchmarking ticket 24).

`/trials/<id>` shows a trial beside its terminal (ticket 20) while the app holds one, else from what the trial stored:
the latest screenshot and the history strip (repeated frames marked), the workspace's folder tree with a file viewer,
the live stats and the gate's verdict per check, the settings and how they differ from the owner's live omp config,
and the request log. A running trial's panels follow it every `LIVE_EVERY` seconds; a finished trial's are read once.
`/trials` lists the trials with filters, diffs two of them and links to a clone (`/trials/clone/<id>`, the launcher
filled in from the stored trial).

A trial that runs several sessions (a loop, ticket 28) shows the session now running in the terminal and, beside it, the
list of sessions so far (number, prompt, start, length, whether a commit was made); when a session ends the page
switches to the next one by itself, and a finished session's screen replays from its `terminal.log`. The loop's
controls: pause after this session, resume, stop after this session or now.

A trial that did not reach the research inbox (ticket 41) shows why, with a retry.
"""

import json

from fastapi import HTTPException
from fastapi.responses import FileResponse
from nicegui import app as nice_app
from nicegui import run as nice_run
from nicegui import ui

from .. import app, proxy, research_inbox, trial_loop, trial_stats, trial_terminal, trials
from .. import trial_view as data
from .trial_terminal import terminal_panel, trial_settings

RUNNING = trials.RUNNING

LIVE_EVERY = 2.0  # seconds between two reads of a running trial's folder
STATS_EVERY = 5  # ... of which the stats (they read every session log) are collected every this many reads


@nice_app.get("/trial-files/{trial_id}/{where}/{name}")
def trial_file(trial_id: str, where: str, name: str):
    """A screenshot of a trial (`screen`: workspace/screens, `history`: its history folder) for the page's images."""
    if not (trial_id.isascii() and trial_id.isdigit()) or where not in ("screen", "history"):
        raise HTTPException(404)
    try:
        path = data.screen_path(data.folder(trial_id), name, history=where == "history")
    except ValueError:
        raise HTTPException(404) from None
    if path is None:
        raise HTTPException(404)
    return FileResponse(path, headers={"Cache-Control": "no-store"})


def _show(field, value):
    if field == "network":
        return proxy.network_mark(bool(value))
    if value is None:
        return "(not set)"
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _screens(run_id):
    trial = data.folder(run_id)
    shots = data.screens(trial)
    history = shots["history"]
    repeats = sum(1 for h in history if h["repeat"])
    if shots["latest"]:
        stamp = (trial / "workspace" / data.SCREENS / shots["latest"]).stat().st_mtime_ns
        ui.image(f"/trial-files/{run_id}/screen/{shots['latest']}?v={stamp}").classes("w-full").style(
            "max-width: 40rem")
        ui.label(f"latest: {shots['latest']}").classes("text-sm")
    else:
        ui.label("No screenshot yet.").classes("text-sm")
    ui.label(f"{len(history)} frames, {repeats} repeated").classes("text-sm").mark("trial-frames")
    with ui.row().classes("gap-2 flex-wrap"):
        for h in history:
            with ui.column().classes("gap-0" + (" border-2 border-warning" if h["repeat"] else "")):
                ui.image(f"/trial-files/{run_id}/history/{h['name']}").classes("w-32")
                ui.label(f"{h['name']} (repeat)" if h["repeat"] else h["name"]).classes("text-xs")


def _tree(run_id, show):
    workspace = data.folder(run_id) / "workspace"
    entries = data.tree(workspace)
    if not entries:
        ui.label("The workspace is empty or not made yet.").classes("text-sm")
    for e in entries:
        pad = f"padding-left: {e['depth'] * 1.2}rem"
        if e["dir"]:
            ui.label(e["name"] + "/").classes("text-sm font-bold").style(pad)
        else:
            ui.button(e["name"], on_click=lambda _, p=e["path"]: show(p)).props("flat dense no-caps").classes(
                "text-sm").style(pad).mark(f"trial-file-{e['path']}")


def _viewer(run_id, box, rel):
    box.clear()
    with box:
        try:
            got = data.read_file(data.folder(run_id) / "workspace", rel)
        except ValueError as exc:
            ui.label(str(exc)).classes("text-sm text-negative")
            return
        ui.label(f"{rel} ({got['size']} bytes)").classes("text-sm font-bold")
        if got["binary"]:
            ui.label(f"binary file ({got['size']} bytes), not shown").classes("text-sm")
            return
        if got["truncated"]:
            ui.label(f"only the first {data.MAX_FILE} bytes are shown").classes("text-sm text-warning")
        ui.label(got["text"]).classes("text-xs font-mono whitespace-pre-wrap").style(
            "max-height: 24rem; overflow: auto")


def _stats(run_id):
    with app.store() as store:
        run = store.run(run_id)
        try:
            lines = trial_stats.render(data.stats(store, run_id))
        except Exception as exc:  # a half-written log must not blank the page
            lines = [f"stats not readable now: {type(exc).__name__}: {exc}"]
    for line in lines:
        ui.label(line).classes("text-sm")
    verdict = data.gate(run)
    if verdict is None:
        ui.label("No gate verdict yet" if run["status"] in RUNNING else "The gate did not run for this trial"
                 ).classes("text-sm").mark("trial-gate")
        return
    if verdict.get("error"):
        ui.label(f"Gate: no verdict ({verdict['error']})").classes("text-sm text-warning").mark("trial-gate")
        return
    ui.label("Gate: " + ("passes" if verdict["ok"] else "fails")).classes("text-sm font-bold").mark("trial-gate")
    for c in verdict["checks"]:
        ui.label(f"{c['id']}: {'ok' if c['ok'] else 'FAIL'} ({c['level']}) {c['detail']}").classes(
            "text-sm" + ("" if c["ok"] else " text-negative"))


def _settings(run):
    info = data.settings(run)
    ui.label(f"network: {info['network']}").classes("text-sm").mark("trial-network")
    for step, model in info["models"].items():
        ui.label(f"model for step {step}: {model}").classes("text-sm")
    ui.label("tools: " + (", ".join(f"{t['name']} ({t['kind']})" for t in info["tools"]) or "none")).classes("text-sm")
    for key, value in info["changes"].items():
        ui.label(f"change {key}: {json.dumps(value, ensure_ascii=False)}").classes("text-sm font-mono")
    if info["time_limit_s"]:
        ui.label(f"time limit {info['time_limit_s']} s").classes("text-sm")
    trial_settings(data.folder(run["id"]))


def _requests(run_id):
    log = data.request_log(data.folder(run_id))
    ui.label(f"{log['total']} requests" + (f", the last {len(log['rows'])} shown" if log["total"] > len(log["rows"])
                                          else "")).classes("text-sm")
    for r in reversed(log["rows"]):
        ui.label(f"{r['utc']} {r['method']} {r['path']} status {r['status']}, prompt {r['prompt_tokens']}, "
                 f"output {r['completion_tokens']}, tools {r['tool_bytes']} B, {r['ms']} ms").classes(
            "text-xs font-mono")
        if r["changed"]:
            ui.label("proxy changed: " + "; ".join(r["changed"])).classes("text-xs font-mono pl-4")


MAX_REPLAY = 600_000  # bytes of a session's terminal.log the replay writes (its end, when longer)


def _clock(stamp):
    return (stamp or "")[11:19]


def _commit_text(s):
    if s.get("commit") is None and s.get("end"):  # the trial ended in it: omp may have written on, git was not read
        return "commit not checked (the trial ended in it)"
    if not s.get("commit"):
        return "no commit"
    return "commit (its own)" if s.get("own_commit") else "commit (the harness's, leftovers)"


def _loop_state(loop, ctrl=None):
    if loop["state"] == "ended":
        return f"loop stopped by {loop['stopped_by']}" if loop.get("stopped_by") else "loop ended"
    if loop["state"] == "paused":
        return "loop paused: no session runs until you resume"
    asked = ctrl.pause_requested if ctrl is not None else loop.get("pause_requested")
    return "loop running; it pauses after this session" if asked else "loop running"


def _sessions(run_id, replay):
    """The loop's sessions so far, the state and the controls (for a trial that ran several sessions)."""
    loop = trial_loop.read(data.folder(run_id))
    if loop is None:
        return
    ctrl = trial_loop.control(run_id)
    ui.label("Sessions").classes("text-h6")
    ui.label(_loop_state(loop, ctrl)).classes("text-sm font-bold").mark("trial-loop-state")
    if loop.get("paused_s"):
        ui.label(f"paused for {loop['paused_s']} s in all (not counted in the time limit)").classes("text-sm")
    if ctrl is not None and loop["state"] != "ended":
        with ui.row().classes("gap-2"):
            ui.button("Pause after this session", on_click=ctrl.pause_after).props("dense no-caps").mark(
                "trial-pause")
            ui.button("Resume", on_click=ctrl.resume).props("dense no-caps").mark("trial-resume")
            ui.button("Stop after this session", on_click=lambda: ctrl.stop("after")).props("dense no-caps").mark(
                "trial-stop-after")
            ui.button("Stop now", on_click=lambda: ctrl.stop("now")).props("dense no-caps color=negative").mark(
                "trial-stop-now")
    with ui.column().classes("gap-0").mark("trial-sessions"):
        for s in loop["sessions"]:
            commit = _commit_text(s)
            length = f"{s['seconds']} s" if s.get("seconds") is not None else "running"
            with ui.row().classes("items-center gap-2"):
                ui.label(f"#{s['n']} {s['label']}: started {_clock(s['started'])}, {length}, "
                         f"{s['end'] or 'running'}, {commit}").classes("text-sm font-mono")
                if s.get("end") and s.get("log"):
                    ui.button("replay", on_click=lambda _, n=s["n"], log=s["log"]: replay(n, log)).props(
                        "flat dense no-caps").mark(f"trial-replay-{s['n']}")


def _replay_text(run_id, rel):
    root = data.folder(run_id).resolve()
    path = (root / rel).resolve()
    if root not in path.parents or not path.is_file():
        return None
    return path.read_bytes()[-MAX_REPLAY:].decode("utf-8", "replace")


@ui.refreshable
def _inbox_row(run_id):
    """Whether the trial reached the research inbox (ticket 41); a failed copy shows its reason and a retry."""
    with app.store() as s:
        info = data.inbox(s.run(run_id))
    if not info:
        return

    async def retry():
        def run():
            with app.store() as s:
                return research_inbox.retry(s, run_id)
        try:
            await nice_run.io_bound(run)
        except ValueError as exc:
            ui.notify(str(exc), type="negative")
        _inbox_row.refresh()

    with ui.row().classes("items-center gap-2"):
        if info["status"] == "copied":
            ui.label(f"In the research inbox: {info['folder']}").classes("text-sm").mark("trial-inbox")
        else:
            ui.label(f"Not in the research inbox: {info.get('error')}").classes("text-sm text-warning").mark(
                "trial-inbox")
            ui.button("Retry", icon="refresh", on_click=retry).props("flat dense").mark("inbox-retry")


def trial_view_page(trial_id: str):
    with app.store() as s:
        run = s.run(int(trial_id)) if trial_id.isascii() and trial_id.isdigit() else None
    if run is None or run["kind"] != trials.KIND:
        ui.label(f"No trial {trial_id}.").classes("text-sm")
        return
    run_id = run["id"]
    cfg = run["config"]
    ui.label(f"Trial {run_id}").classes("text-h5")
    ui.label(f"{cfg['brief']} by {cfg['workflow']}, profile {cfg['profile']}, {run['status']}"
             + (f"; tags {', '.join(cfg['tags'])}" if cfg.get("tags") else "")
             + ("; the owner typed into it" + (" (added to comparisons)" if (run.get("result") or {}).get(
                 "intervened_added") else ", left out of comparisons") if (run.get("result") or {}).get("intervened")
                else "")).classes("text-sm")
    with ui.row():
        ui.link("clone", f"/trials/clone/{run_id}")
        ui.link("all trials", "/trials")
    _inbox_row(run_id)
    shown = {"term": None, "replay": None, "made": False}
    with ui.row().classes("w-full no-wrap gap-4 items-start"):
        box = ui.column().classes("w-1/2")

        def show_live():
            """The trial's live terminal; the next session's, once a loop has moved on to it."""
            term = trial_terminal.get(str(run_id))
            if shown["replay"] is not None or (shown["made"] and term is shown["term"]):
                return
            shown.update(term=term, made=True)
            box.clear()
            with box:
                if term is not None:
                    terminal_panel(term, height="60vh")
                else:
                    ui.label("No live terminal; showing what the trial stored.").classes("text-sm")

        def replay(n, rel):
            text = _replay_text(run_id, rel)
            shown["replay"] = n
            box.clear()
            with box:
                ui.label(f"Session {n}, replayed from its terminal.log").classes("text-sm font-bold")

                def back():
                    shown["replay"] = None
                    show_live()
                ui.button("back to the live terminal", on_click=back).props("flat dense no-caps")
                if text is None:
                    ui.label("Its terminal.log is not there.").classes("text-sm")
                    return
                xterm = ui.xterm({"scrollback": 5000, "disableStdin": True}).classes("w-full").style("height: 60vh")
                ui.timer(0.5, lambda: xterm.write(text), once=True)

        show_live()
        with ui.column().classes("flex-1 min-w-0"):
            sessions = ui.refreshable(_sessions)
            sessions(run_id, replay)
            shots = ui.refreshable(_screens)
            shots(run_id)
            with ui.expansion("Stats and gate verdict", value=True).classes("w-full"):
                stats = ui.refreshable(_stats)
                with ui.column().classes("gap-0"):
                    stats(run_id)
            with ui.expansion("Workspace files", value=True).classes("w-full"):
                viewer = ui.column().classes("w-full gap-0")
                tree = ui.refreshable(_tree)
                with ui.column().classes("gap-0"):
                    tree(run_id, lambda rel: _viewer(run_id, viewer, rel))
            with ui.expansion("Settings", value=True).classes("w-full"):
                _settings(run)
            with ui.expansion("Request log").classes("w-full"):
                log = ui.refreshable(_requests)
                log(run_id)
    if run["status"] not in RUNNING:
        return
    ticks = [0]

    def follow():
        ticks[0] += 1
        with app.store() as s:
            now = s.run(run_id)
        sessions.refresh(run_id, replay)
        show_live()
        shots.refresh(run_id)
        tree.refresh(run_id, lambda rel: _viewer(run_id, viewer, rel))
        log.refresh(run_id)
        if ticks[0] % STATS_EVERY == 1 or now["status"] not in RUNNING:
            stats.refresh(run_id)
        if now["status"] not in RUNNING:
            timer.active = False

    timer = ui.timer(LIVE_EVERY, follow)


def trials_page():
    ui.label("Trials").classes("text-h5")
    with app.store() as s:
        every = trials.filter_trials(s)
    values = lambda get: sorted({v for r in every for v in get(r["config"]) if v})  # noqa: E731
    with ui.row().classes("items-end gap-2"):
        pick = {
            "brief": ui.select(values(lambda c: [c["brief"]]), label="brief", clearable=True).classes("w-44").mark(
                "trials-brief"),
            "workflow": ui.select(values(lambda c: [c["workflow"]]), label="workflow", clearable=True).classes(
                "w-40").mark("trials-workflow"),
            "model": ui.select(values(lambda c: c["arm"]["models"].values()), label="model", clearable=True).classes(
                "w-40").mark("trials-model"),
            "tag": ui.select(values(lambda c: c.get("tags") or []), label="tag", clearable=True).classes(
                "w-32").mark("trials-tag")}
        intervened = ui.select(["any", "yes", "no"], label="intervened", value="any").classes("w-28").mark(
            "trials-intervened")
        network = ui.select(["any", "on", "soft-off"], label="network", value="any").classes("w-28").mark(
            "trials-network")
        ui.link("New trial", "/trials/new")
    box = ui.column().classes("gap-1")

    def show():
        box.clear()
        with app.store() as s:
            rows = trials.filter_trials(
                s, **{k: w.value or None for k, w in pick.items()},
                intervened=None if intervened.value == "any" else intervened.value == "yes",
                network=None if network.value == "any" else network.value == "on")
        with box:
            ui.label(f"{len(rows)} trial(s)").classes("text-sm")
            for r in rows:
                cfg, result = r["config"], r.get("result") or {}
                gate = result.get("gate")
                verdict = "no gate verdict" if not gate or gate.get("ok") is None else \
                    "gate passes" if gate["ok"] else "gate fails"
                note = ""
                if result.get("intervened"):
                    note = ", intervened" + (" (added)" if result.get("intervened_added") else " (left out)")
                with ui.row().classes("items-center gap-3"):
                    ui.label(f"#{r['id']} {cfg['brief']} / {cfg['workflow']} / "
                             f"{', '.join(cfg['arm']['models'].values())} / {r['status']} / network "
                             f"{proxy.network_mark(bool(cfg.get('network')))} / {verdict}{note}"
                             + (f" / tags {', '.join(cfg['tags'])}" if cfg.get("tags") else "")).classes("text-sm")
                    ui.link("open", f"/trials/{r['id']}")
                    ui.link("clone", f"/trials/clone/{r['id']}")

    for w in (*pick.values(), intervened, network):
        w.on_value_change(lambda _: show())
    show()
    ui.label("Diff two trials' settings").classes("text-h6 mt-4")
    options = {r["id"]: f"trial {r['id']}" for r in every}
    with ui.row().classes("items-end gap-2"):
        a = ui.select(options, label="A").classes("w-32").mark("trials-a")
        b = ui.select(options, label="B").classes("w-32").mark("trials-b")
        out = ui.column().classes("gap-0")

        def compare():
            out.clear()
            if a.value is None or b.value is None:
                ui.notify("choose two trials", type="warning")
                return
            with app.store() as s:
                rows = trials.diff(s.run(a.value), s.run(b.value))
            with out:
                if not rows:
                    ui.label("The settings do not differ.").classes("text-sm")
                for r in rows:
                    ui.label(f"{r['field']}: {_show(r['field'], r['a'])}, {_show(r['field'], r['b'])}").classes(
                        "text-sm font-mono")

        ui.button("Diff", on_click=compare).mark("trials-diff")
