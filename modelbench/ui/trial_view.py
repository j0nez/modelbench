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
from . import style
from .shared import STATUS_COLOURS
from .trial_terminal import terminal_panel, trial_settings

RUNNING = trials.RUNNING

LIVE_EVERY = 2.0  # seconds between two reads of a running trial's folder
STATS_EVERY = 5  # ... of which the stats (they read every session log) are collected every this many reads

CSS = """
.mb-row .id{font-family:"Cascadia Mono",Consolas,monospace;font-size:12.5px;color:var(--text-3)}
.mb-row .meta{overflow-wrap:anywhere}
.mb-list{padding:0;gap:0}
.mb-lines .q-item{min-height:0}
.mb-line{font-size:13px;line-height:1.55}
.mb-frames{display:flex;flex-wrap:wrap;gap:8px}
.mb-frame{display:flex;flex-direction:column;gap:2px;width:8rem}
.mb-frame img,.mb-frame .q-img{border-radius:4px;border:1px solid var(--border)}
.mb-frame.repeat .q-img{outline:2px solid var(--warn)}
.mb-diff{display:grid;grid-template-columns:max-content minmax(0,1fr) minmax(0,1fr);column-gap:18px;row-gap:4px;
  font-size:13px}
.mb-diff .h{color:var(--text-3);font-size:12px;font-weight:650}
.mb-diff .v{font-family:"Cascadia Mono",Consolas,monospace;font-size:12px;overflow-wrap:anywhere}
.mb-xp .q-expansion-item__content{padding:0 16px 14px}
.mb-xp .nicegui-column:empty{display:none}
"""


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


def _status(status):
    return style.pill(status, STATUS_COLOURS.get(status, "grey"))


def _screens(run_id):
    trial = data.folder(run_id)
    shots = data.screens(trial)
    history = shots["history"]
    repeats = sum(1 for h in history if h["repeat"])
    if shots["latest"]:
        stamp = (trial / "workspace" / data.SCREENS / shots["latest"]).stat().st_mtime_ns
        ui.image(f"/trial-files/{run_id}/screen/{shots['latest']}?v={stamp}").classes("w-full rounded").style(
            "max-width: 40rem")
        ui.label(f"latest: {shots['latest']}").classes("mb-small")
    else:
        style.empty("image_not_supported", "No screenshot yet. The agent's shot tool saves them as it works.")
    ui.label(f"{len(history)} frames, {repeats} repeated").classes("mb-small").mark("trial-frames").tooltip(
        "A repeated frame looks the same as the one before it: the page did not change between two shots.")
    if history:
        with ui.element("div").classes("mb-frames"):
            for h in history:
                with ui.element("div").classes("mb-frame" + (" repeat" if h["repeat"] else "")):
                    ui.image(f"/trial-files/{run_id}/history/{h['name']}").classes("w-32")
                    ui.label(f"{h['name']} (repeat)" if h["repeat"] else h["name"]).classes(
                        "mb-small" + (" text-warning" if h["repeat"] else ""))


def _tree(run_id, show):
    workspace = data.folder(run_id) / "workspace"
    entries = data.tree(workspace)
    if not entries:
        style.empty("folder_off", "The workspace is empty or not made yet.")
    for e in entries:
        pad = f"padding-left: {e['depth'] * 1.2}rem"
        if e["dir"]:
            with ui.row().classes("items-center gap-1 no-wrap").style(pad):
                ui.icon("folder", size="16px").classes("text-grey-6")
                ui.label(e["name"] + "/").classes("text-sm font-medium")
        else:
            ui.button(e["name"], icon="description", on_click=lambda _, p=e["path"]: show(p), color=None).props(
                "flat dense no-caps align=left").classes("text-sm").style(pad).mark(f"trial-file-{e['path']}")


def _viewer(run_id, box, rel):
    box.clear()
    with box:
        try:
            got = data.read_file(data.folder(run_id) / "workspace", rel)
        except ValueError as exc:
            ui.label(str(exc)).classes("text-sm text-negative")
            return
        ui.label(f"{rel} ({got['size']} bytes)").classes("text-sm font-medium mb-mono")
        if got["binary"]:
            ui.label(f"binary file ({got['size']} bytes), not shown").classes("mb-small")
            return
        if got["truncated"]:
            ui.label(f"only the first {data.MAX_FILE} bytes are shown").classes("text-sm text-warning")
        ui.label(got["text"]).classes("mb-cmd w-full").style("max-height: 24rem; overflow: auto; word-break: normal")


def _stats(run_id):
    with app.store() as store:
        run = store.run(run_id)
        try:
            lines = trial_stats.render(data.stats(store, run_id))
        except Exception as exc:  # a half-written log must not blank the page
            lines = [f"stats not readable now: {type(exc).__name__}: {exc}"]
    for line in lines:
        ui.label(line).classes("mb-line")
    verdict = data.gate(run)
    ui.separator().classes("my-2")
    if verdict is None:
        ui.label("No gate verdict yet" if run["status"] in RUNNING else "The gate did not run for this trial"
                 ).classes("mb-line text-grey-6").mark("trial-gate")
        return
    if verdict.get("error"):
        ui.label(f"Gate: no verdict ({verdict['error']})").classes("mb-line text-warning").mark("trial-gate")
        return
    ui.label("Gate: " + ("passes" if verdict["ok"] else "fails")).classes(
        "text-sm font-bold " + ("text-positive" if verdict["ok"] else "text-negative")).mark("trial-gate")
    with ui.element("div").classes("mb-kv").style("grid-template-columns: max-content max-content minmax(0,1fr)"):
        for c in verdict["checks"]:
            ui.label(c["id"]).classes("mb-mono")
            style.pill("ok" if c["ok"] else "FAIL", "positive" if c["ok"] else "negative").tooltip(
                f"level {c['level']}: " + ("a failed check fails the gate" if c["level"] == "fail" else
                                           "reported, does not decide the verdict"))
            ui.label(f"({c['level']}) {c['detail']}").classes("mb-line" + ("" if c["ok"] else " text-negative"))


def _settings(run):
    info = data.settings(run)
    with ui.element("div").classes("mb-kv"):
        ui.label("network").classes("k")
        ui.label(info["network"]).classes("v").mark("trial-network")
        for step, model in info["models"].items():
            ui.label(f"model, step {step}").classes("k")
            ui.label(model).classes("v")
        ui.label("tools").classes("k")
        ui.label(", ".join(f"{t['name']} ({t['kind']})" if t["kind"] else t["name"] for t in info["tools"])
                 or "none").classes("v")
        for key, value in info["changes"].items():
            ui.label(f"change {key}").classes("k")
            ui.label(json.dumps(value, ensure_ascii=False)).classes("v mb-mono")
        if info["time_limit_s"]:
            ui.label("time limit").classes("k")
            ui.label(f"{info['time_limit_s']} s").classes("v")
    trial_settings(data.folder(run["id"]))


def _requests(run_id):
    log = data.request_log(data.folder(run_id))
    ui.label(f"{log['total']} requests" + (f", the last {len(log['rows'])} shown" if log["total"] > len(log["rows"])
                                          else "")).classes("mb-small")
    for r in reversed(log["rows"]):
        ui.label(f"{r['utc']} {r['method']} {r['path']} status {r['status']}, prompt {r['prompt_tokens']}, "
                 f"output {r['completion_tokens']}, tools {r['tool_bytes']} B, {r['ms']} ms").classes(
            "mb-mono text-xs")
        if r["changed"]:
            ui.label("proxy changed: " + "; ".join(r["changed"])).classes("mb-mono text-xs pl-4 text-warning")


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
    with style.card():
        ui.label("Sessions").classes("text-subtitle1 text-weight-medium")
        ui.label(_loop_state(loop, ctrl)).classes("text-sm font-bold").mark("trial-loop-state")
        if loop.get("paused_s"):
            ui.label(f"paused for {loop['paused_s']} s in all (not counted in the time limit)").classes("mb-small")
        if ctrl is not None and loop["state"] != "ended":
            with ui.row().classes("gap-2"):
                ui.button("Pause after this session", icon="pause", on_click=ctrl.pause_after, color=None).props(
                    "outline dense").mark("trial-pause")
                ui.button("Resume", icon="play_arrow", on_click=ctrl.resume, color=None).props("outline dense").mark(
                    "trial-resume")
                ui.button("Stop after this session", on_click=lambda: ctrl.stop("after"), color=None).props(
                    "outline dense").mark("trial-stop-after")
                ui.button("Stop now", icon="stop", on_click=lambda: ctrl.stop("now")).props(
                    "dense color=negative").mark("trial-stop-now")
        with ui.column().classes("w-full gap-1").mark("trial-sessions"):
            for s in loop["sessions"]:
                commit = _commit_text(s)
                length = f"{s['seconds']} s" if s.get("seconds") is not None else "running"
                with ui.row().classes("items-center gap-2 no-wrap w-full"):
                    ui.label(f"#{s['n']} {s['label']}").classes("text-sm font-medium mb-mono").style(
                        "min-width: 7rem")
                    ui.label(f"started {_clock(s['started'])}, {length}, {s['end'] or 'running'}, {commit}").classes(
                        "mb-small min-w-0")
                    ui.space()
                    if s.get("end") and s.get("log"):
                        ui.button("Replay", icon="replay", color=None,
                                  on_click=lambda _, n=s["n"], log=s["log"]: replay(n, log)).props(
                            "flat dense").mark(f"trial-replay-{s['n']}")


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

    with ui.row().classes("items-center gap-2 mb-2"):
        if info["status"] == "copied":
            ui.icon("inbox", size="18px").classes("text-positive")
            ui.label(f"In the research inbox: {info['folder']}").classes("text-sm").mark("trial-inbox")
        else:
            ui.icon("warning", size="18px").classes("text-warning")
            ui.label(f"Not in the research inbox: {info.get('error')}").classes("text-sm text-warning").mark(
                "trial-inbox")
            ui.button("Retry", icon="refresh", on_click=retry, color=None).props("flat dense").mark("inbox-retry")


def _panel(title, value=True):
    return ui.expansion(title, value=value).classes("w-full mb-xp")


def trial_view_page(trial_id: str):
    ui.add_css(CSS)
    page = ui.column().classes("mb-page")
    with app.store() as s:
        run = s.run(int(trial_id)) if trial_id.isascii() and trial_id.isdigit() else None
    if run is None or run["kind"] != trials.KIND:
        with page:
            style.header("Trial")
            style.empty("search_off", f"No trial {trial_id}.")
            ui.link("All trials", "/trials")
        return
    with page:
        _trial(run)


def _trial(run):
    run_id = run["id"]
    cfg = run["config"]
    result = run.get("result") or {}
    with style.header(f"Trial {run_id}", f"Brief {cfg['brief']}, built by the {cfg['workflow']} workflow on profile "
                      f"{cfg['profile']}."):
        ui.button("Clone", icon="content_copy", on_click=lambda: ui.navigate.to(f"/trials/clone/{run_id}"),
                  color=None).props("outline").tooltip("A new trial with these settings filled in")
        ui.button("All trials", icon="list", on_click=lambda: ui.navigate.to("/trials"), color=None).props("flat")
    with ui.row().classes("items-center gap-2 mb-3"):
        _status(run["status"])
        for tag in cfg.get("tags") or []:
            style.pill(tag, "primary")
        if result.get("intervened"):
            added = result.get("intervened_added")
            style.pill("intervened", "warning").tooltip("The owner typed into its terminal")
            ui.label("the owner typed into it" + (" (added to comparisons)" if added else
                                                  ", left out of comparisons")).classes("mb-small")
    _inbox_row(run_id)
    shown = {"term": None, "replay": None, "made": False}
    with ui.row().classes("w-full no-wrap gap-4 items-start"):
        with ui.column().classes("gap-0 min-w-0").style("flex: 1 1 50%"):
            style.section("Terminal").style("margin-top: 0")
            box = ui.column().classes("mb-card gap-2")
            shots = ui.refreshable(_screens)
            style.section("Screenshots")
            with style.card():
                shots(run_id)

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
                    style.empty("terminal", "No live terminal; showing what the trial stored.")

        def replay(n, rel):
            text = _replay_text(run_id, rel)
            shown["replay"] = n
            box.clear()
            with box:
                with ui.row().classes("items-center w-full"):
                    ui.label(f"Session {n}, replayed from its terminal.log").classes("text-sm font-bold")
                    ui.space()

                    def back():
                        shown["replay"] = None
                        show_live()
                    ui.button("Back to the live terminal", icon="arrow_back", on_click=back, color=None).props(
                        "flat dense")
                if text is None:
                    style.empty("description", "Its terminal.log is not there.")
                    return
                xterm = ui.xterm({"scrollback": 5000, "disableStdin": True}).classes("w-full").style("height: 60vh")
                ui.timer(0.5, lambda: xterm.write(text), once=True)

        show_live()
        with ui.column().classes("gap-3 min-w-0").style("flex: 1 1 50%"):
            style.section("Details").style("margin-top: 0")
            sessions = ui.refreshable(_sessions)
            sessions(run_id, replay)
            with _panel("Stats and gate verdict"):
                stats = ui.refreshable(_stats)
                with ui.column().classes("gap-0 w-full"):
                    stats(run_id)
            with _panel("Workspace files"):
                viewer = ui.column().classes("w-full gap-1")
                tree = ui.refreshable(_tree)
                with ui.column().classes("gap-0"):
                    tree(run_id, lambda rel: _viewer(run_id, viewer, rel))
            with _panel("Settings"):
                _settings(run)
            with _panel("Request log", value=False):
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


def _gate_pill(gate):
    if not gate or gate.get("ok") is None:
        return style.pill("no gate verdict", "grey")
    return style.pill("gate passes" if gate["ok"] else "gate fails", "positive" if gate["ok"] else "negative")


def trials_page():
    ui.add_css(CSS)
    with ui.column().classes("mb-page"):
        _trials_list()


def _trials_list():
    with style.header("Trials", "Each trial is a coding agent building a brief on a local model. Open one for its "
                      "terminal, screenshots and gate verdict, or clone it to try a change."):
        ui.button("New trial", icon="add", on_click=lambda: ui.navigate.to("/trials/new"))
    with app.store() as s:
        every = trials.filter_trials(s)
    values = lambda get: sorted({v for r in every for v in get(r["config"]) if v})  # noqa: E731
    with ui.row().classes("items-end gap-2 w-full"):
        pick = {
            "brief": ui.select(values(lambda c: [c["brief"]]), label="Brief", clearable=True).classes("w-44").mark(
                "trials-brief"),
            "workflow": ui.select(values(lambda c: [c["workflow"]]), label="Workflow", clearable=True).classes(
                "w-44").mark("trials-workflow"),
            "model": ui.select(values(lambda c: c["arm"]["models"].values()), label="Model", clearable=True).classes(
                "w-56").mark("trials-model"),
            "tag": ui.select(values(lambda c: c.get("tags") or []), label="Tag", clearable=True).classes(
                "w-32").mark("trials-tag")}
        intervened = ui.select(["any", "yes", "no"], label="Intervened", value="any").classes("w-32").mark(
            "trials-intervened").tooltip("Whether the owner typed into the trial's terminal while it ran")
        network = ui.select(["any", "on", "soft-off"], label="Network", value="any").classes("w-32").mark(
            "trials-network").tooltip("Whether the agent could reach the internet (soft-off: blocked by the proxy)")
    count = style.section("")
    box = ui.column().classes("mb-card mb-list")

    def show():
        box.clear()
        with app.store() as s:
            rows = trials.filter_trials(
                s, **{k: w.value or None for k, w in pick.items()},
                intervened=None if intervened.value == "any" else intervened.value == "yes",
                network=None if network.value == "any" else network.value == "on")
        count.clear()
        with count:
            ui.label(f"{len(rows)} trial" + ("" if len(rows) == 1 else "s"))
        with box:
            if not rows:
                with ui.element("div").classes("p-4"):
                    style.empty("rocket_launch", "No trial matches these filters." if every else
                                "No trial yet. Start one with New trial.")
            for r in rows:
                cfg, result = r["config"], r.get("result") or {}
                with ui.element("div").classes("mb-row"):
                    ui.label(f"#{r['id']} ").classes("id")
                    ui.link(cfg["brief"], f"/trials/{r['id']}").classes("name")
                    ui.label(f"{cfg['workflow']} · {', '.join(cfg['arm']['models'].values())}").classes("meta")
                    _status(r["status"])
                    style.pill(f"network {proxy.network_mark(bool(cfg.get('network')))}", "grey")
                    _gate_pill(result.get("gate"))
                    if result.get("intervened"):
                        style.pill("intervened" + (" (added)" if result.get("intervened_added") else " (left out)"),
                                   "warning")
                    for tag in cfg.get("tags") or []:
                        style.pill(tag, "primary")
                    with ui.element("div").classes("acts"):
                        ui.button("Open", on_click=lambda _, i=r["id"]: ui.navigate.to(f"/trials/{i}"),
                                  color=None).props("flat dense")
                        ui.button("Clone", on_click=lambda _, i=r["id"]: ui.navigate.to(f"/trials/clone/{i}"),
                                  color=None).props("flat dense")

    for w in (*pick.values(), intervened, network):
        w.on_value_change(lambda _: show())
    show()
    style.section("Diff two trials' settings")
    options = {r["id"]: f"trial {r['id']}" for r in every}
    with style.card():
        style.hint("Pick two trials to list the settings that differ between them: brief, workflow, models, tools, "
                   "network and changes.")
        with ui.row().classes("items-center gap-2"):
            a = ui.select(options, label="A").classes("w-36").mark("trials-a")
            b = ui.select(options, label="B").classes("w-36").mark("trials-b")
            ui.button("Diff", icon="difference", on_click=lambda: compare(), color=None).props("outline").mark(
                "trials-diff")
        out = ui.column().classes("w-full gap-0")

    def compare():
        out.clear()
        if a.value is None or b.value is None:
            ui.notify("choose two trials", type="warning")
            return
        with app.store() as s:
            rows = trials.diff(s.run(a.value), s.run(b.value))
        with out:
            if not rows:
                style.empty("check", "The settings do not differ.")
                return
            with ui.element("div").classes("mb-diff").mark("trials-diff-out"):
                for text in ("setting", f"trial {a.value}", f"trial {b.value}"):
                    ui.label(text).classes("h")
                for r in rows:
                    ui.label(r["field"]).classes("text-grey-5")
                    ui.label(_show(r["field"], r["a"])).classes("v")
                    ui.label(_show(r["field"], r["b"])).classes("v")
