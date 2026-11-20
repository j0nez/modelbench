"""The machine, live: the System page."""

from nicegui import run, ui

from .. import app, hwinfo, telemetry, views
from .shared import HWINFO_HINT, LiveChart, _fmt


def _machine_probe():
    with app.store() as s:
        pattern = s.setting("hwinfo_pattern", hwinfo.PATTERN)
    return telemetry.Probe(hwinfo_pattern=pattern)


MONITOR = telemetry.Monitor(probe=_machine_probe)

# the memory meters the sidebar and Home show: (key, label, the setting that holds its limit, the limit without one)
METERS = (("ram", "RAM", "ram_limit_pct", 85), ("vram", "VRAM", None, 95), ("commit", "Commit", "commit_limit_pct", 90))


def memory_pct(reading):
    """RAM, VRAM, commit and GPU load in % from one telemetry reading (None where it has none)."""
    used, total = reading.get("gpu_used_mib"), reading.get("gpu_total_mib")
    return {"ram": reading.get("ram_pct"), "commit": reading.get("commit_pct"), "gpu": reading.get("gpu_util_pct"),
            "vram": 100 * used / total if used is not None and total else None}


def meter_limits(store):
    """Each meter's limit in %, from its setting where it has one: past it the bar turns amber."""
    return {key: store.setting(setting, default) if setting else default for key, _, setting, default in METERS}

# (group, [(label, field, unit, scale)])
SYSTEM_TILES = [
    ("CPU", [("load", "cpu_pct", "%", 1), ("temperature", "cpu_temp_c", "°C", 1),
             ("package power", "cpu_power_w", "W", 1), ("clock (average)", "cpu_clock_mhz", "MHz", 1)]),
    ("GPU", [("load", "gpu_util_pct", "%", 1), ("temperature", "gpu_temp_c", "°C", 1), ("power", "gpu_power_w", "W", 1),
             ("core clock", "gpu_clock_mhz", "MHz", 1), ("memory clock", "gpu_mem_clock_mhz", "MHz", 1),
             ("VRAM used", "gpu_used_mib", "GiB", 1 / 1024)]),
    ("Memory", [("RAM", "ram_pct", "%", 1), ("RAM used", "ram_used_mib", "GiB", 1 / 1024),
                ("commit", "commit_pct", "%", 1), ("committed", "commit_mib", "GiB", 1 / 1024)]),
]
SYSTEM_CHARTS = {
    "temp": ("Temperatures", "°C", [("GPU", "°C", "gpu_temp_c"), ("CPU", "°C", "cpu_temp_c")]),
    "load": ("Load", "%", [("GPU", "%", "gpu_util_pct"), ("CPU", "%", "cpu_pct")]),
    "power": ("Power", "W", [("GPU", "W", "gpu_power_w"), ("CPU package", "W", "cpu_power_w")]),
    "memory": ("RAM and commit", "%", [("RAM", "%", "ram_pct"), ("commit", "%", "commit_pct")]),
    "clock": ("Clocks", "MHz", [("GPU core", "MHz", "gpu_clock_mhz"), ("CPU avg", "MHz", "cpu_clock_mhz")]),
    "vram": ("VRAM", "MiB", [("card", "MiB", "gpu_used_mib")]),
}


def _points(readings, field):
    return [[round(r["t"] * 1000), round(r[field], 1)] for r in readings if r.get(field) is not None]


def system_page():
    MONITOR.watch()
    with app.store() as s:
        limits = (s.setting("ram_limit_pct", 85), s.setting("commit_limit_pct", 90))
        pattern = s.setting("hwinfo_pattern", hwinfo.PATTERN)
    ui.label("System").classes("text-xl")
    ui.label("This PC now, read every second; a run stores the same readings in its telemetry.").classes(
        "text-sm text-gray-600")
    tiles = {}
    with ui.row().classes("w-full gap-3 items-stretch"):
        for group, items in SYSTEM_TILES:
            with ui.card().props("flat bordered").classes("p-3 flex-1 min-w-[20rem]"):
                ui.label(group).classes("text-sm font-medium")
                with ui.grid(columns=2).classes("w-full gap-x-6 gap-y-2"):
                    for label, field, unit, scale in items:
                        with ui.column().classes("gap-0"):
                            ui.label(label).classes("text-xs text-gray-500")
                            value = ui.label("-").classes("text-2xl font-mono leading-tight").mark(f"tile-{field}")
                            span = ui.label("").classes("text-xs text-gray-500")
                        tiles[field] = (value, span, unit, scale)
    hint = ui.label(HWINFO_HINT).classes("text-xs text-gray-500")
    with ui.row().classes("w-full items-center gap-3"):
        mode = ui.toggle({"live": "Live", "log": "Since the log started"}, value="live").props(
            "dense no-caps").mark("system-timeline")
        about = ui.label("").classes("text-xs text-gray-500").mark("system-timeline-about")
    with ui.grid(columns=2).classes("w-full gap-3"):
        charts = {name: LiveChart(title, [(n, unit) for n, unit, _ in series], y_name,
                                  (("RAM limit", limits[0]), ("commit limit", limits[1])) if name == "memory" else (),
                                  x="time")
                  for name, (title, y_name, series) in SYSTEM_CHARTS.items()}
    seen = {"t": 0.0}

    def fill(readings):
        for name, (_, _, series) in SYSTEM_CHARTS.items():
            for i, (_, _, field) in enumerate(series):
                charts[name].replace(i, _points(readings, field))
            charts[name].flush()

    async def show_log():
        if mode.value != "log":
            return
        path, readings, step = await run.io_bound(hwinfo.timeline, pattern)
        if mode.value != "log":  # switched back while the log was read
            return
        if not readings:
            about.text = f"no HWiNFO log with rows matches {pattern}"
        else:
            about.text = (f"{path.name}, from {views.clock(readings[0]['t'])} over "
                          f"{views.duration(readings[-1]['t'] - readings[0]['t'])}: one point per "
                          f"{views.duration(step)}, the highest reading in it")
        fill(readings)

    async def switch():
        if mode.value == "log":
            about.text = "reading the HWiNFO log…"
            await show_log()
        else:
            about.text = ""
            readings = MONITOR.readings()
            seen["t"] = readings[-1]["t"] if readings else 0.0
            fill(readings)

    mode.on_value_change(switch)

    def tick():
        MONITOR.watch()
        readings = MONITOR.readings()
        new = [r for r in readings if r["t"] > seen["t"]]
        if not new:
            return
        seen["t"] = new[-1]["t"]
        latest, span_s = readings[-1], readings[-1]["t"] - readings[0]["t"]
        for field, (value, span, unit, scale) in tiles.items():
            now = latest.get(field)
            value.text = _fmt(None if now is None else now * scale, unit)
            window = [r[field] * scale for r in readings if r.get(field) is not None]
            span.text = (f"{_fmt(min(window))} – {_fmt(max(window))} in {views.duration(span_s)}"
                         if window and span_s >= 2 else "")
        hint.visible = latest.get("cpu_temp_c") is None
        if mode.value == "log":
            return  # the charts show the log, read on its own timer
        for name, (_, _, series) in SYSTEM_CHARTS.items():
            for i, (_, _, field) in enumerate(series):
                charts[name].extend(i, _points(new, field), keep=MONITOR.history.maxlen)
            charts[name].flush()

    ui.timer(1.0, tick, immediate=True)
    ui.timer(30.0, show_log)  # what HWiNFO appended since
