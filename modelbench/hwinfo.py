"""HWiNFO's sensor log beside a run: the rows of the newest HWiNFO CSV (the `hwinfo_pattern` setting) that cover the
run's minutes, attached to the run, and the app's own telemetry compared against them. With the setting empty there is
no HWiNFO log: nothing is read and nothing is attached.

The CSVs are the owner's and read-only: opened for reading, never moved, renamed or deleted. HWiNFO writes Latin-1, a
`d.m.yyyy` date and a `h:m:s.fff` time (seconds not zero-padded) in local time, and keeps appending while it runs, so
the last line may be cut off.
"""

import csv
import glob
import os
import threading
import time
from pathlib import Path

from . import config

SETTING = "hwinfo_pattern"

# (app telemetry field, HWiNFO column): the same quantity seen by both
PAIRS = [
    ("ram_pct", "Physical Memory Load [%]"),
    ("ram_used_mib", "Physical Memory Used [MB]"),
    ("commit_mib", "Virtual Memory Committed [MB]"),
    ("gpu_used_mib", "GPU Memory Allocated [MB]"),
    ("adapter_dedicated_mib", "GPU D3D Memory Dedicated [MB]"),
]


def configured(store=None):
    """The `hwinfo_pattern` setting (the database's when `store` has it, else defaults.toml's with local.toml over it);
    '' when unset: no HWiNFO log."""
    return config.setting(SETTING, store) or ""


def newest(pattern=None):
    """The most recently modified HWiNFO CSV matching `pattern` (default: the configured one), or None; None too
    when the pattern is empty."""
    pattern = configured() if pattern is None else pattern
    files = glob.glob(pattern) if pattern else []
    return Path(max(files, key=os.path.getmtime)) if files else None


def _when(date, clock):
    day, month, year = (int(x) for x in date.split("."))
    hour, minute, second = clock.split(":")
    whole, _, frac = second.partition(".")
    t = time.mktime((year, month, day, int(hour), int(minute), int(whole), 0, 0, -1))
    return t + (float("0." + frac) if frac else 0.0)


def _value(text):
    try:
        return float(text)
    except ValueError:
        return text


def _scan(path, start, end):
    """(n, t, {column: value}) for every row of `path` from `start` to `end` (unix seconds); n counts the data rows
    after the header from 1. Rows outside the window are skipped on their date and time alone: a day's log is big."""
    with open(path, encoding="latin-1", newline="") as f:  # read-only, always
        names, seen = [], {}
        for name in next(csv.reader([f.readline()]), []):  # some sensors share a name: keep each, numbered
            seen[name] = seen.get(name, 0) + 1
            names.append(name if seen[name] == 1 else f"{name} #{seen[name]}")
        for n, line in enumerate(f, 1):
            head = line.split(",", 2)
            try:
                t = _when(head[0], head[1])
            except (ValueError, IndexError):
                continue  # a repeated header, the footer, or a line HWiNFO is still writing
            if t > end:
                break  # the log is in time order
            if t >= start:
                row = next(csv.reader([line.rstrip("\r\n")]), [])
                yield n, t, {k: _value(v) for k, v in zip(names[2:], row[2:], strict=False)}


def read(path, start, end):
    """(t, {column: value}) for every row of `path` from `start` to `end` (unix seconds)."""
    return [(t, values) for _, t, values in _scan(path, start, end)]


def window(run):
    """The minutes a run's rows come from: (start, end) unix seconds, whole minutes."""
    return run["started_at"] // 60 * 60, (run["ended_at"] or time.time()) // 60 * 60 + 60


def span(run, path):
    """Which rows of the CSV `path` `attach` stores for `run`: {path, first_row, last_row (data rows from 1), rows,
    first_t, last_t}, or None when the log has none of the run's minutes."""
    rows = [(n, t) for n, t, _ in _scan(path, *window(run))]
    if not rows:
        return None
    return {"path": str(path), "first_row": rows[0][0], "last_row": rows[-1][0], "rows": len(rows),
            "first_t": rows[0][1], "last_t": rows[-1][1]}


# (telemetry field, HWiNFO columns, the first one present wins): the CPU readings only HWiNFO's driver can see
# without admin rights (this PC's Ryzen names first, Intel's after). Tdie before Tctl: on a Ryzen 7 2700X Tctl reads
# 10 °C above the die (AMD's offset for fan curves)
CPU_COLUMNS = [
    ("cpu_temp_c", ("CPU (Tdie) [°C]", "CPU (Tctl/Tdie) [°C]", "CPU (Tctl) [°C]", "CPU Package [°C]")),
    ("cpu_power_w", ("CPU Package Power [W]",)),
    ("cpu_clock_mhz", ("Core Clocks (avg) [MHz]", "Average Effective Clock [MHz]")),
]
LIVE_WITHIN = 15  # seconds since HWiNFO last wrote its CSV for its last row to count as now
TAIL_BYTES = 32 << 10  # more than two rows of a 343-column log

_columns = {}  # path -> {column name: its first index}


def _column_index(path):
    if path not in _columns:
        with open(path, encoding="latin-1", newline="") as f:  # read-only, always
            header = next(csv.reader(f), [])
        index = {}
        for i, name in enumerate(header):
            index.setdefault(name, i)
        _columns[path] = index
    return _columns[path]


def live(pattern=None, within=LIVE_WITHIN):
    """The CPU's temperature, package power and clock from the last complete row of the newest HWiNFO CSV, while
    HWiNFO is still logging to it (written within `within` seconds): {telemetry field: value}, {} otherwise."""
    path = newest(pattern)
    if path is None:
        return {}
    try:
        stat = path.stat()
        if time.time() - stat.st_mtime > within:
            return {}
        index = _column_index(path)
        with open(path, "rb") as f:  # read-only, always
            f.seek(max(0, stat.st_size - TAIL_BYTES))
            tail = f.read().decode("latin-1")
    except (OSError, StopIteration):
        return {}
    complete = tail.split("\n")[:-1]  # what follows the last newline is a row HWiNFO is still writing
    row = next(csv.reader([complete[-1].rstrip("\r")]), []) if complete else []
    if not row or not row[0][:1].isdigit():  # the footer of a closed log repeats the header
        return {}
    out = {}
    for field, names in CPU_COLUMNS:
        for name in names:
            i = index.get(name)
            value = _value(row[i]) if i is not None and i < len(row) else None
            if isinstance(value, float):
                out[field] = value
                break
    return out


# (telemetry field, HWiNFO columns): everything the System page charts, as HWiNFO logged it. Virtual Memory Load is
# committed / (committed + available), the commit charge against its limit, as the app's commit_pct
TIMELINE_COLUMNS = CPU_COLUMNS + [
    ("cpu_pct", ("Total CPU Usage [%]",)),
    ("gpu_temp_c", ("GPU Temperature [°C]",)),
    ("gpu_util_pct", ("GPU Core Load [%]",)),
    ("gpu_power_w", ("GPU Power [W]",)),
    ("gpu_clock_mhz", ("GPU Clock [MHz]",)),
    ("gpu_mem_clock_mhz", ("GPU Memory Clock [MHz]",)),
    ("gpu_used_mib", ("GPU Memory Allocated [MB]",)),
    ("ram_pct", ("Physical Memory Load [%]",)),
    ("ram_used_mib", ("Physical Memory Used [MB]",)),
    ("commit_pct", ("Virtual Memory Load [%]",)),
    ("commit_mib", ("Virtual Memory Committed [MB]",)),
]
TIMELINE_POINTS = 1000

_timelines = {}  # path -> {"offset": bytes read so far, "rows": [reading]}
_timeline_lock = threading.Lock()


def _read_on(path, entry):
    """Add the complete rows written to `path` since `entry`'s offset, as telemetry readings."""
    index = _column_index(path)
    picks = []
    for field, names in TIMELINE_COLUMNS:
        i = next((index[n] for n in names if n in index), None)
        if i is not None:
            picks.append((field, i))
    if path.stat().st_size < entry["offset"]:  # a new log under the same name
        entry["offset"], entry["rows"] = 0, []
    with open(path, "rb") as f:  # read-only, always
        f.seek(entry["offset"])
        for line in f:
            if not line.endswith(b"\n"):
                break  # a row HWiNFO is still writing: read it next time
            entry["offset"] += len(line)
            row = next(csv.reader([line.decode("latin-1").rstrip("\r\n")]), [])
            try:
                reading = {"t": _when(row[0], row[1])}
            except (ValueError, IndexError):
                continue  # the header, or the footer of a closed log
            for field, i in picks:
                value = _value(row[i]) if i < len(row) else None
                if isinstance(value, float):
                    reading[field] = value
            entry["rows"].append(reading)


def timeline(pattern=None, points=TIMELINE_POINTS):
    """The newest HWiNFO CSV from its first row to its last as telemetry readings, at most `points` of them: (path,
    readings, seconds per point), (None, [], 0) without a log. Each point holds the highest reading of its stretch of
    rows, so a spike survives the thinning. Rows are read once and kept; a later call reads only what was appended."""
    path = newest(pattern)
    if path is None:
        return None, [], 0
    with _timeline_lock:
        entry = _timelines.setdefault(path, {"offset": 0, "rows": []})
        try:
            _read_on(path, entry)
        except (OSError, StopIteration):
            pass  # what was read stays
        rows = list(entry["rows"])
    if not rows:
        return path, [], 0
    size = -(-len(rows) // points)
    thinned = []
    for start in range(0, len(rows), size):
        bucket = rows[start:start + size]
        point = {"t": bucket[0]["t"]}
        for field, _ in TIMELINE_COLUMNS:
            values = [r[field] for r in bucket if field in r]
            if values:
                point[field] = max(values)
        thinned.append(point)
    step = (rows[-1]["t"] - rows[0]["t"]) / max(len(rows) - 1, 1) * size
    return path, thinned, step


def attach(store, run_id, path=None):
    """Store the rows of `path` (default: the newest HWiNFO CSV, by the `hwinfo_pattern` setting) that cover the run's
    minutes: (path, row count)."""
    run = store.run(run_id)
    pattern = configured(store)
    path = Path(path) if path else newest(pattern)
    if path is None:
        raise FileNotFoundError(f"no HWiNFO log matches {pattern}" if pattern else
                                "no HWiNFO log: the hwinfo_pattern setting is empty (Settings page or local.toml)")
    rows = read(path, *window(run))
    store.set_hwinfo(run_id, path, rows)
    return path, len(rows)


def compare(store, run_id, within=0.5):
    """For each PAIRS quantity: the app's and HWiNFO's mean over the rows matched to a steady tick (server ready, not
    yet stopping) within `within` seconds, their mean and largest absolute difference. Loading and teardown move by
    gigabytes a second, so a few hundred ms between two samplers there is no measure of either. HWiNFO's [MB] are
    MiB."""
    ticks = [r for r in store.telemetry(run_id) if r["phase"] == "steady"]
    rows = store.hwinfo(run_id)
    out = {}
    for field, column in PAIRS:
        pairs = []
        for row in rows:
            theirs = row["values"].get(column)
            if not isinstance(theirs, float):
                continue
            near = min(ticks, key=lambda r: abs(r["t"] - row["t"]), default=None)
            if near and abs(near["t"] - row["t"]) <= within and near.get(field) is not None:
                pairs.append((near[field], theirs))
        if pairs:
            out[field] = {"column": column, "n": len(pairs),
                          "app": round(sum(a for a, _ in pairs) / len(pairs), 1),
                          "hwinfo": round(sum(h for _, h in pairs) / len(pairs), 1),
                          "mean_abs_diff": round(sum(abs(a - h) for a, h in pairs) / len(pairs), 1),
                          "max_abs_diff": round(max(abs(a - h) for a, h in pairs), 1)}
    return out


def slice_rows(path, windows):
    """(header line, raw data lines) of the CSV `path` for every row whose time falls inside one of `windows`, (start,
    end) unix seconds pairs: the lines as HWiNFO wrote them, so a bundle's slice is the owner's log cut down, not a
    re-encoding. A line HWiNFO was still writing (no line ending) is left out."""
    last = max((end for _, end in windows), default=0)
    out = []
    with open(path, encoding="latin-1", newline="") as f:  # read-only, always
        header = f.readline()
        for line in f:
            head = line.split(",", 2)
            try:
                t = _when(head[0], head[1])
            except (ValueError, IndexError):
                continue  # a repeated header, the footer, or a line HWiNFO is still writing
            if t > last:
                break  # the log is in time order
            if line.endswith("\n") and any(start <= t <= end for start, end in windows):
                out.append(line)
    return header, out
