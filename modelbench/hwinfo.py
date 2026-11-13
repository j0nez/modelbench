"""HWiNFO's sensor log beside a run: the rows of the newest `D:/temp/hwinfo*.CSV` that cover the run's minutes,
attached to the run, and the app's own telemetry compared against them.

The CSVs are the owner's and read-only: opened for reading, never moved, renamed or deleted. HWiNFO writes Latin-1, a
`d.m.yyyy` date and a `h:m:s.fff` time (seconds not zero-padded) in local time, and keeps appending while it runs, so
the last line may be cut off.
"""

import csv
import glob
import os
import time
from pathlib import Path

PATTERN = "D:/temp/hwinfo*.CSV"

# (app telemetry field, HWiNFO column): the same quantity seen by both
PAIRS = [
    ("ram_pct", "Physical Memory Load [%]"),
    ("ram_used_mib", "Physical Memory Used [MB]"),
    ("commit_mib", "Virtual Memory Committed [MB]"),
    ("gpu_used_mib", "GPU Memory Allocated [MB]"),
    ("adapter_dedicated_mib", "GPU D3D Memory Dedicated [MB]"),
]


def newest(pattern=PATTERN):
    """The most recently modified HWiNFO CSV, or None."""
    files = glob.glob(pattern)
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


def read(path, start, end):
    """(t, {column: value}) for every row of `path` from `start` to `end` (unix seconds)."""
    with open(path, encoding="latin-1", newline="") as f:  # read-only, always
        reader = csv.reader(f)
        header = next(reader)
        names, seen = [], {}
        for name in header:  # some sensors share a name: keep each, numbered
            seen[name] = seen.get(name, 0) + 1
            names.append(name if seen[name] == 1 else f"{name} #{seen[name]}")
        rows = []
        for row in reader:
            try:
                t = _when(row[0], row[1])
            except (ValueError, IndexError):
                continue  # a repeated header, the footer, or a line HWiNFO is still writing
            if start <= t <= end:
                rows.append((t, {n: _value(v) for n, v in zip(names[2:], row[2:], strict=False)}))
    return rows


def attach(store, run_id, path=None):
    """Store the rows of `path` (default: the newest HWiNFO CSV, by the `hwinfo_pattern` setting) that cover the run's
    minutes: (path, row count)."""
    run = store.run(run_id)
    pattern = store.setting("hwinfo_pattern", PATTERN)
    path = Path(path) if path else newest(pattern)
    if path is None:
        raise FileNotFoundError(f"no HWiNFO log matches {pattern}")
    start = run["started_at"] // 60 * 60
    end = (run["ended_at"] or time.time()) // 60 * 60 + 60
    rows = read(path, start, end)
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
