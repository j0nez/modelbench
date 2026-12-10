"""The machine a run was measured on: RAM (size, sticks, speed, part numbers), commit limit and CPU, read once per
process and stored in every run's provenance as `machine`, with a short label (`16 GB 2x8 @2133`) that tells runs
before and after a hardware change apart. The GPU and driver are the telemetry probe's (`provenance.gpu`).

Read through one PowerShell CIM query (Win32_PhysicalMemory, Win32_Processor): about a second, once. Tests replace
`_query`.
"""

import json
import subprocess

import psutil

MIB = 1 << 20
QUERY = ("$m = @(Get-CimInstance Win32_PhysicalMemory | Select-Object Capacity, Speed, ConfiguredClockSpeed, "
         "PartNumber, DeviceLocator, BankLabel); $c = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name; "
         "@{memory = $m; cpu = $c} | ConvertTo-Json -Depth 3 -Compress")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# The runs before ticket 11 (2026-11-14) recorded no machine. They were all measured on this config, as
# the owner's RAM-upgrade notes have it (queried 2026-11-13): store migration 9 gives it to them, marked inferred.
BEFORE_TICKET_11 = {"ram_mib": 16384, "modules": [
    {"mib": 8192, "mts": 2133, "spd_mts": 2133, "part": "F4-3200C16-8GVKB", "slot": "P0 CHANNEL A DIMM 1"},
    {"mib": 8192, "mts": 2133, "spd_mts": 2133, "part": "F4-3200C16-8GVKB", "slot": "P0 CHANNEL B DIMM 1"}],
    "mts": 2133, "cpu": "AMD Ryzen 7 2700X Eight-Core Processor", "commit_limit_mib": None,
    "label": "16 GB 2x8 @2133", "inferred": True}


def _query():
    """What Windows says about the RAM sticks and the CPU: {"memory": [...], "cpu": "..."}."""
    done = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", QUERY], capture_output=True,
                          text=True, timeout=60, creationflags=NO_WINDOW)
    return json.loads(done.stdout)


def _commit_limit_mib():
    """RAM + page file: psutil's swap total on Windows is the page file beyond RAM."""
    return round((psutil.virtual_memory().total + psutil.swap_memory().total) / MIB)


def label(facts):
    """`16 GB 2x8 @2133`: total, sticks (count x GB, mixed sizes joined by +), the speed they run at."""
    sizes = [round(m["mib"] / 1024) for m in facts.get("modules") or [] if m.get("mib")]
    if not sizes:
        return f"{round(facts['ram_mib'] / 1024)} GB" if facts.get("ram_mib") else "unknown"
    sticks = f"{len(sizes)}x{sizes[0]}" if len(set(sizes)) == 1 else "+".join(map(str, sizes))
    return f"{sum(sizes)} GB {sticks}" + (f" @{facts['mts']}" if facts.get("mts") else "")


def read(query=None):
    """The machine as provenance stores it; a query that fails leaves the RAM fields empty and says why."""
    facts = {"commit_limit_mib": _commit_limit_mib()}
    try:
        raw = (query or _query)()
        memory = raw.get("memory") or []
        memory = [memory] if isinstance(memory, dict) else memory  # one stick comes back as an object
        facts["modules"] = [{"mib": round(int(m["Capacity"]) / MIB), "mts": m.get("ConfiguredClockSpeed"),
                             "spd_mts": m.get("Speed"), "part": (m.get("PartNumber") or "").strip(),
                             "slot": " ".join(filter(None, (m.get("BankLabel"), m.get("DeviceLocator"))))}
                            for m in memory]
        facts["ram_mib"] = sum(m["mib"] for m in facts["modules"])
        speeds = [m["mts"] for m in facts["modules"] if m["mts"]]
        facts["mts"] = min(speeds) if speeds else None  # mixed sticks run at the slowest one's speed
        facts["cpu"] = (raw.get("cpu") or "").strip() or None
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, AttributeError) as exc:
        facts.update(ram_mib=round(psutil.virtual_memory().total / MIB), modules=[], mts=None, cpu=None,
                     error=f"{type(exc).__name__}: {exc}")
    facts["label"] = label(facts)
    return facts


_facts = None


def facts():
    """The machine, read once per process (RAM doesn't change while the PC runs)."""
    global _facts
    if _facts is None:
        _facts = read()
    return _facts
