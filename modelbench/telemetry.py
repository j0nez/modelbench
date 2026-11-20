"""What a run costs the PC, tick by tick: RAM and commit, the server's process tree, the GPU; the memory guard that
stops a run before the PC does; and the spill check.

Sources (research area 6): psutil for machine RAM and the server's working set and private bytes (children included);
PDH for machine commit and per-process GPU memory (`GPU Process Memory`, the only per-process VRAM source on WDDM
GeForce; NVML returns -1 there); NVML for the card itself. Per-process GPU values are never summed across processes
(they double-count shared surfaces): the tree's figure is its largest process's.

`Sampler` ticks every 250 ms while the server loads (the peak is at load) and every second once it is ready, through a
`read(pid)` function, so tests drive it with a scripted reader instead of the machine.
"""

import statistics
import threading
import time
from collections import deque

import psutil

from . import hwinfo
from .store import Store

MIB = 1 << 20
LOADING_EVERY = 0.25
STEADY_EVERY = 1.0

# A spill: the card is full and the server's GPU memory served from system RAM rises by this much.
SPILL_FULL_PCT = 97
SPILL_RISE_MIB = 256


def _mib(value):
    return None if value is None else value / MIB


class Probe:
    """Reads the machine. Each source that fails to open (no NVIDIA driver, no PDH) leaves its fields None."""

    PDH_COUNTERS = {
        "commit": r"\Memory\Committed Bytes",
        "commit_limit": r"\Memory\Commit Limit",
        "adapter_dedicated": r"\GPU Adapter Memory(*)\Dedicated Usage",
        "adapter_shared": r"\GPU Adapter Memory(*)\Shared Usage",
        "proc_dedicated": r"\GPU Process Memory(*)\Dedicated Usage",
        "proc_shared": r"\GPU Process Memory(*)\Shared Usage",
        "proc_nonlocal": r"\GPU Process Memory(*)\Non Local Usage",
        "proc_committed": r"\GPU Process Memory(*)\Total Committed",
        "proc_gpu_util": r"\GPU Engine(*)\Utilization Percentage",
    }

    def __init__(self, hwinfo_pattern=hwinfo.PATTERN):
        self.errors = {}
        self.hwinfo_pattern = hwinfo_pattern
        psutil.cpu_percent()  # the first call only starts the count
        self.nvml = self.gpu = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nvml, self.gpu = pynvml, pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception as exc:  # no driver, no card: the GPU fields stay empty
            self.errors["nvml"] = str(exc)
        self.pdh = self.query = None
        self.counters = {}
        try:
            import win32pdh
            self.pdh, self.query = win32pdh, win32pdh.OpenQuery()
            for name, path in self.PDH_COUNTERS.items():
                # English names: this Windows may be localised
                self.counters[name] = win32pdh.AddEnglishCounter(self.query, path)
        except Exception as exc:
            self.errors["pdh"] = str(exc)

    def facts(self):
        """The GPU, its VRAM and the driver, for a run's provenance."""
        if not self.nvml:
            return {"errors": self.errors}
        name = self.nvml.nvmlDeviceGetName(self.gpu)
        return {"gpu": name.decode() if isinstance(name, bytes) else name,
                "vram_mib": round(self.nvml.nvmlDeviceGetMemoryInfo(self.gpu).total / MIB),
                "driver": self.nvml.nvmlSystemGetDriverVersion(), "errors": self.errors}

    def close(self):
        if self.query is not None:
            self.pdh.CloseQuery(self.query)
            self.query = None
        if self.nvml:
            self.nvml.nvmlShutdown()
            self.nvml = None

    def read(self, pid):
        """One tick: the machine, the process tree under `pid` (None while no server runs), the GPU, and the CPU's
        temperature, power and clock while HWiNFO logs (its CSV is the only source of them without a driver)."""
        out = {}
        vm = psutil.virtual_memory()
        out["ram_pct"], out["ram_used_mib"] = vm.percent, _mib(vm.total - vm.available)
        out["cpu_pct"] = psutil.cpu_percent()  # since the last tick
        out.update(hwinfo.live(self.hwinfo_pattern))
        pids = self._tree(pid, out)
        self._nvml(out)
        self._pdh(out, pids)
        return out

    def _tree(self, pid, out):
        if pid is None:
            return set()
        try:
            root = psutil.Process(pid)
            procs = [root, *root.children(recursive=True)]
        except psutil.Error:
            return set()
        ws = private = faults = 0
        pids = set()
        for proc in procs:
            try:
                info = proc.memory_info()
            except psutil.Error:
                continue
            pids.add(proc.pid)
            ws += info.rss  # the working set on Windows
            private += getattr(info, "private", 0)
            faults += getattr(info, "num_page_faults", 0)
        out.update(proc_count=len(pids), proc_ws_mib=_mib(ws), proc_private_mib=_mib(private),
                   proc_page_faults=faults)
        return pids

    def _nvml(self, out):
        if not self.nvml:
            return
        nv, gpu = self.nvml, self.gpu
        reads = {
            "memory": lambda: nv.nvmlDeviceGetMemoryInfo(gpu),
            "util": lambda: nv.nvmlDeviceGetUtilizationRates(gpu),
            "gpu_power_w": lambda: nv.nvmlDeviceGetPowerUsage(gpu) / 1000,
            "gpu_clock_mhz": lambda: nv.nvmlDeviceGetClockInfo(gpu, nv.NVML_CLOCK_GRAPHICS),
            "gpu_mem_clock_mhz": lambda: nv.nvmlDeviceGetClockInfo(gpu, nv.NVML_CLOCK_MEM),
            "gpu_temp_c": lambda: nv.nvmlDeviceGetTemperature(gpu, nv.NVML_TEMPERATURE_GPU),
            "gpu_throttle": lambda: getattr(nv, "nvmlDeviceGetCurrentClocksEventReasons",
                                            getattr(nv, "nvmlDeviceGetCurrentClocksThrottleReasons", None))(gpu),
        }
        for name, read in reads.items():
            try:
                value = read()
            except Exception:
                continue  # a field this card or driver doesn't report
            if name == "memory":
                out["gpu_used_mib"], out["gpu_total_mib"] = _mib(value.used), _mib(value.total)
            elif name == "util":
                out["gpu_util_pct"], out["gpu_mem_util_pct"] = value.gpu, value.memory
            else:
                out[name] = value

    def _pdh(self, out, pids):
        if self.query is None:
            return
        pdh = self.pdh
        try:
            pdh.CollectQueryData(self.query)
        except Exception:
            return
        for name, counter in self.counters.items():
            try:
                if "(*)" in self.PDH_COUNTERS[name]:
                    fmt = pdh.PDH_FMT_DOUBLE if name == "proc_gpu_util" else pdh.PDH_FMT_LARGE
                    values = pdh.GetFormattedCounterArray(counter, fmt)
                else:
                    values = pdh.GetFormattedCounterValue(counter, pdh.PDH_FMT_LARGE)[1]
            except Exception:
                continue  # no instance yet, or a rate counter's first tick
            if name.startswith("adapter_"):
                out[name + "_mib"] = _mib(max(values.values(), default=0))  # the busiest adapter: the 2080
            elif name.startswith("proc_"):
                # instances are pid_<n>_luid_..._phys_<n>[_eng_...]; the tree's largest process, never a sum
                mine = [v for inst, v in values.items() if _pid_of(inst) in pids]
                key = name + ("_pct" if name == "proc_gpu_util" else "_mib")
                out[key] = (max(mine) if name == "proc_gpu_util" else _mib(max(mine))) if mine else None
            else:
                out[name + "_mib"] = _mib(values)
        if out.get("commit_mib") and out.get("commit_limit_mib"):
            out["commit_pct"] = 100 * out["commit_mib"] / out["commit_limit_mib"]


def _pid_of(instance):
    parts = instance.split("_")
    return int(parts[1]) if len(parts) > 1 and parts[0] == "pid" and parts[1].isdigit() else None


class Sampler:
    """Telemetry for one run on a thread of its own, stored as it goes, with the memory guard and the cancel check.

    `read(pid)` returns a dict of telemetry fields; `pid()` the server's pid or None. When RAM or commit reaches its
    limit, or the run's cancel flag is set, `tripped` becomes (status, message) and `on_trip(status)` runs once (the
    runner stops the server from there, which also ends a request in flight)."""

    def __init__(self, db_path, run_id, read, pid=lambda: None, ram_limit_pct=85, commit_limit_pct=90,
                 on_trip=None, loading_every=LOADING_EVERY, steady_every=STEADY_EVERY):
        self.db_path, self.run_id, self.read, self.pid = db_path, run_id, read, pid
        self.ram_limit_pct, self.commit_limit_pct = ram_limit_pct, commit_limit_pct
        self.on_trip = on_trip
        self.loading_every, self.steady_every = loading_every, steady_every
        self.every, self.phase = loading_every, "loading"
        self.tripped = None
        self.last_error = None
        self.t0 = time.monotonic()
        self._seq = 0
        self._stop = threading.Event()
        self._wake = threading.Event()  # a tick now: the server just became ready, or the run ends
        self._thread = None

    def _row(self, phase, values):
        row = {"seq": self._seq, "t": time.time(), "t_rel": time.monotonic() - self.t0, "phase": phase,
               **{k: v for k, v in values.items() if k in TELEMETRY_FIELDS}}
        self._seq += 1
        return row

    def idle_reading(self, store, ticks=4):
        """The machine with no server of ours running, `ticks` reads apart by the loading interval: their median per
        field, stored as idle rows and returned."""
        rows = []
        for i in range(ticks):
            if i:
                time.sleep(self.loading_every)
            rows.append(self._row("idle", self.read(None)))
        store.add_telemetry(self.run_id, rows)
        fields = {k for row in rows for k, v in row.items() if k in TELEMETRY_FIELDS and v is not None}
        return {k: statistics.median(row[k] for row in rows if row.get(k) is not None) for k in sorted(fields)}

    def start(self):
        self._thread = threading.Thread(target=self._loop, name=f"sampler-{self.run_id}", daemon=True)
        self._thread.start()

    def steady(self):
        """The server is ready: one tick now (memory just after the load), then one every second."""
        self.every, self.phase = self.steady_every, "steady"
        self._wake.set()

    def stopping(self):
        """The server is being stopped: what follows is its teardown, not its cost."""
        self.phase = "stopping"

    def stop(self):
        self._stop.set()
        self._wake.set()
        if self._thread:
            self._thread.join(10)

    def _loop(self):
        with Store(self.db_path) as store:
            while True:
                try:
                    values = self.read(self.pid())
                except Exception as exc:  # one bad tick never ends the run's telemetry
                    values = {}
                    self.last_error = str(exc)
                store.add_telemetry(self.run_id, [self._row(self.phase, values)])
                self._check(store, values)
                self._wake.wait(self.every)
                self._wake.clear()
                if self._stop.is_set():
                    return

    def _check(self, store, values):
        if self.tripped:
            return
        ram, commit = values.get("ram_pct"), values.get("commit_pct")
        if ram is not None and ram >= self.ram_limit_pct:
            self._trip("aborted-memory", f"RAM at {ram:.1f} % reached the {self.ram_limit_pct} % limit")
        elif commit is not None and commit >= self.commit_limit_pct:
            self._trip("aborted-memory", f"commit at {commit:.1f} % reached the {self.commit_limit_pct} % limit")
        elif store.db.execute("SELECT cancel_requested FROM runs WHERE id = ?", (self.run_id,)).fetchone()[0]:
            self._trip("cancelled", "cancelled by the owner")

    def _trip(self, status, message):
        self.tripped = (status, message)
        if self.on_trip:
            self.on_trip(status)


TELEMETRY_FIELDS = {
    "ram_pct", "ram_used_mib", "commit_mib", "commit_limit_mib", "commit_pct", "proc_count", "proc_ws_mib",
    "proc_private_mib", "proc_page_faults", "gpu_used_mib", "gpu_total_mib", "gpu_util_pct", "gpu_mem_util_pct",
    "gpu_power_w", "gpu_clock_mhz", "gpu_mem_clock_mhz", "gpu_temp_c", "gpu_throttle", "adapter_dedicated_mib",
    "adapter_shared_mib", "proc_dedicated_mib", "proc_shared_mib", "proc_nonlocal_mib", "proc_committed_mib",
    "proc_gpu_util_pct", "cpu_pct", "cpu_temp_c", "cpu_power_w", "cpu_clock_mhz",
}


def spill_check(rows):
    """Whether the server spilled out of VRAM (WDDM serves an allocation the card can't hold from system RAM, with no
    error; tok/s drops 5-10x): a tick where the adapter is full and the server's shared or non-local GPU memory has
    risen SPILL_RISE_MIB above its lowest. (spilled, evidence)."""
    lowest = None
    for row in rows:
        if row["phase"] not in ("loading", "steady"):
            continue
        system = max((row.get(k) or 0) for k in ("proc_shared_mib", "proc_nonlocal_mib"))
        if row.get("proc_count"):
            lowest = system if lowest is None else min(lowest, system)
        total, dedicated = row.get("gpu_total_mib"), row.get("adapter_dedicated_mib")
        if lowest is None or not total or dedicated is None:
            continue
        if dedicated >= total * SPILL_FULL_PCT / 100 and system - lowest >= SPILL_RISE_MIB:
            return True, {"t_rel": round(row["t_rel"], 2), "adapter_dedicated_mib": round(dedicated),
                          "gpu_total_mib": round(total), "system_mib": round(system),
                          "rise_mib": round(system - lowest)}
    return False, None


def peaks(rows, idle_reading):
    """Each memory field's peak over the run (not the idle ticks) and, for the machine-wide ones, the peak above
    the idle reading: what the server cost, without the app's own UI or whatever else ran."""
    out = {}
    measured = [r for r in rows if r["phase"] in ("loading", "steady")]
    for field in ("ram_pct", "ram_used_mib", "commit_mib", "commit_pct", "gpu_used_mib", "adapter_dedicated_mib",
                  "proc_ws_mib", "proc_private_mib", "proc_dedicated_mib", "proc_shared_mib", "proc_nonlocal_mib",
                  "gpu_temp_c", "gpu_power_w", "cpu_temp_c", "cpu_power_w"):
        values = [r[field] for r in measured if r.get(field) is not None]
        if not values:
            continue
        out[field] = round(max(values), 1)
        if field in idle_reading and field.endswith("_mib"):
            out[field + "_net"] = round(max(values) - idle_reading[field], 1)
    return out


class Monitor:
    """The machine every second on a thread of its own, for the System page: the latest reading and the last
    `keep` of them. It runs while a page looks (`watch` on each look) and stops a minute after the last one, so no
    page open costs nothing. `probe` makes the reader (default: this machine's Probe, opened on the thread)."""

    IDLE_S = 60

    def __init__(self, probe=Probe, every=1.0, keep=600):
        self.probe, self.every = probe, every
        self.history = deque(maxlen=keep)
        self._lock = threading.Lock()
        self._thread = None
        self._seen = 0.0
        self._stop = threading.Event()

    def watch(self):
        """A page looks: start the thread when it isn't running."""
        with self._lock:
            self._seen = time.monotonic()
            if self._thread is None or not self._thread.is_alive():
                self._stop.clear()
                self._thread = threading.Thread(target=self._loop, name="system-monitor", daemon=True)
                self._thread.start()

    def readings(self):
        with self._lock:
            return list(self.history)

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(5)

    def _loop(self):
        probe = self.probe()
        try:
            while not self._stop.is_set() and time.monotonic() - self._seen < self.IDLE_S:
                try:
                    values = probe.read(None)
                except Exception:  # one bad read never ends the monitor
                    values = {}
                with self._lock:
                    self.history.append({"t": time.time(), **values})
                self._stop.wait(self.every)
        finally:
            if hasattr(probe, "close"):
                probe.close()
