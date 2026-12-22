import os
import socket
import sys
import tempfile
from pathlib import Path

import pytest
import tomli_w

from modelbench import config, machine, process_limits, procs, research
from modelbench.store import Store

TESTS = Path(__file__).parent
# No test reads the owner's local.toml (their program paths, HWiNFO logs, research folder, protected folders): the
# config is defaults.toml alone, in this process and its children, as on a clean clone. `local_toml` writes one.
os.environ[config.LOCAL_ENV] = str(Path(tempfile.mkdtemp(prefix="modelbench-local-")) / "no-local.toml")
# the fallback for any moment no test fixture is active (a fixture's teardown, a late thread, a child process): a
# temp folder for the whole session, so the real research folder can never be resolved under pytest
os.environ[research.ENV] = tempfile.mkdtemp(prefix="modelbench-research-")
FAKE = TESTS / "fake_server.py"
FIXTURES = TESTS / "fixtures"


FAKE_MACHINE = {"ram_mib": 16384, "modules": [], "mts": 2133, "cpu": "fake", "commit_limit_mib": 32768,
                "label": "16 GB 2x8 @2133"}


@pytest.fixture(autouse=True)
def fake_machine(monkeypatch):
    """No WMI query in tests: every run records this machine."""
    monkeypatch.setattr(machine, "_facts", FAKE_MACHINE)


@pytest.fixture(autouse=True)
def own_home(monkeypatch, tmp_path_factory):
    """No test writes under the owner's data/ (run folders, manifests): its MODELBENCH_HOME is a temp folder unless
    the test sets another."""
    monkeypatch.setenv("MODELBENCH_HOME", str(tmp_path_factory.mktemp("home")))


@pytest.fixture(autouse=True)
def own_research_dir(monkeypatch, tmp_path_factory):
    """A trial's end delivers into `<research_dir>/inbox` (ticket 41): each test gets a temp research folder through
    `MODELBENCH_RESEARCH_DIR` (children inherit it), never the owner's real research folder."""
    monkeypatch.setenv(research.ENV, str(tmp_path_factory.mktemp("research")))


@pytest.fixture(autouse=True)
def join_deliveries(own_home, own_research_dir):
    """A trial's end delivers on a background thread (ticket 41). It is joined while this test's temp home and research
    folder are still in place: a thread that outlived them wrote into the real research folder and the repo's
    `data/` (found 2026-11-27). Depends on both fixtures so it tears down before them."""
    from modelbench import research_inbox
    yield
    research_inbox.wait()


@pytest.fixture(autouse=True)
def no_local_toml(monkeypatch, tmp_path_factory):
    """Each test starts with no local.toml (a missing file of its own): no HWiNFO log unless the test writes one (the
    owner's CSVs are not ours to read), no research folder but the temp one, no protected folders."""
    monkeypatch.setenv(config.LOCAL_ENV, str(tmp_path_factory.mktemp("local") / "local.toml"))


@pytest.fixture
def local_toml(no_local_toml):
    """`local_toml({"machine": {...}})` writes the test's own local.toml (merged over defaults.toml) and returns it."""
    def write(data):
        path = Path(os.environ[config.LOCAL_ENV])
        path.write_text(tomli_w.dumps(data), encoding="utf-8")
        return path
    return write


@pytest.fixture(autouse=True)
def no_browser(monkeypatch):
    """A trial's gate collects web evidence with node and a browser: tests get a page that did not load instead, so no
    test starts a browser unless it calls `gates.collect_web` itself."""
    import json

    from modelbench import trials

    def collect(resolved, workspace, out):
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "evidence.json").write_text(json.dumps({"loaded": False, "load_error": "no browser in tests"}),
                                                 encoding="utf-8")
        return Path(out)

    monkeypatch.setattr(trials, "collect_evidence", collect)


@pytest.fixture(autouse=True)
def room_for_an_agent(monkeypatch):
    """A trial's memory cap is computed for a half-used 32 GB PC, whatever else this one runs while the tests do."""
    real, gb = process_limits.default_cap, 1 << 30
    monkeypatch.setattr(process_limits, "commit", lambda: (48 * gb, 20 * gb))
    monkeypatch.setattr(process_limits, "default_cap", lambda *measured: real(*(measured or (32 * gb, 16 * gb))))


@pytest.fixture
def no_other_servers(monkeypatch):
    """Pretend no model server runs: the owner's own servers may be up while tests run, and tests never touch them."""
    monkeypatch.setattr(procs, "running_model_servers", lambda: [])


@pytest.fixture
def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("MODELBENCH_HOME", str(tmp_path))
    with Store(tmp_path / "modelbench.db") as s:
        yield s


def fake_argv(mode, *args):
    return [sys.executable, "-u", str(FAKE), "--mode", mode, *args]


class FakeProbe:
    """Telemetry without the machine: a server of ours adds 3 GiB of VRAM; `ram(n, pid)` scripts RAM % per read."""

    def __init__(self, ram=lambda n, pid: 50.0, hwinfo_pattern=None):
        self.ram, self.n = ram, 0

    def read(self, pid):
        self.n += 1
        out = {"ram_pct": self.ram(self.n, pid), "commit_pct": 40.0, "commit_mib": 13000.0, "ram_used_mib": 8000.0,
               "gpu_total_mib": 8192.0, "gpu_used_mib": 1500.0, "adapter_dedicated_mib": 1500.0}
        if pid:
            out.update(proc_count=1, proc_ws_mib=500.0, proc_dedicated_mib=3000.0, proc_shared_mib=50.0,
                       gpu_used_mib=4500.0, adapter_dedicated_mib=4500.0)
        return out

    def facts(self):
        return {"gpu": "fake", "driver": "0.0"}

    def close(self):
        pass
