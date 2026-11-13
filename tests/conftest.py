import socket
import sys
from pathlib import Path

import pytest

from modelbench import procs
from modelbench.store import Store

TESTS = Path(__file__).parent
FAKE = TESTS / "fake_server.py"
FIXTURES = TESTS / "fixtures"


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
