"""Trial terminal (ticket 20): a stub agent under a real Windows pseudo-terminal, live output to subscribers,
reattaching, and the intervened mark. Never starts a real model or omp."""

import sys
import time
from pathlib import Path

import pytest
from conftest import FakeProbe
from nicegui.testing import user_simulation

from modelbench import config, telemetry, ui
from modelbench import trial_terminal as tt
from modelbench.ui import system

STUB = Path(__file__).with_name("stub_agent.py")


def wait_for(cond, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def term(tmp_path):
    t = tt.start("t1", [sys.executable, "-u", str(STUB)], cwd=tmp_path, folder=tmp_path / "trial", cols=80, rows=24)
    yield t
    t.stop()
    tt.forget("t1")


def test_output_is_live_and_survives_a_page_closing_and_reopening(term):
    seen = []
    term.subscribe(seen.append)
    assert wait_for(lambda: "tick 2" in "".join(seen))
    term.unsubscribe(seen.append)
    count = len(seen)
    assert tt.get("t1") is term and term.alive
    assert wait_for(lambda: "tick 6" in term.snapshot())  # still running with nobody attached
    assert len(seen) == count
    snap = term.snapshot()
    assert "stub agent ready" in snap and "tick 2" in snap
    assert "\x1b[c" not in snap and "\x1b[6n" not in snap  # no terminal queries in a redraw
    again = []
    term.subscribe(again.append)
    assert wait_for(lambda: again)
    assert "tick 1" in (term.folder / "terminal.log").read_text(encoding="utf-8")


def test_a_second_live_terminal_for_the_same_trial_is_refused(term, tmp_path):
    with pytest.raises(RuntimeError):
        tt.start("t1", [sys.executable, "-u", str(STUB)], cwd=tmp_path, folder=tmp_path / "other")


def test_typed_input_marks_the_trial_intervened_but_resizes_and_terminal_replies_do_not(term):
    assert tt.intervened(term.folder) == []
    term.resize(60, 20)
    for report in ("\x1b[?1;2c", "\x1b[12;40R", "\x1b[I", "\x1b[O", "\x1b[<0;10;5M", "\x1b[<0;10;5m",
                   "\x1b[M !!", "\x1b[200~\x1b[201~"):
        term.send(report)
    assert tt.intervened(term.folder) == []
    term.send("hello\r")
    marks = tt.intervened(term.folder)
    assert [m["text"] for m in marks] == ["hello\r"]
    assert marks[0]["time"].endswith("+00:00") and marks[0]["time"].startswith("20")
    assert wait_for(lambda: "hello'" in term.snapshot())  # the input reached the agent
    term.send("\x1b[200~pasted\x1b[201~")
    assert tt.intervened(term.folder)[-1]["text"] == "pasted"


def test_the_screen_follows_a_resize(term):
    term.resize(50, 10)
    assert wait_for(lambda: "tick" in term.snapshot())
    assert term.snapshot().count("\r\n") <= 2000 + 9


def test_omp_goal_argv_is_a_goal_mode_start_with_the_arms_options():
    assert tt.omp_goal_argv("omp", "D:/w", "Build it", "D:/t/sessions") == [
        "omp", "--cwd", "D:/w", "--session-dir", "D:/t/sessions", "--goal", "Build it"]
    assert tt.omp_goal_argv("omp", "D:/w", "G", "D:/s", model="opus", thinking="high", max_time="30m")[7:] == [
        "--model", "opus", "--thinking", "high", "--max-time", "30m"]


@pytest.mark.anyio
async def test_the_page_shows_the_process_and_the_intervened_state(store, monkeypatch):
    monitor = telemetry.Monitor(probe=lambda: FakeProbe(), every=0.05)
    monkeypatch.setattr(system, "MONITOR", monitor)
    t = tt.start("pg1", [sys.executable, "-u", str(STUB)], cwd=config.home())
    try:
        async with user_simulation(root=ui.root) as user:
            await user.open("/trials/pg1/terminal")
            await user.should_see("process running; not intervened")
            t.send("x")
            await user.should_see("intervened 1 time(s)")
            await user.open("/trials/nope/terminal")
            await user.should_see("No terminal for this trial")
    finally:
        t.stop()
        tt.forget("pg1")
        monitor.stop()


def test_a_job_that_cannot_take_the_process_ends_it_instead_of_leaving_omp_running(tmp_path):
    import psutil

    seen = []

    class Refusing:
        def add(self, pid):
            seen.append(pid)
            raise OSError("access denied")

    with pytest.raises(OSError, match="access denied"):
        tt.Terminal([sys.executable, "-c", "import time; time.sleep(60)"], tmp_path, tmp_path, limits=Refusing())
    assert len(seen) == 1
    wait_for(lambda: not psutil.pid_exists(seen[0]))
    assert not psutil.pid_exists(seen[0])
