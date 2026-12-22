"""Process limits (ticket 35): a Windows Job Object around what an agent starts. Small Python children only."""

import json
import subprocess
import sys
import threading
import time

import psutil
import pytest

from modelbench import gates, process_limits

READ_COMMIT = process_limits.commit  # the real reading: conftest gives every test a fixed one

MIB = 1 << 20
HOG = ("import time; keep = []\n"
       "for _ in range(40):\n"
       "    keep.append(bytearray(5 * 1024 * 1024)); keep[-1][::4096] = b'x' * 1280; time.sleep(0.05)\n"
       "time.sleep(60)")
GRAND = ("import subprocess, sys, time; "
         "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
         "print(g.pid, flush=True); time.sleep(60)")
GRAND_HOG = ("import subprocess, sys; "
             "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
             "print(g.pid, flush=True)\n" + HOG)


def spawn(code):
    return subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)


def until(fn, timeout=15.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if fn():
            return True
        time.sleep(0.05)
    return False


def test_child_over_the_cap_is_killed_and_recorded():
    limits = process_limits.ProcessLimits(cap_bytes=60 * MIB, poll=0.1)
    child = spawn(HOG)
    try:
        limits.add(child.pid)
        limits.watch()
        assert until(lambda: child.poll() is not None)
        assert until(lambda: limits.kills)
        # a venv's python.exe is a launcher with the real interpreter as its child: both are in the tree
        assert child.pid in {k["pid"] for k in limits.kills} and {k["reason"] for k in limits.kills} == {"memory cap"}
        big = max(limits.kills, key=lambda k: k["memory_bytes"])
        assert big["memory_bytes"] > 40 * MIB and "python" in big["name"].lower()
        assert limits.record()["cap_bytes"] == 60 * MIB
    finally:
        limits.close()
        child.kill()


def test_closing_kills_the_whole_tree_grandchildren_included():
    limits = process_limits.ProcessLimits(cap_bytes=2048 * MIB)
    child = spawn(GRAND)
    try:
        limits.add(child.pid)
        grand = int(child.stdout.readline())
        assert psutil.pid_exists(grand)
        limits.close()
        assert until(lambda: child.poll() is not None)
        assert until(lambda: not psutil.pid_exists(grand))
        assert {k["pid"] for k in limits.kills} >= {child.pid, grand}
        assert all(k["reason"] == "trial ended" for k in limits.kills)
    finally:
        child.kill()


def test_a_child_under_the_cap_is_left_alone():
    limits = process_limits.ProcessLimits(cap_bytes=2048 * MIB, poll=0.1)
    child = spawn("import time; time.sleep(60)")
    try:
        limits.add(child.pid)
        limits.watch()
        time.sleep(0.6)
        assert child.poll() is None and not limits.kills
    finally:
        limits.close()
        child.kill()


GB = 1 << 30


@pytest.mark.parametrize("total,used,commit_limit,committed,expected", [
    # RAM is the tighter bound: 85 % of 32 GiB minus 10 GiB in use
    (32 * GB, 10 * GB, 48 * GB, 12 * GB, int(0.85 * 32 * GB) - 10 * GB),
    # the commit headroom is tighter: 48 - 40 - 1 GiB margin
    (32 * GB, 5 * GB, 48 * GB, 40 * GB, 7 * GB),
])
def test_default_cap_keeps_the_machine_under_85_percent_and_short_of_its_commit_limit(
        total, used, commit_limit, committed, expected):
    assert process_limits.default_cap(total, used, commit_limit, committed) == expected


@pytest.mark.parametrize("used,committed", [(31 * GB, 12 * GB), (5 * GB, 47 * GB)])
def test_a_pc_already_near_its_limits_has_no_room_instead_of_a_floored_cap(used, committed):
    with pytest.raises(process_limits.NoRoom, match="near 85 % RAM"):
        process_limits.default_cap(32 * GB, used, 48 * GB, committed)


def test_the_cap_kill_takes_the_grandchild_too_and_is_logged_as_it_happens(tmp_path):
    log = tmp_path / "kills.jsonl"
    limits = process_limits.ProcessLimits(cap_bytes=60 * MIB, poll=0.1, log=log)
    child = spawn(GRAND_HOG)
    try:
        limits.add(child.pid)
        grand = int(child.stdout.readline())
        limits.watch()
        assert until(lambda: child.poll() is not None)
        assert until(lambda: not psutil.pid_exists(grand))
        assert grand in {k["pid"] for k in limits.kills} and child.pid in {k["pid"] for k in limits.kills}
        logged = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        assert {k["pid"] for k in logged} == {k["pid"] for k in limits.kills}
    finally:
        limits.close()
        child.kill()


def test_close_twice_and_from_two_threads_is_safe():
    limits = process_limits.ProcessLimits(cap_bytes=2048 * MIB, poll=0.05)
    child = spawn("import time; time.sleep(60)")
    try:
        limits.add(child.pid)
        limits.watch()
        threads = [threading.Thread(target=limits.close) for _ in range(3)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        limits.close()
        assert until(lambda: child.poll() is not None)
    finally:
        child.kill()


def test_a_watcher_that_cannot_read_the_job_says_so(monkeypatch):
    limits = process_limits.ProcessLimits(cap_bytes=2048 * MIB, poll=0.02)
    monkeypatch.setattr(limits, "_snapshot", lambda: (_ for _ in ()).throw(OSError("job unreadable")))
    try:
        limits.watch()
        assert until(lambda: limits.record()["watch_errors"])
        assert "not enforced" in limits.record()["watch_errors"][0] and "job unreadable" in limits.watch_errors[0]
    finally:
        monkeypatch.undo()
        limits.close()


def test_the_gate_reports_each_process_it_starts_to_whoever_adopts_them(tmp_path):
    seen = []
    token = gates.ADOPT.set(seen.append)
    try:
        code, out = gates._run(f'"{sys.executable}" -c "print(1)"', tmp_path, 30)
    finally:
        gates.ADOPT.reset(token)
    assert code == 0 and out == "1" and len(seen) == 1


def test_commit_reads_this_machine():
    limit, committed = READ_COMMIT()
    assert 0 < committed <= limit
