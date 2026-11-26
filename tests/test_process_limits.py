"""Process limits (ticket 35): a Windows Job Object around what an agent starts. Small Python children only."""

import subprocess
import sys
import time

import psutil
import pytest

from modelbench import process_limits

MIB = 1 << 20
HOG = ("import time; keep = []\n"
       "for _ in range(40):\n"
       "    keep.append(bytearray(5 * 1024 * 1024)); keep[-1][::4096] = b'x' * 1280; time.sleep(0.05)\n"
       "time.sleep(60)")
GRAND = ("import subprocess, sys, time; "
         "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
         "print(g.pid, flush=True); time.sleep(60)")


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


@pytest.mark.parametrize("total,used,expected", [
    (32 << 30, 10 << 30, int(0.85 * (32 << 30)) - (10 << 30)),
    (32 << 30, 31 << 30, process_limits.MIN_CAP),
])
def test_default_cap_keeps_the_machine_under_85_percent(total, used, expected):
    assert process_limits.default_cap(total=total, used=used) == expected
