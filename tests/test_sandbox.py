"""The sandbox model-written code runs in: a fresh directory, a scrubbed environment, a wall-clock limit and a Windows
Job Object (memory, CPU time, the whole process tree killed)."""

import time

import pytest

from modelbench.quality import sandbox


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("MODELBENCH_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


def test_an_infinite_loop_is_killed_at_the_time_limit(home):
    result = sandbox.run_python({"main.py": "while True:\n    pass\n"}, "main.py", time_limit_s=1)
    assert result.timed_out and not result.over_memory
    assert result.seconds < 5


def test_a_memory_hog_stops_at_the_job_objects_limit(home):
    result = sandbox.run_python({"main.py": "x = bytearray(2 * 1024**3)\n"}, "main.py", time_limit_s=20,
                                memory_mib=256)
    assert result.over_memory and not result.timed_out
    assert result.exit_code != 0 and "MemoryError" in result.stderr


def test_a_process_that_starts_children_leaves_none(home, tmp_path):
    # the child beats into a file outside the work directory until it dies (a pid check could hit a reused pid)
    beat = tmp_path / "beat.txt"
    child = "import sys, time\nwhile True:\n    open(sys.argv[1], 'a').write('.')\n    time.sleep(0.05)\n"
    spawn = ("import os, subprocess, sys, time\n"
             f"subprocess.Popen([sys.executable, '-c', {child!r}, {str(beat)!r}])\n"
             f"while not os.path.exists({str(beat)!r}):\n"
             "    time.sleep(0.01)\n")
    result = sandbox.run_python({"main.py": spawn}, "main.py", time_limit_s=20)
    assert result.exit_code == 0, result.stderr
    size = beat.stat().st_size
    time.sleep(0.5)  # ten beats, were the child alive
    assert size > 0 and beat.stat().st_size == size


def test_a_process_that_outlives_the_kill_raises(home, monkeypatch):
    job = sandbox._Job(memory_mib=64, cpu_s=1)
    try:
        monkeypatch.setattr(job, "active", lambda: 1)
        with pytest.raises(OSError, match="still running"):
            job.kill(wait_s=0.05)
    finally:
        job.close()


def test_the_environment_has_none_of_the_owners_variables(home, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "secret")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy:3128")
    result = sandbox.run_python({"main.py": "import json, os\nprint(json.dumps(dict(os.environ)))\n"}, "main.py",
                                time_limit_s=20)
    env = __import__("json").loads(result.stdout)
    assert "HF_TOKEN" not in env and "HTTPS_PROXY" not in env and "MODELBENCH_HOME" not in env
    assert set(env) <= {"SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP", "USERPROFILE", "HOME"}
    assert env["TEMP"].startswith(str(home / "work"))
    assert not any((home / "work").iterdir())  # the work directory goes afterwards


def test_a_file_written_outside_the_work_directory_is_not_prevented(home, tmp_path):
    # documented, not a jail (sandbox.py): the code runs as the owner
    outside = tmp_path / "outside.txt"
    result = sandbox.run_python({"main.py": f"open({str(outside)!r}, 'w').write('x')\n"}, "main.py", time_limit_s=20)
    assert result.exit_code == 0 and outside.read_text() == "x"
