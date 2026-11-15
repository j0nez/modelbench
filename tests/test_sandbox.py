"""The sandbox model-written code runs in: a fresh directory, a scrubbed environment, a wall-clock limit and a Windows
Job Object (memory, CPU time, the whole process tree killed)."""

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


def test_a_process_that_starts_children_leaves_none(home):
    spawn = ("import subprocess, sys\n"
             "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
             "print(child.pid)\n")
    result = sandbox.run_python({"main.py": spawn}, "main.py", time_limit_s=20)
    assert result.exit_code == 0, result.stderr
    pid = int(result.stdout.split()[0])
    psutil = pytest.importorskip("psutil")
    assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE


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
