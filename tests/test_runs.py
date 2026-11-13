

import pytest
from conftest import FAKE, FIXTURES, FakeProbe

from modelbench import procs, runs

# bmoe-cli's stand-in: prints hand run A's console tail, whatever its arguments
FAKE_CLI = f"""
import sys
sys.stdout.write(open({str(FIXTURES / "bmoe-cli-run-a.log")!r}, encoding="utf-8").read())
"""


@pytest.fixture
def fake_servers(store, free_port, tmp_path):
    store.add_model("9b", "D:/models/x/Qwen3.5-9B-Q4_K_M.gguf", ctx=24576)
    store.add_server("fake-llama", "llamacpp", FAKE, port=free_port,
                     flags=["--mode", "llamacpp", "--log", str(FIXTURES / "llama-server-9b-cuda.log")])
    store.add_server("fake-dying", "llamacpp", FAKE, port=free_port, flags=["--mode", "llamacpp",
                                                                           "--die-while-loading"])
    store.add_server("fake-bmoe", "bmoe-server", FAKE, port=free_port, flags=["--mode", "bmoe"])
    cli = tmp_path / "fake_cli.py"
    cli.write_text(FAKE_CLI, encoding="utf-8")
    return store, cli


def test_check_stores_a_complete_run(fake_servers, no_other_servers):
    store, _ = fake_servers
    run = store.run(runs.check(store, "fake-llama", "9b", timeout=20))
    assert run["status"] == "done" and run["error"] is None
    assert run["ready_s"] > 0 and run["ctx"] == 24576
    assert run["backend"] == "CUDA" and any("CUDA0" in e for e in run["backend_evidence"])
    assert run["flags"] == []
    assert run["summary"]["eval_timing"]["tps"] == 100.0  # the warmup's timing, after the load log
    assert run["command"][run["command"].index("-c") + 1] == "24576"
    provenance = run["provenance"]
    assert provenance["server"]["version"] == "version: 12248 (3837bf0bc)"
    assert provenance["model"]["quant"] == "Q4_K_M" and provenance["info"]["total_slots"] == 1
    assert run["exit_code"] is not None


def test_check_records_a_failed_load(fake_servers, no_other_servers):
    store, _ = fake_servers
    run = store.run(runs.check(store, "fake-dying", "9b", timeout=20))
    assert run["status"] == "failed" and "exited with code 3" in run["error"]
    assert run["flags"] == ["backend-unknown", "log-errors"]


def test_check_on_bmoe_server(fake_servers, no_other_servers):
    store, _ = fake_servers
    run = store.run(runs.check(store, "fake-bmoe", "9b", ctx=8192, timeout=20))
    assert run["status"] == "done" and run["provenance"]["info"]["state"] == "ready"
    assert "--data-dir" in run["command"]


def test_a_refused_start_keeps_no_run(fake_servers, monkeypatch):
    store, _ = fake_servers
    monkeypatch.setattr(procs, "running_model_servers", lambda: [("llama-server.exe", 4242)])
    with pytest.raises(procs.Busy):
        runs.check(store, "fake-llama", "9b")
    assert store.runs() == []


def test_cli_run_parses_the_summary(fake_servers, no_other_servers):
    store, cli = fake_servers
    store.add_server("fake-cli", "bmoe-cli", cli)
    run = store.run(runs.cli_run(store, "fake-cli", "9b", "Explain MoE routing in two sentences.", n_predict=32))
    assert run["status"] == "done" and run["exit_code"] == 0
    assert run["summary"]["prefill"]["ttft_s"] == 15.562
    assert run["backend"] is None and run["flags"] == ["backend-unknown"]
    assert run["command"][-1] == "Explain MoE routing in two sentences."


def test_import_log_and_reparse(store):
    run_id = runs.import_log(store, FIXTURES / "bmoe-cli-run-b.log", "llamacpp")
    run = store.run(run_id)
    assert run["flags"] == ["imported", "backend-unknown"] and "generation" not in run["summary"]
    run = runs.reparse(store, run_id, "bmoe")  # wrong family at import: fix it without the original file
    assert run["family"] == "bmoe" and run["summary"]["generation"]["tps"] == 5.001
    assert len(store.lines(run_id)) == len((FIXTURES / "bmoe-cli-run-b.log").read_text(encoding="utf-8")
                                           .splitlines())


def test_unknown_names(store):
    with pytest.raises(runs.RunError, match="no server"):
        runs.check(store, "nope", "nope")


def test_a_session_keeps_the_server_running_until_stopped(fake_servers, no_other_servers):
    store, _ = fake_servers
    session = runs.Session(store.path, "fake-llama", "9b", probe=FakeProbe())
    session.start(timeout=20)
    run = store.run(session.run_id)
    assert run["baseline"]["ram_pct"] == 50.0  # telemetry and the memory guard watch it like a suite run
    assert run["kind"] == "serve" and run["status"] == "running" and run["ready_s"] > 0
    assert session.running and session.pid
    assert session.adapter.ready()  # it answers until stopped
    session.stop()
    run = store.run(session.run_id)
    assert run["status"] == "done" and run["backend"] == "CUDA" and run["provenance"]["launch"]["port"]
    assert not session.running


def test_a_session_is_refused_while_another_model_server_runs(fake_servers, monkeypatch):
    store, _ = fake_servers
    monkeypatch.setattr(procs, "running_model_servers", lambda: [("llama-server.exe", 4242)])
    session = runs.Session(store.path, "fake-llama", "9b")
    with pytest.raises(procs.Busy, match=r"llama-server.exe \(pid 4242\)"):
        session.start(timeout=20)
    assert store.runs() == [] and not session.running


def test_a_session_whose_server_dies_is_stored_failed(fake_servers, no_other_servers):
    store, _ = fake_servers
    session = runs.Session(store.path, "fake-dying", "9b")
    with pytest.raises(runs.ServerExited):
        session.start(timeout=20)
    run = store.run(session.run_id)
    assert run["status"] == "failed" and "exited" in run["error"] and not session.running


def test_the_memory_guard_stops_a_session(fake_servers, no_other_servers):
    store, _ = fake_servers
    session = runs.Session(store.path, "fake-llama", "9b", probe=FakeProbe(ram=lambda n, pid: 90.0 if pid else 50.0))
    with pytest.raises(runs.MemoryGuard, match=r"RAM at 90.0 %"):
        session.start(timeout=20)
    assert not session.running
    session.stop()  # already stopped: nothing more happens
    run = store.run(session.run_id)
    assert run["status"] == "aborted-memory" and "RAM at 90.0 %" in run["error"]
    assert [r for r in store.telemetry(session.run_id) if r["phase"] == "loading"]
