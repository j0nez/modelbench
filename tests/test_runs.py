

import json
from pathlib import Path

import pytest
from conftest import FAKE, FIXTURES, FakeProbe
from test_gguf import write_gguf

from modelbench import config, procs, runs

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
    assert run["idle_reading"]["ram_pct"] == 50.0  # telemetry and the memory guard watch it like a suite run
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


@pytest.fixture
def templated(fake_servers, tmp_path):
    """A model whose GGUF header carries a chat template, and a fake llama-server that records its argv."""
    store, _ = fake_servers
    path = tmp_path / "Tiny-Q4_K_M.gguf"
    write_gguf(path, [("token_embd.weight", 64)], {"general.architecture": (8, "qwen35"),
                                                     "tokenizer.chat_template": (8, "{{ messages[0]['content'] }}")})
    store.add_model("tiny", str(path), ctx=4096)
    record = tmp_path / "record.jsonl"
    store.add_server("fake-rec", "llamacpp", FAKE, port=store.server("fake-llama")["port"],
                     flags=["--mode", "llamacpp", "--record", str(record)])
    return store, record


def test_a_session_with_a_system_prompt_starts_on_the_wrapped_template(templated, no_other_servers, tmp_path):
    store, record = templated
    session = runs.Session(store.path, "fake-rec", "tiny", system_prompt="You are Ada.", watch=False)
    session.start(timeout=20)
    session.stop()
    argv = json.loads(record.read_text(encoding="utf-8").splitlines()[0])["argv"]
    template = Path(argv[argv.index("--chat-template-file") + 1])
    assert "--jinja" in argv and template == tmp_path / "runs" / str(session.run_id) / "chat_template.jinja"
    text = template.read_text(encoding="utf-8")
    assert "You are Ada." in text and text.endswith("{{ messages[0]['content'] }}")
    assert store.run(session.run_id)["provenance"]["system_prompt"] == {"text": "You are Ada.",
                                                                        "template_file": str(template)}


def test_a_system_prompt_is_refused_where_it_cannot_apply(templated, no_other_servers, tmp_path):
    store, _ = templated
    with pytest.raises(runs.RunError, match="only on llama.cpp"):
        runs.Session(store.path, "fake-bmoe", "tiny", system_prompt="You are Ada.")
    bare = tmp_path / "Bare-Q4_K_M.gguf"
    write_gguf(bare, [("token_embd.weight", 64)], {"general.architecture": (8, "qwen35")})
    store.add_model("bare", str(bare))
    with pytest.raises(runs.RunError, match="has no chat template"):
        runs.Session(store.path, "fake-rec", "bare", system_prompt="You are Ada.")
    with pytest.raises(runs.RunError, match="can't read the chat template"):
        runs.Session(store.path, "fake-rec", "9b", system_prompt="You are Ada.")
    with pytest.raises(runs.RunError, match="--chat-template-file"):
        runs.Session(store.path, "fake-rec", "tiny", flags=["--chat-template-file", "x.jinja"],
                     system_prompt="You are Ada.")
    assert store.runs() == []


def manifest_of(run_id):
    return json.loads((config.run_dir(run_id) / "run.json").read_text(encoding="utf-8"))


def test_a_check_leaves_a_manifest_naming_what_served_it(fake_servers, no_other_servers):
    store, _ = fake_servers
    run_id = runs.check(store, "fake-llama", "9b", timeout=20)
    m = manifest_of(run_id)
    assert m["run"] == {"id": run_id, "kind": "check", "status": "done", "end_reason": "done", "error": None,
                        "exit_code": store.run(run_id)["exit_code"], "backfilled": False}
    assert (m["model"]["name"], m["model"]["id"], m["model"]["path"]) == ("9b", 1,
                                                                        "D:/models/x/Qwen3.5-9B-Q4_K_M.gguf")
    assert (m["server"]["name"], m["server"]["kind"], m["server"]["exe"]) == ("fake-llama", "llamacpp", str(FAKE))
    assert m["server"]["version"] == "version: 12248 (3837bf0bc)"
    assert m["command"] == store.run(run_id)["command"] and m["command"][m["command"].index("-c") + 1] == "24576"
    assert m["machine"]["label"] == "16 GB 2x8 @2133"
    assert (m["experiment"], m["arm"], m["baseline_version"]) == (None, None, None)
    t = m["times"]
    assert t["started"]["utc"].endswith("Z") and t["ready"] and t["ended"]["local"][:4] == t["ended"]["utc"][:4]
    logs = m["logs"]
    assert logs["server_log"]["lines"] == len(store.lines(run_id)) > 0 and logs["server_log"]["in"] == "database"
    assert (logs["inspect"], logs["request_proxy"]) == ([], None)
    assert "request_proxy" not in m["unknown"]  # a check sends nothing through the proxy: nothing is missing


def test_a_manifest_is_written_at_the_start_and_completed_at_the_end(fake_servers, no_other_servers):
    store, _ = fake_servers
    session = runs.Session(store.path, "fake-llama", "9b", probe=FakeProbe())
    session.start(timeout=20)
    m = manifest_of(session.run_id)
    assert (m["run"]["status"], m["run"]["end_reason"], m["times"]["ended"]) == ("running", None, None)
    assert m["command"][0] and m["times"]["started"] and m["unknown"] == {}
    session.stop()
    m = manifest_of(session.run_id)
    assert (m["run"]["status"], m["run"]["end_reason"]) == ("done", "done") and m["times"]["ended"]
    assert m["idle_reading"]["ram_pct"] == 50.0 and m["at_start"]["gpu_total_mib"] == 8192.0
    assert m["machine"]["label"] == "16 GB 2x8 @2133"


def test_a_failed_run_and_a_memory_abort_end_their_manifests(fake_servers, no_other_servers):
    store, _ = fake_servers
    failed = runs.check(store, "fake-dying", "9b", timeout=20)
    m = manifest_of(failed)
    assert (m["run"]["status"], m["run"]["end_reason"]) == ("failed", "failed")
    assert "exited with code 3" in m["run"]["error"]
    assert m["times"]["ready"] is None and "never became ready" in m["unknown"]["times.ready"]
    session = runs.Session(store.path, "fake-llama", "9b", probe=FakeProbe(ram=lambda n, pid: 90.0 if pid else 50.0))
    with pytest.raises(runs.MemoryGuard):
        session.start(timeout=20)
    m = manifest_of(session.run_id)
    assert m["run"]["status"] == "aborted-memory" and "RAM at 90.0 %" in m["run"]["error"]


def test_a_refused_start_leaves_no_manifest(fake_servers, monkeypatch):
    store, _ = fake_servers
    monkeypatch.setattr(procs, "running_model_servers", lambda: [("llama-server.exe", 4242)])
    session = runs.Session(store.path, "fake-llama", "9b", probe=FakeProbe())
    with pytest.raises(procs.Busy):
        session.start(timeout=20)
    assert not (config.home() / "runs").exists() or not list((config.home() / "runs").iterdir())


def test_an_imported_log_says_what_it_could_not_know(store):
    run_id = runs.import_log(store, FIXTURES / "bmoe-cli-run-a.log", "bmoe")
    m = manifest_of(run_id)
    assert m["run"]["kind"] == "import" and m["command"] is None and m["model"]["name"] is None
    assert m["unknown"]["command"] and m["unknown"]["machine"] and "hwinfo" in m["unknown"]
