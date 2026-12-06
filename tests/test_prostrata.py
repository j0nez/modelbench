import json
from pathlib import Path

from conftest import FAKE, fake_argv

from modelbench import runs
from modelbench.adapters import Launch, ProStrataServer
from modelbench.capture import LogCapture

MODEL = "D:/models/Qwen4-35B-A3B-VAL-APEX-MiniPlus-V3-00001-of-00002.gguf"


def test_server_and_profile_flags_merge_into_one_front_end_half_and_one_engine_half():
    server = ["--ps-data", "D:/Pro-Strata-data", "--temp", "1.0", "--", "--kv", "q8_0"]
    profile = ["--reasoning-effort", "low", "--", "--tail-skip", "0"]
    assert ProStrataServer.merge(server, profile) == [
        "--ps-data", "D:/Pro-Strata-data", "--temp", "1.0", "--reasoning-effort", "low",
        "--", "--kv", "q8_0", "--tail-skip", "0"]
    assert ProStrataServer.merge(["--temp", "1.0"], ["--top-k", "20"]) == ["--temp", "1.0", "--top-k", "20"]
    assert runs.start_flags({"kind": "prostrata", "flags": ["--", "--kv", "q8_0"]}, ["--top-k", "20"]) == [
        "--top-k", "20", "--", "--kv", "q8_0"]
    assert runs.start_flags({"kind": "llamacpp", "flags": ["-fa", "on"]}, ["--", "x"]) == ["-fa", "on", "--", "x"]


def test_the_command_puts_the_model_and_context_on_both_halves_and_takes_out_the_data_folder(tmp_path):
    flags = ["--ps-data", str(tmp_path / "ps"), "--mmproj", "D:/mm.gguf", "--", "--kv", "q8_0", "--tail-skip", "0"]
    server = ProStrataServer(["unbiased-strata.exe"], Launch(Path(MODEL), 65536, port=8096, flags=flags), None,
                             tmp_path / "default")
    assert server.command() == [
        "unbiased-strata.exe", "-m", str(Path(MODEL)), "--host", "127.0.0.1", "--port", "8096", "--no-webui",
        "--engine", "strata-poly", "--mmproj", "D:/mm.gguf",
        "--", "--model", str(Path(MODEL)), "--max-context", "65536", "--kv", "q8_0", "--tail-skip", "0"]
    assert server.data_dir == tmp_path / "ps"
    assert server.environment()["LOCALAPPDATA"] == str(tmp_path / "ps")


def test_a_named_engine_is_kept_and_without_a_data_flag_the_apps_folder_is_used(tmp_path):
    server = ProStrataServer(["x.exe"], Launch(Path(MODEL), 4096, port=1, flags=["--engine", "strata"]), None,
                             tmp_path / "default")
    command = server.command()
    assert command.count("--engine") == 1 and command[command.index("--engine") + 1] == "strata"
    assert command[-5:] == ["--", "--model", str(Path(MODEL)), "--max-context", "4096"]
    assert server.data_dir == tmp_path / "default"


def test_the_version_comes_from_the_release_folder(tmp_path):
    exe = tmp_path / "Pro-Strata-v0.1.02" / "Pro-Strata-v0.1.02-windows-x64-cuda12" / "unbiased-strata.exe"
    assert ProStrataServer.version(exe) == "Pro-Strata 0.1.02"
    assert ProStrataServer.version(tmp_path / "unbiased-strata.exe") is None
    assert runs.server_version([str(exe)], "prostrata") == "Pro-Strata 0.1.02"


def test_start_ready_warmup_stop_with_localappdata_on_the_data_folder(store, free_port, no_other_servers, tmp_path):
    record = tmp_path / "record.jsonl"
    run = store.new_run("check", family=ProStrataServer.family)
    capture = LogCapture(store.path, run, ProStrataServer.family)
    launch = Launch(MODEL, 8192, port=free_port, flags=["--ps-data", str(tmp_path / "ps"), "--", "--kv", "q8_0"])
    server = ProStrataServer(fake_argv("llamacpp", "--load-seconds", "0.2", "--record", str(record)), launch, capture,
                             tmp_path / "default")
    server.ensure_loaded()
    try:
        server.wait_ready(timeout=20)
        assert server.tokenize("one two three") is not None
        server.warmup([{"role": "user", "content": "hi"}], max_tokens=4)
    finally:
        server.stop()
        capture.close()
    start = json.loads(record.read_text(encoding="utf-8").splitlines()[0])
    assert start["localappdata"] == str(tmp_path / "ps") and (tmp_path / "ps").is_dir()
    assert start["argv"][start["argv"].index("--") + 1:] == ["--model", MODEL, "--max-context", "8192", "--kv", "q8_0"]
    assert any(line["text"] == f"LOCALAPPDATA={tmp_path / 'ps'}" for line in store.lines(run))


def test_a_prostrata_server_row_is_stored_and_its_session_merges_the_flags(store, tmp_path, monkeypatch):
    store.add_server("pro-strata", "prostrata", str(FAKE), port=8096,
                     flags=["--ps-data", "D:/ps", "--", "--kv", "q8_0"])
    store.add_model("qwen4", tmp_path / "Qwen4-Q4_K_M.gguf")
    assert store.server("pro-strata")["kind"] == "prostrata"
    session = runs.Session(store.path, "pro-strata", "qwen4", ctx=65536,
                           flags=["--top-k", "20", "--", "--tail-skip", "0"], watch=False)
    assert session.launch.flags == ["--ps-data", "D:/ps", "--top-k", "20", "--", "--kv", "q8_0", "--tail-skip", "0"]
