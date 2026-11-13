import os
import socket
import time
from pathlib import Path

import pytest
from conftest import FIXTURES, fake_argv

from modelbench import procs
from modelbench.adapters import BmoeServer, Launch, LlamaServer, NotReady, ServerExited
from modelbench.capture import LogCapture


def started(cls, store, launch, *args, mode="llamacpp", fake=()):
    run = store.new_run("check", family=cls.family)
    capture = LogCapture(store.path, run, cls.family)
    server = cls(fake_argv(mode, *fake), launch, capture, *args)
    return run, capture, server


def test_llama_server_command_pins_one_slot_and_plain_logs():
    server = LlamaServer(["llama-server.exe"], Launch("D:/m.gguf", 8192, port=8090, flags=["--cache-ram", "0"]),
                         capture=None)
    command = server.command()
    assert command[:5] == ["llama-server.exe", "-m", "D:/m.gguf", "-c", "8192"]
    assert command[command.index("--parallel") + 1] == "1"
    assert command[command.index("--log-colors") + 1] == "off"
    assert "--metrics" in command and command[-2:] == ["--cache-ram", "0"]
    assert server.base_url == "http://127.0.0.1:8090/v1"


def test_bmoe_server_command_keeps_the_owners_settings_apart():
    server = BmoeServer(["bmoe-server.exe"], Launch("D:/moe.gguf", 8192, port=8766, flags=["--ubatch", "512"]),
                        capture=None, data_dir="D:/home/bmoe-data")
    command = server.command()
    assert Path(command[command.index("--data-dir") + 1]) == Path("D:/home/bmoe-data")
    assert command[command.index("--parent-pid") + 1] == str(os.getpid())
    assert command[command.index("--ctx-size") + 1] == "8192" and "--chat-only" in command
    assert command[-2:] == ["--ubatch", "512"]


def test_llama_server_start_ready_warmup_stop(store, free_port, no_other_servers):
    launch = Launch("D:/m.gguf", 4096, port=free_port)
    run, capture, server = started(LlamaServer, store, launch,
                                   fake=("--load-seconds", "0.5", "--log", str(FIXTURES / "llama-server-9b-cuda.log")))
    server.ensure_loaded()
    try:
        load = server.wait_ready(timeout=20)
        assert load >= 0.5
        assert server.info()["model_path"] == "D:/m.gguf"
        reply = server.warmup([{"role": "user", "content": "hi"}], max_tokens=4)
        assert reply["echo"]["cache_prompt"] is False and reply["echo"]["seed"] == 0
    finally:
        server.stop()
        capture.close()
    assert server.proc.poll() is not None
    texts = [line["text"] for line in store.lines(run)]
    assert texts[0].startswith("start: ") and "ready after" in " ".join(texts) and texts[-1] == "stop"
    assert store.lines(run, kind="buffer")  # the server's own lines, parsed as they came


def test_a_server_that_dies_while_loading(store, free_port, no_other_servers):
    run, capture, server = started(LlamaServer, store, Launch("D:/m.gguf", 4096, port=free_port),
                                   fake=("--die-while-loading",))
    server.ensure_loaded()
    with pytest.raises(ServerExited) as exited:
        server.wait_ready(timeout=20)
    server.stop()
    capture.close()
    assert exited.value.code == 3
    assert store.lines(run, kind="error")[0]["text"].endswith("std::bad_alloc'")


def test_not_ready_in_time(store, free_port, no_other_servers):
    run, capture, server = started(LlamaServer, store, Launch("D:/m.gguf", 4096, port=free_port),
                                   fake=("--load-seconds", "30"))
    server.ensure_loaded()
    try:
        started_at = time.monotonic()
        with pytest.raises(NotReady):
            server.wait_ready(timeout=1)
        assert time.monotonic() - started_at < 5
    finally:
        server.stop()
        capture.close()


def test_bmoe_server_ready_from_api_info(store, free_port, no_other_servers, tmp_path):
    run, capture, server = started(BmoeServer, store, Launch("D:/moe.gguf", 8192, port=free_port), tmp_path,
                                   mode="bmoe")
    server.ensure_loaded()
    try:
        server.wait_ready(timeout=20)
        assert server.info()["state"] == "ready"
    finally:
        server.stop()
        capture.close()


def test_refuses_while_another_model_server_runs(store, free_port, monkeypatch):
    monkeypatch.setattr(procs, "running_model_servers", lambda: [("bmoe-server.exe", 16144)])
    run, capture, server = started(LlamaServer, store, Launch("D:/m.gguf", 4096, port=free_port))
    with pytest.raises(procs.Busy, match=r"bmoe-server.exe \(pid 16144\)"):
        server.ensure_loaded()
    capture.close()
    assert server.proc is None


def test_refuses_a_taken_port(store, free_port, no_other_servers):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", free_port))
        listener.listen()
        run, capture, server = started(LlamaServer, store, Launch("D:/m.gguf", 4096, port=free_port))
        with pytest.raises(procs.Busy, match=str(free_port)):
            server.ensure_loaded()
        capture.close()
    assert server.proc is None


def test_the_process_list_finds_real_processes():
    # whatever runs on this PC: the call works and returns (name, pid) pairs
    assert all(isinstance(pid, int) for _name, pid in procs.running_model_servers())
