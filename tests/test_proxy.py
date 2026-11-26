import json
import subprocess
import sys
import time

import httpx
import pytest
from conftest import FAKE

from modelbench import proxy
from modelbench.chat import stream_chat


@pytest.fixture
def fake(tmp_path, free_port):
    """A fake llama-server that records every request body it receives."""
    record = tmp_path / "record.jsonl"
    proc = subprocess.Popen([sys.executable, "-u", str(FAKE), "--mode", "llamacpp", "--load-seconds", "0",
                             "--port", str(free_port), "--record", str(record), "--itl-ms", "1", "--ttft-ms", "1"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    root = f"http://127.0.0.1:{free_port}"
    deadline = time.monotonic() + 20
    while True:
        try:
            if httpx.get(root + "/health", timeout=1).status_code == 200:
                break
        except httpx.HTTPError:
            pass
        assert time.monotonic() < deadline, "the fake server did not start"
        time.sleep(0.05)

    def received():
        lines = record.read_text(encoding="utf-8").splitlines()
        return [json.loads(line)["body"] for line in lines if '"body"' in line]
    yield root, received
    proc.kill()
    proc.wait()


def started(root, tmp_path, rules=None):
    p = proxy.RequestProxy(root, rules or {}, tmp_path / "requests.jsonl")
    p.start()
    return p


def chat(p, **body):
    response = httpx.post(p.root + "/v1/chat/completions", timeout=30, json={
        "messages": [{"role": "user", "content": "hi there"}], "max_tokens": 3, **body})
    response.raise_for_status()
    return response.json()


def test_forced_set_and_dropped_fields_reach_the_server_as_the_arm_sets_them(fake, tmp_path):
    root, received = fake
    for rules, sent, expect in (
            ({"force": {"parallel_tool_calls": False}}, {"parallel_tool_calls": True}, False),
            ({"force": {"parallel_tool_calls": True}}, {}, True),
            ({"drop": ["parallel_tool_calls"]}, {"parallel_tool_calls": True}, None),
            ({"set": {"parallel_tool_calls": True}}, {"parallel_tool_calls": False}, False),  # set: only when missing
            ({"set": {"parallel_tool_calls": True}}, {}, True)):
        p = started(root, tmp_path, rules)
        try:
            chat(p, top_k=40, **sent)
        finally:
            p.stop()
        body = received()[-1]
        assert body.get("parallel_tool_calls") == expect, rules
        assert body["top_k"] == 40 and body["messages"] == [{"role": "user", "content": "hi there"}]  # untouched


def test_a_streamed_answer_arrives_intact_and_in_order(fake, tmp_path):
    root, _ = fake
    body = {"messages": [{"role": "user", "content": "count"}], "max_tokens": 12, "stream": True,
            "stream_options": {"include_usage": True}}
    with httpx.Client(trust_env=False) as client:
        direct = stream_chat(client, root + "/v1/chat/completions", body)
        p = started(root, tmp_path)
        try:
            via = stream_chat(client, p.root + "/v1/chat/completions", body)
        finally:
            p.stop()
    assert via["answer"] == direct["answer"] and len(via["answer"].split()) == 12
    assert len(via["times"]) == len(direct["times"]) and via["usage"] == direct["usage"]
    assert via["timings"]["predicted_n"] == 12


def test_the_log_holds_both_bodies_tokens_and_the_tool_bytes_per_request(fake, tmp_path):
    root, _ = fake
    tools = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {}}}}]
    p = started(root, tmp_path, {"force": {"temperature": 0.7}, "drop": ["seed"]})
    try:
        chat(p, tools=tools, seed=3)
        chat(p)
    finally:
        p.stop()
    rows = proxy.read_log(tmp_path / "requests.jsonl")
    assert len(rows) == 2
    first = rows[0]
    assert first["path"] == "/v1/chat/completions" and first["status"] == 200 and first["utc"].endswith("Z")
    assert first["received"]["seed"] == 3 and "temperature" not in first["received"]
    assert first["forwarded"]["temperature"] == 0.7 and "seed" not in first["forwarded"]
    assert first["tool_bytes"] == len(json.dumps(tools, separators=(",", ":")).encode())
    assert first["prompt_tokens"] and first["completion_tokens"]
    assert rows[1]["tool_bytes"] == 0
    assert "temperature 0.7 (added)" in proxy.as_text(rows) and "seed dropped" in proxy.as_text(rows)


def test_rules_are_checked():
    proxy.check_rules({"set": {"a": 1}, "force": {"b": 2}, "drop": ["c"]})
    for bad, match in (({"colour": {}}, "set, force and drop"), ({"force": []}, "force: a table"),
                       ({"drop": "seed"}, "drop: a list"), ({"force": {"seed": 1}, "drop": ["seed"]}, "both")):
        with pytest.raises(ValueError, match=match):
            proxy.check_rules(bad)


def test_a_suite_run_goes_through_the_proxy_with_its_rules_and_names_the_log(store, free_port, no_other_servers,
                                                                            tmp_path, capsys):
    from conftest import FakeProbe

    from modelbench import manifest, worker
    from modelbench.cli import main
    record = tmp_path / "server.jsonl"
    store.add_model("9b", "D:/models/x/Qwen3.5-9B-Q4_K_M.gguf", ctx=4096)
    store.add_server("fake", "llamacpp", FAKE, port=free_port,
                     flags=["--mode", "llamacpp", "--load-seconds", "0.1", "--record", str(record)])
    store.add_suite("speed", "speed", {"ladder": [20], "output_tokens": 4, "repetitions": 1, "warmup": False})
    run_id = worker.enqueue(store, "speed", "fake", "9b", request={"force": {"parallel_tool_calls": False}})
    worker.drain(store, probe=FakeProbe())
    assert store.run(run_id)["status"] == "done"
    bodies = [json.loads(line)["body"] for line in record.read_text(encoding="utf-8").splitlines()
              if '"/v1/chat/completions"' in line]
    assert bodies and all(b["parallel_tool_calls"] is False for b in bodies)
    rows = proxy.read_log(proxy.log_path(run_id))
    assert len(rows) == len(bodies)
    logs = manifest.load(store, run_id)["logs"]["request_proxy"]
    assert logs["file"] == proxy.log_path(run_id).as_posix() and logs["requests"] == len(rows)
    assert "request_proxy" not in manifest.load(store, run_id)["unknown"]
    capsys.readouterr()
    main(["requests", str(run_id)])
    assert "parallel_tool_calls false (added)" in capsys.readouterr().out


def test_the_deny_proxy_refuses_and_logs_everything_that_reaches_it(tmp_path):
    import socket
    log = tmp_path / proxy.NETWORK_FILE
    deny = proxy.DenyProxy(log).start()
    try:
        with httpx.Client(proxy=deny.root, trust_env=False) as client:
            outside = client.get("http://example.invalid/page")
            brain = client.post("http://127.0.0.1:8080/v1/chat/completions", json={"messages": []})
        host, port = deny.server.server_address[:2]
        with socket.create_connection((host, port), timeout=5) as sock:  # an https client asks for a tunnel
            sock.sendall(b"CONNECT example.invalid:443 HTTP/1.1\r\nHost: example.invalid:443\r\n\r\n")
            tunnel = sock.recv(100)
    finally:
        deny.stop()
    assert outside.status_code == brain.status_code == 403 and b" 403 " in tunnel
    rows = proxy.read_log(log)
    assert [(r["method"], r["target"]) for r in rows] == [
        ("GET", "http://example.invalid/page"), ("POST", "http://127.0.0.1:8080/v1/chat/completions"),
        ("CONNECT", "example.invalid:443")]
    assert all(r["utc"].endswith("Z") for r in rows)


def test_a_deny_proxy_that_never_started_can_be_stopped(tmp_path):
    proxy.DenyProxy(tmp_path / proxy.NETWORK_FILE).stop()  # returns at once
