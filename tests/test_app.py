import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from modelbench import app, procs


@pytest.fixture
def api(store):
    web = FastAPI()
    web.include_router(app.API)
    return TestClient(web), store


def test_api_lists_runs_and_searches_a_log(api):
    client, store = api
    store.add_model("9b", "D:/x/Q-9B-Q4_K_M.gguf")
    run_id = store.new_run("check", model_id=store.model("9b")["id"])
    store.add_lines(run_id, [(0, 0.0, 0.0, "llama-server", "stderr", "load_tensors: CUDA0 model buffer size",
                              "buffer", {"device": "CUDA0", "mib": 4685.2}),
                             (1, 0.1, 0.1, "llama-server", "stderr", "srv ready", None, None)])
    store.add_telemetry(run_id, [{"seq": i, "t": i, "t_rel": i, "phase": "steady", "ram_pct": 50} for i in range(3)])
    assert client.get("/api/health").json()["app"] == "modelbench"
    assert [r["model"] for r in client.get("/api/runs").json()] == ["9b"]
    assert client.get(f"/api/runs/{run_id}").json()["kind"] == "check"
    assert client.get("/api/runs/999").status_code == 404
    assert [line["seq"] for line in client.get(f"/api/runs/{run_id}/log", params={"grep": "4685"}).json()] == [0]
    assert [line["seq"] for line in client.get(f"/api/runs/{run_id}/log", params={"after": 0}).json()] == [1]
    assert [r["seq"] for r in client.get(f"/api/runs/{run_id}/telemetry", params={"after": 1}).json()] == [2]


def _listen(free_port, body):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = HTTPServer(("127.0.0.1", free_port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_a_second_start_opens_the_window_on_the_running_app(free_port):
    server = _listen(free_port, {"app": "modelbench"})
    opened, served = [], []
    try:
        assert app.launch(free_port, open_window=opened.append, serve=served.append) == "opened"
    finally:
        server.shutdown()
    assert opened == [f"http://127.0.0.1:{free_port}/"] and served == []


def test_a_port_taken_by_something_else_is_refused(free_port):
    server = _listen(free_port, {"app": "something else"})
    try:
        with pytest.raises(procs.Busy, match=str(free_port)):
            app.launch(free_port, open_window=print, serve=print)
    finally:
        server.shutdown()


def test_a_free_port_serves(free_port):
    served = []
    assert app.launch(free_port, open_window=print, serve=served.append) == "served"
    assert served == [free_port]


def test_ports_of_other_programs_are_refused():
    with pytest.raises(procs.Busy, match="brain"):
        app.launch(8080, open_window=print, serve=print)
