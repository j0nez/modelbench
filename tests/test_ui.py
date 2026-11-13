"""Each page builds and shows what the database holds, in NiceGUI's in-process user simulation (no browser)."""

import pytest
from conftest import FAKE
from nicegui import ui as nicegui_ui
from nicegui.testing import user_simulation

from modelbench import config, ui

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def seeded(store):
    store.import_defaults(config.load_defaults())
    store.add_model("qwen-moe", "D:/models/Qwen3.6-35B-A3B-Q4_K_M.gguf", ctx=16384)
    store.add_server("fake", "llamacpp", FAKE, port=8099)
    run_id = store.new_run("suite", status="done", suite="speed", model_id=store.model("qwen-moe")["id"],
                           server_id=store.server("fake")["id"], ctx=16384, backend="CUDA",
                           result={"rungs": [{"rung": 512, "n": 3, "prompt_tokens": 552, "decode_tps": {"p50": 21.7}}],
                                   "memory": {"ram_pct": 80.1}, "spill": None})
    store.add_lines(run_id, [(0, 0.0, 0.0, "llama-server", "stderr", "load_tensors: CUDA0 model buffer size",
                              "buffer", {"device": "CUDA0", "mib": 4685.2})])
    store.add_telemetry(run_id, [{"seq": 0, "t": 1.0, "t_rel": 0.0, "phase": "steady", "ram_pct": 80.1,
                                  "commit_pct": 60.0}])
    store.new_run("suite", status="queued", suite="speed", model_id=store.model("qwen-moe")["id"],
                  server_id=store.server("fake")["id"])
    return store, run_id


async def test_every_page_builds(seeded):
    _, run_id = seeded
    async with user_simulation(root=ui.root) as user:
        await user.open("/")
        await user.should_see("Results")
        await user.open(f"/run/{run_id}")
        await user.should_see("qwen-moe")
        await user.should_see("RAM")
        await user.open("/queue")
        await user.should_see("queued")
        await user.open("/models")
        await user.should_see("qwen-moe")
        await user.open("/servers")
        await user.should_see("bmoe-server")
        await user.open("/suites")
        await user.should_see("ladder")
        await user.open("/settings")
        await user.should_see("ram_limit_pct")


async def test_a_suite_edit_is_checked_and_saved(seeded):
    store, _ = seeded
    async with user_simulation(root=ui.root) as user:
        await user.open("/suites")
        user.find(marker="speed-ladder").clear().type("4096, 512")
        user.find(marker="speed-repetitions").clear().type("2")
        user.find(marker="speed-save").click()
        await user.should_see("saved")
    assert store.suite("speed")["config"]["ladder"] == [512, 4096]
    assert store.suite("speed")["config"]["repetitions"] == 2


async def test_the_compare_page_shows_deltas_and_tabs(seeded):
    store, base = seeded
    other = store.new_run("suite", status="done", suite="speed", model_id=store.model("qwen-moe")["id"],
                          server_id=store.server("fake")["id"], ctx=16384, backend="CUDA",
                          result={"rungs": [{"rung": 512, "n": 2, "prompt_tokens": 552,
                                             "decode_tps": {"p50": 30.0}}], "memory": {}, "spill": "shared rose"})
    for run_id, decode in ((base, (21.0, 22.0)), (other, (30.0, 31.0))):
        for rep, d in enumerate(decode):
            store.add_sample(run_id, {"rung": 512, "rep": rep, "warmup": 0, "t": 1.0, "decode_tps": d})
    async with user_simulation(root=ui.root) as user:
        await user.open(f"/compare/{base},{other}")
        await user.should_see("Overview")
        await user.should_see("Quality")
        await user.should_see("[spill]")
        rows = [row for table in user.find(nicegui_ui.table).elements for row in table.rows]
        decode = next(row for row in rows if row["metric"] == "decode_tps")
        assert (decode["baseline"], decode["this run"], decode["verdict"]) == (21.5, 30.5, "better")
        await user.open("/compare")
        await user.should_see("baseline")


async def test_a_failed_start_from_the_servers_page_is_shown(seeded, no_other_servers, free_port, monkeypatch):
    # the start refreshes the server list (and with it the Start button) while the server loads
    from conftest import FakeProbe

    from modelbench import telemetry

    monkeypatch.setattr(telemetry, "Probe", FakeProbe)
    store, _ = seeded
    store.add_server("dies", "llamacpp", FAKE, port=free_port)
    try:
        async with user_simulation(root=ui.root) as user:
            await user.open("/servers")
            user.find(marker="model-dies").elements.pop().value = "qwen-moe"
            user.find(marker="extra-dies").type("--die-while-loading")
            user.find(marker="start-dies").click()
            await user.should_see("did not come up", retries=100)
    finally:
        ui.SESSIONS.stop_all()  # never leave a fake server behind
    assert not ui.SESSIONS.any_running()


def test_the_app_shuts_down_cleanly(store, tmp_path):
    # NiceGUI hands a one-parameter shutdown handler the App: the queue's stop must not take it for a timeout
    import asyncio

    main = tmp_path / "main.py"
    main.write_text("from modelbench import app\napp._serve(0, open_window=lambda url: None)\n", encoding="utf-8")

    async def serve_and_stop():
        async with user_simulation(main_file=main) as user:
            await user.open("/")
            await user.should_see("Results")

    asyncio.run(serve_and_stop())


def _quality_run(store, scores):
    model, server = store.model("qwen-moe")["id"], store.server("fake")["id"]
    tests = [{"test": "bfcl.simple", "n": len(scores), "score": sum(scores) / len(scores), "passed": sum(scores),
              "errors": 0, "loop_rate": 0.0, "text_loop_rate": 0.0, "terminations": {}, "turns": None,
              "output_tokens": 30, "time_s": 0.4}]
    run_id = store.new_run("suite", status="done", suite="quality", model_id=model, server_id=server, ctx=16384,
                           config={"tests": ["bfcl.simple"], "limit": len(scores)},
                           result={"tests": tests, "score": tests[0]["score"], "n": len(scores),
                                   "logs": ["run-1/x_bfcl-simple.eval"]})
    store.add_predictions(run_id, [
        {"test": "bfcl.simple", "sample_id": f"s{i}", "epoch": 1, "target": {"kind": "ast"}, "prediction": {},
         "input_tokens": 1, "output_tokens": 1, "time_s": 0.1, "error": None,
         "score": {"value": float(v), "passed": bool(v), "explanation": "", "metrics": {}, "scorer": "t"}}
        for i, v in enumerate(scores)])
    return run_id


async def test_quality_runs_show_per_test_on_results_run_and_compare_pages(seeded, monkeypatch):
    store, _ = seeded
    base, other = _quality_run(store, [0, 0, 0, 1]), _quality_run(store, [1, 1, 1, 1])
    opened = []
    monkeypatch.setattr(ui.viewer, "ensure", lambda port: opened.append(port))
    async with user_simulation(root=ui.root) as user:
        await user.open("/")
        await user.should_see("Quality per test")
        await user.open(f"/run/{other}")
        await user.should_see("Quality: score 1.0 over 4 samples")
        user.find(marker="inspect-0").click()
        await user.open(f"/compare/{base},{other}")
        await user.should_see("Quality")
        rows = [row for table in user.find(nicegui_ui.table).elements for row in table.rows]
        score = next(row for row in rows if row.get("test") == "bfcl.simple" and row["metric"] == "score")
        assert (score["baseline"], score["this run"], score["pairs"]) == (0.25, 1.0, 4)
    assert opened == [7575]


async def test_the_quality_suite_is_edited_with_its_own_fields(seeded):
    store, _ = seeded
    async with user_simulation(root=ui.root) as user:
        await user.open("/suites")
        user.find(marker="quality-limit").clear().type("5")
        user.find(marker="quality-save").click()
        await user.should_see("quality saved")
        user.find(marker="quality-limit").clear().type("0")
        user.find(marker="quality-save").click()
        await user.should_see("not saved")
    assert store.suite("quality")["config"]["limit"] == 5
