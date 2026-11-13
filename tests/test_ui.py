"""Each page builds and shows what the database holds, in NiceGUI's in-process user simulation (no browser)."""

import pytest
from conftest import FAKE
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
