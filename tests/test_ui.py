"""Each page builds and shows what the database holds, in NiceGUI's in-process user simulation (no browser)."""

import asyncio

import pytest
from conftest import FAKE, FakeProbe
from nicegui import ui as nicegui_ui
from nicegui.testing import user_simulation

from modelbench import config, telemetry, ui
from modelbench.quality import viewer
from modelbench.ui import system

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def fake_monitor(monkeypatch):
    """The sidebar's memory bars read the machine monitor: a fake one here, never this PC."""
    monitor = telemetry.Monitor(probe=lambda: FakeProbe(), every=0.05)
    monkeypatch.setattr(system, "MONITOR", monitor)
    yield monitor
    monitor.stop()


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
        await user.should_see("No server running")
        await user.open("/results")
        await user.should_see("only runs with results")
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
        await user.should_see("New suite")
        await user.open("/settings")
        await user.should_see("ram_limit_pct")


async def test_a_raised_ctx_shows_in_the_queue_and_the_run_and_the_suite_says_its_need(seeded):
    from modelbench import worker
    store, _ = seeded
    run_id = worker.enqueue(store, "recall", "fake", "qwen-moe")  # the model's 16k, the recall suite's 24k prompts
    note = "ctx 25,856: raised from 16,384 for recall's 24k prompts"
    async with user_simulation(root=ui.root) as user:
        await user.open("/queue")
        await user.should_see(note, retries=20)
        await user.open(f"/run/{run_id}")
        await user.should_see(note)
        await user.open("/suites")
        user.find(marker="recall-open").click()
        await user.should_see("context: needs 25,664 tokens for its 24k prompts and the reply: a run with less gets "
                              "25,856, unless a ctx is given for it")
        user.find(marker="instructions-open").click()
        await user.should_see("context: no need of its own (its prompts are short)")


async def test_a_built_in_suite_is_read_only_and_ones_own_is_made_from_it(seeded):
    store, _ = seeded
    speed = store.suite("speed")["config"]
    async with user_simulation(root=ui.root) as user:
        await user.open("/suites")
        await user.should_see("Tool calls")  # what each suite measures, not its runner
        user.find(marker="speed-open").click()
        await user.should_see("built-in: it stays as the app ships it")
        await user.should_not_see(marker="view-edit")
        user.find(marker="view-make").click()
        user.find(marker="wizard-name").clear().type("speed-quick")
        user.find(marker="wizard-ladder").clear().type("4096, 512")
        user.find(marker="wizard-repetitions").clear().type("two")
        user.find(marker="wizard-save").click()
        await user.should_see("not saved: repetitions")
        user.find(marker="wizard-repetitions").clear().type("2")
        user.find(marker="wizard-save").click()
        await user.should_see("speed-quick saved")
        await user.should_see(marker="speed-quick-edit")
        user.find(marker="suites-view").elements.pop().value = "cards"
        await user.should_see(marker="speed-quick-edit")  # the same suites as cards
        await user.should_see("repetitions 3 → 2")  # what it changes from the built-in
    assert store.setting("suites_view") == "cards"
    mine = store.suite("speed-quick")
    assert mine["config"] == {**speed, "ladder": [512, 4096], "repetitions": 2} and mine["template"] == "speed"
    assert store.suite("speed")["config"] == speed and store.suite("speed")["builtin"]


async def test_the_compare_page_says_the_short_answer_in_words(seeded):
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
        await user.should_see("The short answer")
        await user.should_see("Writing speed")
        await user.should_see("42 % faster on average over 1 prompt size: a real difference")
        await user.should_see("What the benchmarks do, and what the words mean")
        await user.should_see("[spill]")
        rows = [row for table in user.find(nicegui_ui.table).elements for row in table.rows]
        decode = next(row for row in rows if row["metric"] == "decode_tps")
        assert (decode["reference run"], decode["this run"], decode["verdict"]) == (21.5, 30.5, "better")
        await user.open("/compare")
        await user.should_see("reference run")
        await user.should_see("One tool, one call")  # the test descriptions, open when no runs are chosen


async def test_an_old_compare_link_opens_with_its_first_run_as_the_reference_run(seeded):
    """Compare's links keep their form (/compare/{reference},{others}); the first id is the reference run."""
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
        await user.should_see("reference run")
        await user.should_see("The short answer")
        await user.should_not_see("baseline")
        rows = [row for table in user.find(nicegui_ui.table).elements for row in table.rows]
        decode = next(row for row in rows if row["metric"] == "decode_tps")
        assert (decode["reference run"], decode["this run"]) == (21.5, 30.5)


async def test_the_theme_toggle_is_remembered(seeded):
    store, _ = seeded
    async with user_simulation(root=ui.root) as user:
        await user.open("/")  # dark by default
        user.find(marker="theme-toggle").click()
    assert store.setting("theme") == "light"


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


def _quality_run(store, scores, depth_grid=None):
    model, server = store.model("qwen-moe")["id"], store.server("fake")["id"]
    tests = [{"test": "bfcl.simple", "n": len(scores), "score": sum(scores) / len(scores), "passed": sum(scores),
              "errors": 0, "loop_rate": 0.0, "text_loop_rate": 0.0, "terminations": {}, "turns": None,
              "output_tokens": 30, "time_s": 0.4}]
    run_id = store.new_run("suite", status="done", suite="quality", model_id=model, server_id=server, ctx=16384,
                           config={"tests": ["bfcl.simple"], "limit": len(scores)},
                           result={"tests": tests, "score": tests[0]["score"], "n": len(scores),
                                   "logs": ["run-1/x_bfcl-simple.eval"],
                                   **({"depth_grid": depth_grid} if depth_grid else {})})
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
    monkeypatch.setattr(viewer, "ensure", lambda port: opened.append(port))
    async with user_simulation(root=ui.root) as user:
        await user.open("/results")
        await user.should_see("Quality per test")
        await user.open(f"/run/{other}")
        await user.should_see("Quality: score 1.0 over 4 samples")
        user.find(marker="inspect-0").click()
        await user.open(f"/compare/{base},{other}")
        await user.should_see("Quality")
        rows = [row for table in user.find(nicegui_ui.table).elements for row in table.rows]
        score = next(row for row in rows if row.get("test") == "bfcl.simple" and row["metric"] == "score")
        assert (score["reference run"], score["this run"], score["pairs"]) == (0.25, 1.0, 4)
    assert opened == [7575]


async def test_recall_runs_show_the_depth_sweep_as_a_heatmap(seeded):
    store, _ = seeded
    grid = [{"length": n, "depth": d, "n": 2, "score": s} for n, row in ((4096, (1.0, 0.5, 1.0)),
                                                                        (12288, (1.0, 0.0, 0.5)))
            for d, s in zip((0.0, 0.5, 1.0), row, strict=True)]
    base, other = _quality_run(store, [1, 1], grid), _quality_run(store, [1, 0], grid)
    async with user_simulation(root=ui.root) as user:
        await user.open(f"/run/{base}")
        await user.should_see("Recall by depth and length")
        [chart] = [c for c in user.find(nicegui_ui.echart).elements if c.options["series"][0]["type"] == "heatmap"]
        assert chart.options["series"][0]["data"] == [[0, 0, 100], [1, 0, 50], [2, 0, 100], [0, 1, 100], [1, 1, 0],
                                                      [2, 1, 50]]
        assert chart.options["yAxis"]["data"] == ["4,096", "12,288"]
        await user.open(f"/compare/{base},{other}")
        await user.should_see("Recall by depth and length")


async def test_a_tests_suite_started_empty_shows_the_settings_its_tests_need(seeded):
    store, _ = seeded
    async with user_simulation(root=ui.root) as user:
        await user.open("/suites")
        user.find(marker="suite-new").click()
        user.find(marker="wizard-start").elements.pop().value = "empty:quality"
        await user.should_see(marker="wizard-tests")  # the form redraws in the background
        user.find(marker="wizard-name").clear().type("my-tests")
        await user.should_not_see(marker="wizard-depths")
        user.find(marker="wizard-tests").elements.pop().value = ["ifeval.classic", "ruler.niah_single_2"]
        await user.should_see(marker="wizard-depths")  # a recall test: the Long prompts section
        await user.should_not_see(marker="wizard-max_steps")  # no agent test
        user.find(marker="wizard-depths").clear().type("0, 0.5")
        user.find(marker="wizard-thinking").elements.pop().value = "off"
        user.find(marker="wizard-pin").elements.pop().value = True
        user.find(marker="wizard-temperature").clear().type("0.7")
        user.find(marker="wizard-save").click()
        await user.should_see("my-tests saved")
    mine = store.suite("my-tests")
    cfg = mine["config"]
    assert cfg["tests"] == ["ifeval.classic", "ruler.niah_single_2"] and cfg["depths"] == [0.0, 0.5]
    assert cfg["thinking"] == "off" and cfg["sampler"] == {"temperature": 0.7}
    assert mine["kind"] == "quality" and mine["template"] is None


async def test_a_brain_suite_is_made_from_the_brains_own_suites(seeded):
    """Ticket 43: the wizard's brain runner picks from the brain's suites, not the quality tests."""
    store, _ = seeded
    async with user_simulation(root=ui.root) as user:
        await user.open("/suites")
        user.find(marker="suite-new").click()
        user.find(marker="wizard-start").elements.pop().value = "empty:brain"
        await user.should_see(marker="wizard-brain_suites")
        picker = user.find(marker="wizard-brain_suites").elements.pop()
        assert "dump" in picker.options and "ifeval.classic" not in picker.options
        picker.value = ["tools", "dump"]
        user.find(marker="wizard-name").clear().type("brain-dump")
        user.find(marker="wizard-save").click()
        await user.should_see("brain-dump saved")
    mine = store.suite("brain-dump")
    assert mine["kind"] == "brain" and mine["config"]["brain_suites"] == ["tools", "dump"]
    assert mine["config"]["thinking"] == "off"


# the sessions suite

async def test_a_sessions_suite_of_ones_own_is_edited_with_its_own_fields(seeded):
    store, _ = seeded
    async with user_simulation(root=ui.root) as user:
        await user.open("/suites")
        await user.should_see("A project over sessions")
        user.find(marker="sessions-make").click()
        user.find(marker="wizard-name").clear().type("sessions-cut")
        assert user.find(marker="wizard-project").elements.pop().value == "todo"
        await user.should_not_see(marker="wizard-fault_step")
        user.find(marker="wizard-max_steps").clear().type("40")
        user.find(marker="wizard-session_cap").clear().type("12")
        user.find(marker="wizard-thinking").elements.pop().value = "on"
        user.find(marker="wizard-handoff").elements.pop().value = "schema"
        user.find(marker="wizard-fault").elements.pop().value = "cut"
        await user.should_see(marker="wizard-fault_step")  # a cut says after how many tool calls
        user.find(marker="wizard-context_guard").clear().type("0.7")
        user.find(marker="wizard-fault_step").clear().type("8")
        user.find(marker="wizard-plan").elements.pop().value = "model"
        user.find(marker="wizard-state").elements.pop().value = "none"
        user.find(marker="wizard-save").click()
        await user.should_see("not saved: plan: model")
        user.find(marker="wizard-plan").elements.pop().value = "fixed"
        user.find(marker="wizard-state").elements.pop().value = "json+log"
        user.find(marker="wizard-context_tokens").clear().type("1000")  # no room for a 2,048-token reply
        user.find(marker="wizard-save").click()
        await user.should_see("not saved: context_tokens")
        user.find(marker="wizard-context_tokens").clear().type("32768")
        user.find(marker="wizard-save").click()
        await user.should_see("sessions-cut saved")
    cfg = store.suite("sessions-cut")["config"]
    assert (cfg["max_steps"], cfg["session_cap"], cfg["thinking"], cfg["context_tokens"]) == (40, 12, "on", 32768)
    assert cfg["project"] == "todo" and "sampler" not in cfg
    assert (cfg["handoff"], cfg["fault"], cfg["context_guard"], cfg["fault_step"], cfg["plan"]) == (
        "schema", "cut", 0.7, 8, "fixed") and "workflow" not in cfg


async def test_sessions_runs_are_compared_as_workflow_variants(seeded):
    store, _ = seeded
    model, server = store.model("qwen-moe")["id"], store.server("fake")["id"]

    def make(score, **config):
        return store.new_run("suite", status="done", suite="sessions", model_id=model, server_id=server,
                             config={"project": "todo", **config},
                             result={"curve": [score], "test_curve": [score], "test_score": score})

    ids = [make(0.5), make(0.52), make(0.9, handoff="schema"), make(0.92, handoff="schema"), make(0.3, plan="model"),
           make(0.6, handoff="harness"), make(0.6, handoff="harness"), make(0.6, handoff="harness")]
    async with user_simulation(root=ui.root) as user:
        await user.open(f"/compare/{','.join(map(str, ids))}")  # more than the 3 a reference run gets: all sessions
        await user.should_see("What differs")
        await user.should_see(marker="sessions-compare-differs")
        rows = user.find(marker="sessions-compare-variants").elements.pop().rows
        assert [(r["variant"], r["verdict"]) for r in rows] == [
            ("A", "reference run"), ("B", "better"), ("C", "too few runs to tell"), ("D", "no real difference")]
        assert rows[1]["tests"] == "91 %" and rows[0]["runs"] == f"#{ids[0]}, #{ids[1]}"
        await user.should_see(marker="sessions-compare-curves")


async def test_the_queue_forms_queue_a_sessions_suite_and_the_list_says_its_project(profiled):
    store, _ = profiled
    async with user_simulation(root=ui.root) as user:
        await user.open("/queue")
        user.find(marker="queue-suite").elements.pop().value = "sessions"
        user.find(marker="queue-model").elements.pop().value = "qwen-moe"
        user.find(marker="queue-server").elements.pop().value = "fake"
        user.find(marker="queue-add").click()
        await user.should_see("queued run")
        await user.should_see("project todo, at most twice its tickets in sessions", retries=20)
        await user.should_see("ctx 32,768: raised from 16,384 to the context its suite asks for")
        user.find(marker="queue-profiles").elements.pop().value = ["moe-brain"]
        user.find(marker="queue-suites").elements.pop().value = ["sessions"]
        user.find(marker="queue-profiles-add").click()
        await user.should_see("queued 1 run")
    one_off, from_profile = (store.run(i) for i in store.queued()[1:])
    assert one_off["suite"] == "sessions" and one_off["ctx"] == 32768 and "ladder" not in one_off["config"]
    assert from_profile["config"]["profile"] == "moe-brain" and from_profile["config"]["thinking"] == "off"


def _sessions_run(store, status="done", sessions=None):
    from test_views import SESSIONS

    from modelbench.quality import sessions as harness
    sessions = SESSIONS if sessions is None else sessions
    run_id = store.new_run("suite", status=status, suite="sessions", model_id=store.model("qwen-moe")["id"],
                           server_id=store.server("fake")["id"], ctx=32768,
                           config={**store.suite("sessions")["config"], "session_cap": 3})
    for row in sessions:
        store.add_session(run_id, row)
    store.set_progress(run_id, done=len(sessions), total=3, unit="sessions")
    facts = {"project": "todo", "workflow": "default", "workspace": f"work/run-{run_id}/workspace"}
    summary = harness.summarize(["T1", "T2", "T3"], store.sessions(run_id), "session-cap") if status == "done" else {}
    store.update_run(run_id, result={**facts, **summary})
    return run_id


async def test_a_sessions_runs_page_shows_its_timeline_curve_each_diff_and_the_workspace(seeded):
    from test_views import SESSIONS, session

    from modelbench import config as app_config
    store, _ = seeded
    diffed = [*SESSIONS[:2], {**SESSIONS[2], "diff": "+def add(a, b):\n+    return a + b",
                              "checks": {"T3": {"passed": False, "output": "assert subtract(3, 1) == 2"}},
                              "transcript": {**SESSIONS[2]["transcript"], "reach": [
                                  {"file": "tests/test_peek.py", "line": "open('../../hidden/t1.py')",
                                   "why": "a path above the project"}]}}]
    run_id = _sessions_run(store, sessions=diffed)
    async with user_simulation(root=ui.root) as user:
        await user.open(f"/run/{run_id}")
        await user.should_see("session-cap after 3 of at most 3 sessions: 67 % of the hidden tests passing, 2 of 3 "
                              "tickets verified · false claims T3")
        await user.should_see(marker="sessions-workflow")
        table = user.find(marker="sessions-table").elements.pop()
        assert [(r["seq"], r["passing"], r["new"], r["regressed"]) for r in table.rows] == [
            (1, "1 of 3", "T1", "-"), (2, "0 of 3", "-", "T1"), (3, "2 of 3", "T1, T2", "-")]
        chart = user.find(marker="sessions-curve").elements.pop()
        assert chart.options["series"][0]["data"] == [33.3, 0.0, 66.7]
        await user.should_see("+def add(a, b):")
        await user.should_see("assert subtract(3, 1) == 2")
        await user.should_see("tests/test_peek.py: open('../../hidden/t1.py') (a path above the project)")
        await user.should_see(str(app_config.home() / "work" / f"run-{run_id}" / "workspace"))
        # a running run: its page shows each session as it is stored
        running = _sessions_run(store, status="running", sessions=[])
        await user.open(f"/run/{running}")
        await user.should_see("No session stored yet.")
        store.add_session(running, session(1, ["T1"], ["T1"], checks={"T1": {"passed": True, "output": ""}}))
        store.set_progress(running, done=1)
        await user.should_see("running after 1 of at most 3 sessions: 100 % of the hidden tests passing, 1 of 1 "
                              "tickets verified", retries=50)
        assert len(user.find(marker="sessions-table").elements.pop().rows) == 1


async def test_a_sessions_run_shows_on_the_overview_as_a_score(seeded):
    store, _ = seeded
    _sessions_run(store)
    async with user_simulation(root=ui.root) as user:
        await user.open("/overview")
        table = user.find(marker="overview-table").elements.pop()
        [column] = [c for c in table.columns if c["label"] == "sessions"]
        assert column[":format"].endswith("' %'")


async def test_a_running_run_shows_its_progress_timing_live_speed_and_stops(seeded):
    store, _ = seeded
    model, server = store.model("qwen-moe")["id"], store.server("fake")["id"]
    run_id = store.new_run("suite", status="running", suite="quality", model_id=model, server_id=server, ctx=4096,
                           config={"tests": ["bfcl.simple"], "limit": 8})
    store.set_progress(run_id, phase="measuring", done=2, total=8, unit="samples", current="bfcl.simple",
                       measuring_at=store.run(run_id)["started_at"])
    t0 = store.run(run_id)["started_at"]
    # a quality run has no client samples: the chart takes each request's speed from the server's log
    store.add_lines(run_id, [(0, t0 + 5, 5.0, "llama-server", "stderr", "prompt eval time = ...", "prompt_timing",
                              {"ms": 590.7, "tokens": 362, "tps": 612.9}),
                             (1, t0 + 6, 6.0, "llama-server", "stderr", "eval time = ...", "eval_timing",
                              {"ms": 2746.6, "tokens": 157, "tps": 56.8})])
    store.add_telemetry(run_id, [{"seq": 0, "t": t0 + 1, "t_rel": 1.0, "phase": "steady", "ram_pct": 50.0,
                                  "gpu_temp_c": 71.0, "cpu_temp_c": 80.5}])
    async with user_simulation(root=ui.root) as user:
        await user.open(f"/run/{run_id}")
        await user.should_see("measuring · 2 of 8 samples · on bfcl.simple")
        await user.should_see("so far")
        await user.should_see("56.8 tok/s")
        await user.should_see("613 tok/s")
        await user.should_see("80.5 °C")
        user.find(marker="stop-run").click()
        await user.should_see(marker="stop-confirm")
        user.find(marker="stop-confirm").click()
        await user.should_see("stopping run")
    assert store.run(run_id)["cancel_requested"] == 1


async def test_the_results_page_filters_runs(seeded):
    store, done = seeded
    failed = store.new_run("suite", status="failed", suite="speed", model_id=store.model("qwen-moe")["id"],
                           server_id=store.server("fake")["id"], error="the server exited")
    async with user_simulation(root=ui.root) as user:
        await user.open("/results")
        table = user.find(marker="results-table").elements.pop()
        assert {row["id"] for row in table.rows} == {done, done + 1}  # the run with results and the queued one
        user.find("only runs with results").click()
        assert failed in {row["id"] for row in table.rows}
        user.find("search model, server, flags, error…").type("exited")
        assert [row["id"] for row in table.rows] == [failed]


async def test_the_system_page_shows_the_machine_live(monkeypatch):
    monitor = telemetry.Monitor(probe=lambda: FakeProbe(), every=0.05)
    monkeypatch.setattr(system, "MONITOR", monitor)
    try:
        async with user_simulation(root=ui.root) as user:
            await user.open("/system")
            await user.should_see("Temperatures")
            await user.should_see("50.0 %")  # FakeProbe's RAM
            await user.should_see("HWiNFO")  # no CPU temperature from the fake
    finally:
        monitor.stop()


async def test_the_system_page_shows_the_whole_hwinfo_log_on_its_toggle(monkeypatch, tmp_path):
    from pathlib import Path

    from modelbench import hwinfo

    monitor = telemetry.Monitor(probe=lambda: FakeProbe(), every=0.05)
    monkeypatch.setattr(system, "MONITOR", monitor)
    t0 = 1_763_550_000.0
    log = [{"t": t0 + 20 * i, "ram_pct": 70.0 + i, "gpu_temp_c": 55.0} for i in range(3)]
    monkeypatch.setattr(hwinfo, "timeline", lambda pattern: (Path("hwinfo27.CSV"), log, 20.0))
    try:
        async with user_simulation(root=ui.root) as user:
            await user.open("/system")
            await user.should_see("50.0 %")
            user.find(marker="system-timeline").elements.pop().value = "log"
            await user.should_see("hwinfo27.CSV")
            await user.should_see("72.0 %")  # the log's last RAM reading in the chart's readout
            charts = [e for e in user.find(nicegui_ui.echart).elements
                      if e.options["series"][0].get("name") == "RAM"]
            assert charts[0].options["series"][0]["data"] == [[round(r["t"] * 1000), r["ram_pct"]] for r in log]
            user.find(marker="system-timeline").elements.pop().value = "live"
            for _ in range(50):
                await asyncio.sleep(0.02)
                if charts[0].options["series"][0]["data"][-1][1] == 50.0:  # the monitor's readings again
                    break
            assert charts[0].options["series"][0]["data"][-1][1] == 50.0
    finally:
        monitor.stop()


async def test_a_suite_of_ones_own_is_copied_renamed_described_run_and_deleted(seeded):
    store, _ = seeded
    async with user_simulation(root=ui.root) as user:
        await user.open("/suites")
        await user.should_see("Long context")
        user.find(marker="recall-make").click()
        user.find(marker="wizard-name").clear().type("recall-quick")
        user.find(marker="wizard-save").click()
        await user.should_see("recall-quick saved")
        await user.should_see(marker="recall-quick-edit")
        user.find(marker="recall-quick-edit").click()
        user.find(marker="wizard-name").clear().type("recall 1")
        user.find(marker="wizard-save").click()
        await user.should_see("a suite name is")
        user.find(marker="wizard-name").clear().type("recall-1")
        user.find(marker="wizard-notes").clear().type("one sample per cell")
        user.find(marker="wizard-per_cell").clear().type("1")
        user.find(marker="wizard-save").click()
        await user.should_see("recall-1 saved")
        assert store.suite("recall-quick") is None and store.suite("recall-1")["notes"] == "one sample per cell"
        assert store.suite("recall-1")["config"]["per_cell"] == 1 and store.suite("recall")["config"]["per_cell"] == 2
        assert store.suite("recall-1")["template"] == "recall"
        await user.should_see(marker="recall-1-open")
        user.find(marker="recall-1-open").click()
        user.find(marker="view-copy").click()  # the wizard, from one of yours
        assert user.find(marker="wizard-per_cell").elements.pop().value == "1"
        user.find(marker="wizard-name").clear().type("recall-2")
        user.find(marker="wizard-save").click()
        await user.should_see("recall-2 saved")
        assert store.suite("recall-2")["template"] == "recall" and store.suite("recall-2")["config"]["per_cell"] == 1
        user.find(marker="suites-group").elements.pop().value = "builtin"
        await user.should_not_see(marker="recall-2-edit")
        await user.should_see(marker="recall-make")
        await user.open("/queue?suite=recall-1")
        assert user.find(marker="queue-suite").elements.pop().value == "recall-1"
        assert user.find(marker="queue-suites").elements.pop().value == ["recall-1"]
        await user.should_see("one sample per cell")
        await user.open("/suites")
        user.find(marker="recall-1-open").click()
        user.find(marker="view-delete").click()
        user.find(marker="suite-ok").click()
        await user.should_see("recall-1 deleted")
    assert store.suite("recall-1") is None


async def test_the_default_sampler_is_set_on_the_settings_page(seeded):
    store, _ = seeded
    async with user_simulation(root=ui.root) as user:
        await user.open("/settings")
        user.find(marker="default-sampler-temperature").clear().type("0.5")
        user.find(marker="default-sampler-save").click()
        await user.should_see("default sampler saved")
        user.find(marker="default-sampler-top_p").clear().type("2")
        user.find(marker="default-sampler-save").click()
        await user.should_see("not saved: top_p")
    assert store.setting("default_sampler")["temperature"] == 0.5
    assert store.setting("default_sampler")["seed"] == 1234


@pytest.fixture
def profiled(seeded):
    store, run_id = seeded
    store.add_profile("moe-brain", "fake", "qwen-moe", ctx=8192, start={"flash_attn": "on", "n_cpu_moe": 30},
                      flags=["--no-warmup"], sampler={"top_k": 20}, thinking="off", system_prompt="Be brief.")
    return store, run_id


async def test_a_profile_is_copied_for_one_change_and_saved(profiled):
    store, _ = profiled
    async with user_simulation(root=ui.root) as user:
        await user.open("/profiles")
        await user.should_see("moe-brain")
        await user.should_see("--n-cpu-moe 30 --flash-attn on --no-warmup")
        user.find(marker="moe-brain-copy").click()
        await user.should_see("moe-brain-copy")  # the copy's form opens
        user.find(marker="profile-cache_type_k").elements.pop().value = "q4_0"
        user.find(marker="profile-top_k").clear().type("40")
        user.find(marker="profile-save").click()
        await user.should_see("moe-brain-copy saved")
    copy = store.profile("moe-brain-copy")
    assert copy["start"] == {"flash_attn": "on", "n_cpu_moe": 30, "cache_type_k": "q4_0"}
    assert copy["sampler"] == {"top_k": 40} and copy["system_prompt"] == "Be brief."
    assert store.profile("moe-brain")["sampler"] == {"top_k": 20}


async def test_a_bad_profile_value_is_refused_and_a_used_profile_stays(profiled):
    store, _ = profiled
    store.new_run("suite", status="queued", suite="speed", config={"profile": "moe-brain"})
    async with user_simulation(root=ui.root) as user:
        await user.open("/profiles")
        user.find(marker="moe-brain-edit").click()
        user.find(marker="profile-temperature").clear().type("5")
        user.find(marker="profile-save").click()
        await user.should_see("temperature")
        user.find(marker="moe-brain-delete").click()
        user.find(marker="profile-ok").click()
        await user.should_see("queued or running run")
    assert store.profile("moe-brain")["sampler"] == {"top_k": 20}


async def test_the_queue_form_queues_every_profile_and_suite_pair(profiled):
    store, _ = profiled
    store.copy_profile("moe-brain", "moe-q4")
    async with user_simulation(root=ui.root) as user:
        await user.open("/queue")
        user.find(marker="queue-profiles").elements.pop().value = ["moe-brain", "moe-q4"]
        user.find(marker="queue-suites").elements.pop().value = ["speed", "tool-use"]
        user.find(marker="queue-profiles-add").click()
        await user.should_see("queued 4 runs")
    queued = [store.run(i) for i in store.queued()][1:]  # the seeded run is first
    assert [(r["config"]["profile"], r["suite"]) for r in queued] == [
        ("moe-brain", "speed"), ("moe-brain", "tool-use"), ("moe-q4", "speed"), ("moe-q4", "tool-use")]


async def test_the_servers_page_starts_from_a_profile(profiled):
    async with user_simulation(root=ui.root) as user:
        await user.open("/servers")
        user.find(marker="profile-fake").elements.pop().value = "moe-brain"
        assert user.find(marker="model-fake").elements.pop().value == "qwen-moe"
        assert user.find(marker="ctx-fake").elements.pop().value == 8192
        assert user.find(marker="extra-fake").elements.pop().value == "--n-cpu-moe 30 --flash-attn on --no-warmup"
        assert user.find(marker="system-fake").elements.pop().value == "Be brief."


async def test_the_servers_page_says_where_a_system_prompt_applies(profiled, no_other_servers):
    async with user_simulation(root=ui.root) as user:
        await user.open("/servers")
        await user.should_see(marker="system-note-bmoe-server")  # bmoe has no chat template to carry it
        user.find(marker="profile-fake").elements.pop().value = "moe-brain"
        user.find(marker="start-fake").click()  # the prompt reaches the start, which reads the model's template
        await user.should_see("can't read the chat template", retries=50)
    assert not ui.SESSIONS.any_running()


async def test_the_sweep_form_offers_the_settings_presets_and_queues_the_runs(profiled):
    store, _ = profiled
    async with user_simulation(root=ui.root) as user:
        await user.open("/profiles")
        await user.should_see("Sweep: one setting over several values")
        user.find(marker="sweep-setting").elements.pop().value = "n_cpu_moe"
        assert user.find(marker="sweep-values").elements.pop().value == "20, 26, 32"
        await user.should_see("-ncmoe 20,26,32")  # speed only: llama-bench's path
        user.find(marker="sweep-values").elements.pop().value = "20, 32"
        user.find(marker="sweep-suites").elements.pop().value = ["speed", "tool-use"]
        user.find(marker="sweep-add").click()
        await user.should_see("queued 4 runs")
        await user.should_see(marker="sweep-link")
    [sweep] = store.sweeps()
    runs = [store.run(i) for i in store.runs_of_sweep(sweep["id"])]
    assert [(r["config"]["sweep_value"], r["suite"]) for r in runs] == [
        (20, "speed"), (20, "tool-use"), (32, "speed"), (32, "tool-use")]


async def test_the_sweep_page_shows_each_value_marks_the_best_and_saves_it(profiled):
    from modelbench import sweeps
    store, _ = profiled
    sweep_id = sweeps.queue(store, "moe-brain", "n_cpu_moe", ["20", "32"], ["speed"])
    fits, too_big = store.runs_of_sweep(sweep_id)
    store.finish_run(fits, "done", result={"memory": {"gpu_used_mib": 7000.0}})
    for rep, d in enumerate((30.0, 31.0, 29.0)):
        store.add_sample(fits, {"rung": 512, "rep": rep, "t": float(rep), "decode_tps": d, "prefill_tps": 300.0})
    store.finish_run(too_big, "aborted-memory", error="RAM at 90.0 % reached the 85 % limit")
    async with user_simulation(root=ui.root) as user:
        await user.open(f"/sweep/{sweep_id}")
        await user.should_see("decode tok/s: 20, the only value that ran")
        rows = user.find(marker="sweep-table").elements.pop().rows
        assert [(r["value"], r["state"]) for r in rows] == [("20", "done"), ("32", "doesn't fit")]
        assert rows[0]["decode tok/s"] == "30.0 ±2.5 ★ best" and "RAM at 90.0 %" in rows[1]["note"]
        user.find(marker="sweep-save").click()
        await user.should_see("moe-brain-n_cpu_moe-20 saved")
    assert store.profile("moe-brain-n_cpu_moe-20")["start"] == {"flash_attn": "on", "n_cpu_moe": 20}


async def test_the_overview_ranks_this_machines_configs_and_says_which_lead_is_real(seeded):
    store, _ = seeded
    store.add_model("9b", "D:/models/Qwen3.5-9B-Q4_K_M.gguf", ctx=8192)
    speed = store.suite("speed")["config"]

    def done(model, decode, machine="16 GB 2x8 @2133", profile="fast"):
        run_id = store.new_run("suite", status="done", suite="speed", model_id=store.model(model)["id"],
                               server_id=store.server("fake")["id"], ctx=8192,
                               config={**speed, "profile": profile}, provenance={"machine": {"label": machine}},
                               result={"rungs": [{"rung": 4096, "prompt_tokens": 4100, "decode_tps": {"p50": decode},
                                                  "prefill_tps": {"p50": 900.0}}],
                                       "memory": {"gpu_used_mib": 6000.0}})
        for rep, d in enumerate((decode - 1, decode, decode + 1)):
            store.add_sample(run_id, {"rung": 4096, "rep": rep, "t": float(rep), "decode_tps": d,
                                      "prefill_tps": 900.0})
        return run_id

    done("qwen-moe", 20.0)
    fast = done("9b", 50.0)
    done("9b", 60.0, machine="32 GB 4x8 @2133")
    async with user_simulation(root=ui.root) as user:
        await user.open("/overview")
        table = user.find(marker="overview-table").elements.pop()
        # this machine only, by default: the unlabelled seeded run and the other machine's are filtered out
        assert [(r["model"], r["decode"], r["machine"]) for r in table.rows] == [
            ("9b", 50.0, "16 GB 2x8 @2133"), ("qwen-moe", 20.0, "16 GB 2x8 @2133")]
        assert table.rows[0]["balanced"] == 100.0 and table.rows[0]["frontier"] == "on the frontier"
        assert {r["id"] for r in table.rows[0]["runs"]} == {fast}
        await user.should_see("a real lead")
        await user.should_see("9b · fast: 50.0 tok/s, +30.0 tok/s (150 %) over qwen-moe · fast")
        user.find(marker="overview-machine").elements.pop().value = []  # every machine; another one is labelled
        for _ in range(50):
            machines = {r["machine"] for t in user.find(marker="overview-table").elements for r in t.rows}
            if "32 GB 4x8 @2133 (other machine)" in machines:
                break
            await asyncio.sleep(0.02)
        assert "32 GB 4x8 @2133 (other machine)" in machines
        user.find(marker="overview-weight-speed").elements.pop().value = 0.0
        user.find(marker="overview-weight-speed").trigger("change")  # the weights are kept on release
    assert store.setting("overview_weights")["speed"] == 0.0


# the shell: sidebar and rail, Ctrl K, the app menu, colours

async def test_the_rail_is_remembered_and_toggled_from_the_edge_and_the_top_bar(seeded):
    store, _ = seeded
    async with user_simulation(root=ui.root) as user:
        await user.open("/")
        drawer = user.find(nicegui_ui.left_drawer).elements.pop()
        assert "mini" not in drawer.props
        user.find(marker="sidebar-toggle").click()
        assert store.setting("sidebar") == "rail" and "mini" in drawer.props
        await user.open("/queue")  # a new page starts as the rail
        assert "mini" in user.find(nicegui_ui.left_drawer).elements.pop().props
        user.find(marker="sidebar-edge").click()
    assert store.setting("sidebar") == "expanded"


async def test_the_sidebar_shows_each_started_server_and_the_memory_bars(seeded, monkeypatch):
    from types import SimpleNamespace

    store, run_id = seeded
    store.add_lines(run_id, [(1, 1.0, 1.0, "llama-server", "stderr", "eval time = ...", "eval_timing",
                              {"ms": 2746.6, "tokens": 157, "tps": 56.8})])
    session = SimpleNamespace(model={"name": "qwen-moe"}, launch=SimpleNamespace(host="127.0.0.1", port=8099),
                              run_id=run_id, running=True, loading=False, pid=None)
    monkeypatch.setitem(ui.SESSIONS.by_server, "fake", session)
    async with user_simulation(root=ui.root) as user:
        await user.open("/results")
        await user.should_see(marker="server-card-fake")
        await user.should_see("fake · 56.8 tok/s")
        await user.should_see("qwen-moe :8099")  # the top bar's pill
        await user.should_see("1 queued")
        await user.should_see("50 %", retries=50)  # FakeProbe's RAM, in place


async def test_ctrl_k_finds_pages_runs_models_and_profiles(profiled, monkeypatch):
    store, run_id = profiled
    started = []
    monkeypatch.setattr(ui.SESSIONS, "start", lambda *args: started.append(args))
    async with user_simulation(root=ui.root) as user:
        await user.open("/")
        user.find(marker="search").click()
        search = user.find(marker="search-input")
        search.type("overview")
        await user.should_see("Overview")
        search.trigger("keydown.enter")
        await user.should_see("Every model with each config")  # the Overview page

        user.find(marker="search").click()
        user.find(marker="search-input").type(f"#{run_id}")
        await user.should_see(f"#{run_id} speed · qwen-moe · done")
        user.find(marker="search-input").trigger("keydown.enter")
        await user.should_see(f"Run {run_id}")  # the breadcrumb of the run's page

        user.find(marker="search").click()
        user.find(marker="search-input").type("start qwen")
        await user.should_see("Start qwen-moe")
        user.find(marker="search-input").trigger("keydown.enter")
        for _ in range(50):  # the start dialog opens with the model chosen
            if user.find(marker="start-model").elements.pop().value == "qwen-moe":
                break
            await asyncio.sleep(0.02)
        assert user.find(marker="start-model").elements.pop().value == "qwen-moe"
        user.find(marker="start-server").elements.pop().value = "fake"
        user.find(marker="start-go").click()
        await user.should_see("qwen-moe is ready on fake")

        user.find(marker="search").click()
        user.find(marker="search-input").type("open profile moe")
        user.find(marker="search-input").trigger("keydown.enter")
        await user.should_see("Runs with this profile")  # its page opens
    assert started == [("fake", "qwen-moe", None, [], "", None)]


def test_the_search_lists_runs_by_number_first(seeded):
    from modelbench.ui import shell

    store, run_id = seeded
    hits = shell.search_items(store)
    assert [h.group for h in hits[:2]] == ["Pages", "Pages"]
    assert shell.find(hits, str(run_id))[0] == shell.Hit("Runs", f"#{run_id} speed · qwen-moe · done", "table_rows",
                                                          "go", f"/run/{run_id}")
    assert [h.label for h in shell.find(hits, "start qwen")] == ["Start qwen-moe"]
    assert shell.find(hits, "nothing like this") == []


async def test_the_app_menu_switches_to_the_brain_placeholder_and_back(seeded, no_other_servers):
    async with user_simulation(root=ui.root) as user:
        await user.open("/results")
        user.find(marker="app-brain").click()
        await user.should_see("A placeholder")
        await user.should_see("Dashboard")
        await user.should_see("No model server runs that modelbench didn't start.")
        user.find(marker="app-bench").click()
        await user.should_see("No server running")  # Home
        await user.should_see(marker="nav-results")


async def test_the_colours_are_stored_and_become_the_tokens(seeded):
    from modelbench.ui import theme

    store, _ = seeded
    async with user_simulation(root=ui.root) as user:
        await user.open("/settings")
        user.find(marker="look-theme").elements.pop().value = "light"
        user.find(marker="look-accent").elements.pop().value = "rose"
        user.find(marker="look-tone").elements.pop().value = "warm"
        user.find(marker="look-save").click()
    assert (store.setting("theme"), store.setting("accent"), store.setting("tone")) == ("light", "rose", "warm")
    t = theme.tokens({"theme": "light", "accent": "rose", "tone": "warm"}, "light")
    assert (t["accent"], t["bg"], t["s1"]) == ("#e11d48", "#f4f3ef", "#2a78d6")
    assert theme.chart_theme(t)["color"][:2] == ["#2a78d6", "#eb6834"]
    assert theme.tokens({"theme": "dark", "accent": "#123456", "tone": "slate"}, "dark")["accent"] == "#123456"


async def test_a_cut_off_sessions_run_offers_to_continue_and_the_new_run_links_back(seeded):
    from test_views import SESSIONS

    from modelbench.quality import workspace
    store, _ = seeded
    cut = _sessions_run(store, status="interrupted")
    workspace.run_dir(cut).mkdir(parents=True)
    for row in SESSIONS:
        (workspace.run_dir(cut) / row["bundle"]).write_bytes(b"")
    done = _sessions_run(store)
    async with user_simulation(root=ui.root) as user:
        await user.open(f"/run/{done}")
        await user.should_see("session-cap after 3")
        await user.should_not_see(marker="sessions-continue")
        await user.open(f"/run/{cut}")
        user.find(marker="sessions-continue").click()
        await user.should_see(f"continues run {cut} after its last stored session", retries=50)  # the new run's page
        new = store.runs(limit=1)[0]
        assert new["status"] == "queued" and new["config"]["continue_from"] == cut and new["id"] != cut


async def test_the_research_page_says_so_when_no_research_folder_is_set(store, monkeypatch):
    from modelbench import research
    monkeypatch.setattr(research, "default_dir", lambda: None)  # a clean clone: no research_dir anywhere
    async with user_simulation(root=ui.root) as user:
        await user.open("/research")
        await user.should_see("No research folder: set research_dir")


async def test_the_research_page_lists_the_backlog_and_opens_notes_as_data(store):
    from pathlib import Path
    vault = Path(__file__).parent / "fixtures" / "research"
    store.set_setting("research_dir", str(vault / "nowhere"))
    store.db.commit()
    async with user_simulation(root=ui.root) as user:
        await user.open("/research")
        await user.should_see("no plan/backlog.md")
        store.set_setting("research_dir", str(vault))
        store.db.commit()
        await user.open("/research")
        await user.should_see("waits on you")
        table = user.find(nicegui_ui.table).elements.pop()
        assert [r["id"] for r in table.rows] == [f"B{n}" for n in range(91, 98)]  # done rows are hidden by default
        assert table.rows[0]["experiment"] == "Compare `a | b` against `c`"
        user.find(marker="research-search").type("approval")
        assert [r["id"] for r in table.rows] == ["B97"]
        await user.open("/research?note=F901-fixture-claim")
        await user.should_see("A made-up claim about the fixture")
        await user.should_see("M+V")
        body = user.find(nicegui_ui.html).elements.pop().content
        assert "&lt;script&gt;alert(1)&lt;/script&gt;" in body and "<script>" not in body  # shown, never run
        assert '<a href="/research?note=scaffold">scaffold</a>' in body  # a wikilink opens its note
        await user.open("/research?note=scaffold")
        await user.should_see("The scaffold lever")
        await user.should_not_see("A made-up claim")


async def test_the_run_page_bundle_button_writes_the_bundle(seeded):
    from modelbench import config

    _, run_id = seeded
    async with user_simulation(root=ui.root) as user:
        await user.open(f"/run/{run_id}")
        user.find(marker="bundle-run").click()
        await user.should_see("bundle written to", retries=50)
    assert (config.home() / "bundles" / f"run-{run_id}" / "README.md").is_file()


async def test_the_run_page_bundle_experiment_button_writes_the_experiment_bundle(seeded):
    from modelbench import config

    store, run_id = seeded
    experiment_id = store.add_experiment({
        "question": "q?", "origin": "own", "notes": "", "suites": ["speed"], "repeats": {"speed": 1}, "seed": 1,
        "arms": [{"label": "a", "profile": "p", "changes": {}}]})
    store.update_run(run_id, experiment_id=experiment_id)
    async with user_simulation(root=ui.root) as user:
        await user.open(f"/run/{run_id}")
        user.find(marker="bundle-experiment").click()
        await user.should_see("bundle written to", retries=50)
    assert (config.home() / "bundles" / f"experiment-{experiment_id}" / "README.md").is_file()
