import json
from pathlib import Path

import pytest

from modelbench import config
from modelbench.store import Store, quant_of

BRAIN_MODELS = {"profiles": [
    {"name": "qwen3.5", "ctx": 24576, "file": "D:/models/x/Qwen3.5-9B-Q4_K_M.gguf"},
    {"name": "lfm", "ctx": 8192, "file": "D:/models/y/LFM3-Omni-2B-Q8_0.gguf"},
]}


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "modelbench.db") as s:
        yield s


# the experiments migration (benchmarking ticket 03), undone by a test that rewinds the schema past it
UNDO_EXPERIMENTS = ("ALTER TABLE runs DROP COLUMN arm_id; ALTER TABLE runs DROP COLUMN experiment_id; "
                    "DROP TABLE arms; DROP TABLE experiments;")


def test_reopening_keeps_data_and_schema(tmp_path):
    path = tmp_path / "modelbench.db"
    with Store(path) as s:
        s.add_model("m", "D:/m.gguf", ctx=4096)
    with Store(path) as s:
        assert s.model("m")["ctx"] == 4096
        assert s.db.execute("PRAGMA user_version").fetchone()[0] == len(s.MIGRATIONS)


def test_defaults_import_once(store):
    defaults = config.load_defaults()
    assert store.import_defaults(defaults) == (len(defaults["servers"]), len(defaults["settings"]),
                                               len(defaults["suites"]))
    assert store.suite("speed")["config"]["ladder"] == [512, 4096, 12288]
    server = store.server("llama-server")
    assert server["kind"] == "llamacpp" and server["port"] == 8090
    assert "--cache-ram" in server["flags"] and server["flags"][:2] == ["--load-mode", "none"]
    store.set_setting("ram_limit_pct", 80)
    assert store.import_defaults(defaults) == (0, 0, 0)  # the owner's changes stay
    assert store.setting("ram_limit_pct") == 80


def test_built_in_suites_follow_defaults_toml_at_every_start_and_cant_be_changed(store):
    defaults = config.load_defaults()
    store.import_defaults(defaults)
    speed = store.suite("speed")
    assert speed["builtin"] and speed["measures"] == "Speed" and "sampler" not in speed["config"]
    newer = {**defaults, "suites": {**defaults["suites"], "speed": {**defaults["suites"]["speed"], "repetitions": 5}}}
    store.import_defaults(newer)  # an app update changes a built-in: the next start takes it
    assert store.suite("speed")["config"]["repetitions"] == 5
    for change in (lambda: store.update_suite("speed", {"ladder": [512], "repetitions": 1, "output_tokens": 256}),
                   lambda: store.rename_suite("speed", "fast"), lambda: store.delete_suite("speed"),
                   lambda: store.set_suite_notes("speed", "mine now")):
        with pytest.raises(ValueError, match="built-in"):
            change()
    assert store.suite("speed")["config"]["repetitions"] == 5


def test_a_suite_of_ones_own_records_the_built_in_it_comes_from(store):
    store.import_defaults(config.load_defaults())
    mine = store.copy_suite("recall", "recall-quick")
    assert (mine["template"], mine["builtin"], mine["measures"]) == ("recall", 0, "")
    store.set_suite_measures("recall-quick", "Short recall")
    again = store.copy_suite("recall-quick", "recall-2")  # a copy of a copy comes from the same built-in
    assert (again["template"], again["measures"], again["config"]) == ("recall", "Short recall", mine["config"])
    assert store.make_suite("mixed", "quality", {"tests": ["ifeval.classic"]})["template"] is None  # started empty
    with pytest.raises(ValueError, match="already"):
        store.make_suite("speed", "speed", {"ladder": [512]})


def test_defaults_avoid_ports_in_use_elsewhere():
    defaults = config.load_defaults()
    ports = [s["port"] for s in defaults["servers"].values() if s.get("port")] + [defaults["settings"]["ui_port"]]
    assert not {8080, 8081, 8765, 9931} & set(ports)


def test_import_brain_models(store, tmp_path):
    source = tmp_path / "models.json"
    source.write_text(json.dumps(BRAIN_MODELS), encoding="utf-8")
    assert store.import_brain_models(source) == ["qwen3.5", "lfm"]
    assert store.model("qwen3.5")["quant"] == "Q4_K_M"
    assert store.import_brain_models(source) == []  # already there


@pytest.mark.parametrize("name,quant", [
    ("Qwen3.5-9B-Q4_K_M.gguf", "Q4_K_M"),
    ("LFM3-Omni-2B-Q8_0.gguf", "Q8_0"),
    ("gpt-oss-20b-MXFP4.gguf", "MXFP4"),
    ("Qwen3-30B-A3B-UD-IQ3_XXS.gguf", "IQ3_XXS"),
    ("model-f16.gguf", "F16"),
    ("Qwen3.6-35B-A3B.APEX-I-MiniPlus-V2.1-Abliterated.gguf", None),
])
def test_quant_from_file_name(name, quant):
    assert quant_of(name) == quant


def test_add_model_records_file_facts(store, tmp_path):
    gguf = tmp_path / "tiny-Q4_0.gguf"
    gguf.write_bytes(b"GGUF" + bytes(100))
    model = store.add_model("tiny", gguf)
    assert model["size_bytes"] == 104 and model["quant"] == "Q4_0" and model["sha256"] is None
    digest = store.hash_model("tiny")
    assert len(digest) == 64 and store.model("tiny")["sha256"] == digest
    gguf.write_bytes(b"GGUF" + bytes(200))  # the file changed: the stored hash no longer counts
    assert store.model_provenance(store.model("tiny"))["sha256"] is None


def test_runs_and_log_lines(store):
    run = store.new_run("check", family="llamacpp", command=["llama-server", "-m", "x"], ctx=4096)
    store.add_lines(run, [
        (0, 100.0, 0.0, "llama-server", "stderr", "load_tensors: CUDA0 model buffer size = 1.00 MiB", "buffer",
         {"device": "CUDA0", "what": "model", "mib": 1.0}),
        (1, 100.5, 0.5, "llama-server", "stdout", "plain line", None, None),
    ])
    store.finish_run(run, status="done", exit_code=0, backend="CUDA", backend_evidence=["x"], flags=[],
                     summary={"buffer": []})
    row = store.run(run)
    assert row["status"] == "done" and row["backend"] == "CUDA" and row["command"] == ["llama-server", "-m", "x"]
    lines = store.lines(run)
    assert [line["text"] for line in lines] == ["load_tensors: CUDA0 model buffer size = 1.00 MiB", "plain line"]
    assert lines[0]["fields"] == {"device": "CUDA0", "what": "model", "mib": 1.0} and lines[1]["fields"] is None
    assert [line["seq"] for line in store.lines(run, grep="plain")] == [1]
    assert [line["seq"] for line in store.lines(run, kind="buffer")] == [0]
    assert [line["seq"] for line in store.lines(run, after=0)] == [1]


def test_runs_left_running_are_marked_interrupted(tmp_path):
    path = tmp_path / "modelbench.db"
    with Store(path) as s:
        run = s.new_run("check", family="llamacpp")
    with Store(path) as s:
        assert s.mark_interrupted() == [run]
        assert s.run(run)["status"] == "interrupted"


def test_home_from_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("MODELBENCH_HOME", str(tmp_path / "h"))
    assert config.home() == Path(tmp_path / "h")


def test_migration_3_renames_the_early_samples_column(tmp_path):
    """The owner's database got a development build of migration 2 with samples.server."""
    with Store(tmp_path / "m.db") as s:
        s.db.execute("ALTER TABLE samples RENAME COLUMN server_timings TO server")
        s.db.execute("ALTER TABLE runs DROP COLUMN queue_pos")
        s.db.executescript("DROP TABLE scores; DROP TABLE predictions;")  # migration 5's
        s.db.execute("ALTER TABLE runs DROP COLUMN progress")  # migration 6's
        for column in ("cpu_pct", "cpu_temp_c", "cpu_power_w", "cpu_clock_mhz"):
            s.db.execute(f"ALTER TABLE telemetry DROP COLUMN {column}")
        s.db.execute("ALTER TABLE models DROP COLUMN served_as")  # migration 8's
        s.db.execute("DROP TABLE bench_rows")
        s.db.execute("DROP TABLE profiles")  # migration 10's
        s.db.execute("DROP TABLE sweeps")  # migration 11's
        s.db.execute("DROP TABLE chats")  # the UI redesign's chats
        s.db.execute("DROP TABLE sessions")  # agentic ticket 03's
        s.db.executescript(UNDO_EXPERIMENTS)  # the experiments migration, undone
        s.db.execute("ALTER TABLE runs RENAME COLUMN idle_reading TO baseline")  # the idle-reading migration, undone
        s.db.execute("PRAGMA user_version = 2")
    with Store(tmp_path / "m.db") as s:
        columns = [row[1] for row in s.db.execute("PRAGMA table_info(samples)")]
        assert "server_timings" in columns and "server" not in columns
        assert s.db.execute("PRAGMA user_version").fetchone()[0] == len(s.MIGRATIONS)


def test_the_idle_reading_column_keeps_its_values_and_telemetry_phase_becomes_idle(tmp_path):
    """The idle-reading migration renames runs.baseline (the idle reading) to idle_reading and telemetry phase
    baseline to idle, on a database as it was before it."""
    idle = {"ram_used_mib": 1000}
    with Store(tmp_path / "m.db") as s:
        run_id = s.new_run("suite", suite="speed")
        s.db.executescript(UNDO_EXPERIMENTS)  # the experiments migration, undone
        s.db.execute("ALTER TABLE runs RENAME COLUMN idle_reading TO baseline")
        s.db.execute("UPDATE runs SET baseline = ?, progress = ? WHERE id = ?",
                     (json.dumps(idle), json.dumps({"phase": "baseline"}), run_id))
        s.db.execute("INSERT INTO telemetry (run_id, seq, t, t_rel, phase) VALUES (?, 0, 1.0, 0.0, 'baseline')",
                     (run_id,))
        s.db.execute("INSERT INTO telemetry (run_id, seq, t, t_rel, phase) VALUES (?, 1, 2.0, 1.0, 'loading')",
                     (run_id,))
        s.db.execute("PRAGMA user_version = 17")  # before the idle-reading migration (18)
    with Store(tmp_path / "m.db") as s:
        run = s.run(run_id)
        assert run["idle_reading"] == idle and "baseline" not in run
        assert run["progress"]["phase"] == "idle"
        assert [r["phase"] for r in s.telemetry(run_id)] == ["idle", "loading"]
        assert s.db.execute("PRAGMA user_version").fetchone()[0] == len(s.MIGRATIONS)


def test_edit_and_remove_a_model(store, tmp_path):
    first, second = tmp_path / "A-Q4_K_M.gguf", tmp_path / "B-Q8_0.gguf"
    first.write_bytes(b"a" * 10)
    second.write_bytes(b"b" * 20)
    store.add_model("m", first, ctx=4096)
    store.hash_model("m")
    m = store.update_model("m", name="m2", path=second, ctx=8192, notes="moved")
    assert (m["name"], m["ctx"], m["notes"], m["quant"], m["size_bytes"]) == ("m2", 8192, "moved", "Q8_0", 20)
    assert m["sha256"] is None  # the hash was of the other file
    assert store.update_model("m2", ctx=None)["sha256"] is None and store.model("m2")["ctx"] is None
    store.delete_model("m2")
    assert store.model("m2") is None


def test_a_model_or_server_with_runs_is_not_removed(store):
    store.add_model("m", "D:/m.gguf")
    store.add_server("s", "llamacpp", "D:/llama-server.exe", port=8090)
    store.new_run("check", model_id=store.model("m")["id"], server_id=store.server("s")["id"])
    with pytest.raises(ValueError, match="1 run"):
        store.delete_model("m")
    with pytest.raises(ValueError, match="1 run"):
        store.delete_server("s")
    assert store.model("m") and store.server("s")


def test_edit_and_remove_a_server(store):
    store.add_server("s", "llamacpp", "D:/llama-server.exe", port=8090, flags=["-ngl", "99"])
    s = store.update_server("s", name="moe", port=8091, flags=["--n-cpu-moe", "30"], exe="C:/tools/llama.cpp/x.exe")
    assert (s["name"], s["port"], s["flags"], s["exe"], s["kind"]) == ("moe", 8091, ["--n-cpu-moe", "30"],
                                                                        "C:/tools/llama.cpp/x.exe", "llamacpp")
    store.delete_server("moe")
    assert store.servers() == []


def test_edit_a_suite(store):
    store.add_suite("speed", "speed", {"ladder": [512], "repetitions": 3, "output_tokens": 256})
    store.update_suite("speed", {"ladder": [512, 4096], "repetitions": 2, "output_tokens": 300})
    assert store.suite("speed")["config"]["ladder"] == [512, 4096]


def test_queue_order_and_moves(store):
    ids = [store.new_run("suite", status="queued") for _ in range(3)]
    assert store.queued() == ids and store.next_queued() == ids[0]
    store.move_queued(ids[2], -1)
    assert store.queued() == [ids[0], ids[2], ids[1]]
    store.move_queued(ids[0], -1)  # already first: stays
    store.move_queued(ids[0], +1)
    assert store.queued() == [ids[2], ids[0], ids[1]] and store.next_queued() == ids[2]
    late = store.new_run("suite", status="queued")
    assert store.queued()[-1] == late


def test_log_search_covers_parsed_fields_and_telemetry_tails(store):
    run_id = store.new_run("check")
    store.add_lines(run_id, [(0, 0.0, 0.0, "llama-server", "stderr", "load_tensors: CUDA0 model buffer size",
                              "buffer", {"device": "CUDA0", "mib": 4685.2}),
                             (1, 0.1, 0.1, "llama-server", "stderr", "srv  ready", None, None)])
    assert [line["seq"] for line in store.lines(run_id, grep="4685")] == [0]
    assert [line["seq"] for line in store.lines(run_id, grep="READY")] == [1]
    store.add_telemetry(run_id, [{"seq": i, "t": i, "t_rel": i, "phase": "steady", "ram_pct": 50} for i in range(3)])
    assert [r["seq"] for r in store.telemetry(run_id, after=0)] == [1, 2]


def test_quality_suites_and_predictions_with_scores_apart(store):
    store.add_suite("speed", "speed", {"ladder": [512]})
    store.add_suite("quality", "quality", {"tests": ["bfcl.simple"]})
    assert store.suite("speed")["config"] == {"ladder": [512]}  # kept through the suites rebuild
    run_id = store.new_run("suite", suite="quality")
    score = {"value": 1.0, "passed": True, "explanation": "ok", "metrics": {"loop": {"looped": False}}, "scorer": "v"}
    store.add_predictions(run_id, [{"test": "bfcl.simple", "sample_id": "simple_python_0", "epoch": 1,
                                    "target": {"kind": "ast"}, "prediction": {"calls": []}, "input_tokens": 10,
                                    "output_tokens": 5, "time_s": 0.5, "error": None, "score": score}])
    [row] = store.predictions(run_id)
    assert row["prediction"] == {"calls": []} and row["passed"] == 1 and row["metrics"]["loop"]["looped"] is False
    store.set_scores(run_id, [(0, {**score, "value": 0.0, "passed": False})])
    [row] = store.predictions(run_id)
    assert row["value"] == 0.0 and row["prediction"] == {"calls": []}
    store.delete_run(run_id)
    assert store.predictions(run_id) == []


def test_own_suites_are_copied_renamed_described_and_deleted(store):
    store.add_suite("recall", "quality", {"tests": ["ruler.niah_single_1"]}, notes="finds facts")
    mine = store.copy_suite("recall", "recall-quick")
    assert mine["config"] == store.suite("recall")["config"] and mine["notes"] == "finds facts"
    run_id = store.new_run("suite", suite="recall-quick")
    store.rename_suite("recall-quick", "recall-1")
    assert store.run(run_id)["suite"] == "recall-1" and store.suite("recall-quick") is None  # its runs follow
    with pytest.raises(ValueError, match="already"):
        store.rename_suite("recall-1", "recall")
    with pytest.raises(ValueError, match="suite name"):
        store.copy_suite("recall", "no spaces")
    with pytest.raises(ValueError, match="1 run"):
        store.delete_suite("recall-1")
    store.copy_suite("recall", "spare")
    store.delete_suite("spare")
    assert store.suite("spare") is None
    store.set_suite_notes("recall", "finds numbers")
    assert store.suite("recall")["notes"] == "finds numbers"


def test_the_tool_use_suite_takes_its_new_name_and_recall_stops_thinking(tmp_path):
    """Ticket 10's migration on a database from before it: `quality` was the tool-use suite."""
    with Store(tmp_path / "m.db") as s:
        s.add_suite("quality", "quality", {"tests": ["bfcl.simple"]})
        s.add_suite("recall", "quality", {"tests": ["ruler.niah_single_1"]})
        s.add_suite("instructions", "quality", {"tests": ["ifeval.classic"], "thinking": "on"})
        run_id = s.new_run("suite", suite="quality")
        s.db.execute("ALTER TABLE models DROP COLUMN served_as")  # the step after it
        s.db.execute("DROP TABLE bench_rows")
        s.db.execute("DROP TABLE profiles")  # migration 10's
        s.db.execute("DROP TABLE sweeps")  # migration 11's
        s.db.execute("DROP TABLE chats")  # the UI redesign's chats
        s.db.execute("DROP TABLE sessions")  # agentic ticket 03's
        s.db.executescript(UNDO_EXPERIMENTS)  # the experiments migration, undone
        s.db.execute("ALTER TABLE runs RENAME COLUMN idle_reading TO baseline")  # the idle-reading migration, undone
        s.db.execute("PRAGMA user_version = 6")  # before ticket 10's migration 7
    with Store(tmp_path / "m.db") as s:
        assert s.suite("quality") is None and s.suite("tool-use")["config"] == {"tests": ["bfcl.simple"]}
        assert s.run(run_id)["suite"] == "tool-use"
        assert s.suite("recall")["config"]["thinking"] == "off"
        assert s.suite("instructions")["config"]["thinking"] == "on"  # the owner's choice stays


def test_runs_from_before_ui_ticket_10_say_where_their_sampler_came_from(tmp_path):
    with Store(tmp_path / "m.db") as s:
        old = {"profile": s.new_run("suite", config={"profile": "9b", "sampler": {"top_k": 20},
                                                     "profile_sampler": True}),
               "suite": s.new_run("suite", config={"profile": "9b", "sampler": {"seed": 1},
                                                   "profile_sampler": False}),
               "server": s.new_run("suite", config={"ladder": [512]})}
        cli = s.new_run("cli", config={})
        s.db.executescript(UNDO_EXPERIMENTS)  # the experiments migration, undone
        s.db.execute("ALTER TABLE runs RENAME COLUMN idle_reading TO baseline")  # the idle-reading migration, undone
        s.db.execute("PRAGMA user_version = 16")  # before the sampler migration (17)
    with Store(tmp_path / "m.db") as s:
        for source, run_id in old.items():
            config = s.run(run_id)["config"]
            assert config["sampler_source"] == source and "profile_sampler" not in config
        assert s.run(cli)["config"] == {}  # not a suite run: no sampler of its own


def test_the_servers_table_takes_the_new_kinds_and_keeps_its_runs(tmp_path):
    """Ticket 07's migration rebuilds `servers` for its CHECK: ids, rows and the runs that refer to them stay."""
    with Store(tmp_path / "m.db") as s:
        server = s.add_server("llama", "llamacpp", "D:/llama-server.exe", port=8090, flags=["-ngl", "99"])
        run_id = s.new_run("check", server_id=server["id"])
        s.db.execute("ALTER TABLE models DROP COLUMN served_as")
        s.db.execute("DROP TABLE bench_rows")
        s.db.execute("DROP TABLE profiles")  # migration 10's
        s.db.execute("DROP TABLE sweeps")  # migration 11's
        s.db.execute("DROP TABLE chats")  # the UI redesign's chats
        s.db.execute("DROP TABLE sessions")  # agentic ticket 03's
        s.db.executescript(UNDO_EXPERIMENTS)  # the experiments migration, undone
        s.db.execute("ALTER TABLE runs RENAME COLUMN idle_reading TO baseline")  # the idle-reading migration, undone
        s.db.execute("PRAGMA user_version = 7")  # before ticket 07's migration 8
    with Store(tmp_path / "m.db") as s:
        assert s.server("llama") == {**server}
        assert s.run(run_id)["server_id"] == server["id"]
        for kind in ("ollama", "lmstudio", "lemonade", "llama-bench"):
            s.add_server(kind, kind, "x.exe")
        assert s.db.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert s.db.execute("PRAGMA foreign_key_check").fetchall() == []
        model = s.update_model(s.add_model("9b", tmp_path / "9B-Q4_K_M.gguf")["name"], served_as={"ollama": "b:9b"})
        assert model["served_as"] == {"ollama": "b:9b"}


def test_bench_rows_by_run_and_by_model(store, tmp_path):
    model = store.add_model("9b", tmp_path / "9B-Q4_K_M.gguf")
    first, second = store.new_run("bench", model_id=model["id"]), store.new_run("bench", model_id=model["id"])
    row = {"model_id": model["id"], "quant": "Q4_K_M", "ngl": 99, "fa": 1, "ub": 512, "n_prompt": 512, "n_gen": 0,
           "avg_ts": 1500.0, "stddev_ts": 10.0, "raw": {"avg_ts": 1500.0}}
    store.add_bench_rows(first, [row])
    store.add_bench_rows(second, [row, {**row, "n_prompt": 0, "n_gen": 128, "avg_ts": 40.0}])
    assert [r["n_gen"] for r in store.bench_rows(run_id=second)] == [0, 128]
    assert [r["run_id"] for r in store.bench_rows(model_id=model["id"])] == [second, second, first]
    assert store.bench_rows(run_id=first)[0]["raw"] == {"avg_ts": 1500.0}


def test_a_built_in_edited_by_hand_before_suites_were_fixed_is_kept_as_the_owners(store):
    defaults = config.load_defaults()
    greedy = defaults["settings"]["default_sampler"]
    shipped = {k: v for k, v in defaults["suites"]["recall"].items() if k not in ("kind", "notes", "measures")}
    store.add_suite("recall", "quality", {**shipped, "sampler": greedy})  # as an older version stored it, unedited
    store.add_suite("speed", "speed", {"ladder": [512], "sampler": greedy}, notes="mine")  # edited by hand
    run_id = store.new_run("suite", suite="speed", config={"ladder": [512]})
    store.import_defaults(defaults)
    assert store.suite("recall-edited") is None and store.suite("recall")["builtin"]
    assert "sampler" not in store.suite("recall")["config"]
    mine = store.suite("speed-edited")
    assert (mine["config"]["ladder"], mine["notes"], mine["template"], mine["builtin"]) == ([512], "mine", "speed", 0)
    assert store.suite("speed")["config"]["ladder"] == [512, 4096, 12288] and store.suite("speed")["builtin"]
    assert store.run(run_id)["suite"] == "speed" and store.run(run_id)["config"] == {"ladder": [512]}
    store.import_defaults(defaults)  # once only
    assert [s["name"] for s in store.suites() if s["name"].endswith("-edited")] == ["speed-edited"]


def test_profiles_add_edit_copy_rename_and_delete(store):
    store.add_model("9b", "D:/m/9b.gguf", ctx=8192)
    store.add_server("llama", "llamacpp", "llama-server.exe", port=8090)
    p = store.add_profile("9b-fast", "llama", "9b", ctx=16384, start={"flash_attn": "on"}, sampler={"top_k": 20},
                          thinking="off", system_prompt="Be brief.")
    assert (p["server"], p["model"], p["ctx"], p["start"], p["sampler"]) == ("llama", "9b", 16384,
                                                                            {"flash_attn": "on"}, {"top_k": 20})
    assert store.update_profile("9b-fast", flags=["--no-warmup"])["flags"] == ["--no-warmup"]
    copy = store.copy_profile("9b-fast", "9b-q4kv")
    assert (copy["system_prompt"], copy["flags"], copy["thinking"]) == ("Be brief.", ["--no-warmup"], "off")
    with pytest.raises(ValueError, match="already"):
        store.copy_profile("9b-fast", "9b-q4kv")
    with pytest.raises(ValueError, match="a profile name"):
        store.add_profile("bad name", "llama", "9b")
    run_id = store.new_run("suite", status="queued", config={"profile": "9b-q4kv"})
    ran = store.new_run("suite", status="done", config={"profile": "9b-q4kv"})
    store.rename_profile("9b-q4kv", "9b-kv")
    assert store.run(run_id)["config"]["profile"] == "9b-kv"
    assert store.run(ran)["config"]["profile"] == "9b-q4kv"  # what it ran under
    with pytest.raises(ValueError, match="queued"):
        store.delete_profile("9b-kv")
    store.update_run(run_id, status="done")
    store.delete_profile("9b-kv")
    assert [p["name"] for p in store.profiles()] == ["9b-fast"]


def test_a_profiles_runs_and_how_often_each_profile_ran(store):
    first = store.new_run("suite", status="done", started_at=100.0, config={"profile": "fast"})
    store.new_run("suite", status="done", started_at=200.0, config={"profile": "slow"})
    last = store.new_run("serve", status="done", started_at=300.0, config={"profile": "fast"})
    store.new_run("suite", status="done", started_at=400.0)
    assert [r["id"] for r in store.runs(profile="fast")] == [last, first]
    assert store.profile_use() == {"fast": (2, 300.0), "slow": (1, 200.0)}


def test_a_profile_names_the_server_it_cant_find(store):
    store.add_model("9b", "D:/m/9b.gguf")
    with pytest.raises(ValueError, match="no server 'gone'"):
        store.add_profile("p", "gone", "9b")


@pytest.mark.parametrize(("dark", "theme"), [(True, "dark"), (False, "light")])
def test_the_dark_mode_setting_becomes_the_theme(tmp_path, dark, theme):
    with Store(tmp_path / "m.db") as s:
        s.set_setting("dark_mode", dark)
        s.db.execute("DROP TABLE chats")  # the step after it
        s.db.execute("DROP TABLE sessions")  # agentic ticket 03's
        s.db.executescript(UNDO_EXPERIMENTS)  # the experiments migration, undone
        s.db.execute("ALTER TABLE runs RENAME COLUMN idle_reading TO baseline")  # the idle-reading migration, undone
        s.db.execute("PRAGMA user_version = 11")  # before the UI redesign's theme migration, the 12th
    with Store(tmp_path / "m.db") as s:
        assert s.setting("theme") == theme and s.setting("dark_mode") is None


def test_chats_are_kept_per_model_newest_first_renamed_and_deleted(store):
    store.add_model("a", "D:/models/a-Q4_K_M.gguf")
    store.add_model("b", "D:/models/b-Q4_K_M.gguf")
    first = store.add_chat("a", "Hello there", [{"role": "user", "content": "Hello there"}])
    other = store.add_chat("b", "Elsewhere", [])
    later = store.add_chat("a", "Second", [])
    assert [c["id"] for c in store.chats("a")] == [later, first]
    assert [c["id"] for c in store.chats()] == [later, other, first]
    store.set_chat_messages(first, [{"role": "user", "content": "Hello there"},
                                    {"role": "assistant", "content": "Hi", "meta": {"tps": 50.0}}])
    assert [c["id"] for c in store.chats("a")] == [first, later]  # the last one written to comes first
    chat = store.chat(first)
    assert chat["model"] == "a" and chat["title"] == "Hello there"
    assert chat["messages"][1] == {"role": "assistant", "content": "Hi", "meta": {"tps": 50.0}}
    store.rename_chat(first, "Greetings")
    assert store.chat(first)["title"] == "Greetings"
    store.delete_chat(first)
    assert store.chat(first) is None and [c["id"] for c in store.chats("a")] == [later]


def test_a_model_with_chats_is_not_removed(store):
    store.add_model("a", "D:/models/a-Q4_K_M.gguf")
    chat = store.add_chat("a", "Hi", [])
    with pytest.raises(ValueError, match="1 chat"):
        store.delete_model("a")
    store.delete_chat(chat)
    store.delete_model("a")


SESSION = {"seq": 1, "started_at": 100.0, "time_s": 12.5, "end_reason": "ended", "turns": 6, "steps": 7,
           "input_tokens": 4000, "output_tokens": 300, "rediscovery_steps": 3, "rediscovery_tokens": 900, "commits": 1,
           "test_runs": 2, "files_changed": ["calc.py"], "claimed": ["T1"], "flags": [], "loop": {"looped": False},
           "transcript": {"calls": [{"turn": 1, "name": "read_file", "arguments": {"path": "calc.py"}, "result": "x",
                                     "error": None}], "answer": "", "tampered": []},
           "diff": "+def add", "bundle": "session-01.bundle", "verified": ["T1"], "regressions": [],
           "checks": {"T1": {"passed": True, "output": "1 passed", "seconds": 0.5}}}


def test_a_sessions_suite_and_its_sessions_rescored_apart(store):
    assert store.add_suite("project", "sessions", {"project": "todo"})["kind"] == "sessions"
    run = store.new_run("suite", suite="project")
    store.add_session(run, SESSION)
    store.add_session(run, {**SESSION, "seq": 2, "end_reason": "context-full", "rediscovery_steps": None,
                            "claimed": ["T1", "T2"], "flags": ["tampered"]})
    first, second = store.sessions(run)
    assert first == {"run_id": run, **SESSION, "harness": {}}  # a row stored without it: what the harness did, none
    assert (second["seq"], second["end_reason"], second["rediscovery_steps"]) == (2, "context-full", None)
    store.set_session_checks(run, 2, ["T2"], ["T1"], {"T1": {"passed": False, "output": "1 failed", "seconds": 0.4}})
    first, second = store.sessions(run)
    assert first["verified"] == ["T1"] and (second["verified"], second["regressions"]) == (["T2"], ["T1"])
    assert second["checks"]["T1"]["output"] == "1 failed" and second["claimed"] == ["T1", "T2"]
    store.delete_run(run)
    assert store.sessions(run) == []


def test_the_suites_table_takes_the_sessions_kind_and_keeps_its_suites(tmp_path):
    with Store(tmp_path / "old.db") as s:
        s.add_suite("mine", "quality", {"tests": ["bfcl.simple"]}, notes="kept")
        s.db.execute("DROP TABLE sessions")
        s.db.executescript(UNDO_EXPERIMENTS)  # the experiments migration, undone
        s.db.execute("ALTER TABLE runs RENAME COLUMN idle_reading TO baseline")  # the idle-reading migration, undone
        s.db.execute("PRAGMA user_version = 13")  # before agentic ticket 03's migration, the 14th
    with Store(tmp_path / "old.db") as s:
        assert s.suite("mine")["notes"] == "kept" and s.suite("mine")["config"] == {"tests": ["bfcl.simple"]}
        assert s.add_suite("project", "sessions", {})["kind"] == "sessions"
        assert s.sessions(1) == []


def test_backfill_writes_a_manifest_for_each_older_run_and_is_safe_twice(store):
    from modelbench import manifest
    store.add_model("9b", "D:/models/x/Qwen3.5-9B-Q4_K_M.gguf", ctx=4096)
    store.add_server("fake", "llamacpp", "D:/x/llama-server.exe", port=8123)
    old = store.new_run("check", model_id=1, server_id=1, command=["llama-server", "-c", "4096"], ctx=4096,
                        started_at=1_700_000_000)
    store.finish_run(old, "failed", error="the server exited with code 3")
    store.update_run(old, ended_at=1_700_000_060, ready_s=None,
                     provenance={"server": {"name": "fake", "kind": "llamacpp", "exe": "D:/x/llama-server.exe",
                                            "version": "version: 1 (abc)"}})
    imported = store.new_run("import", started_at=1_700_000_100)
    store.finish_run(imported, "done")
    queued = store.new_run("suite", status="queued", suite=None)
    live = store.new_run("check", model_id=1, server_id=1)
    store.finish_run(live, "done")
    manifest.write(store, live)  # a manifest of its own

    assert manifest.backfill(store) == (2, 1)
    assert not manifest.path(queued).exists()
    m = json.loads(manifest.path(old).read_text(encoding="utf-8"))
    assert m["run"] == {"id": old, "kind": "check", "status": "failed", "end_reason": "failed",
                        "error": "the server exited with code 3", "exit_code": None, "backfilled": True}
    assert (m["model"]["name"], m["server"]["name"], m["server"]["version"]) == ("9b", "fake", "version: 1 (abc)")
    assert (m["times"]["started"]["utc"], m["times"]["ended"]["utc"]) == ("2023-11-14T22:13:20Z",
                                                                          "2023-11-14T22:14:20Z")
    assert m["machine"] is None and "before ticket 11" in m["unknown"]["machine"]
    assert m["unknown"]["model.sha256"] and "hwinfo" in m["unknown"] and m["command"] == ["llama-server", "-c", "4096"]
    assert json.loads(manifest.path(imported).read_text(encoding="utf-8"))["unknown"]["command"]
    assert not json.loads(manifest.path(live).read_text(encoding="utf-8"))["run"]["backfilled"]

    before = {p.name: p.read_bytes() for r in (old, imported, live) for p in [manifest.path(r)]}
    assert manifest.backfill(store) == (0, 3)
    assert before == {p.name: p.read_bytes() for r in (old, imported, live) for p in [manifest.path(r)]}
    assert config.run_dir(old) == manifest.path(old).parent
