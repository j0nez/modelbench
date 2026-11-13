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
        s.db.execute("PRAGMA user_version = 2")
    with Store(tmp_path / "m.db") as s:
        columns = [row[1] for row in s.db.execute("PRAGMA table_info(samples)")]
        assert "server_timings" in columns and "server" not in columns
        assert s.db.execute("PRAGMA user_version").fetchone()[0] == len(s.MIGRATIONS) == 3
