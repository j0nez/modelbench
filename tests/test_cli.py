import json

import pytest
from conftest import FAKE, FIXTURES

from modelbench.cli import main


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("MODELBENCH_HOME", str(tmp_path))
    return tmp_path


def test_init_import_and_show(home, capsys, tmp_path):
    main(["init"])
    models = tmp_path / "models.json"
    models.write_text(json.dumps({"profiles": [{"name": "9b", "ctx": 24576, "file": "D:/x/Q-9B-Q4_K_M.gguf"}]}),
                      encoding="utf-8")
    main(["import-models", str(models)])
    main(["import-log", str(FIXTURES / "bmoe-cli-run-a.log"), "--family", "bmoe", "--model", "9b"])
    out = capsys.readouterr().out
    assert "5 servers" in out and "added 1: 9b" in out
    assert "backend  undetermined" in out and "flags    imported, backend-unknown" in out
    assert "ttft_s 15.562" in out
    main(["log", "1", "--kind", "prefill", "--parsed"])
    assert '"model_load_s": 8.322' in capsys.readouterr().out
    main(["runs"])
    assert "import" in capsys.readouterr().out


def test_check_through_the_cli(home, capsys, free_port, no_other_servers):
    main(["init"])
    main(["add-model", "9b", "D:/x/Q-9B-Q4_K_M.gguf", "--ctx", "4096"])
    from modelbench.store import Store
    with Store(home / "modelbench.db") as store:
        store.add_server("fake", "llamacpp", FAKE, port=free_port)
    main(["check", "fake", "9b", "--timeout", "20", "--", "--log", str(FIXTURES / "llama-server-9b-cuda.log")])
    out = capsys.readouterr().out
    assert "done" in out and "backend  CUDA" in out and "CUDA0        model" in out


def test_refusal_message(home, monkeypatch, capsys):
    from modelbench import procs
    monkeypatch.setattr(procs, "running_model_servers", lambda: [("bmoe-server.exe", 16144)])
    main(["init"])
    main(["add-model", "m", "D:/m.gguf"])
    with pytest.raises(SystemExit, match="bmoe-server.exe"):
        main(["check", "llama-server", "m"])


def test_run_a_suite_through_the_cli(home, capsys, free_port, no_other_servers, monkeypatch):
    from conftest import FakeProbe

    from modelbench import telemetry
    monkeypatch.setattr(telemetry, "Probe", FakeProbe)  # the guard must not see this PC's real RAM in a test
    main(["init"])
    main(["add-model", "9b", "D:/x/Q-9B-Q4_K_M.gguf", "--ctx", "4096"])
    from modelbench.store import Store
    with Store(home / "modelbench.db") as store:
        store.add_server("fake", "llamacpp", FAKE, port=free_port)
    capsys.readouterr()
    main(["run", "speed", "--model", "9b", "--server", "fake", "--ladder", "16,32", "--reps", "2",
          "--output-tokens", "8", "--", "--load-seconds", "0.1"])
    out = capsys.readouterr().out
    assert "queued run 1" in out and "run 1 (suite): done" in out
    assert "suite    speed: ladder [16, 32], 8 output tokens, 2 repetitions" in out
    assert "check    decode_tps: client" in out and "spill    no" in out
    main(["queue"])
    assert "worker: none" in capsys.readouterr().out
    main(["runs"])
    assert "suite  done" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="only a queued or running"):
        main(["cancel", "1"])
    main(["result", "1", "--json"])
    assert json.loads(capsys.readouterr().out)["rungs"][1]["n"] == 2


def test_server_flags(home, capsys):
    main(["init"])
    main(["server-flags", "llama-server", "--", "--load-mode", "none", "--cache-ram", "0"])
    assert "now: --load-mode none --cache-ram 0" in capsys.readouterr().out
    main(["servers"])
    assert "--load-mode none --cache-ram 0" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no server 'nope'"):
        main(["server-flags", "nope", "--", "-x"])


def test_served_as_and_a_bench_run(home, capsys, monkeypatch):
    from modelbench import procs
    monkeypatch.setattr(procs, "running_model_servers", lambda: [])
    main(["add-model", "9b", "D:/models/x/Qwen3.5-9B-Q4_K_M.gguf"])
    main(["served-as", "9b", "ollama", "brain-9b"])
    assert "9b on ollama: brain-9b" in capsys.readouterr().out
    from modelbench.store import Store
    with Store(home / "modelbench.db") as store:
        assert store.model("9b")["served_as"] == {"ollama": "brain-9b"}
        store.add_server("fake-bench", "llama-bench", FAKE, flags=["--mode", "llama-bench"])
    main(["served-as", "9b", "ollama"])
    with Store(home / "modelbench.db") as store:
        assert store.model("9b")["served_as"] == {}
    capsys.readouterr()
    main(["bench", "9b", "--server", "fake-bench", "--", "-p", "512", "-n", "128", "-ngl", "99"])
    out = capsys.readouterr().out
    assert "run 1 (bench): done" in out
    assert "Q4_K_M   ngl 99  fa -1 ub 512   pp512" in out and "tg128" in out


def test_profiles_list_and_queue_a_run(home, capsys):
    main(["init"])
    main(["add-model", "9b", "D:/x/Q-9B-Q4_K_M.gguf", "--ctx", "4096"])
    from modelbench.store import Store
    with Store(home / "modelbench.db") as store:
        store.add_profile("9b-brain", "llama-server", "9b", ctx=8192, start={"flash_attn": "on"},
                          sampler={"top_k": 20}, system_prompt="Be brief.")
    main(["profiles"])
    out = capsys.readouterr().out
    assert "9b-brain" in out and "llama-server" in out and "--flash-attn on" in out and "top_k 20" in out
    main(["run", "speed", "--profile", "9b-brain", "--queue-only"])
    assert "queued run 1: ctx 12,800: raised from 8,192 for speed's 12k prompts" in capsys.readouterr().out
    with Store(home / "modelbench.db") as store:
        run = store.run(1)
    assert run["config"]["profile"] == "9b-brain" and run["ctx"] == 12800
    with pytest.raises(SystemExit, match="--model and --server"):
        main(["run", "speed", "--queue-only"])
