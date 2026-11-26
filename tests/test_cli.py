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


def test_a_sessions_run_is_shown_and_rescored_as_one(home, capsys, monkeypatch):
    from test_views import SESSIONS

    from modelbench.quality import sessions
    from modelbench.store import Store
    main(["init"])
    main(["add-model", "9b", "D:/x/Q-9B-Q4_K_M.gguf", "--ctx", "4096"])
    with Store(home / "modelbench.db") as store:
        config = {**store.suite("sessions")["config"], "session_cap": 3}
        run_id = store.new_run("suite", status="done", suite="sessions", model_id=store.model("9b")["id"],
                               config=config, result={"workspace": "work/run-1/workspace",
                                                      **sessions.summarize(["T1", "T2", "T3"], SESSIONS, "stalled")})
        for row in SESSIONS:
            store.add_session(run_id, row)
        empty = store.new_run("suite", status="done", suite="sessions", config=config, result={})
    capsys.readouterr()
    main(["result", str(run_id)])
    out = capsys.readouterr().out
    assert "suite    sessions: project todo, thinking off, 30 turns per session" in out
    assert "workflow reset each-session · state json+log · plan fixed" in out
    assert ("end      stalled after 3 of at most 3 sessions: 67 % of the hidden tests passing, 2 of 3 tickets verified "
            "· false claims T3") in out
    assert "curve    0.33 0.00 0.67" in out and f"folder   {home / 'work' / 'run-1' / 'workspace'}" in out
    lines = [line.split() for line in out.splitlines()]
    assert ["2", "ended", "5", "/", "9", "0", "of", "3", "-", "T1", "T1", "-"] == lines[-3][:12]  # session 2
    assert "spill    no" in out

    def rescore(store, rid):  # the bundles' tests pass for every ticket now
        store.update_run(rid, result={**store.run(rid)["result"], "end": "all-pass"})
    real = sessions.rescore
    monkeypatch.setattr(sessions, "rescore", rescore)
    main(["rescore", str(run_id)])
    assert "end      all-pass after 3" in capsys.readouterr().out
    monkeypatch.setattr(sessions, "rescore", real)
    with pytest.raises(SystemExit, match=f"run {empty} has no sessions to verify"):
        main(["rescore", str(empty)])
    with pytest.raises(SystemExit, match=f"run {run_id} can't be continued: it finished \\(all-pass\\)"):
        main(["continue", str(run_id)])
    from modelbench.quality import workspace
    with Store(home / "modelbench.db") as store:
        store.update_run(run_id, status="interrupted")
    workspace.run_dir(run_id).mkdir(parents=True)
    for row in SESSIONS:
        (workspace.run_dir(run_id) / row["bundle"]).write_bytes(b"")
    capsys.readouterr()
    main(["continue", str(run_id), "--queue-only"])
    assert capsys.readouterr().out == f"queued run {empty + 1}: run {run_id} from after its session 3\n"
    with pytest.raises(SystemExit, match="'sessions' is a sessions suite: ladder, repetitions mean nothing for it"):
        main(["run", "sessions", "--model", "9b", "--server", "llama-server", "--ladder", "512", "--reps", "2",
              "--queue-only"])
    main(["suites"])
    out = capsys.readouterr().out
    assert "sessions       A project over sessions (built-in): Can the model finish" in out
    assert "\n               context: needs 32,768 tokens: a session's conversation" in out


def test_show_run_prints_the_manifest_with_names_and_manifest_backfills(home, capsys, free_port, no_other_servers):
    main(["init"])
    main(["add-model", "9b", "D:/x/Q-9B-Q4_K_M.gguf", "--ctx", "4096"])
    from modelbench.store import Store
    with Store(home / "modelbench.db") as store:
        store.add_server("fake", "llamacpp", FAKE, port=free_port)
    main(["check", "fake", "9b", "--timeout", "20", "--", "--log", str(FIXTURES / "llama-server-9b-cuda.log")])
    capsys.readouterr()
    main(["show", "run", "1"])
    out = capsys.readouterr().out
    assert "run 1 (check): done" in out and "model    9b (id 1)" in out and "server   fake (id 6), llamacpp" in out
    assert "machine  16 GB 2x8 @2133" in out and "command  " in out and "log      " in out
    assert "request_proxy" not in out  # a check run sends nothing through the proxy
    main(["show", "run", "1", "--json"])
    shown = json.loads(capsys.readouterr().out)
    assert shown == json.loads((home / "runs" / "1" / "run.json").read_text(encoding="utf-8"))
    (home / "runs" / "1" / "run.json").unlink()
    main(["manifest", "--backfill"])
    assert "wrote 1 manifest, kept 0" in capsys.readouterr().out
    main(["manifest", "--backfill"])
    assert "wrote 0 manifests, kept 1" in capsys.readouterr().out
    assert json.loads((home / "runs" / "1" / "run.json").read_text(encoding="utf-8"))["run"]["backfilled"] is True
