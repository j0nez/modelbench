import json
import shutil
import sys
from pathlib import Path

import pytest
from conftest import FAKE, FakeProbe

from modelbench import config, runs, worker
from modelbench.adapters import Launch, PolyStrataServer
from modelbench.capture import LogCapture


@pytest.fixture
def terminal(tmp_path):
    """A PolyStrata `terminal` folder: its venv's python (a copy of this venv's), a serve/server.py that runs the fake
    server's polystrata mode, a tokenizer tool that writes a tokenizer folder, and the engine's BUILD.json."""
    root = tmp_path / "PolyStrata" / "terminal"
    scripts = root / ".venv" / "Scripts"
    scripts.mkdir(parents=True)
    venv = Path(sys.executable).parent.parent
    shutil.copy(sys.executable, scripts / "python.exe")
    shutil.copy(venv / "pyvenv.cfg", root / ".venv" / "pyvenv.cfg")
    (root / "serve").mkdir()
    (root / "serve" / "server.py").write_text(
        "import runpy, sys\n"
        f"sys.argv = [{str(FAKE)!r}, '--mode', 'polystrata', *sys.argv[1:]]\n"
        f"runpy.run_path({str(FAKE)!r}, run_name='__main__')\n", encoding="utf-8")
    (root / "tools").mkdir()
    (root / "tools" / "strata_tokenizer.py").write_text(
        "import argparse, pathlib\n"
        "ap = argparse.ArgumentParser(); ap.add_argument('--gguf'); ap.add_argument('--out'); a = ap.parse_args()\n"
        "t = pathlib.Path(a.out) / 'tokenizer'; t.mkdir(parents=True, exist_ok=True)\n"
        "(t / 'chat_template.jinja').write_text('{{ messages }}')\n"
        "(t / 'vocab.json').write_text('{}')\n", encoding="utf-8")
    (root / "engine-poly").mkdir()
    (root / "engine-poly" / "BUILD.json").write_text(json.dumps({"source": "release", "version": "0.1.66"}))
    return root


@pytest.fixture
def model_dir(tmp_path):
    folder = tmp_path / "models" / "Inkling-2-Mini-APEX-I-MiniPlus-V2.1"
    folder.mkdir(parents=True)
    (folder / "Inkling-2-Mini-APEX-I-MiniPlus-V2.1.gguf").write_bytes(b"GGUF" + bytes(60))
    (folder / "mmproj-Inkling-2-Mini-Q8_0.gguf").write_bytes(b"GGUF")
    (folder / "mtp-Inkling.gguf").write_bytes(b"GGUF")
    return folder


def test_the_command_runs_polystratas_own_server_with_a_config_and_no_llama_flags(terminal, tmp_path):
    server = PolyStrataServer([str(terminal)], Launch(Path("D:/m.gguf"), 8192, port=8093, flags=["--tail-skip", "4"]),
                              None, tmp_path / "work", "m")
    command = server.command()
    assert command[:2] == [str(terminal / ".venv" / "Scripts" / "python.exe"), str(terminal / "serve" / "server.py")]
    assert command[2:] == ["--engine", "strata", "--config", str(tmp_path / "work" / "config-8093.json"),
                           "--host", "127.0.0.1", "--port", "8093"]
    assert PolyStrataServer.version(terminal) == "PolyStrata 0.1.66 (release)"
    with pytest.raises(ValueError, match="no PolyStrata terminal"):
        PolyStrataServer([str(tmp_path)], Launch(Path("D:/m.gguf"), 8192, port=8093), None, tmp_path, "m").command()


def test_a_start_writes_the_config_extracts_the_tokenizer_and_captures_the_engine_log(
        terminal, model_dir, store, free_port, no_other_servers, tmp_path):
    record = tmp_path / "record.jsonl"
    model = model_dir / "Inkling-2-Mini-APEX-I-MiniPlus-V2.1.gguf"
    flags = ["--record", str(record), "--load-seconds", "0.1", "--tail-skip", "4", "--reasoning-effort", "low",
             "--poly-vision", "--poly-mtp", "--parallel", "1", "--metrics", "--no-webui", "--log-colors", "off",
             "-lv", "4"]  # llama-server's own flags: dropped
    run = store.new_run("check", family="llamacpp")
    capture = LogCapture(store.path, run, "llamacpp")
    work = tmp_path / "work"
    server = PolyStrataServer([str(terminal)], Launch(model, 32768, port=free_port, flags=flags), capture, work,
                              "Inkling-2-APEX-PolyStrata")
    server.ensure_loaded()
    try:
        server.wait_ready(timeout=30)
        assert server.tokenize("three words here") is None  # PolyStrata has no /tokenize
        server.warmup([{"role": "user", "content": "hi"}], max_tokens=4)
    finally:
        server.stop()
        capture.close()
    cfg = next(json.loads(line)["config"] for line in record.read_text(encoding="utf-8").splitlines()
               if '"config"' in line)
    cache = work / "tokenizers" / f"{model.stem}-{model.stat().st_size}" / "tokenizer"
    assert cfg["tokenizer"] == str(cache) and (cache / "vocab.json").exists()
    assert cfg["model_name"] == "Inkling-2-APEX-PolyStrata"
    assert (cfg["port"], cfg["parallel"], cfg["gpu"]) == (free_port, 1, 0)
    assert cfg["exe"] == str(terminal / "engine-poly" / "strata-poly.exe") and cfg["cwd"] == str(terminal)
    assert cfg["reasoning_effort"] == "low"
    assert cfg["args"][:4] == ["--model", str(model), "--max-context", "32768"]
    assert cfg["args"][4:] == ["--record", str(record), "--load-seconds", "0.1", "--tail-skip", "4",
                               "--draft-model", str(model_dir / "mtp-Inkling.gguf")]
    assert cfg["vision"]["mmproj"] == str(model_dir / "mmproj-Inkling-2-Mini-Q8_0.gguf")
    assert cfg["vision"]["gpu"] is False
    texts = [(line["source"], line["text"]) for line in store.lines(run)]
    assert ("strata-poly", "prompt 5 tokens = 0 reused + 5 read in 10 ms (500.0 tok/s), "
                           "2 generated in 20 ms (100.0 tok/s)") in texts
    assert any(text.startswith("extracting the tokenizer") for _, text in texts)


def test_a_suite_run_on_a_polystrata_server_names_the_model_by_its_served_as_name(
        terminal, model_dir, store, free_port, no_other_servers, tmp_path):
    record = tmp_path / "record.jsonl"
    model = model_dir / "Inkling-2-Mini-APEX-I-MiniPlus-V2.1.gguf"
    store.add_model("inkling", str(model), ctx=4096)
    store.update_model("inkling", served_as={"polystrata": "Inkling-2-APEX-PolyStrata"})
    store.add_server("poly", "polystrata", str(terminal), port=free_port,
                     flags=["--record", str(record), "--load-seconds", "0.1"])
    store.add_suite("speed", "speed", {"ladder": [20], "output_tokens": 4, "repetitions": 1, "warmup": False})
    run_id = worker.enqueue(store, "speed", "poly", "inkling")
    worker.drain(store, probe=FakeProbe())
    run = store.run(run_id)
    assert run["status"] == "done", run["error"]
    assert run["provenance"]["server"]["version"] == "PolyStrata 0.1.66 (release)"
    cfg = next(json.loads(line)["config"] for line in record.read_text(encoding="utf-8").splitlines()
               if '"config"' in line)
    assert cfg["model_name"] == "Inkling-2-APEX-PolyStrata"
    assert (config.home() / "polystrata" / f"config-{free_port}.json").exists()
    assert runs.FAMILIES["polystrata"] == "llamacpp"
