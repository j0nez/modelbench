"""Workflows, script tools and the trial launcher (benchmarking ticket 22): a trial folder built from a brief, a
workflow and the ticked tools, the copies it keeps, and a one-session trial run by the queue on the fake server with a
stub omp. Never starts a real model or the real omp."""

import json
import subprocess
import threading
import time

import pytest
from conftest import FAKE, TESTS, FakeProbe
from nicegui.testing import user_simulation

from modelbench import (
    briefs,
    cli,
    config,
    manifest,
    proxy,
    telemetry,
    tools,
    trial_terminal,
    trials,
    ui,
    worker,
    workflows,
)
from modelbench.store import Store
from modelbench.ui import system

STUB_OMP = TESTS / "stub_omp.py"
THREE_IMPORT = "node_modules/three/build/three.module.js"  # where deep-game's prompt imports three.js from


def git(workspace, *args):
    return subprocess.run(["git", *args], cwd=workspace, capture_output=True, text=True, check=True).stdout


@pytest.fixture
def served(store, free_port, tmp_path, no_other_servers):
    """A fake llama-server, a model and a profile on them, and the stub omp as the trials' omp."""
    store.add_model("9b", "D:/models/x/Qwen3.5-9B-Q4_K_M.gguf", ctx=8192)
    store.add_model("4b", "D:/models/x/Qwen3.5-4B-Q4_K_M.gguf", ctx=8192)
    store.add_server("fake-llama", "llamacpp", FAKE, port=free_port,
                     flags=["--mode", "llamacpp", "--load-seconds", "0.1"])
    store.add_profile("fake-9b", "fake-llama", "9b", ctx=4096)
    store.set_setting("omp_exe", str(STUB_OMP))
    return store


def test_a_one_session_trial_of_the_threejs_brief_runs_on_the_fake_server_with_a_stub_omp(served):
    store = served
    run_id = trials.enqueue(store, "threejs-voxel", "fake-9b", tools=["shot"], notes="first look", tags=["smoke"])
    run = store.run(run_id)
    assert (run["kind"], run["status"]) == ("trial", "queued")
    ran, _ = worker.drain(store, probe=FakeProbe())
    assert ran == [run_id]
    run = store.run(run_id)
    assert run["status"] == "done", run["error"]
    folder = config.trial_dir(run_id)
    ws = folder / "workspace"

    # the workspace: prompt, references, assets and the ticked tool, in a first commit without the session log
    committed = git(ws, "ls-files").split()
    assert "PROMPT.md" in committed and "shot.mjs" in committed and "assets/three.module.min.js" in committed
    assert len([f for f in committed if f.startswith("references/")]) == 3
    assert not [f for f in committed if "session" in f or f.endswith(".jsonl") or f.endswith(".log")]
    assert git(ws, "log", "--format=%s").strip() == trials.FIRST_COMMIT
    assert "hello.txt" in git(ws, "status", "--porcelain")  # what omp did comes after the first commit
    session = json.loads((folder / "sessions" / "session.jsonl").read_text(encoding="utf-8"))
    argv = session["argv"]
    assert argv[argv.index("--goal") + 1] == workflows.load("one-session")["steps"][0]["goal"]
    assert argv[argv.index("--model") + 1] == "modelbench-trial/9b" and "--system-prompt" not in argv

    # the stub's request went through the trial's proxy to the trial's own server
    assert [r["received"]["model"] for r in proxy.read_log(folder / proxy.FILE)] == ["9b"]
    state = json.loads((folder / "trial.json").read_text(encoding="utf-8"))
    assert state["status"] == "done" and store.run(state["server_run"])["config"]["trial"] == str(run_id)

    # run.json names the copies, each with its hash, the agent folder among them
    record = manifest.load(store, run_id)["trial"]
    assert record["folder"] == folder.as_posix() and record["brief"] == "threejs-voxel"
    assert sorted(record["copies"]) == ["agent", "brief", "gate", "tools", "workflow"]
    assert record["copies"]["agent"]["hash"] == tools.tree_hash(folder / "agent")
    assert record["arm"]["tools"] == ["shot"] and record["notes"] == "first look" and record["tags"] == ["smoke"]


RECORD = ("kind", "status", "model_id", "server_id", "family", "ctx", "config", "suite")


@pytest.mark.anyio
async def test_the_form_and_the_cli_give_identical_trial_records(served, monkeypatch):
    store = served
    monitor = telemetry.Monitor(probe=lambda: FakeProbe(), every=0.05)
    monkeypatch.setattr(system, "MONITOR", monitor)
    changes = {"omp": {"compaction": {"enabled": True}}, "flags": ["--ttft-ms", "5"]}
    try:
        cli.main(["trial", "deep-game", "--profile", "fake-9b", "--model", "session=4b", "--tools", "shot",
                  "--changes", json.dumps(changes), "--notes", "tools cut to shot", "--tag", "deep",
                  "--tag", "cut", "--queue-only"])
        async with user_simulation(root=ui.root) as user:
            await user.open("/trials/new")
            await user.should_see("shot: Load the page fresh")  # the checklist, one line per tool
            user.find(marker="trial-brief").elements.pop().value = "deep-game"
            user.find(marker="trial-profile").elements.pop().value = "fake-9b"
            user.find(marker="trial-model-session").elements.pop().value = "4b"
            assert user.find(marker="trial-tool-browse").elements.pop().value is True  # the brief names it
            user.find(marker="trial-tool-browse").elements.pop().value = False
            user.find(marker="trial-changes").type(json.dumps(changes))
            user.find(marker="trial-notes").type("tools cut to shot")
            user.find(marker="trial-tags").type("deep, cut")
            user.find("Queue trial").click()
            await user.should_see("queued trial run")
    finally:
        monitor.stop()
    cli_run, form_run = [store.run(i) for i in sorted(r["id"] for r in store.runs(status=("queued",)))]
    assert {k: cli_run[k] for k in RECORD} == {k: form_run[k] for k in RECORD}
    assert cli_run["config"]["arm"] == {"models": {"session": "4b"}, "changes": changes, "tools": ["shot"]}
    assert cli_run["model_id"] == store.model("4b")["id"] and cli_run["kind"] == "trial"
    assert cli_run["config"]["tags"] == ["deep", "cut"]


def test_a_trial_the_owner_cancels_or_an_app_restart_cuts_off_is_marked(served, monkeypatch):
    store = served
    monkeypatch.setenv("STUB_OMP_HOLD", "30")
    queued = trials.enqueue(store, "threejs-voxel", "fake-9b")
    waiting = trials.enqueue(store, "threejs-voxel", "fake-9b")
    worker.cancel(store, waiting)  # a queued trial: cancelled before it starts
    assert store.run(waiting)["status"] == "cancelled"

    def cancel_soon():
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and not (config.trial_dir(queued) / "sessions").exists():
            time.sleep(0.1)
        with Store(store.path) as other:
            worker.cancel(other, queued)
    threading.Thread(target=cancel_soon, daemon=True).start()
    assert worker.drain(store, probe=FakeProbe())[0] == [queued]
    assert store.run(queued)["status"] == "cancelled"
    state = json.loads((config.trial_dir(queued) / "trial.json").read_text(encoding="utf-8"))
    assert state["status"] == "cancelled"

    # an app that stopped with a trial running: the next start marks it interrupted, a queued one waits
    cut = trials.enqueue(store, "threejs-voxel", "fake-9b")
    later = trials.enqueue(store, "threejs-voxel", "fake-9b")
    store.update_run(cut, status="running")
    folder = config.trial_dir(cut)
    folder.mkdir(parents=True)
    (folder / "trial.json").write_text(json.dumps({"id": str(cut), "status": "running"}), encoding="utf-8")
    assert worker.recover(store) == [cut]
    assert store.run(cut)["status"] == "interrupted" and store.run(later)["status"] == "queued"
    assert json.loads((folder / "trial.json").read_text(encoding="utf-8"))["status"] == "interrupted"
    assert manifest.load(store, cut)["run"]["status"] == "interrupted"


def test_the_deep_game_brief_builds_its_workspace(tmp_path):
    brief = briefs.load("deep-game")
    assert brief["tools"] == ["shot", "browse"] and brief["system_prompt"] == "SMALL.txt"
    built = trials.prepare_folder(tmp_path / "trial", "deep-game", "one-session", ["shot", "browse"])
    ws = built["workspace"]
    assert (ws / "PROMPT.md").read_text(encoding="utf-8").startswith(brief["prompt"])
    for name in ("docs/IDEA.md", "docs/TASKS.md", "docs/PROGRESS.md"):
        assert (ws / name).is_file(), name
    assert "import { Matrix3" in (ws / THREE_IMPORT).read_text(encoding="utf-8")
    assert (ws / "node_modules/three/build/three.core.js").is_file()  # three.module.js imports it
    assert (ws / "shot.mjs").read_bytes() == (tools.LIBRARY / "shot" / "shot.mjs").read_bytes()
    assert (ws / "browse.mjs").is_file()
    # the system prompt is the brief's file, given to omp from the trial's copy, not put in the workspace
    assert built["system_prompt"] == tmp_path / "trial" / "brief" / "SMALL.txt"
    assert "one small task per session" in built["system_prompt"].read_text(encoding="utf-8")
    assert not (ws / "SMALL.txt").exists()
    assert built["goal"] == workflows.load("one-session")["steps"][0]["goal"]
    argv = trial_terminal.omp_goal_argv("omp", ws, built["goal"], tmp_path / "s", system_prompt=built["system_prompt"])
    assert argv[argv.index("--system-prompt") + 1] == str(built["system_prompt"])


def test_a_trial_gets_exactly_the_ticked_tools(tmp_path):
    assert tools.names() == ["browse", "shot"]
    assert trials.default_tools(briefs.load("deep-game"), workflows.load("one-session")) == ["shot", "browse"]
    assert trials.default_tools(briefs.load("threejs-voxel"), workflows.load("one-session")) == []
    built = trials.prepare_folder(tmp_path / "trial", "threejs-voxel", "one-session", ["shot"])
    ws = built["workspace"]
    assert (ws / "shot.mjs").is_file() and not (ws / "browse.mjs").exists()
    prompt = (ws / "PROMPT.md").read_text(encoding="utf-8")
    assert "node shot.mjs" in prompt and "browse.mjs" not in prompt
    assert sorted(built["copies"]["tools"]) == ["shot"]
    none = trials.prepare_folder(tmp_path / "bare", "threejs-voxel", "one-session", [])["workspace"]
    assert not (none / "shot.mjs").exists() and "## Tools" not in (none / "PROMPT.md").read_text(encoding="utf-8")


def test_the_copies_and_their_hashes_stay_when_the_brief_is_edited_afterwards(tmp_path):
    folder = tmp_path / "trial"
    built = trials.prepare_folder(folder, "threejs-voxel", "one-session", ["shot"])
    copies = json.loads((folder / trials.COPIES).read_text(encoding="utf-8"))
    assert copies == built["copies"]
    assert copies["brief"]["hash"] == tools.tree_hash(briefs.root() / "threejs-voxel")
    assert copies["gate"]["name"] == "web-game" and copies["gate"]["version"] == 1
    gate = json.loads((folder / "gate.json").read_text(encoding="utf-8"))
    assert gate["checks"] and all(c["source"] == "web-game@1" for c in gate["checks"])  # resolved
    assert copies["workflow"]["name"] == "one-session" and copies["workflow"]["version"] == 1
    assert copies["tools"]["shot"]["hash"] == tools.load("shot")["hash"]

    voxel = briefs.load("threejs-voxel")
    briefs.save({**voxel, "prompt": "Something else entirely."})
    assert tools.tree_hash(briefs.root() / "threejs-voxel") != copies["brief"]["hash"]
    assert tools.tree_hash(folder / "brief") == copies["brief"]["hash"]
    assert voxel["prompt"].strip() in (folder / "brief" / "brief.toml").read_text(encoding="utf-8")
    assert (folder / "workspace" / "PROMPT.md").read_text(encoding="utf-8").startswith(voxel["prompt"])


@pytest.fixture
def anyio_backend():
    return "asyncio"
