"""Workflows, script tools and the trial launcher (benchmarking ticket 22): a trial folder built from a brief, a
workflow and the ticked tools, the copies it keeps, and a one-session trial run by the queue on the fake server with a
stub omp. Never starts a real model; the real omp only in the proof at the end, when MODELBENCH_OMP is set."""

import json
import os
import shutil
import subprocess
import threading
import time
import tomllib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import psutil
import pytest
import tomli_w
from conftest import FAKE, TESTS, FakeProbe
from nicegui.testing import user_simulation

from modelbench import (
    briefs,
    cli,
    config,
    gates,
    manifest,
    process_limits,
    proxy,
    telemetry,
    tools,
    trial_stats,
    trial_terminal,
    trials,
    ui,
    worker,
    workflows,
)
from modelbench import trial_isolation as ti
from modelbench.quality.gitrepo import GitError
from modelbench.runs import RunError
from modelbench.store import Store
from modelbench.trial_isolation import Trial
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
    run_id = trials.enqueue(store, "threejs-voxel", "fake-9b", ticked=["shot"], notes="first look", tags=["smoke"])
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
    assert [f for f in committed if f.startswith("references/")] == ["references/look.md"]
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
            await user.should_see("Load the page fresh")  # the checklist: each tool with its description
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
    assert "gate" not in store.run(queued)["result"]  # the owner stopped it: nothing to judge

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
    monkeypatch.delenv("STUB_OMP_HOLD")
    assert worker.drain(store, probe=FakeProbe())[0] == [later]  # the queued one runs when the queue does
    assert store.run(later)["status"] == "done"


def test_a_trial_that_fails_unexpectedly_is_stored_failed_and_the_queue_goes_on(served, monkeypatch):
    store = served
    broken = trials.enqueue(store, "threejs-voxel", "fake-9b", ticked=[])
    after = trials.enqueue(store, "threejs-voxel", "fake-9b", ticked=[])
    real, calls = trials.Git, []

    def no_git_the_first_time(home):  # git missing while the first trial's workspace is made
        calls.append(home)
        if len(calls) == 1:
            raise GitError("git was not found on PATH")
        return real(home)
    monkeypatch.setattr(trials, "Git", no_git_the_first_time)
    assert worker.drain(store, probe=FakeProbe())[0] == [broken, after]
    run = store.run(broken)
    assert run["status"] == "failed" and "git was not found on PATH" in run["error"]
    state = json.loads((config.trial_dir(broken) / "trial.json").read_text(encoding="utf-8"))
    assert state["status"] == "failed" and "git was not found on PATH" in state["error"]
    assert store.run(after)["status"] == "done"


def test_an_omp_that_crashes_ends_the_trial_failed_with_its_exit_code(served, monkeypatch):
    store = served
    monkeypatch.setenv("STUB_OMP_EXIT", "3")
    run_id = trials.enqueue(store, "threejs-voxel", "fake-9b")
    worker.drain(store, probe=FakeProbe())
    run = store.run(run_id)
    assert run["status"] == "failed" and run["error"] == "omp exited with code 3"
    assert run["exit_code"] == 3 and run["result"]["omp_exit_code"] == 3
    assert "gate" not in run["result"]  # a failed trial is not judged
    state = json.loads((config.trial_dir(run_id) / "trial.json").read_text(encoding="utf-8"))
    assert state["status"] == "failed" and state["error"] == "omp exited with code 3"


def test_a_step_the_workflow_lacks_or_steps_with_different_models_are_refused(served):
    store = served
    with pytest.raises(RunError, match="no step 'plan'"):
        trials.enqueue(store, "threejs-voxel", "fake-9b", models={"plan": "4b"})
    one = workflows.load("one-session")
    two = {**one, "name": "two-steps", "steps": [*one["steps"], {**one["steps"][0], "name": "again"}]}
    workflows.folder("two-steps").mkdir(parents=True)
    (workflows.folder("two-steps") / workflows.FILE).write_text(tomli_w.dumps(two), encoding="utf-8")
    trials.enqueue(store, "threejs-voxel", "fake-9b", workflow="two-steps")  # several steps run now (ticket 28)
    with pytest.raises(RunError, match="different models"):  # one server per trial; a model swap is ticket 39's
        trials.enqueue(store, "threejs-voxel", "fake-9b", workflow="two-steps", models={"again": "4b"})
    assert len(store.runs(status=("queued",))) == 1


@pytest.mark.parametrize("field, value", [
    ("asset_paths", {"three.module.min.js": "../outside.js"}),
    ("asset_paths", {"three.module.min.js": "C:/Windows/evil.js"}),
    ("asset_paths", {"three.module.min.js": "/evil.js"}),
    ("asset_paths", {"../../x.js": "assets/x.js"}),
    ("system_prompt", "../../secret.txt"),
    ("system_prompt", "D:/elsewhere/secret.txt"),
])
def test_a_brief_whose_paths_lead_outside_the_workspace_or_its_folder_is_refused(tmp_path, field, value):
    voxel = briefs.load("threejs-voxel")
    with pytest.raises(ValueError, match="outside"):
        briefs.save({**voxel, "name": "escape", field: value})
    path = briefs.root() / "threejs-voxel" / "brief.toml"
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    path.write_text(tomli_w.dumps({**data, field: value}), encoding="utf-8")  # edited by hand
    with pytest.raises(ValueError, match="outside"):
        briefs.load("threejs-voxel")
    with pytest.raises(ValueError, match="outside"):
        trials.prepare_folder(tmp_path / "trial", "threejs-voxel", "one-session", [])
    assert not (tmp_path / "outside.js").exists()


def test_a_workspace_file_that_is_a_link_out_of_the_brief_is_refused(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("x", encoding="utf-8")
    briefs.seed_library()
    inner = briefs.root() / "deep-game" / briefs.WORKSPACE
    done = subprocess.run(["cmd", "/c", "mklink", "/J", str(inner / "linked"), str(outside)], capture_output=True)
    assert done.returncode == 0, done.stderr
    try:
        with pytest.raises(ValueError, match="outside"):
            briefs.load("deep-game")
    finally:
        os.rmdir(inner / "linked")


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
    assert tools.names() == ["brain", "browse", "shot"]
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


def test_the_copies_and_their_hashes_stay_when_the_brief_tool_and_workflow_are_edited_afterwards(tmp_path,
                                                                                                monkeypatch):
    library = tmp_path / "tools"
    shutil.copytree(tools.LIBRARY, library)
    monkeypatch.setattr(tools, "LIBRARY", library)  # a library of our own to edit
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

    shot = (folder / "tools" / "shot" / "shot.mjs").read_bytes()
    (library / "shot" / "shot.mjs").write_bytes(b"// changed\n" + shot)
    assert tools.load("shot")["hash"] != copies["tools"]["shot"]["hash"]
    assert tools.tree_hash(folder / "tools" / "shot") == copies["tools"]["shot"]["hash"]
    assert (folder / "workspace" / "shot.mjs").read_bytes() == shot
    flow = workflows.folder("one-session") / workflows.FILE
    flow.write_text(flow.read_text(encoding="utf-8").replace("version = 1", "version = 2"), encoding="utf-8")
    assert workflows.load("one-session")["version"] == 2
    assert tools.file_hash(folder / workflows.FILE) == copies["workflow"]["hash"]
    assert "version = 1" in (folder / workflows.FILE).read_text(encoding="utf-8")


@pytest.fixture
def anyio_backend():
    return "asyncio"


# How omp 19 takes `--system-prompt`: the real omp on the fake server, through a trial folder, as ticket 19's proof. It
# starts no model; it runs only when MODELBENCH_OMP names omp.exe (`$env:MODELBENCH_OMP = 'C:\tools\omp\omp.exe'`).

OMP = os.environ.get("MODELBENCH_OMP")
MARKER = "TRIAL22-SYSTEM-PROMPT"


def text_of(content):
    if isinstance(content, list):
        return " ".join(p.get("text") or "" for p in content if isinstance(p, dict))
    return content or ""


@pytest.mark.skipif(not OMP, reason="runs the real omp: set MODELBENCH_OMP to omp.exe")
@pytest.mark.parametrize("mode", ["print", "goal"])
def test_proof_omp_reads_the_system_prompt_file_a_brief_gives_it(store, free_port, tmp_path, no_other_servers, mode):
    script = tmp_path / "script.json"
    script.write_text(json.dumps({MARKER: [{"content": "done"}]}), encoding="utf-8")
    store.add_model("9b", "D:/models/x/Qwen3.5-9B-Q4_K_M.gguf", ctx=8192)
    store.add_server("fake-llama", "llamacpp", FAKE, port=free_port,
                     flags=["--mode", "llamacpp", "--load-seconds", "0.1", "--script", str(script), "--ttft-ms", "5",
                            "--itl-ms", "2"])
    built = trials.prepare_folder(tmp_path / "trial", "deep-game", "one-session", [])
    small = built["system_prompt"].read_text(encoding="utf-8")
    trial = Trial(store.path, f"proof22-{mode}", "fake-llama", "9b", built["workspace"], OMP,
                  folder=tmp_path / "trial", probe=FakeProbe())
    trial.start(timeout=30)
    goal = f"{MARKER}: say done and stop"
    try:
        argv = trial.goal_argv(goal, system_prompt=built["system_prompt"])
        if mode == "print":  # the same flags with -p in place of --goal
            at = argv.index("--goal")
            argv = [*argv[:at], *argv[at + 2:], "-p", goal]
            subprocess.run(argv, cwd=built["workspace"], env=trial.env, capture_output=True, timeout=120)
        else:
            term = trial_terminal.Terminal(argv, built["workspace"], tmp_path / "trial" / "term", env=trial.env)
            deadline = time.monotonic() + 60
            while not proxy.read_log(tmp_path / "trial" / proxy.FILE) and time.monotonic() < deadline:
                time.sleep(0.2)
            term.stop()
    finally:
        trial.stop()
    rows = proxy.read_log(tmp_path / "trial" / proxy.FILE)
    assert rows, "omp sent no request"
    system = text_of(rows[0]["received"]["messages"][0].get("content"))
    assert rows[0]["received"]["messages"][0]["role"] in ("system", "developer")
    line = "You are one session in a long project"
    assert line in small and line in system  # the file's contents reached the model, not its path
    if os.environ.get("MODELBENCH_PROOF_OUT"):
        with open(os.environ["MODELBENCH_PROOF_OUT"], "a", encoding="utf-8") as f:
            f.write(json.dumps({"mode": mode, "system_chars": len(system), "file_chars": len(small),
                                "path_in_system": str(built["system_prompt"]) in system,
                                "system_head": system[:300]}) + "\n")



# harness tools and the brain's tools (benchmarking ticket 36)

@pytest.fixture
def library(tmp_path, monkeypatch):
    """A tool library of our own: the real one, plus `shot-ext` (the same ability as `shot`, as a harness tool) and
    `brain` (a brain-like harness tool read in place from `brain-pi`, with `brain = true`)."""
    library = tmp_path / "tools"
    shutil.copytree(tools.LIBRARY, library)
    monkeypatch.setattr(tools, "LIBRARY", library)
    (library / "shot-ext").mkdir()
    (library / "shot-ext" / "index.ts").write_text("// shot as a harness tool\n", encoding="utf-8")
    (library / "shot-ext" / "tool.toml").write_text(tomli_w.dumps({
        "name": "shot-ext", "kind": "harness", "description": "shot, as a harness tool", "entry": "index.ts",
        "files": ["index.ts"]}), encoding="utf-8")
    source = tmp_path / "brain-pi"
    source.mkdir()
    (source / "index.ts").write_text("// brain_search\n", encoding="utf-8")
    (library / "brain").mkdir(exist_ok=True)
    (library / "brain" / "tool.toml").write_text(tomli_w.dumps({
        "name": "brain", "kind": "harness", "description": "the brain's tools", "entry": "index.ts", "brain": True,
        "source": str(source), "repo": str(TESTS / "stub_brain")}), encoding="utf-8")
    return library


def test_the_same_ability_as_a_script_or_a_harness_tool_lands_in_different_places(tmp_path, library):
    script, harness = tmp_path / "script", tmp_path / "harness"
    trials.prepare_folder(script, "threejs-voxel", "one-session", ["shot"])
    built = trials.prepare_folder(harness, "threejs-voxel", "one-session", ["shot-ext"])

    assert (script / "workspace" / "shot.mjs").is_file() and not (harness / "workspace" / "shot.mjs").exists()
    assert not list((harness / "workspace").rglob("index.ts"))  # a harness tool is not in the workspace
    assert [t["kind"] for t in built["harness"]] == ["harness"]
    copies = json.loads((harness / trials.COPIES).read_text(encoding="utf-8"))
    assert copies["tools"]["shot-ext"] == {"path": "tools/shot-ext", "kind": "harness",
                                           "hash": tools.tree_hash(harness / "tools" / "shot-ext")}
    assert json.loads((script / trials.COPIES).read_text(encoding="utf-8"))["tools"]["shot"]["kind"] == "script"


def test_two_arms_of_one_experiment_differ_only_in_tool_kind(served, library):
    store = served
    ids = [trials.enqueue(store, "threejs-voxel", "fake-9b", ticked=t) for t in (["shot"], ["shot-ext"])]
    worker.drain(store, probe=FakeProbe())
    records = [manifest.load(store, i)["trial"] for i in ids]
    folders = [config.trial_dir(i) for i in ids]
    assert [store.run(i)["status"] for i in ids] == ["done", "done"]

    # each record names its arm's tool, its kind and its hash
    script, harness = (r["copies"]["tools"] for r in records)
    assert script == {"shot": {"path": "tools/shot", "kind": "script",
                               "hash": tools.tree_hash(folders[0] / "tools" / "shot")}}
    assert harness == {"shot-ext": {"path": "tools/shot-ext", "kind": "harness",
                                    "hash": tools.tree_hash(folders[1] / "tools" / "shot-ext")}}
    assert script["shot"]["hash"] != harness["shot-ext"]["hash"]

    # and nothing else differs: the tools, the agent folder (it holds the extension) and the folder itself aside
    def rest(record):
        copies = {k: v for k, v in record["copies"].items() if k not in ("tools", "agent")}
        arm = {k: v for k, v in record["arm"].items() if k != "tools"}
        skip = ("folder", "copies", "arm", "server_run")  # the server run is another run in each
        return {**{k: v for k, v in record.items() if k not in skip}, "copies": copies,
                "arm": arm}

    assert rest(records[0]) == rest(records[1])
    a, b = (store.run(i) for i in ids)
    assert {k: a[k] for k in ("model_id", "server_id", "ctx")} == {k: b[k] for k in ("model_id", "server_id", "ctx")}
    assert {**a["config"], "arm": None} == {**b["config"], "arm": None}


def test_a_harness_tool_trial_keeps_its_kind_and_hash_and_the_extension_is_in_the_agent_folder(served, library):
    store = served
    run_id = trials.enqueue(store, "threejs-voxel", "fake-9b", ticked=["shot-ext"])
    worker.drain(store, probe=FakeProbe())
    assert store.run(run_id)["status"] == "done", store.run(run_id)["error"]
    folder = config.trial_dir(run_id)
    assert (folder / "agent" / "extensions" / "shot-ext" / "index.ts").is_file()
    record = manifest.load(store, run_id)["trial"]
    assert record["copies"]["tools"]["shot-ext"]["kind"] == "harness"
    assert record["copies"]["tools"]["shot-ext"]["hash"] == tools.tree_hash(folder / "tools" / "shot-ext")
    isolation = json.loads((folder / "isolation.json").read_text(encoding="utf-8"))
    assert [h["name"] for h in isolation["harness"]] == ["shot-ext"] and isolation["brain_home"] is None


def test_a_brain_tool_trial_runs_on_a_fake_brain_and_records_the_sources_hash(served, library):
    store = served
    run_id = trials.enqueue(store, "threejs-voxel", "fake-9b", ticked=["brain"])
    worker.drain(store, probe=FakeProbe())
    assert store.run(run_id)["status"] == "done", store.run(run_id)["error"]
    folder = config.trial_dir(run_id)
    isolation = json.loads((folder / "isolation.json").read_text(encoding="utf-8"))
    assert isolation["brain_home"] == str(folder / "brain-home") and (folder / "brain-home").is_dir()
    config_toml = (folder / "brain-home" / "config.toml").read_text(encoding="utf-8")  # no server of the owner's
    assert "8080" not in config_toml and "8081" not in config_toml and "embed_endpoint" in config_toml
    seeded = [json.loads(x)["argv"] for x in
              (folder / "brain-home" / "stub-brain.jsonl").read_text(encoding="utf-8").splitlines()]
    assert seeded[0] == ["init"] and ["remember", ti.SEED_NOTES[0]] in seeded
    assert isolation["env"]["PYTHONDONTWRITEBYTECODE"] == "1"
    source = library.parent / "brain-pi"
    assert not (folder / "agent" / "extensions").exists()  # read in place, never copied
    assert isolation["harness"] == [{"name": "brain", "entry": str(source / "index.ts"),
                                     "hash": tools.tree_hash(source, tools.SOURCE_SKIP)}]
    copies = manifest.load(store, run_id)["trial"]["copies"]["tools"]["brain"]
    assert copies["kind"] == "harness" and copies["source_hash"] == tools.tree_hash(source, tools.SOURCE_SKIP)
    assert tools.tree_hash(source, tools.SOURCE_SKIP) == tools.load("brain")["source_hash"]


def test_a_brain_tool_trial_whose_source_is_missing_is_refused_and_the_brain_is_not_a_default_tool(served, library,
                                                                                               tmp_path):
    store = served
    shutil.rmtree(tmp_path / "brain-pi")
    run_id = trials.enqueue(store, "threejs-voxel", "fake-9b", ticked=["brain"])
    worker.drain(store, probe=FakeProbe())
    run = store.run(run_id)
    assert run["status"] == "failed" and "not there" in run["error"]
    defaults = trials.default_tools(briefs.load("threejs-voxel"), workflows.load("one-session"))
    assert not {"brain", "shot-ext"} & set(defaults)


# ticket 34: the time limit and the network soft-off


def set_workflow_limit(seconds):
    workflows.load("one-session")  # seeds the library's copy into the home
    path = workflows.folder("one-session") / workflows.FILE
    path.write_text(path.read_text(encoding="utf-8").replace("time_limit_s = 7200", f"time_limit_s = {seconds}"),
                    encoding="utf-8")


def test_the_time_limit_stops_an_idle_agent_the_gate_judges_what_exists_and_the_reason_is_time(served, monkeypatch):
    store = served
    assert workflows.load("one-session")["time_limit_s"] == 7200  # the default: 2 h
    set_workflow_limit(3)
    monkeypatch.setenv("STUB_OMP_HOLD", "120")  # the stub, like omp in run 298, finishes its work and then just sits
    run_id = trials.enqueue(store, "threejs-voxel", "fake-9b", ticked=[])
    assert store.run(run_id)["config"]["time_limit_s"] == 3
    started = time.monotonic()
    assert worker.drain(store, probe=FakeProbe())[0] == [run_id]
    assert time.monotonic() - started < 60
    run = store.run(run_id)
    assert run["status"] == "done" and run["error"] is None  # counts as finished, whatever omp's exit code was
    assert run["result"]["end"] == "time" and run["result"]["time_limit_s"] == 3
    folder = config.trial_dir(run_id)
    state = json.loads((folder / "trial.json").read_text(encoding="utf-8"))
    assert state["status"] == "done" and state["end"] == "time"
    assert manifest.load(store, run_id)["run"]["status"] == "done"
    # the gate runs on what the agent left
    resolved = {"checks": [{"id": "hello", "kind": "command_runs", "level": "fail", "values": {
        "command": 'python -c "import pathlib, sys; sys.exit(0 if pathlib.Path(\'hello.txt\').exists() else 1)"'}}]}
    assert gates.replay(resolved, folder)["ok"] is True



def test_a_queued_trial_keeps_the_limit_it_was_queued_with(served, monkeypatch):
    store = served
    set_workflow_limit(3)
    monkeypatch.setenv("STUB_OMP_HOLD", "120")
    run_id = trials.enqueue(store, "threejs-voxel", "fake-9b", ticked=[])
    set_workflow_limit(0)  # the workflow is edited after queueing: the queued trial still has its 3 s
    started = time.monotonic()
    assert worker.drain(store, probe=FakeProbe())[0] == [run_id]
    assert time.monotonic() - started < 60 and store.run(run_id)["result"]["end"] == "time"


def test_a_trial_without_a_limit_is_not_cut(served, monkeypatch):
    store = served
    set_workflow_limit(0)
    run_id = trials.enqueue(store, "threejs-voxel", "fake-9b", ticked=[])
    assert worker.drain(store, probe=FakeProbe())[0] == [run_id]
    assert store.run(run_id)["result"]["end"] == "done"


def test_a_workflows_time_limit_is_whole_seconds():
    base = {"name": "w", "steps": [{"name": "s", "kind": "omp-session", "goal": "g"}]}
    workflows.validate({**base, "time_limit_s": 0})
    for bad in (-1, 1.5, "2h", True):
        with pytest.raises(ValueError, match="time_limit_s"):
            workflows.validate({**base, "time_limit_s": bad})


@pytest.fixture
def decoy():
    """A server on a free port standing in for the brain's (:8080) and freellmapi: counts what reaches it. Never the
    real servers."""
    hits = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *a):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/", hits
    server.shutdown()
    server.server_close()


def test_network_is_soft_off_an_outside_host_and_a_local_server_are_blocked_and_logged(served, decoy, monkeypatch):
    store = served
    url, hits = decoy
    monkeypatch.setenv("STUB_OMP_REACH", f"PROXY,http://example.invalid/page,{url}brain")
    run_id = trials.enqueue(store, "threejs-voxel", "fake-9b", ticked=[])
    assert store.run(run_id)["config"]["network"] is False
    assert worker.drain(store, probe=FakeProbe())[0] == [run_id]
    assert store.run(run_id)["status"] == "done"
    folder = config.trial_dir(run_id)
    reached = json.loads((folder / "sessions" / "reach.json").read_text(encoding="utf-8"))
    request_proxy = next(iter(reached))
    assert isinstance(reached[request_proxy], int) and reached[request_proxy] != 403  # the fake has no /models: 404
    assert reached["http://example.invalid/page"] == 403 and reached[f"{url}brain"] == 403
    assert hits == []  # nothing arrived at the local server
    logged = [(r["method"], r["target"]) for r in proxy.read_log(folder / proxy.NETWORK_FILE)]
    assert logged == [("GET", "http://example.invalid/page"), ("GET", f"{url}brain")]
    state = json.loads((folder / "trial.json").read_text(encoding="utf-8"))
    isolation = json.loads((folder / "isolation.json").read_text(encoding="utf-8"))
    assert state["network"] is isolation["network"] is False
    assert manifest.load(store, run_id)["trial"]["network_mark"] == "soft-off"


def test_a_brief_with_network_on_gives_trials_marked_network_on_and_an_arm_can_flip_it(served, decoy, monkeypatch):
    store = served
    url, hits = decoy
    briefs.load("threejs-voxel")  # seeds the library's copy
    path = briefs.root() / "threejs-voxel" / "brief.toml"
    path.write_text(path.read_text(encoding="utf-8").replace("network = false", "network = true"), encoding="utf-8")
    on = trials.enqueue(store, "threejs-voxel", "fake-9b", ticked=[])
    flipped = trials.enqueue(store, "threejs-voxel", "fake-9b", ticked=[], changes={"network": False})
    assert [store.run(i)["config"]["network"] for i in (on, flipped)] == [True, False]
    assert store.run(on)["config"]["arm"]["changes"] == {} and store.run(flipped)["config"]["arm"]["changes"] == {
        "network": False}
    with pytest.raises(RunError, match="true or false"):
        trials.enqueue(store, "threejs-voxel", "fake-9b", changes={"network": "yes"})

    monkeypatch.setenv("STUB_OMP_REACH", f"{url}brain")
    assert worker.drain(store, probe=FakeProbe())[0] == [on, flipped]
    reached = [json.loads((config.trial_dir(i) / "sessions" / "reach.json").read_text(encoding="utf-8"))
               for i in (on, flipped)]
    assert reached[0] == {f"{url}brain": 200} and reached[1] == {f"{url}brain": 403}
    assert hits == ["/brain"]  # only the network-on trial got through
    assert not (config.trial_dir(on) / proxy.NETWORK_FILE).exists()
    state = json.loads((config.trial_dir(on) / "trial.json").read_text(encoding="utf-8"))
    assert state["network"] is True and manifest.load(store, on)["trial"]["network_mark"] == "on"

    # the other way: a brief with network off, an arm that turns it on
    path.write_text(path.read_text(encoding="utf-8").replace("network = true", "network = false"), encoding="utf-8")
    arm_on = trials.enqueue(store, "threejs-voxel", "fake-9b", ticked=[], changes={"network": True})
    assert store.run(arm_on)["config"]["network"] is True


# The proxy variables with the real omp (ticket 34): does omp (Bun) honour them, and what does NO_PROXY's port do for
# omp's own requests and for the programs its bash tool starts (curl, node)? Gated on MODELBENCH_OMP like the proof
# above; the fake server plays the model, a decoy on another 127.0.0.1 port stands in for the brain's :8080.
# Found with omp 19 on Windows, Node 24, curl: omp (Bun) and Node honour a host:port NO_PROXY (the decoy on the same
# address and another port is refused, the request proxy reached); curl ignores the port, so it sends even the request
# proxy through the deny proxy (refused: stricter, still safe). Node's fetch needs NODE_USE_ENV_PROXY=1 to use the
# variables at all (without it the decoy was reached).

PROBE = "TRIAL34-NETWORK-PROBE"


def node_fetch(url, out):
    return ("node -e \"fetch('" + url + "').then(r => require('fs').writeFileSync('" + out + "', String(r.status)))"
            ".catch(e => require('fs').writeFileSync('" + out + "', 'ERR ' + e.message))\"")


@pytest.mark.skipif(not OMP, reason="runs the real omp: set MODELBENCH_OMP to omp.exe")
def test_proof_omp_reaches_its_proxy_and_a_local_server_is_refused_from_its_bash_tool(store, free_port, tmp_path,
                                                                                     no_other_servers, decoy):
    url, hits = decoy
    script = tmp_path / "script.json"
    script.write_text("{}", encoding="utf-8")  # read per request: the commands are written once the proxy has a port
    store.add_model("9b", "D:/models/x/Qwen3.5-9B-Q4_K_M.gguf", ctx=8192)
    store.add_server("fake-llama", "llamacpp", FAKE, port=free_port,
                     flags=["--mode", "llamacpp", "--load-seconds", "0.1", "--script", str(script), "--ttft-ms", "5",
                            "--itl-ms", "2"])
    built = trials.prepare_folder(tmp_path / "trial", "deep-game", "one-session", [])
    trial = Trial(store.path, "proof34-network", "fake-llama", "9b", built["workspace"], OMP,
                  folder=tmp_path / "trial", probe=FakeProbe())  # network soft-off, the default
    trial.start(timeout=30)
    try:
        own = trial.proxy.root + "/v1/models"
        commands = [f'curl -s -o NUL -w "%{{http_code}}" {url}via-curl > curl.txt',
                    node_fetch(url + "via-node", "node.txt"),
                    f'curl -s -o NUL -w "%{{http_code}}" {own} > curl-proxy.txt', node_fetch(own, "node-proxy.txt")]
        script.write_text(json.dumps({PROBE: [{"calls": [["bash", {"command": c}]]} for c in commands] +
                                      [{"content": "done"}]}), encoding="utf-8")
        argv = trial.goal_argv(f"{PROBE}: run the commands", system_prompt=built["system_prompt"])
        term = trial_terminal.Terminal(argv, built["workspace"], tmp_path / "trial" / "term", env=trial.env)
        ws = built["workspace"]
        names = ("curl.txt", "node.txt", "curl-proxy.txt", "node-proxy.txt")
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline and not all((ws / n).exists() for n in names):
            time.sleep(0.5)
        term.stop()
    finally:
        trial.stop()
    rows = proxy.read_log(tmp_path / "trial" / proxy.FILE)
    assert rows, "omp's model request did not reach the request proxy"  # (a) not refused by the deny proxy
    assert all(r["status"] == 200 for r in rows)
    refused = [r["target"] for r in proxy.read_log(tmp_path / "trial" / proxy.NETWORK_FILE)]
    found = {n: (ws / n).read_text(encoding="utf-8", errors="replace") for n in names if (ws / n).exists()}
    print("PROOF34", json.dumps({"requests": len(rows), "refused": refused, "decoy_hits": hits, "bash": found}))
    assert hits == []  # (b) the local server was not reached, by curl or by node
    assert any("via-curl" in t for t in refused) and url.split("//")[1].rstrip("/") in refused  # node: a CONNECT
    assert found["curl.txt"] == "403" and found["node.txt"].startswith("ERR")  # curl: refused; node: the tunnel is
    assert found["node-proxy.txt"] == "404"  # node reaches the request proxy (the fake has no /models)
    assert found["curl-proxy.txt"] == "403"  # curl ignores the port in NO_PROXY: it is refused there too, which is
    # stricter and safe (the alternative reading, a host-only exception, would have opened all of 127.0.0.1)



# ---- the gate at the end of a trial, stats, intervened trials (ticket 23) ----

def evidence_collector(frame, **data):
    """A stand-in for the web collector: evidence of a page whose last frame is the fixture `frame`."""
    from PIL import Image

    def collect(resolved, workspace, out):
        out.mkdir(parents=True, exist_ok=True)
        start = Image.open(TESTS / "fixtures" / "gates" / frame).convert("RGB")
        moved = start.copy()
        moved.paste((255, 255, 255), (100, 200, 400, 500))
        start.save(out / "start.png")
        moved.save(out / "after_input.png")
        evidence = {"loaded": True, "console_errors": [], "draw_calls": 9, **data,
                    "frames": {"start": "start.png", "after_input": "after_input.png"}}
        (out / "evidence.json").write_text(json.dumps(evidence), encoding="utf-8")
        return out
    return collect


def test_a_finished_trial_runs_its_gate_on_what_exists_and_stores_verdict_and_levels(served, monkeypatch):
    store = served
    monkeypatch.setattr(trials, "collect_evidence", evidence_collector("healthy.png"))
    run_id = trials.enqueue(store, "threejs-voxel", "fake-9b", ticked=[])
    assert worker.drain(store, probe=FakeProbe())[0] == [run_id]
    run = store.run(run_id)
    assert run["status"] == "done"
    gate = run["result"]["gate"]
    assert gate["ok"] is True and "error" not in gate
    by_id = {c["id"]: c for c in gate["checks"]}
    assert by_id["web-game.draw_calls"]["level"] == "fail" and by_id["web-game.scene_not_flat"]["level"] == "warn"
    assert all(c["ok"] for c in by_id.values())
    folder = config.trial_dir(run_id)
    assert json.loads((folder / "verdict.json").read_text(encoding="utf-8")) == gate  # kept with the trial
    assert (folder / "gate" / "evidence.json").exists()  # the evidence a replay reads later
    assert gates.replay(json.loads((folder / "gate.json").read_text(encoding="utf-8")), folder)["ok"] is True
    stats = run["result"]["stats"]  # the stub omp writes no session of omp's kind: no turns, not an error
    assert "turns" not in stats and stats["proxy"]["requests"] == 1 and stats["gate"]["ok"] is True
    assert stats["gate"]["checks"]["web-game.draw_calls"]["level"] == "fail"
    assert json.loads((folder / "stats.json").read_text(encoding="utf-8")) == stats
    assert manifest.load(store, run_id)["run"]["status"] == "done"


def test_a_trial_ended_by_its_time_limit_is_judged_and_a_failing_gate_is_a_verdict_not_a_failed_trial(served,
                                                                                                      monkeypatch):
    store = served
    set_workflow_limit(3)
    monkeypatch.setenv("STUB_OMP_HOLD", "120")
    monkeypatch.setattr(trials, "collect_evidence", evidence_collector("sky-only.png", draw_calls=0))
    run_id = trials.enqueue(store, "threejs-voxel", "fake-9b", ticked=[])
    assert worker.drain(store, probe=FakeProbe())[0] == [run_id]
    run = store.run(run_id)
    assert run["status"] == "done" and run["result"]["end"] == "time"
    gate = run["result"]["gate"]
    assert gate["ok"] is False
    assert {c["id"] for c in gate["checks"] if not c["ok"] and c["level"] == "fail"} >= {
        "web-game.draw_calls", "web-game.scene_not_sky"}


def test_a_collector_that_cannot_run_leaves_the_verdict_open_and_the_trial_done(served, monkeypatch):
    store = served

    def broken(resolved, workspace, out):
        raise RuntimeError("the web collector did not run: node is missing")
    monkeypatch.setattr(trials, "collect_evidence", broken)
    run_id = trials.enqueue(store, "threejs-voxel", "fake-9b", ticked=[])
    worker.drain(store, probe=FakeProbe())
    run = store.run(run_id)
    assert run["status"] == "done" and run["error"] is None
    assert run["result"]["gate"] == {"ok": None, "error": "the web collector did not run: node is missing",
                                     "checks": []}


def test_a_program_gate_judges_the_workspace_without_the_web_collector(tmp_path, monkeypatch):
    def never(*args):
        raise AssertionError("a program gate needs no browser")
    monkeypatch.setattr(trials, "collect_evidence", never)
    (tmp_path / "workspace").mkdir()
    (tmp_path / "workspace" / "hello.txt").write_text("hi", encoding="utf-8")
    command = 'python -c "import pathlib, sys; sys.exit(0 if pathlib.Path(\'hello.txt\').exists() else 1)"'
    gate = {"name": "g", "version": 1, "builds_on": [], "checks": [
        {"id": "g.hello", "gate": "g", "check": "hello", "kind": "command_runs", "level": "fail", "values": {
            "command": command}, "source": "g@1"}]}
    (tmp_path / "gate.json").write_text(json.dumps(gate), encoding="utf-8")
    result = trials.run_gate(tmp_path)
    assert result["ok"] is True and [c["id"] for c in result["checks"]] == ["g.hello"]


def intervened_trial(store, count, **result):
    run_id = store.new_run("trial", status="done", started_at=time.time())
    store.update_run(run_id, result={"intervened": count, **result})
    return run_id


def test_an_intervened_trial_stays_out_of_a_comparison_until_the_owner_adds_it(store):
    clean, typed, other = intervened_trial(store, 0), intervened_trial(store, 2), intervened_trial(store, 0)
    assert trials.comparable(store, [clean, typed, other]) == [clean, other]
    assert trials.is_intervened(store.run(typed)) and not trials.is_intervened(store.run(clean))
    trials.add_intervened(store, typed)
    assert trials.comparable(store, [clean, typed, other]) == [clean, typed, other]
    assert not trials.is_intervened(store.run(typed))
    assert store.run(typed)["result"]["intervened"] == 2  # the record still says it was typed into
    assert store.run(typed)["result"]["intervened_added"]  # and when the owner added it
    with pytest.raises(RunError, match="not intervened"):
        trials.add_intervened(store, clean)


def test_a_trial_the_owner_typed_into_is_marked_at_its_end_and_left_out(served, monkeypatch):
    store = served
    monkeypatch.setattr(trial_terminal, "intervened", lambda folder: [{"time": "t", "text": "hello"}])
    run_id = trials.enqueue(store, "threejs-voxel", "fake-9b", ticked=[])
    worker.drain(store, probe=FakeProbe())
    assert store.run(run_id)["result"]["intervened"] == 1
    assert trials.comparable(store, [run_id]) == []


def test_a_trial_end_that_cannot_store_its_stats_or_manifest_still_ends_the_run_and_the_queue_goes_on(served,
                                                                                                    monkeypatch):
    store = served

    def broken(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(trial_stats, "collect", broken)
    real = manifest.record
    monkeypatch.setattr(manifest, "record",
                        lambda s, rid: broken() if s.run(rid)["kind"] == "trial" and s.run(rid)["status"] == "done"
                        else real(s, rid))
    first = trials.enqueue(store, "threejs-voxel", "fake-9b", ticked=[])
    second = trials.enqueue(store, "threejs-voxel", "fake-9b", ticked=[])
    assert worker.drain(store, probe=FakeProbe())[0] == [first, second]
    for run_id in (first, second):
        run = store.run(run_id)
        assert run["status"] == "done" and run["error"] is None
        assert run["result"]["stats_error"] == "OSError: disk full" and "gate" in run["result"]


def test_the_gate_runs_after_omp_and_the_trials_server_have_stopped(served, monkeypatch):
    store = served
    seen = {}

    def collect(resolved, workspace, out):
        folder = out.parent
        state = json.loads((folder / "trial.json").read_text(encoding="utf-8"))
        seen["trial"] = state["status"]
        seen["server"] = store.run(state["server_run"])["status"]
        seen["terminal_alive"] = trial_terminal.get(folder.name).alive
        return evidence_collector("healthy.png")(resolved, workspace, out)
    monkeypatch.setattr(trials, "collect_evidence", collect)
    run_id = trials.enqueue(store, "threejs-voxel", "fake-9b", ticked=[])
    worker.drain(store, probe=FakeProbe())
    assert store.run(run_id)["result"]["gate"]["ok"] is True
    assert seen == {"trial": "done", "server": "done", "terminal_alive": False}


def test_a_trial_records_its_process_cap_and_an_omp_over_it_is_killed_and_recorded(served, monkeypatch):
    store = served
    ok = trials.enqueue(store, "threejs-voxel", "fake-9b")
    worker.drain(store, probe=FakeProbe())
    limits = store.run(ok)["result"]["process_limits"]
    assert limits["cap_bytes"] >= process_limits.MIN_CAP and limits["kills"] == []

    store.set_setting("process_cap_mib", "1")  # the stub's Python is far over 1 MiB
    monkeypatch.setenv("STUB_OMP_HOLD", "30")
    run_id = trials.enqueue(store, "threejs-voxel", "fake-9b")
    worker.drain(store, probe=FakeProbe())
    run = store.run(run_id)
    limits = run["result"]["process_limits"]
    assert limits["cap_bytes"] == 1 << 20
    assert limits["kills"] and {k["reason"] for k in limits["kills"]} <= {"memory cap", "trial ended"}
    assert any(k["reason"] == "memory cap" and k["memory_bytes"] > 1 << 20 for k in limits["kills"])
    assert run["status"] == "failed" and "memory cap" in run["error"]


def test_ending_a_trial_kills_what_omp_left_running_and_records_it(served, monkeypatch, tmp_path):
    store = served
    pid_file = tmp_path / "grandchild.pid"
    monkeypatch.setenv("STUB_OMP_GRANDCHILD", str(pid_file))
    monkeypatch.setenv("STUB_OMP_HOLD", "60")  # omp is still running, with its child, when the owner ends the trial
    run_id = trials.enqueue(store, "threejs-voxel", "fake-9b")

    def cancel_when_the_child_runs():
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and not pid_file.exists():
            time.sleep(0.1)
        with Store(store.path) as other:
            worker.cancel(other, run_id)
    threading.Thread(target=cancel_when_the_child_runs, daemon=True).start()
    worker.drain(store, probe=FakeProbe())
    assert store.run(run_id)["status"] == "cancelled"
    grandchild = int(pid_file.read_text(encoding="utf-8"))
    deadline = time.monotonic() + 10
    while psutil.pid_exists(grandchild) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not psutil.pid_exists(grandchild)
    run = store.run(run_id)
    kills = run["result"]["process_limits"]["kills"]
    assert grandchild in {k["pid"] for k in kills} and {k["reason"] for k in kills} == {"trial ended"}
    logged = [json.loads(line) for line in
              (config.trial_dir(run_id) / trials.LIMITS_LOG).read_text(encoding="utf-8").splitlines()]
    assert grandchild in {k["pid"] for k in logged}


def test_a_trial_on_a_pc_with_no_memory_room_is_refused_with_the_reason(served, monkeypatch):
    store = served
    monkeypatch.setattr(process_limits, "commit", lambda: (48 << 30, 47 << 30))
    run_id = trials.enqueue(store, "threejs-voxel", "fake-9b")
    worker.drain(store, probe=FakeProbe())
    run = store.run(run_id)
    assert run["status"] == "failed" and "near 85 % RAM" in run["error"]


def test_a_failing_close_of_the_limits_is_recorded_and_the_trial_still_ends(served, monkeypatch):
    store = served

    def broken(self):
        raise OSError("handle gone")

    monkeypatch.setattr(process_limits.ProcessLimits, "close", broken)
    run_id = trials.enqueue(store, "threejs-voxel", "fake-9b")
    worker.drain(store, probe=FakeProbe())
    run = store.run(run_id)
    assert run["status"] == "done" and "handle gone" in run["result"]["process_limits_error"]
