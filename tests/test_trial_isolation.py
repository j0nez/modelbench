"""Trial isolation (benchmarking ticket 19): a trial's own omp agent folder, the environment omp starts in, what the
trial records about the settings it ran with, and the proof on the fake server."""

import hashlib
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import httpx
import psutil
import pytest
import tomli_w
import yaml
from conftest import FAKE, TESTS, FakeProbe
from nicegui.testing import user_simulation

from modelbench import config, proxy, telemetry, trial_terminal, ui
from modelbench import trial_isolation as ti
from modelbench.ui import system

PROXY = "http://127.0.0.1:50123"
STUB_OMP = TESTS / "stub_omp.py"
# Stand-ins for the owner's protected folders, set as this module's [machine] settings (a local.toml of its own)
PRIVATE, BRAIN = "D:/brain-data", "D:/brain"
RESTRICTED = ["D:/research", "D:/omp"]


@pytest.fixture(autouse=True)
def protected(local_toml):
    local_toml({"machine": {"private_dirs": [PRIVATE], "off_limits": [PRIVATE, BRAIN], "restricted_dirs": RESTRICTED}})


def test_a_trials_agent_folder_holds_exactly_the_template_plus_the_arms_changes(tmp_path):
    agent = ti.write_agent_folder(tmp_path / "t1", PROXY, "qwen-9b", ctx=32768,
                                  changes={"composer": {"predictions": True}, "compaction": {"enabled": True}})

    assert sorted(p.name for p in agent.iterdir()) == ["config.yml", "models.yml"]  # no auth.json
    written = yaml.safe_load((agent / "config.yml").read_text(encoding="utf-8"))
    expected = ti.template()
    expected["composer"]["predictions"] = True
    expected["compaction"]["enabled"] = True
    expected["modelRoles"] = {"default": "modelbench-trial/qwen-9b"}
    assert written == expected
    assert ti.template()["composer"] == {"predictions": False}  # the template itself: predictions off (F098)

    models = yaml.safe_load((agent / "models.yml").read_text(encoding="utf-8"))
    assert list(models["providers"]) == ["modelbench-trial"]
    provider = models["providers"]["modelbench-trial"]
    assert provider["baseUrl"] == PROXY + "/v1"
    assert provider["auth"] == "none"
    assert [(m["id"], m["contextWindow"]) for m in provider["models"]] == [("qwen-9b", 32768)]


def test_every_trials_config_restricts_the_protected_folders_and_an_arm_cannot_drop_one(tmp_path):
    agent = ti.write_agent_folder(tmp_path / "t1", PROXY, "m", ctx=4096,
                                  changes={"tools": {"restrictedFolders": ["D:/also"]}})
    written = yaml.safe_load((agent / "config.yml").read_text(encoding="utf-8"))
    assert written["tools"]["restrictedFolders"] == ["D:/also", PRIVATE, BRAIN, *RESTRICTED]
    assert written["tools"]["approvalMode"] == "yolo"
    assert ti.template()["tools"]["restrictedFolders"] == [PRIVATE, BRAIN, *RESTRICTED]


def test_the_agent_folder_loads_no_extension_or_skill_from_the_brain_or_the_owners_config(tmp_path):
    agent = ti.write_agent_folder(tmp_path / "t1", PROXY, "qwen-9b", ctx=8192)
    written = yaml.safe_load((agent / "config.yml").read_text(encoding="utf-8"))
    assert written["extensions"] == []
    assert written["skills"]["customDirectories"] == []
    assert not any(written["skills"][k] for k in ("enableAgentsUser", "enablePiUser", "enableClaudeUser"))
    assert written["enabledProviders"] == []  # no foreign user-level source (Claude, Codex, ...) opted in
    assert {"llama.cpp", "ollama", "claude"} <= set(written["disabledProviders"])  # :8080 is the brain's server
    text = (agent / "config.yml").read_text(encoding="utf-8").lower()
    assert "brain-pi" not in text and "agent-config" not in text

    # Brain tools stay off until ticket 36 adds them to a trial: an arm cannot bring them in through settings
    for changes in ({"extensions": ["D:/brain/brain-pi/index.ts"]},
                    {"skills": {"customDirectories": ["D:/brain/brain-pi/skills"]}},
                    {"skills": {"enableAgentsUser": True}},
                    {"enabledProviders": ["claude"]},
                    {"disabledProviders": []}):
        with pytest.raises(ti.Refused, match="ticket 36|outside the trial"):
            ti.write_agent_folder(tmp_path / "t2", PROXY, "qwen-9b", ctx=8192, changes=changes)
    assert not (tmp_path / "t2" / "agent" / "config.yml").exists()


def test_a_workspace_with_its_own_omp_or_claude_settings_is_reported(tmp_path):
    clean = tmp_path / "clean"
    (clean / ".git").mkdir(parents=True)
    (clean / ".omp").mkdir()  # an empty .omp/ contributes nothing to omp
    assert ti.check_workspace(clean) == []

    ws = tmp_path / "ws"
    (ws / ".git").mkdir(parents=True)
    (ws / ".omp").mkdir()
    (ws / ".omp" / "config.yml").write_text("compaction: {enabled: true}\n", encoding="utf-8")
    (ws / ".claude").mkdir()
    (ws / ".claude" / "settings.json").write_text("{}", encoding="utf-8")
    found = ti.check_workspace(ws)
    assert [(f["path"], f["what"]) for f in found] == [
        (str(ws / ".omp"), "the workspace's own omp folder (project settings, context, skills)"),
        (str(ws / ".claude" / "settings.json"), "Claude settings in the workspace"),
    ]

    # Without its own repository root, omp walks up from the workspace for AGENTS.md and CLAUDE.md
    (tmp_path / "AGENTS.md").write_text("rules of the folder above\n", encoding="utf-8")
    loose = tmp_path / "loose"
    loose.mkdir()
    assert [(f["path"], f["what"]) for f in ti.check_workspace(loose)] == [
        (str(tmp_path / "AGENTS.md"), "a context file above the workspace (it is not a repository root)")]

    with pytest.raises(ti.Refused, match="brain"):
        ti.check_workspace("D:/brain-data/somewhere")


def test_omp_starts_with_the_trials_folders_and_none_of_the_owners_variables(tmp_path):
    owner = {"PATH": "C:/Windows", "PI_CODING_AGENT_DIR": "D:/brain-data/omp/agent", "OMP_PROFILE": "work",
             "PI_CONFIG_DIR": ".omp", "PI_CONFIG_FILES": "D:/x.yml", "CLAUDE_CONFIG_DIR": "C:/c", "BRAIN_HOME": "D:/b",
             "OPENAI_API_KEY": "sk-secret", "USERPROFILE": "D:/profiles/owner", "HOME": "D:/profiles/owner"}
    agent = ti.write_agent_folder(tmp_path, PROXY, "m", ctx=4096)
    env, dropped = ti.omp_env(tmp_path, agent, PROXY, base=owner)

    assert env["PI_CODING_AGENT_DIR"] == str(agent)
    home = tmp_path / "home"
    assert env["USERPROFILE"] == env["HOME"] == str(home)  # ~/.omp, ~/.agents, ~/.claude: the trial's own, empty
    assert (home / ".gitconfig").is_file()  # commits in the workspace still have an author
    assert env["PATH"] == "C:/Windows"
    assert sorted(dropped) == ["BRAIN_HOME", "CLAUDE_CONFIG_DIR", "OMP_PROFILE", "OPENAI_API_KEY", "PI_CONFIG_DIR",
                               "PI_CONFIG_FILES"]
    assert not set(dropped) & set(env)
    # omp's implicit local providers are off; were one on, it would find the proxy, never the brain's :8080
    assert {env[k] for k in ("LLAMA_CPP_BASE_URL", "OLLAMA_HOST", "LM_STUDIO_BASE_URL")} <= {PROXY, PROXY + "/v1"}
    # Windows' other profile variables (Node and Bun resolve app data from them) point into the trial's home too
    assert env["APPDATA"] == str(home / "AppData" / "Roaming") and (home / "AppData" / "Roaming").is_dir()
    assert env["LOCALAPPDATA"] == str(home / "AppData" / "Local") and (home / "AppData" / "Local").is_dir()
    assert env["HOMEDRIVE"] + env["HOMEPATH"] == str(home)


def test_the_trial_records_omp_and_the_settings_it_runs_with(tmp_path, monkeypatch):
    ws = tmp_path / "workspace"
    (ws / ".git").mkdir(parents=True)
    (ws / ".claude").mkdir()
    (ws / ".claude" / "settings.json").write_text("{}", encoding="utf-8")
    record, env = ti.prepare(tmp_path, ws, STUB_OMP, PROXY, "qwen-9b", ctx=8192, changes={"todo": {"reminders": True}},
                        base_env={"PATH": "C:/Windows", "PI_CODING_AGENT_DIR": "D:/brain-data/omp"})

    assert record == json.loads((tmp_path / ti.RECORD).read_text(encoding="utf-8"))
    assert record["separated"] is True
    assert record["agent_dir"] == str(tmp_path / "agent") == record["omp_config_path"]
    assert record["omp"]["path"] == str(STUB_OMP)
    assert record["omp"]["version"] == "omp/19.1.1"
    assert record["omp"]["sha256"] == hashlib.sha256(STUB_OMP.read_bytes()).hexdigest()
    assert record["changes"] == {"todo": {"reminders": True}}
    assert record["workspace"] == {"path": str(ws), "found": [
        {"path": str(ws / ".claude" / "settings.json"), "what": "Claude settings in the workspace"}]}
    settings = json.loads((tmp_path / ti.SETTINGS).read_text(encoding="utf-8"))  # omp's effective settings
    assert settings["composer.predictions"]["value"] is False
    assert settings["todo.reminders"]["value"] is True
    assert record["env"]["PI_CODING_AGENT_DIR"] == env["PI_CODING_AGENT_DIR"] == str(tmp_path / "agent")
    assert "PI_CODING_AGENT_DIR" not in record["dropped_env"] and "D:/brain-data/omp" not in env.values()

    # omp reading another folder than the trial's is refused, not recorded as separated
    monkeypatch.setenv("STUB_OMP_PATH", "D:/somewhere/else")
    with pytest.raises(ti.Refused, match="D:/somewhere/else"):
        ti.prepare(tmp_path / "t2", ws, STUB_OMP, PROXY, "qwen-9b", ctx=8192)


@pytest.fixture
def served(store, free_port, tmp_path, no_other_servers):
    """A fake llama-server as a server row, a model, and a workspace that is its own repository root."""
    store.add_model("9b", "D:/models/x/Qwen3.5-9B-Q4_K_M.gguf", ctx=8192)
    record = tmp_path / "server-record.jsonl"
    store.add_server("fake-llama", "llamacpp", FAKE, port=free_port,
                     flags=["--mode", "llamacpp", "--load-seconds", "0.1", "--record", str(record)])
    workspace = tmp_path / "workspace"
    (workspace / ".git").mkdir(parents=True)
    return store, workspace, record


def test_a_trial_starts_its_server_and_omp_reaches_it_through_the_proxy(served, tmp_path):
    store, workspace, record = served
    folder = tmp_path / "trial"
    trial = ti.Trial(store.path, "t1", "fake-llama", "9b", workspace, STUB_OMP, folder=folder, probe=FakeProbe(),
                     flags=["--ttft-ms", "5"])
    trial.start(timeout=20)
    try:
        assert trial.running
        run = store.run(trial.run_id)
        assert run["kind"] == "serve" and run["config"]["trial"] == "t1"  # the trial's server run, linked both ways
        assert run["command"].index("--ttft-ms") > run["command"].index("--mode")  # the trial's flags win
        state = json.loads((folder / "trial.json").read_text(encoding="utf-8"))
        assert state["status"] == "running" and state["server_run"] == trial.run_id

        # what omp sends, where models.yml points it
        models = yaml.safe_load((folder / "agent" / "models.yml").read_text(encoding="utf-8"))
        provider = models["providers"]["modelbench-trial"]
        assert provider["baseUrl"] == trial.proxy.root + "/v1"
        body = {"model": provider["models"][0]["id"], "messages": [{"role": "user", "content": "hi"}]}
        assert httpx.post(provider["baseUrl"] + "/chat/completions", json=body, trust_env=False).status_code == 200
        argv = trial.goal_argv("Build the game in PROMPT.md")
        assert "--no-title" in argv and "--config" not in argv
        assert argv[argv.index("--model") + 1] == "modelbench-trial/9b"
    finally:
        trial.stop()
    logged = proxy.read_log(folder / "requests.jsonl")
    assert [r["received"]["model"] for r in logged] == ["9b"]
    posted = [json.loads(line) for line in record.read_text(encoding="utf-8").splitlines()]
    assert [p["body"]["model"] for p in posted if p.get("path") == "/v1/chat/completions"] == ["9b"]
    assert store.run(trial.run_id)["status"] == "done" and not trial.running
    assert json.loads((folder / "trial.json").read_text(encoding="utf-8"))["status"] == "done"


def test_the_memory_guard_ends_the_trial_as_aborted(served, tmp_path):
    store, workspace, _ = served
    stopped, hot = [], []
    trial = ti.Trial(store.path, "t2", "fake-llama", "9b", workspace, STUB_OMP, folder=tmp_path / "t2",
                     probe=FakeProbe(ram=lambda n, pid: 95.0 if pid and hot else 50.0))
    trial.on_abort(lambda reason: stopped.append(reason))  # the launcher stops omp's terminal here

    def broken(reason):
        raise RuntimeError("the terminal would not stop")
    trial.on_abort(broken)  # a failing callback: the trial still ends, and says what failed
    trial.start(timeout=20)
    hot.append(True)  # RAM climbs while omp works
    assert trial.wait(20)  # ended by the guard, not by a stop from here
    assert not trial.running
    state = json.loads((tmp_path / "t2" / "trial.json").read_text(encoding="utf-8"))
    assert state["status"] == "aborted-memory" and "RAM at 95.0 %" in state["error"]
    assert stopped and "RAM at 95.0 %" in stopped[0]
    assert store.run(trial.run_id)["status"] == "aborted-memory"
    assert state["abort_errors"] == ["broken: RuntimeError: the terminal would not stop"]


def test_a_failing_stop_still_ends_the_trial_and_says_why(served, tmp_path, monkeypatch):
    store, workspace, _ = served
    trial = ti.Trial(store.path, "t3", "fake-llama", "9b", workspace, STUB_OMP, folder=tmp_path / "t3",
                     probe=FakeProbe())
    trial.start(timeout=20)

    def no_room(home):
        raise OSError("disk full")
    monkeypatch.setattr(ti, "keep_natives", no_room)
    trial.stop()  # the natives are a cache: their failure is recorded, not raised
    assert trial.wait(0) and not trial.running
    state = json.loads((tmp_path / "t3" / "trial.json").read_text(encoding="utf-8"))
    assert state["status"] == "done" and state["natives_error"] == "OSError: disk full"

    trial = ti.Trial(store.path, "t4", "fake-llama", "9b", workspace, STUB_OMP, folder=tmp_path / "t4",
                     probe=FakeProbe())
    trial.start(timeout=20)
    real_stop = trial.session.stop
    monkeypatch.setattr(trial.session, "stop", lambda *a: (_ for _ in ()).throw(RuntimeError("store locked")))
    try:
        with pytest.raises(RuntimeError, match="store locked"):
            trial.stop()
        assert trial.wait(0)  # nobody waiting on the trial hangs
        state = json.loads((tmp_path / "t4" / "trial.json").read_text(encoding="utf-8"))
        assert state["status"] == "failed" and state["stop_error"] == "RuntimeError: store locked"
    finally:
        real_stop()


def test_natives_are_hard_linked_and_a_failed_link_is_recorded(tmp_path, monkeypatch):
    src = tmp_path / "src"
    (src / "19.1.1").mkdir(parents=True)
    (src / "19.1.1" / "a.node").write_bytes(b"addon")
    dst = tmp_path / "dst"
    assert ti._hardlink_tree(src, dst) == "linked"
    assert (dst / "19.1.1" / "a.node").read_bytes() == b"addon"
    assert ti._hardlink_tree(src, dst) == "linked"  # already there: nothing to do
    assert ti._hardlink_tree(tmp_path / "nothing", dst) == "none"

    cache = config.home() / ti.NATIVES / "19.1.1"
    cache.mkdir(parents=True)
    (cache / "a.node").write_bytes(b"addon")

    def other_volume(a, b):
        raise OSError("not the same device")
    monkeypatch.setattr(ti.os, "link", other_volume)
    ws = tmp_path / "workspace"
    (ws / ".git").mkdir(parents=True)
    record, _ = ti.prepare(tmp_path / "trial", ws, STUB_OMP, PROXY, "9b", ctx=4096)
    assert record["natives"]["into_trial"] == "not linked (OSError: not the same device): omp extracts its own copy"


def test_older_trials_and_loop_runs_say_their_settings_were_not_separated(tmp_path):
    old = tmp_path / "t-old"  # a trial from the ticket-20 start form: its terminal log, no isolation record
    old.mkdir()
    (old / "terminal.log").write_text("", encoding="utf-8")
    assert ti.separation(old) == {"separated": False, "note": ti.NOT_SEPARATED}
    loop = tmp_path / "loop-run"  # a workflow-loop workspace: run.json from run.ps1
    loop.mkdir()
    (loop / "run.json").write_text(json.dumps({"runner": "workflow-loop", "agent": "omp"}), encoding="utf-8")
    assert ti.separation(loop)["note"] == ti.NOT_SEPARATED
    assert "settings not separated" in ti.NOT_SEPARATED

    new = tmp_path / "t-new"
    new.mkdir()
    (new / ti.RECORD).write_text(json.dumps({"separated": True, "agent_dir": "x"}), encoding="utf-8")
    assert ti.separation(new) == {"separated": True, "note": None, "record": {"separated": True, "agent_dir": "x"}}


def test_the_trial_page_compares_the_trials_settings_with_the_owners_live_config(tmp_path, monkeypatch):
    live = tmp_path / "agent-config" / "config.yml"
    live.parent.mkdir()
    live.write_text("extensions: [D:/brain/brain-pi/index.ts]\ncompaction: {enabled: false}\n"
                    "composer: {shape: box}\ntheme: {dark: dark-tokyo-night}\n", encoding="utf-8")
    monkeypatch.setattr(ti, "live_config", lambda: live)
    agent = ti.write_agent_folder(tmp_path / "t", PROXY, "9b", ctx=4096)
    rows = {r["key"]: (r["trial"], r["live"]) for r in ti.live_diff(agent)}
    assert rows["extensions"] == ([], ["D:/brain/brain-pi/index.ts"])
    assert rows["composer.predictions"] == (False, None)  # not set live: omp's default (on since 19.0.0)
    assert rows["composer.shape"] == (None, "box")
    assert rows["theme.dark"] == (None, "dark-tokyo-night")
    assert "compaction.enabled" not in rows  # the same in both

    live.unlink()
    assert ti.live_diff(agent) is None  # the owner has not moved the live config there

    # the live config is only ever read from outside the owner's brain-data
    monkeypatch.setattr(ti, "live_config", lambda: ti.Path("D:/brain-data/omp/agent/config.yml"))
    with pytest.raises(ti.Refused, match="brain-data"):
        ti.live_diff(agent)


@pytest.mark.anyio
async def test_the_trial_page_shows_the_separation_and_the_difference_from_the_live_config(store, tmp_path,
                                                                                         monkeypatch):
    live = tmp_path / "config.yml"
    live.write_text("extensions: [D:/brain/brain-pi/index.ts]\n", encoding="utf-8")
    monkeypatch.setattr(ti, "live_config", lambda: live)
    config.trial_dir("t-old").mkdir(parents=True)  # a trial from before: no isolation record
    new = config.trial_dir("t-new")
    ti.write_agent_folder(new, PROXY, "9b", ctx=4096)
    (new / ti.RECORD).write_text(json.dumps({"separated": True, "agent_dir": str(new / "agent")}), encoding="utf-8")
    monitor = telemetry.Monitor(probe=lambda: FakeProbe(), every=0.05)
    monkeypatch.setattr(system, "MONITOR", monitor)
    try:
        async with user_simulation(root=ui.root) as user:
            await user.open("/trials/t-old/terminal")
            await user.should_see("settings not separated")
            await user.open("/trials/t-new/terminal")
            await user.should_see("its own omp settings")
            await user.should_see("D:/brain/brain-pi/index.ts")
    finally:
        monitor.stop()




# The proof (ticket 19's first step): the real omp executable on the fake server, through a trial folder. It starts no
# model; it runs only when MODELBENCH_OMP names omp.exe (`$env:MODELBENCH_OMP = 'C:\omp\omp.exe'`), and writes what
# it found to MODELBENCH_PROOF_OUT when that is set.

OMP = os.environ.get("MODELBENCH_OMP")
MARKER = "TRIAL19-PROOF"


def text_of(content):
    if isinstance(content, list):
        return " ".join(p.get("text") or "" for p in content if isinstance(p, dict))
    return content or ""


class Opened:
    """The files omp's process tree holds open, sampled every 20 ms while it runs (psutil, no admin rights): a
    sample, not a trace; Process Monitor's trace is the owner's step."""

    def __init__(self, pid):
        self.pid, self.paths, self.stop = pid, set(), threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while not self.stop.wait(0.02):
            try:
                root = psutil.Process(self.pid)
                tree = [root, *root.children(recursive=True)]
            except psutil.Error:
                return
            for p in tree:
                try:
                    self.paths.update(f.path for f in p.open_files())
                except psutil.Error:
                    pass

    def close(self):
        self.stop.set()
        self.thread.join(5)
        return sorted(self.paths)


OWNER_PROFILE = os.environ.get("USERPROFILE", "")
OWNER_CONFIG = (".omp", ".claude", ".agents", ".agent", "AppData")


def owner_profile_files(files):
    """The paths among `files` under the owner's profile config folders (this test process's USERPROFILE)."""
    roots = [os.path.normcase(os.path.join(OWNER_PROFILE, name)) for name in OWNER_CONFIG] if OWNER_PROFILE else []
    return [f for f in files if any(os.path.normcase(f).startswith(r + os.sep) for r in roots)]


def b122_rows(rows):
    """B122 per run: the requests after the first one (the turn) and whether each shares the turn's prefix."""
    if not rows:
        return {"requests": 0}
    turn = rows[0]["received"]
    out = []
    for row in rows[1:]:
        body = row["received"]
        msgs = body["messages"]
        shared = 0
        for a, b in zip(msgs, turn["messages"], strict=False):
            if a["role"] != b["role"] or text_of(a.get("content")) != text_of(b.get("content")):
                break
            shared += 1
        last = text_of(msgs[-1].get("content"))
        out.append({"utc": row["utc"], "kind": "composer-prediction" if "<composer-prediction>" in last else
                    "title" if "title" in last.lower() or "title" in text_of(msgs[0].get("content")).lower()
                    else "other", "messages": len(msgs), "same_tools": body.get("tools") == turn.get("tools"),
                    "turn_messages_shared": shared, "turn_messages": len(turn["messages"])})
    return {"requests": len(rows), "turn_utc": rows[0]["utc"], "after_turn": out}


@pytest.fixture
def proof_server(store, free_port, tmp_path, no_other_servers):
    script = tmp_path / "script.json"
    script.write_text(json.dumps({MARKER: [{"content": "hello, the task is done"}]}), encoding="utf-8")
    record = tmp_path / "server-record.jsonl"
    store.add_model("9b", "D:/models/x/Qwen3.5-9B-Q4_K_M.gguf", ctx=8192)
    store.add_server("fake-llama", "llamacpp", FAKE, port=free_port,
                     flags=["--mode", "llamacpp", "--load-seconds", "0.1", "--script", str(script), "--ttft-ms", "5",
                            "--itl-ms", "2", "--record", str(record)])
    return store, record


@pytest.mark.skipif(not OMP, reason="the proof runs the real omp: set MODELBENCH_OMP to omp.exe")
@pytest.mark.parametrize("mode", ["print", "interactive"])
@pytest.mark.parametrize("predictions", ["default", "false"])
def test_proof_real_omp_through_a_trial_folder_on_the_fake_server(proof_server, tmp_path, mode, predictions):
    store, record = proof_server
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=workspace, check=True)
    changes = {"composer": {"predictions": None}} if predictions == "default" else {}  # null: omp's own default
    trial = ti.Trial(store.path, f"proof-{mode}-{predictions}", "fake-llama", "9b", workspace, OMP,
                     folder=tmp_path / "trial", probe=FakeProbe(), changes=changes)
    trial.start(timeout=30)
    prompt = f"{MARKER} say hello and stop"
    try:
        argv = [OMP, "--cwd", str(workspace), "--session-dir", str(trial.folder / "sessions"), "--model",
                trial.record["model"], "--no-title"]
        if mode == "print":
            proc = subprocess.Popen([*argv, "-p", prompt], cwd=workspace, env=trial.env, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            opened = Opened(proc.pid)
            out, _ = proc.communicate(timeout=120)
            time.sleep(3)  # anything omp would still send after the turn
            assert "hello, the task is done" in out
        else:
            term = trial_terminal.Terminal([*argv, prompt], workspace, trial.folder / "terminal", env=trial.env)
            opened = Opened(term._proc.pid)
            deadline = time.monotonic() + 60
            while not proxy.read_log(trial.folder / proxy.FILE) and time.monotonic() < deadline:
                time.sleep(0.2)
            time.sleep(8)  # the turn completes; does a request follow it?
            term.stop()
        files = opened.close()
    finally:
        trial.stop()

    rows = proxy.read_log(trial.folder / proxy.FILE)
    # (1) the request reaches the proxy, and the server behind it, with the trial's model
    assert rows and rows[0]["received"]["model"] == "9b"
    posted = [json.loads(line) for line in record.read_text(encoding="utf-8").splitlines()]
    assert any(p.get("body", {}).get("model") == "9b" for p in posted if p.get("path") == "/v1/chat/completions")
    # (2) omp's effective settings are recorded in the trial, read from the trial's own folder
    iso = json.loads((trial.folder / ti.RECORD).read_text(encoding="utf-8"))
    assert iso["omp_config_path"] == str(trial.folder / "agent")
    settings = json.loads((trial.folder / ti.SETTINGS).read_text(encoding="utf-8"))
    assert settings["composer.predictions"]["value"] is (predictions == "default")
    assert settings["extensions"]["value"] == []
    # (3) a sample of the files omp held open: nothing under the owner's brain-data, nor the owner's profile config
    # (~/.omp, ~/.claude, ~/.agents, AppData), which the trial's own USERPROFILE/APPDATA/LOCALAPPDATA replace
    private = [PRIVATE, *config.load(local=config.LOCAL).get("machine", {}).get("private_dirs", [])]  # the owner's too
    assert not [f for f in files if any(os.path.normcase(f).startswith(os.path.normcase(p)) for p in private)]
    assert not owner_profile_files(files)
    # (4) B122
    found = b122_rows(rows)
    predicted = [r for r in found.get("after_turn", []) if r["kind"] == "composer-prediction"]
    if mode == "interactive" and predictions == "default":
        assert len(predicted) == 1 and predicted[0]["turn_messages_shared"] == predicted[0]["turn_messages"]
        assert predicted[0]["same_tools"]
    else:
        assert predicted == []
    if os.environ.get("MODELBENCH_PROOF_OUT"):
        out_file = Path(os.environ["MODELBENCH_PROOF_OUT"])
        with open(out_file, "a", encoding="utf-8") as f:
            f.write(json.dumps({"mode": mode, "predictions": predictions, "omp": iso["omp"], "b122": found,
                                "files_sampled": len(files), "files": files, "brain_data_files": 0,
                                "omp_config_path": iso["omp_config_path"]}) + "\n")


@pytest.fixture
def anyio_backend():
    return "asyncio"



# harness tools and the brain's tools (benchmarking ticket 36)

STUB_BRAIN = TESTS / "stub_brain"  # a `python -m brain` stand-in: init and remember log into BRAIN_HOME


def harness_tool(tmp_path, monkeypatch, name="peek", brain=False, source=None):
    """A harness tool in a library of our own: an extension file, or (`source`) one read in place from outside."""
    from modelbench import tools

    folder = tmp_path / "lib" / name
    folder.mkdir(parents=True)
    spec = {"name": name, "kind": "harness", "description": "d", "entry": "index.ts", "brain": brain}
    if source:
        spec["source"] = str(source)
        spec["repo"] = str(STUB_BRAIN)
    else:
        spec["files"] = ["index.ts"]
        (folder / "index.ts").write_text(f"// {name}\n", encoding="utf-8")
    (folder / "tool.toml").write_text(tomli_w.dumps(spec), encoding="utf-8")
    monkeypatch.setattr(tools, "LIBRARY", tmp_path / "lib")
    return tools.load(name)


def test_a_harness_tool_lands_in_the_trials_agent_folder_and_nowhere_else(tmp_path, monkeypatch):
    tool = harness_tool(tmp_path, monkeypatch)
    trial = tmp_path / "t1"
    agent = ti.write_agent_folder(trial, PROXY, "qwen-9b", 8192, harness_tools=[tool])

    ext = agent / "extensions" / "peek" / "index.ts"
    assert ext.read_text(encoding="utf-8") == "// peek\n"
    settings = yaml.safe_load((agent / "config.yml").read_text(encoding="utf-8"))
    assert settings["extensions"] == [str(ext)]
    elsewhere = [p for p in tmp_path.rglob("index.ts") if trial not in p.parents and tmp_path / "lib" not in p.parents]
    assert elsewhere == []


def test_a_brain_tool_loads_from_its_source_read_only_with_its_hash_recorded(tmp_path, monkeypatch):
    from modelbench import tools

    source = tmp_path / "brain-pi"
    (source / "node_modules" / "dep").mkdir(parents=True)
    (source / "index.ts").write_text("// brain\n", encoding="utf-8")
    (source / "node_modules" / "dep" / "x.js").write_text("1", encoding="utf-8")
    tool = harness_tool(tmp_path, monkeypatch, "brain", brain=True, source=source)
    agent = ti.write_agent_folder(tmp_path / "t1", PROXY, "m", 8192, harness_tools=[tool])

    assert not (agent / "extensions").exists()  # read in place, never copied
    settings = yaml.safe_load((agent / "config.yml").read_text(encoding="utf-8"))
    assert settings["extensions"] == [str(source / "index.ts")]
    assert tool["source_hash"] == tools.tree_hash(source, skip=tools.SOURCE_SKIP)
    (source / "node_modules" / "dep" / "x.js").write_text("2", encoding="utf-8")  # installed dependencies: not code
    assert tools.load("brain")["source_hash"] == tool["source_hash"]
    (source / "index.ts").write_text("// changed\n", encoding="utf-8")
    assert tools.load("brain")["source_hash"] != tool["source_hash"]


def test_the_fake_brain_names_no_endpoint_of_the_owners_servers(tmp_path):
    import tomllib

    home = ti.fake_brain(tmp_path / "t1")
    config = tomllib.loads((home / "config.toml").read_text(encoding="utf-8"))
    assert {"llm_endpoint", "embed_endpoint"} <= set(config)  # every endpoint key brain/ reads (config.example.toml)
    text = (home / "config.toml").read_text(encoding="utf-8")
    assert "8080" not in text and "8081" not in text
    assert ti.check_brain_home(home, tmp_path / "t1") == home
    (home / "config.toml").write_text('llm_endpoint = "http://127.0.0.1:8080"\nembed_endpoint = "http://127.0.0.1:9"\n',
                                      encoding="utf-8")
    with pytest.raises(ti.Refused, match="8080"):
        ti.check_brain_home(home, tmp_path / "t1")
    (home / "config.toml").write_text('embed_endpoint = "http://127.0.0.1:9"\n', encoding="utf-8")  # no llm one: the
    with pytest.raises(ti.Refused, match="llm_endpoint"):  # brain's default is 8080
        ti.check_brain_home(home, tmp_path / "t1")


def test_a_brain_tool_trial_needs_exactly_the_fake_brain_made_for_that_trial(tmp_path):
    folder = tmp_path / "t1"
    fake = ti.fake_brain(folder)
    other = ti.fake_brain(tmp_path / "t2")
    sub = fake / "logs"
    sub.mkdir()
    for bad in (None, "", "D:/brain-data", "D:/brain-data/vault", "D:/brain", other, tmp_path, folder, sub,
                folder / ".." / "t2" / "brain-home"):
        with pytest.raises(ti.Refused):
            ti.check_brain_home(bad, folder)
    assert ti.check_brain_home(folder / "." / "brain-home", folder) == folder / "." / "brain-home"


def test_a_trial_with_a_brain_tool_is_refused_without_a_fake_brain_home(tmp_path, monkeypatch):
    tool = harness_tool(tmp_path, monkeypatch, "brain", brain=True, source=tmp_path)
    kw = dict(workspace=tmp_path / "ws", omp_exe=STUB_OMP, folder=tmp_path / "t1", harness_tools=[tool])
    for bad in (None, Path("D:/brain-data")):
        with pytest.raises(ti.Refused, match="BRAIN_HOME"):
            ti.Trial(str(tmp_path / "db"), "1", "s", "m", brain_home=bad, **kw)


def test_a_brain_tool_trial_gets_a_seeded_fake_brain_and_other_trials_none(tmp_path, monkeypatch):
    brain = harness_tool(tmp_path, monkeypatch, "brain", brain=True, source=tmp_path)
    peek = harness_tool(tmp_path, monkeypatch, "peek")
    assert ti.brain_home_for(tmp_path / "t0", [peek]) is None and not (tmp_path / "t0").exists()
    home = ti.brain_home_for(tmp_path / "t1", [brain])
    assert home == tmp_path / "t1" / "brain-home"
    rows = [json.loads(line) for line in (home / "stub-brain.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["argv"][0] for r in rows] == ["init", *["remember"] * len(ti.SEED_NOTES)]
    assert [r["argv"][1] for r in rows[1:]] == list(ti.SEED_NOTES)
    assert {r["cwd"] for r in rows} == {str(STUB_BRAIN)} and {r["bytecode"] for r in rows} == {"1"}


def test_the_brain_tools_get_the_fake_brain_home_and_no_bytecode_is_written(tmp_path):
    base = {"BRAIN_HOME": "D:/brain-data", "PATH": "x"}
    env, _ = ti.omp_env(tmp_path / "t1", tmp_path / "a", PROXY, base=base, brain_home=tmp_path / "fb")
    assert env["BRAIN_HOME"] == str(tmp_path / "fb")
    assert env["PYTHONDONTWRITEBYTECODE"] == "1" and Path(env["PYTHONPYCACHEPREFIX"]).parent == tmp_path / "t1"
    env, dropped = ti.omp_env(tmp_path / "t2", tmp_path / "a", PROXY, base=base)
    assert "BRAIN_HOME" not in env and "BRAIN_HOME" in dropped


def test_under_network_soft_off_the_fake_brains_endpoints_are_excepted_and_the_owners_servers_are_not(tmp_path):
    home = ti.fake_brain(tmp_path / "t1")
    env, _ = ti.omp_env(tmp_path / "t1", tmp_path / "a", PROXY, base={}, deny_root="http://127.0.0.1:50999",
                        brain_home=home)
    excepted = env["NO_PROXY"].split(",")
    assert excepted == ["127.0.0.1:50123", "127.0.0.1:9"] and env["no_proxy"] == env["NO_PROXY"]
    assert not {"127.0.0.1:8080", "127.0.0.1:8081"} & set(excepted)
    assert env["HTTP_PROXY"] == "http://127.0.0.1:50999" and env["BRAIN_HOME"] == str(home)
    plain, _ = ti.omp_env(tmp_path / "t2", tmp_path / "a", PROXY, base={}, deny_root="http://127.0.0.1:50999")
    assert plain["NO_PROXY"] == "127.0.0.1:50123"  # no brain, nothing more excepted
