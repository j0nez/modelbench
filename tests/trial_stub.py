"""A stored trial for the live view's tests: a run of kind `trial` and its folder, as a finished or running trial left
them (no model, no omp). The sessions come from the recorded `fixtures/sessions/trial-298.jsonl`."""

import json
import shutil
from pathlib import Path

from modelbench import config

FIXTURES = Path(__file__).parent / "fixtures"
PNG_A = b"\x89PNG\r\n\x1a\n" + b"frame-a"
PNG_B = b"\x89PNG\r\n\x1a\n" + b"frame-b"
LIVE_YML = "compaction:\n  enabled: false\nmodel: live-model\nretry:\n  maxRetries: 3\n"
TRIAL_YML = "compaction:\n  enabled: true\nmodel: live-model\nretry:\n  maxRetries: 3\nextra: 1\n"


def make_trial(store, model="qwen", brief="deep-game", workflow="one-session", profile="p", tools=("shot",),
               network=False, tags=(), intervened=0, status="done", changes=None, gate=None, folder=True,
               models=None, notes=""):
    """A trial run (and its folder, unless `folder` is False): its id."""
    if store.model(model) is None:
        store.add_model(model, f"D:/models/{model}.gguf", ctx=8192)
    if store.server("fake") is None:
        store.add_server("fake", "llamacpp", "fake-server", port=8099)
    cfg = {"brief": brief, "workflow": workflow, "profile": profile,
           "arm": {"models": models or {"session": model}, "changes": changes or {}, "tools": list(tools)},
           "flags": [], "request": {}, "notes": notes, "tags": list(tags), "network": network, "time_limit_s": 0}
    result = {"intervened": intervened}
    if gate:
        result["gate"] = gate
    run_id = store.new_run("trial", status=status, config=cfg, model_id=store.model(model)["id"],
                           server_id=store.server("fake")["id"], ctx=8192)
    store.update_run(run_id, result=result)
    if folder:
        build_folder(config.trial_dir(run_id), tools)
    return run_id


def build_folder(folder, tools=("shot",)):
    """The trial's folder: workspace with files and screenshots (a repeated frame), sessions, request log, copies,
    isolation record and the omp config of its own agent folder."""
    folder = Path(folder)
    ws = folder / "workspace"
    (ws / "src").mkdir(parents=True)
    (ws / ".git").mkdir()
    (ws / ".git" / "HEAD").write_text("ref", encoding="utf-8")
    (ws / "PROMPT.md").write_text("Build a game.\n", encoding="utf-8")
    (ws / "src" / "main.js").write_bytes(b"console.log('hi')\n")
    (ws / "blob.bin").write_bytes(b"\x00\x01\x02binary")
    history = ws / "screens" / "history"
    history.mkdir(parents=True)
    (ws / "screens" / "final.png").write_bytes(PNG_B)
    for name, data in (("001-default.png", PNG_A), ("002-debug.png", PNG_B), ("003-final.png", PNG_B)):
        (history / name).write_bytes(data)
    (folder / "sessions").mkdir()
    shutil.copy(FIXTURES / "sessions" / "trial-298.jsonl", folder / "sessions" / "s.jsonl")
    rows = [{"utc": f"2026-11-26T10:00:0{i}.000Z", "method": "POST", "path": "/v1/chat/completions",
             "received": {"model": "m", "temperature": 1}, "forwarded": {"model": "m", "temperature": 0.6},
             "status": 200, "streamed": True, "prompt_tokens": 100 + i, "completion_tokens": 10, "tool_bytes": 50,
             "ms": 900 + i} for i in range(3)]
    (folder / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    copies = {"tools": {name: {"path": f"tools/{name}", "kind": "script", "hash": "abc"} for name in tools}}
    (folder / "copies.json").write_text(json.dumps(copies), encoding="utf-8")
    agent = folder / "agent"
    agent.mkdir()
    (agent / "config.yml").write_text(TRIAL_YML, encoding="utf-8")
    (folder / "isolation.json").write_text(json.dumps({"agent_dir": str(agent)}), encoding="utf-8")
    return folder
