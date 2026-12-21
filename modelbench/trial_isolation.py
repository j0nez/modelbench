"""Trial isolation (benchmarking ticket 19): every trial runs omp with its own agent folder, so none of the owner's
omp settings apply (Q24, Q24b, Q24c).

omp takes its whole agent folder from `PI_CODING_AGENT_DIR`. Per trial, `write_agent_folder` writes one into the
trial folder: `config.yml` is the repo's template (`library/omp/config.yml`) with the arm's omp setting changes
deep-merged on top and `modelRoles.default` set to the trial's model; `models.yml` has one provider, pointing at the
trial's request proxy (ticket 04). No `auth.json`: no remote model can be used.

The other places omp reads are set or checked: `omp_env` gives omp the trial's own user folder (its `~/.omp` root,
`~/.agents`, `~/.claude`) and drops the owner's PI_*/OMP_* variables and API keys; `check_workspace` reports a
workspace's own `.omp/`, Claude settings and the context files above it. `prepare` does all of it and records it
(`isolation.json`, `omp-settings.json`); `Trial` adds the server (the serve session: busy refusal, memory guard) and
the proxy. `separation` gives older trials and loop runs their "settings not separated" note; `live_diff` compares a
trial's settings with the owner's live config (the `omp_live_config` setting; read only, never from under a
`private_dirs` folder).

The protected folders come from the `[machine]` table of defaults.toml and local.toml (`config.machine`), read at every
check: `private_dirs` (never read at all), `off_limits` (never a trial's workspace or BRAIN_HOME, never walked into;
always includes `private_dirs`) and `restricted_dirs` (omp's `tools.restrictedFolders` in every trial's config.yml,
together with the other two).
"""

import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from . import config, procs, proxy, runs, tools, trial_terminal
from .adapters import NO_WINDOW, argv_of
from .store import Store

TEMPLATE = Path(__file__).parent / "library" / "omp" / "config.yml"
PROVIDER = "modelbench-trial"
AGENT = "agent"  # the agent folder's name in the trial folder


def template():
    """The template's settings, as a fresh dict, with the protected folders (`restricted_folders`) as omp's
    `tools.restrictedFolders`, after any the template file itself lists."""
    settings = yaml.safe_load(TEMPLATE.read_text(encoding="utf-8"))
    return _restrict(settings, (settings.get("tools") or {}).get("restrictedFolders") or [])


def restricted_folders():
    """Every folder a trial's agent may not read, write or run commands in: `private_dirs`, `off_limits` and
    `restricted_dirs`, each once."""
    return [p.as_posix() for p in config.machine_dirs("private_dirs", "off_limits", "restricted_dirs")]


def _restrict(settings, folders):
    """`settings` with `folders` and every `restricted_folders()` one in `tools.restrictedFolders`, each once."""
    folders = list(dict.fromkeys(str(f) for f in [*folders, *restricted_folders()]))
    settings["tools"] = {**(settings.get("tools") or {}), "restrictedFolders": folders}
    return settings


def merge(base, changes):
    """`changes` deep-merged over `base` as omp merges its layers: mappings merge, everything else replaces."""
    out = copy.deepcopy(base)
    for key, value in (changes or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


class Refused(ValueError):
    """An arm's omp changes would let something from outside the trial apply."""


USER_SKILLS = ("enableAgentsUser", "enablePiUser", "enableClaudeUser", "enableCodexUser")


def check_changes(changes):
    """Refuse omp setting changes that would bring in extensions, skills or settings from outside the trial: the
    brain's tools reach a trial only through ticket 36, into the trial's own folder."""
    changes = changes or {}
    if changes.get("extensions"):
        raise Refused("an arm cannot add omp extensions: harness tools (the brain's among them) come into the trial's "
                      "own folder through ticket 36")
    skills = changes.get("skills") or {}
    if skills.get("customDirectories") or any(skills.get(k) for k in USER_SKILLS):
        raise Refused("an arm cannot add skill folders or user-level skills: they would load from outside the trial "
                      "(ticket 36 brings tools into the trial's folder)")
    if changes.get("enabledProviders"):
        raise Refused("enabledProviders opts a foreign user-level source (Claude, Codex, ...) in: settings from "
                      "outside the trial would apply")
    if "disabledProviders" in changes:
        dropped = set(template()["disabledProviders"]) - set(changes["disabledProviders"] or [])
        if dropped:
            raise Refused(f"disabledProviders would turn back on {', '.join(sorted(dropped))}: a provider or source "
                          "outside the trial (llama.cpp's is the brain's server on :8080)")


BRAIN_HOME = "brain-home"  # the fake brain's folder in the trial folder (ticket 36)
FAKE_BRAIN_NOTE = "A fake brain made for one modelbench trial, empty on purpose.\n"


# The brain's config.toml keys that name a server (config.example.toml, brain/model.py, brain/embed.py): left out, the
# brain falls back to 127.0.0.1:8080 and :8081, the owner's servers, so the fake brain's config names a dead port.
ENDPOINT_KEYS = ("llm_endpoint", "embed_endpoint")
DEAD_ENDPOINT = "http://127.0.0.1:9"  # the discard port: nothing listens, so a brain call fails at once
OWNER_PORTS = ("8080", "8081")
# What a brain trial's brain holds: `brain_search` finds the first by "tomato", the second by "sonata"
SEED_NOTES = ("The trial garden has twelve tomato plants.", "Moonlight sonata is practised on Tuesdays.")


def fake_brain(trial_folder):
    """The trial's own fake `BRAIN_HOME` in the trial folder, with a config.toml whose servers are dead: its path."""
    home = Path(trial_folder) / BRAIN_HOME
    home.mkdir(parents=True, exist_ok=True)
    lines = ["# A fake brain made for one modelbench trial: no server of the owner's is named here."]
    lines += [f'{key} = "{DEAD_ENDPOINT}"' for key in ENDPOINT_KEYS]
    (home / "config.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return home


def seed_brain(home, repo):
    """Fill the fake brain with `SEED_NOTES` through the brain's own CLI (`python -m brain init`, `remember`, which
    need no server) run in `repo`, the brain's folder, with no bytecode written there. Refused when it fails."""
    env = {**os.environ, "BRAIN_HOME": str(home), "PYTHONDONTWRITEBYTECODE": "1"}
    for args in (["init"], *(["remember", note] for note in SEED_NOTES)):
        done = subprocess.run([sys.executable, "-m", "brain", *args], env=env, cwd=str(repo), capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=120, creationflags=NO_WINDOW)
        if done.returncode:
            raise Refused(f"seeding the fake brain failed (`brain {args[0]}`, {done.returncode}): "
                          f"{(done.stderr or done.stdout).strip()[:300]}")


def _unset(tool):
    """The hint for a tool whose folders name settings that are empty (`tools.load`'s `unset`), or ''."""
    unset = tool.get("unset") or []
    return f" (set {', '.join(unset)} in local.toml's [machine] table)" if unset else ""


def brain_home_for(trial_folder, harness_tools):
    """The fake, seeded brain for a trial whose harness tools include the brain's: its path; None for any other."""
    brain = [t for t in harness_tools if t.get("brain")]
    if not brain:
        return None
    if not brain[0].get("repo"):
        raise Refused(f"tool {brain[0]['name']}: a brain tool names the brain's `repo` folder{_unset(brain[0])}")
    home = fake_brain(trial_folder)
    seed_brain(home, brain[0]["repo"])
    return home


def brain_endpoints(brain_home):
    """host:port of each server the fake brain's config.toml names (none without a fake brain)."""
    if not brain_home:
        return []
    config = tomllib.loads((Path(brain_home) / "config.toml").read_text(encoding="utf-8"))
    return list(dict.fromkeys(urlsplit(str(config[key])).netloc for key in ENDPOINT_KEYS if config.get(key)))


def check_brain_home(value, trial_folder):
    """The brain tools' `BRAIN_HOME` as a Path, or Refused: unset, the owner's real brain, anything but exactly
    `<trial folder>/brain-home` (both resolved: not the trial folder, a folder in it or another trial's brain), or a
    config.toml that leaves out a server key or names the owner's servers on :8080 or :8081."""
    if not value:
        raise Refused("a trial with the brain's tools needs BRAIN_HOME set to a fake brain made for that trial; it is "
                      "unset")
    if _under(value, off_limits()):
        raise Refused(f"BRAIN_HOME {value} is under an off-limits folder (the owner's real brain or private data): a "
                      "trial's brain tools use a fake one")
    want = _key((Path(trial_folder) / BRAIN_HOME).resolve())
    if _key(Path(value).resolve()) != want:
        raise Refused(f"BRAIN_HOME {value} is not the fake brain made for this trial ({want})")
    try:
        config = tomllib.loads((Path(value) / "config.toml").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise Refused(f"the fake brain's config.toml cannot be read: {exc}") from None
    for key in ENDPOINT_KEYS:
        endpoint = str(config.get(key) or "")
        if not endpoint:  # left out, the brain would use its own default: the owner's server
            raise Refused(f"the fake brain's config.toml sets no {key}: the brain would call the owner's server")
        if any(f":{port}" in endpoint for port in OWNER_PORTS):
            raise Refused(f"the fake brain's {key} {endpoint} is one of the owner's servers (:8080, :8081)")
    return Path(value)


def harness_extensions(agent, harness_tools):
    """Put the harness tools into the agent folder: a tool's files copied to `extensions/<name>/`, a tool with a
    `source` (the brain's) read in place from there, never copied or changed. The extension paths for config.yml."""
    paths = []
    for tool in harness_tools:
        if tool.get("source"):
            if tool.get("source_hash") is None:
                raise Refused(f"tool {tool['name']}: its source {tool['source']} is not there{_unset(tool)}")
            paths.append(str(tools.entry(tool)))
            continue
        target = Path(agent) / "extensions" / tool["name"]
        target.mkdir(parents=True, exist_ok=True)
        for name in {*tool.get("files", []), tool["entry"]}:
            shutil.copy2(Path(tool["folder"]) / name, target / name)
        paths.append(str(target / tool["entry"]))
    return paths


def agent_config(model, changes=None, extensions=()):
    """The trial's whole config.yml: the template, the arm's changes, the trial's model as the default role, and the
    extensions of its harness tools (the arm itself can add none: `check_changes`)."""
    check_changes(changes)
    return _settings(model, changes, extensions)


def _settings(model, changes, extensions):
    settings = merge(template(), changes)
    # an arm's own restrictedFolders may add folders, never drop a protected one
    _restrict(settings, (settings.get("tools") or {}).get("restrictedFolders") or [])
    if extensions:
        settings["extensions"] = list(extensions)
    settings["modelRoles"] = {**(settings.get("modelRoles") or {}), "default": f"{PROVIDER}/{model}"}
    return settings


def models_config(proxy_root, model, ctx):
    """models.yml: the one provider of a trial, the request proxy, keyless, with the trial's model and context."""
    return {"providers": {PROVIDER: {
        "baseUrl": proxy_root.rstrip("/") + "/v1", "api": "openai-completions", "auth": "none",
        "models": [{"id": model, "name": model, "reasoning": False, "input": ["text"], "contextWindow": ctx,
                    "maxTokens": min(ctx, 16384), "cost": {"input": 0, "output": 0, "cacheRead": 0,
                                                            "cacheWrite": 0}}]}}}


def off_limits():
    """The folders that are never a trial's workspace or BRAIN_HOME and never looked into: the `off_limits` and
    `private_dirs` settings of the `[machine]` table."""
    return tuple(config.machine_dirs("private_dirs", "off_limits"))


def private_dirs():
    """The folders modelbench never reads, not even for the live omp config: the `private_dirs` setting."""
    return tuple(config.machine_dirs("private_dirs"))


def in_private_dirs(path):
    """Whether `path` is a `private_dirs` folder or inside one (judged by its name first, so a private path is never
    resolved): modelbench never reads there."""
    return _under(path, private_dirs())


CONTEXT_NAMES = ("AGENTS.md", "CLAUDE.md", ".agents/AGENTS.md", ".agent/AGENTS.md")


def _key(path):
    return os.path.normcase(os.path.abspath(path)).rstrip("\\/")


def _under(path, roots):
    """Whether `path` is one of `roots` or inside one, by its name first (so a path under the owner's brain-data is
    never touched, not even to resolve it), then by where its links lead."""
    def inside(p):
        return any(p == _key(r) or p.startswith(_key(r) + os.sep) for r in roots)
    if inside(_key(path)):
        return True
    return inside(_key(Path(path).resolve()))


def _non_empty(folder):
    return folder.is_dir() and any(folder.iterdir())


def check_workspace(workspace):
    """What in or above the workspace omp would read on top of the trial's own settings, as [{path, what}]: its own
    non-empty `.omp/` (project settings, context, skills, which the template cannot turn off without turning off its
    own folder), Claude settings (the template disables the `claude` source; reported anyway), and, when the
    workspace is not a repository root, the context files omp's walk up from it would find."""
    ws = Path(workspace)
    protected = off_limits()
    if _under(ws, protected):
        raise Refused(f"{ws} is under an off-limits folder (the owner's brain or private data): a trial's workspace "
                      "never is")
    found = []
    if _non_empty(ws / ".omp"):
        found.append({"path": str(ws / ".omp"), "what": "the workspace's own omp folder (project settings, context, "
                                                        "skills)"})
    for name in ("settings.json", "settings.local.json"):
        if (ws / ".claude" / name).is_file():
            found.append({"path": str(ws / ".claude" / name), "what": "Claude settings in the workspace"})
    if (ws / ".mcp.json").is_file() or (ws / "mcp.json").is_file():
        found.append({"path": str(ws / ".mcp.json"), "what": "MCP servers in the workspace"})
    if not (ws / ".git").exists():
        for folder in Path(ws).resolve().parents:
            if _under(folder, protected):
                break
            for name in CONTEXT_NAMES:
                if (folder / name).is_file():
                    found.append({"path": str(folder / name),
                                  "what": "a context file above the workspace (it is not a repository root)"})
            if _non_empty(folder / ".omp"):
                found.append({"path": str(folder / ".omp"),
                              "what": "an omp folder above the workspace (it is not a repository root)"})
    return found


HOME = "home"  # the trial's own user folder: omp's ~/.omp root, ~/.agents, ~/.claude
# The owner's variables that would point omp somewhere else, or let it use a remote model
DROP_NAMES = {"CLAUDE_CONFIG_DIR", "CODEX_HOME", "COPILOT_HOME", "COPILOT_CUSTOM_INSTRUCTIONS_DIRS", "BRAIN_HOME",
              "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME"}
DROP_PREFIXES = ("PI_", "OMP_")
DROP_SUFFIXES = ("_API_KEY", "_OAUTH_TOKEN", "_ACCESS_TOKEN", "_SECRET_KEY", "_AUTH_TOKEN")
SET_ENV = ("PI_CODING_AGENT_DIR", "USERPROFILE", "HOME", "APPDATA", "LOCALAPPDATA", "HOMEDRIVE", "HOMEPATH",
           "LLAMA_CPP_BASE_URL", "OLLAMA_HOST", "OLLAMA_BASE_URL", "LM_STUDIO_BASE_URL", "PYTHONDONTWRITEBYTECODE",
           "PYTHONPYCACHEPREFIX")
PROXY_NAMES = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY")
GITCONFIG = "[user]\n\tname = modelbench trial\n\temail = trial@modelbench.local\n"


def omp_env(trial_folder, agent, proxy_root, base=None, deny_root=None, brain_home=None):
    """(env, dropped names): the environment omp starts with. The agent folder is the trial's, and so is the user
    folder (USERPROFILE and HOME: omp's `~/.omp` root, which PI_CONFIG_DIR can only rename, and `~/.agents`,
    `~/.claude`; APPDATA, LOCALAPPDATA and HOMEDRIVE/HOMEPATH, which Node and Bun read app data from); the owner's
    PI_*/OMP_* variables, other tools' config folders and API keys are dropped; omp's implicit local providers,
    were one turned on, would find the proxy, not 127.0.0.1:8080. With `deny_root` (network soft-off, ticket 34) the
    proxy variables lead to the deny proxy, and only the request proxy is excepted by NO_PROXY, localhost included.
    BRAIN_HOME is always dropped; only the trial's fake brain (`brain_home`, for the brain's tools, ticket 36) is set,
    and under soft-off the endpoints its config.toml names (never the owner's :8080/:8081) join NO_PROXY."""
    base = dict(os.environ if base is None else base)
    dropped = sorted(k for k in base if k.upper() in DROP_NAMES or k.upper().startswith(DROP_PREFIXES)
                     or k.upper().endswith(DROP_SUFFIXES))
    env = {k: v for k, v in base.items() if k not in dropped}
    home = Path(trial_folder) / HOME
    home.mkdir(parents=True, exist_ok=True)
    if not (home / ".gitconfig").exists():
        (home / ".gitconfig").write_text(GITCONFIG, encoding="utf-8")
    root = proxy_root.rstrip("/")
    roaming, local = home / "AppData" / "Roaming", home / "AppData" / "Local"
    roaming.mkdir(parents=True, exist_ok=True)
    local.mkdir(parents=True, exist_ok=True)
    drive, rest = os.path.splitdrive(str(home))
    env.update(PI_CODING_AGENT_DIR=str(agent), USERPROFILE=str(home), HOME=str(home), APPDATA=str(roaming),
               LOCALAPPDATA=str(local), HOMEDRIVE=drive, HOMEPATH=rest, LLAMA_CPP_BASE_URL=root,
               OLLAMA_HOST=root, OLLAMA_BASE_URL=root, LM_STUDIO_BASE_URL=root + "/v1")
    # `python -m brain` runs in the brain's folder: nothing may be written there
    env.update(PYTHONDONTWRITEBYTECODE="1",
               PYTHONPYCACHEPREFIX=str(Path(trial_folder) / "pycache"))
    if deny_root:
        for name in PROXY_NAMES:
            env.pop(name, None)
            env.pop(name.lower(), None)
        for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
            env[name] = env[name.lower()] = deny_root
        env["NO_PROXY"] = env["no_proxy"] = ",".join([urlsplit(root).netloc, *brain_endpoints(brain_home)])
        env["NODE_USE_ENV_PROXY"] = "1"  # Node's fetch and http ignore the variables without it (Node 24)
    if brain_home:
        env["BRAIN_HOME"] = str(brain_home)
    return env, [k for k in dropped if k not in ("PI_CODING_AGENT_DIR",)]


def _dump(data):
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)


def write_agent_folder(trial_folder, proxy_root, model, ctx, changes=None, harness_tools=()):
    """Write the trial's agent folder (config.yml, models.yml, and the harness tools' `extensions/`) and return its
    path."""
    check_changes(changes)  # refused before anything is written
    agent = Path(trial_folder) / AGENT
    agent.mkdir(parents=True, exist_ok=True)
    settings = _settings(model, changes, harness_extensions(agent, harness_tools))
    (agent / "config.yml").write_text(_dump(settings), encoding="utf-8")
    (agent / "models.yml").write_text(_dump(models_config(proxy_root, model, ctx)), encoding="utf-8")
    return agent


RECORD = "isolation.json"  # in the trial folder: what the trial set and found
SETTINGS = "omp-settings.json"  # omp's effective settings for the trial (`omp config list --json`)
NATIVES = "omp-natives"  # in the app's home: omp's native addon (~140 MB a version), shared by hard links


def _omp(argv, env, cwd, *args):
    done = subprocess.run([*argv, *args], env=env, cwd=str(cwd), capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=120, creationflags=NO_WINDOW)
    if done.returncode:
        said = (done.stderr or done.stdout).strip()[:300]
        raise Refused(f"`omp {' '.join(args)}` failed ({done.returncode}): {said}")
    return done.stdout


def omp_identity(exe, env, cwd):
    """{path, version, sha256} of the omp executable: `omp update` replaced only omp.exe (19.0.1) while
    node_modules kept 18.21.0, so the path and the hash say which one ran."""
    path = Path(exe).resolve()
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    version = _omp(argv_of(path), env, cwd, "--version").strip().splitlines()
    return {"path": str(path), "version": version[0] if version else None, "sha256": digest.hexdigest()}


def _hardlink_tree(src, dst):
    """Hard-link every file under `src` that `dst` lacks into the same place under `dst`: "linked" (also when there
    was nothing missing), "none" (no `src`), or why it stopped at the first link that failed (another volume, no
    rights), so the caller can record it."""
    src, dst = Path(src), Path(dst)
    if not src.is_dir():
        return "none"
    for path in src.rglob("*"):
        target = dst / path.relative_to(src)
        if path.is_file() and not target.exists():
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                os.link(path, target)
            except OSError as exc:
                return f"not linked ({type(exc).__name__}: {exc})"
    return "linked"


def _natives(home):
    return Path(home) / ".omp" / "natives"


def link_natives(home):
    """omp's cached native addons into the trial's `~/.omp/natives`, so a trial doesn't extract its own."""
    done = _hardlink_tree(config.home() / NATIVES, _natives(home))
    return done if done in ("linked", "none") else f"{done}: omp extracts its own copy"


def keep_natives(home):
    """The native addons omp extracted into a trial's home, into the shared cache for the next trial."""
    return _hardlink_tree(_natives(home), config.home() / NATIVES)


def _recorded(step, home):
    """A natives step's result, or why it failed: they are a cache, so a failure is recorded, never raised."""
    try:
        return step(home)
    except Exception as exc:
        return f"failed ({type(exc).__name__}: {exc})"


def prepare(trial_folder, workspace, omp_exe, proxy_root, model, ctx, changes=None, base_env=None, deny_root=None,
            harness_tools=(), brain_home=None):
    """Write the trial's agent folder and user folder, check what omp sees, and record it in `isolation.json`:
    the omp executable (path, version, hash), the folder omp reports it reads (refused unless it is the trial's),
    its effective settings (`omp-settings.json`, read in the workspace so a project layer would show), the arm's
    changes, the environment variables set and dropped, and what the workspace holds. Returns (record, env)."""
    folder = Path(trial_folder)
    found = check_workspace(workspace)
    agent = write_agent_folder(folder, proxy_root, model, ctx, changes, harness_tools)
    env, dropped = omp_env(folder, agent, proxy_root, base=base_env, deny_root=deny_root, brain_home=brain_home)
    into_trial = _recorded(link_natives, folder / HOME)
    argv = argv_of(omp_exe)
    reported = _omp(argv, env, workspace, "config", "path").strip()
    if Path(reported).resolve() != agent.resolve():
        raise Refused(f"omp reads {reported}, not the trial's agent folder {agent}")
    settings = json.loads(_omp(argv, env, workspace, "config", "list", "--json"))
    (folder / SETTINGS).write_text(json.dumps(settings, indent=1, ensure_ascii=False), encoding="utf-8")
    into_cache = _recorded(keep_natives, folder / HOME)
    record = {"separated": True, "agent_dir": str(agent), "omp_config_path": reported, "home": str(folder / HOME),
              "omp": omp_identity(omp_exe, env, workspace), "model": f"{PROVIDER}/{model}", "proxy": proxy_root,
              "changes": changes or {}, "settings_file": SETTINGS,
              "brain_home": str(brain_home) if brain_home else None,
              "harness": [{"name": t["name"], "entry": str(tools.entry(t)), "hash": t.get("source_hash") or t["hash"]}
                          for t in harness_tools],
              "network": not deny_root,
              "env": {k: env[k] for k in SET_ENV}, "dropped_env": dropped,
              "natives": {"into_trial": into_trial, "into_cache": into_cache},
              "workspace": {"path": str(workspace), "found": found}}
    (folder / RECORD).write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
    return record, env


STATE = "trial.json"  # the trial's status, its server run, and why it ended


class Trial:
    """A trial's server, request proxy and omp settings (trials/04's rules, moved here). `start` starts the server
    through the serve session (its command logged as a `serve` run linked to the trial), so another model server or a
    taken port refuses the trial and the memory guard watches it; then the proxy, then the agent folder (`prepare`).
    When the memory guard stops the server, the trial ends `aborted-memory` with the reason and every `on_abort`
    callback runs (the launcher stops omp's terminal there). `stop` ends the proxy and the server."""

    def __init__(self, db_path, trial_id, server_name, model_name, workspace, omp_exe, folder=None, ctx=None,
                 port=None, flags=(), changes=None, request=None, probe=None, base_env=None, network=False,
                 harness_tools=(), brain_home=None):
        self.db_path, self.trial_id, self.workspace, self.omp_exe = db_path, str(trial_id), Path(workspace), omp_exe
        self.folder = Path(folder or config.trial_dir(trial_id))
        self.changes, self.request, self.base_env = changes, request or {}, base_env
        self.network, self.deny = bool(network), None  # network on, or soft-off behind the deny proxy (ticket 34)
        proxy.check_rules(self.request)
        check_changes(changes)
        self.harness_tools, self.brain_home = list(harness_tools), brain_home
        if tools.needs_brain(self.harness_tools):  # the brain's tools only on a fake brain made for this trial
            self.brain_home = check_brain_home(brain_home, self.folder)
        self.session = runs.Session(db_path, server_name, model_name, ctx=ctx, port=port, flags=flags, kind="serve",
                                    watch=True, probe=probe)
        self.proxy = self.record = self.env = None
        self._abort, self._watch, self._done, self._ended = [], None, threading.Event(), threading.Event()
        self._stop_lock = threading.Lock()

    @property
    def run_id(self):
        return self.session.run_id

    @property
    def running(self):
        return self.session.running

    @property
    def model(self):
        return runs.served_name(self.session.model, self.session.server["kind"])

    def on_abort(self, fn):
        self._abort.append(fn)

    def _state(self, **values):
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / STATE
        state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"id": self.trial_id}
        state.update(values)
        path.write_text(json.dumps(state, indent=1, ensure_ascii=False), encoding="utf-8")
        return state

    def start(self, timeout=None):
        self._state(status="starting", started=time.time())
        try:
            self.session.start(timeout)
        except procs.Busy as exc:
            self._state(status="refused", error=str(exc), ended=time.time())
            raise
        except runs.MemoryGuard as exc:
            self._state(status="aborted-memory", error=str(exc), server_run=self.run_id, ended=time.time())
            raise
        except BaseException as exc:
            self._state(status="failed", error=str(exc) or type(exc).__name__, server_run=self.run_id,
                        ended=time.time())
            raise
        try:
            with Store(self.db_path) as store:
                run = store.run(self.run_id)
                store.update_run(self.run_id, config={**(run["config"] or {}), "trial": self.trial_id})
            self.proxy = proxy.RequestProxy(self.session.adapter.root, self.request,
                                            self.folder / proxy.FILE).start()
            if not self.network:
                self.deny = proxy.DenyProxy(self.folder / proxy.NETWORK_FILE).start()
            self.record, self.env = prepare(self.folder, self.workspace, self.omp_exe, self.proxy.root, self.model,
                                            self.session.launch.ctx, self.changes, base_env=self.base_env,
                                            deny_root=self.deny.root if self.deny else None,
                                            harness_tools=self.harness_tools, brain_home=self.brain_home)
        except BaseException as exc:
            self.stop("failed", str(exc) or type(exc).__name__)
            raise
        self._state(status="running", server_run=self.run_id, request_log=proxy.FILE,
                    network=self.network)
        self._watch = threading.Thread(target=self._guard, daemon=True)
        self._watch.start()
        return self

    def _guard(self):
        while not self._done.wait(0.2):
            tripped = self.session.tripped
            if tripped:
                failed = []
                for fn in self._abort:
                    try:
                        fn(tripped[1])
                    except Exception as exc:  # a failing callback must not keep the server's run open
                        failed.append(f"{getattr(fn, '__name__', fn)}: {type(exc).__name__}: {exc}")
                if failed:  # omp's terminal may still be running: the trial says so
                    self._state(abort_errors=failed)
                self.stop(*tripped)
                return

    def wait(self, timeout=None):
        """Whether the trial ended (stopped, or ended by the memory guard) within `timeout` seconds."""
        return self._ended.wait(timeout)

    def busy(self):
        """Whether the model server is working on a request of this trial now (a long prefill prints nothing in omp)."""
        return bool(self.proxy and getattr(self.proxy, "in_flight", 0))

    def goal_argv(self, goal, **options):
        """omp in goal mode on the workspace with the trial's model, no title calls (B122), no `--config` overlay."""
        argv = trial_terminal.omp_goal_argv(self.omp_exe, self.workspace, goal, self.folder / "sessions",
                                            model=options.pop("model", self.record["model"]), **options)
        return [*argv, "--no-title"]

    def session_argv(self, prompt, **options):
        """omp's TUI on the workspace with the trial's model and `prompt` as its first message (ticket 28), no title
        calls (B122)."""
        return trial_terminal.omp_session_argv(self.omp_exe, self.workspace, prompt, self.folder / "sessions",
                                               model=options.pop("model", self.record["model"]), **options)

    def stop(self, status="done", error=None):
        """End the trial: the proxy, then the server (the memory guard's verdict when it stopped it). Only the first
        call does anything."""
        with self._stop_lock:
            if self._done.is_set():
                return
            self._done.set()
        extra = {}
        try:
            if self.deny:
                self.deny.stop()
            if self.proxy:
                self.proxy.stop()
            if self.session.tripped:
                status, error = self.session.tripped
            self.session.stop(status, error)
            try:
                keep_natives(self.folder / HOME)
            except Exception as exc:  # the natives are a cache: a failure is recorded, the trial still ends
                extra["natives_error"] = f"{type(exc).__name__}: {exc}"
        except BaseException as exc:
            status, extra["stop_error"] = "failed", f"{type(exc).__name__}: {exc}"
            raise
        finally:
            try:
                self._state(status=status, error=error, ended=time.time(), **extra)
            finally:
                self._ended.set()


NOT_SEPARATED = ("settings not separated: omp ran on the owner's agent folder (a --config overlay at most), so the "
                 "owner's config.yml and models.yml applied (ticket 19)")


def separation(folder):
    """Whether a trial's (or a loop run's) omp settings were its own: {separated, note, record}. A folder without
    the isolation record (older trials, the loop scripts' runs) gets the note."""
    path = Path(folder) / RECORD
    if not path.is_file():
        return {"separated": False, "note": NOT_SEPARATED}
    return {"separated": True, "note": None, "record": json.loads(path.read_text(encoding="utf-8"))}


def live_config():
    """The owner's live omp config.yml (the `omp_live_config` setting; moved out of the private data, Q24d,
    2026-11-20): read only, for the trial page's comparison. None when the setting is empty."""
    value = str(config.machine("omp_live_config", "") or "").strip()
    return Path(value) if value else None


def _flat(data, prefix=""):
    out = {}
    for key, value in (data or {}).items():
        if isinstance(value, dict) and value:
            out.update(_flat(value, f"{prefix}{key}."))
        else:
            out[prefix + key] = value
    return out


def live_diff(agent):
    """How a trial's config.yml differs from the owner's live one, as [{key, trial, live}] (None: not set there, so
    omp's default applies), sorted by key; None when no live config is set or it isn't there. Never reads under a
    `private_dirs` folder."""
    path = live_config()
    if path is None:
        return None
    if in_private_dirs(path):
        raise Refused(f"the live config {path} is under a private folder (private_dirs, the owner's brain-data): it "
                      "is never read from there")
    if not path.is_file():
        return None
    live = _flat(yaml.safe_load(path.read_text(encoding="utf-8")))
    trial = _flat(yaml.safe_load((Path(agent) / "config.yml").read_text(encoding="utf-8")))
    return [{"key": k, "trial": trial.get(k), "live": live.get(k)} for k in sorted(set(trial) | set(live))
            if trial.get(k) != live.get(k)]
