"""Where modelbench keeps its data, and the defaults a new database starts with.

`defaults.toml` (in the repo) holds what every machine starts with; `local.toml` beside it (git-ignored, see
`local.example.toml`) holds this PC's own values, deep-merged over it: tables merge key by key, any other value from
local.toml replaces the default. `MODELBENCH_LOCAL` names another local.toml (the tests point it at none).
"""

import os
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULTS = ROOT / "defaults.toml"
LOCAL = ROOT / "local.toml"
LOCAL_ENV = "MODELBENCH_LOCAL"


def home():
    """MODELBENCH_HOME, or data/ in the repo: the database, and later run artefacts and the export."""
    return Path(os.environ.get("MODELBENCH_HOME") or ROOT / "data")


def db_path():
    return home() / "modelbench.db"


def run_dir(run_id):
    """A run's own files (a server's chat template)."""
    return home() / "runs" / str(run_id)


def trial_dir(trial_id):
    """A trial's own folder: its terminal log, the intervened record, later its agent folder and workspace."""
    return home() / "trials" / str(trial_id)


def local_path():
    """The local.toml in use: `MODELBENCH_LOCAL`, else the one at the repo root (which need not exist)."""
    return Path(os.environ.get(LOCAL_ENV) or LOCAL)


def merge(base, over):
    """`over` deep-merged onto `base`: tables merge key by key, anything else from `over` replaces; a new dict."""
    out = dict(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = value
    return out


def load(path=None, local=None):
    """The whole of defaults.toml with local.toml (when there is one) merged over it."""
    with open(DEFAULTS if path is None else path, "rb") as f:
        data = tomllib.load(f)
    local = local_path() if local is None else Path(local)
    if local.is_file():
        with open(local, "rb") as f:
            data = merge(data, tomllib.load(f))
    return data


def load_defaults(path=None, local=None):
    """{"servers": {name: {...}}, "settings": {key: value}, "suites": {name: {...}}} from defaults.toml and
    local.toml: what `init` and every start import into the database (only what isn't there yet)."""
    data = load(path, local)
    return {"servers": data.get("servers", {}), "settings": data.get("settings", {}),
            "suites": data.get("suites", {})}


def setting(key, store=None):
    """A setting: the database's when `store` has it (the database copy counts once it exists), else defaults.toml's
    with local.toml over it; None when neither has one."""
    if store is not None:
        value = store.setting(key)
        if value is not None:
            return value
    return load().get("settings", {}).get(key)


def machine(key, default=None):
    """A value of the `[machine]` table (this PC's folders: the guards' protected folders, the live omp config, the
    brain's repo), read from defaults.toml and local.toml at every use and never stored in the database."""
    value = load().get("machine", {}).get(key)
    return default if value is None else value


def machine_dirs(*keys):
    """The folders the `[machine]` list settings `keys` name, in order, each once, as Paths (empty entries skipped)."""
    out, seen = [], set()
    for key in keys:
        value = machine(key, [])
        for entry in [value] if isinstance(value, str) else value:
            text = str(entry).strip()
            norm = os.path.normcase(os.path.normpath(text)) if text else ""
            if text and norm not in seen:
                seen.add(norm)
                out.append(Path(text))
    return out
