"""Where modelbench keeps its data, and the defaults a new database starts with."""

import os
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULTS = ROOT / "defaults.toml"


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


def load_defaults(path=DEFAULTS):
    """{"servers": {name: {...}}, "settings": {key: value}, "suites": {name: {...}}} from defaults.toml."""
    with open(path, "rb") as f:
        data = tomllib.load(f)
    return {"servers": data.get("servers", {}), "settings": data.get("settings", {}),
            "suites": data.get("suites", {})}
