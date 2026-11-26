"""A stand-in for the brain (`python -m brain`) for the trial tests: `init` and `remember TEXT` keep a log in
BRAIN_HOME/stub-brain.jsonl, with the environment it was started in. It never reads or writes anything else."""

import json
import os
import sys
from pathlib import Path

home = Path(os.environ["BRAIN_HOME"])
home.mkdir(parents=True, exist_ok=True)
with open(home / "stub-brain.jsonl", "a", encoding="utf-8") as log:
    row = {"argv": sys.argv[1:], "cwd": os.getcwd(), "bytecode": os.environ.get("PYTHONDONTWRITEBYTECODE")}
    log.write(json.dumps(row) + "\n")
