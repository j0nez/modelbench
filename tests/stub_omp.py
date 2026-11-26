"""Stub omp for the trial isolation tests: `--version`, `config path` (the agent folder omp would use) and
`config list --json` (the agent folder's config.yml, flattened to omp's dotted keys). STUB_OMP_PATH, when set, is the
folder `config path` reports instead (omp reading another folder than the trial's)."""

import json
import os
import sys
from pathlib import Path

import yaml


def flat(data, prefix=""):
    out = {}
    for key, value in data.items():
        if isinstance(value, dict) and key != "modelRoles":
            out.update(flat(value, f"{prefix}{key}."))
        else:
            out[prefix + key] = {"value": value, "type": "any", "description": ""}
    return out


args = sys.argv[1:]
agent = Path(os.environ.get("PI_CODING_AGENT_DIR", Path.home() / ".omp" / "agent"))
if args == ["--version"]:
    print("omp/19.1.1")
elif args == ["config", "path"]:
    print(os.environ.get("STUB_OMP_PATH") or agent)
elif args[:3] == ["config", "list", "--json"]:
    settings = yaml.safe_load((agent / "config.yml").read_text(encoding="utf-8"))
    print(json.dumps(flat(settings)))
else:
    sys.exit(f"stub omp: unknown arguments {args}")
