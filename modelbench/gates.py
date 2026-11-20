"""Gates: the checks that decide whether a trial's product counts as built (ticket 21).

A gate is a filled-in structure: a name, a version, its own checks and the gates it builds on. A check has a kind, its
fill-in values and a level: `fail` decides the verdict, `warn` only reports. A gate's verdict is all its own checks plus
those of every gate it builds on; a `builds_on` entry can take single checks instead of all and change a check's level.

Gates live in `<home>/gates/<name>/v<N>.toml`. Editing a gate writes the next version; a `builds_on` entry without a
version uses the newest one at resolve time, so gates built on an edited gate pick it up for new trials. `resolve`
gives a self-contained copy (every check, with the version it came from) that a trial keeps, so its verdict never
changes. The library (`modelbench/library/gates`) seeds gates the home does not have yet.

A gate judges **evidence**, a folder with `evidence.json` and the frames it names: what a collector saw of the product
(`gate-web.mjs` for a web page) or what a stored trial kept. `judge` reads that folder only, so a stored trial can be
judged again without a model (replay). The program checks run their command in the workspace instead.
"""

import json
import re
import subprocess
import tomllib
from pathlib import Path

import tomli_w
from PIL import Image, ImageChops

from . import config

LIBRARY = Path(__file__).parent / "library"
LEVELS = ("fail", "warn")
NAME = re.compile(r"^[a-z0-9][a-z0-9-]*$")


def root():
    return config.home() / "gates"


# ---- storage and versions ----

def seed_library(dest=None):
    """Copy each library gate the home does not have yet, as its first version. Returns the names copied."""
    dest = Path(dest or root())
    copied = []
    for path in sorted((LIBRARY / "gates").glob("*.toml")):
        folder = dest / path.stem
        if not folder.exists():
            folder.mkdir(parents=True)
            gate = tomllib.loads(path.read_text(encoding="utf-8"))
            (folder / f"v{gate['version']}.toml").write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
            copied.append(path.stem)
    return copied


def versions(name):
    folder = root() / name
    return sorted(int(p.stem[1:]) for p in folder.glob("v*.toml") if p.stem[1:].isdigit())


def names():
    seed_library()
    return sorted(p.name for p in root().iterdir() if p.is_dir() and versions(p.name))


def load(name, version=None):
    """The stored gate `name` at `version` (the newest when None). KeyError when there is none."""
    seed_library()
    have = versions(name)
    if not have or (version is not None and version not in have):
        raise KeyError(f"no gate {name}" + (f" version {version}" if version is not None else ""))
    version = have[-1] if version is None else version
    return tomllib.loads((root() / name / f"v{version}.toml").read_text(encoding="utf-8"))


def validate(gate):
    """ValueError naming the first thing wrong with a gate's structure."""
    if not NAME.match(str(gate.get("name", ""))):
        raise ValueError(f"gate name {gate.get('name')!r}: lower-case letters, digits and dashes")
    ids = set()
    for check in gate.get("checks", []):
        if check.get("kind") not in KINDS:
            raise ValueError(f"check {check.get('id')!r}: unknown kind {check.get('kind')!r}")
        if check.get("level", "warn") not in LEVELS:
            raise ValueError(f"check {check.get('id')!r}: level must be fail or warn")
        if not check.get("id") or check["id"] in ids:
            raise ValueError(f"check ids must be present and unique ({check.get('id')!r})")
        ids.add(check["id"])
    for base in gate.get("builds_on", []):
        if base.get("gate") == gate["name"]:
            raise ValueError("a gate cannot build on itself")
        for level in base.get("levels", {}).values():
            if level not in LEVELS:
                raise ValueError(f"builds_on {base.get('gate')}: level must be fail or warn")


def save(gate):
    """Write `gate` as the next version of its name and return that version. Stored versions never change."""
    validate(gate)
    seed_library()
    folder = root() / gate["name"]
    folder.mkdir(parents=True, exist_ok=True)
    have = versions(gate["name"])
    version = (have[-1] + 1) if have else 1
    data = {k: v for k, v in gate.items() if k != "version"}
    (folder / f"v{version}.toml").write_text(tomli_w.dumps({"version": version, **data}), encoding="utf-8")
    return version


# ---- building on gates ----

def resolve(name, version=None, _seen=()):
    """A self-contained copy of the gate: its name and version, `checks` (each with `id` "<gate>.<check>", `kind`,
    `values`, `level` and `source` "<gate>@<version>") and `builds_on` with the versions used. A check of a gate built
    on comes first; the gate's own check with the same id replaces it."""
    if name in _seen:
        raise ValueError(f"gates build on each other in a circle: {' -> '.join((*_seen, name))}")
    gate = load(name, version)
    checks, used = {}, []
    for base in gate.get("builds_on", []):
        inner = resolve(base["gate"], base.get("version"), (*_seen, name))
        used.append({"gate": inner["name"], "version": inner["version"]})
        take = base.get("take")
        for check in inner["checks"]:
            short = check["id"].split(".", 1)[1]
            if take is not None and short not in take and check["id"] not in take:
                continue
            level = base.get("levels", {}).get(short, base.get("levels", {}).get(check["id"], check["level"]))
            checks[check["id"]] = {**check, "level": level}
        missing = [t for t in (take or []) if not any(c["id"] in (t, f"{inner['name']}.{t}") for c in inner["checks"])]
        if missing:
            raise ValueError(f"gate {name} takes {missing} from {inner['name']}, which has no such check")
    for check in gate.get("checks", []):
        cid = f"{gate['name']}.{check['id']}"
        checks[cid] = {"id": cid, "kind": check["kind"], "values": check.get("values", {}),
                       "level": check.get("level", "warn"), "source": f"{gate['name']}@{gate['version']}"}
    return {"name": gate["name"], "version": gate["version"], "checks": list(checks.values()), "builds_on": used}


# ---- the checks: each takes (values, evidence, workspace) and returns (ok, detail) ----

class Evidence:
    """A folder holding `evidence.json` and the frames it names (paths relative to the folder)."""

    def __init__(self, folder):
        self.folder = Path(folder)
        path = self.folder / "evidence.json"
        self.data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def get(self, key, default=None):
        return self.data.get(key, default)

    def frame(self, name):
        rel = self.data.get("frames", {}).get(name)
        if not rel or not (self.folder / rel).exists():
            return None
        return Image.open(self.folder / rel).convert("RGB")


def _page_loads(values, ev, ws):
    if ev.get("loaded"):
        return True, "the page loaded"
    return False, ev.get("load_error") or "the page did not load"


def _no_console_errors(values, ev, ws):
    errors = ev.get("console_errors", [])
    return (not errors), (f"{len(errors)} console errors: " + "; ".join(errors[:3]) if errors else "no console errors")


def _draw_calls(values, ev, ws):
    calls = ev.get("draw_calls")
    if calls is None:
        return False, "no draw-call count recorded"
    least = values.get("min", 1)
    return calls >= least, f"{calls} draw calls (needs {least} or more)"


# The scene area is the frame without the HUD: top text strip, bottom hotbar band, a box around the crosshair. Same
# numbers as shot.mjs (B96, F075), so a replay and the agent's own tool agree.
SCENE = {"top": 0.07, "bottom": 0.87, "cross_half": 24}


def scene_shares(img, top=SCENE["top"], bottom=SCENE["bottom"], cross_half=SCENE["cross_half"]):
    """Shares of the scene area by colour (4 bits per channel), largest first."""
    w, h = img.size
    area = img.crop((0, int(h * top), w, int(h * bottom)))
    q = area.point(lambda v: v >> 4)  # 16 levels per channel
    counts = {}
    cx, cy = w // 2, h // 2 - int(h * top)
    for n, colour in q.getcolors(maxcolors=4096 * 4096) or []:
        counts[colour] = counts.get(colour, 0) + n
    cross = q.crop((cx - cross_half + 1, cy - cross_half + 1, cx + cross_half, cy + cross_half))
    for n, colour in cross.getcolors(maxcolors=4096 * 4096) or []:
        counts[colour] -= n
    total = sum(counts.values())
    return sorted((n / total for n in counts.values() if n > 0), reverse=True)


def _scene_not_sky(values, ev, ws):
    img = ev.frame(values.get("frame", "start"))
    if img is None:
        return False, "no frame to look at"
    shares = scene_shares(img)
    clusters = sum(1 for s in shares if s >= 0.05)
    empty = values.get("max_share", 0.98)
    if shares[0] >= empty or clusters < 2:
        return False, f"one colour covers {shares[0]:.1%} of the scene: nothing but sky or a flat fill is drawn"
    return True, f"largest colour {shares[0]:.1%}, {clusters} colours above 5 %"


def _scene_not_flat(values, ev, ws):
    img = ev.frame(values.get("frame", "start"))
    if img is None:
        return False, "no frame to look at"
    share = scene_shares(img)[0]
    flat = values.get("max_share", 0.70)
    return share < flat, f"one colour fills {share:.1%} of the view" + (" (camera against a block?)" if share >= flat
                                                                         else "")


def frame_change(a, b):
    """Share of pixels that differ between two frames of the same size."""
    if a.size != b.size:
        return 1.0
    diff = ImageChops.difference(a, b).convert("L").point(lambda v: 255 if v > 8 else 0)
    return diff.histogram()[255] / (a.size[0] * a.size[1])


def _frames_differ(values, ev, ws):
    first, second = values.get("frames", ["start", "after_input"])
    a, b = ev.frame(first), ev.frame(second)
    if a is None or b is None:
        return False, f"needs frames {first} and {second}"
    share = frame_change(a, b)
    least = values.get("min_share", 0.01)
    return share >= least, f"{share:.1%} of the pixels changed between {first} and {second} (needs {least:.0%})"


def _process_starts(values, ev, ws):
    proc = ev.get("process", {})
    return bool(proc.get("started")), "the process started" if proc.get("started") else "the process did not start"


def _no_traceback(values, ev, ws):
    err = ev.get("process", {}).get("stderr", "")
    found = "Traceback (most recent call last)" in err
    return (not found), ("a traceback: " + err.strip().splitlines()[-1][:200]) if found else "no traceback"


def _run(command, ws, timeout):
    try:
        p = subprocess.run(command, cwd=ws, shell=True, capture_output=True, text=True, timeout=timeout,
                           encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return None, f"timed out after {timeout} s"
    return p.returncode, (p.stdout + p.stderr).strip()[-400:]


def _command_runs(values, ev, ws):
    if ws is None:
        return False, "no workspace to run in"
    code, out = _run(values["command"], ws, values.get("timeout", 120))
    return code == 0, f"exit {code}: {out}" if code is not None else out


def _tests_pass(values, ev, ws):
    if ws is None:
        return False, "no workspace to run in"
    tests = values.get("tests", [])
    command = " ".join([values.get("command", "python -m pytest -q"), *tests])
    code, out = _run(command, ws, values.get("timeout", 300))
    return code == 0, (f"exit {code}: {out}" if code is not None else out)


# kind -> (function, the fill-in values it reads, what it checks)
KINDS = {
    "page_loads": (_page_loads, {}, "the page loads"),
    "no_console_errors": (_no_console_errors, {}, "no console errors or missing files while the page runs"),
    "draw_calls": (_draw_calls, {"min": 1}, "the page issues WebGL draw calls (B100)"),
    "scene_not_sky": (_scene_not_sky, {"frame": "start", "max_share": 0.98},
                      "the frame without the HUD is more than sky or one flat fill (B96)"),
    "scene_not_flat": (_scene_not_flat, {"frame": "start", "max_share": 0.70},
                       "no single colour fills most of the view (camera against a block)"),
    "frames_differ": (_frames_differ, {"frames": ["start", "after_input"], "min_share": 0.01},
                      "two frames differ: input moved the camera, or the game animates"),
    "process_starts": (_process_starts, {}, "the program's process starts"),
    "no_traceback": (_no_traceback, {}, "no Python traceback on stderr"),
    "command_runs": (_command_runs, {"command": "", "timeout": 120}, "a command exits 0 in the workspace"),
    "tests_pass": (_tests_pass, {"command": "python -m pytest -q", "tests": [], "timeout": 300},
                   "the named tests pass"),
}


def judge(resolved, evidence=None, workspace=None):
    """Run every check of a resolved gate. `evidence`: a folder (see `Evidence`); `workspace`: where commands run.
    Returns {"ok": no fail-level check failed, "checks": [{id, kind, level, ok, detail}]}."""
    ev = Evidence(evidence) if evidence else Evidence(Path("/nonexistent"))
    results = []
    for check in resolved["checks"]:
        fn = KINDS[check["kind"]][0]
        try:
            ok, detail = fn(check.get("values", {}), ev, workspace)
        except Exception as e:  # a broken product must not break the judge
            ok, detail = False, f"the check failed to run: {type(e).__name__}: {e}"
        results.append({"id": check["id"], "kind": check["kind"], "level": check["level"], "ok": ok, "detail": detail})
    return {"ok": all(r["ok"] for r in results if r["level"] == "fail"), "checks": results}


WEB_COLLECTOR = Path(__file__).with_name("gate_web.mjs")


def collect_web(resolved, workspace, out, wait_ms=4000, timeout=120):
    """Write web evidence for `workspace` into `out` with gate_web.mjs; the keys come from the gate's frames_differ
    checks. Returns the evidence folder."""
    keys = [k for c in resolved["checks"] if c["kind"] == "frames_differ" for k in c.get("values", {}).get("keys", [])]
    cmd = ["node", str(WEB_COLLECTOR), str(workspace), str(out), "--wait", str(wait_ms)]
    if keys:
        cmd += ["--keys", ",".join(keys)]
    subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return Path(out)


def replay(resolved, trial_folder):
    """Judge a stored trial again without a model: its `gate/` evidence folder and its `workspace/`."""
    folder = Path(trial_folder)
    ws = folder / "workspace"
    return judge(resolved, folder / "gate", ws if ws.exists() else None)
