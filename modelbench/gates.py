"""Gates: the checks that decide whether a trial's product counts as built (ticket 21).

A gate is a filled-in structure: a name, a version, its own checks and the gates it builds on. A check has a kind, its
fill-in values and a level: `fail` decides the verdict, `warn` only reports. A gate's verdict is all its own checks plus
those of every gate it builds on; a `builds_on` entry can take single checks instead of all and change a check's level.

Gates live in `<home>/gates/<name>/v<N>.toml`. Editing a gate writes the next version; a `builds_on` entry without a
version uses the newest one at resolve time, so gates built on an edited gate pick it up for new trials. `resolve`
gives a self-contained copy (every check, with the version it came from) that a trial keeps, so its verdict never
changes. The library (`modelbench/library/gates`) seeds the home: a library gate whose own `version` the home has not
taken yet is written as the gate's next version, marked `library = <its version>`, so a library fix reaches the home
the same way an edit does. When the owner has edited the gate since (its newest version is not from the library), the
owner's edit stays the newest and the library version is not written.

A check starts at `warn` and decides nothing until the owner promotes it to `fail` after a **calibration**: replaying
the check on stored trials whose verdict is known (`calibrate`, B96) and finding it right on all of them. `promote`
writes the gate's next version with the level and when (`promoted`); stored versions and the copies trials kept do not
change.

A gate judges **evidence**, a folder with `evidence.json` and the frames it names: what a collector saw of the product
(`gate_web.mjs` for a web page) or what a stored trial kept. `judge` reads that folder only, so a stored trial can be
judged again without a model (replay). The program checks run their command in the workspace instead.
"""

import contextvars
import datetime
import json
import re
import subprocess
import tomllib
from pathlib import Path

import tomli_w
from PIL import Image, ImageChops

from . import config, procs

LIBRARY = Path(__file__).parent / "library"
LEVELS = ("fail", "warn")
NAME = re.compile(r"^[a-z0-9][a-z0-9-]*$")


def root():
    return config.home() / "gates"


# ---- storage and versions ----

def versions(name):
    folder = root() / name
    return sorted(int(p.stem[1:]) for p in folder.glob("v*.toml") if p.stem[1:].isdigit())


def _read(name, version):
    return tomllib.loads((root() / name / f"v{version}.toml").read_text(encoding="utf-8"))


def _write(gate, library=None):
    folder = root() / gate["name"]
    folder.mkdir(parents=True, exist_ok=True)
    have = versions(gate["name"])
    version = (have[-1] + 1) if have else 1
    data = {k: v for k, v in gate.items() if k not in ("version", "library")}
    if library is not None:
        data["library"] = library
    (folder / f"v{version}.toml").write_text(tomli_w.dumps({"version": version, **data}, multiline_strings=True),
                                            encoding="utf-8")
    return version


def seed_library():
    """Write each library gate whose version the home has not taken yet as that gate's next version, unless the
    owner edited the gate since its last library version. Returns the names written."""
    written = []
    for path in sorted((LIBRARY / "gates").glob("*.toml")):
        gate = tomllib.loads(path.read_text(encoding="utf-8"))
        stored = [_read(gate["name"], v).get("library") for v in versions(gate["name"])]
        if not stored or (stored[-1] is not None and gate["version"] not in stored):
            _write(gate, library=gate["version"])
            written.append(gate["name"])
    return written


def names():
    seed_library()
    return sorted(p.name for p in root().iterdir() if p.is_dir() and versions(p.name))


def load(name, version=None):
    """The stored gate `name` at `version` (the newest when None). KeyError when there is none."""
    seed_library()
    have = versions(name)
    if not have or (version is not None and version not in have):
        raise KeyError(f"no gate {name}" + (f" version {version}" if version is not None else ""))
    return _read(name, have[-1] if version is None else version)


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
    return _write(gate)


# ---- building on gates ----

def resolve(name, version=None):
    """A self-contained copy of the gate: its name and version, `checks` (each with `id` "<gate>.<check>", `gate`,
    `check`, `kind`, `values`, `level` and `source` "<gate>@<version>") and `builds_on` with the versions used. A check
    of a gate built on comes first; the gate's own check with the same id replaces it."""
    return _resolve(name, version, ())


def _pick(inner, wanted, gate):
    """The ids of `inner`'s checks that `wanted` names: a full id, or a short one that only one check has."""
    picked = {}
    for want in wanted:
        hits = [c["id"] for c in inner["checks"] if want in (c["id"], c["check"])]
        if not hits:
            raise ValueError(f"gate {gate} names {want!r} from {inner['name']}, which has no such check")
        if len(hits) > 1:
            raise ValueError(f"gate {gate} names {want!r} from {inner['name']}, which has {len(hits)} such checks "
                             f"({', '.join(hits)}): use the full id")
        picked[want] = hits[0]
    return picked


def _resolve(name, version, path):
    if name in path:
        raise ValueError(f"gates build on each other in a circle: {' -> '.join((*path, name))}")
    gate = load(name, version)
    checks, used = {}, []
    for base in gate.get("builds_on", []):
        inner = _resolve(base["gate"], base.get("version"), (*path, name))
        used.append({"gate": inner["name"], "version": inner["version"]})
        take = base.get("take")
        taken = set(_pick(inner, take, name).values()) if take is not None else None
        levels = {cid: base["levels"][want] for want, cid in _pick(inner, base.get("levels", {}), name).items()}
        for check in inner["checks"]:
            if taken is None or check["id"] in taken:
                checks[check["id"]] = {**check, "level": levels.get(check["id"], check["level"])}
    for check in gate.get("checks", []):
        cid = f"{gate['name']}.{check['id']}"
        checks[cid] = {"id": cid, "gate": gate["name"], "check": check["id"], "kind": check["kind"],
                       "values": check.get("values", {}), "level": check.get("level", "warn"),
                       "source": f"{gate['name']}@{gate['version']}"}
    for cid, mark in gate.get("promoted", {}).items():  # when the owner promoted the check to fail (`promote`)
        if cid in checks:
            checks[cid] = {**checks[cid], "promoted": mark}
    return {"name": gate["name"], "version": gate["version"], "checks": list(checks.values()), "builds_on": used}


# ---- the checks: each takes (values, evidence, workspace) and returns (ok, detail); `values` already holds the
# kind's defaults (KINDS) under the check's own ----

class Evidence:
    """A folder holding `evidence.json` and the frames it names (paths relative to the folder); None is no evidence."""

    def __init__(self, folder=None):
        self.folder = Path(folder) if folder else None
        path = self.folder / "evidence.json" if self.folder else None
        self.data = json.loads(path.read_text(encoding="utf-8")) if path and path.exists() else {}

    def get(self, key, default=None):
        return self.data.get(key, default)

    def frame(self, name):
        rel = self.data.get("frames", {}).get(name)
        if not rel or not (self.folder / rel).exists():
            return None
        return Image.open(self.folder / rel).convert("RGB")


def _page_loads(values, evidence, workspace):
    if evidence.get("loaded"):
        return True, "the page loaded"
    return False, evidence.get("load_error") or "the page did not load"


def _no_console_errors(values, evidence, workspace):
    errors = evidence.get("console_errors", [])
    return (not errors), (f"{len(errors)} console errors: " + "; ".join(errors[:3]) if errors else "no console errors")


def _draw_calls(values, evidence, workspace):
    calls = evidence.get("draw_calls")
    if calls is None:
        return False, "no draw-call count recorded"
    return calls >= values["min"], f"{calls} draw calls (needs {values['min']} or more)"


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


def _scene(values, evidence):
    """The scene shares of the check's frame, or None when the evidence has no such frame."""
    img = evidence.frame(values["frame"])
    return scene_shares(img) if img is not None else None


def _scene_not_sky(values, evidence, workspace):
    shares = _scene(values, evidence)
    if shares is None:
        return False, "no frame to look at"
    clusters = sum(1 for s in shares if s >= 0.05)
    if shares[0] >= values["max_share"] or clusters < 2:
        return False, f"one colour covers {shares[0]:.1%} of the scene: nothing but sky or a flat fill is drawn"
    return True, f"largest colour {shares[0]:.1%}, {clusters} colours above 5 %"


def _scene_not_flat(values, evidence, workspace):
    shares = _scene(values, evidence)
    if shares is None:
        return False, "no frame to look at"
    flat = shares[0] >= values["max_share"]
    return not flat, f"one colour fills {shares[0]:.1%} of the view" + (" (camera against a block?)" if flat else "")


def frame_change(a, b):
    """Share of pixels that differ between two frames of the same size."""
    if a.size != b.size:
        return 1.0
    diff = ImageChops.difference(a, b).convert("L").point(lambda v: 255 if v > 8 else 0)
    return diff.histogram()[255] / (a.size[0] * a.size[1])


def _frames_differ(values, evidence, workspace):
    first, second = values["frames"]
    a, b = evidence.frame(first), evidence.frame(second)
    if a is None or b is None:
        return False, f"needs frames {first} and {second}"
    share = frame_change(a, b)
    least = values["min_share"]
    return share >= least, f"{share:.1%} of the pixels changed between {first} and {second} (needs {least:.0%})"


def _process_starts(values, evidence, workspace):
    started = evidence.get("process", {}).get("started")
    return bool(started), "the process started" if started else "the process did not start"


def _no_traceback(values, evidence, workspace):
    err = evidence.get("process", {}).get("stderr", "")
    found = "Traceback (most recent call last)" in err
    return (not found), ("a traceback: " + err.strip().splitlines()[-1][:200]) if found else "no traceback"


# Called with the pid of every process a check starts, so a trial can put the agent's product in a Job Object
# (ticket 35); the default does nothing.
ADOPT = contextvars.ContextVar("gate_adopt", default=None)


def _adopt(proc):
    fn = ADOPT.get()
    if fn is not None:
        fn(proc.pid)


def _run(command, workspace, timeout):
    proc = subprocess.Popen(command, cwd=workspace, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace")
    _adopt(proc)
    try:
        out, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        procs.stop_tree(proc)
        return None, f"timed out after {timeout} s"
    return proc.returncode, out.strip()[-400:]


def _command_runs(values, evidence, workspace):
    if workspace is None:
        return False, "no workspace to run in"
    code, out = _run(values["command"], workspace, values["timeout"])
    return code == 0, f"exit {code}: {out}" if code is not None else out


def _tests_pass(values, evidence, workspace):
    if workspace is None:
        return False, "no workspace to run in"
    code, out = _run(" ".join([values["command"], *values["tests"]]), workspace, values["timeout"])
    return code == 0, f"exit {code}: {out}" if code is not None else out


# kind -> (function, the fill-in values it reads with their defaults)
KINDS = {
    "page_loads": (_page_loads, {}),
    "no_console_errors": (_no_console_errors, {}),  # console errors, uncaught exceptions and missing files (404)
    "draw_calls": (_draw_calls, {"min": 1}),  # B100
    "scene_not_sky": (_scene_not_sky, {"frame": "start", "max_share": 0.98}),  # B96
    "scene_not_flat": (_scene_not_flat, {"frame": "start", "max_share": 0.70}),
    # `keys`: what the web collector presses between the two frames (input moves the camera)
    "frames_differ": (_frames_differ, {"frames": ["start", "after_input"], "keys": [], "min_share": 0.01}),
    "process_starts": (_process_starts, {}),
    "no_traceback": (_no_traceback, {}),
    "command_runs": (_command_runs, {"command": "", "timeout": 120}),
    "tests_pass": (_tests_pass, {"command": "python -m pytest -q", "tests": [], "timeout": 300}),
}


# the kinds that judge what `collect_web` saw of a page; the others read the process or run in the workspace
WEB_KINDS = frozenset({"page_loads", "no_console_errors", "draw_calls", "scene_not_sky", "scene_not_flat",
                       "frames_differ"})


def judge(resolved, evidence=None, workspace=None):
    """Run every check of a resolved gate. `evidence`: a folder (see `Evidence`); `workspace`: where commands run.
    Returns {"ok": no fail-level check failed, "checks": [{id, kind, level, ok, detail}]}."""
    ev = Evidence(evidence)
    results = []
    for check in resolved["checks"]:
        fn, defaults = KINDS[check["kind"]]
        try:
            ok, detail = fn({**defaults, **check.get("values", {})}, ev, workspace)
        except Exception as e:  # a broken product must not break the judge
            ok, detail = False, f"the check failed to run: {type(e).__name__}: {e}"
        results.append({"id": check["id"], "kind": check["kind"], "level": check["level"], "ok": ok, "detail": detail})
    return {"ok": all(r["ok"] for r in results if r["level"] == "fail"), "checks": results}


WEB_COLLECTOR = Path(__file__).with_name("gate_web.mjs")


def collect_web(resolved, workspace, out, wait_ms=4000, timeout=120):
    """Write web evidence for `workspace` into `out` with gate_web.mjs; the keys come from the gate's frames_differ
    checks. Returns the evidence folder. RuntimeError when the collector wrote no evidence (it crashed or node is
    missing); a page that fails to load is evidence, not an error."""
    keys = [k for c in resolved["checks"] if c["kind"] == "frames_differ" for k in c.get("values", {}).get("keys", [])]
    cmd = ["node", str(WEB_COLLECTOR), str(workspace), str(out), "--wait", str(wait_ms)]
    if keys:
        cmd += ["--keys", ",".join(keys)]
    out = Path(out)
    (out / "evidence.json").unlink(missing_ok=True)
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
                                errors="replace")
    except OSError as e:
        raise RuntimeError(f"the web collector did not run: {e}") from e
    _adopt(proc)
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as e:
        procs.stop_tree(proc)  # node and the browser it launched: killing node alone leaves the browser running
        raise RuntimeError(f"the web collector did not run: {e}") from e
    if not (out / "evidence.json").exists():
        raise RuntimeError(f"the web collector exited {proc.returncode} without evidence: "
                           f"{(stderr or stdout)[-400:]}")
    return out


def replay(resolved, trial_folder):
    """Judge a stored trial again without a model: its `gate/` evidence folder and its `workspace/`."""
    folder = Path(trial_folder)
    ws = folder / "workspace"
    return judge(resolved, folder / "gate", ws if ws.exists() else None)


# ---- calibration and promotion (ticket 23) ----

def calibrate(resolved, cases):
    """Replay the checks of a resolved gate on stored trials whose verdict is known. `cases`: [{name, folder (a stored
    trial folder: `gate/` evidence, `workspace/`), expect: {check: "fail" | "pass"}}], a check named by its full id or
    a short one only one check has (ValueError otherwise). "fail" is a check that does not pass on that trial, a "flag"
    of a warn check included. Returns {gate, version, agrees, checks: {id: {agrees, cases: [{case, expected, got,
    agrees, detail}]}}}; `agrees` is true when every replay matched."""
    by_check = {}
    for case in cases:
        wanted = _pick(resolved, case.get("expect", {}), resolved["name"])
        if not wanted:
            continue
        replayed = {c["id"]: c for c in replay(resolved, case["folder"])["checks"]}
        for want, cid in wanted.items():
            expected = case["expect"][want]
            if expected not in ("fail", "pass"):
                raise ValueError(f"case {case.get('name')!r}: expect {want!r} is fail or pass, not {expected!r}")
            got = "pass" if replayed[cid]["ok"] else "fail"
            by_check.setdefault(cid, []).append({"case": case.get("name"), "expected": expected, "got": got,
                                                 "agrees": got == expected, "detail": replayed[cid]["detail"]})
    checks = {cid: {"agrees": all(c["agrees"] for c in rows), "cases": rows} for cid, rows in by_check.items()}
    return {"gate": resolved["name"], "version": resolved["version"],
            "agrees": all(c["agrees"] for c in checks.values()), "checks": checks}


def promote(name, check, report, now=None):
    """Promote `check` of the gate `name` to `fail`, as the gate's next version: the level and `promoted` (when, and on
    how many calibration cases). The check is the gate's own or one of a gate it builds on (then the level is set in
    the `builds_on` entry, and the gate built on stays as it is). Refused (ValueError) unless `report` is a `calibrate`
    of this gate in which the check was replayed on at least one trial and every replay matched. Returns the version."""
    resolved = resolve(name)
    cid = next(iter(_pick(resolved, [check], name).values()))
    if report.get("gate") != name:
        raise ValueError(f"the calibration is of another gate ({report.get('gate')}), not {name}")
    entry = report.get("checks", {}).get(cid)
    if not entry or not entry["cases"]:
        raise ValueError(f"no calibration of {cid}: replay it on stored trials with a known verdict first")
    if not entry["agrees"]:
        wrong = [str(c["case"]) for c in entry["cases"] if not c["agrees"]]
        raise ValueError(f"the calibration of {cid} disagrees with the known verdict of {', '.join(wrong)}")
    gate = load(name)
    own = cid[len(name) + 1:] if cid.startswith(f"{name}.") else None
    if own is not None and any(c["id"] == own for c in gate.get("checks", [])):
        for c in gate["checks"]:
            if c["id"] == own:
                c["level"] = "fail"
    else:
        for base in gate.get("builds_on", []):
            if cid in {c["id"] for c in _resolve(base["gate"], base.get("version"), (name,))["checks"]}:
                base["levels"] = {**base.get("levels", {}), cid: "fail"}
                break
    when = now or datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
    gate["promoted"] = {**gate.get("promoted", {}), cid: {"at": when, "cases": len(entry["cases"])}}
    return save(gate)
