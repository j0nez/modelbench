"""Experiments (benchmarking ticket 03): a question answered by runs, its arms (a profile plus changes), its suites
and the repeats each suite gets per arm.

An experiment is written as a TOML file (`load`), checked whole and stored (`create`), then queued (`queue`): per
arm in order, per suite in order, its repeats together, each a run from the arm's profile with the arm's changes
(`profiles.enqueue_profile`, as a sweep's runs are). Every run belongs to its experiment and arm (`runs.experiment_id`,
`runs.arm_id`) and records its repeat and seed in its config, so `run.json` names all three.

Arm changes so far: server `start` settings and extra `flags`, `sampler`, `ctx`, `system_prompt`, `thinking`,
`suite` (any setting of a suite's runner, checked by its `check_config`) and `request` (the request proxy's rules:
`set`, `force` and `drop` fields, `proxy.check_rules`). Later tickets add the tool list (11), engine (17), workflow
(22), tool kind (36) and network (34).

A sampler arm (ticket 04, Q14) reaches every client, not only modelbench's requests: the run's sampler becomes the
server's start flags where it takes them (`request.sampler_flags`) and forced request fields in the proxy. It is
refused on a server started with `--mtp` or `--ngram`, whose drafting needs greedy decoding.

Seeds: repeat k of every arm and suite gets seed `base + k - 1`, so arms share seeds repeat by repeat and differ only
by their changes; a fixed seed would make a failed session repeat to the token (F047). The seed is the request's
`seed`, and on bmoe-server also its `--seed` flag: bmoe drops request sampler fields (F102, D055).

Greedy arms: a repeat of a quality or sessions suite on an arm that decodes greedily would give the same answers, so
it is refused; speed repeats are allowed (Q14). Whether an arm is greedy is read where the server takes it from:
bmoe-server only from its `--temp` flag, and `--mtp` or `--ngram` drafting needs greedy decoding (F102); other
servers from the request's temperature, else a `--temp` flag, else their own default, which samples.
"""

import secrets
import tomllib
from pathlib import Path

import tomli_w

from . import manifest, profiles, proxy, request, suite_settings, worker
from .quality.scoring import PER_SAMPLE
from .runs import RunError

CHANGES = ("start", "flags", "sampler", "ctx", "system_prompt", "thinking", "suite", "request")
LATER = {"tools": "11", "tool_mode": "11", "catalog": "11", "engine": "17", "workflow": "22",
         "tool_kind": "36", "network": "34"}
REPEATS_DIFFER = (*PER_SAMPLE, "sessions")  # a greedy arm's repeats of these give the same answers
SEED_LIMIT = 2 ** 31
DRAFTING = ("--mtp", "--ngram", "--poly-mtp")  # --poly-mtp: PolyStrata's draft model (adapters.PolyStrataServer)


def load(path):
    """An experiment file in its stored shape: {question, origin, notes, seed, suites, repeats {suite: n}, arms [{label,
    profile, changes}]}. ValueError naming the first bad field."""
    try:
        data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"{path}: not TOML: {exc}") from None
    return parse(data)


def parse(data):
    """`load`'s experiment from a parsed file."""
    if unknown := set(data) - {"question", "origin", "notes", "seed", "suites", "repeats", "arms"}:
        raise ValueError(f"unknown field {sorted(unknown)[0]!r}: an experiment has question, origin, notes, seed, "
                         "suites, repeats and arms")
    question = str(data.get("question") or "").strip()
    if not question:
        raise ValueError("question: what the experiment asks")
    origin = str(data.get("origin") or "own")
    if origin != "own" and not (origin[:1] == "B" and origin[1:].isdigit()):
        raise ValueError("origin: own, or the backlog row it answers (B117)")
    seed = data.get("seed")
    if seed is not None and (not _whole(seed) or not 0 <= seed < SEED_LIMIT):
        raise ValueError(f"seed: a whole number from 0 below {SEED_LIMIT}, or left out for a random one")
    suites = data.get("suites")
    if not isinstance(suites, list) or not suites or not all(isinstance(s, str) and s for s in suites):
        raise ValueError("suites: one or more suite names")
    if len(set(suites)) < len(suites):
        raise ValueError("suites: each suite once")
    repeats = _repeats(data.get("repeats", 1), suites)
    arms = data.get("arms")
    if not isinstance(arms, list) or not arms:
        raise ValueError("arms: one or more [[arms]] tables, each with a label and a profile")
    out = []
    for i, arm in enumerate(arms, start=1):
        if unknown := set(arm) - {"label", "profile", "changes"}:
            raise ValueError(f"arm {i}: unknown field {sorted(unknown)[0]!r}: an arm has label, profile and changes")
        label, profile = str(arm.get("label") or "").strip(), str(arm.get("profile") or "").strip()
        if not label or not profile:
            raise ValueError(f"arm {i}: a label and a profile")
        changes = arm.get("changes") or {}
        if not isinstance(changes, dict):
            raise ValueError(f"arm {label!r}: changes is a table")
        out.append({"label": label, "profile": profile, "changes": changes})
    if len({a["label"] for a in out}) < len(out):
        raise ValueError("arms: each label once")
    return {"question": question, "origin": origin, "notes": str(data.get("notes") or ""), "seed": seed,
            "suites": list(suites), "repeats": repeats, "arms": out}


def _whole(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _repeats(value, suites):
    """{suite: repeats} from one number for every suite or a table per suite (a suite left out runs once)."""
    if _whole(value):
        value = dict.fromkeys(suites, value)
    if not isinstance(value, dict):
        raise ValueError("repeats: a whole number, or a table of one per suite")
    if unknown := set(value) - set(suites):
        raise ValueError(f"repeats: {sorted(unknown)[0]!r} is not one of the experiment's suites")
    out = {s: value.get(s, 1) for s in suites}
    for suite, n in out.items():
        if not _whole(n) or n < 1:
            raise ValueError(f"repeats: {suite} takes a whole number, 1 or more")
    return out


def to_toml(experiment):
    """An experiment in `load`'s shape as the TOML file `load` reads back to the same experiment."""
    repeats = experiment["repeats"]
    same = len(set(repeats.values())) == 1
    data = {"question": experiment["question"], "origin": experiment["origin"]}
    if experiment.get("notes"):
        data["notes"] = experiment["notes"]
    if experiment.get("seed") is not None:
        data["seed"] = experiment["seed"]
    data["suites"] = experiment["suites"]
    data["repeats"] = next(iter(repeats.values())) if same else repeats
    data["arms"] = [{"label": a["label"], "profile": a["profile"], **({"changes": a["changes"]} if a["changes"]
                                                                       else {})} for a in experiment["arms"]]
    return tomli_w.dumps(data)


# checking an arm

def with_changes(profile, changes):
    """A copy of `profile` (a row as `Store.profile` returns it) with an arm's profile changes: start settings merged,
    flags added after the profile's, the sampler merged, ctx, system prompt and thinking replaced."""
    out = dict(profile)
    if "start" in changes:
        out["start"] = {**profile["start"], **changes["start"]}
    if "flags" in changes:
        out["flags"] = [*profile["flags"], *map(str, changes["flags"])]
    if "sampler" in changes:
        out["sampler"] = {**profile["sampler"], **changes["sampler"]}
    for key in ("ctx", "system_prompt", "thinking"):
        if key in changes:
            out[key] = changes[key]
    return out


def _flag_number(flags, names):
    """The number after the last of `names` in `flags`, or None (no such flag, or no number after it)."""
    value = None
    for i, f in enumerate(flags):
        if f in names and i + 1 < len(flags):
            value = flags[i + 1]
    try:
        return None if value is None else float(value)
    except ValueError:
        return None


def greedy_reason(kind, flags, sampler):
    """Why an arm decodes greedily on a `kind` server with these flags (the server's own and the run's) and request
    sampler, or None when it samples."""
    if kind == "bmoe-server":
        if drafting := [f for f in flags if f in DRAFTING]:
            return f"bmoe-server's {drafting[0]} drafting needs greedy decoding (F102)"
        temp = _flag_number(flags, ("--temp",))
        if temp is None or temp <= 0:
            return "bmoe-server samples only from its --temp flag, which is 0 or unset (F102)"
        return None
    if "temperature" in sampler:
        return "the sampler's temperature is 0" if sampler["temperature"] <= 0 else None
    temp = _flag_number(flags, ("--temp", "--temperature"))
    return "the server's --temp is 0" if temp is not None and temp <= 0 else None


def _plan(store, experiment):
    """Every arm checked against every suite, as [(arm, its profile with the changes, [(suite, suite changes,
    sampler)])]; RunError naming the first arm change, suite or repeat that can't run. Nothing is stored."""
    suites = []
    for name in experiment["suites"]:
        suite = store.suite(name)
        if suite is None:
            raise RunError(f"no suite {name!r}; `modelbench suites` lists them")
        suites.append(suite)
    plan = []
    for arm in experiment["arms"]:
        label, changes = arm["label"], arm["changes"]
        where = f"arm {label!r}"
        for key in changes:
            if key in LATER:
                raise RunError(f"{where}: {key} is not an arm change yet (ticket {LATER[key]} adds it)")
            if key not in CHANGES:
                raise RunError(f"{where}: {key!r} is not an arm change; the changes are {', '.join(CHANGES)}")
        profile = store.profile(arm["profile"])
        if profile is None:
            raise RunError(f"{where}: no profile {arm['profile']!r}; `modelbench profiles` lists them")
        if not isinstance(changes.get("flags", []), list):
            raise RunError(f"{where}: flags is a list")
        if not isinstance(changes.get("suite", {}), dict):
            raise RunError(f"{where}: suite is a table of suite settings")
        try:
            proxy.check_rules(changes.get("request", {}))
        except ValueError as exc:
            raise RunError(f"{where}: {exc}") from None
        try:
            arm_profile = with_changes(profile, changes)
            profiles.check(arm_profile)
        except (ValueError, TypeError) as exc:
            raise RunError(f"{where}: {exc}") from None
        kind = profile["server_kind"]
        server_flags = store.server(profile["server"])["flags"]
        if "sampler" in changes and (drafting := [f for f in [*server_flags, *profiles.flags(arm_profile)]
                                                  if f in DRAFTING]):
            raise RunError(f"{where}: a sampler arm on a server started with {drafting[0]} is refused: its drafting "
                           "needs greedy decoding (Q14, F102)")
        runs = []
        for suite in suites:
            name, pin = suite["name"], suite["config"].get("sampler")
            if "sampler" in changes and pin:
                raise RunError(f"{where}: suite {name!r} pins its sampler, so the arm's sampler would not reach it")
            setting = dict(changes.get("suite") or {})
            known = {f.key for f in suite_settings.fields(suite["kind"])}
            if unknown := [k for k in setting if k not in known]:
                raise RunError(f"{where}: {unknown[0]!r} is not a setting of suite {name!r} ({suite['kind']} runner)")
            try:
                suite_settings.check(suite["kind"], {**suite["config"], **setting})
            except ValueError as exc:
                raise RunError(f"{where}: suite {name!r}: {exc}") from None
            sampler = worker.run_sampler(store, pin, arm_profile["sampler"])["sampler"]
            try:
                as_flags = request.sampler_flags(kind, sampler) if "sampler" in changes else []
                if "sampler" in changes:  # the proxy forces the sampler too: no other rule may name its fields
                    rules = changes.get("request") or {}
                    proxy.check_rules({**rules, "force": {**rules.get("force", {}), **sampler, "seed": 0}})
            except ValueError as exc:
                raise RunError(f"{where}: {exc}") from None
            if experiment["repeats"][name] > 1 and suite["kind"] in REPEATS_DIFFER:
                why = greedy_reason(kind, [*server_flags, *profiles.flags(arm_profile), *as_flags], sampler)
                if why:
                    n = experiment["repeats"][name]
                    raise RunError(f"{where} is greedy ({why}): its {n} repeats of {suite['kind']} "
                                   f"suite {name!r} would give the same answers; give the arm a sampler that samples, "
                                   "or repeats 1 (speed repeats are fine)")
            runs.append((name, setting, sampler))
        plan.append((arm, arm_profile, runs))
    return plan


# store and queue

def create(store, experiment):
    """Check an experiment (`load`'s shape) whole and store it with its arms: its id. One without a seed gets a
    random one, stored, so its repeats' seeds are known before they run."""
    _plan(store, experiment)
    seed = experiment["seed"] if experiment["seed"] is not None else secrets.randbelow(SEED_LIMIT)
    return store.add_experiment({**experiment, "seed": seed})


def stored(store, experiment_id):
    """A stored experiment in `load`'s shape, with its seed."""
    exp = _experiment(store, experiment_id)
    return {"question": exp["question"], "origin": exp["origin"], "notes": exp["notes"], "seed": exp["seed"],
            "suites": exp["suites"], "repeats": exp["repeats"],
            "arms": [{"label": a["label"], "profile": a["profile"], "changes": a["changes"]}
                     for a in store.arms(experiment_id)]}


def _experiment(store, experiment_id):
    exp = store.experiment(experiment_id)
    if exp is None:
        raise RunError(f"no experiment {experiment_id}")
    return exp


def seed_of(base, repeat):
    """The seed of repeat `repeat` (from 1), the same for every arm and suite."""
    return (base + repeat - 1) % SEED_LIMIT


def _with_seed(kind, flags, seed):
    """The run's flags with the seed as a server flag where the server takes it only so (bmoe-server)."""
    if kind != "bmoe-server":
        return flags
    out, skip = [], False
    for f in flags:
        if skip:
            skip = False
        elif f == "--seed":
            skip = True
        else:
            out.append(f)
    return [*out, "--seed", str(seed)]


def queue(store, experiment_id):
    """Queue an experiment's runs at the end of the Queue: per arm in order, per suite in order, its repeats together;
    the run ids. Checked again first (a profile or suite may have changed since it was made): a refusal queues
    nothing. An experiment is queued once."""
    exp = _experiment(store, experiment_id)
    if done := store.runs_of_experiment(experiment_id):
        raise RunError(f"experiment {experiment_id} is queued already (runs {done[0]}-{done[-1]})")
    arms = {a["label"]: a for a in store.arms(experiment_id)}
    plan = _plan(store, stored(store, experiment_id))
    ids = []
    store.db.execute("BEGIN")
    try:
        for arm, arm_profile, suite_runs in plan:
            kind = arm_profile["server_kind"]
            for name, setting, sampler in suite_runs:
                for repeat in range(1, exp["repeats"][name] + 1):
                    seed = seed_of(exp["seed"], repeat)
                    sampled = {**sampler, "seed": seed}
                    flags, rules = arm_profile["flags"], dict(arm["changes"].get("request") or {})
                    if "sampler" in arm["changes"]:  # every client gets it: start flags, and forced by the proxy
                        flags = [*flags, *request.sampler_flags(kind, sampled)]
                        rules["force"] = {**rules.get("force", {}), **sampled}
                    seeded = {**arm_profile, "flags": _with_seed(kind, flags, seed)}
                    run_id = profiles.enqueue_profile(store, name, seeded, keep_ctx="ctx" in arm["changes"],
                                                      sampler=sampled, repeat=repeat, seed=seed,
                                                      request=rules or None, **setting)
                    store.update_run(run_id, experiment_id=experiment_id, arm_id=arms[arm["label"]]["id"])
                    ids.append(run_id)
    except BaseException:
        store.db.execute("ROLLBACK")
        raise
    store.db.execute("COMMIT")
    for run_id in ids:
        manifest.record(store, run_id)
    return ids


def show(store, experiment_id):
    """An experiment with its arms and, per arm, its runs (id, suite, repeat, seed, status), in queue order."""
    exp = _experiment(store, experiment_id)
    runs = [store.run(i) for i in store.runs_of_experiment(experiment_id)]
    arms = [{**a, "runs": [{"id": r["id"], "suite": r["suite"], "repeat": r["config"].get("repeat"),
                            "seed": r["config"].get("seed"), "status": r["status"]}
                           for r in runs if r["arm_id"] == a["id"]]} for a in store.arms(experiment_id)]
    return {**exp, "arms": arms}
