"""Profiles: saved run configurations (ticket 13). A profile is a server and a model with their start settings, extra
flags, sampler, thinking switch and system prompt.

A run queued from a profile copies its values into the run's config, so a later edit of the profile doesn't change it,
and keeps the profile's name in `config.profile`. The profile's sampler overrides the suite's key by key, only where
set; when that changes the suite's sampler the run says so (`config.profile_sampler`), since suites pin the sampler so
that loop rates rank models, not samplers.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from . import request, worker
from .runs import RunError


@dataclass(frozen=True)
class Setting:
    """One server-start setting: its flag, and the values its dropdown offers (`choices` only, for a choice; known
    values to pick or type over, for a number)."""
    label: str
    flag: str
    kind: str = "number"    # number | choice | switch
    values: tuple = ()

    def argv(self, value):
        if self.kind == "switch":
            return [self.flag] if value else []
        if self.flag == LOAD_FLAG:
            return LOAD_MODES[value]
        return [self.flag, str(value)]


LOAD_FLAG = "load"  # not a flag: llama.cpp's load mode is one of three flag sets
LOAD_MODES = {"mmap": [], "no-mmap": ["--no-mmap"], "mlock": ["--mlock"]}
CACHE_TYPES = ("f16", "q8_0", "q4_0")
BATCHES = (128, 256, 512, 1024, 2048, 4096)

# per server kind, in the order the form shows them and the argv gets them; a kind not listed takes ctx and extra
# flags only
START = {
    "llamacpp": {
        "ngl": Setting("GPU layers (-ngl)", "-ngl", values=(0, 99)),
        "n_cpu_moe": Setting("MoE layers on the CPU (--n-cpu-moe)", "--n-cpu-moe", values=(0, 10, 20, 30, 40)),
        "cache_type_k": Setting("KV cache K", "--cache-type-k", "choice", CACHE_TYPES),
        "cache_type_v": Setting("KV cache V", "--cache-type-v", "choice", CACHE_TYPES),
        "flash_attn": Setting("flash attention", "--flash-attn", "choice", ("on", "off", "auto")),
        "batch": Setting("batch (-b)", "-b", values=BATCHES),
        "ubatch": Setting("micro-batch (-ub)", "-ub", values=BATCHES),
        # the brain's 1024: llama-server's own 8192 filled 16 GB of RAM and crashed it on 2026-11-11
        "cache_ram": Setting("prompt cache MiB (--cache-ram)", "--cache-ram", values=(0, 1024, 2048, 4096)),
        "load": Setting("load mode", LOAD_FLAG, "choice", tuple(LOAD_MODES)),
        "threads": Setting("threads (-t)", "-t", values=(4, 6, 8, 12, 16)),
    },
    "bmoe-server": {
        "ubatch": Setting("micro-batch (--ubatch)", "--ubatch", values=(256, 512, 1024, 2048)),
        "cache_mb": Setting("expert cache MiB (--cache-mb)", "--cache-mb", values=(2000, 3000, 4000)),
        "auto": Setting("let the planner place experts (--auto)", "--auto", "switch"),
    },
}
CTX_STEPS = (4096, 8192, 12288, 16384, 24576, 32768, 49152, 65536, 98304, 131072, 196608, 262144)


def ctx_choices(trained=None):
    """The context sizes a profile offers: 4k up to the model's trained length when known."""
    return [n for n in CTX_STEPS if trained is None or n <= trained] + (
        [trained] if trained and trained not in CTX_STEPS else [])


def check_start(kind, start):
    """ValueError naming the first start setting that `kind` doesn't take or whose value doesn't fit."""
    known = START.get(kind, {})
    for key, value in start.items():
        setting = known.get(key)
        if setting is None:
            raise ValueError(f"{key}: not a start setting of a {kind} server" +
                             (f" (its settings: {', '.join(known)})" if known else ""))
        if setting.kind == "choice" and value not in setting.values:
            raise ValueError(f"{key}: one of {', '.join(setting.values)}")
        if setting.kind == "switch" and not isinstance(value, bool):
            raise ValueError(f"{key}: on or off")
        if setting.kind == "number" and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
            raise ValueError(f"{key}: a whole number, 0 or more")


def start_flags(kind, start):
    """A profile's start settings as `kind`'s flags, in the order START lists them."""
    known = START.get(kind, {})
    return [arg for key, setting in known.items() if key in start for arg in setting.argv(start[key])]


def check(profile):
    """ValueError naming the first bad value of a profile as edited (a row with `server_kind`)."""
    check_start(profile["server_kind"], profile.get("start") or {})
    request.check_sampler(profile.get("sampler") or {})
    if profile.get("thinking", "") not in ("", *request.THINKING):
        raise ValueError("thinking: empty (the suite's), on or off")
    ctx = profile.get("ctx")
    if ctx is not None and (isinstance(ctx, bool) or not isinstance(ctx, int) or ctx < 256):
        raise ValueError("ctx: a whole number of tokens, 256 or more, or empty for the model's")


def flags(profile):
    """Every flag a start from the profile adds to the server's own: its start settings, then its extra flags."""
    return [*start_flags(profile["server_kind"], profile["start"]), *profile["flags"]]


def _profile(store, name):
    profile = store.profile(name)
    if profile is None:
        raise RunError(f"no profile {name!r}; `modelbench profiles` lists them")
    return profile


def enqueue(store, suite_name, profile_name, **overrides):
    """Queue `suite_name` with the profile's server, model, ctx, flags, sampler, thinking and system prompt: the run's
    id. `overrides` (not None) replace config keys as worker.enqueue's do."""
    return enqueue_profile(store, suite_name, _profile(store, profile_name), **overrides)


def enqueue_profile(store, suite_name, profile, keep_ctx=False, **overrides):
    """`enqueue` with a profile's values as given (a row as `Store.profile` returns it, maybe changed: a sweep's).
    A suite that needs more context than the profile's raises it, unless `keep_ctx` (a sweep over ctx)."""
    try:
        check(profile)
    except ValueError as exc:
        raise RunError(f"profile {profile['name']!r}: {exc}") from exc
    suite = store.suite(suite_name)
    if suite is None:
        raise RunError(f"no suite {suite_name!r}; `modelbench suites` lists them")
    own = suite["config"].get("sampler") or {}
    sampler = {**own, **profile["sampler"]}
    config = {"profile": profile["name"], "sampler": sampler, "profile_sampler": sampler != own}
    if profile["thinking"]:
        config["thinking"] = profile["thinking"]
    if profile["system_prompt"]:
        config["system_prompt"] = profile["system_prompt"]
    ctx = {"ctx": profile["ctx"]} if keep_ctx else {"profile_ctx": profile["ctx"]}
    return worker.enqueue(store, suite_name, profile["server"], profile["model"], **ctx, flags=flags(profile),
                          **{**config, **{k: v for k, v in overrides.items() if v is not None}})


def import_brain(store, models_json, server_name):
    """A profile on `server_name` per model of the brain's models.json (its models added first), with the brain's ctx;
    the names added. The brain's sampling values live in BRAIN_HOME, which this app doesn't read: the owner types
    them."""
    store.import_brain_models(models_json)
    added = []
    for p in json.loads(Path(models_json).read_text(encoding="utf-8"))["profiles"]:
        if store.profile(p["name"]) is None:
            store.add_profile(p["name"], server_name, p["name"], ctx=int(p["ctx"]),
                              notes="from the brain's models.json: type its sampling values in")
            added.append(p["name"])
    return added
