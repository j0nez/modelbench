"""Long-context recall tests, built per run at the lengths the suite asks for, measured in the server's own tokens
(its /tokenize, or the recorded prompt tokens of calibration requests; never a client-side tokenizer).

Generated tests, swept over depth (where the needle or facts sit: 0 = the start of the context, 1 = the end):

- `ruler.<niah config>`: RULER's needle-in-a-haystack generator (`vendor/ruler/niah.py`), all eight configurations
- `helmet.json_kv`: HELMET's JSON key-value retrieval (lost-in-the-middle's construction, generated here: HELMET's
  own files ship only inside an 11 GB tarball); with RULER's niah_multikey_2, niah_multikey_3 and niah_multivalue it
  is HELMET's `recall_short` set
- `nolima.onehop`: a NoLiMa-style needle that shares no word with its question ("lives next to the Semper Opera
  House" / "has been to Dresden?"), our own data
- `babilong.qa1`..`qa5`: bAbI facts (babilong's 0k data) spread into public-domain prose (`vendor/babilong`)

Fixed data, binned by length (fetched by `modelbench fetch-data`): `longbench.<task>` (LongBench v1, English tasks,
`length <= 28000`) and `mrcr.<n>needle` (openai/mrcr).

A generated sample is a pure function of (test, seed, units, depth): `units` is the haystack size the sizing found
(sentences, pairs or lines) and is stored with the seed, so `rebuild` gives back the exact prompt without a server,
checked against the stored hash.
"""

import hashlib
import json
import random
import uuid
from functools import cache
from pathlib import Path

from .. import config
from .vendor import babilong
from .vendor import longbench as longbench_metrics
from .vendor.ruler import niah

DATA = Path(__file__).with_name("data")
LENGTHS = (4096, 12288, 24576)
DEPTHS = (0.0, 0.25, 0.5, 0.75, 1.0)
BABILONG = ("qa1", "qa2", "qa3", "qa4", "qa5")
LONGBENCH = tuple(longbench_metrics.dataset2metric)
MRCR = (2, 4, 8)
REDRAWS = 20  # draws of a sample before its length counts as too short for the test
FACT_WINDOW = 0.2  # babilong's facts sit in a window this wide of the noise, starting at depth × (1 - window)


class MissingData(ValueError):
    """A fixed-data test whose files `modelbench fetch-data` hasn't fetched yet."""


def tests():
    return [*(f"ruler.{c}" for c in niah.CONFIGS), "helmet.json_kv", "nolima.onehop",
            *(f"babilong.{t}" for t in BABILONG), *(f"longbench.{t}" for t in LONGBENCH),
            *(f"mrcr.{n}needle" for n in MRCR)]


def is_generated(test):
    return test.split(".")[0] in ("ruler", "helmet", "nolima", "babilong")


def is_binned(test):
    return test.split(".")[0] in ("longbench", "mrcr")


def datasets_dir():
    return config.home() / "datasets"


def _user(text):
    return [{"role": "user", "content": text}]


def digest(messages):
    return hashlib.sha256(json.dumps(messages, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def text_of(messages):
    """What a sample's prompt size is counted on: every message's content, one after another."""
    return "\n".join(m["content"] for m in messages)


@cache
def haystack():
    """Public-domain prose, one sentence a line (Thoreau's Walden, `data/README.md`)."""
    return (DATA / "haystack_walden.txt").read_text(encoding="utf-8").splitlines()


def essay(rng, units):
    """`units` sentences of the haystack from a random start, wrapping around."""
    sentences = haystack()
    start = rng.randrange(len(sentences))
    return [sentences[(start + i) % len(sentences)] for i in range(units)]


def _place(sentences, depth, needle):
    """`needle` before the sentence at `depth` of `sentences` (after the last one at depth 1)."""
    at = round(depth * len(sentences))
    return [*sentences[:at], needle, *sentences[at:]]


# generated tests: (rng, units, depth) -> (messages, the scorer's part of the target)

def _ruler(category):
    def make(rng, units, depth):
        cfg = niah.CONFIGS[category]
        text, answers = niah.generate_input_output(
            rng, units, essay(rng, units) if cfg["type_haystack"] == "essay" else (), depth=depth, **cfg)
        return _user(text), {"kind": "contains", "answers": answers}
    return make


JSON_KV = ("{context}\n\nExtract the value corresponding to the specified key in the JSON object below.\n\n{demos}"
           "Key: {question}\nCorresponding value:")  # HELMET data.py load_json_kv: user_template + system_template
JSON_KV_DEMO = "Key: {key}\nCorresponding value:{value}"
JSON_KV_SHOTS = 2  # configs/recall_short.yaml


def _uuid(rng):
    return str(uuid.UUID(int=rng.getrandbits(128), version=4))


def _json_kv(rng, units, depth):
    units = max(units, JSON_KV_SHOTS + 1)
    pairs = [(_uuid(rng), _uuid(rng)) for _ in range(units)]
    k = round(depth * (units - 1))
    key, value = pairs[k]
    demos = [pairs[i] for i in rng.sample([i for i in range(units) if i != k], JSON_KV_SHOTS)]
    context = "JSON data:\n{" + ",\n ".join(f"{json.dumps(a)}: {json.dumps(b)}" for a, b in pairs) + "}"
    text = JSON_KV.format(context=context, question=json.dumps(key), demos="\n\n".join(
        JSON_KV_DEMO.format(key=json.dumps(a), value=" " + json.dumps(b)) for a, b in demos) + "\n\n")
    return _user(text), {"kind": "contains", "answers": [value]}


# NoLiMa's construction, our own data: the needle names a landmark, the question the place it is in, and the two
# share no word, so finding the needle takes knowing where the landmark is (one hop), not matching words
NOLIMA = (
    ("Actually, {name} lives next to the Semper Opera House.", "Dresden"),
    ("{name} spent a whole summer sketching the Charles Bridge at dawn.", "Prague"),
    ("{name} once got lost in the souks of the old medina of Fez.", "Morocco"),
    ("{name} took a photo in front of the Sagrada Familia.", "Barcelona"),
    ("{name} ate a picnic lunch beside the Little Mermaid statue.", "Copenhagen"),
    ("{name} watched the sunrise turn Uluru a deep red.", "Australia"),
    ("{name} climbed the long staircase of the Potala Palace.", "Lhasa"),
    ("{name} rode a gondola under the Rialto Bridge.", "Venice"),
    ("{name} queued for hours to see the Terracotta Army.", "Xi'an"),
    ("{name} bought a scarf in a bazaar near the Hagia Sophia.", "Istanbul"),
    ("{name} wandered around Angkor Wat before breakfast.", "Cambodia"),
    ("{name} posed for a picture under the Atomium.", "Brussels"),
    ("{name} hiked the Inca Trail up to Machu Picchu.", "Peru"),
    ("{name} photographed the Petronas Towers at night.", "Malaysia"),
    ("{name} heard the bells ring inside Saint Basil's Cathedral.", "Russia"),
    ("{name} fed the deer that roam freely around Todai-ji.", "Japan"),
)
NOLIMA_QUESTION = "Which character has been to {place}?"
NOLIMA_NAMES = ("Yuki", "Stuart", "Katie", "Mandy", "Diego", "Calvin", "Megan", "Caroline", "Veronica", "Rodrigo",
                "Ingrid", "Tobias", "Priya", "Mateo", "Leila", "Gareth")
NOLIMA_PROMPT = ("Below is an excerpt from a book. Read it, then answer the question after it.\n\n{context}\n\n"
                 "Answer from what the excerpt says or clearly implies.\nQuestion: {question}\n"
                 "Reply with the name only.")


def _nolima(rng, units, depth):
    needle, place = rng.choice(NOLIMA)
    name = rng.choice(NOLIMA_NAMES)
    context = " ".join(_place(essay(rng, units), depth, needle.format(name=name)))
    return _user(NOLIMA_PROMPT.format(context=context, question=NOLIMA_QUESTION.format(place=place))), \
        {"kind": "contains", "answers": [name]}


@cache
def _babilong_rows():
    rows = {}
    with open(DATA / "babilong_0k.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            rows.setdefault(row["task"], []).append(row)
    return rows


def _babilong(task):
    def make(rng, units, depth):
        row = rng.choice(_babilong_rows()[task])
        start = depth * (1 - FACT_WINDOW)
        context = babilong.inject(row["facts"], essay(rng, units), start, start + FACT_WINDOW, rng)
        text = babilong.get_formatted_input(context, row["question"], **babilong.DEFAULT_PROMPTS[task])
        return _user(text), {"kind": "babilong", "task": task, "target": row["target"], "question": row["question"],
                             "row": row["id"]}
    return make


def maker(test):
    """The generator of a generated test: (rng, units, depth) -> (messages, scorer target)."""
    dataset, category = test.split(".", 1)
    if dataset == "ruler":
        return _ruler(category)
    if dataset == "babilong":
        return _babilong(category)
    return {"helmet.json_kv": _json_kv, "nolima.onehop": _nolima}[test]


def build(test, seed, units, depth):
    """A generated sample's messages and scorer target, the same every time for the same arguments."""
    return maker(test)(random.Random(seed), units, depth)


def sample_seed(base, test, length, depth, i):
    return random.Random(f"{base}:{test}:{length}:{depth}:{i}").randrange(2 ** 31)


def fit(make, length, count, guess=None):
    """(units, tokens): the most units whose prompt is at most `length` tokens, `make(units)` giving the prompt's
    text. The search ends early at 99 % of `length` or more. ValueError when one unit is already too long."""
    def tokens_at(n):
        return count(make(n))

    if guess is None:  # a line through two small prompts
        a, b = 8, 64
        ta, tb = tokens_at(a), tokens_at(b)
        guess = round(a + (length - ta) / max((tb - ta) / (b - a), 1e-3))
    n = max(1, guess)
    tokens = tokens_at(n)
    lo = hi = None  # (units, tokens) that fit / the fewest units known not to
    while lo is None:  # step down until it fits
        if tokens <= length:
            lo = (n, tokens)
        elif n == 1:
            raise ValueError(f"even the smallest prompt is longer than {length} tokens")
        else:
            hi = n
            n = max(1, min(n - 1, round(n * length / tokens)))
            tokens = tokens_at(n)
    while hi is None and lo[1] < 0.99 * length:  # step up until it doesn't
        n = max(lo[0] + 1, round(lo[0] * length / max(lo[1], 1)))
        tokens = tokens_at(n)
        if tokens <= length:
            lo = (n, tokens)
        else:
            hi = n
    while hi is not None and hi - lo[0] > 1 and lo[1] < 0.99 * length:  # halve the gap
        n = (lo[0] + hi) // 2
        tokens = tokens_at(n)
        if tokens <= length:
            lo = (n, tokens)
        else:
            hi = n
    return lo


def generate(test, lengths, depths, per_cell, base_seed, count):
    """The samples of a generated test: per length and depth `per_cell` of them, each sized by `count` (text ->
    tokens) to at most that length. A draw whose fixed part alone is too long (babilong's longest fact lists at a
    short length) is drawn again with the next seed."""
    make_test = maker(test)
    out = []
    for length in lengths:
        guess = None
        for depth in depths:
            for i in range(per_cell):
                for attempt in range(REDRAWS):
                    seed = sample_seed(base_seed, test, length, depth, f"{i}.{attempt}" if attempt else i)
                    try:
                        units, tokens = fit(lambda u, seed=seed, depth=depth: text_of(
                            make_test(random.Random(seed), u, depth)[0]), length, count, guess)
                        break
                    except ValueError:
                        if attempt == REDRAWS - 1:
                            raise ValueError(f"{test}: no sample fits {length} tokens") from None
                guess = units
                messages, target = make_test(random.Random(seed), units, depth)
                out.append({"id": f"{length}@{depth:g}#{i}", "test": test, "messages": messages, "tools": [],
                            "target": {**target, "length": length, "depth": depth, "seed": seed, "units": units,
                                       "tokens": tokens, "sha256": digest(messages)}})
    return out


# fixed data, binned by length

def _rows(path):
    if not path.exists():
        raise MissingData(f"{path} is missing: run `modelbench fetch-data` once")
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def _longbench(task, row):
    text = longbench_metrics.dataset2prompt[task].format(**row)
    return _user(text), {"kind": "longbench", "task": task, "answers": row["answers"],
                         "all_classes": row.get("all_classes")}


def _mrcr(row):
    messages = json.loads(row["prompt"])
    return [{"role": m["role"], "content": m["content"]} for m in messages], {
        "kind": "mrcr", "answer": row["answer"], "prefix": row["random_string_to_prepend"]}


def fixed_rows(test):
    """(row id, messages, scorer target) of a fixed-data test, in the file's order."""
    dataset, category = test.split(".", 1)
    if dataset == "longbench":
        for row in _rows(datasets_dir() / "longbench" / f"{category}.jsonl"):
            yield (row["_id"], *_longbench(category, row))
    else:
        for row in _rows(datasets_dir() / "mrcr" / f"{category}.jsonl"):
            yield (row["id"], *_mrcr(row))


def bin_of(tokens, lengths):
    """The smallest length at or above `tokens` (bins (0, l1], (l1, l2], ...), or None above the largest."""
    return next((length for length in sorted(lengths) if tokens <= length), None)


def binned(test, lengths, per_cell, count, chars_per_token=6):
    """The first `per_cell` rows of a fixed-data test in each length bin, by the server's token count; rows clearly
    too long (more characters than `chars_per_token` × the largest length) are skipped without counting."""
    need = {length: per_cell for length in lengths}
    cap = max(lengths) * chars_per_token
    out = []
    for row_id, messages, target in fixed_rows(test):
        text = text_of(messages)
        if len(text) > cap:
            continue
        tokens = count(text)
        length = bin_of(tokens, lengths)
        if length is None or not need[length]:
            continue
        need[length] -= 1
        out.append({"id": f"{length}:{row_id}", "test": test, "messages": messages, "tools": [],
                    "target": {**target, "length": length, "row": row_id, "tokens": tokens,
                               "sha256": digest(messages)}})
        if not any(need.values()):
            break
    return sorted(out, key=lambda s: s["target"]["length"])


def rebuild(test, target):
    """The exact messages a stored sample sent: generated again from its seed and units, or read again from the
    fetched data; ValueError when they don't hash to what the run stored."""
    if is_generated(test):
        messages, _ = build(test, target["seed"], target["units"], target["depth"])
    else:
        messages = next((m for row_id, m, _ in fixed_rows(test) if str(row_id) == str(target["row"])), None)
        if messages is None:
            raise ValueError(f"row {target['row']} is not in the fetched data of {test}")
    if digest(messages) != target["sha256"]:
        raise ValueError("the rebuilt prompt differs from the one the run sent (the generator or data changed)")
    return messages

