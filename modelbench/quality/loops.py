"""Loop detection without a model: on an agent's tool calls and on text.

Calls: each call is canonicalised (keys sorted, nulls dropped, numbers rounded) and kept in a ring buffer of the last
WINDOW calls. A step is `identical` when its call is already in the buffer, `near` when a call to the same tool there
is over NEAR alike (difflib ratio), `ping_pong` when the last four calls run A B A B, and `no_progress` when the last
NO_PROGRESS results are the same (stronger than a repeated call: a read-only retry is legitimate, the same answer three
times is not). Rules after OpenHands' StuckDetector and research area 3.

Text: distinct-1/2/3 (unique n-grams over all), seq-rep-4 (the share of repeated 4-grams), the zlib compression ratio
(a loop compresses well), and the mean entropy of the top logprobs where a server gives them. `<think>` tags are
stripped first so a model writing them inline doesn't count as repeating itself.
"""

import difflib
import json
import math
import re
import zlib
from collections import Counter, deque

WINDOW = 12
NEAR = 0.9
NO_PROGRESS = 3
LOOP_REPEATS = 3          # one call this many times is a loop
TEXT_LOOP_SEQ_REP = 0.5   # half the 4-grams repeated ...
TEXT_LOOP_MIN_WORDS = 64  # ... in a text this long
ZLIB_MIN_BYTES = 100      # shorter texts compress badly whatever they say


def canonical(value):
    """A value with dict keys sorted, None values dropped and numbers rounded to 6 places."""
    if isinstance(value, dict):
        return {k: canonical(v) for k, v in sorted(value.items()) if v is not None}
    if isinstance(value, list | tuple):
        return [canonical(v) for v in value]
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int | float):
        rounded = round(float(value), 6)
        return int(rounded) if rounded.is_integer() else rounded
    if isinstance(value, str):
        return value.strip()
    return str(value)


def call_key(name, args):
    """The canonical text of a call: what `identical` compares."""
    return json.dumps([name, canonical(args or {})], sort_keys=True, ensure_ascii=False)


class LoopDetector:
    """Feed it an agent's calls in order with `add`; `report` counts the steps each rule flagged."""

    def __init__(self):
        self.calls = deque(maxlen=WINDOW)
        self.results = deque(maxlen=NO_PROGRESS)
        self.history = []
        self.counts = Counter()
        self.seen = Counter()

    def add(self, name, args, result=None):
        """One call and its result; the rules this step trips."""
        key = call_key(name, args)
        flags = []
        if key in self.calls:
            flags.append("identical")
        elif any(k.startswith(json.dumps([name])[:-1]) and difflib.SequenceMatcher(None, k, key).ratio() > NEAR
                 for k in self.calls):
            flags.append("near")
        self.history.append(key)
        last = self.history[-4:]
        if len(last) == 4 and last[0] == last[2] and last[1] == last[3] and last[0] != last[1]:
            flags.append("ping_pong")
        if result is not None:  # one reply's parallel calls have no results
            self.results.append(call_key("", {"r": result}))
            if len(self.results) == NO_PROGRESS and len(set(self.results)) == 1:
                flags.append("no_progress")
        self.calls.append(key)
        self.seen[key] += 1
        self.counts.update(flags)
        return flags

    def report(self):
        max_repeats = max(self.seen.values(), default=0)
        out = {rule: self.counts[rule] for rule in ("identical", "near", "ping_pong", "no_progress")}
        out["calls"], out["max_repeats"] = len(self.history), max_repeats
        out["looped"] = max_repeats >= LOOP_REPEATS or out["ping_pong"] > 0 or out["no_progress"] > 0
        return out


def detect(steps):
    """The loop report of a trace: [(name, args, result), ...]."""
    detector = LoopDetector()
    for name, args, result in steps:
        detector.add(name, args, result)
    return detector.report()


THINK_TAG = re.compile(r"</?think>")


def _ngrams(words, n):
    return [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]


def _distinct(words, n):
    grams = _ngrams(words, n)
    return round(len(set(grams)) / len(grams), 4) if grams else None


def text_metrics(text):
    """distinct-1/2/3, seq-rep-4, the zlib ratio and whether the text loops; think tags left out."""
    text = THINK_TAG.sub(" ", text or "")
    words = text.lower().split()
    grams = _ngrams(words, 4)
    seq_rep = round(1 - len(set(grams)) / len(grams), 4) if grams else 0.0
    data = text.encode("utf-8")
    zlib_ratio = round(len(zlib.compress(data, 9)) / len(data), 4) if len(data) >= ZLIB_MIN_BYTES else None
    return {"words": len(words), "distinct_1": _distinct(words, 1), "distinct_2": _distinct(words, 2),
            "distinct_3": _distinct(words, 3), "seq_rep_4": seq_rep, "zlib_ratio": zlib_ratio,
            "text_loop": len(words) >= TEXT_LOOP_MIN_WORDS and seq_rep >= TEXT_LOOP_SEQ_REP}


def mean_entropy(top_logprobs):
    """The mean entropy (nats) over tokens of each token's top logprobs, renormalised; None without any."""
    values = []
    for logprobs in top_logprobs:
        probs = [math.exp(lp) for lp in logprobs]
        total = sum(probs)
        if total > 0:
            values.append(-sum(p / total * math.log(p / total) for p in probs if p > 0))
    return sum(values) / len(values) if values else None
