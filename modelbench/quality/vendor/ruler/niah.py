# Ported from NVIDIA/RULER, scripts/data/synthetic/niah.py, scripts/data/synthetic/constants.py (the `niah` template
# and answer prefix), scripts/eval/synthetic/constants.py (`string_match_all`) and scripts/synthetic.yaml (the eight
# niah configurations) (main @ db43f92ff634, 2026-11-03), Apache License 2.0: see LICENSE beside this file.
#
# Changes by modelbench:
# - `generate_input_output` is a function of its arguments instead of argparse globals, with its own random.Random
#   (seeded per sample) instead of the module-wide `random` seed; the tokenizer, binary search, manifest writing and
#   CLI are gone: modelbench sizes the haystack by the server's own token count (`quality.recall`).
# - The essay haystack is a list of sentences given by the caller (public-domain text instead of Paul Graham's
#   essays), so `num_haystack` counts sentences for it, not words, and nltk's sent_tokenize isn't needed.
# - `depth` (0..1), when given, puts the queried key's needles at that depth of the haystack, one after another; the
#   other keys' needles keep RULER's random depths. Without it, every needle gets a random depth as in RULER.
# - The template's answer prefix is appended to the question instead of being sent as the start of the model's
#   reply (chat servers can't continue a reply).
# - Words for keys come from wonderwords' noun and adjective lists (its package data): an adjective and a noun drawn
#   apart instead of one pick from all ~6 million pairs, which RULER builds in memory (the same distribution).
# ruff: noqa
import uuid
from functools import cache
from importlib import resources

NEEDLE = "One of the special magic {type_needle_v} for {key} is: {value}."
NOISE = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."
TEMPLATE = ("Some special magic {type_needle_v} are hidden within the following text. Make sure to memorize it. I will "
            "quiz you about the {type_needle_v} afterwards.\n{context}\nWhat are all the special magic "
            "{type_needle_v} for {query} mentioned in the provided text?")
ANSWER_PREFIX = " The special magic {type_needle_v} for {query} mentioned in the provided text are"

# Positions
DEPTHS = [round(i * 100 / 39) for i in range(40)]  # np.round(np.linspace(0, 100, num=40)).astype(int)

CONFIGS = {
    "niah_single_1": dict(type_haystack="noise", type_needle_k="words", type_needle_v="numbers", num_needle_k=1, num_needle_v=1, num_needle_q=1),
    "niah_single_2": dict(type_haystack="essay", type_needle_k="words", type_needle_v="numbers", num_needle_k=1, num_needle_v=1, num_needle_q=1),
    "niah_single_3": dict(type_haystack="essay", type_needle_k="words", type_needle_v="uuids", num_needle_k=1, num_needle_v=1, num_needle_q=1),
    "niah_multikey_1": dict(type_haystack="essay", type_needle_k="words", type_needle_v="numbers", num_needle_k=4, num_needle_v=1, num_needle_q=1),
    "niah_multikey_2": dict(type_haystack="needle", type_needle_k="words", type_needle_v="numbers", num_needle_k=1, num_needle_v=1, num_needle_q=1),
    "niah_multikey_3": dict(type_haystack="needle", type_needle_k="uuids", type_needle_v="uuids", num_needle_k=1, num_needle_v=1, num_needle_q=1),
    "niah_multivalue": dict(type_haystack="essay", type_needle_k="words", type_needle_v="numbers", num_needle_k=1, num_needle_v=4, num_needle_q=1),
    "niah_multiquery": dict(type_haystack="essay", type_needle_k="words", type_needle_v="numbers", num_needle_k=1, num_needle_v=1, num_needle_q=4),
}


@cache
def _word_lists():
    def read(name):
        text = resources.files("wonderwords").joinpath("assets", name).read_text(encoding="utf-8")
        return sorted({w.strip() for w in text.splitlines() if w.strip()})
    return read("adjectivelist.txt"), read("nounlist.txt")


def generate_random_number(rng, num_digits=7):
    lower_bound = 10**(num_digits - 1)
    upper_bound = 10**num_digits - 1
    return str(rng.randint(lower_bound, upper_bound))


def generate_random_word(rng):
    adjs, nouns = _word_lists()
    return f"{rng.choice(adjs)}-{rng.choice(nouns)}"


def generate_random_uuid(rng):
    return str(uuid.UUID(int=rng.getrandbits(128), version=4))


def generate_random(rng, type_needle):
    if type_needle == 'numbers':
        return generate_random_number(rng)
    elif type_needle == 'words':
        return generate_random_word(rng)
    elif type_needle == 'uuids':
        return generate_random_uuid(rng)
    else:
        raise NotImplementedError(f'{type_needle} is not implemented.')


def generate_input_output(rng, num_haystack, essay, type_haystack, type_needle_k, type_needle_v, num_needle_k,
                          num_needle_v, num_needle_q, depth=None):
    """(the question with its context, the answers, the needles' depths 0..1) of one sample."""
    num_needle_k = max(num_needle_k, num_needle_q)
    keys, values, needles = [], [], []
    for _ in range(num_needle_k):
        keys.append(generate_random(rng, type_needle_k))
        value = []
        for _ in range(num_needle_v):
            value.append(generate_random(rng, type_needle_v))
            needles.append(NEEDLE.format(
                type_needle_v=type_needle_v,
                key=keys[-1],
                value=value[-1],
            ))
        values.append(value)

    ## Query and Answer (drawn before the context here, so the queried needles are known when placing them)
    indices = rng.sample(range(num_needle_k), num_needle_q)
    queries = [keys[i] for i in indices]
    answers = [a for i in indices for a in values[i]]
    query = ', '.join(queries[:-1]) + ', and ' + queries[-1] if len(queries) > 1 else queries[0]

    queried = [n for i in indices for n in needles[i * num_needle_v:(i + 1) * num_needle_v]]
    others = [n for n in needles if n not in queried]
    rng.shuffle(others)

    # Context: a position in 0..1 for each needle, then the needles between the haystack's sentences
    if depth is None:
        placed = list(zip([d / 100 for d in rng.sample(DEPTHS, len(needles))], queried + others))
    else:
        placed = [(depth, n) for n in queried] + list(zip([d / 100 for d in rng.sample(DEPTHS, len(others))], others))
    if type_haystack == 'essay':
        if num_haystack <= len(essay):
            sentences = list(essay[:num_haystack])
        else:
            # Repeat haystack as many times as needed and slice to num_haystack
            repeats = (num_haystack + len(essay) - 1) // len(essay)  # Ceiling division
            sentences = (list(essay) * repeats)[:num_haystack]
        joiner = " "
    elif type_haystack == 'noise':
        sentences = [NOISE] * num_haystack
        joiner = "\n"
    elif type_haystack == 'needle':
        sentences = [NEEDLE.format(
            type_needle_v=type_needle_v,
            key=generate_random(rng, type_needle_k),
            value=generate_random(rng, type_needle_v),
        ) for _ in range(num_haystack)]
        joiner = "\n"
    else:
        raise NotImplementedError(f'{type_haystack} is not implemented.')
    # each needle goes before the haystack sentence at its depth (after the last one at depth 1), in `placed` order
    at = {}
    for position, needle in placed:
        at.setdefault(round(position * len(sentences)), []).append(needle)
    context = joiner.join([s for i in range(len(sentences) + 1)
                           for s in (*at.get(i, ()), *sentences[i:i + 1])])

    template = TEMPLATE + ANSWER_PREFIX
    if num_needle_q * num_needle_v == 1:
        template = template.replace('Some', 'A')
        template = template.replace('are all', 'is')
        template = template.replace('are', 'is')
        template = template.replace('answers', 'answer')
        type_needle_v = type_needle_v[:-1] # remove "s"

    input_text = template.format(
        type_needle_v=type_needle_v,
        context=context,
        query=query,
    )
    return input_text, answers


def string_match_all(preds, refs):
    score = sum([sum([1.0 if r.lower() in pred.lower() else 0.0 for r in ref]) / len(ref) for pred, ref in zip(preds, refs)]) / len(preds) * 100
    return round(score, 2)
