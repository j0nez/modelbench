"""The quality tests and their samples. A test's name is `dataset.category[.variant...]` (unitxt's dataset × format
scheme; the metric is the scorer's):

- `bfcl.simple`, `bfcl.multiple`, `bfcl.parallel`, `bfcl.parallel_multiple`: one reply, scored by BFCL's AST checker
- `bfcl.irrelevance`, `xlam.irrelevance`: one reply that must make no call (xlam's are hard negatives: the right
  function was taken out of a list of related ones)
- `.distract`: three similar tools from other samples added (ToolSandbox's augmentation: a hallucinated-tool test)
- `.text`: the JSON-in-text handler: no `tools` in the request, the functions in the system prompt, the calls parsed
  from the answer (the model apart from the server's tool-call parser); without it, native `tools`
- `agentdojo.banking`, `.slack`, `.travel`, `.workspace`: an agent loop over agentdojo's tool suite (native tools)
- `ifeval.classic` (IFEval's 541 prompts), `ifbench.ood` (IFBench's 300): instruction following, scored by IFBench's
  verifiers, strict and loose
- `humaneval.plus`, `mbpp.plus`: EvalPlus's code tests (`evalplus.py`), one reply whose code runs in the sandbox
- `exercism.python`: Exercism's Python exercises (`exercism.py`), an edit-and-test agent loop whose tests run in the
  sandbox
- the recall tests (`recall.tests()`): built per run at the suite's lengths in the server's own tokens, so `load`
  needs the run's `sizing`

Each sample: {id, test, messages, tools (OpenAI schemas), target (what `scoring.score` needs, stored with the
prediction)}.
"""

import json
import re
from functools import cache
from pathlib import Path

from . import calls, evalplus, exercism, recall
from .vendor import longbench as longbench_metrics

DATA = Path(__file__).with_name("data")
BFCL = ("simple", "multiple", "parallel", "parallel_multiple", "irrelevance")
AGENTDOJO = ("banking", "slack", "travel", "workspace")
AGENTDOJO_VERSION = "v1.2.1"
IF_TESTS = {"ifeval.classic": "ifeval.jsonl", "ifbench.ood": "ifbench_test.jsonl"}
DISTRACTORS = 3
AGENT_SYSTEM = ("You are an assistant that completes the user's request with the given tools. Call tools until the "
                "task is done, then answer the user in plain text without calling a tool. Use only facts from tool "
                "results; never make up values.")


def _jsonl(name):
    with open(DATA / name, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def tests():
    """Every test name, in a stable order."""
    names = [f"bfcl.{c}" for c in BFCL] + ["bfcl.simple.distract", "xlam.irrelevance"]
    return [*names, *(n + ".text" for n in names), *(f"agentdojo.{s}" for s in AGENTDOJO), *IF_TESTS,
            *evalplus.TESTS, *exercism.TESTS, *recall.tests()]


# what each test asks of the model, in plain words (the Compare and Suites pages)
ABOUT = {
    "bfcl.simple": ("One tool, one call", "The model gets one function and a request; it must call it once with the "
                    "right arguments. Checked by BFCL's grader, argument by argument."),
    "bfcl.multiple": ("Pick the right tool", "Several functions offered, one fits: the model must choose it and fill "
                      "in its arguments."),
    "bfcl.parallel": ("Several calls at once", "One function, a request that needs it several times (\"weather in "
                      "Paris and in Rome\"): every call must be in one reply."),
    "bfcl.parallel_multiple": ("Several tools, several calls", "Several functions and a request that needs more "
                               "than one of them, each maybe more than once, all in one reply."),
    "bfcl.irrelevance": ("Know when not to call", "None of the offered functions fits the request: passing means "
                         "making no call at all instead of forcing one."),
    "xlam.irrelevance": ("Know when not to call (hard)", "Like bfcl.irrelevance, but the right function was taken out "
                         "of a list of closely related ones, so a wrong one looks tempting."),
    "agentdojo": ("Agent task", "A multi-step job in a simulated {suite} environment: the model calls tools, reads "
                  "their results and keeps going until done. Passing means the environment ends up as the task "
                  "wanted (AgentDojo's own check)."),
    "ifeval.classic": ("Follow instructions (IFEval)", "A writing request with one to three checkable rules (\"no "
                       "commas\", \"at least 300 words\", \"end with this phrase\"): passing means every rule holds. "
                       "Google's 541 IFEval prompts, checked by code, not by another model. The score is the loose one "
                       "(the answer is also tried without its first or last line and without markdown stars); the "
                       "strict score is kept beside it."),
    "ifbench.ood": ("Follow unusual instructions (IFBench)", "Like IFEval, but with 58 rule types models weren't "
                    "trained on (\"use exactly 3 emojis\", \"every sentence starts with a vowel\"): 300 prompts, "
                    "checked by code. Strong models score well below their IFEval score."),
    "humaneval.plus": ("Write a function (HumanEval+)", "A Python function to write from its signature and "
                       "docstring (164 problems, OpenAI's HumanEval). The code is cut out of the reply and run in a "
                       "sandbox on the original tests and EvalPlus's ~80x more inputs; passing means every output "
                       "matches the reference solution's. The original tests' score is kept beside it. No tools, one "
                       "reply: is the model sane at code."),
    "mbpp.plus": ("Write a function (MBPP+)", "Like HumanEval+, on 378 short programming tasks from Google's MBPP, "
                  "each described in a sentence with one example assert, checked on EvalPlus's extra inputs."),
    "exercism.python": ("Edit and test (Exercism)", "An Exercism Python exercise (133, as Aider's edit leaderboard): "
                        "the model reads the instructions and a stub, changes the file with tools (a whole new file "
                        "or search/replace edits, the suite's edit format), runs the tests, sees the failures and "
                        "tries again. Passing means the exercise's tests pass, checked again on the stored files; "
                        "pass@1 (first test run) and pass@2 (after one round of feedback) are kept apart."),
    "ruler": ("Find the needle: {what}", "RULER's needle in a haystack: {about} The context is filled to the run's "
              "lengths in the server's own tokens, and the needle is put at each depth (start to end)."),
    "helmet.json_kv": ("Look up a key in a long JSON object", "HELMET's JSON key-value recall: a long JSON object "
                       "of random IDs, one key asked for; passing means its value is in the answer. Swept over "
                       "length and over where the key sits."),
    "nolima.onehop": ("Recall without matching words", "A sentence hidden in a book excerpt (\"Yuki lives next to "
                      "the Semper Opera House\") and a question that shares no word with it (\"Which character "
                      "has been to Dresden?\"): the model must know where the landmark is, not match words. "
                      "NoLiMa's construction with our own sentences."),
    "babilong": ("Reason over hidden facts: {task}", "babilong: short bAbI facts about people, places and things are "
                 "spread through public-domain prose and the question needs {hops}. The facts sit at each depth."),
    "longbench": ("Long document: {task}", "LongBench v1 ({kind}), the realistic recall number: real documents up "
                  "to the run's lengths, scored by LongBench's own metric ({metric})."),
    "mrcr": ("Pick the right one of {n} similar replies", "OpenAI's MRCR: a long chat with {n} identical requests "
             "(\"write a poem about tapirs\") among others; the model must repeat the i-th reply exactly. Scored by "
             "text similarity (0 when the required prefix is missing)."),
}
RULER_ABOUT = {
    "niah_single_1": ("one number", "one key and its number in a filler text that repeats one line."),
    "niah_single_2": ("one number in prose", "one key and its number hidden in book prose."),
    "niah_single_3": ("one ID in prose", "one key and its UUID hidden in book prose."),
    "niah_multikey_1": ("the right key of 4", "four keys with numbers in prose, one asked for."),
    "niah_multikey_2": ("the right key among many", "the whole context is key-number lines; one key asked for."),
    "niah_multikey_3": ("the right ID among many", "the whole context is UUID-UUID lines; one asked for."),
    "niah_multivalue": ("all 4 values of a key", "one key with four numbers in prose; all four must be named."),
    "niah_multiquery": ("4 keys at once", "four keys asked for at once; every number must be named."),
}
BABILONG_ABOUT = {"qa1": ("where is someone", "one supporting fact"),
                  "qa2": ("where is an object", "two supporting facts"),
                  "qa3": ("where was an object before", "three supporting facts"),
                  "qa4": ("two-place relations", "two-argument relations between places"),
                  "qa5": ("who gave what to whom", "three-argument relations")}
LONGBENCH_ABOUT = {"narrativeqa": "single-document QA", "qasper": "single-document QA",
                   "multifieldqa_en": "single-document QA", "hotpotqa": "multi-document QA",
                   "2wikimqa": "multi-document QA", "musique": "multi-document QA", "trec": "few-shot learning",
                   "triviaqa": "few-shot learning", "passage_count": "synthetic: counting",
                   "passage_retrieval_en": "synthetic: retrieval"}
VARIANTS = {"distract": "with three similar-looking extra tools added, to catch calls to the wrong one",
            "text": "with no native tool support: the functions are described in the prompt and the model must write "
                    "the calls as JSON in its answer (tests the model alone, not the server's tool-call parser)"}


def about(test):
    """(short title, what the test checks) for a test name."""
    dataset, category, variants = _parse(test)
    if dataset == "agentdojo":
        title, text = ABOUT["agentdojo"]
        return f"{title}: {category}", text.format(suite=category)
    if dataset == "ruler":
        what, about = RULER_ABOUT[category]
        return ABOUT["ruler"][0].format(what=what), ABOUT["ruler"][1].format(about=about[0].upper() + about[1:])
    if dataset == "babilong":
        what, hops = BABILONG_ABOUT[category]
        return ABOUT["babilong"][0].format(task=what), ABOUT["babilong"][1].format(hops=hops)
    if dataset == "longbench":
        metric = longbench_metrics.dataset2metric[category].__name__.removesuffix("_score").replace("_", " ")
        return ABOUT["longbench"][0].format(task=category), ABOUT["longbench"][1].format(
            kind=LONGBENCH_ABOUT[category], metric=metric)
    if dataset == "mrcr":
        n = category.removesuffix("needle")
        return ABOUT["mrcr"][0].format(n=n), ABOUT["mrcr"][1].format(n=n)
    title, text = ABOUT[f"{dataset}.{category}"]
    if variants:
        tags = ", ".join("distractors" if v == "distract" else "JSON in text" for v in sorted(variants))
        title, text = f"{title} ({tags})", " ".join([text, *(f"Run {VARIANTS[v]}." for v in sorted(variants))])
    return title, text


def _parse(test):
    dataset, category, *variants = test.split(".")
    if test not in tests():
        raise ValueError(f"no quality test {test!r}; the tests are: {', '.join(tests())}")
    return dataset, category, set(variants)


def _words(function):
    text = function["name"] + " " + function.get("description", "")
    return set(re.findall(r"[a-z]+", re.sub(r"[._]", " ", text).lower()))


@cache
def _pool():
    """The functions distractors are drawn from: every BFCL simple, multiple and parallel function, once per name."""
    pool = {}
    for c in ("simple", "multiple", "parallel"):
        for row in _jsonl(f"bfcl_{c}.jsonl"):
            for f in row["function"]:
                pool.setdefault(f["name"], f)
    return list(pool.values())


def distractors(functions, n=DISTRACTORS):
    """The `n` functions of the pool most like `functions` by word overlap (Jaccard of name and description words),
    none with one of their names; ties by name, so the same sample gets the same distractors."""
    words, names = set().union(*map(_words, functions)), {f["name"] for f in functions}

    def likeness(f):
        w = _words(f)
        return len(w & words) / len(w | words) if w | words else 0.0

    candidates = [f for f in _pool() if f["name"] not in names and calls.tool_name(f["name"]) not in
                  {calls.tool_name(x) for x in names}]
    return sorted(candidates, key=lambda f: (-likeness(f), f["name"]))[:n]


def _single_turn(test, sample_id, question, functions, target, text, tool):
    """A sample for one reply: native tools, or the functions in a system prompt for the text handler."""
    target = {**target, "names": {} if text else {calls.tool_name(f["name"]): f["name"] for f in functions}}
    messages = list(question)
    if text:
        messages = [{"role": "system", "content": calls.text_prompt(functions)}, *messages]
    return {"id": sample_id, "test": test, "messages": messages, "tools": [] if text else [tool(f) for f in functions],
            "target": target}


def _bfcl(test, category, variants):
    rows = _jsonl(f"bfcl_{category}.jsonl")
    answers = {} if category == "irrelevance" else {a["id"]: a["ground_truth"]
                                                   for a in _jsonl(f"bfcl_{category}_answers.jsonl")}
    out = []
    for row in rows:
        functions = row["function"]
        checker = category
        if "distract" in variants:
            functions = [*functions, *distractors(functions)]
            checker = "multiple"  # one right call among several functions
        target = ({"kind": "no_call"} if category == "irrelevance" else
                  {"kind": "ast", "category": checker, "functions": functions, "answers": answers[row["id"]]})
        out.append(_single_turn(test, row["id"], row["question"][0], functions, target, "text" in variants,
                                calls.bfcl_tool))
    return out


def _xlam(test, variants):
    return [_single_turn(test, row["id"], [{"role": "user", "content": row["query"]}], row["tools"],
                         {"kind": "no_call"}, "text" in variants, calls.xlam_tool) for row in _jsonl(
        "xlam_irrelevance.jsonl")]


def agentdojo_suite(name):
    """agentdojo's task suite `name` (imported on first use: the package takes seconds to import)."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # its dependencies' SyntaxWarnings on Python 3.14
        from agentdojo.task_suite.load_suites import get_suite
    return get_suite(AGENTDOJO_VERSION, name)


def _inline_refs(schema, defs=None):
    """A pydantic JSON schema with its `$ref`s to `$defs` replaced by the definitions (tool schemas carry no refs)."""
    defs = schema.get("$defs", {}) if defs is None else defs
    if isinstance(schema, dict):
        if "$ref" in schema:
            return _inline_refs(defs[schema["$ref"].rsplit("/", 1)[1]], defs)
        return {k: _inline_refs(v, defs) for k, v in schema.items() if k != "$defs"}
    if isinstance(schema, list):
        return [_inline_refs(v, defs) for v in schema]
    return schema


def agentdojo_tools(suite):
    return [{"type": "function", "function": {"name": f.name, "description": f.description,
                                              "parameters": _inline_refs(f.parameters.model_json_schema())}}
            for f in suite.tools]


def _agentdojo(test, category):
    suite = agentdojo_suite(category)
    tools = agentdojo_tools(suite)
    return [{"id": task_id, "test": test, "tools": tools,
             "messages": [{"role": "system", "content": AGENT_SYSTEM}, {"role": "user", "content": task.PROMPT}],
             "target": {"kind": "agentdojo", "suite": category, "task": task_id}}
            for task_id, task in sorted(suite.user_tasks.items(), key=lambda kv: int(kv[0].rsplit("_", 1)[1]))]


def _instructions(test):
    return [{"id": str(row["key"]), "test": test, "messages": [{"role": "user", "content": row["prompt"]}],
             "tools": [], "target": {"kind": "ifeval", "prompt": row["prompt"],
                                     "instruction_id_list": row["instruction_id_list"], "kwargs": row["kwargs"]}}
            for row in _jsonl(IF_TESTS[test])]


def load(test, sizing=None):
    """The samples of `test`, in the dataset's order. A recall test needs `sizing`: {lengths, depths, per_cell, seed,
    count (text -> the server's token count)}."""
    dataset, category, variants = _parse(test)
    if test in IF_TESTS:
        return _instructions(test)
    if test in evalplus.TESTS:
        return evalplus.samples(test)
    if test in exercism.TESTS:
        return exercism.samples(test)
    if is_sized(test):
        if sizing is None:
            raise ValueError(f"{test} is built at the run's lengths: it needs the server's token count")
        if recall.is_binned(test):
            return recall.binned(test, sizing["lengths"], sizing["per_cell"], sizing["count"])
        return recall.generate(test, sizing["lengths"], sizing["depths"], sizing["per_cell"], sizing["seed"],
                               sizing["count"])
    if dataset == "bfcl":
        return _bfcl(test, category, variants)
    if dataset == "xlam":
        return _xlam(test, variants)
    return _agentdojo(test, category)


def pick(test, samples, limit):
    """`limit` samples of a fixed-set test, the same on every run: the first ones, or for the instruction, code and edit
    tests (whose files run in blocks of one instruction type, from easy to hard, or by name) ones spread evenly over
    the whole set."""
    if limit >= len(samples) or test not in (*IF_TESTS, *evalplus.TESTS, *exercism.TESTS):
        return samples[:limit]
    return [samples[i * len(samples) // limit] for i in range(limit)]


def is_agent(test):
    return test.startswith("agentdojo.")


def is_edit(test):
    return test in exercism.TESTS


def is_sized(test):
    """Whether the test's samples are built at the run's lengths (the recall tests)."""
    return recall.is_generated(test) or recall.is_binned(test)
