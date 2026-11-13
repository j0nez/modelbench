"""The quality tests and their samples. A test's name is `dataset.category[.variant...]` (unitxt's dataset × format
scheme; the metric is the scorer's):

- `bfcl.simple`, `bfcl.multiple`, `bfcl.parallel`, `bfcl.parallel_multiple`: one reply, scored by BFCL's AST checker
- `bfcl.irrelevance`, `xlam.irrelevance`: one reply that must make no call (xlam's are hard negatives: the right
  function was taken out of a list of related ones)
- `.distract`: three similar tools from other samples added (ToolSandbox's augmentation: a hallucinated-tool test)
- `.text`: the JSON-in-text handler: no `tools` in the request, the functions in the system prompt, the calls parsed
  from the answer (the model apart from the server's tool-call parser); without it, native `tools`
- `agentdojo.banking`, `.slack`, `.travel`, `.workspace`: an agent loop over agentdojo's tool suite (native tools)

Each sample: {id, test, messages, tools (OpenAI schemas), target (what `scoring.score` needs, stored with the
prediction)}.
"""

import json
import re
from functools import cache
from pathlib import Path

from . import calls

DATA = Path(__file__).with_name("data")
BFCL = ("simple", "multiple", "parallel", "parallel_multiple", "irrelevance")
AGENTDOJO = ("banking", "slack", "travel", "workspace")
AGENTDOJO_VERSION = "v1.2.1"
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
    return [*names, *(n + ".text" for n in names), *(f"agentdojo.{s}" for s in AGENTDOJO)]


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
}
VARIANTS = {"distract": "with three similar-looking extra tools added, to catch calls to the wrong one",
            "text": "with no native tool support: the functions are described in the prompt and the model must write "
                    "the calls as JSON in its answer (tests the model alone, not the server's tool-call parser)"}


def about(test):
    """(short title, what the test checks) for a test name."""
    dataset, category, variants = _parse(test)
    if dataset == "agentdojo":
        title, text = ABOUT["agentdojo"]
        return f"{title}: {category}", text.format(suite=category)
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


def load(test):
    """The samples of `test`, in the dataset's order."""
    dataset, category, variants = _parse(test)
    if dataset == "bfcl":
        return _bfcl(test, category, variants)
    if dataset == "xlam":
        return _xlam(test, variants)
    return _agentdojo(test, category)


def is_agent(test):
    return test.startswith("agentdojo.")
