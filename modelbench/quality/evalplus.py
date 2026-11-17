"""The code tests: EvalPlus's HumanEval+ (164 problems, the original tests plus ~80x more inputs) and MBPP+ (378),
`humaneval.plus` and `mbpp.plus`. One reply per problem, no tools: pass@1 at the suite's pinned sampler.

- Data: EvalPlus's release files at pinned versions (`modelbench fetch-data`, sha256 checked) in
  `<MODELBENCH_HOME>/datasets/evalplus/<dataset>.jsonl`, unchanged.
- Prompt: what `evalplus.evaluate --backend openai --base-url` sends a chat model: one user message, EvalPlus's
  instruction and the problem's prompt in a python block.
- Prediction: the reply, and the code EvalPlus's sanitiser (vendor/evalplus) cuts out of it for the entry point,
  stored when the reply comes in. A reply cut at max_tokens before any code is `cut` (scoring.cut), not a failure.
- Score: the code in the sandbox (sandbox.py) against the problem's base and plus inputs, its outputs compared with
  the canonical solution's by EvalPlus's rules (vendor/evalplus/harness.py). Passing means every base and plus input
  passes; the base inputs alone (the original HumanEval/MBPP number) are kept beside it. `rescore` runs it again from
  the stored code, no model.
"""

import json
from functools import cache
from pathlib import Path

from . import recall, sandbox
from .vendor import evalplus as vendor

# dataset: (EvalPlus's release, version, sha256 of the .jsonl.gz)
RELEASES = {"humaneval": ("HumanEvalPlus", "v0.1.10",
                          "272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101"),
            "mbpp": ("MbppPlus", "v0.2.0", "af43697e8791c4c149bdfd6b489d8b5412507551ac20e28a439f650b8225db63")}
URL = "https://github.com/evalplus/{repo}_release/releases/download/{version}/{name}.jsonl.gz"
TESTS = {"humaneval.plus": "humaneval", "mbpp.plus": "mbpp"}
# evalplus/codegen.py's instruction_prefix for a chat model (provider/openai.py puts the prompt after it)
INSTRUCTION = ("Please provide a self-contained Python script that solves the following problem in a markdown code "
               "block:")
TIME_LIMIT_S = 60  # per problem, base and plus inputs together (EvalPlus's EVALPLUS_TIMEOUT_PER_TASK)
HARNESS = Path(vendor.__file__).with_name("harness.py")
RESULT = "@@evalplus-result@@"  # the line the harness prints its result on (harness.RESULT: it runs standalone)


def url(dataset):
    name, version, _ = RELEASES[dataset]
    return URL.format(repo=name.lower(), version=version, name=name)


def path(dataset):
    return recall.datasets_dir() / "evalplus" / f"{dataset}.jsonl"


@cache
def _problems(file):
    with open(file, encoding="utf-8") as f:
        return {row["task_id"]: row for row in map(json.loads, f) if row}


def problems(dataset):
    """{task_id: problem} of a fetched dataset, in the file's order."""
    file = path(dataset)
    if not file.exists():
        raise recall.MissingData(f"{file} is missing: run `modelbench fetch-data` once")
    return _problems(str(file))


def prompt(problem):
    return f"{INSTRUCTION}\n```python\n{problem['prompt'].strip()}\n```"


def samples(test):
    dataset = TESTS[test]
    return [{"id": task_id, "test": test, "messages": [{"role": "user", "content": prompt(p)}], "tools": [],
             "target": {"kind": "evalplus", "dataset": dataset, "task_id": task_id, "entry_point": p["entry_point"]}}
            for task_id, p in problems(dataset).items()]


def extract(answer, entry_point):
    """The code EvalPlus would test from a reply: '' when it holds none. EvalPlus's fallback hands back the reply's
    first line when nothing parses; that is no code here (it fails the same, but a reply cut short counts as cut)."""
    code = vendor.sanitize(answer or "", entry_point).strip()
    return code if code and vendor.syntax_check(code) else ""


def check(target, code):
    """(value, passed, explanation, metrics) of `code` on the problem's inputs, run in the sandbox."""
    problem = {**problems(target["dataset"])[target["task_id"]], "dataset": target["dataset"]}
    run = sandbox.run_python({"harness.py": HARNESS.read_text(encoding="utf-8"), "candidate.py": code,
                              "problem.json": json.dumps(problem)}, "harness.py", time_limit_s=TIME_LIMIT_S)
    lines = [line for line in run.stdout.splitlines() if line.startswith(RESULT)]
    metrics = {"sandbox": {k: v for k, v in run.as_dict().items() if k not in ("stdout", "stderr")}}
    if run.timed_out:
        return 0.0, False, f"timed out after {TIME_LIMIT_S} s", {**metrics, "base": False}
    if run.over_memory:
        return 0.0, False, f"over the sandbox's {sandbox.MEMORY_MIB} MiB", {**metrics, "base": False}
    if not lines:  # the harness always prints its line when it ends normally: a clean exit without it is ours
        why = ("harness defect: exit code 0 but no result line in the sandbox's stdout, not a model failure"
               if run.exit_code == 0 else f"the check crashed (exit code {run.exit_code}): {run.stderr[-300:]}")
        return 0.0, False, why, {**metrics, "base": False}
    result = json.loads(lines[-1].removeprefix(RESULT))
    tests = {part: result[part] for part in ("base", "plus")}
    base = tests["base"][0] == tests["base"][1] > 0
    passed = base and tests["plus"][0] == tests["plus"][1] and not result["error"]
    why = (f"passes all {tests['base'][1]} base and {tests['plus'][1]} plus inputs" if passed else
           f"base {tests['base'][0]}/{tests['base'][1]}, plus {tests['plus'][0]}/{tests['plus'][1]}"
           + (f"; {result['error']}" if result["error"] else ""))
    return float(passed), passed, why, {**metrics, "base": base, "tests": tests, "first_fail": result["first_fail"]}
