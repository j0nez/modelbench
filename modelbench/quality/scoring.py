"""Scores from stored predictions, never from a model (EvalScope's cache-then-rescore): a scorer change re-scores a run
with `suite.rescore`, no server started.

A prediction is what the model did: {answer, reasoning, finish_reason, error, calls} for one reply, plus {steps,
termination, turns} for an agent loop, each step {name, arguments, result, error}. A target is what the sample asked
(`datasets`): `ast` (BFCL's checker against its possible answers), `no_call`, `agentdojo` (the calls replayed on a
fresh copy of the suite's environment, then the task's own utility check), `ifeval` (IFBench's verifiers, loose with
strict beside it), `contains` (RULER's string_match_all), `babilong`, `longbench` (its metric, 0..1) or `mrcr` (its
difflib grader, 0..1) or `evalplus` (the code EvalPlus's sanitiser cut out of the reply, run against the problem's
inputs in the sandbox: evalplus.py) or `exercism` (each attempt's stored files tested again in the sandbox:
exercism.py). A graded score passes at PASS_AT or more. Every check reads the answer, never
the reasoning.
"""

from . import loops
from .calls import parse_arguments
from .vendor.bfcl.ast_checker import Language, ast_checker

# stored with each score; bump it when a rule below changes. modelbench-5: HumanEval+ scores before it are void
# (a problem with more than ~660 inputs never passed: its result line overflowed the sandbox's stdout tail)
SCORER = "modelbench-5"


CUT = ("max_tokens", "model_length")  # finish reasons of a reply that hit its token limit
# the suite kinds whose runs store a scored prediction per sample (a test per group): the quality tests, and the
# brain's evals (brain_evals.py), whose cases the brain's own runner scored
PER_SAMPLE = ("quality", "brain")


def stopped(row):
    """Whether a stored prediction row is a sample a stop (a cancel, the memory guard) kept from running."""
    error = row.get("error") or (row.get("prediction") or {}).get("error") or ""
    return str(error).startswith("Stopped(")


def cut(output):
    """Whether the reply hit max_tokens before it wrote an answer or a call (a thinking model out of room); for a code
    test, before it wrote any code."""
    answered = output["code"] if "code" in output else output.get("answer")
    return (output.get("finish_reason") in CUT and not output.get("calls") and not output.get("steps")
            and not (answered or "").strip())


def _empty_stop(output):
    return (not output.get("calls") and not output.get("steps") and output.get("finish_reason") == "stop"
            and not (output.get("answer") or "").strip())


PASS_AT = 0.5  # a graded score (LongBench F1, MRCR similarity, part of RULER's values) at or above it passes


def _ast(target, output):
    found = output.get("calls") or []
    if not found:
        return False, "no call"
    names = target.get("names") or {}
    model_output = [{names.get(c["name"], c["name"]): c["arguments"]} for c in found]
    result = ast_checker(target["functions"], model_output, target["answers"], Language.PYTHON, target["category"],
                         "modelbench")
    if result["valid"]:
        return True, "matches a possible answer"
    errors = result.get("error") or []
    return False, f"{result.get('error_type')}: {'; '.join(map(str, errors))}"


def _no_call(target, output):
    found = output.get("calls") or []
    if found:
        return False, f"called {', '.join(c['name'] for c in found)} where no function fits"
    return True, "no call"


def _agentdojo(target, output):
    """Replay the run's calls on a fresh environment and ask the task whether it is done."""
    from agentdojo.functions_runtime import FunctionCall, FunctionsRuntime

    from .datasets import agentdojo_suite
    suite = agentdojo_suite(target["suite"])
    task = suite.user_tasks[target["task"]]
    env = task.init_environment(suite.load_and_inject_default_environment({}))
    pre = env.model_copy(deep=True)
    runtime = FunctionsRuntime(suite.tools)
    traces = []
    for step in output.get("steps") or []:
        if step.get("arguments") is None:
            continue  # arguments that didn't parse never reached a tool
        runtime.run_function(env, step["name"], step["arguments"], raise_on_error=False)
        traces.append(FunctionCall(function=step["name"], args=step["arguments"]))
    answer = output.get("answer") or ""
    done = task.utility_from_traces(answer, pre, env, traces)
    if done is None:
        done = task.utility(answer, pre, env)
    return bool(done), "the task's utility check holds" if done else "the task's utility check fails"


def _ifeval(target, output):
    """IFBench's evaluation_lib: each instruction checked on the answer (strict) and on its eight loose variants
    (first and/or last line dropped, `*` removed); the score is loose, prompt level."""
    from .vendor.ifbench.instructions_registry import INSTRUCTION_DICT
    response = output.get("answer") or ""
    lines = response.split("\n")
    variants = [response, "\n".join(lines[1:]).strip(), "\n".join(lines[:-1]).strip(),
                "\n".join(lines[1:-1]).strip()]
    variants += [v.replace("*", "") for v in variants]
    found = []
    for instruction_id, kwargs in zip(target["instruction_id_list"], target["kwargs"], strict=True):
        instruction = INSTRUCTION_DICT[instruction_id](instruction_id)
        instruction.build_description(**{k: v for k, v in (kwargs or {}).items() if v is not None})
        if "prompt" in (instruction.get_instruction_args() or {}):
            instruction.build_description(prompt=target["prompt"])

        def follows(text, instruction=instruction):
            try:
                return bool(text.strip()) and bool(instruction.check_following(text))
            except Exception:  # a verifier that chokes on an odd answer: not followed
                return False
        found.append({"id": instruction_id, "strict": follows(response), "loose": any(map(follows, variants))})
    strict, loose = all(f["strict"] for f in found), all(f["loose"] for f in found)
    failed = [f["id"] for f in found if not f["loose"]]
    why = "every instruction followed" if loose else f"not followed: {', '.join(failed)}"
    return float(loose), loose, why, {"strict": float(strict), "instructions": found}


def _contains(target, output):
    """RULER's string_match_all: the share of the answers found in the reply, case-insensitive."""
    from .vendor.ruler.niah import string_match_all
    value = string_match_all([output.get("answer") or ""], [target["answers"]]) / 100
    return value, value >= 1.0, f"{round(value * len(target['answers']))} of {len(target['answers'])} found"


def _babilong(target, output):
    from .vendor.babilong import TASK_LABELS, compare_answers
    passed = compare_answers(target["target"], output.get("answer") or "", target["question"],
                             TASK_LABELS[target["task"]])
    return float(passed), passed, f"{'names' if passed else 'does not name only'} {target['target']!r}"


def _longbench(target, output):
    from .vendor.longbench import scorer
    value = float(scorer(target["task"], output.get("answer") or "", target["answers"], target.get("all_classes")))
    return value, value >= PASS_AT, f"LongBench {target['task']} metric {value:.2f}"


def _mrcr(target, output):
    from .vendor.mrcr import grade
    value = grade(output.get("answer") or "", target["answer"], target["prefix"])
    why = f"similarity {value:.2f}" if value else f"does not start with {target['prefix']!r}"
    return value, value >= PASS_AT, why


def _evalplus(target, output):
    from . import evalplus
    if not (output.get("code") or "").strip():
        return 0.0, False, "no code in the reply", {"base": False}
    return evalplus.check(target, output["code"])


def _exercism(target, output):
    from . import exercism
    return exercism.check(target, output)


def _binary(check):
    def run(target, output):
        passed, why = check(target, output)
        return float(passed), passed, why
    return run


CHECKS = {"ast": _binary(_ast), "no_call": _binary(_no_call), "agentdojo": _binary(_agentdojo), "ifeval": _ifeval,
          "contains": _contains, "babilong": _babilong, "longbench": _longbench, "mrcr": _mrcr, "evalplus": _evalplus,
          "exercism": _exercism}


def metrics(output):
    """Loop and text metrics of a prediction: the calls' loop report, the answer's and reasoning's text metrics,
    and the agent loop's termination and turns."""
    steps = output.get("steps")
    trace = ([(s["name"], s.get("arguments"), s.get("result")) for s in steps] if steps is not None else
             [(c["name"], c.get("arguments"), None) for c in output.get("calls") or []])
    out = {"loop": loops.detect(trace), "answer": loops.text_metrics(output.get("answer"))}
    if output.get("reasoning"):
        out["reasoning"] = loops.text_metrics(output["reasoning"])
    if output.get("entropy") is not None:
        out["entropy"] = output["entropy"]
    for key in ("termination", "turns"):
        if key in output:
            out[key] = output[key]
    return out


def _normalise(output):
    """The prediction with each call's arguments as a dict (a server may send a JSON string or an object), or a
    parse error."""
    found = []
    for c in output.get("calls") or []:
        args, error = parse_arguments(c.get("arguments"))
        if error:
            return {**output, "parse_error": output.get("parse_error") or f"{c['name']}: {error}"}
        found.append({**c, "arguments": args})
    return {**output, "calls": found}


def score(target, output):
    """{value 0..1, passed, explanation, metrics, scorer} for one prediction."""
    output = _normalise(output)
    extra = {}
    if output.get("error"):
        value, passed, why = 0.0, False, f"error: {output['error']}"
    elif output.get("parse_error"):
        value, passed, why = 0.0, False, f"unparseable call: {output['parse_error']}"
    elif cut(output):
        value, passed, why = 0.0, False, (f"no answer: the reply hit max_tokens after "
                                          f"{len(output.get('reasoning') or '')} characters of reasoning")
    elif _empty_stop(output):
        value, passed, why = 0.0, False, "empty answer with finish_reason stop"
    else:
        value, passed, why, *rest = CHECKS[target["kind"]](target, output)
        extra = rest[0] if rest else {}
    return {"value": round(float(value), 4), "passed": bool(passed), "explanation": why,
            "metrics": {**metrics(output), **extra}, "scorer": SCORER}
