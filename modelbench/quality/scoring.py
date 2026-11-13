"""Scores from stored predictions, never from a model (EvalScope's cache-then-rescore): a scorer change re-scores a run
with `suite.rescore`, no server started.

A prediction is what the model did: {answer, reasoning, finish_reason, error, calls} for one reply, plus {steps,
termination, turns} for an agent loop, each step {name, arguments, result, error}. A target is what the sample asked
(`datasets`): `ast` (BFCL's checker against its possible answers), `no_call`, or `agentdojo` (the calls replayed on a
fresh copy of the suite's environment, then the task's own utility check).
"""

from . import loops
from .calls import parse_arguments
from .vendor.bfcl.ast_checker import Language, ast_checker

SCORER = "modelbench-1"  # stored with each score; bump it when a rule below changes


def _empty_stop(output):
    return (not output.get("calls") and not output.get("steps") and output.get("finish_reason") == "stop"
            and not (output.get("answer") or "").strip())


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


CHECKS = {"ast": _ast, "no_call": _no_call, "agentdojo": _agentdojo}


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
    if output.get("error"):
        passed, why = False, f"error: {output['error']}"
    elif output.get("parse_error"):
        passed, why = False, f"unparseable call: {output['parse_error']}"
    elif _empty_stop(output):
        passed, why = False, "empty answer with finish_reason stop"
    else:
        passed, why = CHECKS[target["kind"]](target, output)
    return {"value": 1.0 if passed else 0.0, "passed": passed, "explanation": why, "metrics": metrics(output),
            "scorer": SCORER}
