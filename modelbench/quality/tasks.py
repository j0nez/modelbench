"""The quality tests as inspect_ai tasks. Each sample's solver asks the model and keeps what it did as the sample's
prediction (in the sample's store, so it lands in the .eval log); the scorer is `scoring.score` on that prediction.
`rows` reads a finished log back as one row per sample for the database.

One reply: native `tools` in the request (calls from the server's parser), or the JSON-in-text handler (calls parsed
from the answer); for a code test, the code EvalPlus's sanitiser cuts out of the answer is kept as `code`. The agent
loop (agentdojo): ask, run the calls on the suite's environment, feed the results back, until the model answers
without a call (`done`) or a ceiling ends it: `max_steps` (model turns, langgraph's recursion_limit 25), `max_errors`
(failed tool calls, τ²), `timeout` (the sample's seconds, checked between turns: one reply is bounded by the request
timeout instead), `max_tokens` (a reply cut at its token limit), `error` (the request failed). Reasoning (a reasoning
field or `<think>` written inline) is kept apart from the answer. An answer holding LM Studio's `[TOOL_REQUEST]`
fallback is a malformed call (`parse_error`), not a plain answer.

The edit loop (exercism.py): the same ask-and-run turns on an exercise's work directory, ended by `passed` (a test run
passed), `failed` (the attempts are used up), `gave-up` (end_session, or an answer without a call), `max-steps`,
`context-full` (the server says the prompt no longer fits, or the reply stopped at the context), `cut-reply` (a reply
cut at max_tokens), `looping` (loops.LoopDetector flags the calls), `timeout` or `error`. Files the tests haven't seen
when it ends get one more test run by the harness while attempts remain.
"""

import time

from inspect_ai import Task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageTool,
    ChatMessageUser,
    ContentReasoning,
    get_model,
)
from inspect_ai.scorer import Score, mean, scorer, stderr
from inspect_ai.solver import solver
from inspect_ai.tool import ToolInfo, ToolParams

from ..chat import split_inline_reasoning, tool_request_in
from ..runs import Stopped
from . import calls, datasets, evalplus, exercism, scoring
from .loops import LoopDetector

DEFAULTS = {"max_steps": 25, "max_errors": 10, "sample_time_limit_s": 900, "edit_format": "whole", "attempts": 2}
ROLES = {"system": ChatMessageSystem, "user": ChatMessageUser, "assistant": ChatMessageAssistant}


def tool_infos(tools):
    """OpenAI tool schemas as inspect's ToolInfo."""
    return [ToolInfo(name=t["function"]["name"], description=t["function"].get("description") or "",
                     parameters=ToolParams.model_validate(t["function"]["parameters"])) for t in tools]


def _reply(message):
    """(reasoning, answer) of an assistant message: a reasoning field and `<think>` written inline both go to the
    reasoning."""
    content = message.content if isinstance(message.content, list) else []
    reasoning = "\n".join(c.reasoning for c in content if isinstance(c, ContentReasoning) and c.reasoning)
    return split_inline_reasoning(reasoning, message.text or "")


def _entropy(output):
    """The mean top-logprob entropy of a reply, when the server sent logprobs."""
    from .loops import mean_entropy
    logprobs = output.choices[0].logprobs if output.choices else None
    if not logprobs:
        return None
    return mean_entropy([[t.logprob for t in token.top_logprobs or [token]] for token in logprobs.content])


def empty_prediction(error=None):
    """A one-reply prediction before (or without) a reply."""
    return {"calls": [], "answer": "", "reasoning": "", "finish_reason": None, "error": error}


def _raise_if_stopped(stop):
    reason = stop() if stop else None
    if reason:
        raise Stopped(reason)


def _report(progress, state, finished):
    if progress:
        progress(state.metadata["test"], finished)


@solver
def one_reply(text_handler, stop=None, progress=None):
    async def solve(state, generate):
        _raise_if_stopped(stop)
        _report(progress, state, False)
        tools = [] if text_handler else tool_infos(state.metadata["tools"])
        prediction = empty_prediction()
        try:
            output = await get_model().generate(state.messages, tools=tools)
        except Exception as exc:  # a server error is the model's result here, not the run's
            _raise_if_stopped(stop)  # unless a stop killed the server under the request
            prediction["error"] = f"{type(exc).__name__}: {exc}"
        else:
            message = output.message
            state.messages.append(message)
            prediction["reasoning"], prediction["answer"] = _reply(message)
            prediction["finish_reason"], prediction["entropy"] = output.stop_reason, _entropy(output)
            target = state.metadata["target"]
            if target["kind"] == "evalplus":
                prediction["code"] = evalplus.extract(prediction["answer"], target["entry_point"])
            if text_handler:
                prediction["calls"], prediction["parse_error"] = calls.calls_from_text(prediction["answer"])
            else:
                prediction["calls"] = [{"name": c.function, "arguments": c.arguments} for c in message.tool_calls or []]
                errors = [f"{c.function}: {c.parse_error}" for c in message.tool_calls or [] if c.parse_error]
                prediction["parse_error"] = "; ".join(errors) or (
                    None if message.tool_calls else tool_request_in(prediction["answer"]))
        state.store.set("prediction", prediction)
        _report(progress, state, True)
        return state

    return solve


def _run_call(runtime, env, call):
    """Run one of the model's calls on the environment: (step, the tool message's text)."""
    from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
    if call.parse_error:
        return {"name": call.function, "arguments": None, "result": None, "error": call.parse_error}, \
            f"Error: the arguments don't parse: {call.parse_error}"
    result, error = runtime.run_function(env, call.function, call.arguments, raise_on_error=False)
    text = f"Error: {error}" if error else tool_result_to_str(result)
    return {"name": call.function, "arguments": call.arguments, "result": None if error else text, "error": error}, text


@solver
def agent_loop(settings, stop=None, progress=None):
    async def solve(state, generate):
        _report(progress, state, False)
        from agentdojo.functions_runtime import FunctionsRuntime
        target = state.metadata["target"]
        suite = datasets.agentdojo_suite(target["suite"])
        env = suite.user_tasks[target["task"]].init_environment(suite.load_and_inject_default_environment({}))
        runtime, tools = FunctionsRuntime(suite.tools), tool_infos(state.metadata["tools"])
        steps, reasoning, answer, finish, error, termination, turns = [], [], "", None, None, None, 0
        started = time.monotonic()
        while termination is None:
            _raise_if_stopped(stop)
            if turns >= settings["max_steps"]:
                termination = "max_steps"
                break
            if time.monotonic() - started > settings["sample_time_limit_s"]:
                termination = "timeout"
                break
            try:
                output = await get_model().generate(state.messages, tools=tools)
            except Exception as exc:
                _raise_if_stopped(stop)
                error, termination = f"{type(exc).__name__}: {exc}", "error"
                break
            turns += 1
            message = output.message
            state.messages.append(message)
            think, answer = _reply(message)
            reasoning += [think] if think else []
            finish = output.stop_reason
            if not message.tool_calls:
                termination = "max_tokens" if finish in ("max_tokens", "model_length") else "done"
                break
            for c in message.tool_calls:
                step, text = _run_call(runtime, env, c)
                steps.append(step)
                state.messages.append(ChatMessageTool(content=text, tool_call_id=c.id, function=c.function))
            if sum(1 for s in steps if s["error"]) >= settings["max_errors"]:
                termination = "max_errors"
        state.store.set("prediction", {"steps": steps, "answer": answer, "reasoning": "\n\n".join(reasoning),
                                       "finish_reason": finish, "error": error, "termination": termination,
                                       "turns": turns, "parse_error": tool_request_in(answer)})
        _report(progress, state, True)
        return state

    return solve


def _edit_turn(output, ws, detector, settings, steps, state):
    """Run one reply's calls on the workspace: the termination they bring, or None to go on."""
    message = output.message
    if output.stop_reason == "model_length":
        return "context-full"
    if output.stop_reason == "max_tokens":
        return "cut-reply"
    if not message.tool_calls:
        return "gave-up"
    end = None
    for c in message.tool_calls:
        if end:  # the session ended earlier in this reply: its later calls don't run
            text, error = "Error: the session has ended", "after the end"
        elif c.parse_error:
            text, error = f"Error: the arguments don't parse: {c.parse_error}", c.parse_error
        else:
            text, error = ws.call(c.function, c.arguments)
        steps.append({"name": c.function, "arguments": None if c.parse_error else c.arguments, "result": text,
                      "error": error})
        state.messages.append(ChatMessageTool(content=text, tool_call_id=c.id, function=c.function))
        detector.add(c.function, c.arguments, text)
        if end or error:
            continue
        if c.function == "run_tests" and ws.attempts[-1]["passed"]:
            end = "passed"
        elif c.function == "run_tests" and len(ws.attempts) >= settings["attempts"]:
            end = "failed"
        elif c.function == "end_session":
            end = "gave-up"
    return end or ("looping" if detector.report()["looped"] else None)


@solver
def edit_loop(settings, stop=None, progress=None):
    async def solve(state, generate):
        _report(progress, state, False)
        exercise = exercism.exercises()[state.metadata["target"]["exercise"]]
        tools = tool_infos(exercism.tools(settings["edit_format"]))
        steps, reasoning, answer, finish, error, termination, turns = [], [], "", None, None, None, 0
        detector, started = LoopDetector(), time.monotonic()
        with exercism.Workspace(exercise, settings["edit_format"]) as ws:
            while termination is None:
                _raise_if_stopped(stop)
                if turns >= settings["max_steps"]:
                    termination = "max-steps"
                    break
                if time.monotonic() - started > settings["sample_time_limit_s"]:
                    termination = "timeout"
                    break
                try:
                    output = await get_model().generate(state.messages, tools=tools)
                except Exception as exc:
                    _raise_if_stopped(stop)
                    error = f"{type(exc).__name__}: {exc}"
                    termination = "context-full" if exercism.context_full(exc) else "error"
                    break
                turns += 1
                state.messages.append(output.message)
                think, answer = _reply(output.message)
                reasoning += [think] if think else []
                finish = output.stop_reason
                termination = _edit_turn(output, ws, detector, settings, steps, state)
            if termination != "error" and len(ws.attempts) < settings["attempts"] and ws.untested():
                ws.run_tests(by="harness")
            state.store.set("prediction", {
                "steps": steps, "answer": answer, "reasoning": "\n\n".join(reasoning), "finish_reason": finish,
                "error": error if termination == "error" else None, "end_error": error, "termination": termination,
                "turns": turns, "attempts": ws.attempts, "files": ws.files(), "edit_errors": ws.edit_errors,
                "edit_format": settings["edit_format"]})
        _report(progress, state, True)
        return state

    return solve


@scorer(metrics=[mean(), stderr()])
def prediction_scorer():
    async def score(state, target):
        prediction = state.store.get("prediction")
        if prediction is None:
            return Score(value=0.0, explanation="no prediction")
        s = scoring.score(state.metadata["target"], prediction)
        return Score(value=s["value"], explanation=s["explanation"], metadata={"metrics": s["metrics"], "score": s})

    return score


def _message(m):
    return ROLES[m["role"]](content=m["content"])


def build(test, samples, settings, stop=None, progress=None):
    """The inspect task of `test` over `samples` (datasets.load's). `stop()` returns a reason once the run must end;
    `progress(test, finished)` hears each sample start and end."""
    dataset = MemoryDataset([Sample(id=s["id"], input=[_message(m) for m in s["messages"]],
                                    metadata={"test": test, "target": s["target"], "tools": s["tools"]})
                             for s in samples], name=test)
    solve = (agent_loop(settings, stop, progress) if datasets.is_agent(test) else
             edit_loop(settings, stop, progress) if datasets.is_edit(test) else
             one_reply(test.endswith(".text"), stop, progress))
    return Task(dataset=dataset, solver=solve, scorer=prediction_scorer(), name=test)


def rows(log):
    """A finished task's samples as database rows: test, sample id, epoch, target, prediction, score (the one the
    scorer gave, so a code test's solution runs once), tokens, seconds, error."""
    out = []
    for sample in log.samples or []:
        prediction = (sample.store or {}).get("prediction")
        target = sample.metadata["target"]
        usage = list((sample.model_usage or {}).values())
        error = sample.error.message if sample.error else None
        scored = None
        if prediction is None:
            prediction = empty_prediction(error)
        else:
            given = (sample.scores or {}).get("prediction_scorer")
            scored = given and (given.metadata or {}).get("score")
        out.append({"test": sample.metadata["test"], "sample_id": str(sample.id), "epoch": sample.epoch,
                    "target": target, "prediction": prediction, "score": scored or scoring.score(target, prediction),
                    "input_tokens": sum(u.input_tokens or 0 for u in usage),
                    "output_tokens": sum(u.output_tokens or 0 for u in usage),
                    "time_s": sample.total_time, "error": error})
    return out
