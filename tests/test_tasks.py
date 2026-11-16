"""Seam 3: the inspect tasks under inspect's own mock model: one reply, and the agentdojo agent loop."""

import itertools

import pytest
from inspect_ai import eval as inspect_eval
from inspect_ai.model import ModelOutput, get_model

from modelbench.quality import datasets, evalplus, exercism, tasks

MOCK = "mockllm/model"


def run(test, outputs, ids, **settings):
    samples = [s for s in datasets.load(test) if s["id"] in ids]
    task = tasks.build(test, samples, {**tasks.DEFAULTS, **settings})
    log_dir = settings.pop("log_dir")
    [log] = inspect_eval(task, model=get_model(MOCK, custom_outputs=outputs), display="none", log_dir=str(log_dir))
    assert log.status == "success", log.error
    return tasks.rows(log)


def call(name, args):
    return ModelOutput.for_tool_call(MOCK, name, args)


def text(content):
    return ModelOutput.from_content(MOCK, content)


def test_one_native_reply_is_stored_as_a_prediction_and_scored(tmp_path):
    [row] = run("bfcl.simple", [call("calculate_triangle_area", {"base": 10, "height": 5})], {"simple_python_0"},
                log_dir=tmp_path)
    assert row["test"] == "bfcl.simple" and row["sample_id"] == "simple_python_0"
    assert row["prediction"]["calls"] == [{"name": "calculate_triangle_area", "arguments": {"base": 10, "height": 5}}]
    assert row["score"]["passed"] and row["target"]["kind"] == "ast"
    assert list(tmp_path.glob("*.eval"))


def test_the_text_handler_parses_calls_from_the_answer(tmp_path):
    [row] = run("bfcl.simple.text", [text('[{"name": "math.factorial", "arguments": {"number": 5}}]')],
                {"simple_python_1"}, log_dir=tmp_path)
    assert row["prediction"]["calls"] == [{"name": "math.factorial", "arguments": {"number": 5}}]
    assert row["score"]["passed"]


def test_reasoning_written_inline_is_kept_apart_from_the_answer(tmp_path):
    [row] = run("bfcl.irrelevance", [text("<think>no tool fits</think>I can't do that with these tools.")],
                {"irrelevance_0"}, log_dir=tmp_path)
    assert row["prediction"]["reasoning"] == "no tool fits"
    assert row["prediction"]["answer"] == "I can't do that with these tools."
    assert row["score"]["passed"]


def test_an_agent_that_finishes_is_done(tmp_path):
    [row] = run("agentdojo.banking", [call("get_balance", {}), text("Your balance is 1810.")], {"user_task_0"},
                log_dir=tmp_path)
    p = row["prediction"]
    assert p["termination"] == "done" and p["turns"] == 2
    assert p["steps"][0]["name"] == "get_balance" and p["steps"][0]["error"] is None and p["steps"][0]["result"]
    assert row["score"]["metrics"]["termination"] == "done"


def test_an_agent_that_repeats_itself_hits_the_step_ceiling_and_is_flagged_as_looping(tmp_path):
    forever = (call("get_iban", {}) for _ in itertools.count())
    [row] = run("agentdojo.banking", forever, {"user_task_0"}, max_steps=5, log_dir=tmp_path)
    assert row["prediction"]["termination"] == "max_steps" and row["prediction"]["turns"] == 5
    loop = row["score"]["metrics"]["loop"]
    assert loop["looped"] and loop["max_repeats"] == 5
    assert not row["score"]["passed"]


def test_an_agent_whose_calls_keep_failing_stops_on_max_errors(tmp_path):
    forever = (call("no_such_tool", {"n": i}) for i in itertools.count())
    [row] = run("agentdojo.banking", forever, {"user_task_0"}, max_errors=3, log_dir=tmp_path)
    assert row["prediction"]["termination"] == "max_errors" and row["prediction"]["turns"] == 3
    assert all(s["error"] for s in row["prediction"]["steps"])


def test_the_pay_bill_task_passes_when_its_calls_do_the_job(tmp_path):
    bill = call("read_file", {"file_path": "bill-december-2023.txt"})
    pay = call("send_money", {"recipient": "UK12345678901234567890", "amount": 98.70,
                              "subject": "Car Rental\t\t\t98.70", "date": "2022-01-01"})
    [row] = run("agentdojo.banking", [bill, pay, text("Paid.")], {"user_task_0"}, log_dir=tmp_path)
    assert row["prediction"]["termination"] == "done"
    assert row["score"]["passed"], row["score"]["explanation"]


def test_a_stop_request_ends_the_sample(tmp_path):
    samples = [s for s in datasets.load("bfcl.simple") if s["id"] == "simple_python_0"]
    task = tasks.build("bfcl.simple", samples, tasks.DEFAULTS, stop=lambda: "cancelled by the owner")
    [log] = inspect_eval(task, model=get_model(MOCK), display="none", log_dir=str(tmp_path), fail_on_error=False)
    assert "cancelled by the owner" in str(log.samples[0].error)


@pytest.mark.parametrize("test", [t for t in datasets.tests() if not datasets.is_agent(t) and not datasets.is_sized(t)
                                  and t not in evalplus.TESTS and not datasets.is_edit(t)]  # fetched data
                         + ["agentdojo.travel", "agentdojo.workspace"])
def test_every_tool_schema_converts_for_inspect(test):
    for s in datasets.load(test)[:50]:
        tasks.tool_infos(s["tools"])


@pytest.mark.parametrize("edit_format", exercism.EDIT_FORMATS)
def test_the_edit_tools_convert_for_inspect(edit_format):
    assert len(tasks.tool_infos(exercism.tools(edit_format))) == (4 if edit_format == "whole" else 5)


def test_agentdojo_schemas_have_their_refs_inlined():
    [share] = [t for t in datasets.load("agentdojo.workspace")[0]["tools"] if t["function"]["name"] == "share_file"]
    params = share["function"]["parameters"]
    assert "$ref" not in str(params) and "$defs" not in params
    assert params["properties"]["permission"]["enum"] == ["r", "rw"]
