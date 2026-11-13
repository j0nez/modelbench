"""Seam 2: a model's reply, parsed and scored against real BFCL and xlam samples."""

import json

import pytest

from modelbench.quality import calls, datasets, scoring


def sample(test, sample_id):
    return next(s for s in datasets.load(test) if s["id"] == sample_id)


def reply(*tool_calls, answer="", finish="tool_calls", **extra):
    return {"calls": [{"name": n, "arguments": a} for n, a in tool_calls], "answer": answer, "reasoning": "",
            "finish_reason": finish, "error": None, **extra}


@pytest.mark.parametrize("raw", ['{"base": 10, "height": 5}', {"base": 10, "height": 5}])
def test_arguments_parse_as_a_string_or_an_object(raw):
    args, error = calls.parse_arguments(raw)
    assert args == {"base": 10, "height": 5} and error is None


def test_arguments_that_are_not_json_are_a_parse_error():
    args, error = calls.parse_arguments('{"base": 10, height')
    assert args is None and error


def test_a_right_simple_call_passes():
    s = sample("bfcl.simple", "simple_python_0")
    result = scoring.score(s["target"], reply(("calculate_triangle_area", '{"base": 10, "height": 5}')))
    assert result["value"] == 1.0 and result["passed"]


def test_a_dotted_bfcl_name_goes_to_the_server_without_dots_and_is_mapped_back():
    s = sample("bfcl.simple", "simple_python_1")
    assert [t["function"]["name"] for t in s["tools"]] == ["math_factorial"]
    assert scoring.score(s["target"], reply(("math_factorial", {"number": 5})))["passed"]


def test_a_wrong_argument_fails_with_the_checkers_reason():
    s = sample("bfcl.simple", "simple_python_0")
    result = scoring.score(s["target"], reply(("calculate_triangle_area", {"base": 10, "height": 6})))
    assert result["value"] == 0.0 and "height" in result["explanation"]


def test_parallel_calls_pass_in_any_order():
    s = sample("bfcl.parallel", "parallel_1")
    first, second = ({"b_field": 5, "area": 2, "d_time": t} for t in (4, 10))
    assert scoring.score(s["target"], reply(("calculate_em_force", second), ("calculate_em_force", first)))["passed"]


def test_json_in_text_is_parsed_from_a_fenced_block():
    fenced = 'Sure.\n```json\n[{"name": "math.factorial", "arguments": {"number": 5}}]\n```'
    found, error = calls.calls_from_text(fenced)
    assert found == [{"name": "math.factorial", "arguments": {"number": 5}}] and error is None
    s = sample("bfcl.simple.text", "simple_python_1")
    assert "math.factorial" in s["messages"][0]["content"] and not s["tools"]
    assert scoring.score(s["target"], reply(*[(c["name"], c["arguments"]) for c in found]))["passed"]


def test_plain_text_is_no_call_and_broken_json_is_a_parse_error():
    assert calls.calls_from_text("The answer is 42.") == ([], None)
    found, error = calls.calls_from_text('[{"name": "f", "arguments": {"x": 1}')
    assert found == [] and error


@pytest.mark.parametrize("test", ["bfcl.irrelevance", "xlam.irrelevance"])
def test_irrelevance_passes_only_without_a_call(test):
    s = datasets.load(test)[0]
    assert s["tools"]
    assert scoring.score(s["target"], reply(answer="None of these tools can do that.", finish="stop"))["passed"]
    name = s["tools"][0]["function"]["name"]
    assert not scoring.score(s["target"], reply((name, {})))["passed"]


def test_an_empty_answer_that_stops_is_a_failure_not_a_pass():
    s = datasets.load("bfcl.irrelevance")[0]
    result = scoring.score(s["target"], reply(answer="", finish="stop", reasoning="hmm " * 10))
    assert not result["passed"] and "empty answer" in result["explanation"]


def test_the_distraction_variant_adds_three_similar_tools_and_a_distractor_call_fails():
    plain, distract = sample("bfcl.simple", "simple_python_0"), sample("bfcl.simple.distract", "simple_python_0")
    assert len(distract["tools"]) == len(plain["tools"]) + 3
    assert scoring.score(distract["target"], reply(("calculate_triangle_area", {"base": 10, "height": 5})))["passed"]
    other = next(t["function"]["name"] for t in distract["tools"] if t["function"]["name"] != "calculate_triangle_area")
    assert not scoring.score(distract["target"], reply((other, {"base": 10, "height": 5})))["passed"]


def test_bfcl_types_become_json_schema():
    s = sample("bfcl.simple", "simple_python_0")
    params = s["tools"][0]["function"]["parameters"]
    assert params["type"] == "object" and params["properties"]["base"]["type"] == "integer"
    assert json.dumps(params)  # serialisable for the request


def test_text_and_loop_metrics_come_with_every_score():
    s = sample("bfcl.simple", "simple_python_0")
    args = {"base": 10, "height": 5}
    result = scoring.score(s["target"], reply(*[("calculate_triangle_area", args)] * 3, answer="x " * 100))
    assert result["metrics"]["loop"]["max_repeats"] == 3 and result["metrics"]["loop"]["looped"]
    assert result["metrics"]["answer"]["text_loop"] is True
