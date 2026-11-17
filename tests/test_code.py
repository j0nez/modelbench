"""The code tests (HumanEval+ and MBPP+): the reply's code cut out by EvalPlus's sanitiser, run against the problem's
inputs in the sandbox, compared with the canonical solution's outputs."""

import json

import pytest

from modelbench.quality import evalplus, scoring

ADD = {"task_id": "HumanEval/0", "entry_point": "add", "atol": 0,
       "prompt": 'def add(a, b):\n    """Add two numbers.\n    >>> add(1, 2)\n    3\n    """\n',
       "canonical_solution": "    return a + b\n", "base_input": [[1, 2]], "plus_input": [[10**20, 1], [-3, 3]]}
THIRD = {"task_id": "HumanEval/1", "entry_point": "third", "atol": 0,
         "prompt": 'def third(x: float) -> float:\n    """A third of x."""\n',
         "canonical_solution": "    return x / 3\n", "base_input": [[1.0]], "plus_input": [[2.0]]}
SHARED = {"task_id": "Mbpp/2", "entry_point": "similar_elements", "atol": 0,
          "prompt": '"""\nWrite a function to find the shared elements from the given two lists.\n"""\n',
          "canonical_solution": "\ndef similar_elements(a, b):\n  return tuple(set(a) & set(b))\n",
          "base_input": [[[3, 4, 5, 6], [5, 7, 4, 10]]], "plus_input": [[[1, 2], [2, 1]]]}
# as many inputs as HumanEval+'s largest problems: one boolean each no longer fits the sandbox's stdout tail
MANY = {**ADD, "task_id": "HumanEval/2", "base_input": [[i, 1] for i in range(10)],
        "plus_input": [[i, 2] for i in range(1000)]}


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setenv("MODELBENCH_HOME", str(tmp_path))
    folder = tmp_path / "datasets" / "evalplus"
    folder.mkdir(parents=True)
    for name, rows in (("humaneval", [ADD, THIRD]), ("mbpp", [SHARED])):
        (folder / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _score(test, task_id, code, answer=None, finish="stop"):
    sample = next(s for s in evalplus.samples(test) if s["id"] == task_id)
    answer = f"```python\n{code}\n```" if answer is None else answer
    prediction = {"answer": answer, "reasoning": "", "calls": [], "finish_reason": finish, "error": None,
                  "code": evalplus.extract(answer, sample["target"]["entry_point"])}
    return scoring.score(sample["target"], prediction)


def test_the_sanitiser_keeps_the_function_and_what_it_needs():
    reply = ("Here you go:\n```python\nimport math\n\ndef helper(x):\n    return x\n\ndef add(a, b):\n"
             "    return helper(a) + b\n\nprint(add(1, 2))\n```\nThis adds two numbers.")
    assert evalplus.extract(reply, "add") == ("import math\ndef helper(x):\n    return x\ndef add(a, b):\n"
                                              "    return helper(a) + b")


def test_a_sample_asks_as_evalplus_asks_through_an_openai_server(data):
    sample = evalplus.samples("humaneval.plus")[0]
    assert sample["messages"] == [{"role": "user", "content": (
        "Please provide a self-contained Python script that solves the following problem in a markdown code block:"
        "\n```python\n" + ADD["prompt"].strip() + "\n```")}]
    assert sample["target"] == {"kind": "evalplus", "dataset": "humaneval", "task_id": "HumanEval/0",
                                "entry_point": "add"}


def test_a_correct_solution_passes_base_and_plus_inputs(data):
    s = _score("humaneval.plus", "HumanEval/0", "def add(a, b):\n    return a + b")
    assert s["passed"] and s["value"] == 1.0
    assert s["metrics"]["base"] is True and s["metrics"]["tests"] == {"base": [1, 1], "plus": [2, 2]}


def test_a_solution_that_fails_only_the_plus_inputs_passes_base_but_not_plus(data):
    s = _score("humaneval.plus", "HumanEval/0", "def add(a, b):\n    return a + b if a < 1000 else 0")
    assert not s["passed"] and s["metrics"]["base"] is True
    assert s["metrics"]["tests"]["plus"] == [1, 2]


@pytest.fixture
def many(data):
    with open(evalplus.path("humaneval"), "a", encoding="utf-8") as f:
        f.write(json.dumps(MANY) + "\n")


def test_a_correct_solution_passes_a_problem_with_a_thousand_inputs(many):
    s = _score("humaneval.plus", "HumanEval/2", "def add(a, b):\n    return a + b")
    assert s["passed"], s["explanation"]
    assert s["metrics"]["tests"] == {"base": [10, 10], "plus": [1000, 1000]}
    assert s["metrics"]["first_fail"] is None


def test_one_failing_plus_input_gives_the_counts_and_its_index(many):
    s = _score("humaneval.plus", "HumanEval/2", "def add(a, b):\n    return 0 if a == 500 else a + b")
    assert not s["passed"] and s["metrics"]["base"] is True
    assert s["metrics"]["tests"] == {"base": [10, 10], "plus": [999, 1000]}
    assert s["metrics"]["first_fail"] == {"part": "plus", "index": 500}
    assert s["explanation"] == "base 10/10, plus 999/1000; plus input 500: AssertionError: "


def test_no_result_line_with_exit_code_0_is_a_harness_defect_not_a_model_failure(data, tmp_path, monkeypatch):
    silent = tmp_path / "harness.py"
    silent.write_text("print('no result')\n", encoding="utf-8")
    monkeypatch.setattr(evalplus, "HARNESS", silent)
    s = _score("humaneval.plus", "HumanEval/0", "def add(a, b):\n    return a + b")
    assert not s["passed"] and s["explanation"].startswith("harness defect")
    assert s["metrics"]["sandbox"]["exit_code"] == 0


def test_floats_compare_within_a_tolerance(data):
    assert _score("humaneval.plus", "HumanEval/1", "def third(x):\n    return x * (1 / 3)")["passed"]


def test_mbpp_inputs_and_special_oracles_follow_evalplus(data):
    # Mbpp/2's inputs are tuples, and its output is compared as a set
    assert _score("mbpp.plus", "Mbpp/2", "def similar_elements(a, b):\n    assert type(a) is tuple\n"
                                         "    return tuple(sorted(set(a) & set(b), reverse=True))")["passed"]


def test_a_reply_cut_at_max_tokens_before_any_code_is_cut_not_a_failed_solution(data):
    s = _score("humaneval.plus", "HumanEval/0", "", answer="Let me think about how to add two numbers. First",
               finish="max_tokens")
    assert scoring.cut({"answer": "Let me think", "code": "", "finish_reason": "max_tokens"})
    assert not s["passed"] and s["explanation"].startswith("no answer")


def test_a_solution_that_never_returns_times_out(data, monkeypatch):
    monkeypatch.setattr(evalplus, "TIME_LIMIT_S", 1)
    s = _score("humaneval.plus", "HumanEval/0", "def add(a, b):\n    while True:\n        pass\n    return 0")
    assert not s["passed"] and "timed out" in s["explanation"]
    assert s["metrics"]["sandbox"]["timed_out"]


def test_a_code_run_on_the_fake_server_scores_a_right_and_a_wrong_answer_and_rescores(store, data, free_port,
                                                                                     no_other_servers):
    from conftest import FAKE, FakeProbe

    from modelbench import worker
    from modelbench.quality import suite
    store.add_model("9b", "D:/models/x/Qwen3.5-9B-Q4_K_M.gguf", ctx=4096)
    store.add_suite("code", "quality", {"tests": ["humaneval.plus"], "thinking": "off",
                                        "sampler": {"temperature": 0.0, "seed": 7}})
    store.add_server("fake", "llamacpp", FAKE, port=free_port, flags=["--mode", "llamacpp", "--load-seconds", "0.1"])
    run_id = worker.enqueue(store, "code", "fake", "9b")
    worker.drain(store, probe=FakeProbe())
    run = store.run(run_id)
    assert run["status"] == "done", run["error"]
    by_id = {p["sample_id"]: p for p in store.predictions(run_id)}
    assert by_id["HumanEval/0"]["passed"] and not by_id["HumanEval/1"]["passed"]
    assert by_id["HumanEval/0"]["prediction"]["code"] == "def add(a, b):\n    return a + b"
    test = run["result"]["tests"][0]
    assert (test["test"], test["n"], test["passed"], test["score"], test["base"]) == ("humaneval.plus", 2, 1, 0.5, 0.5)
    assert test["interval"] == [0.095, 0.905]  # Wilson 95 % for 1 of 2
    # rescore runs the stored code again, no server
    result = suite.rescore(store, run_id)
    assert result["tests"][0]["passed"] == 1
