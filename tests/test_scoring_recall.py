"""Seam: ticket 06's scorers, a stored target and a model's answer to a score (no model, no server)."""

from modelbench.quality import datasets, scoring


def answer(text, finish="stop", reasoning=""):
    return {"calls": [], "answer": text, "reasoning": reasoning, "finish_reason": finish, "error": None}


def ifeval_target(test, key):
    return next(s for s in datasets.load(test) if s["id"] == str(key))["target"]


def test_ifeval_loose_forgives_a_chatty_first_line_that_strict_counts():
    target = {"kind": "ifeval", "prompt": "Write about cats. Do not use any commas.",
              "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]}
    chatty = "Sure, here it is:\nCats sleep a lot and purr when happy."
    s = scoring.score(target, answer(chatty))
    assert s["passed"] and s["value"] == 1.0
    assert s["metrics"]["strict"] == 0.0
    assert s["metrics"]["instructions"] == [{"id": "punctuation:no_comma", "strict": False, "loose": True}]


def test_an_ifbench_prompt_is_checked_by_its_own_verifier():
    # IFBench key 0: kaleidoscope once, nebula twice, whisper 3x, labyrinth 5x, paradox 7x
    target = ifeval_target("ifbench.ood", 0)
    right = ("kaleidoscope. nebula nebula. whisper whisper whisper. labyrinth labyrinth labyrinth labyrinth "
             "labyrinth. paradox paradox paradox paradox paradox paradox paradox.")
    assert scoring.score(target, answer(right))["passed"]
    assert not scoring.score(target, answer(right.replace("kaleidoscope", "prism")))["passed"]


def test_an_answer_hidden_in_the_reasoning_is_not_an_answer():
    target = {"kind": "contains", "answers": ["4821337"]}
    s = scoring.score(target, answer("", reasoning="The number is 4821337."))
    assert not s["passed"] and s["explanation"] == "empty answer with finish_reason stop"


def test_contains_gives_the_share_of_values_found():
    target = {"kind": "contains", "answers": ["1111111", "2222222", "3333333", "4444444"]}
    s = scoring.score(target, answer("They are 1111111 and 3333333."))
    assert s["value"] == 0.5 and not s["passed"]
    assert scoring.score(target, answer("1111111, 2222222, 3333333, 4444444"))["passed"]


def test_babilong_takes_the_one_label_named_in_the_first_sentence():
    target = {"kind": "babilong", "task": "qa1", "target": "kitchen", "question": "Where is Mary?"}
    assert scoring.score(target, answer("The most recent location of Mary is kitchen."))["passed"]
    assert not scoring.score(target, answer("Mary is in the kitchen or the garden."))["passed"]
    assert not scoring.score(target, answer("Mary is in the garden. Earlier: kitchen."))["passed"]


def test_longbench_qa_is_graded_by_token_f1():
    target = {"kind": "longbench", "task": "hotpotqa", "answers": ["Paris"], "all_classes": None}
    s = scoring.score(target, answer("Paris, France"))
    assert s["value"] == 0.6667 and s["passed"]  # precision 1/2, recall 1


def test_mrcr_needs_the_prefix_then_grades_similarity():
    target = {"kind": "mrcr", "answer": "aB3xPoem about tapirs", "prefix": "aB3x"}
    assert scoring.score(target, answer("Poem about tapirs"))["value"] == 0.0
    assert scoring.score(target, answer("aB3xPoem about tapirs"))["value"] == 1.0


def test_a_reply_cut_at_max_tokens_before_an_answer_says_so():
    target = {"kind": "contains", "answers": ["4821337"]}
    s = scoring.score(target, answer("", finish="max_tokens", reasoning="Let me think. " * 50))
    assert not s["passed"]
    assert s["explanation"] == "no answer: the reply hit max_tokens after 700 characters of reasoning"
    assert scoring.cut(answer("", finish="max_tokens")) and not scoring.cut(answer("4821337", finish="max_tokens"))


def test_a_sample_a_stop_kept_from_running_is_told_apart_from_an_error():
    assert scoring.stopped({"error": "Stopped('cancelled by the owner')", "prediction": {}})
    assert scoring.stopped({"error": None, "prediction": {"error": "Stopped('RAM at 86 %')"}})
    assert not scoring.stopped({"error": "APIConnectionError: refused", "prediction": {}})
