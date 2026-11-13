# The grader from the openai/mrcr dataset card (https://huggingface.co/datasets/openai/mrcr, revision f4c69fae7cf8,
# 2025-12-08), verbatim. MIT License, Copyright (c) OpenAI: see LICENSE beside this file.
# ruff: noqa
from difflib import SequenceMatcher


def grade(response, answer, random_string_to_prepend) -> float:
    """
    Compare response and answer.
    """
    if not response.startswith(random_string_to_prepend):
        return 0
    response = response.removeprefix(random_string_to_prepend)
    answer = answer.removeprefix(random_string_to_prepend)
    return float(SequenceMatcher(None, response, answer).ratio())
