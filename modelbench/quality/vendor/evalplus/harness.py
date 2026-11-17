"""EvalPlus's differential check, run as a script in the sandbox (quality/sandbox.py) on one problem:
`python harness.py` reads problem.json and candidate.py beside it and prints one short line, RESULT + JSON
{"base": [passed, total], "plus": [passed, total], "first_fail": {"part", "index"} or null, "error": text or null}.

From github.com/evalplus/evalplus at 26d6d00bb1fd (2025-10-02): the special oracles (eval/_special_oracle.py) and
mbpp_deserialize_inputs (data/mbpp.py) verbatim, is_floats (eval/__init__.py) with numpy only when it is loaded, and
the per-input comparison of unsafe_execute (eval/__init__.py). Apache-2.0 (LICENSE beside this file); unsafe_execute
derives from OpenAI's human-eval, whose MIT notice follows.

What differs from EvalPlus: the expected outputs are the canonical solution's, computed here before the candidate is
loaded (EvalPlus caches them in a pickle); there is no per-input time limit (EvalPlus's needs SIGALRM, which Windows
lacks): the sandbox's wall-clock and CPU limits bound the whole problem instead, so a timeout fails the problem; and
EvalPlus's reliability_guard (disabling os.kill, shutil.rmtree and the like) is left to the sandbox's Job Object.
"""
# The MIT License
#
# Copyright (c) OpenAI (https://openai.com)
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
# ruff: noqa
import contextlib
import copy
import io
import json
import math
import sys
from pathlib import Path

RESULT = "@@evalplus-result@@"

# For tasks whose output are not serializable, we only check the output is not None, which
# is also consistent with the original dataset.
MBPP_OUTPUT_NOT_NONE_TASKS = ["check_str", "text_match_three", "text_starta_endb"]

# Tasks that needs to perform set comparison over two lists
MBPP_OUTPUT_SET_EQ_TASKS = [
    "similar_elements",  # Mbpp/2
    "find_char_long",  # Mbpp/7
    "common_in_nested_lists",  # Mbpp/111
    "extract_singly",  # Mbpp/140
    "larg_nnum",  # Mbpp/232
    "intersection_array",  # Mbpp/249
    "find_dissimilar",  # Mbpp/579
    "Diff",  # Mbpp/769
]


# oracle for Mbpp/581
def _surface_Area(base_edge, height):
    """
    Recognizes the "height" as the perpendicular distance from the base to the apex of the pyramid
    """
    slant_height = math.sqrt((base_edge / 2) ** 2 + height**2)
    base_area = base_edge**2
    lateral_area = 4 * (base_edge * slant_height) / 2
    total_surface_area = base_area + lateral_area
    return round(total_surface_area)


# oracle for Mbpp/558
def _digit_distance_nums(num1, num2):
    """
    Preprocesses the two numbers to have the same length by padding with zeros
    """
    str_num1, str_num2 = str(num1), str(num2)
    max_length = max(len(str_num1), len(str_num2))
    str_num1, str_num2 = str_num1.zfill(max_length), str_num2.zfill(max_length)
    total_difference = 0
    for digit1, digit2 in zip(str_num1, str_num2):
        difference = abs(int(digit1) - int(digit2))
        total_difference += difference
    return total_difference


# oracle for HumaneEval/032
def _poly(xs: list, x: float):
    """
    Evaluates polynomial with coefficients xs at point x.
    return xs[0] + xs[1] * x + xs[1] * x^2 + .... xs[n] * x^n
    """
    return sum([coeff * math.pow(x, i) for i, coeff in enumerate(xs)])


def mbpp_deserialize_inputs(task_id: str, inputs: list) -> list:
    task_id = int(task_id.split("/")[-1])
    if task_id in [
        2,
        116,
        132,
        143,
        222,
        261,
        273,
        394,
        399,
        421,
        424,
        429,
        470,
        560,
        579,
        596,
        616,
        630,
        726,
        740,
        744,
        809,
    ]:
        modified_inputs = [[tuple(lst) for lst in inp] for inp in inputs]

    elif task_id in [
        63,
        64,
        70,
        94,
        120,
        237,
        272,
        299,
        400,
        409,
        417,
        438,
        473,
        614,
        780,
    ]:
        modified_inputs = [
            [[tuple(lst) for lst in lst_lst] for lst_lst in inp] for inp in inputs
        ]

    elif task_id in [75, 413, 444, 753]:
        modified_inputs = [
            [[tuple(lst) for lst in inp[0]]] + [inp[1]] for inp in inputs
        ]

    elif task_id == 106 or task_id == 750:
        modified_inputs = [[inp[0]] + [tuple(inp[1])] for inp in inputs]

    elif task_id == 115:
        modified_inputs = [
            [
                [
                    set(item) if isinstance(item, list) and len(item) else {}
                    for item in inp[0]
                ]
            ]
            for inp in inputs
        ]

    elif task_id == 124:
        modified_inputs = [(float(inp[0]), complex(inp[1])) for inp in inputs]

    elif task_id in [250, 405, 446, 617, 720, 763, 808]:
        modified_inputs = [[tuple(inp[0])] + [inp[1]] for inp in inputs]

    elif task_id in [259, 401, 445]:
        modified_inputs = [
            [[tuple(lst) for lst in lst_lst] for lst_lst in inp] for inp in inputs
        ]
        modified_inputs = [[tuple(lst) for lst in inp] for inp in modified_inputs]

    elif task_id == 278:
        modified_inputs = [
            [[tuple(item) if isinstance(item, list) else item for item in inp[0]]]
            for inp in inputs
        ]
        modified_inputs = [[tuple(lst) for lst in inp] for inp in modified_inputs]

    elif task_id == 307:
        modified_inputs = [[tuple(inp[0])] + [inp[1], inp[2]] for inp in inputs]

    elif task_id == 722:
        modified_inputs = [
            [{key: tuple(value) for key, value in inp[0].items()}] + inp[1:]
            for inp in inputs
        ]

    elif task_id == 252:
        modified_inputs = [[complex(inp[0])] for inp in inputs]

    elif task_id in [580, 615, 791]:

        def turn_all_list_into_tuple(inp):
            if isinstance(inp, list):
                return tuple([turn_all_list_into_tuple(item) for item in inp])
            return inp

        modified_inputs = [turn_all_list_into_tuple(inp) for inp in inputs]

    else:
        modified_inputs = inputs

    return modified_inputs


def is_floats(x) -> bool:
    # check if it is float; List[float]; Tuple[float]
    if isinstance(x, float):
        return True
    if isinstance(x, (list, tuple)) and x:
        return all(isinstance(i, float) for i in x)
    np = sys.modules.get("numpy")
    if np is not None and isinstance(x, np.ndarray):
        return x.dtype == np.float64 or x.dtype == np.float32
    return False


def _matches(dataset, entry_point, inp, out, exp, atol):
    """unsafe_execute's comparison of one output (special oracles, then exact, then allclose): (passed, atol)."""
    exact_match = out == exp

    # ================================================ #
    # ============== special oracles ================= #
    if dataset == "mbpp":
        if "are_equivalent" == entry_point:  # Mbpp/164 special oracle
            exact_match = exact_match or True
        elif "sum_div" == entry_point:  # Mbpp/295 special oracle
            exact_match = exact_match or out == 0
        elif "surface_Area" == entry_point:  # Mbpp/581 special oracle
            exact_match = (
                exact_match or abs(out - _surface_Area(*inp)) <= atol
            )
        elif (
            "digit_distance_nums" == entry_point
        ):  # Mbpp/558 special oracle
            exact_match = exact_match or out == _digit_distance_nums(
                *inp
            )
        elif entry_point in MBPP_OUTPUT_SET_EQ_TASKS:
            exact_match = set(out) == set(exp)
        elif entry_point in MBPP_OUTPUT_NOT_NONE_TASKS:
            # exp is True  if not None
            #        False if None
            if isinstance(out, bool):
                exact_match = out == exp
            else:
                exact_match = exp == (out is not None)

    if dataset == "humaneval":
        if "find_zero" == entry_point:
            assert abs(_poly(*inp, out)) <= atol
            return True, atol
    # ============== special oracles ================= #
    # ================================================ #

    if atol == 0 and is_floats(exp):
        atol = 1e-6  # enforce atol for float comparison
    if not exact_match and atol != 0:
        import numpy as np

        # explicitly set rtol=1e-07
        # to match `np.testing.assert_allclose`'s default values
        assert type(out) == type(exp)
        if isinstance(exp, (list, tuple)):
            assert len(out) == len(exp)
        assert np.allclose(out, exp, rtol=1e-07, atol=atol)
    else:
        assert exact_match
    return True, atol


@contextlib.contextmanager
def _swallow_io():
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        yield


def _function(code, entry_point):
    namespace = {}
    with _swallow_io():
        exec(code, namespace)
    return namespace[entry_point]


def expected(problem, inputs):
    """The canonical solution's outputs (evalplus.gen.util.trusted_exec)."""
    fn = _function(problem["prompt"] + problem["canonical_solution"], problem["entry_point"])
    out = [fn(*copy.deepcopy(inp)) for inp in inputs]
    if problem["dataset"] == "mbpp" and problem["entry_point"] in MBPP_OUTPUT_NOT_NONE_TASKS:
        out = [o is not None for o in out]
    return out


def check(problem, code):
    """{base: [passed, total], plus: [passed, total], first_fail: {part, index} or None, error} of `code` on the
    problem's inputs: its size does not grow with the number of inputs (the sandbox keeps only stdout's tail)."""
    dataset, entry_point = problem["dataset"], problem["entry_point"]
    inputs = {part: problem[part + "_input"] for part in ("base", "plus")}
    if dataset == "mbpp":
        inputs = {part: mbpp_deserialize_inputs(problem["task_id"], x) for part, x in inputs.items()}
    wanted = {part: expected(problem, x) for part, x in inputs.items()}
    result = {part: [0, len(x)] for part, x in inputs.items()}
    result.update(first_fail=None, error=None)
    try:
        fn = _function(code, entry_point)
    except BaseException as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"[:500]  # no input ran: first_fail stays None
        return result
    for part in ("base", "plus"):
        atol = problem["atol"]
        for index, (inp, exp) in enumerate(zip(inputs[part], wanted[part])):
            try:
                with _swallow_io():
                    out = fn(*inp)
                passed, atol = _matches(dataset, entry_point, inp, out, exp, atol)
            except BaseException as exc:
                passed = False
                if result["error"] is None:
                    result["error"] = f"{part} input {index}: {type(exc).__name__}: {exc}"[:500]
            if passed:
                result[part][0] += 1
            elif result["first_fail"] is None:
                result["first_fail"] = {"part": part, "index": index}
    return result


def main():
    here = Path.cwd()
    problem = json.loads((here / "problem.json").read_text(encoding="utf-8"))
    result = check(problem, (here / "candidate.py").read_text(encoding="utf-8"))
    sys.stdout = sys.__stdout__
    print(RESULT + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
