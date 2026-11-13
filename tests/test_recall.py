"""Seam: the recall tests' samples, sized by a token count, with the needle at the asked depth, rebuilt exactly
from their seed (a word count stands in for the server's /tokenize)."""

import json
import re

import pytest

from modelbench.quality import datasets, recall


def count(text):
    return len(text.split())


def sizing(**over):
    return {"lengths": [600, 1500], "depths": [0.0, 0.5, 1.0], "per_cell": 1, "seed": 7, "count": count, **over}


@pytest.mark.parametrize("test", [t for t in recall.tests() if recall.is_generated(t)])
def test_each_generated_sample_fills_its_length_without_going_over(test):
    samples = datasets.load(test, sizing())
    assert [s["id"] for s in samples] == ["600@0#0", "600@0.5#0", "600@1#0", "1500@0#0", "1500@0.5#0", "1500@1#0"]
    for s in samples:
        tokens = count(recall.text_of(s["messages"]))
        assert tokens == s["target"]["tokens"]
        assert 0.85 * s["target"]["length"] <= tokens <= s["target"]["length"]


@pytest.mark.parametrize("depth", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_the_needle_sits_at_the_asked_depth(depth):
    [s] = datasets.load("ruler.niah_single_2", sizing(lengths=[2000], depths=[depth]))
    text = s["messages"][0]["content"]
    value = s["target"]["answers"][0]
    body = text[text.index("\n") + 1:text.rindex("\n")]  # the context between the instruction and the question
    assert abs(body.index(value) / len(body) - depth) < 0.05


def test_a_sample_is_rebuilt_exactly_from_its_seed_and_units():
    for s in datasets.load("babilong.qa2", sizing()):
        assert recall.rebuild("babilong.qa2", s["target"]) == s["messages"]


def test_rebuilding_refuses_a_prompt_that_no_longer_matches():
    [s, *_] = datasets.load("nolima.onehop", sizing())
    with pytest.raises(ValueError, match="differs"):
        recall.rebuild("nolima.onehop", {**s["target"], "units": s["target"]["units"] - 1})


def test_a_recall_test_needs_the_servers_token_count():
    with pytest.raises(ValueError, match="token count"):
        datasets.load("helmet.json_kv")


def test_nolima_needles_share_no_word_with_their_question():
    stop = {"the", "a", "to", "of", "in", "has", "been", "at", "up", "s"}
    for needle, place in recall.NOLIMA:
        question = recall.NOLIMA_QUESTION.format(place=place)
        words = [set(re.findall(r"[a-z]+", x.lower())) - stop for x in (needle.format(name=""), question)]
        assert not words[0] & words[1], needle


def test_fixed_data_is_binned_by_the_servers_count(tmp_path, monkeypatch):
    monkeypatch.setenv("MODELBENCH_HOME", str(tmp_path))
    folder = tmp_path / "datasets" / "longbench"
    folder.mkdir(parents=True)
    rows = [{"_id": f"r{n}", "context": "word " * n, "input": "Who?", "answers": ["Ann"], "all_classes": None}
            for n in (100, 2000, 120, 700, 260)]
    (folder / "hotpotqa.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    samples = datasets.load("longbench.hotpotqa", sizing(lengths=[300, 900], per_cell=1))
    assert [s["id"] for s in samples] == ["300:r100", "900:r700"]  # r2000 too long, r120 and r260 over the bins' 1
    assert recall.rebuild("longbench.hotpotqa", samples[1]["target"]) == samples[1]["messages"]


def test_a_missing_fetch_says_how_to_get_it(tmp_path, monkeypatch):
    monkeypatch.setenv("MODELBENCH_HOME", str(tmp_path))
    with pytest.raises(recall.MissingData, match="fetch-data"):
        datasets.load("mrcr.2needle", sizing())
