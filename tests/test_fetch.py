"""Seam: fetch-data's filters on small local copies of LongBench's zip and mrcr's parquet files (no network)."""

import json
import zipfile

import pyarrow as pa
import pyarrow.parquet as pq

from modelbench.quality import fetch, recall


def test_longbench_keeps_the_english_tasks_up_to_28000(tmp_path):
    source = tmp_path / "data.zip"
    with zipfile.ZipFile(source, "w") as z:
        for task in recall.LONGBENCH:
            rows = [{"_id": f"{task}-{n}", "length": n, "context": "c", "input": "q", "answers": ["a"]}
                    for n in (500, 28000, 28001)]
            z.writestr(f"data/{task}.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
        z.writestr("data/dureader.jsonl", "{}\n")  # a Chinese task: left out
    counts = fetch.longbench(tmp_path / "out", source=source, log=lambda _: None)
    assert counts == {task: 2 for task in recall.LONGBENCH}
    rows = (tmp_path / "out" / "longbench" / "hotpotqa.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(r)["_id"] for r in rows] == ["hotpotqa-500", "hotpotqa-28000"]
    assert source.exists()  # a given source is the caller's, not deleted


def test_mrcr_keeps_the_rows_short_enough_for_this_pc(tmp_path):
    def parquet(n, part):
        path = tmp_path / f"{n}-{part}.parquet"
        sizes = [20_000, 900_000, fetch.MRCR_MAX_CHARS]
        prompts = [json.dumps([{"role": "user", "content": f"write {i}"}]) for i in range(3)]
        pq.write_table(pa.table({"prompt": prompts, "answer": ["x"] * 3, "random_string_to_prepend": ["ab"] * 3,
                                 "n_needles": [n] * 3, "desired_msg_index": [1] * 3, "total_messages": [2] * 3,
                                 "n_chars": sizes, "date_added": ["2025"] * 3}), path)
        return path

    counts = fetch.mrcr(tmp_path / "out", source=parquet, log=lambda _: None)
    assert counts == {"2needle": 4, "4needle": 4, "8needle": 4}
    rows = [json.loads(r) for r in (tmp_path / "out" / "mrcr" / "4needle.jsonl").read_text("utf-8").splitlines()]
    assert [r["id"] for r in rows] == ["0-0", "0-2", "1-0", "1-2"]
    assert rows[0]["n_needles"] == 4 and json.loads(rows[0]["prompt"])[0]["content"] == "write 0"


def _gz(path, rows):
    import gzip
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    return path


def test_evalplus_unpacks_its_release_files_checked_against_their_pinned_sha256(tmp_path, monkeypatch):
    import hashlib

    from modelbench.quality import evalplus
    files = {d: _gz(tmp_path / f"{d}.jsonl.gz", [{"task_id": f"{d}/{i}"} for i in range(n)])
             for d, n in (("humaneval", 3), ("mbpp", 2))}
    for d, f in files.items():
        name, version, _ = evalplus.RELEASES[d]
        monkeypatch.setitem(evalplus.RELEASES, d, (name, version, hashlib.sha256(f.read_bytes()).hexdigest()))
    counts = fetch.evalplus(tmp_path / "out", source=files.get, log=lambda _: None)
    assert counts == {"humaneval": 3, "mbpp": 2}
    lines = (tmp_path / "out" / "evalplus" / "mbpp.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["task_id"] for line in lines] == ["mbpp/0", "mbpp/1"]


def test_an_evalplus_file_with_another_checksum_is_refused(tmp_path):
    import pytest
    bad = _gz(tmp_path / "x.jsonl.gz", [{"task_id": "HumanEval/0"}])
    with pytest.raises(ValueError, match="sha256"):
        fetch.evalplus(tmp_path / "out", source=lambda d: bad, log=lambda _: None)
    assert not (tmp_path / "out" / "evalplus" / "humaneval.jsonl").exists()


def test_exercism_unpacks_the_practice_exercises_of_the_pinned_commit(tmp_path, monkeypatch):
    import hashlib

    import pytest

    from modelbench.quality import exercism
    prefix = f"python-{exercism.RELEASE}/"
    packed = tmp_path / "python.zip"
    with zipfile.ZipFile(packed, "w") as z:
        z.writestr(prefix + "README.md", "not an exercise")
        for slug in ("two-fer", "leap"):
            z.writestr(f"{prefix}exercises/practice/{slug}/.meta/config.json", "{}")
            z.writestr(f"{prefix}exercises/practice/{slug}/{slug}.py", "pass\n")
        z.writestr(f"{prefix}exercises/concept/x/.meta/config.json", "{}")
    with pytest.raises(ValueError, match="sha256"):
        fetch.exercism(tmp_path / "out", source=packed, log=lambda _: None)
    monkeypatch.setattr(exercism, "SHA256", hashlib.sha256(packed.read_bytes()).hexdigest())
    assert fetch.exercism(tmp_path / "out", source=packed, log=lambda _: None) == {"python": 2}
    root = tmp_path / "out" / "exercism" / "python"
    assert sorted(p.name for p in root.iterdir()) == ["leap", "two-fer"]
    assert (root / "leap" / "leap.py").read_text(encoding="utf-8") == "pass\n"
