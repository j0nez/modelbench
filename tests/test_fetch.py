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
