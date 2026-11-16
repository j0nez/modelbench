"""`modelbench fetch-data`: the recall and code tests' fixed data, downloaded once into <MODELBENCH_HOME>/datasets/
at pinned revisions (too big for the repo).

- LongBench v1 (zai-org/LongBench, MIT): data.zip (114 MB, its sha256 checked), the English tasks `recall.LONGBENCH`
  with `length <= 28000`, one jsonl per task; the zip is deleted afterwards.
- openai/mrcr (MIT): its parquet files are read over HTTP range requests, only rows of at most MRCR_MAX_CHARS
  characters kept (the bins up to 32k tokens: everything longer can't fit this PC's context), one jsonl per needle
  count. A parquet file is streamed a megabyte at a time, never held whole in memory.
- EvalPlus (Apache-2.0): HumanEval+ and MBPP+ release files (`evalplus.RELEASES`: version and sha256 checked),
  unpacked unchanged into evalplus/<dataset>.jsonl (about 3 MB in all).
- exercism/python (MIT): GitHub's zip of commit `exercism.RELEASE` (2 MB, sha256 checked), its
  `exercises/practice/` unpacked unchanged into exercism/python/<slug>/ (133 exercises); the zip is deleted afterwards.

Each step takes a `source` so tests feed local files instead of the network.
"""

import gzip
import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path

import httpx

from . import evalplus as code_tests  # the module; `evalplus` below is this file's fetch step
from . import exercism as edit_tests
from . import recall

LONGBENCH_URL = ("https://huggingface.co/datasets/zai-org/LongBench/resolve/5e628be450b7e67fb7ae6e201bd6d8f7056f7672/"
                 "data.zip")
LONGBENCH_SHA256 = "cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64"
LONGBENCH_MAX_LENGTH = 28000  # LongBench's own `length` (words for English)
MRCR_URL = "https://huggingface.co/datasets/openai/mrcr/resolve/f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d/{n}needle/{n}needle_{part}.parquet"
MRCR_PARTS = (0, 1)
MRCR_MAX_CHARS = 130_000
MRCR_COLUMNS = ("prompt", "answer", "random_string_to_prepend", "n_needles", "desired_msg_index", "total_messages",
                "n_chars", "date_added")
CHUNK = 1 << 20


def _client():
    return httpx.Client(follow_redirects=True, timeout=120)


def download(url, path, sha256, log=print):
    """`url` into `path`, checked against `sha256`; a partial file never stays under `path`."""
    part = path.with_name(path.name + ".part")
    digest = hashlib.sha256()
    with _client() as client, client.stream("GET", url) as response, open(part, "wb") as f:
        response.raise_for_status()
        total, done, shown = int(response.headers.get("content-length") or 0), 0, 0
        for chunk in response.iter_bytes(CHUNK):
            f.write(chunk)
            digest.update(chunk)
            done += len(chunk)
            if total and done * 10 // total > shown:
                shown = done * 10 // total
                log(f"  {path.name}: {done * 100 // total} %")
    if digest.hexdigest() != sha256:
        part.unlink()
        raise ValueError(f"{url} has sha256 {digest.hexdigest()}, not the pinned {sha256}")
    part.replace(path)


def longbench(dest, source=None, log=print):
    """LongBench's English tasks, `length <= 28000`, into dest/longbench/<task>.jsonl; their row counts."""
    folder = Path(dest) / "longbench"
    folder.mkdir(parents=True, exist_ok=True)
    zip_path = Path(source) if source else folder / "data.zip"
    if source is None:
        log(f"downloading LongBench data.zip into {folder}")
        download(LONGBENCH_URL, zip_path, LONGBENCH_SHA256, log)
    counts = {}
    with zipfile.ZipFile(zip_path) as z:
        for task in recall.LONGBENCH:
            rows = []
            with z.open(f"data/{task}.jsonl") as f:
                for line in io.TextIOWrapper(f, encoding="utf-8"):
                    if line.strip() and json.loads(line)["length"] <= LONGBENCH_MAX_LENGTH:
                        rows.append(line if line.endswith("\n") else line + "\n")
            (folder / f"{task}.jsonl").write_text("".join(rows), encoding="utf-8", newline="\n")
            counts[task] = len(rows)
            log(f"  longbench.{task}: {len(rows)} rows")
    if source is None:
        zip_path.unlink()
    return counts


class RangeFile(io.RawIOBase):
    """A remote file read by HTTP range requests, seekable, for pyarrow to read only what it needs."""

    def __init__(self, url, client):
        self.url, self.client, self.pos = url, client, 0
        self.size = int(client.head(url).headers["content-length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence] + offset
        return self.pos

    def readinto(self, buffer):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(buffer), self.size) - 1
        response = self.client.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        response.raise_for_status()
        data = response.content
        buffer[:len(data)] = data
        self.pos += len(data)
        return len(data)


def mrcr_rows(parquet, part):
    """The rows of one mrcr parquet file (a path or file object) up to MRCR_MAX_CHARS, with an id `<part>-<row>`."""
    import pyarrow.parquet as pq
    f = pq.ParquetFile(parquet, buffer_size=CHUNK, pre_buffer=False)
    sizes = f.read(columns=["n_chars"]).column("n_chars").to_pylist()
    wanted = {i for i, n in enumerate(sizes) if n <= MRCR_MAX_CHARS}
    row = 0
    for batch in f.iter_batches(batch_size=8, columns=list(MRCR_COLUMNS)):
        for values in batch.to_pylist():
            if row in wanted:
                yield {"id": f"{part}-{row}", **values}
            row += 1


def mrcr(dest, source=None, log=print):
    """openai/mrcr's 2-, 4- and 8-needle rows up to MRCR_MAX_CHARS into dest/mrcr/<n>needle.jsonl; their counts.
    `source(n, part)` opens a parquet file (default: the pinned revision over HTTP)."""
    folder = Path(dest) / "mrcr"
    folder.mkdir(parents=True, exist_ok=True)
    counts = {}
    with _client() as client:
        def remote(n, part):
            return io.BufferedReader(RangeFile(MRCR_URL.format(n=n, part=part), client), CHUNK)

        for n in recall.MRCR:
            rows = []
            for part in MRCR_PARTS:
                log(f"reading mrcr {n}needle part {part}")
                rows += mrcr_rows((source or remote)(n, part), part)
            (folder / f"{n}needle.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                                     encoding="utf-8", newline="\n")
            counts[f"{n}needle"] = len(rows)
            log(f"  mrcr.{n}needle: {len(rows)} rows")
    return counts


def evalplus(dest, source=None, log=print):
    """HumanEval+ and MBPP+ into dest/evalplus/<dataset>.jsonl; their problem counts. `source(dataset)` is a local
    .jsonl.gz (default: EvalPlus's pinned release, downloaded); either way its sha256 must be the pinned one."""
    folder = Path(dest) / "evalplus"
    folder.mkdir(parents=True, exist_ok=True)
    counts = {}
    for dataset, (_name, version, sha256) in code_tests.RELEASES.items():
        packed = Path(source(dataset)) if source else folder / f"{dataset}.jsonl.gz"
        if source is None:
            log(f"downloading {dataset}+ {version} into {folder}")
            download(code_tests.url(dataset), packed, sha256, log)
        else:
            found = hashlib.sha256(packed.read_bytes()).hexdigest()
            if found != sha256:
                raise ValueError(f"{packed} has sha256 {found}, not the pinned {sha256}")
        part = folder / f"{dataset}.jsonl.part"
        with gzip.open(packed, "rb") as f, open(part, "wb") as out:
            shutil.copyfileobj(f, out)
        part.replace(folder / f"{dataset}.jsonl")
        if source is None:
            packed.unlink()
        with open(folder / f"{dataset}.jsonl", encoding="utf-8") as f:
            counts[dataset] = sum(1 for line in f if line.strip())
        log(f"  evalplus.{dataset}: {counts[dataset]} problems")
    return counts


def exercism(dest, source=None, log=print):
    """exercism/python's practice exercises at the pinned commit into dest/exercism/python/<slug>/; their count."""
    folder = Path(dest) / "exercism"
    folder.mkdir(parents=True, exist_ok=True)
    zip_path = Path(source) if source else folder / "python.zip"
    if source is None:
        log(f"downloading exercism/python {edit_tests.RELEASE[:12]} into {folder}")
        download(edit_tests.URL, zip_path, edit_tests.SHA256, log)
    else:
        found = hashlib.sha256(zip_path.read_bytes()).hexdigest()
        if found != edit_tests.SHA256:
            raise ValueError(f"{zip_path} has sha256 {found}, not the pinned {edit_tests.SHA256}")
    prefix = f"python-{edit_tests.RELEASE}/exercises/practice/"
    part = folder / "python.part"
    shutil.rmtree(part, ignore_errors=True)
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = info.filename.removeprefix(prefix)
            if info.is_dir() or name == info.filename:
                continue
            target = part.joinpath(*name.split("/"))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(info))
    shutil.rmtree(folder / "python", ignore_errors=True)
    part.replace(folder / "python")
    if source is None:
        zip_path.unlink()
    count = sum(1 for d in (folder / "python").iterdir() if (d / ".meta" / "config.json").exists())
    log(f"  exercism.python: {count} exercises")
    return {"python": count}


SETS = ("longbench", "mrcr", "evalplus", "exercism")


def fetch(which=SETS, dest=None, log=print):
    """Fetch the chosen sets into <MODELBENCH_HOME>/datasets (or `dest`); {set: {test: rows}}."""
    dest = Path(dest) if dest else recall.datasets_dir()
    steps = {"longbench": longbench, "mrcr": mrcr, "evalplus": evalplus, "exercism": exercism}
    return {name: steps[name](dest, log=log) for name in which}
