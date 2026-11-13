import subprocess
import sys

from modelbench.capture import LogCapture
from modelbench.store import Store

CHILD = r"""
import sys, time
out, err = sys.stdout.buffer, sys.stderr.buffer
err.write(b"load_tensors:        CUDA0 model buffer size =  4851.27 MiB\r\n"); err.flush()
time.sleep(0.3)
out.write(b"answer \xff\xfe bytes\n"); out.flush()
err.write(b"no newline at the end")
"""


def test_capture_stamps_stores_and_parses_every_line(tmp_path):
    db = tmp_path / "modelbench.db"
    with Store(db) as store:
        run = store.new_run("check", family="llamacpp")
        capture = LogCapture(db, run, "llamacpp")
        capture.event("starting")
        proc = subprocess.Popen([sys.executable, "-c", CHILD], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        capture.attach(proc, "child")
        proc.wait()
        capture.close()
        lines = store.lines(run)

    assert [line["seq"] for line in lines] == list(range(len(lines)))
    by_text = {line["text"]: line for line in lines}
    assert by_text["starting"]["stream"] == "app" and by_text["starting"]["source"] == "modelbench"
    buffer = by_text["load_tensors:        CUDA0 model buffer size =  4851.27 MiB"]  # CR stripped, rest raw
    assert buffer["stream"] == "stderr" and buffer["source"] == "child"
    assert buffer["kind"] == "buffer" and buffer["fields"] == {"device": "CUDA0", "what": "model", "mib": 4851.27}
    answer = by_text["answer �� bytes"]  # invalid UTF-8 replaced, not dropped
    assert answer["stream"] == "stdout" and answer["kind"] is None
    assert "no newline at the end" in by_text
    assert answer["t_rel"] - buffer["t_rel"] >= 0.2  # stamped when read, not when stored
    assert all(line["t"] > 1e9 for line in lines)


def test_lines_are_written_while_the_process_runs(tmp_path):
    db = tmp_path / "modelbench.db"
    with Store(db) as store:
        run = store.new_run("check", family="llamacpp")
        capture = LogCapture(db, run, "llamacpp", flush_every=0.05)
        proc = subprocess.Popen([sys.executable, "-c", "import time; print('one', flush=True); time.sleep(1.5)"],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        capture.attach(proc, "child")
        try:
            assert capture.wait_for(lambda: store.lines(run, grep="one"), timeout=1.0)
        finally:
            proc.kill()
            proc.wait()
            capture.close()
