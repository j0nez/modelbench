import time

from modelbench import hwinfo

HEADER = 'Date,Time,"Physical Memory Load [%]","Virtual Memory Committed [MB]","GPU Memory Allocated [MB]","Fan"\n'


def stamp(t):
    lt = time.localtime(t)
    frac = f"{t % 1:.3f}"[1:]
    # HWiNFO: d.m.yyyy, seconds not zero-padded
    return f"{lt.tm_mday}.{lt.tm_mon}.{lt.tm_year},{lt.tm_hour}:{lt.tm_min:02d}:{lt.tm_sec}{frac}"


def test_attach_the_rows_of_a_run_and_compare(store, tmp_path):
    t0 = time.time() // 60 * 60 + 10
    run_id = store.new_run("suite", started_at=t0)
    store.finish_run(run_id, "done")
    store.update_run(run_id, ended_at=t0 + 20)
    store.add_telemetry(run_id, [
        {"seq": i, "t": t0 + i, "t_rel": i, "phase": "steady", "ram_pct": 50.0, "commit_mib": 13000.0,
         "gpu_used_mib": 4000.0} for i in range(20)])
    csv = tmp_path / "hwinfo9.CSV"
    rows = [HEADER, f"{stamp(t0 - 3600)},40.0,9000,1000,Yes\n"]  # an hour earlier: not the run's
    rows += [f"{stamp(t0 + i + 0.2)},51.0,13100,4100,Yes\n" for i in range(0, 20, 2)]
    rows += ["13.11.2026,12:48"]  # HWiNFO still writing the last line
    csv.write_bytes("".join(rows).encode("latin-1"))
    before = csv.read_bytes()

    path, count = hwinfo.attach(store, run_id, csv)
    assert path == csv and count == 10 and csv.read_bytes() == before  # read-only
    stored = store.hwinfo(run_id)
    assert stored[0]["values"]["Physical Memory Load [%]"] == 51.0 and stored[0]["values"]["Fan"] == "Yes"
    compared = hwinfo.compare(store, run_id)
    assert compared["ram_pct"] == {"column": "Physical Memory Load [%]", "n": 10, "app": 50.0, "hwinfo": 51.0,
                                   "mean_abs_diff": 1.0, "max_abs_diff": 1.0}
    assert compared["commit_mib"]["mean_abs_diff"] == 100.0 and compared["gpu_used_mib"]["hwinfo"] == 4100.0


def test_newest_by_modification_time(tmp_path):
    old, new = tmp_path / "hwinfo10.CSV", tmp_path / "hwinfo2.CSV"
    old.write_text(HEADER, encoding="latin-1")
    new.write_text(HEADER, encoding="latin-1")
    now = time.time()
    import os
    os.utime(old, (now - 100, now - 100))
    assert hwinfo.newest(str(tmp_path / "hwinfo*.CSV")) == new
