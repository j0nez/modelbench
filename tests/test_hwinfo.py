import os
import time

from modelbench import hwinfo, manifest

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


LIVE_HEADER = ('Date,Time,"CPU (Tctl) [°C]","CPU (Tdie) [°C]","CPU Package Power [W]","Core Clocks (avg) [MHz]",'
               '"CPU (Tdie) [°C]"\n')
ROW = "13.11.2026,18:00:01.000,90.0,80.0,70.5,4000,1.0\n"


def test_live_reads_the_last_complete_row_while_hwinfo_logs(tmp_path):
    log = tmp_path / "hwinfo3.CSV"
    log.write_bytes((LIVE_HEADER + ROW + "13.11.2026,18:00:02.000,91.0,81.0,71.5,4010,2.0\n"
                     "13.11.2026,18:00:03.0").encode("latin-1"))  # HWiNFO still writing the last row
    before = log.read_bytes()
    # Tdie, not Tctl (10 °C above it on a 2700X); a repeated column name reads its first
    assert hwinfo.live(str(tmp_path / "hwinfo*.CSV")) == {"cpu_temp_c": 81.0, "cpu_power_w": 71.5,
                                                           "cpu_clock_mhz": 4010.0}
    assert log.read_bytes() == before  # read-only


def test_live_is_empty_when_hwinfo_stopped_logging(tmp_path):
    log = tmp_path / "hwinfo3.CSV"
    log.write_bytes((LIVE_HEADER + ROW).encode("latin-1"))
    old = time.time() - 60
    os.utime(log, (old, old))
    assert hwinfo.live(str(tmp_path / "hwinfo*.CSV")) == {}
    log.write_bytes((LIVE_HEADER + ROW + LIVE_HEADER).encode("latin-1"))  # a closed log ends with its header again
    assert hwinfo.live(str(tmp_path / "hwinfo*.CSV")) == {}
    assert hwinfo.live(str(tmp_path / "none*.CSV")) == {}


TIMELINE_HEADER = 'Date,Time,"Physical Memory Load [%]","GPU Temperature [°C]","CPU (Tdie) [°C]"\n'


def test_timeline_reads_the_whole_newest_log_thinned_to_its_peaks_and_then_only_what_was_appended(tmp_path):
    log = tmp_path / "hwinfo4.CSV"
    t0 = time.time() // 60 * 60 - 3600
    rows = [f"{stamp(t0 + 2 * i)},{90.0 if i == 7 else 40.0},60.0,70.0\n" for i in range(10)]
    log.write_bytes((TIMELINE_HEADER + "".join(rows) + "13.11.2026,18:0").encode("latin-1"))  # last row half-written
    before = log.read_bytes()
    path, points, step = hwinfo.timeline(str(tmp_path / "hwinfo*.CSV"), points=5)
    assert path == log and log.read_bytes() == before  # read-only
    assert len(points) == 5 and step == 4.0
    assert [p["ram_pct"] for p in points] == [40.0, 40.0, 40.0, 90.0, 40.0]  # the spike survives
    assert points[0] == {"t": t0, "ram_pct": 40.0, "gpu_temp_c": 60.0, "cpu_temp_c": 70.0}

    # HWiNFO finished the row it was writing
    log.write_bytes((TIMELINE_HEADER + "".join(rows) + f"{stamp(t0 + 20)},41.0,61.0,71.0\n").encode("latin-1"))
    _, points, _ = hwinfo.timeline(str(tmp_path / "hwinfo*.CSV"), points=100)
    assert len(points) == 11 and points[-1]["ram_pct"] == 41.0
    assert hwinfo.timeline(str(tmp_path / "none*.CSV")) == (None, [], 0)


def test_span_names_the_csv_rows_attach_assigns_to_a_run(store, tmp_path):
    t0 = time.time() // 60 * 60 + 10
    run_id = store.new_run("suite", started_at=t0)
    store.finish_run(run_id, "done")
    store.update_run(run_id, ended_at=t0 + 20)
    csv = tmp_path / "hwinfo9.CSV"
    rows = [HEADER, f"{stamp(t0 - 3600)},40.0,9000,1000,Yes\n"]  # data row 1: an hour earlier
    rows += [f"{stamp(t0 + i + 0.2)},51.0,13100,4100,Yes\n" for i in range(0, 20, 2)]  # data rows 2 to 11
    rows += [f"{stamp(t0 + 3600)},40.0,9000,1000,Yes\n"]  # data row 12: an hour later
    csv.write_bytes("".join(rows).encode("latin-1"))

    span = hwinfo.span(store.run(run_id), csv)
    assert (span["path"], span["first_row"], span["last_row"], span["rows"]) == (str(csv), 2, 11, 10)
    assert span["rows"] == hwinfo.attach(store, run_id, csv)[1]  # the same rows
    # the manifest names the log attached to the run (here none matches the pattern), with the same rows
    assert manifest.build(store, run_id)["hwinfo"] == span


def test_slice_keeps_the_header_and_exactly_the_rows_inside_the_windows(tmp_path):
    t0 = time.time() // 60 * 60
    log = tmp_path / "hwinfo4.CSV"
    rows = [HEADER] + [f"{stamp(t0 + s)},{s},Yes\n" for s in (-30, 5, 20, 70, 130, 190)]
    rows += ["13.11.2026,12:48"]  # HWiNFO still writing the last line
    log.write_bytes("".join(rows).encode("latin-1"))
    before = log.read_bytes()
    # two windows with a gap: seconds 0-60 and 120-180
    header, lines = hwinfo.slice_rows(log, [(t0, t0 + 60), (t0 + 120, t0 + 180)])
    assert header == HEADER and [line.split(",")[2] for line in lines] == ["5", "20", "130"]
    assert hwinfo.slice_rows(log, [(t0 + 1000, t0 + 1100)]) == (HEADER, [])
    assert log.read_bytes() == before  # read-only
