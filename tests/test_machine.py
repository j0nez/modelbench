import json

from modelbench import machine, views
from modelbench.store import Store, _machine_before_ticket_11


def stick(gb, mts, part="F4-3200C16-8GVKB", slot="DIMM 1", bank="P0 CHANNEL A"):
    return {"Capacity": gb << 30, "Speed": mts, "ConfiguredClockSpeed": mts, "PartNumber": part + "   ",
            "DeviceLocator": slot, "BankLabel": bank}


def test_two_sticks():
    m = machine.read(lambda: {"memory": [stick(8, 2133), stick(8, 2133, bank="P0 CHANNEL B")],
                              "cpu": "AMD Ryzen 7 2700X Eight-Core Processor   "})
    assert m["label"] == "16 GB 2x8 @2133"
    assert m["ram_mib"] == 16384 and m["cpu"] == "AMD Ryzen 7 2700X Eight-Core Processor"
    assert m["modules"][0] == {"mib": 8192, "mts": 2133, "spd_mts": 2133, "part": "F4-3200C16-8GVKB",
                               "slot": "P0 CHANNEL A DIMM 1"}
    assert m["commit_limit_mib"] > 0


def test_four_sticks_run_at_the_slowest():
    m = machine.read(lambda: {"memory": [stick(8, 2133), stick(8, 2133), stick(8, 2400, "KVR21N15D8/8"),
                                         stick(8, 2400, "KVR21N15D8/8")], "cpu": "x"})
    assert m["label"] == "32 GB 4x8 @2133"


def test_mixed_sizes_and_one_stick():
    assert machine.label({"modules": [{"mib": 16384}, {"mib": 8192}], "mts": 3200}) == "24 GB 16+8 @3200"
    m = machine.read(lambda: {"memory": stick(16, 3200), "cpu": "x"})  # PowerShell sends one stick as an object
    assert m["label"] == "16 GB 1x16 @3200"


def test_a_failed_query_still_gives_the_size():
    def broken():
        raise OSError("no powershell")
    m = machine.read(broken)
    assert "no powershell" in m["error"] and m["modules"] == []
    assert m["label"].endswith("GB")


def test_old_runs_get_the_config_they_ran_on(tmp_path):
    path = tmp_path / "old.db"
    with Store(path) as s:
        old = s.new_run("suite", family="llamacpp")
        imported = s.new_run("import", family="llamacpp")
        s.db.execute("UPDATE runs SET provenance = '{\"server\": {}}' WHERE id = ?", (old,))
        # the database as it was before ticket 11's migration
        s.db.execute("DROP TABLE profiles")  # ticket 13's migration, after it
        s.db.execute("DROP TABLE sweeps")  # ticket 16's
        s.db.execute("DROP TABLE chats")  # the UI redesign's
        s.db.execute("DROP TABLE sessions")  # agentic ticket 03's
        s.db.executescript("ALTER TABLE runs DROP COLUMN arm_id; ALTER TABLE runs DROP COLUMN experiment_id; "
                           "DROP TABLE arms; DROP TABLE experiments;")  # benchmarking ticket 03's
        s.db.execute("ALTER TABLE runs RENAME COLUMN idle_reading TO baseline")  # the idle-reading migration's
        s.db.execute(f"PRAGMA user_version = {Store.MIGRATIONS.index(_machine_before_ticket_11)}")
    with Store(path) as s:
        prov = s.run(old)["provenance"]
        assert prov["machine"]["label"] == "16 GB 2x8 @2133" and prov["machine"]["inferred"]
        assert "server" in prov
        assert "machine" not in s.run(imported)["provenance"]
        assert views.result_row(s.run(old))["machine"] == "16 GB 2x8 @2133 (inferred)"


def test_a_new_run_records_the_machine(store):
    run_id = store.new_run("suite", family="llamacpp")
    store.finish_run(run_id, "done", provenance={"machine": machine.facts()})
    assert views.result_row(store.run(run_id))["machine"] == "16 GB 2x8 @2133"
    assert json.dumps(store.run(run_id)["provenance"])  # stored as JSON
