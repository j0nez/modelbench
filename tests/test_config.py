"""defaults.toml with local.toml over it (the repo going public): tables merge key by key, local.toml wins, and with no
local.toml the machine-specific values are neutral and every feature that needs one is off and says so."""

import os
import subprocess
import sys

import pytest

from modelbench import config, hwinfo, research, tools
from modelbench import trial_isolation as ti


def test_tables_merge_key_by_key_and_the_local_value_wins():
    base = {"servers": {"a": {"exe": "a", "port": 1, "flags": ["-x"]}}, "settings": {"k": 1, "j": 2}, "top": [1, 2]}
    over = {"servers": {"a": {"exe": "C:/tools/a.exe", "flags": []}, "b": {"exe": "b"}}, "settings": {"k": 9},
            "top": [3]}
    assert config.merge(base, over) == {
        "servers": {"a": {"exe": "C:/tools/a.exe", "port": 1, "flags": []}, "b": {"exe": "b"}},
        "settings": {"k": 9, "j": 2}, "top": [3]}
    assert base["servers"]["a"]["exe"] == "a"  # the inputs are left as they were


def test_without_local_toml_the_programs_come_from_path_and_the_paths_are_empty():
    assert not config.local_path().exists()  # conftest: no test sees the owner's local.toml
    defaults = config.load_defaults()
    assert {name: s["exe"] for name, s in defaults["servers"].items()} == {
        "llama-server": "llama-server", "bmoe-server": "bmoe-server", "bmoe-cli": "bmoe-cli",
        "llama-bench": "llama-bench", "lmstudio": "lms"}
    assert [defaults["settings"][k] for k in ("brain_models_json", "hwinfo_pattern", "research_dir")] == ["", "", ""]
    assert config.load()["machine"] == {"private_dirs": [], "off_limits": [], "restricted_dirs": [],
                                        "omp_live_config": "", "brain_dir": "", "brain_python": ""}


def test_local_toml_overrides_what_init_imports_and_keeps_the_rest(local_toml, store):
    local_toml({"servers": {"llama-server": {"exe": "C:/tools/llama.cpp/llama-server.exe"}},
                "settings": {"hwinfo_pattern": "D:/logs/hwinfo*.CSV"}})
    plain = config.load_defaults(local="missing.toml")
    defaults = config.load_defaults()
    server = defaults["servers"]["llama-server"]
    assert server["exe"] == "C:/tools/llama.cpp/llama-server.exe"
    assert {k: v for k, v in server.items() if k != "exe"} == {
        k: v for k, v in plain["servers"]["llama-server"].items() if k != "exe"}  # port, flags, kind: the defaults'
    assert defaults["settings"] == {**plain["settings"], "hwinfo_pattern": "D:/logs/hwinfo*.CSV"}
    assert defaults["suites"] == plain["suites"]
    store.import_defaults(defaults)
    assert store.server("llama-server")["exe"] == "C:/tools/llama.cpp/llama-server.exe"
    assert store.setting("hwinfo_pattern") == "D:/logs/hwinfo*.CSV"


def test_a_setting_in_the_database_counts_before_local_toml(local_toml, store):
    local_toml({"settings": {"research_dir": "D:/research"}})
    assert config.setting("research_dir") == config.setting("research_dir", store) == "D:/research"
    store.set_setting("research_dir", "D:/elsewhere")
    assert config.setting("research_dir", store) == "D:/elsewhere"
    assert config.setting("no_such_setting", store) is None


def test_the_machine_lists_are_paths_each_once(local_toml):
    local_toml({"machine": {"private_dirs": ["D:/private"], "off_limits": ["D:/private", "", "D:/brain"],
                            "restricted_dirs": ["D:/brain/", "D:/omp"]}})
    assert [p.as_posix() for p in config.machine_dirs("private_dirs", "off_limits", "restricted_dirs")] == [
        "D:/private", "D:/brain", "D:/omp"]
    assert [p.as_posix() for p in ti.off_limits()] == ["D:/private", "D:/brain"]
    assert [p.as_posix() for p in ti.private_dirs()] == ["D:/private"]
    with pytest.raises(ti.Refused, match="off-limits"):
        ti.check_workspace("D:/brain/somewhere")


def test_with_no_paths_set_each_feature_is_off_and_says_so(store, tmp_path):
    assert hwinfo.configured(store) == "" and hwinfo.newest() is None and hwinfo.live() == {}
    with pytest.raises(FileNotFoundError, match="hwinfo_pattern setting is empty"):
        hwinfo.attach(store, store.new_run("suite"))
    with pytest.raises(ValueError, match="brain_models_json"):
        store.import_brain_models(config.setting("brain_models_json", store))
    assert ti.live_config() is None and ti.off_limits() == () and ti.template()["tools"]["restrictedFolders"] == []
    agent = ti.write_agent_folder(tmp_path / "t", "http://127.0.0.1:50123", "m", ctx=4096)
    assert ti.live_diff(agent) is None
    brain = tools.load("brain")
    assert brain["unset"] == ["brain_dir"] and brain["source_hash"] is None and brain["repo"] == ""
    with pytest.raises(ti.Refused, match="brain_dir"):
        ti.write_agent_folder(tmp_path / "t2", "http://127.0.0.1:50123", "m", ctx=4096, harness_tools=[brain])
    with pytest.raises(ti.Refused, match="brain_dir"):
        ti.brain_home_for(tmp_path / "t3", [brain])


def test_the_brain_tool_takes_its_folders_from_the_brain_dir_setting(local_toml, tmp_path):
    (tmp_path / "brain" / "brain-pi").mkdir(parents=True)
    (tmp_path / "brain" / "brain-pi" / "index.ts").write_text("// brain\n", encoding="utf-8")
    local_toml({"machine": {"brain_dir": (tmp_path / "brain").as_posix()}})
    brain = tools.load("brain")
    assert brain["source"] == (tmp_path / "brain" / "brain-pi").as_posix()
    assert brain["repo"] == (tmp_path / "brain").as_posix() and "unset" not in brain
    assert brain["source_hash"] == tools.tree_hash(tmp_path / "brain" / "brain-pi", tools.SOURCE_SKIP)


def test_outside_pytest_the_research_default_is_local_tomls(local_toml, tmp_path):
    """A fresh interpreter without the tests' research folder (so not refused as under pytest): the research folder
    comes from local.toml, and is None with no local.toml."""
    local = local_toml({"settings": {"research_dir": "D:/research/local-frontier"}})
    code = "from modelbench import research; print(research.default_dir())"
    env = {k: v for k, v in os.environ.items() if k not in (research.ENV, "PYTEST_CURRENT_TEST")}
    for path, expected in ((local, "D:/research/local-frontier"), (tmp_path / "none.toml", "None")):
        out = subprocess.run([sys.executable, "-c", code], env={**env, config.LOCAL_ENV: str(path)},
                             capture_output=True, text=True, check=True).stdout.strip()
        assert out == expected
