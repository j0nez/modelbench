"""Each runner's settings, described once (UI redesign ticket 10): what the Suites page's form, settings window and
changed marks are drawn from."""

import pytest

from modelbench import config, suite_settings


def _shown(kind, cfg):
    return {section.title: [f.key for f in fields] for section, fields in suite_settings.sections(kind, cfg)}


def _builtin(name):
    suite = config.load_defaults()["suites"][name]
    return {k: v for k, v in suite.items() if k not in ("kind", "notes", "measures")}


def test_a_sessions_suite_shows_a_fault_field_only_where_it_means_something():
    cfg = _builtin("sessions")
    assert list(_shown("sessions", cfg)) == ["Project", "Workflow", "Fault", "Limits"]
    assert _shown("sessions", cfg)["Fault"] == ["fault"]
    assert _shown("sessions", {**cfg, "fault": "stale-state"})["Fault"] == ["fault", "fault_session"]
    assert _shown("sessions", {**cfg, "fault": "cut"})["Fault"] == ["fault", "fault_session", "fault_step"]


def test_a_tests_suite_shows_the_sections_its_tests_need():
    assert list(_shown("quality", _builtin("instructions"))) == ["Tests", "Answers"]
    agent = _shown("quality", _builtin("tool-use"))
    assert list(agent) == ["Tests", "Answers", "Agent loop"] and "max_errors" in agent["Agent loop"]
    edit = _shown("quality", _builtin("edit"))
    assert list(edit) == ["Tests", "Answers", "Agent loop", "Fixing code"] and "max_errors" not in edit["Agent loop"]
    mixed = _shown("quality", {"tests": ["ifeval.classic", "ruler.niah_single_2"]})
    assert list(mixed) == ["Tests", "Answers", "Long prompts"]


def test_typed_text_becomes_the_settings_value_or_an_error_naming_it():
    def parse(kind, key, text):
        return suite_settings.parse(suite_settings.field(kind, key), text)
    assert parse("sessions", "context_tokens", " 65536 ") == 65536
    assert parse("speed", "ladder", "4096, 512") == [4096, 512]
    assert parse("quality", "depths", "0, 0.5,1") == [0.0, 0.5, 1.0]
    assert parse("sessions", "context_guard", "off") == "off" and parse("sessions", "context_guard", "0.7") == 0.7
    for kind, key, text in (("sessions", "max_steps", "many"), ("speed", "ladder", "512, x"),
                            ("sessions", "context_guard", "most")):
        with pytest.raises(ValueError, match=key):
            parse(kind, key, text)
    ladder = suite_settings.field("speed", "ladder")
    assert suite_settings.text(ladder, [512, 4096]) == "512, 4096"
    assert suite_settings.text(suite_settings.field("quality", "depths"), [0.0, 0.25]) == "0, 0.25"


def test_fields_in_common_steps_offer_their_common_values():
    common = dict(suite_settings.field("sessions", "context_tokens").common)
    assert common["32768"] == "32k tokens" and "131072" in common
    assert suite_settings.field("sessions", "fault").common == ()  # a choice has its choices instead


def test_the_changes_from_a_template_are_the_settings_that_differ_and_the_sampler():
    speed = _builtin("speed")
    mine = {**speed, "repetitions": 5, "sampler": {"temperature": 0.7}}
    assert suite_settings.changes("speed", mine, speed) == {"repetitions": (3, 5),
                                                            "sampler": (None, {"temperature": 0.7})}
    assert suite_settings.changes("speed", speed, speed) == {}
    # a key the template leaves out is the runner's default there
    instructions = _builtin("instructions")
    assert suite_settings.changes("quality", {**instructions, "max_steps": 25}, instructions) == {}


def test_an_empty_suite_starts_from_its_runners_defaults():
    for kind in ("speed", "sessions"):
        assert suite_settings.check(kind, suite_settings.empty(kind))
    tests = suite_settings.empty("quality")
    assert tests["tests"] == [] and "sampler" not in tests
    with pytest.raises(ValueError, match="tests"):
        suite_settings.check("quality", tests)
