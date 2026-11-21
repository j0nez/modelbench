"""The research reader (ticket 12): the backlog table and the notes of a vault, read-only, on a made-up fixture."""

from pathlib import Path

from modelbench import research

VAULT = Path(__file__).parent / "fixtures" / "research"


def test_the_backlog_has_a_row_per_b_id_with_escaped_pipes_kept_in_their_cell():
    rows = research.backlog(VAULT)
    assert [r["id"] for r in rows] == [f"B{n}" for n in range(90, 98)]
    b91 = rows[1]
    assert b91["experiment"] == "Compare `a | b` against `c`"
    assert (b91["lever"], b91["payoff"], b91["cost"], b91["status"]) == (
        "sampling", "pipes survive in a cell", "30 min", "**Open**")
    assert rows[0]["experiment"] == "**Bold** idea with `code`"


def test_a_status_lands_in_the_first_bucket_that_matches():
    buckets = {r["id"]: r["bucket"] for r in research.backlog(VAULT)}
    assert buckets == {"B90": "done", "B91": "open", "B92": "blocked", "B93": "blocked", "B94": "owner",
                       "B95": "on hold", "B96": "other", "B97": "owner"}


def test_links_resolve_by_stem_anywhere_and_an_unresolved_one_stays_plain():
    rows = {r["id"]: r for r in research.backlog(VAULT)}
    assert rows["B90"]["links"] == ["F901-fixture-claim", "F902-second-claim"]
    assert rows["B92"]["links"] == ["scaffold"]
    assert rows["B96"]["links"] == []
    assert research.linkify("[[F901-fixture-claim|F901]] [[nope]] [[scaffold]]", VAULT) == (
        "[F901](/research?note=F901-fixture-claim) nope [scaffold](/research?note=scaffold)")


def test_cost_sorts_by_its_length_in_time():
    rows = {r["id"]: r["cost_minutes"] for r in research.backlog(VAULT)}
    assert rows["B91"] == 30 and rows["B90"] == 60 and rows["B95"] == 24 * 60 and rows["B96"] is None


def test_a_cost_in_words_has_its_length_too():
    assert research.cost_minutes("an hour, no model") == 60
    assert research.cost_minutes("half a day + download") == 12 * 60
    assert research.cost_minutes("a day") == 24 * 60
    assert research.cost_minutes("hours") is None


def test_a_missing_directory_or_a_vault_without_a_backlog_gives_none(tmp_path):
    assert research.backlog(tmp_path / "nowhere") is None
    assert research.backlog(tmp_path) is None


def test_a_finding_note_has_its_frontmatter_and_body():
    n = research.note(VAULT, "F901-fixture-claim")
    assert n["frontmatter"] == {"id": "F901", "type": "finding", "claim": "A made-up claim about the fixture",
                                "evidence": "M+V", "status": "active", "tags": ["finding", "lever/scaffold"]}
    assert n["body"].startswith("# F901 - made up")
    assert research.note(VAULT, "scaffold")["frontmatter"] == {"type": "lever"}
    assert research.note(VAULT, "no-such-note") is None


def test_a_stem_that_leaves_the_vault_is_refused(tmp_path):
    vault = tmp_path / "vault"
    (vault / "plan").mkdir(parents=True)
    (tmp_path / "secret.md").write_text("outside", encoding="utf-8")
    (vault / "inside.md").write_text("inside", encoding="utf-8")
    assert research.note(vault, "inside")["body"] == "inside"
    for stem in ("../secret", r"..\secret", "secret", str(tmp_path / "secret")):
        assert research.note(vault, stem) is None
