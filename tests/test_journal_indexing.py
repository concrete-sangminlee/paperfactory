"""Journal indexing metadata (Web of Science index, KCI, SJR quartile) and its CLI filter."""

import json

import pytest

from cli import main
from utils.guidelines import (
    journal_indexing,
    list_journals,
    load_guideline,
    validate_guideline,
)

GOOD = {
    "wos_index": "SCIE",
    "kci": False,
    "sjr": {
        "year": 2024,
        "best_quartile": "Q1",
        "categories": {"Civil and Structural Engineering": "Q1", "Building and Construction": "Q2"},
    },
    "source": "https://www.scimagojr.com/",
    "checked_on": "2026-12-16",
}


def _with(indexing):
    g = load_guideline("eng_structures")
    g["indexing"] = indexing
    return g


def test_valid_block_passes():
    assert validate_guideline(_with(GOOD)) == []


@pytest.mark.parametrize(
    "bad, message",
    [
        ("Q1", "indexing must be an object"),
        ({**GOOD, "wos_index": "Scopus"}, "wos_index"),
        ({**GOOD, "kci": "yes"}, "indexing.kci"),
        ({**GOOD, "kci_level": "A"}, "indexing.kci_level"),
        ({**GOOD, "sjr": {**GOOD["sjr"], "year": "2024"}}, "sjr.year"),
        ({**GOOD, "sjr": {**GOOD["sjr"], "best_quartile": "A"}}, "best_quartile must be Q1-Q4"),
        ({**GOOD, "sjr": {**GOOD["sjr"], "categories": {"X": "top"}}}, "categories"),
        ({**GOOD, "sjr": {**GOOD["sjr"], "best_quartile": "Q2"}}, "best category quartile"),
    ],
)
def test_invalid_blocks_are_reported(bad, message):
    issues = validate_guideline(_with(bad))
    assert any(message in i for i in issues), issues


def test_summary_and_missing_data():
    assert journal_indexing(_with(GOOD)) == {
        "wos_index": "SCIE",
        "kci": False,
        "kci_level": None,
        "kiise_grade": None,
        "sjr_year": 2024,
        "sjr_quartile": "Q1",
        "sjr_categories": GOOD["sjr"]["categories"],
    }
    g = load_guideline("eng_structures")
    g.pop("indexing", None)
    assert journal_indexing(g) == {
        "wos_index": None,
        "kci": None,
        "kci_level": None,
        "kiise_grade": None,
        "sjr_year": None,
        "sjr_quartile": None,
        "sjr_categories": {},
    }


def test_list_journals_reports_indexing():
    for j in list_journals():
        for key in ("wos_index", "kci", "sjr_year", "sjr_quartile", "sjr_categories"):
            assert key in j


@pytest.fixture
def custom_dir(tmp_path, monkeypatch):
    """Two custom journals: one SCIE Q1, one KCI without SJR data."""
    base = load_guideline("eng_structures")
    q1 = {**base, "journal_name": "Custom Q1 Journal", "indexing": GOOD}
    kci = {
        **base,
        "journal_name": "Custom KCI Journal",
        "indexing": {"kci": True, "kci_level": "등재"},
    }
    (tmp_path / "zz_q1.json").write_text(json.dumps(q1), encoding="utf-8")
    (tmp_path / "zz_kci.json").write_text(json.dumps(kci), encoding="utf-8")
    monkeypatch.setenv("PAPERFACTORY_GUIDELINES_DIR", str(tmp_path))


def _keys(capsys, *argv):
    assert main(["journals", "--json", *argv]) == 0
    return {j["key"] for j in json.loads(capsys.readouterr().out)}


def test_cli_filters(custom_dir, capsys):
    assert "zz_q1" in _keys(capsys, "--q1")
    assert "zz_kci" not in _keys(capsys, "--q1")
    assert "zz_q1" in _keys(capsys, "--q1", "--index", "SCI+SCIE")
    assert "zz_q1" not in _keys(capsys, "--index", "ESCI")
    assert "zz_kci" in _keys(capsys, "--index", "KCI")


def test_cli_text_shows_tags(custom_dir, capsys):
    assert main(["journals", "--q1"]) == 0
    out = capsys.readouterr().out
    assert "zz_q1" in out and "[SCIE, SJR 2024 Q1]" in out
    assert main(["journals", "--index", "KCI"]) == 0
    assert "[KCI 등재]" in capsys.readouterr().out


def test_bundled_q1_and_kci_journals():
    q1 = {j["key"] for j in list_journals() if j["sjr_quartile"] == "Q1"}
    assert {"eng_structures", "asce_jse", "ijcsm"} <= q1 and "ksce_jce" not in q1
    for j in list_journals():
        if j["venue_type"] == "conference":
            assert j["wos_index"] is None and not j["kci"], j["key"]
            continue
        assert (j["wos_index"] == "SCIE") != bool(j["kci"]), j["key"]


def test_bundled_indexing_blocks_are_valid():
    for j in list_journals():
        g = load_guideline(j["key"])
        if "indexing" in g:
            assert validate_guideline(g) == [], j["key"]
