"""Journal registry tests that cannot pass by construction.

* tst-07: every alias resolves to a *hard-coded* journal (mirroring CLAUDE.md), so a
  wrong target in ``JOURNAL_ALIASES`` fails instead of being compared with itself.
* tst-08: the suite is isolated from the developer's ``PAPERFACTORY_*`` variables.
* tst-11: ``check_paper`` / ``submission_checklist`` accept a complete paper for every
  bundled journal (keys read from the bundled folder, not the env-dependent registry).
* tst-12: every ``list_journals`` field equals the raw JSON; the negative branches of
  ``validate_guideline``.
"""

from __future__ import annotations

import copy
import json
import os
import warnings

import pytest
from _paper_fixtures import passing_paper
from conftest import TEST_SWITCHES

from utils.guidelines import (
    DEFAULT_GUIDELINES_DIR,
    GUIDELINES_DIR_ENV,
    JOURNAL_ALIASES,
    GuidelineWarning,
    available_journal_keys,
    list_journals,
    load_guideline,
    resolve_journal_key,
    validate_guideline,
)
from utils.quality_checker import check_paper
from utils.submission_utils import submission_checklist

#: The 30 bundled journals, read from the folder (independent of PAPERFACTORY_GUIDELINES_DIR).
BUNDLED = sorted(f[:-5] for f in os.listdir(DEFAULT_GUIDELINES_DIR) if f.endswith(".json"))

#: CLAUDE.md "Supported Journals": alias -> (key, journal_name).  Hard-coded on purpose.
EXPECTED_ALIASES = {
    "jcsr": ("steel_comp_struct", "Journal of Constructional Steel Research"),
    "cbm": ("const_build_mat", "Construction and Building Materials"),
    "ccc": ("cem_con_comp", "Cement and Concrete Composites"),
    "aic": ("autom_constr", "Automation in Construction"),
    "engstruct": ("eng_structures", "Engineering Structures"),
    "buildings": ("buildings_mdpi", "Buildings"),
    "ksce": ("ksce_jce", "KSCE Journal of Civil Engineering"),
    "jksce": (
        "ksce_kr",
        "KSCE Journal of Civil and Environmental Engineering Research (대한토목학회논문집)",
    ),
    "ksce_jcer": (
        "ksce_kr",
        "KSCE Journal of Civil and Environmental Engineering Research (대한토목학회논문집)",
    ),
    "kci": ("jkci", "Journal of the Korea Concrete Institute (한국콘크리트학회 논문집)"),
    "kssc": ("jkssc", "Journal of Korean Society of Steel Construction (한국강구조학회 논문집)"),
    "kjoss": ("jkssc", "Journal of Korean Society of Steel Construction (한국강구조학회 논문집)"),
    "eesk": (
        "jeesk",
        "Journal of the Earthquake Engineering Society of Korea (한국지진공학회 논문집)",
    ),
    "aik": ("jaik", "Journal of the Architectural Institute of Korea (대한건축학회논문집)"),
    "ksmi": (
        "jksmi",
        "Journal of the Korea Institute for Structural Maintenance and Inspection (한국구조물진단유지관리공학회 논문집)",
    ),
    "coseik": (
        "jcoseik",
        "Journal of the Computational Structural Engineering Institute of Korea (한국전산구조공학회 논문집)",
    ),
    "kibc": (
        "jkibc",
        "Journal of the Korea Institute of Building Construction (한국건축시공학회지)",
    ),
    "kosham": (
        "jkosham",
        "Journal of the Korean Society of Hazard Mitigation (한국방재학회논문집)",
    ),
    "kicem": (
        "kjcem",
        "Korean Journal of Construction Engineering and Management (한국건설관리학회 논문집)",
    ),
    "weik": ("jweik", "Journal of the Wind Engineering Institute of Korea (한국풍공학회지)"),
}


def _raw(key: str) -> dict:
    with open(os.path.join(DEFAULT_GUIDELINES_DIR, f"{key}.json"), encoding="utf-8-sig") as f:
        return json.load(f)


# ── tst-07 ───────────────────────────────────────────────────────────────────


class TestAliases:
    def test_alias_table_is_exactly_the_documented_one(self):
        assert set(JOURNAL_ALIASES) == set(EXPECTED_ALIASES)

    @pytest.mark.parametrize("alias", sorted(EXPECTED_ALIASES))
    def test_alias_target_and_journal_name(self, alias):
        key, name = EXPECTED_ALIASES[alias]
        assert resolve_journal_key(alias) == key
        assert resolve_journal_key(alias.upper()) == key
        assert load_guideline(alias)["journal_name"] == name

    def test_aliases_are_listed_in_claude_md(self):
        with open(os.path.join(os.path.dirname(DEFAULT_GUIDELINES_DIR), "CLAUDE.md")) as f:
            text = f.read()
        for alias, (key, _) in EXPECTED_ALIASES.items():
            assert f"`{alias}`" in text
            assert f"`{key}`" in text


# ── tst-08 ───────────────────────────────────────────────────────────────────


class TestEnvironmentIsolation:
    def test_no_user_paperfactory_variables_leak(self):
        assert GUIDELINES_DIR_ENV not in os.environ
        leaked = {
            n
            for n in os.environ
            if n.startswith("PAPERFACTORY_")
            and n not in ("PAPERFACTORY_RUNS_DIR", "PAPERFACTORY_CACHE_DIR", *TEST_SWITCHES)
        }
        assert leaked == set()
        assert available_journal_keys() == BUNDLED

    def test_runs_and_cache_go_to_temporary_folders(self):
        root = os.path.dirname(DEFAULT_GUIDELINES_DIR)
        for name in ("PAPERFACTORY_RUNS_DIR", "PAPERFACTORY_CACHE_DIR"):
            assert not os.path.abspath(os.environ[name]).startswith(root)


# ── tst-11 ───────────────────────────────────────────────────────────────────


def test_eighteen_bundled_journals():
    assert len(BUNDLED) == 30


@pytest.mark.parametrize("journal", BUNDLED)
def test_complete_paper_passes_every_journal(journal, figs):
    paper = passing_paper(journal)
    result = check_paper(paper, journal, figures=figs[:7])
    assert result["passed"] is True, result["summary"]
    assert result["critical_failures"] == []
    assert result["score"] >= 90
    assert result["journal"] == _raw(journal)["journal_name"]
    checklist = submission_checklist(paper, journal, figures=figs[:7], quality=result)
    assert checklist["checks_passed"] is True


@pytest.mark.parametrize("journal", BUNDLED)
def test_incomplete_paper_fails_every_journal(journal, figs):
    """The same paper with one figure file too few is rejected by every journal."""
    paper = passing_paper(journal, figure_captions=[f"Fig. {i}." for i in range(1, 6)])
    result = check_paper(paper, journal, figures=figs[:5])
    assert result["passed"] is False
    assert "figure_count" in result["critical_failures"]


# ── tst-12: list_journals ────────────────────────────────────────────────────


@pytest.mark.parametrize("key", BUNDLED)
def test_list_journals_fields_match_raw_json(key):
    entry = next(j for j in list_journals() if j["key"] == key)
    raw = _raw(key)
    ms = raw["manuscript_structure"]
    assert entry == {
        "key": key,
        "name": raw["journal_name"],
        "abbreviation": raw["abbreviation"],
        "publisher": raw["publisher"],
        "reference_style": raw["references"]["style"],
        "abstract_word_limit": ms["abstract_word_limit"],
        "highlights_required": ms.get("highlights_required", False) is True,
        "highlights_recommended": ms.get("highlights_recommended", False) is True,
        "graphical_abstract_required": ms.get("graphical_abstract_required", False) is True,
        "word_limit": ms.get("word_limit"),
        "wos_index": raw.get("indexing", {}).get("wos_index"),
        "kci": raw.get("indexing", {}).get("kci"),
        "kci_level": raw.get("indexing", {}).get("kci_level"),
        "sjr_year": raw.get("indexing", {}).get("sjr", {}).get("year"),
        "sjr_quartile": raw.get("indexing", {}).get("sjr", {}).get("best_quartile"),
        "sjr_categories": raw.get("indexing", {}).get("sjr", {}).get("categories", {}),
    }


def test_list_journals_reports_graphical_abstract_requirement(tmp_path, monkeypatch):
    """No bundled journal requires a graphical abstract; a custom one must be listed so."""
    custom = load_guideline("jweia")
    custom["journal_name"] = "GA Journal"
    custom["manuscript_structure"]["graphical_abstract_required"] = True
    custom["manuscript_structure"]["highlights_required"] = False
    custom["manuscript_structure"]["highlights_recommended"] = True
    custom["manuscript_structure"]["word_limit"] = 7000
    (tmp_path / "ga_j.json").write_text(json.dumps(custom), encoding="utf-8")
    monkeypatch.setenv(GUIDELINES_DIR_ENV, str(tmp_path))
    entry = next(j for j in list_journals() if j["key"] == "ga_j")
    assert entry["graphical_abstract_required"] is True
    assert entry["highlights_required"] is False and entry["highlights_recommended"] is True
    assert entry["word_limit"] == 7000 and entry["name"] == "GA Journal"
    assert len(list_journals()) == 31


def test_list_journals_collects_skipped_files(tmp_path, monkeypatch):
    (tmp_path / "broken.json").write_text("[1, 2]", encoding="utf-8")
    monkeypatch.setenv(GUIDELINES_DIR_ENV, str(tmp_path))
    skipped: list = []
    journals = list_journals(skipped=skipped)
    assert [j["key"] for j in journals] == BUNDLED
    assert [s["key"] for s in skipped] == ["broken"]
    assert "expected a JSON object" in skipped[0]["error"]
    with pytest.warns(GuidelineWarning, match="broken"):
        list_journals()


# ── tst-12: validate_guideline ───────────────────────────────────────────────


def _valid():
    return load_guideline("jweia")


def _mutate(path: str, value):
    g = _valid()
    *parents, leaf = path.split(".")
    node = g
    for p in parents:
        node = node[p]
    if value is _DELETE:
        del node[leaf]
    else:
        node[leaf] = value
    return g


_DELETE = object()


@pytest.mark.parametrize("key", BUNDLED)
def test_bundled_guidelines_are_valid(key):
    assert validate_guideline(_raw(key)) == []


@pytest.mark.parametrize(
    "path,value,expected",
    [
        ("manuscript_structure.abstract_word_limit", 0, "abstract_word_limit must be a positive"),
        ("manuscript_structure.abstract_word_limit", -5, "abstract_word_limit must be a positive"),
        (
            "manuscript_structure.abstract_word_limit",
            True,
            "abstract_word_limit must be a positive",
        ),
        ("manuscript_structure.abstract_word_limit", "250", "abstract_word_limit must be a pos"),
        ("manuscript_structure.word_limit", 0, "word_limit must be a positive integer"),
        (
            "manuscript_structure.abstract_word_recommended_minimum",
            2.5,
            "abstract_word_recommended_minimum must be a positive integer",
        ),
        ("manuscript_structure.abstract_word_limit", _DELETE, "Missing manuscript_structure.abs"),
        ("manuscript_structure.sections", _DELETE, "Missing manuscript_structure.sections"),
        ("manuscript_structure.sections", "Introduction", "sections must be a list of strings"),
        ("manuscript_structure.sections", ["Intro", 3], "sections must be a list of strings"),
        ("manuscript_structure.highlights_required", "yes", "highlights_required must be true"),
        ("manuscript_structure.highlights_recommended", 1, "highlights_recommended must be true"),
        (
            "manuscript_structure.graphical_abstract_required",
            "no",
            "graphical_abstract_required must be true or false",
        ),
        (
            "manuscript_structure.practical_applications_required",
            None,
            "practical_applications_required must be true or false",
        ),
        ("manuscript_structure", [], "manuscript_structure must be an object"),
        ("references", "Harvard", "references must be an object"),
        ("references.style", _DELETE, "Missing references.style"),
        ("references.examples", _DELETE, "Missing references.examples"),
        ("references.examples", [], "references.examples must be a non-empty list"),
        ("references.examples", "Smith 2020", "references.examples must be a non-empty list"),
        ("formatting", "double spaced", "formatting must be an object"),
        ("figures_tables", ["Fig. 1"], "figures_tables must be an object"),
        ("submission_notes", "none", "submission_notes must be an object"),
        ("publisher", _DELETE, "Missing top-level key: publisher"),
        ("scope", _DELETE, "Missing top-level key: scope"),
    ],
)
def test_validate_guideline_reports(path, value, expected):
    issues = validate_guideline(_mutate(path, value))
    assert any(expected in issue for issue in issues), issues


def test_validate_guideline_accepts_optional_keys_absent():
    g = _valid()
    for key in ("highlights_required", "word_limit", "graphical_abstract_required"):
        g["manuscript_structure"].pop(key, None)
    assert validate_guideline(g) == []
    g["manuscript_structure"]["word_limit"] = 8000
    assert validate_guideline(g) == []


def test_invalid_custom_guideline_warns_on_load(tmp_path, monkeypatch):
    bad = copy.deepcopy(_valid())
    bad["manuscript_structure"]["abstract_word_limit"] = 0
    (tmp_path / "zero_limit.json").write_text(json.dumps(bad), encoding="utf-8")
    monkeypatch.setenv(GUIDELINES_DIR_ENV, str(tmp_path))
    with pytest.warns(GuidelineWarning, match="abstract_word_limit must be a positive"):
        load_guideline("zero_limit")


def test_bundled_guideline_loads_without_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load_guideline("ksce")
