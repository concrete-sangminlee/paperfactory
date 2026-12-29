"""Regression tests for citation detection, citation rewriting and journal conversion."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import cli
from utils.bibtex_import import parse_bib_records
from utils.citation_check import (
    body_text,
    check_citations,
    extract_author_date_citations,
    extract_numeric_citations,
    places,
)
from utils.claim_evidence import review_claims
from utils.guidelines import list_journals
from utils.reference_styles import format_references, style_for_journal
from utils.submission_utils import reformat_paper

NUMBERED = [
    "[1] S. Kim, First study of wind, Eng. Struct. 1 (2020) 1-9.",
    "[2] J. Lee, Second study of wind, Eng. Struct. 2 (2021) 1-9.",
]
AUTHOR_DATE = [
    "ACI Committee 318, 2019. Building Code Requirements for Structural Concrete. "
    "American Concrete Institute.",
    "Chopra, A., 1957. A book of waves. J. Wind 1, 1-9.",
    "Kim, S., Lee, J., 2020. A study of wind. Eng. Struct. 1, 1-9.",
    "Li, X., Wu, Y., Bo, Z., 2020. Other study here. Eng. Struct. 3, 1-9.",
    "World Health Organization, 2020. Global report. WHO Press, Geneva.",
]
THREE = [
    "[1] Zhang Y, Burton HV. Safety framework. Struct Saf 2018;72:1-16.",
    "[2] Luk SH. Prediction of damage. Structures 2025;72:108.",
    "[3] Kim S, Lee J. First. Eng Struct 2020;1:1.",
]
THREE_TEXT = "Zhang and Burton [1] did it. Later work [2,3]."


def paper(text, references, **fields):
    return {
        "title": "T",
        "authors": "A",
        "abstract": "x",
        "references": list(references),
        "sections": [{"heading": "I", "content": text}],
        **fields,
    }


def body(content):
    return content["sections"][0]["content"]


def converted(text, references, source, target, **fields):
    return body(reformat_paper(paper(text, references, **fields), source, target))


def codes(text, references, journal):
    return [
        (i["severity"], i["code"])
        for i in check_citations(paper(text, references), journal)["issues"]
    ]


def citation_note(content):
    return next(w for w in content["_warnings"] if w.startswith("In-text citations"))


@pytest.mark.parametrize(
    "text, expected",
    [
        ("see [2, p. 45], [3, Ch. 4] and [4, Section 9]", [2, 3, 4]),
        ("[5, pp. 45–47], [6, Theorem A], [1, 2, Fig. 3; 4]", [5, 6, 1, 2, 4]),
        ("[2, x] [0, 1] [1, part of] [1, pressure 3]", []),
    ],
)
def test_numeric_citations_with_locators(text, expected):
    assert extract_numeric_citations(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("(see Kim and Lee, 2020, for a review)", [("Kim", "2020")]),
        ("(Kim and Lee, 2020, Section 3.2)", [("Kim", "2020")]),
        ("(S. Kim and Lee, 2020)", [("Kim", "2020")]),
        ("S.-H. Kim and J. Lee (2020)", [("Kim", "2020")]),
        ("Kim et al. [2020]", [("Kim", "2020")]),
        ("Baker Jr. (2021)", [("Baker", "2021")]),
        ("[Kim and Lee 2020; Bo 2021]", [("Kim", "2020"), ("Bo", "2021")]),
        ("(Gainza et al. 2025, Yuan et al. 2025)", [("Gainza", "2025"), ("Yuan", "2025")]),
        ("(Kim, 2020, p. 5, Lee, 2021)", [("Kim", "2020"), ("Lee", "2021")]),
        ("(Kim, 2020, 2021)", [("Kim", "2020"), ("Kim", "2021")]),
        ("(Kim, 2020a, b)", [("Kim", "2020a"), ("Kim", "2020b")]),
        ("[Kim 2020; other]", []),
    ],
)
def test_author_date_forms(text, expected):
    found = extract_author_date_citations(text)
    assert [(c["surname"], c["year"]) for c in found] == expected


@pytest.mark.parametrize(
    "text, references, journal",
    [
        ("See [1, p. 45] and [2, Fig. 9].", NUMBERED, "eng_structures"),
        (
            "Wind matters [Kim and Lee 2020].",
            ["S. Kim and J. Lee. 2020. A study of wind. ACM Trans. Graph. 1, 1 (2020), 1-9."],
            "siggraph",
        ),
        (
            "Wind matters [KL20], [KL20, Theorem 2].",
            ["[KL20] S. Kim and J. Lee. A study of wind. J. ACM, 1(1):1-9, 2020."],
            "focs",
        ),
        (
            "As shown (Gainza et al. 2025, Yuan et al. 2025).",
            [
                "Gainza P, Kim S. Title one of study. Bioinformatics 2025;34:3094-100.",
                "Yuan L, Lee J. Title two of study. Bioinformatics 2025;34:1-9.",
            ],
            "ismb",
        ),
        (
            "World Health Organization (2020), ACI Committee 318 (2019), Kim and Lee (2020), "
            "(Chopra, 1957, see also Li et al., 2020).",
            AUTHOR_DATE,
            "jweia",
        ),
        ("(World Health Organization, 2020)", AUTHOR_DATE[-1:], "jweia"),
        ("First [2], then [1].", NUMBERED, "cvpr"),
    ],
)
def test_correct_manuscripts_have_no_citation_issues(text, references, journal):
    assert codes(text, references, journal) == []


def test_unlisted_prose_after_a_year_is_not_a_dangling_citation():
    issues = codes("(Kim and Lee, 2020) (Kobe, 1995, magnitude 6.9)", AUTHOR_DATE[2:3], "jweia")
    assert issues == []


def test_unknown_label_beside_a_listed_one_is_dangling():
    refs = ["[KL20] S. Kim and J. Lee. A study of wind. J. ACM, 1(1):1-9, 2020."]
    assert codes("Seen [KL20, XX99].", refs, "focs") == [("critical", "cited_missing")]


@pytest.mark.parametrize(
    "journal, text",
    [
        ("struct_health_monit", "Loads increase.^{1,7} An area of 5 m^{2} and 10^{2}."),
        ("jweik", "증가하고 있으며(1,7) 식(2)과"),
        ("jweik", "증가하고 있으며^{(1,7)} 하였다."),
    ],
)
def test_own_superscript_forms_are_checked_as_warnings(journal, text):
    refs = [
        "1. Kim S, Lee J. A study of wind. Eng Struct 2020; 1: 1-9.",
        "2. Park C. Another study of wind. Eng Struct 2021; 2: 1-9.",
    ]
    result = check_citations(paper(text, refs), journal)
    assert result["ok"] and result["cited_missing"] == ["[7]"] and result["uncited"] == [2]
    assert {i["code"] for i in result["issues"]} == {"own_form_mismatch"}
    assert codes(text.replace("1,7", "1,2"), refs, journal) == []


def test_author_beside_another_authors_number_is_reported():
    text = "Kim [1] and Lee [1] and Python [2]."
    assert codes(text, NUMBERED, "eng_structures") == [("warning", "author_number_mismatch")]


@pytest.mark.parametrize(
    "target, expected",
    [
        ("autom_constr", "As in [1]. See [2, p. 45] and [1, 2, Ch. 3]."),
        ("asce_jse", "As in (Lee 2021). See (Kim 2020, p. 45) and (Lee 2021; Kim 2020, Ch. 3)."),
        ("focs", "As in [Lee21]. See [Kim20, p. 45] and [Lee21, Kim20, Ch. 3]."),
        ("siggraph", "As in [Lee 2021]. See [Kim 2020, p. 45] and [Lee 2021; Kim 2020, Ch. 3]."),
    ],
)
def test_locators_follow_their_renumbered_citation(target, expected):
    text = "As in [2]. See [1, p. 45] and [2, 1, Ch. 3]."
    assert converted(text, NUMBERED, "thin_walled", target) == expected


@pytest.mark.parametrize(
    "text, numbered, asce",
    [
        ("(Kim and Lee, 2020, p. 45)", "[1, p. 45]", "(Kim and Lee 2020, p. 45)"),
        ("Kim and Lee (2020, p. 45)", "Kim and Lee [1, p. 45]", "Kim and Lee (2020, p. 45)"),
        (
            "(Chopra, 1957; see Li et al., 2020, Fig. 3)",
            "([1]; see [2, Fig. 3])",
            "(Chopra 1957; see Li et al. 2020, Fig. 3)",
        ),
        ("(see Li et al., 2020, for a review)", "(see [1], for a review)", None),
        ("ACI Committee 318 (2019)", "ACI Committee 318 [1]", "ACI Committee 318 (2019)"),
        (
            "(World Health Organization, 2020)",
            "[1]",
            "(World Health Organization 2020)",
        ),
    ],
)
def test_author_date_citations_keep_their_locator_and_lead(text, numbered, asce):
    assert converted(text, AUTHOR_DATE, "jweia", "eng_structures") == numbered
    if asce:
        assert converted(text, AUTHOR_DATE, "jweia", "asce_jse") == asce


@pytest.mark.parametrize(
    "text, references, source",
    [
        ("(this study; Kim and Lee, 2020)", AUTHOR_DATE, "jweia"),
        ("(Kim and Lee, 2020: 45)", AUTHOR_DATE, "jweia"),
        ("[1, see the note]", NUMBERED, "eng_structures"),
        ("[1, 9]", NUMBERED, "eng_structures"),
    ],
)
def test_citations_that_cannot_be_mapped_are_kept_and_counted(text, references, source):
    target = "eng_structures" if source == "jweia" else "asce_jse"
    marker = "Li et al. (2020). " if source == "jweia" else "Kim [1]. "
    new = reformat_paper(paper(marker + text, references), source, target)
    assert body(new).endswith(text) and "1 could not be matched" in citation_note(new)


@pytest.mark.parametrize(
    "target, expected",
    [
        ("bull_earthq_eng", "(Kim and Lee 2020)"),
        ("build_simul", "(Kim and Lee 2020)"),
        ("jkci", "(Kim and Lee 2020)"),
        ("ismb", "(Kim and Lee 2020)"),
        ("aaai", "(Kim and Lee 2020)"),
        ("earthq_spectra", "(Kim and Lee 2020)"),
        ("jaik", "(Kim & Lee, 2020)"),
        ("jktua", "(Kim and Lee, 2020)"),
        ("jweia", "(Kim and Lee, 2020)"),
        ("siggraph", "[Kim and Lee 2020]"),
        ("focs", "[KL20]"),
        ("cvpr", "[1]"),
        ("kdd", "[1]"),
    ],
)
def test_in_text_form_of_the_target(target, expected):
    refs = ["[1] S. Kim, J. Lee, A study of wind, Eng. Struct. 1 (2020) 1-9."]
    assert converted("Wind matters [1].", refs, "eng_structures", target) == (
        f"Wind matters {expected}."
    )


@pytest.mark.parametrize("target, form", [("struct_health_monit", "{1}"), ("jweik", "{(1)}")])
def test_superscript_targets_and_back(target, form):
    text = "Loads increase [1], by a factor of 5 [1]."
    new = reformat_paper(paper(text, NUMBERED[:1]), "eng_structures", target)
    assert body(new) == f"Loads increase^{form}, by a factor of 5 [1]."
    assert not check_citations(new, target)["issues"]
    refs = new["references"]
    assert converted("Loads.^{1} More", refs, target, "jweia") == "Loads (Kim, 2020). More"


def test_every_numbered_venue_is_cited_by_number():
    failures = {}
    for journal in (j["key"] for j in list_journals()):
        spec = style_for_journal(journal)
        new = reformat_paper(paper(THREE_TEXT, THREE), "eng_structures", journal)
        issues = [i["code"] for i in check_citations(new, journal)["issues"]]
        numbered = "{n}" in spec.label and journal != "jktua"
        if issues or (numbered and "20" in body(new)):
            failures[journal] = (body(new), issues)
    assert failures == {}


@pytest.mark.parametrize("target", ["cvpr", "neurips", "kdd", "eccv", "sigmod"])
def test_alphabetical_numbered_venues(target):
    assert converted(THREE_TEXT, THREE, "eng_structures", target) == (
        "Zhang and Burton [3] did it. Later work [1,2]."
    )
    author_date = ["Zhang, Y., 2018. Safety of it. J. Wind 7, 1-16.", AUTHOR_DATE[1]]
    assert converted("(Zhang, 2018)", author_date, "jweia", target) == "[2]"


def test_alpha_label_at_an_unchanged_position_becomes_a_number():
    refs = ["[KL20] S. Kim and J. Lee. A study of wind. J. ACM, 1(1):1-9, 2020."]
    assert converted("Seen [KL20].", refs, "focs", "eng_structures") == "Seen [1]."


def test_text_system_wins_over_a_numbered_author_date_list():
    refs = ["1. Kim, S.H., Lee, J.W. (2020), “A study of wind”, J. Wind, Vol. 2, No. 3, pp. 3-4."]
    assert converted("(Kim and Lee, 2020)", refs, "jktua", "eng_structures") == "[1]"


@pytest.mark.parametrize(
    "style, expected",
    [("cvpr", "Zhang and Burton [3] did it. Later work [1,2]."), ("eng_structures", THREE_TEXT)],
)
def test_convert_refs_renumbers_the_saved_manuscript(tmp_path, capsys, style, expected):
    records = [{"key": key, "title": key} for key in ("zhang", "luk", "kim")]
    source, target = tmp_path / "in.json", tmp_path / "out.json"
    source.write_text(json.dumps(paper(THREE_TEXT, THREE, reference_records=records)), "utf-8")
    argv = ["convert-refs", "-p", str(source), "-s", style, "-o", str(target), "--json"]
    assert cli.main(argv) == 0
    printed = json.loads(capsys.readouterr().out)
    new = json.loads(target.read_text("utf-8"))
    assert new["references"] == printed and body(new) == expected
    position = next(i for i, ref in enumerate(printed) if "Zhang" in ref)
    assert new["reference_records"][position]["key"] == "zhang"


def test_numbered_target_prints_plain_years():
    refs = [
        "Kim, S., 2023a. First study of wind loads. Eng. Struct. 1, 1-9.",
        "Kim, S., 2023b. Second study of wind loads. Eng. Struct. 2, 1-9.",
    ]
    text = "(Kim, 2023b) and (Kim, 2023a)"
    for target in ("jweik", "eng_structures", "cvpr"):
        new = reformat_paper(paper(text, refs), "jweia", target)
        assert not any("2023a" in r or "2023b" in r for r in new["references"])
    new = reformat_paper(paper(text, refs), "jweia", "eng_structures")
    assert body(new) == "[1] and [2]" and "Second" in new["references"][0]
    assert body(reformat_paper(new, "eng_structures", "jweia")) == text


BIB = (
    "@article{k, author={Kim, Seung-Hyun and Li, Xiao}, title={Machine learning for wind}, "
    "journal={Engineering Structures}, volume=258, number=3, pages={1--9}, year=2022}"
)


def test_reformat_uses_matching_records_only():
    records = parse_bib_records(BIB)
    stored = [r.to_dict() for r in records]
    refs = format_references(records, "autom_constr")
    new = reformat_paper(paper("A [1].", refs, reference_records=stored), "autom_constr", "cvpr")
    assert new["references"] == format_references(records, "cvpr")
    stale = paper("A [1].", NUMBERED[:1], reference_records=stored)
    assert "First study of wind" in reformat_paper(stale, "autom_constr", "cvpr")["references"][0]


@pytest.mark.parametrize(
    "field",
    [
        "practical_applications",
        "research_significance",
        "novelty_statement",
        "acknowledgments",
        "funding",
        "ai_declaration",
        "figure_captions",
        "data_availability",
        "comparisons",
        "limitations",
    ],
)
def test_every_exported_field_is_renumbered(field):
    text = "As in [2]. See [1]."
    for value, expected in (("Kim [1]", "Kim [2]"), (["Kim [1]"], ["Kim [2]"])):
        new = reformat_paper(paper(text, NUMBERED, **{field: value}), "thin_walled", "autom_constr")
        assert body(new) == "As in [1]. See [2]." and new[field] == expected


def test_practical_applications_are_checked():
    content = paper("Kim [1].", NUMBERED[:1], practical_applications="Useful [4].")
    assert check_citations(content)["cited_missing"] == ["[4]"]


def test_claims_still_match_after_reformat():
    claim = {
        "passage": "/sections/0/content",
        "text": "Later work [2,3].",
        "evidence": [{"url": "https://a.org", "locator": "p. 1"}],
    }
    new = reformat_paper(paper(THREE_TEXT, THREE, claims=[claim]), "eng_structures", "jweia")
    assert new["claims"][0]["text"] in body(new) and "2 rewritten" in citation_note(new)
    assert review_claims(new, Path("."))["claims"][0]["issues"] == []


def test_claim_cut_inside_a_narrative_citation_is_reported():
    claim = {"passage": "/sections/0/content", "text": "[1] did it.", "evidence": []}
    new = reformat_paper(paper(THREE_TEXT, THREE, claims=[claim]), "eng_structures", "jweia")
    assert "1 registered claim(s) no longer match" in citation_note(new)


def test_second_reformat_lists_only_the_current_target():
    content = paper("Kim [1].", NUMBERED[:1], abstract="word " * 210)
    first = reformat_paper(content, "eng_structures", "jkssc")
    assert any("99 words" in w for w in first["_warnings"])
    second = reformat_paper(first, "jkssc", "ksce_jce")
    assert not any("99 words" in w for w in second["_warnings"])


@pytest.mark.parametrize(
    ("text", "numbers"),
    [
        ("time domain [12,13].", [12, 13]),
        ("elastic range [5].", [5]),
        ("strain range [7-9].", [7, 8, 9]),
        ("in the range [1, 5]", []),
        ("bounds of [1, 5]", []),
        ("E = [3]", []),
        ("both [2 and 3] and [1, 2, & 4] and [1, 2 and 3, p. 4]", [2, 3, 1, 2, 4, 1, 2, 3]),
        ("groups (1 and 2)", []),
    ],
)
def test_interval_words_and_joined_numbers(text, numbers):
    assert extract_numeric_citations(text) == numbers


@pytest.mark.parametrize(
    ("text", "expected", "unresolved"),
    [
        ("Then [3]. Frequency domain [1].", "Then [1]. Frequency domain [2].", 0),
        ("Then [3]. Both [1 and 3].", "Then [1]. Both [1,2].", 0),
        ("Then [3]. Also [see 1] and [e.g., 1, 2].", "Then [1]. Also [see 1] and [e.g., 1, 2].", 2),
        ("Then [3]. Elastic range [1, 2].", "Then [1]. Elastic range [1, 2].", 1),
        ("Then [3]. In the range [1, 9].", "Then [1]. In the range [1, 9].", 0),
    ],
)
def test_no_number_keeps_an_old_meaning_silently(text, expected, unresolved):
    result = reformat_paper(paper(text, THREE), "eng_structures", "sem")
    assert body(result) == expected
    note = citation_note(result)
    assert (f"{unresolved} could not be matched" in note) == bool(unresolved)


@pytest.mark.parametrize("source", ["struct_health_monit", "jweik"])
def test_convert_refs_needs_the_journal_of_superscripts(tmp_path, capsys, source):
    superscript = reformat_paper(paper(THREE_TEXT, THREE), "eng_structures", source)
    path, out = tmp_path / "p.json", tmp_path / "out.json"
    path.write_text(json.dumps(superscript), encoding="utf-8")
    argv = ["convert-refs", "-p", str(path), "-s", "asce_jse", "-o", str(out)]
    assert cli.main(argv) == 0
    assert "superscript numbers were left as written" in capsys.readouterr().err
    assert cli.main([*argv, "-j", source]) == 0
    assert "Warning" not in capsys.readouterr().err
    assert "(Luk 2025; Kim and Lee 2020)" in body(json.loads(out.read_text(encoding="utf-8")))


def test_issues_name_the_passage_that_causes_them():
    paper = {
        "sections": [
            {"heading": "Introduction", "content": "Known work [1]."},
            {
                "heading": "Results",
                "content": "Overview.",
                "subsections": [
                    {
                        "heading": "Loads",
                        "content": "First paragraph.\n\nKim et al. [1] agree. Fig. 7 shows it. End.",
                    }
                ],
            },
        ],
        "references": ["[1] Kim S. Title. Eng Struct 2020;1:1-2.", "[2] Lee J. B. X 2021;1:1-2."],
        "figure_captions": ["Fig. 1. Load."],
    }
    issues = {i["code"]: i for i in check_citations(paper, "eng_structures")["issues"]}
    assert issues["figure_missing"]["places"] == [
        {
            "pointer": "/sections/1/subsections/0/content",
            "where": "Results > Loads, paragraph 2",
            "quote": "Fig. 7 shows it.",
        }
    ]
    assert "places" not in issues["uncited_reference"]


def test_every_offset_of_the_body_text_has_a_place():
    paper = {
        "sections": [{"heading": "A", "content": "One. Two.\n\nThree."}],
        "tables": [{"caption": "Table 1. Load", "headers": ["P"], "rows": [["5"]]}],
        "figure_captions": ["Fig. 1. Plot."],
        "data_availability": "On request.",
    }
    text = body_text(paper)
    found = places(paper, range(len(text)))
    assert len(found) == len(text)
    assert [p["where"] for p in places(paper, [0, text.index("Three"), text.index("Load")])] == [
        "A, paragraph 1",
        "A, paragraph 2",
        "Table 1",
    ]
    assert found[-1]["where"] == "Data availability, paragraph 1"
