"""Venue LaTeX classes, live cross-references, page counts and accepted file types."""

import copy
import json
import os
import re
import shutil
import subprocess
import warnings

import pytest
from PIL import Image

import cli
from utils import latex_build
from utils.blind_copy import blind_copy
from utils.citation_check import check_citations, ieee_number, own_references
from utils.figure_utils import figure_inches
from utils.guidelines import (
    available_journal_keys,
    default_format,
    format_warning,
    load_guideline,
    validate_guideline,
)
from utils.latex_build import compile_latex, measure_pages
from utils.latex_classes import page_layout, venue_class
from utils.latex_generator import generate_latex
from utils.quality_checker import PAGE_ESTIMATE_MARGIN, check_paper, estimate_venue_pages
from utils.submission_utils import reformat_paper, submission_checklist

NEEDS_TEX = pytest.mark.skipif(not shutil.which("pdflatex"), reason="pdflatex not installed")
DEMOS = os.path.join(os.path.dirname(__file__), "..", "examples")
CLASS_VENUES = [k for k in available_journal_keys() if venue_class(load_guideline(k))]
KIT_VENUES = [k for k in CLASS_VENUES if venue_class(load_guideline(k)).package]
CCS = (
    "\\begin{CCSXML}\n<ccs2012/>\n\\end{CCSXML}\n"
    "\\ccsdesc[500]{Computing methodologies~Machine learning}"
)
AUTHORS = [
    {
        "name": "Jane Kim",
        "affiliations": ["Dept. of Civil Eng., SNU, Seoul, Korea"],
        "email": "a_b@x.org",
        "orcid": "0000-0002-1825-0097",
        "corresponding": True,
    },
    {"name": "Lee Park", "affiliations": ["ETH Zurich"]},
]
REFERENCES = [
    "[1] S. Kim, J. Lee, Wind load of roofs, Eng. Struct. 1 (2020) 1-2. "
    "https://doi.org/10.1016/j.engstruct.2020.110555"
]


def _paper(content="Text.", **extra):
    deep = [{"heading": "Models", "content": "x", "subsections": [{"heading": "Net"}]}]
    return {
        "title": "Wind loads: a benchmark of many models for low-rise buildings in open terrain",
        "authors": AUTHORS,
        "abstract": "We predict loads.",
        "keywords": ["wind & rain", "roofs"],
        "sections": [
            {"heading": "Introduction", "content": content},
            {"heading": "Methods", "content": "y", "subsections": deep},
        ],
        "references": REFERENCES,
        **extra,
    }


def _table(rows, headers=("ID", "V"), **extra):
    return {"caption": "Table 1. Data.", "headers": list(headers), "rows": rows, **extra}


def _export(tmp_path, journal, paper, figures=()):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        path, _bib = generate_latex(paper, journal, list(figures), output_dir=str(tmp_path))
    with open(path, encoding="utf-8") as f:
        return path, f.read(), [str(w.message) for w in caught]


def _tex(tmp_path, journal, content="Text.", figures=(), **extra):
    return _export(tmp_path, journal, _paper(content, **extra), figures)[1]


def _picture(folder, name, inches, dpi=100):
    path = folder / name
    Image.new("RGB", (int(inches[0] * dpi), int(inches[1] * dpi)), "white").save(
        path, dpi=(dpi, dpi)
    )
    return str(path)


@pytest.mark.parametrize(
    "journal, first_line, blind_line",
    [
        ("ase", r"\documentclass[10pt,conference]{IEEEtran}", None),
        ("kdd", r"\documentclass[sigconf]{acmart}", r"\documentclass[sigconf,anonymous]{acmart}"),
        (
            "popl",
            r"\documentclass[acmsmall,screen]{acmart}",
            r"\documentclass[acmsmall,screen,review,anonymous]{acmart}",
        ),
        ("crypto", r"\documentclass{llncs}", None),
        ("cvpr", r"\documentclass[10pt,twocolumn,letterpaper]{article}", None),
        ("aaai", r"\documentclass[10pt,letterpaper]{article}", None),
        ("ieee_vis", r"\documentclass[10pt,letterpaper]{article}", None),
        ("socg", r"\documentclass[10pt,a4paper]{article}", None),
        ("aci_sj", r"\documentclass[12pt,letterpaper]{article}", None),
    ],
)
def test_the_venue_class_and_its_review_options(tmp_path, journal, first_line, blind_line):
    assert _tex(tmp_path, journal).splitlines()[0] == first_line
    blind = _export(tmp_path / "b", journal, blind_copy(_paper()))[1]
    assert blind.splitlines()[0] == (blind_line or first_line)
    assert "Jane Kim" not in blind and "SNU" not in blind


def test_acm_front_matter_and_the_facts_only_the_authors_know(tmp_path):
    path, tex, told = _export(tmp_path, "kdd", _paper(ccs_concepts=CCS, acknowledgments="Thanks."))
    place = r"\affiliation{\institution{Dept. of Civil Eng., SNU}\city{Seoul}\country{Korea}}"
    assert place in tex and r"\institution{ETH Zurich}\country{{}}" in tex
    assert r"\title[{Wind loads}]{Wind loads: a benchmark" in tex
    assert r"\begin{CCSXML}" in tex and r"\ccsdesc[500]{Computing methodologies~M" in tex
    assert r"\keywords{wind \& rain, roofs}" in tex and "\\begin{acks}\nThanks." in tex
    facts = next(t for t in told if t.startswith("fill in"))
    assert os.path.basename(path) in facts and r"\acmConference" in facts
    assert r"\country for ETH Zurich" in facts and "CCS" not in facts
    journal_facts = next(t for t in _export(tmp_path, "popl", _paper())[2] if "fill in" in t)
    assert r"\acmVolume" in journal_facts and "ccs_concepts" in journal_facts
    assert r"\acmConference" not in journal_facts


def test_ieee_and_lncs_front_matter(tmp_path):
    ieee = _tex(tmp_path, "ase")
    assert r"Jane Kim\IEEEauthorrefmark{1}, Lee Park\IEEEauthorrefmark{2}" in ieee
    assert "\\begin{IEEEkeywords}\nwind \\& rain, roofs\n" in ieee
    lncs = _tex(tmp_path, "cav", short_title="Wind & loads")
    assert r"\titlerunning{Wind \& loads}" in lncs and r"\authorrunning{Kim and Park}" in lncs
    assert "\\email{a\\_b@x.org} \\and\nETH Zurich}" in lncs
    told = _export(tmp_path, "cav", _paper(title="A long title about wind " * 5))[2]
    assert any("short_title" in t for t in told)


def test_author_blocks_wrap_and_keep_the_affiliations_of_plain_names(tmp_path):
    many = [{"name": f"Author {i}", "affiliations": ["SNU, Korea"]} for i in range(12)]
    ieee = _tex(tmp_path, "ase", authors=many)
    names = ", ".join(f"Author {i}" for i in range(12))
    assert rf"\IEEEauthorblockN{{\parbox[t]{{\textwidth}}{{\centering {names}\strut}}}}" in ieee
    assert rf"\parbox{{0.95\textwidth}}{{\centering {names}\\" in _tex(
        tmp_path, "usenix_security", authors=many
    )
    plain = _tex(tmp_path, "acl", authors="J. Kim, L. Park", affiliations=["SNU, Seoul, Korea"])
    assert "J. Kim, L. Park" in plain and "SNU, Seoul, Korea" in plain


@pytest.mark.parametrize("journal", KIT_VENUES)
def test_a_style_kit_is_loaded_when_it_lies_next_to_the_tex(tmp_path, journal):
    venue = venue_class(load_guideline(journal))
    _path, tex, told = _export(tmp_path, journal, _paper())
    assert f"\\IfFileExists{{{venue.package}.sty}}\n  {{\\usepackage{{{venue.package}}}}}" in tex
    line = [t for t in told if f"{venue.package}.sty" in t]
    assert len(line) == 1 and venue.download in line[0]
    (tmp_path / f"{venue.package}.sty").write_text("")
    assert not any(".sty" in t for t in _export(tmp_path, journal, _paper())[2])


def test_floats_take_one_or_both_columns(tmp_path):
    figures = [
        _picture(tmp_path, "small.png", (2, 1)),
        _picture(tmp_path, "column.png", (4, 3)),
        _picture(tmp_path, "wide.png", (7, 3)),
    ]
    tables = [_table([["1", "2"]]), _table([["1.234567"] * 12], [f"Column {i}" for i in range(12)])]
    tex = _tex(tmp_path, "ase", figures=figures, tables=tables)
    widths = re.findall(r"\\begin\{(figure\*?)\}.*?width=([^,]+),", tex, re.DOTALL)
    assert widths == [("figure", "145pt"), ("figure", r"\linewidth"), ("figure*", "506pt")]
    assert re.findall(r"\\begin\{(table\*?)\}", tex) == ["table", "table*"]
    one_column = _tex(tmp_path, "popl", figures=figures, tables=tables)
    assert "figure*" not in one_column and "table*" not in one_column


def test_the_size_of_an_eps_figure_is_read(tmp_path):
    path = tmp_path / "wide.eps"
    path.write_text("%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 36 36 540 396\n%%EOF\n")
    assert figure_inches(str(path)) == (7.0, 5.0)


def test_a_table_column_holds_its_longest_word_in_llncs(tmp_path):
    rows = [["Spatial/Directional", "tap and wind angle " * 6, "4", "layout and direction " * 3]]
    tex = _tex(tmp_path, "cav", tables=[_table(rows, ["Category", "Features", "Count", "From"])])
    first = float(re.search(r"p\{([\d.]+)\\linewidth", tex).group(1))
    assert first * venue_class(load_guideline("cav")).column > 77.5


def test_headings_deeper_than_the_class_has_stay_paragraphs(tmp_path):
    deep = {"heading": "Five", "content": "x"}
    for name in ("Four", "Three", "Two", "One"):
        deep = {"heading": name, "content": "x", "subsections": [deep]}
    for journal, commands in (("ase", 0), ("cav", 0), ("kdd", 1), ("eng_structures", 1)):
        tex = _export(tmp_path, journal, {**_paper(), "sections": [deep]})[1]
        assert tex.count(r"\subparagraph{Five}") == commands and "{Five}" in tex


def test_a_long_table_is_split_on_a_two_column_page(tmp_path):
    rows = [[f"S{i}", "1.0"] for i in range(90)]
    tex = _tex(tmp_path, "kdd", tables=[_table(rows, notes=["* note"])])
    assert "longtable" not in tex and len(set(re.findall(r"\bS\d+\b", tex))) == 90
    assert tex.count(r"\caption{Data (continued).}") == 2 == tex.count(r"\addtocounter{table}{-1}")
    assert tex.count(r"\label{tab:1}") == 1 == tex.count("* note")
    assert r"\begin{longtable}" in _tex(tmp_path, "popl", tables=[_table(rows)])


OWN = "Tested to ASTM C39. See Fig. 1, Figs. 1 and 2, Table 1a, Table 1, 12 specimens, Section 2.1 and Section 2.1.1."
OTHERS = (
    "Table 1 of Kim et al. (2020), Table 1 of [1], [1, Fig. 2], Fig. 7, Table 1.2, Section 9, "
    "Section 2.1 of ACI 318, Section 2.1 of the ACI 318-19 Code, Section 2 of Eurocode 2, "
    "Section 2.1 of AASHTO LRFD, ASCE/SEI 7-22 Table 1, EN 1992-1-1 (CEN 2004), Section 2.1, "
    "Table 1 of the design standard and Section 2 of the companion paper."
)
FLOATS = {
    "figure_captions": ["Fig. 1. A.", "Fig. 2. B, as Fig. 1."],
    "tables": [_table([["1", "2"]])],
}


@pytest.mark.parametrize("journal", ["kdd", "ase", "eng_structures", "jweia"])
def test_references_to_own_floats_and_sections_are_live(tmp_path, journal):
    tex = _tex(tmp_path, journal, f"{OWN}\n\n{OTHERS}", **FLOATS)
    assert (
        r"See Fig.~\ref{fig:1}, Figs.~\ref{fig:1} and \ref{fig:2}, Table~\ref{tab:1}a, "
        r"Table~\ref{tab:1}, 12 specimens, Section~\ref{sec:2.1} and Section~\ref{sec:2.1.1}."
    ) in tex
    others = tex[tex.index("Table 1 of Kim") : tex.index("companion paper")]
    assert r"\ref" not in others and "[1, Fig. 2]" in others
    assert (
        r"\caption{B, as Fig.~\ref{fig:1}.}" in tex and r"\subsection{Models}\label{sec:2.1}" in tex
    )


def test_sections_are_linked_only_where_the_printed_number_is_the_same(tmp_path):
    assert "Section 2.1 and" in _tex(tmp_path, "asce_jse", OWN, **FLOATS)
    assert "Section 2.1 and" in _tex(tmp_path, "iedm", OWN, **FLOATS)
    assert r"Section~\ref{sec:2.1} and Section 2.1.1." in _tex(tmp_path, "cav", OWN, **FLOATS)
    typed = _paper("See Section 2 and Section 4.")
    typed["sections"][0]["heading"] = "1. Introduction"
    typed["sections"][1]["heading"] = "4. Methods"
    tex = _export(tmp_path, "eng_structures", typed)[1]
    assert "See Section 2 and Section 4." in tex


def test_roman_references_are_read_and_linked(tmp_path):
    content = "Tables I and II; Section II-A1; Table II of [1]; Section X-X cut; Table I think."
    found = own_references(content, {"table": 2}, ["2", "2.1", "2.1.1"])
    assert [(kind, number) for *_pos, kind, number in found] == [
        ("table", "1"),
        ("table", "2"),
        ("section", "2.1.1"),
        ("table", "1"),
    ]
    assert ieee_number("2.1.1") == "II-A1" and ieee_number("14") == "XIV"
    tex = _tex(tmp_path, "ase", content, tables=[_table([["1", "2"]])] * 2)
    assert r"Tables~\ref{tab:1} and \ref{tab:2}; Section~\ref{sec:2.1.1}; Table II of" in tex


@pytest.mark.parametrize(
    "text, found",
    [
        ("Section 1-1, Section 2-2, Section II-II, Sections 1-1 and 2-2 and Table 1-2", []),
        ("ACI 318-19 (Section 2.1), KS F 2405, Table 1, and KDS 41 17 00:2022, Table 1", []),
        ("Section 2.1 of the Korean Building Code, Table 1 of FEMA P-695", []),
        ("specimen SW2, Table 1", ["1"]),
        ("RC1 (Table 1), DNN 3, Table 2", ["1", "2"]),
        ("Sections 1-2", ["1", "2"]),
    ],
)
def test_cuts_specimens_and_standards_next_to_a_number(text, found):
    numbers = own_references(text, {"table": 2}, ["1", "2", "2.1"])
    assert [number for *_pos, number in numbers] == found


def test_a_roman_place_name_stays_where_sections_are_arabic(tmp_path):
    content = "Convergence at Section II is large. Section 2.1 has the models, Table I the data."
    paper = _paper(content, **FLOATS)
    tex = _export(tmp_path, "eng_structures", paper)[1]
    assert r"Section II is large. Section~\ref{sec:2.1}" in tex and r"Table~\ref{tab:1}" in tex
    codes = {i["code"] for i in check_citations(paper, "eng_structures")["issues"]}
    assert "table_numerals" in codes and "section_numerals" not in codes
    moved = reformat_paper(paper, "eng_structures", "jweia")["sections"][0]["content"]
    assert "Section II is" in moved and "Table 1 the data" in moved


def test_reformat_follows_the_numerals_of_the_venue():
    paper = _paper(f"{OWN} {OTHERS}", **FLOATS)
    paper["claims"] = [{"text": "Table 1, 12 specimens", "passage": "/sections/0/content"}]
    moved = reformat_paper(paper, "eng_structures", "ase")
    text = moved["sections"][0]["content"]
    assert "Fig. 1, Figs. 1 and 2, Table 1a, Table I, 12 specimens, Section II-A and" in text
    assert "Section II-A1." in text and "ACI 318, Section 2.1 of the ACI" in text
    assert "Table 1 of Kim" in text and "ASCE/SEI 7-22 Table 1," in text
    assert moved["claims"][0]["text"] == "Table I, 12 specimens"
    assert any("Section II-A" in w and "Table I" in w for w in moved["_warnings"])
    back = reformat_paper(moved, "ase", "kdd")["sections"][0]["content"]
    assert "Table 1a, Table 1, 12 specimens, Section 2.1 and Section 2.1.1." in back


def test_reformat_recases_headings_in_capitals():
    paper = _paper("The RC frames use OpenSees for the wind load and data-driven models.")
    paper["sections"][0]["heading"] = "INTRODUCTION"
    paper["sections"][1]["heading"] = "LOAD OF RC FRAMES IN OPENSEES"
    paper["sections"][1]["subsections"][0]["heading"] = "DATA-DRIVEN MODELS"
    paper["sections"][1]["subsections"].append({"heading": "RC", "content": "z"})
    moved = reformat_paper(paper, "eng_structures", "kdd")["sections"]
    assert [s["heading"] for s in moved] == ["Introduction", "Load of RC Frames in OpenSees"]
    assert [s["heading"] for s in moved[1]["subsections"]] == ["Data-Driven Models", "RC"]
    kept = reformat_paper(paper, "eng_structures", "ase")["sections"]
    assert kept[0]["heading"] == "INTRODUCTION"
    for heading, expected in (
        ("TEST SETUP OF PHASE III: A CASE", "Test Setup of Phase III: A Case"),
        ("ÉTUDE OF RC", "Étude of RC"),
        ("CO2 UPTAKE", "CO2 Uptake"),
    ):
        paper["sections"][0]["heading"] = heading
        moved = reformat_paper(paper, "eng_structures", "kdd")["sections"]
        assert moved[0]["heading"] == expected


def test_numerals_that_differ_from_the_headings_are_reported_with_their_place():
    paper = _paper(f"{OTHERS} We use Section 2.1 and Table 1.", **FLOATS)
    issues = {i["code"]: i for i in check_citations(paper, "ase")["issues"]}
    assert "write 'Section II-A' instead of 'Section 2.1'" in issues["section_numerals"]["message"]
    place = issues["section_numerals"]["places"]
    assert len(place) == 1 and place[0]["pointer"] == "/sections/0/content"
    assert place[0]["quote"].endswith("We use Section 2.1 and Table 1.")
    assert len(issues["table_numerals"]["places"]) == 1
    paper["sections"][0]["content"] = f"{OTHERS} We use Section II-A and Table I."
    assert not {"section_numerals", "table_numerals"} & {
        i["code"] for i in check_citations(paper, "ase")["issues"]
    }
    codes = {i["code"] for i in check_citations(paper, "kdd")["issues"]}
    assert {"section_numerals", "table_numerals"} <= codes
    assert "section_numerals" not in {
        i["code"] for i in check_citations(paper, "asce_jse")["issues"]
    }


def _length(paper, journal, **kwargs):
    checks = check_paper(paper, journal, **kwargs)["checks"]
    return next(c for c in checks if c["name"] == "page_limit")


def test_page_limit_uses_the_compiled_pages():
    compiled = {"pages": 13, "body_pages": 11, "errors": [], "approximate": False}
    check = _length(_paper(), "ase", compiled=compiled)
    assert not check["passed"] and check["severity"] == "warning" and check["value"] == 11
    assert "11 pages before the references" in check["message"] and "LaTeX" in check["message"]
    assert _length(_paper(), "hpca", compiled=compiled)["passed"]
    with_references = _length(_paper(), "icdm", compiled={**compiled, "body_pages": 9})
    assert with_references["value"] == 13 and "with the references" in with_references["message"]
    unknown = _length(_paper(), "ase", compiled={**compiled, "body_pages": 0})
    assert "estimated" in unknown["message"] and unknown["passed"]
    fallback = _length(_paper(), "cvpr", compiled={**compiled, "approximate": True})
    assert "approximate layout" in fallback["message"]


def test_page_estimate_uses_the_printed_size_of_the_floats(tmp_path):
    ase = load_guideline("ase")
    paper = _paper("word " * 5500)
    small = [_picture(tmp_path, f"s{i}.png", (3.4, 1.5)) for i in range(6)]
    large = [_picture(tmp_path, f"l{i}.png", (7, 7)) for i in range(6)]
    text, few, many = (
        estimate_venue_pages(paper, ase, len(files), 0, files) for files in ([], small, large)
    )
    assert 6 < text < 6.6 and few - text < 1 and 4 < many - text < 6
    long_table = {**paper, "tables": [_table([[str(i), "x"] for i in range(80)])]}
    assert 0.5 < estimate_venue_pages(long_table, ase, 0, 1) - text < 1
    assert not _length(_paper("word " * 8000), "ase", figures=large)["passed"]


def test_page_estimate_counts_references_only_where_the_limit_includes_them():
    paper = _paper("word " * 4000)
    cited = {**paper, "references": [f"[{i}] " + "reference " * 30 for i in range(1, 61)]}
    includes = (("icdm", True), ("infocom", True), ("ismb", True), ("iedm", True), ("ase", False))
    for journal, grows in includes:
        guideline = load_guideline(journal)
        more = estimate_venue_pages(cited, guideline, 0, 0) - estimate_venue_pages(
            paper, guideline, 0, 0
        )
        assert (more > 1) == grows, journal
    assert page_layout(load_guideline("iedm")) is None
    assert page_layout(load_guideline("aaai")).two_column


@NEEDS_TEX
@pytest.mark.parametrize(
    "journal", ["ase", "sp", "kdd", "sosp", "pldi", "siggraph", "miccai", "acl"]
)
def test_the_classes_compile_and_count_the_body(tmp_path, journal):
    figures = [_picture(tmp_path, "wide.png", (7, 5)), str(tmp_path / "missing.png")]
    paper = _paper(
        f"{OWN} {OTHERS} Hangul 한글, σ ≤ 5% & 1. $$E = mc^2 \\label{{eq:a}}$$ \\eqref{{eq:a}}\n\n"
        + "Some words of text to fill the page. " * 700,
        **{**FLOATS, "tables": [_table([[f"S{i}", "1"] for i in range(80)])]},
        notation=[{"symbol": "$C_p$", "definition": "coefficient"}],
        ccs_concepts=CCS,
        acknowledgments="Thanks.",
        ai_declaration="We used a tool.",
    )
    path, _tex_source, _told = _export(tmp_path, journal, paper, figures)
    result = compile_latex(path, str(tmp_path / "out.pdf"))
    assert result["errors"] == [] and result["pdf"] and os.path.getsize(result["pdf"]) > 1000
    assert 3 < result["body_pages"] <= result["pages"]
    assert result["approximate"] == (journal == "acl")
    assert not [f for f in os.listdir(tmp_path) if f.endswith((".aux", ".log"))]


@NEEDS_TEX
@pytest.mark.skipif(not shutil.which("pdftotext"), reason="pdftotext not installed")
def test_floats_waiting_on_the_last_acmart_page_are_printed(tmp_path):
    figures = [_picture(tmp_path, f"f{i}.png", (3.3, 2.7)) for i in range(10)]
    captions = [f"Fig. {i}. Load case {i}." for i in range(1, 11)]
    content = "Words of text here. " * 300 + "See Figs. 1, 2, 3, 4, 5, 6, 7, 8, 9 and 10."
    paper = _paper(content, figure_captions=captions, references=REFERENCES * 30)
    path, _tex_source, _told = _export(tmp_path, "kdd", paper, figures)
    pdf = compile_latex(path, str(tmp_path / "out.pdf"))["pdf"]
    text = subprocess.run(["pdftotext", pdf, "-"], capture_output=True, text=True).stdout
    assert "??" not in text and all(f"Load case {i}." in text for i in range(1, 11))


@NEEDS_TEX
def test_the_estimate_is_no_false_alarm_for_a_paper_of_text():
    with open(os.path.join(DEMOS, "demo_tpu_ml", "paper", "paper_content.json")) as f:
        paper = json.load(f)
    paper |= {"tables": [], "figure_captions": [], "figures": []}
    for journal in ("cav", "osdi"):
        guideline = load_guideline(journal)
        pages = measure_pages(paper, journal)["body_pages"]
        assert estimate_venue_pages(paper, guideline, 0, 0) <= pages + PAGE_ESTIMATE_MARGIN


@NEEDS_TEX
def test_a_style_file_from_another_folder_is_used_for_the_count(tmp_path):
    kit = tmp_path / "kit"
    kit.mkdir()
    (kit / "neurips_2026.sty").write_text(r"\typeout{KIT LOADED}\RequirePackage{natbib}")
    paper = _paper("Some words of text. " * 200)
    assert measure_pages(paper, "neurips")["approximate"]
    result = measure_pages(paper, "neurips", style_dir=str(kit))
    assert not result["approximate"] and result["errors"] == [] and result["pdf"] is None


@NEEDS_TEX
def test_compiling_cannot_run_commands_read_other_files_or_hang(tmp_path, monkeypatch):
    secret = tmp_path / "secret.txt"
    secret.write_text("TOPSECRET")
    marker = tmp_path / "marker"
    folder = tmp_path / "export"
    content = f"$\\input{{{secret}}}$ and $\\immediate\\write18{{touch {marker}}}$."
    path, _source, _told = _export(folder, "ase", _paper(content))
    result = compile_latex(path, str(folder / "out.pdf"))
    assert not marker.exists() and any("File" in e for e in result["errors"])
    monkeypatch.setattr(latex_build, "TIME_LIMIT", 2)
    path, _source, _told = _export(folder, "ase", _paper(r"$\loop\iftrue\repeat$"))
    result = compile_latex(path)
    assert result["pages"] == result["body_pages"] == 0
    assert result["errors"][-1] == "stopped after 2 seconds"


def test_every_class_block_is_valid_and_known():
    assert len(CLASS_VENUES) == 61 and len(KIT_VENUES) == 11
    for journal in available_journal_keys():
        assert validate_guideline(load_guideline(journal)) == []
    for journal in CLASS_VENUES:
        assert 400 < venue_class(load_guideline(journal)).words_per_page < 1100, journal


@pytest.mark.parametrize(
    "formatting, problem",
    [
        ({"latex": {"class": "book"}}, "latex.class must be one of"),
        ({"latex": {"class": "acmart", "options": ["10pt"]}}, "needs one of sigconf"),
        ({"latex": {"class": "llncs", "option": []}}, "latex.option is not valid"),
        ({"latex": {"class": "llncs", "options": "runningheads"}}, "latex.options is not valid"),
        ({"latex": {"class": "article", "package": "x", "download": "u"}}, "needs package and"),
        ({"latex": {"class": "llncs", "package": "x"}}, "needs formatting.latex.download"),
        ({"submission_formats": ["odt"]}, "submission_formats must list"),
        ({"submission_formats": []}, "submission_formats must list"),
    ],
)
def test_bad_class_blocks_and_formats_are_reported(formatting, problem):
    guideline = copy.deepcopy(load_guideline("isscc"))
    guideline["formatting"].update(formatting)
    assert any(problem in issue for issue in validate_guideline(guideline))


def test_accepted_file_types():
    recorded = [
        k
        for k in available_journal_keys()
        if "submission_formats" in load_guideline(k)["formatting"]
    ]
    assert len(recorded) == 27
    latex_first = [k for k in recorded if default_format(load_guideline(k)) != "docx"]
    assert latex_first == ["crypto", "eurocrypt", "neurips", "popl", "usenix_security"]
    line = format_warning(load_guideline("aci_sj"), ["latex", "docx"])
    assert "asks for Word or PDF, not LaTeX" in line and "LaTeX files cannot be opened" in line
    assert "Word not supported" in format_warning(load_guideline("popl"), ["docx"])
    assert format_warning(load_guideline("jweia"), ["docx", "latex", "pdf"]) == ""
    items = submission_checklist(_paper(), "scs")["items"]
    item = next(i for i in items if i["description"] == "Submit as Word")
    assert item["passed"] and not item["required"] and "Techno-Press" in item["note"]
    assert item["rule_source"]["url"].startswith("https://www.techno-press.com")


def _run(capsys, *argv):
    code = cli.main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_cli_exports_the_accepted_format_and_warns_about_another(tmp_path, capsys):
    source = tmp_path / "p.json"
    source.write_text(json.dumps(_paper()), encoding="utf-8")
    common = ("-p", str(source), "-o", str(tmp_path / "out"), "--json")
    _code, out, _err = _run(capsys, "export", "-j", "neurips", *common)
    assert sorted(json.loads(out)) == ["bib", "tex"]
    code, out, err = _run(capsys, "export", "-j", "scs", "--format", "latex", *common)
    assert code == 0 and "tex" in json.loads(out)
    assert len(re.findall("asks for Word, not LaTeX", err)) == 1
    _code, out, err = _run(capsys, "export", "-j", "jksmi", *common)
    assert list(json.loads(out)) == ["docx"] and "asks for" not in err
    code, _out, err = _run(capsys, "export", "-j", "scs", "--compile", *common)
    assert code == 1 and "--compile needs --format latex" in err


def test_cli_without_pdflatex_estimates_the_pages(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(latex_build, "have_pdflatex", lambda: False)
    source = tmp_path / "p.json"
    source.write_text(json.dumps(_paper()), encoding="utf-8")
    _code, out, err = _run(capsys, "check", "-p", str(source), "-j", "ase", "--compile", "--json")
    length = next(c for c in json.loads(out)["checks"] if c["name"] == "page_limit")
    assert "estimated" in length["message"] and "needs pdflatex" in err
    argv = ("export", "-p", str(source), "-j", "ase", "--format", "latex", "--compile", "--json")
    code, out, err = _run(capsys, *argv, "-o", str(tmp_path / "out"))
    assert code == 0 and "tex_pdf" not in json.loads(out) and "not installed" in err


@NEEDS_TEX
def test_cli_counts_compiled_pages(tmp_path, capsys):
    source = tmp_path / "p.json"
    source.write_text(json.dumps(_paper("Some words of text. " * 4000)), encoding="utf-8")
    paper = ("-p", str(source), "-j", "ase")
    _code, out, _err = _run(capsys, "check", *paper, "--compile", "--json")
    length = next(c for c in json.loads(out)["checks"] if c["name"] == "page_limit")
    assert "counted in the compiled LaTeX" in length["message"] and length["value"] > 10
    out_dir = ("-o", str(tmp_path / "out"))
    argv = ("export", *paper, "--format", "latex", "pdf", "--compile", "--json", *out_dir)
    outputs = json.loads(_run(capsys, *argv)[1])
    assert outputs["compiled"]["tex"]["body_pages"] == length["value"]
    assert os.path.isfile(outputs["tex_pdf"]) and outputs["tex_pdf"] != outputs["pdf"]
    argv = ("finalize", *paper, "--format", "latex", "--json", *out_dir)
    report = json.loads(_run(capsys, *argv)[1])
    length = next(c for c in report["quality"]["checks"] if c["name"] == "page_limit")
    assert "counted in the compiled LaTeX" in length["message"]
