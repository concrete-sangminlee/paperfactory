"""Behaviour that depends on several modules of the 1.11 upgrade working together."""

import json

import pytest

import cli
from tests._paper_fixtures import passing_paper
from utils.blind_copy import blind_copy
from utils.body_text import cited_floats
from utils.citation_check import extract_table_references
from utils.citation_converter import format_references
from utils.claim_evidence import _number_contradicts
from utils.latex_generator import generate_latex
from utils.manuscript_model import strip_caption_label
from utils.math_render import ROW_SPACING_RE
from utils.quality_checker import check_paper, find_placeholders, is_placeholder, raw_latex
from utils.reference_model import parse_reference, to_bibtex
from utils.submission_utils import reformat_paper
from utils.template_system import generate_skeleton
from utils.word_generator import _bare_heading


def _paper(content):
    return {
        "title": "T",
        "authors": "A",
        "abstract": "a",
        "sections": [{"heading": "Introduction", "content": content}],
    }


@pytest.mark.parametrize("n_rows", [2, 80])
def test_table_notes_follow_short_and_long_latex_tables(tmp_path, n_rows):
    paper = _paper("See Table 1.")
    paper["tables"] = [
        {
            "caption": "Table 1. Ranges.",
            "headers": ["Range", "Value"],
            "rows": [["[0.25, 1.5]", "1"]] * n_rows,
            "notes": "Closed intervals.",
        }
    ]
    tex_path, _ = generate_latex(paper, "eng_structures", [], output_dir=str(tmp_path))
    with open(tex_path, encoding="utf-8") as f:
        tex = f.read()
    end = r"\end{longtable}" if n_rows > 25 else r"\end{tabular}"
    assert tex.index(end) < tex.index("Closed intervals.")
    assert "\n[0.25" not in tex


def test_misnumbered_figure_files_are_critical(tmp_path):
    from PIL import Image

    paths = []
    for n in (1, 10, 2, 3, 4, 5, 6, 7, 8, 9):
        path = tmp_path / f"fig_{n}.png"
        Image.new("RGB", (40, 40), (n * 20, 0, 0)).save(path)
        paths.append(str(path))
    paper = _paper("x")
    assert "figure_order" in check_paper(paper, "jweia", figures=paths)["critical_failures"]
    ordered = sorted(paths, key=lambda p: int(p.rsplit("_", 1)[1][:-4]))
    names = [c["name"] for c in check_paper(paper, "jweia", figures=ordered)["checks"]]
    assert "figure_order" not in names


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (r"See \eqref{eq:no}.", [r"\eqref{eq:no}"]),
        (r"\begin{itemize} a \end{itemize}", [r"\begin{itemize}", r"\end{itemize}"]),
        (r"$$a=b \label{eq:a}$$ Then \eqref{eq:a} and $\textbf{x}$.", []),
        (r"\begin{equation}a=b\label{eq:a}\end{equation} Then \ref{eq:a}.", []),
    ],
)
def test_raw_latex_in_the_body_is_reported(text, expected):
    assert raw_latex(_paper(text)) == expected


def test_korean_article_with_a_doi_keeps_its_type_and_language():
    ref = parse_reference(
        'Kim, S., and Lee, J. (2020). "Title of paper." Journal of the Korean Society of '
        "Civil Engineers, KSCE, Vol. 40, No. 2, pp. 11-20, https://doi.org/10.1/x (in Korean)."
    )
    assert (ref.type, ref.volume, ref.pages) == ("article", "40", "11-20")
    assert "note = {(in Korean)}" in to_bibtex(ref)


def test_year_letters_only_where_the_text_cites_years():
    refs = [
        "[1] S. Kim, Title one, Eng. Struct. 12 (2020) 1–9.",
        "[2] S. Kim, Title two, Eng. Struct. 13 (2020) 1–9.",
    ]
    assert not any("2020a" in r for r in format_references(refs, "cvpr"))
    assert any("2020a" in r for r in format_references(refs, "jweia"))


@pytest.mark.parametrize(("venue", "heading"), [("acl", "Limitations"), ("conext", "Ethics")])
def test_skeleton_holds_the_mandatory_sections(venue, heading):
    headings = [s["heading"] for s in generate_skeleton("ml_comparison", "x", venue)["sections"]]
    assert any(heading.lower() in h.lower() for h in headings)


def test_verify_refs_strict_accepts_references_confirmed_by_hand(tmp_path, monkeypatch, capsys):
    standard = "[1] CEN, Eurocode 2: Design of concrete structures, EN 1992-1-1, Brussels, 2004."
    result = {
        "index": 1,
        "reference": standard,
        "status": "no_doi",
        "issues": [],
        "suggestion": None,
    }
    report = {"results": [result], "counts": {"no_doi": 1}, "ok": False, "online": True}
    monkeypatch.setattr("utils.reference_verifier.verify_references", lambda *a, **k: report)
    path = tmp_path / "paper.json"
    paper = {**_paper("x"), "references": [standard]}
    path.write_text(json.dumps(paper), encoding="utf-8")
    assert cli.main(["verify-refs", "-p", str(path), "--strict"]) == 1
    paper["manually_verified_references"] = [standard]
    path.write_text(json.dumps(paper), encoding="utf-8")
    assert cli.main(["verify-refs", "-p", str(path), "--strict"]) == 0
    assert "Confirmed by hand" in capsys.readouterr().out


def test_blank_revision_response_is_a_clean_error(tmp_path, capsys):
    paper, comments, record = (tmp_path / n for n in ("p.json", "c.json", "r.json"))
    paper.write_text(json.dumps(passing_paper("jweia")), encoding="utf-8")
    comments.write_text(json.dumps([{"reviewer": "R1", "comment": "Why?"}]), encoding="utf-8")
    base = ["revision", "init", "-p", str(paper), "-c", str(comments), "--record", str(record)]
    assert cli.main(base) == 0
    args = ["revision", "address", "--record", str(record), "--id", "1"]
    assert cli.main([*args, "--response", " ", "--changes", "x"]) == 1
    assert "Traceback" not in capsys.readouterr().err


@pytest.mark.parametrize(
    "text",
    [
        "The peak load is TBD.",
        "최대 하중은 TBD이다.",
        "시험체 XXX개를 제작하였다",
        "The ratios were XXX, XXX and XXX.",
        "TODO: add the results",
        'the beam 5" deep [CITE] and 3" wide',
        "Vol. XXX, pp. 1-10",
        "We study TODO comments. TODO: add the count.",
        "The model was trained on 10,000 tokens [CITE].",
        "TODO FIXME: rewrite this",
        "The beam depth (TBD) will be fixed.",
    ],
)
def test_unfinished_text_is_a_placeholder(text):
    assert is_placeholder(text)


@pytest.mark.parametrize(
    "text",
    [
        "We collect debt marked with TODO, FIXME, HACK, and XXX.",
        "We extract TODO/FIXME comments from 50 projects.",
        "We study TODO comments. A TODO is stale when the task is done.",
        "TODO 주석을 분석하였다.",
        "The tie-beam depth (TBD, mm) was varied.",
        "관통볼트 직경(through bolt diameter, TBD)",
        "The Token [CITE] is prepended.",
        "We add the special tokens [CITE] and [REF] to the vocabulary.",
        "The prompt is ``Answer: [Your answer here]''.",
        "[CITE] 토큰으로 치환하였다",
        "ISPRS Archives, Volume XXX-B5.",
    ],
)
def test_legitimate_uses_are_not_placeholders(text):
    assert not is_placeholder(text)


def test_an_acronym_defined_once_holds_for_the_whole_paper():
    paper = _paper("The through-bolt diameter (TBD) was varied.")
    paper["sections"].append({"heading": "Results", "content": "A larger TBD failed first."})
    assert not find_placeholders(paper)
    paper["sections"][0]["content"] = "The diameter was varied."
    assert find_placeholders(paper) == ["sections[1].content"]


@pytest.mark.parametrize(
    ("value", "text", "contradicts"),
    [
        (93.1, "정확도는 90%를 초과하였다.", False),
        (0.93, "정확도는 90%를 초과한다", False),
        (3.2, "오차는 5%를 넘지 않았다.", False),
        (93, "정확도가 90%를 상회하였다", False),
        (85, "정확도가 90%를 초과하였다", True),
        (6.2, "오차는 5%를 넘지 않았다.", True),
        (6.2, "오차가 5%를 초과하지 않았다", True),
        (6.2, "오차는 5%보다 크지 않았다", True),
        (95, "정확도는 90%를 상회하지 못했다", True),
        (85, "정확도는 90%를 하회하지 않았다", True),
        (2.5, "The ductility increased by more than 200%.", False),
        (3.2, "연성이 300% 이상 증가하였다", False),
        (27e9, "The elastic modulus was 27 GPa.", False),
        (28e9, "The elastic modulus was 27 GPa.", True),
    ],
)
def test_korean_bounds_and_giga_units_in_claims(value, text, contradicts):
    assert _number_contradicts(value, text) is contradicts


@pytest.mark.parametrize("target", ["sem", "jweia"])
@pytest.mark.parametrize("bracket", ["[see, e.g., 2]", "[see Refs. 2, 3]"])
def test_combined_lead_ins_are_counted_for_a_manual_check(target, bracket):
    paper = _paper(f"First [2]. Walls crack {bracket}. Later [1].")
    paper["references"] = [
        "[1] Kim S. Title one. Eng Struct 2020;12:1–9.",
        "[2] Lee J. Title two. Eng Struct 2021;13:1–9.",
    ]
    warnings = " ".join(reformat_paper(paper, "eng_structures", target)["_warnings"])
    assert "could not be matched" in warnings


def test_adjacent_superscripts_keep_their_punctuation():
    refs = [
        f"[{n}] {name} S. Title {n}. Eng Struct 202{n};12:1–9."
        for n, name in enumerate(("Kim", "Lee", "Park"), 1)
    ]
    paper = {**_paper("First [3]. Later [1], [2], [3]."), "references": refs}
    own = reformat_paper(paper, "eng_structures", "struct_health_monit")
    back = reformat_paper(own, "struct_health_monit", "asce_jse")
    text = back["sections"][0]["content"]
    assert text.count("), (") == 2 and text.endswith(").") and ",." not in text


def test_conference_entries_without_publisher_have_no_stray_period():
    vaswani = "Vaswani, A., Shazeer, N.: Attention is all you need. In: NeurIPS (2017)"
    he = "He, K., Sun, J.: Deep residual learning. In: CVPR, pp. 770-778 (2016)"
    assert "In: NeurIPS (2017)" in format_references([vaswani], "eccv")[0]
    assert "in: CVPR, pp. 770–778." in format_references([he], "jweia")[0]


@pytest.mark.parametrize("tail", ["2011;2:27:1–27:27.", "2011;2(3):27:1–27:27."])
def test_acm_article_pages_survive_vancouver(tail):
    ref = parse_reference(f"[1] Smith J, Lee B. LIBSVM library. ACM Trans Graph {tail}")
    assert (ref.type, ref.volume) == ("article", "2")
    assert ref.pages.startswith("27:1")


def test_quantities_in_headings_stay_whole():
    for text, position in (("2.5 mm plates", (2, 1)), ("3.5 GPa Panels", (3, 1))):
        assert _bare_heading(text, position) == text
    assert _bare_heading("2.1 Materials", (2, 1)) == "Materials"
    assert _bare_heading("2.1 W-Shape Columns", (2, 1)) == "W-Shape Columns"
    assert _bare_heading("2.1 t-test", (2, 1)) == "t-test"


@pytest.mark.parametrize("text", ["2 Methods", "II. Methods", "3 Methods"])
def test_section_numbers_may_lag_behind_an_unnumbered_heading(text):
    assert _bare_heading(text, (3,)) == "Methods"
    assert _bare_heading("28 day strength", (3,)) == "28 day strength"


@pytest.mark.parametrize(
    "authors",
    [
        ["Hong, Gildong", "Doe, Jane"],
        "Hong, Gildong; Doe, Jane",
        "Gildong Hong^{1}, Jane Doe^{2,*}",
        "Gildong Hong a,*, Jane Doe b",
        "Dr. Gildong Hong, Prof. Jane Doe",
    ],
)
def test_blinding_reports_every_spelling_of_the_authors(authors):
    paper = {**_paper("Gildong Hong built the rig. J. Doe ran it."), "authors": authors}
    with pytest.warns(UserWarning) as caught:
        blind_copy(paper)
    messages = " ".join(str(w.message) for w in caught)
    assert "Gildong Hong" in messages and "J. Doe" in messages


@pytest.mark.parametrize(
    "heading", ["Research funding", "Vitae", "저자 정보", "감사의 글 및 연구비"]
)
def test_blinding_removes_more_identity_sections(heading):
    paper = _paper("x")
    paper["sections"].append({"heading": heading, "content": "Grant 1"})
    with pytest.warns(UserWarning):
        blind = blind_copy(paper)
    assert [s["heading"] for s in blind["sections"]] == ["Introduction"]


def test_decimal_figure_names_keep_their_numeric_order():
    names = ["Re_0.25.png", "Re_0.5.png"]
    assert cli._figure_list(names, warn_missing=False) == names
    chapter = ["fig_3.1.png", "fig_3.10.png", "fig_3.2.png"]
    ordered = [chapter[0], chapter[2], chapter[1]]
    assert cli._figure_list(chapter, warn_missing=False) == ordered


def test_length_commands_in_row_spacing_are_removed():
    source = r"a &= b \\[0.5\baselineskip] c &= d"
    assert "baselineskip" not in ROW_SPACING_RE.sub(r"\\\\", source)
    assert not ROW_SPACING_RE.search(r"\sigma &= 180 \\ [\sigma] &= 215")


def test_a_comma_after_a_unit_stays_after_the_citation():
    refs = [
        "[1] Kim S. Title 1. Eng Struct 2021;12:1–9.",
        "[2] Lee J. Title 2. Eng Struct 2022;13:1–9.",
    ]
    text = "It was 5 kN/m^{2},^{1} and strain 10^{-3},^{2} was low."
    paper = {**_paper(text), "references": refs}
    new = reformat_paper(paper, "struct_health_monit", "asce_jse")["sections"][0]["content"]
    assert "m^{2} (Kim 2021), and strain 10^{-3} (Lee 2022), was low" in new


@pytest.mark.parametrize(
    ("value", "text", "contradicts"),
    [
        (3.2, "The error was 4.1%, below the 5% limit.", True),
        (3.2, "오차는 4.1%로 5% 이하였다", True),
        (45.3, "The load was 47.3 kN, exceeding 40 kN.", True),
        (3.2, "The damping ratio was 2% and the error stayed below 5%.", False),
        (92.5, "Accuracy exceeds 90% and recall reaches 95%.", False),
        (92.5, "정확도는 90% 이상이고 재현율은 95%이다.", False),
        (93, "The accuracy exceeds 90% with 95% confidence.", False),
    ],
)
def test_a_bound_hides_only_other_quantities(value, text, contradicts):
    assert _number_contradicts(value, text) is contradicts


@pytest.mark.parametrize(
    "text",
    [
        "Kim, S., and Lee, J., Shear strength of beams, ACI Structural Journal, 110(3), "
        "257-269, 2013.",
        "Ersoy, U., Özcebe, G., Reinforced Concrete, METU Press, Ankara, 2005.",
        "Smith, J., de Borst, R., Computational Methods, Wiley, New York, 2005.",
        "Lin, T. Y., Design of Prestressed Concrete Structures, unknown house, New York, 1981.",
    ],
)
def test_unquoted_entries_that_are_not_clearly_books_stay_as_written(text):
    assert format_references([text], "ksce_jce") == [text]


def test_publisher_suffix_and_thesis_note():
    book = "Park, R., and Paulay, T., Reinforced Concrete Structures, John Wiley & Sons, Inc., "
    ref = parse_reference(book + "New York, 1975, 769 pp.")
    assert (ref.publisher, ref.place) == ("John Wiley & Sons Inc", "New York")
    thesis = "Smith, J., Shear of Slabs, PhD thesis, University of Toronto, Toronto, Canada, 2001."
    assert "“Shear of Slabs,” PhD thesis, University" in format_references([thesis], "aci_sj")[0]


def test_table_numbers_of_other_papers_and_roman_labels():
    assert cited_floats("Tables I, II, and III; Table 5 of [1]; Table V in Kim et al.") == [
        ("table", 1),
        ("table", 2),
        ("table", 3),
    ]
    assert cited_floats("Figures 1, 2, and 3") == [("figure", n) for n in (1, 2, 3)]
    assert extract_table_references("Table V in [1] and Tables 1 through 3") == [1, 2, 3]
    assert strip_caption_label("TABLE I—I-beam sections", "table") == "I-beam sections"
    assert strip_caption_label("Table I – X-ray results", "table") == "X-ray results"
