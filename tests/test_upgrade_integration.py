"""Behaviour that depends on several modules of the 1.11 upgrade working together."""

import json

import pytest

import cli
from tests._paper_fixtures import passing_paper
from utils.citation_converter import format_references
from utils.latex_generator import generate_latex
from utils.quality_checker import check_paper, raw_latex
from utils.reference_model import parse_reference, to_bibtex
from utils.template_system import generate_skeleton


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
