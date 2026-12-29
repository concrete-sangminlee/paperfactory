"""Regression tests: long and wide tables, title page, reference list, characters, URLs, citations."""

import os
import re
import shutil
import subprocess
import warnings

import pytest

from utils.latex_generator import generate_latex

NEEDS_TEX = pytest.mark.skipif(
    not all(shutil.which(tool) for tool in ("pdflatex", "bibtex", "pdftotext")),
    reason="TeX toolchain not installed",
)
NUMBERED = [
    "[1] S. Kim, J. Lee, Wind load of roofs, Eng. Struct. 1 (2020) 1-2. "
    "https://doi.org/10.1016/j.engstruct.2020.110555",
    "[2] A. Park, Cracks in beams, Eng. Struct. 2 (2021) 1-2.",
    "[3] C. Choi, D. Han, E. Yoo, Fire & steel, J. Eng. 3 (2022) 5-9 (in Korean).",
]
AUTHOR_DATE = [
    "Kim, S., Lee, J., 2020. Wind load of roofs. Eng. Struct. 1, 1-2.",
    "Park, A., 2021a. Cracks in beams. Eng. Struct. 2, 1-2.",
    "Park, A., 2021b. Cracks in slabs. Eng. Struct. 2, 3-4.",
]
LONG = [[f"S{i}", "1.0"] for i in range(80)]
WIDE_HEADERS = [f"Column {i}" for i in range(14)]
WIDE = [[f"{i}.{j:02}3456" for i in range(14)] for j in range(5)]


def _paper(content="Text.", **extra):
    return {
        "title": "T",
        "authors": "A. Author",
        "abstract": "a",
        "sections": [{"heading": "I", "content": content}],
        **extra,
    }


def _tex(tmp_path, journal, content="Text.", **extra):
    path, _ = generate_latex(_paper(content, **extra), journal, [], output_dir=str(tmp_path))
    with open(path, encoding="utf-8") as f:
        return path, f.read()


def _table(rows, headers=("ID", "V")):
    return {"caption": "Table 1. Data", "headers": list(headers), "rows": rows}


def _compile(path):
    folder, stem = os.path.split(os.path.splitext(path)[0])

    def run(*command):
        return subprocess.run(
            command, cwd=folder, capture_output=True, text=True, errors="replace", timeout=180
        ).stdout

    latex = ("pdflatex", "-interaction=nonstopmode", stem + ".tex")
    run(*latex)
    run("bibtex", stem)
    run(*latex)
    run(*latex)
    log = run(*latex)
    overfull = [float(w) for w in re.findall(r"Overfull \\hbox \(([\d.]+)pt", log)]
    assert not re.findall(r"^! .*", log, re.M)
    assert max(overfull, default=0) < 5
    return run("pdftotext", "-layout", stem + ".pdf", "-")


@pytest.mark.parametrize("journal", ["eng_structures", "aaai", "asce_jse"])
def test_table_longer_than_a_page_repeats_its_header_over_pages(tmp_path, journal):
    _, tex = _tex(tmp_path, journal, tables=[_table(LONG)])
    assert r"\begin{longtable}" in tex and tex.count(r"ID & V \\") == 2
    _, short = _tex(tmp_path, journal, tables=[_table(LONG[:5])])
    assert r"\begin{tabular}" in short and r"\begin{longtable}" not in short


def test_few_rows_with_long_cells_also_count_as_a_long_table(tmp_path):
    rows = [["x", "A long description of the model. " * 12] for _ in range(12)]
    assert r"\begin{longtable}" in _tex(tmp_path, "jweia", tables=[_table(rows)])[1]


@pytest.mark.parametrize("scale,command", [(1, r"\resizebox{\linewidth}"), (10, r"\fontsize{")])
def test_wide_table_is_scaled_instead_of_overprinted(tmp_path, scale, command):
    _, tex = _tex(tmp_path, "jweia", tables=[_table(WIDE * scale, WIDE_HEADERS)])
    assert command in tex


@pytest.mark.parametrize("journal", ["aaai", "asce_jse"])
def test_each_affiliation_is_listed_once(tmp_path, journal):
    authors = [
        {"name": f"A. Author{i}", "affiliations": ["KAIST", "SNU"][: 1 + i % 2]} for i in range(12)
    ]
    authors[0].update(corresponding=True, email="a_b@k.kr", orcid="0000-0002-1825-0097")
    _, tex = _tex(tmp_path, journal, authors=authors)
    assert tex.count("KAIST") == tex.count("SNU") == 1 and r"\thanks" not in tex
    assert r"\author{\parbox{0.95\textwidth}{" in tex
    assert r"A. Author0\textsuperscript{a,*}, A. Author1\textsuperscript{a,b}" in tex
    assert r"* Corresponding author. E-mail address: a\_b@k.kr (A. Author0)." in tex


def test_article_reference_list_is_printed_as_written(tmp_path):
    _, tex = _tex(tmp_path, "kdd", references=NUMBERED)
    assert r"\bibliography{" not in tex
    assert r"\bibitem{choi2022fire} C. Choi, D. Han, E. Yoo, Fire \& steel" in tex
    assert "5-9 (in Korean)." in tex
    _, aci = _tex(tmp_path / "aci", "aci_sj", references=NUMBERED)
    assert r"\renewcommand{\bibnumfmt}[1]{#1.}" in aci
    _, korean = _tex(tmp_path / "kr", "ksce_kr", references=AUTHOR_DATE)
    assert r"\bibitem[{Kim and Lee(2020)}]{kim2020wind} Kim, S., Lee, J., 2020. Wind" in korean


def test_alpha_labels_match_the_citations(tmp_path):
    references = ["[KL20] S. Kim and J. Lee. Wind load. Eng. Struct., 1:1-2, 2020."]
    _, tex = _tex(tmp_path, "focs", "Shown [KL20], not [Zed99].", references=references)
    assert re.search(r"\\bibitem\[\{KL20\}\]\{(\w+)\} S\. Kim", tex)
    assert re.search(r"Shown \\cite\{\w+\}, not \[Zed99\]", tex) and "natbib" not in tex


@pytest.mark.parametrize(
    "journal,references,content,expected",
    [
        (
            "eng_structures",
            NUMBERED,
            "See [2-3], [1].",
            r"\cite{park2021cracks,choi2022fire}, \cite",
        ),
        (
            "eng_structures",
            NUMBERED,
            "See [9] in the range [1, 2].",
            "See [9] in the range [1, 2].",
        ),
        (
            "eng_structures",
            NUMBERED,
            "Weights [1, 2, 1], size [3, 1] and work [1, 2, 3].",
            r"Weights [1, 2, 1], size [3, 1] and work \cite{kim2020wind,park2021cracks,choi2022fire}.",
        ),
        ("kdd", NUMBERED, "See [1].", r"See \cite{kim2020wind}."),
        ("jweia", AUTHOR_DATE, "So (see Kim and Lee, 2020).", r"So \citep[see][]{kim2020wind}."),
        ("jweia", AUTHOR_DATE, "So (Kim & Lee, 2020).", r"So (Kim \& Lee, 2020)."),
        ("jweia", AUTHOR_DATE, "So (Park, 2021a; Park, 2021b).", "So (Park, 2021a; Park, 2021b)."),
        ("jweia", AUTHOR_DATE, "Kim and Lee (2020) say.", "Kim and Lee (2020) say."),
        ("asce_jse", AUTHOR_DATE, "So (Kim and Lee 2020).", r"So \cite{kim2020wind}."),
        ("asce_jse", AUTHOR_DATE, "So (Park 2021a).", "So (Park 2021a)."),
    ],
)
def test_citations_become_commands_only_when_the_text_stays_the_same(
    tmp_path, journal, references, content, expected
):
    assert expected in _tex(tmp_path, journal, content, references=references)[1]


def test_numbered_list_order_is_kept_when_cited_out_of_order(tmp_path):
    _, tex = _tex(tmp_path, "eng_structures", "First [3], then [1].", references=NUMBERED)
    order = r"\nocite{kim2020wind,park2021cracks,choi2022fire}"
    assert tex.index(order) < tex.index(r"\cite{choi2022fire}")


@pytest.mark.parametrize(
    "text,expected",
    [
        ("x̄", r"{\={x}}"),
        ("σ̂", r"\ensuremath{\hat{\ensuremath{\sigma}}}"),
        ("$x̄$", r"$\bar{x}$"),
        ("Việt", r"Vi{\d{\^{e}}}t"),
        ("e\u0301", "é"),
        ("5 ㎡", r"5 m\textsuperscript{2}"),
        ("a ≲ b", r"a \ensuremath{\lesssim} b"),
        ("thin\u2009space", r"thin\,space"),
    ],
)
def test_characters_unknown_to_inputenc_become_commands(tmp_path, text, expected):
    assert expected in _tex(tmp_path, "eng_structures", text)[1]


def test_unsupported_characters_are_listed_in_one_warning(tmp_path):
    with pytest.warns(UserWarning, match=r"Ж \(U\+0416\), 漢 \(U\+6F22\)") as caught:
        _tex(tmp_path, "eng_structures", "Ж 漢 Ж")
    assert len(caught) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _tex(tmp_path, "ksce_kr", "한글 漢字 ※ é")


@pytest.mark.parametrize(
    "text,expected",
    [
        ("(https://a.org/x_y).", r"(\url{https://a.org/x_y})."),
        ("https://a.org/x_(y), so", r"\url{https://a.org/x_(y)}, so"),
        ("https://a.org/a%20b#c", r"\url{https://a.org/a\%20b\#c}"),
        ("examples/demo_seismic/generate_paper.py", r"examples/\allowbreak{}demo\_\allowbreak{}s"),
    ],
)
def test_urls_are_breakable(tmp_path, text, expected):
    _, tex = _tex(tmp_path, "eng_structures", text)
    assert expected in tex and tex.index("{xurl}") < tex.index("{hyperref}")


@NEEDS_TEX
@pytest.mark.parametrize("journal", ["eng_structures", "kdd", "asce_jse", "ksce_kr"])
def test_compiled_document_shows_everything(tmp_path, journal):
    numbered = journal in ("eng_structures", "kdd")
    sep = " " if journal == "asce_jse" else ", "
    cited = "Late [3], then [1-3]." if numbered else f"Late (Kim and Lee{sep}2020)."
    path, _ = _tex(
        tmp_path,
        journal,
        cited
        + "\n\nx̄, σ̂, ŷ in ℝ, 5 ㎡, a ≲ b, ∅, ⅓, Nguyễn Việt, ■ ▲ ○, thin\u2009space ⌈x⌉ ℓ xₐ ✓ "
        "$x \\in \\mathbb{R}$.\n\nCode: https://github.com/some-organisation/a_very_long_name/"
        "tree/main/examples/wind_pressure_prediction/data%20files#readme here.",
        authors=[{"name": f"A. Author{i}", "affiliations": ["KAIST"]} for i in range(12)],
        notation=[{"symbol": "x", "definition": "coefficient"}] * 60,
        tables=[
            _table(LONG),
            {**_table(WIDE, WIDE_HEADERS), "caption": "Table 2. Wide, https://a.org/x_y%20z"},
            {**_table(WIDE * 10, WIDE_HEADERS), "caption": "Table 3. Long and wide"},
        ],
        references=NUMBERED if numbered else AUTHOR_DATE,
    )
    text = _compile(path)
    assert len(set(re.findall(r"\bS\d+\b", text))) == 80
    assert text.count("coefficient") == 60
    assert len(re.findall(r"\b13\.\d\d3456\b", text)) == 55
    captions = re.findall(r"table (\d)[.:]? +(data|wide|long)", text.lower())
    assert list(dict.fromkeys(captions)) == [("1", "data"), ("2", "wide"), ("3", "long")]
    assert ("Late [3], then [1–3]." if numbered else cited) in text
