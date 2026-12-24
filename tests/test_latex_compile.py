"""Compile the LaTeX export for every journal with a real TeX toolchain.

These tests need ``pdflatex`` and ``bibtex`` on PATH. They are skipped when TeX
is not installed, except when ``PAPERFACTORY_REQUIRE_TEX=1`` is set (the
dedicated CI job does this), in which case a missing toolchain is a failure.
"""

import json
import os
import re
import shutil
import subprocess

import matplotlib.pyplot as plt
import pytest

from utils.guidelines import available_journal_keys
from utils.latex_generator import generate_latex

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAVE_TEX = bool(shutil.which("pdflatex") and shutil.which("bibtex"))
REQUIRE_TEX = os.environ.get("PAPERFACTORY_REQUIRE_TEX") == "1"

if not HAVE_TEX and not REQUIRE_TEX:
    pytest.skip("pdflatex/bibtex not installed", allow_module_level=True)


def _run(cmd, cwd):
    return subprocess.run(
        cmd, cwd=cwd, capture_output=True, text=True, errors="replace", timeout=180
    )


def _compile(tex_path):
    workdir = os.path.dirname(tex_path)
    stem = os.path.splitext(os.path.basename(tex_path))[0]
    pdflatex = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", stem + ".tex"]
    first = _run(pdflatex, workdir)
    assert first.returncode == 0, first.stdout[-3000:]
    with open(os.path.join(workdir, stem + ".aux"), encoding="utf-8", errors="replace") as f:
        aux = f.read()
    if r"\bibdata" in aux:
        bib = _run(["bibtex", stem], workdir)
        assert bib.returncode == 0, bib.stdout[-3000:]
    for _ in range(2):
        again = _run(pdflatex, workdir)
        assert again.returncode == 0, again.stdout[-3000:]
    pdf = os.path.join(workdir, stem + ".pdf")
    assert os.path.getsize(pdf) > 1000
    with open(os.path.join(workdir, stem + ".log"), encoding="utf-8", errors="replace") as f:
        return f.read()


def _tex_errors(log):
    """TeX error lines start with "! " (informational text such as ascelike's
    "OOPS! You have not loaded biblatex ..." must not count)."""
    return re.findall(r"^! .*$", log, flags=re.MULTILINE)


@pytest.fixture(scope="module")
def figure_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("figs") / "fig_1_model_comparison.png"
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    ax.plot([0, 1, 2], [0, 1, 4], marker="o")
    ax.set_xlabel("Wind speed (m/s)")
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return str(path)


@pytest.fixture(scope="module")
def paper():
    with open(os.path.join(ROOT, "examples", "sample_paper.json"), encoding="utf-8") as f:
        p = json.load(f)
    p["sections"][0].setdefault("subsections", []).append(
        {
            "heading": "Special characters",
            "content": "Costs of 5% & $10 under 50_000 N loads; σ ≤ 0.5 μm; "
            "inline math $f_c' = 30$ MPa; Fig. 1 shows the trend [1].",
        }
    )
    p["practical_applications"] = "Engineers can use the model for preliminary design."
    p["notation"] = [{"symbol": "C_p", "definition": "pressure coefficient"}]
    return p


@pytest.mark.parametrize("journal", available_journal_keys())
def test_every_journal_compiles(tmp_path, journal, paper, figure_path):
    tex, bib = generate_latex(paper, journal, [figure_path], output_dir=str(tmp_path))
    log = _compile(tex)
    assert not _tex_errors(log), _tex_errors(log)
    if paper.get("references"):
        assert not re.search(r"Citation `[^']+' .*undefined", log), "undefined citations"


def test_korean_paper_compiles(tmp_path, figure_path):
    paper = {
        "title": "풍하중을 받는 고층 건물의 머신러닝 기반 응답 예측",
        "authors": "홍길동, 김철수",
        "abstract": "본 연구는 고층 건물의 풍응답을 예측하는 머신러닝 모델을 제안한다.",
        "keywords": "풍하중; 머신러닝; 고층 건물",
        "sections": [
            {"heading": "서론", "content": "풍하중은 고층 건물 설계에서 중요하다 [1]."},
            {"heading": "결론", "content": "제안 모델은 R2 = 0.95를 달성하였다."},
        ],
        "references": [
            "[1] J.D. Holmes, Wind Loading of Structures, third ed., CRC Press, Boca Raton, 2018."
        ],
        "figure_captions": ["Fig. 1. 풍속에 따른 응답."],
    }
    tex, _ = generate_latex(paper, "ksce_jce", [figure_path], output_dir=str(tmp_path))
    log = _compile(tex)
    assert not _tex_errors(log), _tex_errors(log)


MIXED_REFERENCES = [
    "[1] Y. Xie, J. Zhang, R. DesRoches, Damage detection using deep learning, Earthquake Eng. "
    "Struct. Dyn. 48 (14) (2019) 1736-1752. https://doi.org/10.1002/eqe.3228",
    "[2] A.K. Chopra, R.K. Goel, A modal pushover analysis procedure, Earthquake Eng. Struct. "
    "Dyn. 25 (12) (1996) 1395-1406. "
    "https://doi.org/10.1002/(SICI)1096-9845(199612)25:12<1395::AID-EQE631>3.0.CO;2-G",
    "[3] A.M. Neville, Properties of Concrete, fifth ed., Pearson, Harlow, 2011.",
    "[4] C.D. Smith, Shear in beams, in: E.F. Jones (Ed.), Handbook of Concrete, Springer, "
    "Berlin, 2010, pp. 10-20.",
    "[5] S.C. Kang, H.L. Chi, iWalk: Agent navigation, in: Proc. 28th ISARC, Seoul, Korea, 2011, "
    "pp. 586-591.",
    "[6] ASTM C1609/C1609M-19a, Standard Test Method for Flexural Performance of "
    "Fiber-Reinforced Concrete, ASTM International, West Conshohocken, PA, 2019.",
    "[7] A. Kim, Seismic fragility of RC frames, PhD Thesis, Stanford University, Stanford, CA, "
    "2015.",
    'Beskos, D. E. 1987. "Boundary element methods in dynamic analysis." Appl. Mech. Rev., '
    "40 (1), 1-23. https://doi.org/10.1115/1.3149529.",
    "Some 100% {unparseable} reference & more",
]


@pytest.mark.parametrize("journal", ["aci_sj", "jbe", "jweia", "asce_jse"])
def test_structured_bibliography_compiles_with_dois(tmp_path, journal):
    paper = {"title": "Bibliography test", "sections": [], "references": MIXED_REFERENCES}
    tex, bib = generate_latex(paper, journal, output_dir=str(tmp_path))
    with open(bib, encoding="utf-8") as f:
        source = f.read()
    assert source.count("@misc") == 2
    log = _compile(tex)
    assert not _tex_errors(log), _tex_errors(log)
    if journal == "asce_jse":
        return
    printed_list = tex if journal == "aci_sj" else os.path.splitext(tex)[0] + ".bbl"
    with open(printed_list, encoding="utf-8") as f:
        assert "10.1002/eqe.3228" in f.read()


RICH_BODY = (
    "The peak factor is\n"
    "$$g = \\sqrt{2\\ln(\\nu T)} + \\frac{0.5772}{\\sqrt{2\\ln(\\nu T)}} \\label{eq:peak}$$\n"
    "where $\\nu$ is the up-crossing rate; Eq. \\eqref{eq:peak} follows Davenport.\n\n"
    "Bracket form \\[ M_u = \\phi A_s f_y \\left(d - \\frac{a}{2}\\right) \\] and \\(f_c' = 30\\) "
    "MPa cost \\$5.\n\n$$\\begin{align} a &= b \\\\ c &= d \\end{align}$$\n\n"
    "Steps:\n1. Collect *TPU* data\n2. Train the **model** on m^{2} and CO_{2}\n\n"
    "- bullet one\n- bullet two with $\\sigma ≤ 1$\n\nTable 1 and Fig. 1 summarise the results."
)


def _rich_paper(korean=False):
    deep = {
        "heading": "Level 3",
        "subsections": [
            {
                "heading": "Level 4",
                "content": "Deep text.",
                "subsections": [{"heading": "Level 5", "content": "x"}],
            }
        ],
    }
    paper = {
        "title": "Peak *wind* pressure: $C_{p}$ prediction & more",
        "authors": [
            {
                "name": "S.M. Lee",
                "affiliations": ["Dept. of Civil Eng., Seoul National Univ., Seoul, Korea"],
                "email": "lee@snu.ac.kr",
                "orcid": "0000-0002-1825-0097",
                "corresponding": True,
            },
            {"name": "J.H. Kim", "affiliations": ["KAIST, Daejeon"]},
        ],
        "abstract": "We predict $C_{p}$ (R^{2} = 0.97).",
        "keywords": ["wind", "*C*_{p}"],
        "highlights": ["Highlight with $\\sigma$"],
        "sections": [
            {
                "heading": "Introduction",
                "content": RICH_BODY,
                "subsections": [{"heading": "Level 2", "subsections": [deep]}],
            },
            {"heading": "Conclusions", "content": "Done with $\\sum_{i=1}^{n} x_i^2$."},
        ],
        "tables": [
            {
                "caption": "Table 1. Data *summary* with $R^2$.",
                "headers": ["Model", "$R^2$", "Description"],
                "rows": [["GBR", "0.97", "A long description of the model " * 6]],
            }
        ],
        "figure_captions": ["Fig. 1. Mean $\\bar{C}_p$.", "Missing figure."],
        "references": [
            "[1] J.D. Holmes, Wind Loading of Structures, third ed., CRC Press, Boca Raton, 2018."
        ],
        "data_availability": "Data available on request.",
    }
    if korean:
        paper.update(
            {
                "title": "풍하중을 받는 저층 건물의 피크 풍압 예측",
                "title_en": "Prediction of peak wind pressure on low-rise buildings",
                "authors_en": "S.M. Lee, J.H. Kim",
                "abstract": "본 연구는 $C_{p}$를 예측한다.",
                "abstract_en": "This study predicts $C_{p}$.",
                "keywords": "풍하중; 머신러닝",
                "keywords_en": "wind load; machine learning",
            }
        )
        paper["sections"][1]["heading"] = "결론"
    return paper


@pytest.mark.parametrize("journal", available_journal_keys())
def test_rich_markup_compiles(tmp_path, journal, figure_path):
    missing = str(tmp_path / "missing.png")
    tex, _ = generate_latex(
        _rich_paper(), journal, [figure_path, missing], output_dir=str(tmp_path)
    )
    log = _compile(tex)
    assert not _tex_errors(log), _tex_errors(log)
    assert not re.search(r"Reference `[^']+' .*undefined", log), "undefined \\ref"


@pytest.mark.parametrize("journal", ["ksce_jce", "buildings_mdpi", "asce_jse"])
def test_korean_bilingual_paper_compiles(tmp_path, journal, figure_path):
    paper = _rich_paper(korean=True)
    tex, _ = generate_latex(paper, journal, [figure_path], output_dir=str(tmp_path))
    log = _compile(tex)
    assert not _tex_errors(log), _tex_errors(log)


@pytest.mark.parametrize("journal", ["cvpr", "scs"])
def test_floats_cited_out_of_order_keep_their_numbers(journal, tmp_path):
    long_rows = [[str(i), "x"] for i in range(40)]
    paper = {
        "title": "Order",
        "authors": "A. Author",
        "abstract": "See Fig. 3.",
        "sections": [
            {"heading": "Introduction", "content": "See Fig. 2 and Table 2 first."},
            {"heading": "Method", "content": "See Fig. 1 and Table 1."},
        ],
        "tables": [
            {"caption": "FirstTable", "headers": ["a", "b"], "rows": [["1", "2"]]},
            {"caption": "SecondTable", "headers": ["a", "b"], "rows": long_rows},
        ],
        "figure_captions": ["FirstPlot", "SecondPlot", "ThirdPlot"],
    }
    tex, _bib = generate_latex(paper, journal, [], output_dir=str(tmp_path))
    _compile(tex)
    with open(tex.removesuffix(".tex") + ".aux", encoding="utf-8") as f:
        aux = f.read()
    for names in (("FirstPlot", "SecondPlot", "ThirdPlot"), ("FirstTable", "SecondTable")):
        for number, name in enumerate(names, 1):
            assert re.search(rf"\\numberline \{{{number}\}}[^\n]*{name}", aux), (number, name)
