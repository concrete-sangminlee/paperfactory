"""Shared helpers for test fixture papers.

Real manuscripts cite every reference and refer to every figure and table in the
text; ``check_paper`` enforces that (``citations`` / ``citation_format``).  Fixture
papers built from filler text therefore get one sentence that does so, computed
from the final reference/figure/table counts so that overrides stay consistent.
"""

from __future__ import annotations

import datetime
import os
import re

SURNAMES = (
    "Adams", "Baker", "Clark", "Davis", "Evans", "Fisher", "Green", "Harris", "Irwin",
    "Jones", "King", "Lewis", "Moore", "Nelson", "Owens", "Parker", "Quinn", "Reed",
    "Scott", "Turner", "Upton", "Vance", "Walker", "Young", "Zimmer",
)  # fmt: skip

GATE_FIELDS = {
    "conflict_of_interest": "The authors declare that they have no known competing interests.",
    "ai_declaration": (
        "During the preparation of this work the authors used PaperFactory (AI-assisted "
        "writing). The authors reviewed and edited the content and take full responsibility."
    ),
    "comparisons": ["Comparison with study A.", "Comparison with study B.", "Comparison C."],
    "limitations": ["Limitation one.", "Limitation two.", "Limitation three."],
}


def surname(i: int) -> str:
    """A distinct surname for reference *i* (``SURNAMES``, then ``Adamsson`` ...)."""
    return SURNAMES[i % len(SURNAMES)] + "son" * (i // len(SURNAMES))


def journal_references(journal: str, n: int | None = None, year: int | None = None) -> list[str]:
    """*n* single-author journal-article references rendered in *journal*'s own format.

    Non-Elsevier journals require the exact entry format (``reference_format`` is a
    critical check there), so fixtures that must pass every gate use these.  *n*
    defaults to 19 or the venue's higher ``min_references``.
    """
    from utils.citation_converter import convert_style
    from utils.guidelines import load_guideline
    from utils.quality_checker import min_references

    n = n or max(19, min_references(load_guideline(journal)))
    year = year or datetime.date.today().year - 1
    base = [
        f"[{i + 1}] A.B. {surname(i)}, Wind pressure prediction study number {i + 1}, "
        f"Eng. Struct. {200 + i} ({year}) {100000 + i}. "
        f"https://doi.org/10.1016/j.engstruct.{year}.{100000 + i}"
        for i in range(n)
    ]
    return convert_style(base, journal)


def real_tables(n: int = 3) -> list[dict]:
    """*n* filled tables (a header row and one data row each)."""
    return [{"caption": f"Table {i + 1}.", "headers": ["A"], "rows": [["1"]]} for i in range(n)]


def figure_files(directory, n: int = 7) -> list[str]:
    """Create *n* small PNG figure files in *directory* and return their paths."""
    import matplotlib.pyplot as plt

    paths = []
    for i in range(n):
        path = os.path.join(str(directory), f"fig_{i + 1}.png")
        if not os.path.exists(path):
            fig, ax = plt.subplots(figsize=(1, 1))
            ax.plot([0, 1], [0, i])
            fig.savefig(path, dpi=20)
            plt.close(fig)
        paths.append(path)
    return paths


_AUTHOR_YEAR_RE = re.compile(r"^\s*([A-Z][\w'-]+),.*?\b((?:19|20)\d{2})[a-z]?\b")


def author_date_references(n: int = 19, year: int | None = None) -> list[str]:
    """*n* Elsevier-Harvard style references with distinct first authors."""
    year = year or datetime.date.today().year - 1
    return [
        f"{SURNAMES[i]}, A.B., {year}. Title {i + 1}. J. Eng. {i + 1}, 1–10. "
        f"https://doi.org/10.1000/test{i + 1}."
        for i in range(n)
    ]


def _first_text_section(sections):
    for section in sections or []:
        if isinstance(section, dict) and isinstance(section.get("content"), str):
            return section
    return None


def add_citations(paper: dict, figures: list | None = None, author_date: bool = False) -> dict:
    """Append in-text citations of every reference, figure and table to *paper*.

    Numbered "[n] ..." references are cited as "[1]-[n]"; an author-date list (every
    entry starts "Surname, ... Year", or, when *author_date*, every entry has a parsed
    first author and year) is cited as "(Surname, Year; ...)".  The
    Fig./Table sentence covers ``figures`` (if given) or ``figure_captions`` and
    ``tables``.  Returns the same dict for chaining.
    """
    section = _first_text_section(paper.get("sections"))
    if section is None:
        return paper
    sentences = []
    refs = paper.get("references")
    n_refs = len(refs) if isinstance(refs, list) else 0
    author_year = [
        isinstance(r, str) and _AUTHOR_YEAR_RE.match(r) for r in (refs if n_refs else [])
    ]
    if author_date and n_refs:
        from utils.reference_model import parse_reference

        parsed = [parse_reference(r) for r in refs]
        author_year = [bool(p.authors and p.year) and (p.authors[0].family, p.year) for p in parsed]
    if author_year and all(author_year):
        cites = ["{}, {}".format(*(m if isinstance(m, tuple) else m.groups())) for m in author_year]
        groups = " ".join(f"({'; '.join(cites[i : i + 10])})" for i in range(0, len(cites), 10))
        sentences.append(f"Previous work {groups} motivates this study.")
    elif n_refs == 1:
        sentences.append("Previous work [1] motivates this study.")
    elif n_refs > 1:
        sentences.append(f"Previous work [1]-[{n_refs}] motivates this study.")
    n_figs = len(figures) if figures else len(paper.get("figure_captions") or [])
    n_tabs = len(paper.get("tables") or [])
    parts = []
    if n_figs:
        parts.append("Fig. 1" if n_figs == 1 else f"Figs. 1-{n_figs}")
    if n_tabs:
        parts.append("Table 1" if n_tabs == 1 else f"Tables 1-{n_tabs}")
    if parts:
        sentences.append(f"{' and '.join(parts)} summarize the results.")
    if sentences:
        section["content"] = section["content"] + " " + " ".join(sentences)
    return paper


def ga_required(journal: str) -> bool:
    from utils.guidelines import load_guideline

    return bool(load_guideline(journal)["manuscript_structure"].get("graphical_abstract_required"))


def graphical_abstract_file(journal: str) -> str:
    """A blank PNG at the journal's minimum graphical-abstract size, written once."""
    import tempfile

    from PIL import Image

    from utils.graphical_abstract import minimum_size

    width, height = minimum_size(journal) or (1328, 531)
    path = os.path.join(tempfile.gettempdir(), f"paperfactory_ga_{width}x{height}.png")
    if not os.path.exists(path):
        Image.new("RGB", (width, height), "white").save(path)
    return path


def n_figures(journal: str) -> int:
    """How many figures :func:`passing_paper` lists for *journal*: seven or the venue minimum."""
    from utils.guidelines import load_guideline
    from utils.quality_checker import min_figures

    return max(7, min_figures(load_guideline(journal)))


def venue_figures(figs: list[str], journal: str) -> list[str]:
    """``n_figures(journal)`` figure files in the folder of the shared *figs* fixture."""
    return figure_files(os.path.dirname(figs[0]), n_figures(journal))


def passing_paper(journal="eng_structures", cite=True, **overrides):
    """A paper that passes every critical gate of *journal* (all 138 bundled venues).

    Pass ``venue_figures(figs, journal)`` (``n_figures(journal)`` files) to
    ``check_paper``; the paper lists that many captions and stretches its body to
    the venue's ``min_body_words``.
    """
    from utils.citation_check import _expected_system
    from utils.guidelines import load_guideline
    from utils.quality_checker import min_body_words

    guideline = load_guideline(journal)
    extra_words = max(0, min_body_words(guideline) - 6000)
    n_figs = n_figures(journal)
    base = {
        **GATE_FIELDS,
        "title": "Machine Learning Prediction of Wind Pressure on Low-Rise Roofs",
        "authors": "S.M. Lee, J.H. Kim",
        "abstract": "Results show that the model achieved R2 = 0.95. " + " ".join(["word"] * 130),
        "keywords": "wind pressure; machine learning; low-rise building; roof",
        "highlights": ["Highlight number one", "Highlight number two", "Highlight number three"],
        "sections": [
            {
                "heading": "INTRODUCTION",
                "content": "However, a research gap remains. This study proposes a novel model. "
                + " ".join(["intro"] * 1500),
            },
            {
                "heading": "METHODOLOGY",
                "content": "The machine learning models were evaluated with 10-fold "
                "cross-validation and random seed 42. " + " ".join(["method"] * 1500),
            },
            {
                "heading": "RESULTS",
                "content": "Table 1 and Fig. 1 compare the RMSE; the proposed model outperforms "
                "the baseline. " + " ".join(["result"] * 1800),
            },
            {"heading": "DISCUSSION", "content": " ".join(["discussion"] * (700 + extra_words))},
            {"heading": "CONCLUSIONS", "content": " ".join(["text"] * 600)},
        ],
        "tables": real_tables(3),
        "references": journal_references(journal),
        "figure_captions": [f"Fig. {i}. Caption {i}." for i in range(1, n_figs + 1)],
        "data_availability": "Data will be made available on request.",
    }
    ms = guideline["manuscript_structure"]
    for heading in ms.get("mandatory_sections", []) + ms.get("mandatory_statements", []):
        base["sections"].append({"heading": heading, "content": "Stated for this venue."})
    if journal == "isscc":
        base["abstract"] = "Results show that the model achieved R2 = 0.95."
        for section in base["sections"]:
            words = section["content"].split()
            section["content"] = " ".join(words[: max(20, len(words) * 1400 // 6000)])
    if journal == "aci_sj":
        base["title"] = "Shear Strength of Reinforced Concrete Beams"
        base["sections"].insert(
            1, {"heading": "RESEARCH SIGNIFICANCE", "content": " ".join(["sig"] * 80)}
        )
    if journal == "jkssc":
        base["abstract"] = "Results show that the model achieved R2 = 0.95. " + " ".join(
            ["word"] * 80
        )
        base["keywords"] += "; surrogate model"
    if journal in ("scs", "sem", "was", "cac", "eas", "sss"):
        base["keywords"] += "; surrogate model"
    if ga_required(journal):
        base["graphical_abstract"] = graphical_abstract_file(journal)
    if journal == "eesd":
        base["novelty_statement"] = "- A new damage model.\n- A new dataset."
    if guideline["submission_notes"].get("ai_text_prohibited"):
        base["text_authorship"] = "human"
    base.update(overrides)

    author_date = _expected_system(guideline) == "author_date"
    return add_citations(base, author_date=author_date) if cite else base
