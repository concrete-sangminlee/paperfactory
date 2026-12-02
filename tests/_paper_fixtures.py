"""Shared helpers for test fixture papers.

Real manuscripts cite every reference and refer to every figure and table in the
text; ``check_paper`` enforces that (``citations`` / ``citation_format``).  Fixture
papers built from filler text therefore get one sentence that does so, computed
from the final reference/figure/table counts so that overrides stay consistent.
"""

from __future__ import annotations


def _first_text_section(sections):
    for section in sections or []:
        if isinstance(section, dict) and isinstance(section.get("content"), str):
            return section
    return None


def add_citations(paper: dict, figures: list | None = None) -> dict:
    """Append in-text citations of every reference, figure and table to *paper*.

    Numbered "[n] ..." references are cited as "[1]-[n]"; the Fig./Table sentence
    covers ``figures`` (if given) or ``figure_captions`` and ``tables``.  Returns the
    same dict for chaining.
    """
    section = _first_text_section(paper.get("sections"))
    if section is None:
        return paper
    sentences = []
    refs = paper.get("references")
    n_refs = len(refs) if isinstance(refs, list) else 0
    if n_refs == 1:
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
