"""Convert references between citation styles.

Two entry points:

* :func:`convert_style` -- the three generic styles of earlier releases
  (``"numbered"``, ``"author_date"``, ``"apa"``), kept byte-compatible, and
  any journal key or journal renderer name (``convert_style(refs, "asce_jse")``);
* :func:`format_references` -- format a list exactly as a journal's guideline
  prescribes (renderer, journal-name abbreviation, list order, ``2020a``
  suffixes).  Re-exported from :mod:`utils.reference_styles`.

Every reference is parsed once into a structured
:class:`~utils.reference_model.Reference` (authors, title, container, volume,
issue, pages, year, DOI, publisher, ...) by the single parser in
:mod:`utils.reference_model`, which understands Elsevier (numbered, Harvard,
Vancouver), APA/KSCE, ASCE, ACI, Wiley and MDPI layouts, including author
blocks such as ``J. Tian et al.``.  A reference that cannot be parsed
confidently is passed through unchanged (only its list number is replaced),
so round-trips such as numbered -> author_date -> numbered are lossless for
well-formed input.
"""

from __future__ import annotations

import re

from utils.guidelines import UnknownJournalError
from utils.reference_model import Reference, parse_reference, reference_from_fields
from utils.reference_styles import (
    STYLES,
    StyleSpec,
    format_references,
    render,
    style_for_journal,
)
from utils.reference_utils import normalize_references

__all__ = [
    "convert_style",
    "first_author_family",
    "format_references",
    "sentence_case",
    "sentence_case_titles",
]

_STYLE_ALIASES = {
    "numbered": "numbered",
    "elsevier": "numbered",
    "vancouver": "numbered",
    "author_date": "author_date",
    "author-date": "author_date",
    "authordate": "author_date",
    "harvard": "author_date",
    "apa": "apa",
}

_LEGACY_RENDERERS = {"numbered": "numbered", "author_date": "author_date", "apa": "apa_generic"}


def convert_style(references: list, target_style: str, markup: bool | None = None) -> list:
    """Convert a list of reference strings to the target citation style.

    Parameters
    ----------
    references : list[str]
        List of reference strings in any format (a newline-separated string
        is also accepted; blank entries are dropped).
    target_style : str
        Generic styles (order of the input is kept):

        * ``"numbered"`` -- ``[1] A.B. Author, Title, Journal Vol (Issue) (Year) Pages.``
        * ``"author_date"`` -- ``Author, A.B. (Year). Title. Journal, Vol(Issue), Pages.``
        * ``"apa"`` --
          ``Author, A. B., & Author, C. (Year). Title. *Journal*, *Vol*(Issue), Pages. DOI``

        (``"author-date"``, ``"harvard"``, ``"elsevier"``, ``"vancouver"`` are
        aliases).  A journal key (``"asce_jse"``, ``"jweia"``, ...) or a
        renderer name (``"elsevier_vancouver"``, ``"mdpi"``, ...) formats the
        list in that journal's style -- see :func:`format_references`, which
        also re-sorts author-date lists.
    markup : bool, optional
        Emit ``*italic*`` markup.  By default only the generic ``"apa"`` style
        does (as in earlier releases); the Word/PDF/LaTeX generators render it.

    Returns
    -------
    list[str]
        Converted references (same length as the cleaned input).
    """
    if journal_spec(target_style) is not None:
        return format_references(references, str(target_style).strip(), markup=bool(markup))
    style = _STYLE_ALIASES[str(target_style).strip().lower()]
    if markup is None:
        markup = style == "apa"
    renderer = _LEGACY_RENDERERS[style]
    parsed = [parse_reference(ref) for ref in normalize_references(references)]
    return [render(p, renderer, i + 1, markup=markup) for i, p in enumerate(parsed)]


def journal_spec(target_style: str) -> StyleSpec | None:
    """Style of a journal key or renderer name; ``None`` for the generic styles."""
    key = str(target_style).strip()
    if key.lower() in _STYLE_ALIASES:
        return None
    if key in STYLES:
        return STYLES[key]
    try:
        return style_for_journal(key)
    except UnknownJournalError as exc:
        raise ValueError(
            f"Unknown style '{target_style}'. Choose: ['numbered', 'author_date', 'apa'] "
            "or a journal key / journal style name"
        ) from exc


def first_author_family(reference: str) -> str:
    """Return the first author's surname (for alphabetical sorting).

    For a reference that cannot be parsed the whole reference text is returned
    (so that sorting still places it somewhere sensible).
    """
    ref = parse_reference(reference)
    if ref.parsed and ref.authors:
        return ref.authors[0].family or ref.authors[0].literal or ""
    if ref.parsed and ref.number:
        return ref.number
    return ref.text


_PROPER_NAMES = frozenset(
    """
    Arnold Bayes Bayesian Bernoulli Bouc Carlo Coulomb Drucker Euler Eurocode Fourier Galerkin
    Gaussian Hankel Hermite Hilbert Hopkinson Huang Kalman Kolmogorov Kriging Lagrange Lamb
    Laplace Lyapunov Markov Mohr Monte Newton Pareto Poisson Portland Prager Python Raman
    Rayleigh Reynolds Shapley Taguchi Timoshenko Vierendeel Voronoi Weibull Wen Winkler Young
    Africa African America American Arabia Arctic Asia Asian Atlantic Australia Australian
    Beijing California Canada Canadian Chile China Chinese Christchurch Egypt Europe European
    France French German Germany Greece Greek Hong India Indian Indonesia Iran Iranian Istanbul
    Italian Italy Japan Japanese Kahramanmaraş Kobe Kong Korea Korean Maule Mediterranean
    Mexico Nepal Northridge Pacific Portugal Saudi Shanghai Spain Spanish Taiwan Tohoku Tokyo
    Turkey Türkiye Wenchuan Zealand
    """.split()
)
_ACRONYMS_WITH_VOWELS = frozenset(
    "ACI AI AISC ANN ASCE BIM ECC FEA FEM ISO UAV UHPC UK USA".split()
)
_HEADLINE_LOWER = frozenset("based between during from into over through under using with".split())
_WORD_RE = re.compile(r"[^\W\d_][\w'\u2019]*")


def sentence_case(title: str) -> str:
    """*title* in sentence case when it is in Title Case or ALL CAPS, else unchanged.

    Words with an inner capital or a digit (RC, LC3), the word after a colon, common proper
    names and the authors of a discussed paper ('... “Title” by A. Kim') keep their capitals;
    other names lose them, so the result needs a look.
    """
    words = [m.group() for m in _WORD_RE.finditer(title)]
    capitals = title.isupper() and len(words) > 2
    long_words = [w for w in words[1:] if len(w) > 3 and w.lower() not in _HEADLINE_LOWER]
    headline = len(long_words) > 2 and (
        sum(w[0].isupper() for w in long_words) > 0.8 * len(long_words)
    )
    if not (capitals or headline):
        return title

    discussed = re.search(r"[\"\u201d] by ", title, re.IGNORECASE)
    people = discussed.end() if discussed and not capitals else len(title)

    def lowered(match: re.Match) -> str:
        word, before = match.group(), title[: match.start()]
        first = re.search(r"(?:^|[:?.!\u2014\u201c]\s*|\u2013\s+)$", before)
        if match.start() >= people:
            return word
        if capitals:
            if not re.search(r"[AEIOUY]", word) or word in _ACRONYMS_WITH_VOWELS:
                return word
            if re.fullmatch(r"[IVX]+", word):
                return word
            word = word.capitalize()
        elif len(word) == 1 and word != "A" or not word[1:].islower() and len(word) > 1:
            return word
        name = re.split(r"['\u2019]", word)[0]
        return word if first or name in _PROPER_NAMES else word.lower()

    return _WORD_RE.sub(lowered, title)


def sentence_case_titles(paper_content: dict) -> tuple[dict, list[tuple[str, str]]]:
    """A paper whose references have :func:`sentence_case` titles, and the ``(old, new)`` titles."""
    references, changes = [], []
    for text in normalize_references(paper_content.get("references")):
        title = parse_reference(text).title
        new = sentence_case(title)
        if new != title and title in text:
            text = text.replace(title, new, 1)
            changes.append((title, new))
        references.append(text)
    paper = {**paper_content, "references": references}
    renamed = dict(changes)
    records = paper.get("reference_records")
    if isinstance(records, list):
        paper["reference_records"] = [
            {**r, "title": renamed[r["title"]]}
            if isinstance(r, dict) and r.get("title") in renamed
            else r
            for r in records
        ]
    return paper, changes


def _parse_ref(ref: str) -> dict:
    """Parse a reference string into the legacy field dict.

    Always returns ``raw`` and ``clean`` (the reference without its list
    number); ``_parsed`` tells whether authors and title were identified.
    Other keys, when found: ``authors``, ``authors_list``, ``et_al``,
    ``year``, ``title``, ``journal``, ``volume``, ``issue``, ``pages``,
    ``doi`` (as an https://doi.org/ URL), ``url``, ``rest`` (publisher/report
    details of non-journal items) and ``extra``.  New code should use
    :func:`utils.reference_model.parse_reference`.
    """
    return parse_reference(ref).to_fields()


def _as_reference(fields) -> Reference:
    if isinstance(fields, Reference):
        return fields
    return reference_from_fields(fields)


def _to_numbered(fields, num: int) -> str:
    return render(_as_reference(fields), "numbered", num)


def _to_author_date(fields, num: int) -> str:
    return render(_as_reference(fields), "author_date", num)


def _to_apa(fields, num: int) -> str:
    return render(_as_reference(fields), "apa_generic", num, markup=True)
