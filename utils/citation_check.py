"""In-text citation and figure/table cross-reference consistency checks.

Nothing else in the toolkit compares what the manuscript *cites* with what it
*lists*: a dangling "Kim et al. (2021)", a reference that is never cited, a
numbered list that does not follow the order of first citation, or a "Fig. 9"
in a paper with six figures would all reach export unnoticed.  This module
closes that gap.

Public API
----------
* :func:`body_text` -- the citable text of a ``paper_content`` dict (sections
  and subsections at any depth, table captions and cells, figure captions and
  the data-availability statement; never the abstract, title or highlights).
* :func:`extract_numeric_citations` -- ``[1]``, ``[1,2]``, ``[2-5]``,
  ``[2–5]``, ``[3]–[6]``, ``[1, 4-6]`` ... expanded to reference numbers.
* :func:`extract_author_date_citations` -- narrative ("Smith et al. (2020)",
  "Smith and Lee (2021)", "김철수 등(2020)") and parenthetical ("(Smith, 2020;
  Kim and Park, 2021a)", "(FEMA, 2020)", "(ASCE 7-22, 2022)") citations.
* :func:`match_author_date` -- the references an author-date citation points to.
* :func:`extract_figure_references` / :func:`extract_table_references` --
  "Fig. 3", "Figs. 2–4", "Figure 5(a)", "Tables 1 and 4", "그림 3", "표 2" ...
* :func:`check_citations` -- the full consistency report used by the quality
  gates (see :data:`ISSUE_CODES` for the issue codes it emits).

Heuristics and limits
---------------------
Everything here is regex-based and works on plain text.  Superscript
citations (ACI) cannot be told apart from exponents (``m²``) and are not
detected; when a journal expects them and no other citation is found the
report says so instead of flagging every reference as uncited.  Author-date
detection needs a capitalised surname (or a Korean name written in Hangul)
directly before the year; place-name parentheticals such as "(Northridge,
1994)" are indistinguishable from citations and are reported as missing
references when no reference matches.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

from utils.citation_converter import first_author_family
from utils.guidelines import load_guideline
from utils.reference_utils import extract_year, normalize_references, strip_numbering

__all__ = [
    "ISSUE_CODES",
    "body_text",
    "check_citations",
    "extract_author_date_citations",
    "extract_figure_references",
    "extract_numeric_citations",
    "extract_table_references",
    "match_author_date",
]

#: Every issue code :func:`check_citations` can emit, with its severity.
#: ``uncited_reference`` is critical; ``citations_not_detected`` replaces it
#: (as a warning) for superscript-citation journals when no citation is found.
ISSUE_CODES = {
    "cited_missing": "critical",
    "uncited_reference": "critical",
    "figure_missing": "critical",
    "table_missing": "critical",
    "reference_out_of_order": "warning",
    "figure_uncited": "warning",
    "table_uncited": "warning",
    "figure_out_of_order": "warning",
    "table_out_of_order": "warning",
    "ambiguous_citation": "warning",
    "system_mismatch": "warning",
    "mixed_systems": "warning",
    "citations_not_detected": "warning",
}

#: Largest citation / float number considered (bigger numbers are not citations).
MAX_NUMBER = 999
#: Longest numeric range expanded (``[1-500]`` is not a citation range).
MAX_RANGE = 100
#: How many items an issue message lists before summarising the rest.
_MESSAGE_ITEMS = 15

# ── Shared character classes ─────────────────────────────────────────────────

_DASH = "\\-\u2010\u2011\u2012\u2013\u2014\u2212"  # hyphen, en/em dash, minus
_HANGUL = "\uac00-\ud7a3"
# Upper-case Latin letters, including Latin-1 and Latin Extended-A/B capitals.
_UPPER = "A-Z" + "".join(c for c in map(chr, range(0xC0, 0x250)) if c.isupper())

# LaTeX math ($...$, $$...$$, \(...\), \[...\]) -- same rules as equation_utils
# (Pandoc-style "$" delimiters, so "costs $5 and $10" is not math).
_MATH_RE = re.compile(
    r"(?<!\\)\$\$(?:[^$\\]|\\.)+?\$\$"
    r"|(?<!\\)\\\[.+?\\\]"
    r"|(?<![\\$])\$(?![\s$])(?:[^$\\]|\\.)*?(?:[^$\s\\]|\\.)\$(?![$\d])"
    r"|(?<!\\)\\\(.+?\\\)",
    re.DOTALL,
)

# ── Numeric citations ────────────────────────────────────────────────────────

_NUM_ITEM = rf"\d+(?:\s*[{_DASH}]\s*\d+)?"
_NUM_BODY_RE = re.compile(rf"\s*{_NUM_ITEM}(?:\s*[,;]\s*{_NUM_ITEM})*\s*")
_NUM_CITE_RE = re.compile(
    rf"\[\s*(?P<a>\d+)\s*\]\s*[{_DASH}]\s*\[\s*(?P<b>\d+)\s*\]"  # [3]–[6]
    r"|\[(?P<body>[^\[\]\n]{1,120})\]"
)
_NUM_PART_RE = re.compile(rf"(\d+)(?:\s*[{_DASH}]\s*(\d+))?")
# Brackets after "=", "∈", "range", "interval" ... are intervals, not citations.
_INTERVAL_BEFORE_RE = re.compile(
    r"(?:[=\u2208\u2264\u2265<>]|\\in|\b(?:range|ranges|interval|intervals|domain|bounds?)"
    r"(?:\s+of)?)\s*$",
    re.IGNORECASE,
)
# "x[1]", "a_i[2]": an index on a one-letter identifier, not a citation.
_INDEX_BEFORE_RE = re.compile(r"(?:(?<![^\W\d_])[^\W\d_]|_)$")
# What follows a reference-list label: initials ("F. Bre"), "Surname, I.",
# Vancouver "Boore DM,", an upper-case corporate author or a Korean name.
_REF_LABEL_AFTER_RE = re.compile(
    rf"\s+(?:[{_UPPER}]\.|[{_UPPER}][^\W\d_'\u2019\-]*(?:['\u2019\-][^\W\d_]+)*,\s*[{_UPPER}]\."
    rf"|[{_UPPER}][^\W\d_]+\s+[A-Z]{{1,3}}[,.]|[A-Z]{{2,}}[,.]|[{_HANGUL}]{{2,4}}\s*,)"
)

# ── Author-date citations ────────────────────────────────────────────────────

_PARTICLE_WORDS = frozenset(
    "van von der den de del della di da du la le dos das ter ten bin ibn al el ben abu".split()
)
_PARTICLE = "(?i:" + "|".join(sorted(sorted(_PARTICLE_WORDS), key=len, reverse=True)) + ")"
# A surname: capitalised, letters only, internal apostrophes/hyphens allowed
# ("O'Brien", "Al-Kodmany", "d'Alembert"), but a possessive "'s" is not part of it.
_SURNAME = (
    rf"(?:(?:[dDlL]['\u2019]|[aAeE]l[\-\u2010])?[{_UPPER}][^\W\d_]*"
    rf"(?:['\u2019](?!s\b)[^\W\d_]+|[\-\u2010][^\W\d_]+)*)"
)
_PERSON = rf"(?:(?:{_PARTICLE}\s+){{0,3}}{_SURNAME})"
_KOREAN_NAME = rf"[{_HANGUL}]{{2,4}}?"
_AUTHOR = rf"(?:{_PERSON}|{_KOREAN_NAME})"
_AND = r"(?:\s*,?\s+(?:and|&)\s+|\s*&\s*|\s*(?:\uc640|\uacfc)\s+|\s+\ubc0f\s+)"  # 와 과 및
_COMMA = r"(?:\s*[,\uff0c]\s*)"
_ETAL = (
    r"(?:\s*,?\s+et\.?\s*al\.?|\s+and\s+(?:co-?workers|colleagues)"
    r"|\s*(?:\ub4f1|\uc678)(?:\s*\d+\s*\uc778)?)"  # 등, 외 (n인)
)
_NAMES = rf"(?:{_AUTHOR}(?:(?:{_AND}|{_COMMA}){_AUTHOR}){{0,6}}{_ETAL}?)"
# Corporate author: an acronym optionally followed by words or a designation
# ("FEMA", "ASCE 7-22", "ASCE/SEI 7-22", "ACI Committee 318", "FEMA P-58").
_CORPORATE = (
    rf"(?:[{_UPPER}]{{2,}}[a-z]*(?:[\s/]+(?:[{_UPPER}][\w&]*|[A-Z]{{0,3}}-?\d[\w.\-\u2013]*))"
    r"{0,4})"
)
# A year with an optional disambiguation letter; "1990s" is a decade, not "1990" + "s".
_YEAR = r"(?:1[89]\d{2}|20\d{2})(?:[a-rt-z](?![a-z]))?"
_YEARS = rf"{_YEAR}(?:\s*,\s*(?:{_YEAR}|[a-z](?![\w.])))*"
_LOCATOR = r"(?i:p|pp|ch|chap|sec|eq|eqs|fig|figs|tab|table|para)\.?\s*[\w\-\u2013.]+"
_LEADIN = r"(?:(?:[a-z][a-z.]*)\s*,?\s+){0,4}?"

_YEAR_RE = re.compile(rf"({_YEAR})")
_YEAR_TOKEN_RE = re.compile(_YEAR)
_NARRATIVE_PAREN_RE = re.compile(rf"\(\s*(?P<years>{_YEARS})(?:\s*,\s*{_LOCATOR})?\s*\)")
_NAME_TAIL_RE = re.compile(
    rf"(?<![\w'\u2019\-])(?P<author>{_AUTHOR})(?P<etal>{_ETAL})?(?:['\u2019]s)?\s*$"
)
_NAME_EXTEND_RE = re.compile(
    rf"(?<![\w'\u2019\-])(?P<author>{_AUTHOR})(?:(?P<and>{_AND})|(?P<comma>{_COMMA}))$"
)
_PAREN_RE = re.compile(r"\(([^()]{4,400})\)")
# A capitalised word directly before a surname: the first half of a compound
# surname without particle ("Mohajeri Nav", "German Paal").
_COMPOUND_HEAD_RE = re.compile(rf"(?<![\w'\u2019\-])(?P<head>{_SURNAME}) $")
_PAREN_ITEM_RE = re.compile(
    rf"\s*{_LEADIN}(?P<names>(?P<persons>{_NAMES})|(?P<corp>{_CORPORATE}))"
    rf"(?:\s*,\s*|\s+)(?P<years>{_YEARS})(?:\s*,\s*{_LOCATOR})?\s*[.,]?\s*"
)
_YEARS_ONLY_RE = re.compile(rf"\s*(?P<years>{_YEARS})(?:\s*,\s*{_LOCATOR})?\s*")
_ETAL_TAIL_RE = re.compile(rf"(?P<core>.*?)(?P<etal>{_ETAL})?\s*$", re.DOTALL)
_SPLIT_AUTHORS_RE = re.compile(rf"{_AND}|{_COMMA}")
_AND_RE = re.compile(_AND)
_POSSESSIVE_RE = re.compile(r"['\u2019]s\s*$")
_THE_BEFORE_RE = re.compile(r"\b[Tt]he\s+$")
# "the Northridge (1994) earthquake", "Kobe (1995) event", "ASCE (2022) standard".
_NOT_CITATION_AFTER_RE = re.compile(
    r"\s*(?:earthquakes?|events?|tsunamis?|hurricanes?|typhoons?|storms?|floods?|wildfires?"
    r"|editions?|versions?|revisions?|standards?|codes?|provisions?|specifications?"
    r"|guidelines?|database|census|survey)\b",
    re.IGNORECASE,
)

# Capitalised label words that are never surnames ("Figure (2020)", "(March 2011)").
_LABEL_WORDS = frozenset(
    """
    analysis annex appendix approach april august autumn case cases census chapter class code
    data database dataset december earthquake edition eq eqs equation equations example
    examples fall february fig figs figure figures framework group guideline guidelines
    january july june level march may method methods mode model note notes november october
    part phase program project ref reference references refs remark report results section
    sections september series specimen spring stage standard step studies study summer survey
    table tables test type version volume winter work year years zone
    """.split()
)
# Sentence words that are capitalised only at the start of a sentence.  They are
# rejected as surnames unless clearly part of an author list ("An and Jung",
# "So et al."), so "However, Smith (2020)" yields only "Smith".
_FUNCTION_WORDS = frozenset(
    """
    a about above according accordingly additionally after afterwards also alternatively
    although among an and another any as at based before between beyond both but by cf
    conversely consequently during each earlier especially et even except finally first for
    from further furthermore hence here however if importantly in indeed instead
    interestingly into it its later likewise meanwhile moreover most much nevertheless no
    nonetheless not notably now of on only or other our overall previously recently second see
    similarly since so specifically subsequently such than that the their then there therefore
    these they third this those though thus to under unlike until using we when where whereas
    which while who with yet
    """.split()
)
# First syllables of common Korean family names (a Hangul word is only taken as
# a name when it starts with one of these).
_KOREAN_SURNAMES = frozenset(
    "김이박최정강조윤장임한오서신권황안송류유전홍고문양손배백허남심노하곽성차주우구민진"
    "지엄채원천방공현함변염여추도소석선설마길연위표명기반라왕금옥육인맹제모탁국어은편용"
    "예경봉사부가복태목형피두감음빈동온호범좌팽승간상갈시견당"
)
_KOREAN_STOPWORDS = frozenset(
    "연구 기준 결과 방법 모델 분석 실험 설계 기존 최근 해석 평가 이론 보고서 지진 태풍 개정 "
    "시방서 기준서 지침 규준 조사 자료 통계 현행 발표 이후 이전 당시 정부 국토부 고려 사례 "
    "기술 구조 성능 강도 하중 시험 사용 적용 제안 검토 비교 이상 이하 도입 개발 수행".split()
)

# ── Figure / table cross-references ──────────────────────────────────────────

_FLOAT_DASH = _DASH + "~\u223c"  # Korean authors often write "그림 2~4"
_SUBFIG = (
    r"(?:\s?\([a-z](?:\s*[,\-\u2013\u2014]\s*[a-z])*\)"
    r"(?:\s*[\-\u2013\u2014]\s*\([a-z]\))?"
    r"|[a-z](?:\s*[\-\u2013\u2014]\s*[a-z])?(?![a-z]))"
)
_FLOAT_NUM = rf"\d{{1,3}}(?!\d|\.\d){_SUBFIG}?"
_FLOAT_SEP = (
    rf"(?:\s*,\s*(?:and\s+)?|\s+and\s+|\s*&\s*|\s+to\s+|\s*[{_FLOAT_DASH}]\s*"
    r"|\s*(?:\ubc0f|\uc640|\uacfc)\s*)"  # 및 와 과
)
_FLOAT_REF_RE = re.compile(
    r"(?:(?P<fig>\b(?:Figures?|Figs?)\b\.?)|(?P<tab>\bTables?\b\.?)"
    rf"|(?P<kfig>(?<![{_HANGUL}])\uadf8\ub9bc)|(?P<ktab>(?<![{_HANGUL}])\ud45c))"  # 그림, 표
    rf"\s*(?P<nums>{_FLOAT_NUM}(?:{_FLOAT_SEP}{_FLOAT_NUM})*)",
    re.IGNORECASE,
)
_FLOAT_TOKEN_RE = re.compile(rf"(?P<num>\d{{1,3}}){_SUBFIG}?|(?P<sep>{_FLOAT_SEP})", re.IGNORECASE)
_RANGE_SEP_RE = re.compile(rf"^\s*(?:to|[{_FLOAT_DASH}])\s*$", re.IGNORECASE)
# The label a caption starts with ("Fig. 3.", "Table 2:", "그림 1", "<표 2>").
_CAPTION_LABEL_RE = re.compile(
    rf"^\s*[<\[]?\s*(?:Figures?|Figs?\.?|Tables?|\uadf8\ub9bc|\ud45c)\s*\d{{1,3}}[a-z]?"
    rf"\s*[>\]]?\s*[.:|{_DASH}]?\s*",
    re.IGNORECASE,
)

# ── References and guidelines ────────────────────────────────────────────────

_LABEL_RE = re.compile(r"^\s*(?:\[\s*(\d{1,3})\s*\]|\(\s*(\d{1,3})\s*\)|(\d{1,3})\s*[.)](?!\d))")
_NUMBERED_HINT_RE = re.compile(
    r"numbered|\[\s*1\s*\]|vancouver|superscript|citation numbers?|cited as \[|use numbers",
    re.IGNORECASE,
)
_AUTHOR_DATE_HINT_RE = re.compile(
    r"author[\s\-]*date|harvard|\bapa\b|author\s*\(\s*year\s*\)|name[\s\-]*(?:and[\s\-]*)?year"
    r"|\(\s*author,?\s+year\s*\)",
    re.IGNORECASE,
)
_SUPERSCRIPT_HINT_RE = re.compile(r"superscript", re.IGNORECASE)
_NON_LETTER_RE = re.compile(r"[^\W\d_]+")


# ── paper_content accessors (local, to avoid importing quality_checker) ──────


def _text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return "\n\n".join(_text(v) for v in value if v is not None)
    if isinstance(value, dict):
        return "\n".join(_text(v) for v in value.values() if v is not None)
    return str(value)


def _items(value) -> list:
    if value is None:
        return []
    if isinstance(value, str):
        return [line.strip() for line in value.splitlines() if line.strip()]
    if isinstance(value, dict):
        return [value]
    if isinstance(value, (list, tuple, set)):
        return [v for v in value if v is not None and not (isinstance(v, str) and not v.strip())]
    return [value]


def _sections(value) -> list[dict]:
    out = []
    for item in _items(value):
        if isinstance(item, dict):
            out.append(item)
        elif isinstance(item, str):
            out.append({"content": item})
    return out


def _strip_caption_label(caption: str) -> str:
    return _CAPTION_LABEL_RE.sub("", caption, count=1)


def body_text(paper_content) -> str:
    """Return all citable body text of *paper_content* as one string.

    Included, in this order: the ``content`` of every section and subsection
    (any nesting depth; a list of paragraphs is joined), table captions,
    headers and cells, figure captions and the ``data_availability``
    statement (which often cites a dataset).  A caption's own leading label
    ("Fig. 3.", "Table 2:", "그림 1") is removed so that a caption never
    "cites" its own float.  The abstract, title, keywords and highlights are
    excluded -- abstracts must not cite -- as is the reference list itself.
    """
    pc = paper_content if isinstance(paper_content, dict) else {}
    parts: list[str] = []

    def walk(section: dict) -> None:
        content = _text(section.get("content"))
        if content.strip():
            parts.append(content)
        for sub in _sections(section.get("subsections")):
            walk(sub)

    for section in _sections(pc.get("sections")):
        walk(section)

    for table in _items(pc.get("tables")):
        if not isinstance(table, dict):
            parts.append(_text(table))
            continue
        caption = _strip_caption_label(_text(table.get("caption")))
        cells = [_text(h) for h in _items(table.get("headers"))]
        for row in _items(table.get("rows")):
            if isinstance(row, dict):
                row = list(row.values())
            if isinstance(row, (list, tuple)):
                cells.extend(_text(c) for c in row)
            else:
                cells.append(_text(row))
        # One line per table, caption first ("" keeps a leading cell off the line start).
        parts.append(" | ".join([caption] + cells))

    for caption in _items(pc.get("figure_captions")):
        if isinstance(caption, dict):
            caption = caption.get("caption") or caption.get("text") or ""
        parts.append(_strip_caption_label(_text(caption)))

    data_availability = _text(pc.get("data_availability"))
    if data_availability.strip():
        parts.append(data_availability)

    return "\n\n".join(p for p in parts if p.strip())


def _mask_math(text: str) -> str:
    """Blank out LaTeX math (same length, so positions are preserved)."""
    return _MATH_RE.sub(lambda m: " " * len(m.group()), text or "")


# ── Numeric citations ────────────────────────────────────────────────────────


def _expand_numeric(body: str) -> list[int] | None:
    """Numbers of a bracket body such as ``1, 4-6`` (``None``: not a citation)."""
    if not _NUM_BODY_RE.fullmatch(body):
        return None
    numbers: list[int] = []
    for part in _NUM_PART_RE.finditer(body):
        start = int(part.group(1))
        end = int(part.group(2)) if part.group(2) else start
        if start < 1 or end < start or end > MAX_NUMBER or end - start > MAX_RANGE:
            return None
        numbers.extend(range(start, end + 1))
    return numbers


def _numeric_spans(text: str) -> list[tuple[int, int]]:
    """``(position, number)`` for every numeric citation in *text*."""
    text = _mask_math(text)
    out: list[tuple[int, int]] = []
    for m in _NUM_CITE_RE.finditer(text):
        before = text[: m.start()]
        if _INTERVAL_BEFORE_RE.search(before[-40:]) or _INDEX_BEFORE_RE.search(before[-2:]):
            continue
        if m.group("body") is None:
            numbers = _expand_numeric(f"{m.group('a')}-{m.group('b')}")
        else:
            body = m.group("body")
            numbers = _expand_numeric(body)
            # "[12] F. Bre, ..." at the start of a line is a reference-list label.
            line_start = before.rfind("\n") + 1
            if (
                numbers
                and len(numbers) == 1
                and not before[line_start:].strip()
                and _REF_LABEL_AFTER_RE.match(text, m.end())
            ):
                continue
        if numbers:
            out.extend((m.start(), n) for n in numbers)
    return out


def extract_numeric_citations(text: str) -> list[int]:
    """Return the reference numbers cited with square brackets in *text*.

    Numbers are returned in order of appearance, one entry per occurrence
    (duplicates kept), with ranges expanded: ``[1]``, ``[1,2]``, ``[1, 3]``,
    ``[2-5]``, ``[2–5]`` (en dash), ``[3]–[6]`` and ``[1, 4-6]`` are all
    recognised.  Not citations: brackets inside LaTeX math, intervals
    (``[0, 1]``, ``[0.8, 1.2]``, ``x ∈ [1, 10]``, "range [1, 5]"), indices on
    one-letter identifiers (``x[1]``), years and other numbers above
    :data:`MAX_NUMBER` (``[2020]``), and a single ``[n]`` label at the start
    of a line (a reference-list entry).
    """
    return [n for _pos, n in _numeric_spans(text)]


# ── Author-date citations ────────────────────────────────────────────────────


def _fold(text: str) -> str:
    """Accent- and case-insensitive form of *text*."""
    decomposed = unicodedata.normalize("NFKD", text or "")
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()


def _name_key(name: str) -> str:
    return "".join(c for c in _fold(name) if c.isalnum())


def _strip_particles(name: str) -> str:
    words = (name or "").split()
    while len(words) > 1 and words[0].lower() in _PARTICLE_WORDS:
        words.pop(0)
    return " ".join(words)


def _is_hangul(text: str) -> bool:
    return any("\uac00" <= c <= "\ud7a3" for c in text)


def _valid_author(author: str, linked: bool = False) -> bool:
    """Is *author* (one name from a name group) plausibly a surname?

    *linked* means the name is clearly part of an author list (followed by
    "et al." or joined to another name with "and"), which admits surnames that
    are also sentence words ("An and Jung", "So et al.").
    """
    author = author.strip()
    if _is_hangul(author):
        return (
            2 <= len(author) <= 4
            and author[0] in _KOREAN_SURNAMES
            and author not in _KOREAN_STOPWORDS
        )
    core = _strip_particles(author).split()[-1] if author.split() else ""
    letters = "".join(_NON_LETTER_RE.findall(core))
    lowered = core.lower()
    if len(letters) < 2 or lowered in _LABEL_WORDS:
        return False
    if lowered in _FUNCTION_WORDS and not linked:
        return False
    return core[0].isupper() or core[:2].lower() in ("d'", "l'", "d\u2019", "l\u2019")


def _split_years(years: str) -> list[str]:
    """``"2019, 2020a, b"`` -> ``["2019", "2020a", "2020b"]``."""
    out: list[str] = []
    base = None
    for token in re.split(r"\s*,\s*", years.strip()):
        if _YEAR_TOKEN_RE.fullmatch(token):
            base = token[:4]
            out.append(token)
        elif base and re.fullmatch(r"[a-z]", token):
            out.append(base + token)
    return out


def _split_names(names: str) -> tuple[list[str], bool]:
    """``"Smith and Lee"`` -> ``(["Smith", "Lee"], False)``; et al. -> ``True``."""
    m = _ETAL_TAIL_RE.fullmatch(names.strip())
    core = m.group("core") if m else names
    et_al = bool(m and m.group("etal"))
    authors = [a.strip() for a in _SPLIT_AUTHORS_RE.split(core) if a and a.strip()]
    return authors, et_al


def _citation(surname, year, raw, names, authors, et_al) -> dict:
    coauthor = authors[1] if len(authors) > 1 and not et_al else None
    return {
        "surname": surname,
        "year": year,
        "raw": raw.strip(),
        "names": names.strip(),
        "coauthor": coauthor,
    }


def _narrative_group(before: str, compound: bool = False):
    """Parse the name group that ends *before* (text preceding ``(2020)``).

    Returns ``(start, names_text, authors, et_al)`` or ``None``.  With
    *compound*, a capitalised word directly before the last surname is taken
    as part of it ("Mohajeri Nav et al.", "Weng and German Paal"); ``None``
    when there is no such word.
    """
    tail = _NAME_TAIL_RE.search(before)
    if not tail:
        return None
    author, et_al, start = tail.group("author"), bool(tail.group("etal")), tail.start()
    rest = before[:start]
    if compound:
        head = _COMPOUND_HEAD_RE.search(rest)
        if not head or head.group("head").lower() in _FUNCTION_WORDS | _LABEL_WORDS:
            return None
        author = f"{head.group('head')} {author}"
        start = head.start()
        rest = before[:start]
    ext = None if et_al else _NAME_EXTEND_RE.search(rest)
    linked = et_al or bool(
        ext and ext.group("and") is not None and _valid_author(ext.group("author"), True)
    )
    if not _valid_author(author, linked):
        return None
    authors = [author]
    seen_and = False
    while ext and len(authors) < 7:
        is_and = ext.group("and") is not None
        # "Moreover, Smith (2020)": a comma only joins authors in an
        # "A, B and C" list, and only one "and" is allowed.
        if (is_and and seen_and) or (not is_and and not seen_and):
            break
        if not _valid_author(ext.group("author"), linked=is_and):
            break
        seen_and = seen_and or is_and
        authors.insert(0, ext.group("author"))
        start = ext.start()
        rest = rest[:start]
        ext = _NAME_EXTEND_RE.search(rest)
    names = _POSSESSIVE_RE.sub("", before[start:]).strip()
    return start, names, authors, et_al


def _author_date_spans(text: str) -> list[tuple[int, dict]]:
    """``(position, citation)`` for every author-date citation in *text*."""
    text = _mask_math(text)
    found: list[tuple[int, dict]] = []

    # Narrative: "Smith et al. (2020)", "Smith and Lee (2021a, b)", "김철수 등(2020)".
    for m in _NARRATIVE_PAREN_RE.finditer(text):
        line_start = text.rfind("\n", 0, m.start()) + 1
        window = max(line_start, m.start() - 200)
        before = text[window : m.start()]
        group = _narrative_group(before)
        if group is None:
            continue
        start, names, authors, et_al = group
        if _THE_BEFORE_RE.search(before[:start]) or _NOT_CITATION_AFTER_RE.match(text, m.end()):
            continue
        raw = text[window + start : m.end()]
        alt = _narrative_group(before, compound=True)
        for year in _split_years(m.group("years")):
            cit = _citation(authors[0], year, raw, names, authors, et_al)
            if alt is not None:
                # Tried only when the plain reading matches no reference.
                a_start, a_names, a_authors, a_et_al = alt
                a_raw = text[window + a_start : m.end()]
                cit["alternative"] = _citation(
                    a_authors[0], year, a_raw, a_names, a_authors, a_et_al
                )
            found.append((window + start, cit))

    # Parenthetical: "(Smith, 2020; Kim and Park, 2021a)", "(FEMA, 2020)".
    for m in _PAREN_RE.finditer(text):
        offset = m.start(1)
        previous = None  # (surname, names, authors, et_al) of the last named item
        for item_match in re.finditer(r"[^;]+", m.group(1)):
            item = item_match.group()
            position = offset + item_match.start()
            im = _PAREN_ITEM_RE.fullmatch(item)
            if im:
                names = im.group("names")
                if im.group("corp") is not None:
                    surname = re.split(r"[\s/]+", names.strip())[0]
                    authors, et_al = [surname], False
                    if surname.lower() in _LABEL_WORDS | _FUNCTION_WORDS:
                        previous = None
                        continue
                else:
                    authors, et_al = _split_names(names)
                    linked = et_al or bool(_AND_RE.search(names))
                    if not authors or not all(_valid_author(a, linked) for a in authors):
                        previous = None
                        continue
                    surname = authors[0]
                previous = (surname, names, authors, et_al)
                years = im.group("years")
            else:
                ym = _YEARS_ONLY_RE.fullmatch(item)
                if not (ym and previous):
                    previous = None
                    continue
                years = ym.group("years")
            surname, names, authors, et_al = previous
            for year in _split_years(years):
                found.append((position, _citation(surname, year, item, names, authors, et_al)))

    found.sort(key=lambda pair: pair[0])
    return found


def extract_author_date_citations(text: str) -> list[dict]:
    """Return the author-date citations in *text*, in order of appearance.

    Each citation is a dict with ``surname`` (first author as written,
    particles included, e.g. ``"van der Berg"``; the acronym for a corporate
    author), ``year`` (a string, possibly with a disambiguation letter:
    ``"2021a"``), ``raw`` (the matched text), ``names`` (the whole name group,
    e.g. ``"Smith et al."``) and ``coauthor`` (second author of a two/three
    author citation, used to disambiguate, else ``None``).  A citation with
    several years ("Smith (2019, 2020)", "(Smith, 2020a, b)") yields one
    entry per year.

    Recognised: "Smith (2020)", "Smith et al. (2020)", "Smith and Lee
    (2021)", "Smith & Lee (2021)", "Smith's (2020)", "(Smith, 2020)",
    "(Smith 2020)", "(Smith et al., 2020; Kim and Park, 2021a)", "(e.g.,
    Smith 2020, p. 5)", particles and punctuation in surnames ("van der Berg",
    "Al-Kodmany", "O'Brien", "Müller"), Korean names ("김철수 등(2020)",
    "(김철수, 이영희, 2021)") and corporate authors ("(FEMA, 2020)", "(ASCE
    7-22, 2022)" -- a designation only inside a parenthetical with a year).

    Not citations: "Fig. 3 (2020 data)", "Table (2)", "the Northridge (1994)
    earthquake", sentence words such as "However, Smith (2020)" (only "Smith"
    is taken) and anything inside LaTeX math.
    """
    return [cit for _pos, cit in _author_date_spans(text)]


class _RefEntry:
    __slots__ = ("keys", "year", "suffix", "lead", "folded")

    def __init__(self, ref: str):
        clean = strip_numbering(ref)
        family = first_author_family(ref) or ""
        # On a parse failure first_author_family returns the whole reference.
        if len(family) > 60 or family.strip() == clean.strip():
            family = ""
        self.keys = {_name_key(family), _name_key(_strip_particles(family))} - {""}
        self.year = extract_year(ref)
        self.suffix = None
        if self.year:
            sm = re.search(rf"(?<!\d){self.year}([a-z])(?![a-z])", ref)
            self.suffix = sm.group(1) if sm else None
        self.folded = _fold(clean)
        self.lead = self.folded.lstrip(" \t\"'\u201c")


@lru_cache(maxsize=64)
def _reference_entries(refs: tuple[str, ...]) -> tuple[_RefEntry, ...]:
    return tuple(_RefEntry(ref) for ref in refs)


@lru_cache(maxsize=512)
def _word_pattern(name: str, anchored: bool) -> re.Pattern | None:
    words = _NON_LETTER_RE.findall(_fold(name))
    if not words:
        return None
    body = r"[^\w]+".join(re.escape(w) for w in words)
    prefix = r"^[^\w]*" if anchored else r"(?<![^\W\d_])"
    return re.compile(prefix + body + r"(?![^\W\d_])")


def _match_entries(citation: dict, entries) -> list[int]:
    surname = str(citation.get("surname") or "")
    year_text = str(citation.get("year") or "")
    ym = _YEAR_RE.match(year_text)
    if not surname or not ym:
        return []
    base, suffix = int(year_text[:4]), year_text[4:5] or None
    keys = {_name_key(surname), _name_key(_strip_particles(surname))} - {""}
    lead_pattern = _word_pattern(surname, True)

    matches = []
    for index, entry in enumerate(entries, start=1):
        if entry.year != base:
            continue
        if keys & entry.keys or (lead_pattern and lead_pattern.match(entry.lead)):
            matches.append(index)

    if not matches and isinstance(citation.get("alternative"), dict):
        return _match_entries(citation["alternative"], entries)

    if len(matches) > 1 and suffix:
        narrowed = [i for i in matches if entries[i - 1].suffix == suffix]
        if narrowed:
            matches = narrowed
    coauthor = citation.get("coauthor")
    if len(matches) > 1 and coauthor:
        pattern = _word_pattern(_strip_particles(str(coauthor)), False)
        narrowed = [i for i in matches if pattern and pattern.search(entries[i - 1].folded)]
        if narrowed:
            matches = narrowed
    return matches


def match_author_date(citation, references) -> list[int]:
    """Return the 1-based positions of the references *citation* points to.

    *citation* is a dict from :func:`extract_author_date_citations` (or a
    string such as ``"Smith et al. (2020)"``, parsed with it).  *references*
    is a list or a newline-separated string (blank entries are dropped, so
    positions refer to the cleaned list).

    A reference matches when its first author's family name (from
    :func:`utils.citation_converter.first_author_family`; particles,
    accents and case are ignored, and a reference that merely *starts* with
    the name -- "FEMA, HAZUS ..." -- also counts) and its year
    (:func:`utils.reference_utils.extract_year`) agree with the citation.
    The a/b suffix is used only to choose between several matches, and so is
    the second author of a "Smith and Lee" citation.  More than one result
    means the citation is ambiguous; none means it is dangling.
    """
    if isinstance(citation, str):
        parsed = extract_author_date_citations(citation)
        if not parsed:
            return []
        citation = parsed[0]
    if not isinstance(citation, dict):
        return []
    entries = _reference_entries(tuple(normalize_references(references)))
    return _match_entries(citation, entries)


# ── Figure / table cross-references ──────────────────────────────────────────


def _float_spans(text: str, kind: str) -> list[tuple[int, int]]:
    """``(position, number)`` of every figure (``kind="fig"``) or table reference."""
    out: list[tuple[int, int]] = []
    for m in _FLOAT_REF_RE.finditer(text or ""):
        if kind == "fig" and not (m.group("fig") or m.group("kfig")):
            continue
        if kind == "tab" and not (m.group("tab") or m.group("ktab")):
            continue
        label = (m.group("fig") or m.group("tab") or "").lower()
        # Only plural English labels ("Figs.", "Tables") take comma lists and "to".
        singular = bool(label) and not label.rstrip(".").endswith("s")
        numbers: list[int] = []
        pending_range = False
        for token in _FLOAT_TOKEN_RE.finditer(m.group("nums")):
            sep = token.group("sep")
            if sep is not None:
                bare = sep.strip().lower()
                if singular and (bare.startswith(",") or bare == "to"):
                    break
                pending_range = bool(_RANGE_SEP_RE.match(sep))
                continue
            number = int(token.group("num"))
            if pending_range and numbers and numbers[-1] < number <= numbers[-1] + MAX_RANGE:
                numbers.extend(range(numbers[-1] + 1, number + 1))
            else:
                numbers.append(number)
            pending_range = False
        out.extend((m.start(), n) for n in numbers)
    return out


def extract_figure_references(text: str) -> list[int]:
    """Return the figure numbers referred to in *text* (per occurrence, in order).

    Handles "Fig. 3", "Fig.3", "Figure 5(a)", "Fig. 3b", "Fig. 3(a)–(c)",
    "Figs. 2 and 3", "Figs. 2, 5 and 7", "Figs. 2–4" (ranges expanded),
    "Figures 2 to 4" and Korean "그림 3", "그림 2~4".  A singular label
    takes "and" and dash ranges ("Fig. 3 and 4") but not comma lists, so
    "Fig. 3, 12 specimens" yields only 3.  "Fig. 3.2" (chapter numbering) and
    "Fig. S1" (supplementary) are ignored.
    """
    return [n for _pos, n in _float_spans(text, "fig")]


def extract_table_references(text: str) -> list[int]:
    """Return the table numbers referred to in *text* (per occurrence, in order).

    Handles "Table 2", "Table 1a", "Tables 1 and 4", "Tables 1–3" (ranges
    expanded), "Tables 2, 3 and 5" and Korean "표 2", "<표 1>", "표 1~3".  A
    Korean "표" glued to a preceding syllable ("대표 2") is not a table.
    """
    return [n for _pos, n in _float_spans(text, "tab")]


# ── Consistency report ───────────────────────────────────────────────────────


def _reference_numbers(refs: list[str]) -> list[int]:
    """Number of each reference: its "[n]" label if every entry has a unique one."""
    labels = []
    for ref in refs:
        m = _LABEL_RE.match(ref)
        labels.append(int(next(g for g in m.groups() if g)) if m else None)
    if refs and None not in labels and len(set(labels)) == len(labels):
        return labels
    return list(range(1, len(refs) + 1))


def _classify_system(text: str) -> str | None:
    numbered = bool(_NUMBERED_HINT_RE.search(text))
    author_date = bool(_AUTHOR_DATE_HINT_RE.search(text))
    if numbered != author_date:
        return "numbered" if numbered else "author_date"
    return None


def _expected_system(guideline: dict) -> str | None:
    """Citation system a guideline asks for (format text first, then style)."""
    ref = (guideline or {}).get("references") or {}
    for field in ("format", "style"):
        value = ref.get(field)
        if isinstance(value, str) and value.strip():
            system = _classify_system(value)
            if system:
                return system
    return None


def _expects_superscript(guideline: dict) -> bool:
    ref = (guideline or {}).get("references") or {}
    text = " ".join(str(ref.get(k) or "") for k in ("format", "in_text_note"))
    return bool(_SUPERSCRIPT_HINT_RE.search(text))


def _dedupe(values) -> list:
    seen = set()
    out = []
    for value in values:
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out


def _listing(values) -> str:
    values = [str(v) for v in values]
    shown = ", ".join(values[:_MESSAGE_ITEMS])
    if len(values) > _MESSAGE_ITEMS:
        shown += f", ... (+{len(values) - _MESSAGE_ITEMS} more)"
    return shown


def _is_ascending(values: list[int]) -> bool:
    return all(a < b for a, b in zip(values, values[1:], strict=False))


def _float_report(spans: list[tuple[int, int]], count: int) -> dict:
    numbers = [n for _pos, n in spans]
    cited_set = set(numbers)
    first = [n for n in _dedupe(numbers) if 1 <= n <= count]
    return {
        "count": count,
        "cited": sorted(cited_set),
        "missing": sorted(n for n in cited_set if n < 1 or n > count),
        "uncited": [n for n in range(1, count + 1) if n not in cited_set],
        "out_of_order": not _is_ascending(first),
        "first_appearance": first,
    }


def _display(citation: dict) -> str:
    return f"{citation['names']} ({citation['year']})"


def check_citations(paper_content, journal_key=None, figures=None) -> dict:
    """Check in-text citations and figure/table references for consistency.

    Parameters
    ----------
    paper_content : dict
        The manuscript (see :func:`body_text` for which fields are read).
        ``references`` may be a list or a newline-separated string; entries
        are numbered by their ``[n]`` labels when every entry has a unique
        label, otherwise by list position (1-based).
    journal_key : str or dict, optional
        Journal key (loaded with :func:`utils.guidelines.load_guideline`;
        an unknown key raises ``UnknownJournalError``) or a guideline dict.
        Used for ``expected_system``.
    figures : list, optional
        Figure files; when given and non-empty, ``len(figures)`` is the figure
        count, otherwise ``len(figure_captions)`` (as in ``check_paper``).

    Returns
    -------
    dict
        ``system`` (``"numbered"``, ``"author_date"``, ``"mixed"`` or
        ``"none"``: what the body text uses), ``expected_system``
        (``"numbered"``, ``"author_date"`` or ``None``), ``cited_missing``
        (citations without a list entry, e.g. ``"[23]"``, ``"Kim et al.
        (2021)"``), ``uncited`` (reference numbers never cited),
        ``ambiguous`` (author-date citations matching 2+ references),
        ``first_appearance`` (numbered references in order of first
        citation), ``out_of_order`` (numbered system only: first citations
        not ascending), ``figures`` / ``tables`` (``count``, ``cited``,
        ``missing``, ``uncited``, ``out_of_order``, ``first_appearance``),
        ``counts`` (numbers of numeric and author-date citations and of
        references), ``issues`` (``{"severity", "code", "message"}``, codes in
        :data:`ISSUE_CODES`) and ``ok`` (no critical issue).
    """
    pc = paper_content if isinstance(paper_content, dict) else {}
    if isinstance(journal_key, dict):
        guideline = journal_key
    elif journal_key:
        guideline = load_guideline(journal_key)
    else:
        guideline = None
    expected = _expected_system(guideline) if guideline else None
    journal_label = (guideline or {}).get("journal_name") or (guideline or {}).get("abbreviation")

    refs = normalize_references(pc.get("references"))
    numbers = _reference_numbers(refs)
    valid = set(numbers)
    entries = _reference_entries(tuple(refs))

    text = body_text(pc)
    numeric = _numeric_spans(text)
    author_date = _author_date_spans(text)

    if numeric and author_date:
        system = "mixed"
    elif numeric:
        system = "numbered"
    elif author_date:
        system = "author_date"
    else:
        system = "none"

    cited: set[int] = set()
    missing_events: list[tuple[int, str]] = []
    ambiguous: list[str] = []
    for position, number in numeric:
        if number in valid:
            cited.add(number)
        else:
            missing_events.append((position, f"[{number}]"))
    for position, citation in author_date:
        matches = _match_entries(citation, entries)
        if not matches:
            missing_events.append((position, _display(citation)))
            continue
        cited.update(numbers[i - 1] for i in matches)
        if len(matches) > 1:
            ambiguous.append(
                f"{_display(citation)} -> " + ", ".join(f"[{numbers[i - 1]}]" for i in matches)
            )
    missing_events.sort(key=lambda pair: pair[0])
    cited_missing = _dedupe(label for _pos, label in missing_events)
    ambiguous = _dedupe(ambiguous)
    uncited = [n for n in numbers if n not in cited]
    first_appearance = _dedupe(n for _pos, n in numeric if n in valid)
    out_of_order = system == "numbered" and not _is_ascending(first_appearance)

    figure_list = _items(figures)
    figure_count = len(figure_list) if figure_list else len(_items(pc.get("figure_captions")))
    figure_report = _float_report(_float_spans(text, "fig"), figure_count)
    table_report = _float_report(_float_spans(text, "tab"), len(_items(pc.get("tables"))))

    issues: list[dict] = []

    def add(code: str, message: str) -> None:
        issues.append({"severity": ISSUE_CODES[code], "code": code, "message": message})

    if cited_missing:
        add(
            "cited_missing",
            f"{len(cited_missing)} in-text citation(s) have no entry in the reference list: "
            f"{_listing(cited_missing)}",
        )
    if uncited:
        if system == "none" and guideline and _expects_superscript(guideline):
            add(
                "citations_not_detected",
                f"No bracketed or author-date citations found; {journal_label or 'the journal'} "
                "uses superscript citations, which cannot be verified in plain text -- check "
                f"that all {len(uncited)} references are cited.",
            )
        else:
            prefix = "No in-text citations found; " if system == "none" else ""
            add(
                "uncited_reference",
                f"{prefix}{len(uncited)} reference(s) are never cited in the text: "
                + _listing(f"[{n}]" for n in uncited),
            )
    if out_of_order:
        add(
            "reference_out_of_order",
            "Numbered references are not cited in order of first appearance "
            f"(first citations: {_listing(first_appearance)}); renumber the list.",
        )
    if ambiguous:
        add(
            "ambiguous_citation",
            f"{len(ambiguous)} author-date citation(s) match several references "
            f"(use a/b year suffixes or name a co-author): {_listing(ambiguous)}",
        )
    if system == "mixed":
        add(
            "mixed_systems",
            f"The text mixes numbered ({len(numeric)}) and author-date ({len(author_date)}) "
            "citations; use one citation system.",
        )
    if expected and system != "none" and system != expected:
        if expected == "numbered":
            wrong, example = author_date, (_display(author_date[0][1]) if author_date else "")
        else:
            wrong, example = numeric, (f"[{numeric[0][1]}]" if numeric else "")
        found_style = "author-date" if expected == "numbered" else "numbered"
        add(
            "system_mismatch",
            f"{len(wrong)} in-text citation(s) are {found_style} (e.g. {example}) but "
            f"{journal_label or 'the journal'} expects {expected.replace('_', '-')} citations.",
        )

    for kind, name, report in (
        ("figure", "Figure", figure_report),
        ("table", "Table", table_report),
    ):
        if report["missing"]:
            add(
                f"{kind}_missing",
                f"{name}(s) {_listing(report['missing'])} cited in the text but the paper has "
                f"only {report['count']} {kind}(s).",
            )
        if report["uncited"]:
            add(
                f"{kind}_uncited",
                f"{name}(s) {_listing(report['uncited'])} never referred to in the text.",
            )
        if report["out_of_order"]:
            add(
                f"{kind}_out_of_order",
                f"{name}s are not first cited in numerical order "
                f"(first citations: {_listing(report['first_appearance'])}).",
            )

    return {
        "system": system,
        "expected_system": expected,
        "cited_missing": cited_missing,
        "uncited": uncited,
        "ambiguous": ambiguous,
        "first_appearance": first_appearance,
        "out_of_order": out_of_order,
        "figures": figure_report,
        "tables": table_report,
        "counts": {
            "numeric": len(numeric),
            "author_date": len(author_date),
            "references": len(refs),
        },
        "issues": issues,
        "ok": not any(issue["severity"] == "critical" for issue in issues),
    }
