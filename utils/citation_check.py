"""In-text citation and figure/table cross-reference consistency checks.

Nothing else in the toolkit compares what the manuscript *cites* with what it
*lists*: a dangling "Kim et al. (2021)", a reference that is never cited, a
numbered list that does not follow the order of first citation, or a "Fig. 9"
in a paper with six figures would all reach export unnoticed.  This module
closes that gap.

Public API
----------
* :func:`body_text` -- the citable text of a ``paper_content`` dict (sections
  and subsections at any depth, table captions and cells, figure captions,
  practical applications, research significance and the data-availability
  statement; never the abstract, title or highlights).
* :func:`extract_numeric_citations` -- ``[1]``, ``[1,2]``, ``[2-5]``,
  ``[2–5]``, ``[3]–[6]``, ``[1, 4-6]`` ... expanded to reference numbers.
* :func:`extract_author_date_citations` -- narrative ("Smith et al. (2020)",
  "Smith and Lee (2021)", "김철수 등(2020)") and parenthetical ("(Smith, 2020;
  Kim and Park, 2021a)", "(FEMA, 2020)", "(ASCE 7-22, 2022)") citations, also
  in square brackets ("[Smith and Lee 2020]").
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
report says so instead of flagging every reference as uncited.  Structural
Health Monitoring (``^{1,2}``) and JWEIK (``(1,2)``, ``^{(1,2)}``) are read
where the group directly follows a word or punctuation, and their problems are
warnings.  Author-date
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
from utils.manuscript_model import (
    OTHER_PAPER_RE,
    ROMAN,
    ROMAN_NUMERALS,
    STANDARD,
    STANDARDS_BODIES,
    arabic_table_numbers,
    roman,
)
from utils.reference_model import parse_reference
from utils.reference_styles import style_for_journal
from utils.reference_utils import (
    _ALPHA_LABEL_RE,
    extract_year,
    normalize_references,
    strip_numbering,
)

__all__ = [
    "ISSUE_CODES",
    "body_parts",
    "body_text",
    "check_citations",
    "extract_author_date_citations",
    "extract_figure_references",
    "extract_numeric_citations",
    "extract_table_references",
    "match_author_date",
    "place_in",
    "places",
]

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
    "own_form_mismatch": "warning",
    "table_numerals": "warning",
    "section_numerals": "warning",
    "author_number_mismatch": "warning",
}

MAX_NUMBER = 999
MAX_RANGE = 100
_MESSAGE_ITEMS = 15


_DASH = "\\-\u2010\u2011\u2012\u2013\u2014\u2212"
_HANGUL = "\uac00-\ud7a3"
_UPPER = "A-Z" + "".join(c for c in map(chr, range(0xC0, 0x250)) if c.isupper())

_MATH_RE = re.compile(
    r"(?<!\\)\$\$(?:[^$\\]|\\.)+?\$\$"
    r"|(?<!\\)\\\[.+?\\\]"
    r"|(?<![\\$])\$(?![\s$])(?:[^$\\]|\\.)*?(?:[^$\s\\]|\\.)\$(?![$\d])"
    r"|(?<!\\)\\\(.+?\\\)",
    re.DOTALL,
)


_LOCATOR_TOKEN = r"(?:[\w.\-\u2013()]*\d[\w.\-\u2013()]*|[ivxlcIVXLC]+(?!\w)|[A-Z](?!\w))"
_LOCATOR = (
    r"(?:(?i:pp?|pages?|ch|chs|chap|chapters?|secs?|sections?|eqs?|equations?|figs?|figures?"
    r"|tab|tables?|paras?|parts?|app|appendix|appendices|annex|art|articles?|clauses?|def"
    r"|definitions?|thm|theorems?|lem|lemmas?|prop|propositions?|cor|corollary|alg|algorithms?"
    r"|examples?|remarks?|steps?|vol|volumes?|lines?|notes?)(?:\.|(?![^\W\d_]))|\u00a7{1,2})"
    rf"\s*{_LOCATOR_TOKEN}(?:\s*(?:and|&|to|[{_DASH}])\s*{_LOCATOR_TOKEN})*"
)
_NUM_ITEM = rf"\d+(?:\s*[{_DASH}]\s*\d+)?"
_NUM_LIST = rf"{_NUM_ITEM}(?:\s*,\s*{_NUM_ITEM})*"
_NUM_AND_LIST = rf"{_NUM_ITEM}(?:(?:\s*,\s*(?:(?:and\b|&)\s*)?|\s+and\s+|\s*&\s*){_NUM_ITEM})*"
_NUM_GROUP_RE = re.compile(rf"\s*(?P<nums>{_NUM_AND_LIST})(?P<tail>\s*,\s*{_LOCATOR})?\s*")
_NUM_CITE_RE = re.compile(
    rf"\[\s*(?P<a>\d+)\s*\]\s*[{_DASH}]\s*\[\s*(?P<b>\d+)\s*\]"
    r"|\[(?P<body>[^\[\]\n]{1,120})\]"
)
_NUM_PART_RE = re.compile(rf"(\d+)(?:\s*[{_DASH}]\s*(\d+))?")
_INTERVAL_WORD = r"\b(?:ranges?|intervals?|bounds?)(?:\s+of)?"
_INTERVAL_BEFORE_RE = re.compile(
    rf"(?:[=\u2208\u2264\u2265<>]|\\in|(?P<word>{_INTERVAL_WORD}))\s*$", re.IGNORECASE
)
_NUM_PAIR_RE = re.compile(r"\s*\d+\s*,\s*\d+\s*")
_NUM_LEFTOVER_RE = re.compile(
    r"\[\s*(?P<first>\d{1,3})\s*[,;][^\[\]\n]*(?:[^\W\d_]{2}|p\.)[^\[\]\n]*\]"
    r"|\[\s*(?:(?:see(?:\s+also)?|e\.g\.|cf\.|as\s+in|refs?\.?)[,\s]+)+(?P<led>\d{1,3})\b[^\[\]\n]*\]"
    rf"|{_INTERVAL_WORD}\s*\[\s*(?P<low>\d{{1,3}})\s*,\s*(?P<high>\d{{1,3}})\s*\]",
    re.IGNORECASE,
)
_SUPERSCRIPT_CITE_RE = re.compile(rf"\^\{{\s*(?P<body>{_NUM_LIST})\s*\}}")
_JWEIK_CITE_RE = re.compile(
    rf"\^\{{\(?\s*(?P<body>{_NUM_LIST})\s*\)?\}}|\(\s*(?P<paren>{_NUM_LIST})\s*\)"
)
_OWN_FORM_RES = {"sage_vancouver": _SUPERSCRIPT_CITE_RE, "weik": _JWEIK_CITE_RE}
_OWN_FORM_BEFORE_RE = re.compile(
    rf"(?:(?<![\d\s])[.,;:!?\"\u201d\u2019]|(?<!\w)(?:[^\W\d_]{{3,}}|[{_HANGUL}]{{2,}}))$"
)
_OWN_FORM_WORD_RE = re.compile(r"([^\W\d_]+)[.\"\u201d\u2019]?$")
_NOT_CITED_AFTER = frozenset(
    "mol rad sec min deg psi ksi kips kip kpa mpa gpa lbs mm "
    "\uc218\uc2dd \uadf8\ub9bc \uc0ac\uc9c4 \ub2e8\uacc4 \uc870\uac74".split()
)
_INDEX_BEFORE_RE = re.compile(r"(?:(?<![^\W\d_])[^\W\d_]|_)$")
_REF_LABEL_AFTER_RE = re.compile(
    rf"\s+(?:[{_UPPER}]\.|[{_UPPER}][^\W\d_'\u2019\-]*(?:['\u2019\-][^\W\d_]+)*,\s*[{_UPPER}]\."
    rf"|[{_UPPER}][^\W\d_]+\s+[A-Z]{{1,3}}[,.]|[A-Z]{{2,}}[,.]|[{_HANGUL}]{{2,4}}\s*,)"
)


_PARTICLE_WORDS = frozenset(
    "van von der den de del della di da du la le dos das ter ten bin ibn al el ben abu".split()
)
_PARTICLE = "(?i:" + "|".join(sorted(sorted(_PARTICLE_WORDS), key=len, reverse=True)) + ")"
_SURNAME = (
    rf"(?:(?:[dDlL]['\u2019]|[aAeE]l[\-\u2010])?[{_UPPER}][^\W\d_]*"
    rf"(?:['\u2019](?!s\b)[^\W\d_]+|[\-\u2010][^\W\d_]+)*)"
)
_PERSON = rf"(?:(?:{_PARTICLE}\s+){{0,3}}{_SURNAME})"
_KOREAN_NAME = rf"[{_HANGUL}]{{2,4}}?"
_AUTHOR = rf"(?:{_PERSON}|{_KOREAN_NAME})"
_AND = r"(?:\s*,?\s+(?:and|&)\s+|\s*&\s*|\s*(?:\uc640|\uacfc)\s+|\s+\ubc0f\s+)"
_COMMA = r"(?:\s*[,\uff0c]\s*)"
_ETAL = (
    r"(?:\s*,?\s+et\.?\s*al\.?|\s+and\s+(?:co-?workers|colleagues)"
    r"|\s*(?:\ub4f1|\uc678)(?:\s*\d+\s*\uc778)?)"
)
_NAMES = rf"(?:{_AUTHOR}(?:(?:{_AND}|{_COMMA}){_AUTHOR}){{0,6}}{_ETAL}?)"
_CORPORATE = (
    rf"(?:[{_UPPER}]{{2,}}[a-z]*(?:[\s/]+(?:[{_UPPER}][\w&]*|[A-Z]{{0,3}}-?\d[\w.\-\u2013]*))"
    r"{0,4})"
)
_YEAR = r"(?:1[89]\d{2}|20\d{2})(?:[a-rt-z](?![a-z]))?"
_YEARS = rf"{_YEAR}(?:\s*,\s*(?:{_YEAR}|[a-z](?![\w.])))*"
_LEADIN = r"(?:(?:[a-z][a-z.]*)\s*,?\s+){0,4}?"

_YEAR_RE = re.compile(rf"({_YEAR})")
_YEAR_TOKEN_RE = re.compile(_YEAR)
_NARRATIVE_PAREN_RE = re.compile(
    rf"\(\s*(?P<years>{_YEARS})(?P<tail>\s*,\s*{_LOCATOR})?\s*\)"
    rf"|\[\s*(?P<byears>{_YEARS})(?P<btail>\s*,\s*{_LOCATOR})?\s*\]"
)
_NAME_TAIL_RE = re.compile(
    rf"(?<![\w'\u2019\-])(?P<author>{_AUTHOR})(?P<etal>{_ETAL})?(?:['\u2019]s)?\s*$"
)
_NAME_EXTEND_RE = re.compile(
    rf"(?<![\w'\u2019\-])(?P<author>{_AUTHOR})(?:(?P<and>{_AND})|(?P<comma>{_COMMA}))$"
)
_PAREN_RE = re.compile(r"\((?P<paren>[^()]{4,400})\)|\[(?P<bracket>[^\[\]()]{4,400})\]")
_COMPOUND_HEAD_RE = re.compile(rf"(?<![\w'\u2019\-])(?P<head>{_SURNAME}) $")
_TAIL = (
    rf"(?P<tail>\s*,\s*{_LOCATOR}"
    rf"|(?P<prose>\s*,\s+(?!.*(?<!\d)(?:1[89]|20)\d{{2}}(?!\d))[^\[\];]+?))?"
)
_PAREN_ITEM_RE = re.compile(
    rf"\s*{_LEADIN}(?P<names>(?P<persons>{_NAMES})|(?P<corp>{_CORPORATE}))"
    rf"(?:\s*,\s*|\s+)(?P<years>{_YEARS}){_TAIL}\s*[.,]?\s*"
)
_YEARS_ONLY_RE = re.compile(rf"\s*(?P<years>{_YEARS})(?P<tail>\s*,\s*{_LOCATOR})?\s*")
_NEXT_ITEM_RE = re.compile(rf",\s+(?={_LEADIN}(?:{_NAMES}|{_CORPORATE})(?:\s*,\s*|\s+){_YEAR})")
_INITIALS_RE = re.compile(
    rf"(?<![\w.])(?:[{_UPPER}]\.[ \-]{{0,2}}){{1,4}}(?=(?:{_PARTICLE} )?[{_UPPER}][^\W\d_])"
)
_NAME_SUFFIX_RE = re.compile(r"(?<=[^\W\d_]),? (?:Jr|Sr)\b\.?(?=\s*[,&(\[]| and | et )")
_GROUP_ABBREVIATION_RE = re.compile(r"\s*\(([A-Z][A-Za-z&/\-]{1,9})\)")
_DESIGNATION_RE = re.compile(
    r"\b(?P<body>BS EN ISO|BS EN|EN ISO|DIN EN|KS [A-Z]|JIS [A-Z]|ASCE|ASTM|AASHTO|ACI|AISC|CSA|ISO"
    r"|EN|BS|DIN|GB|NZS|KDS|KCS|Eurocode)(?:/[A-Z]+)? "
    r"(?P<number>[A-Z]{0,2} ?\d+(?:\.\d+)?)[\w/.:-]*"
)
_LITERAL_TOKEN_RE = re.compile(r"Q([\u4e00-\u9fff])\1+")
_ETAL_TAIL_RE = re.compile(rf"(?P<core>.*?)(?P<etal>{_ETAL})?\s*$", re.DOTALL)
_SPLIT_AUTHORS_RE = re.compile(rf"{_AND}|{_COMMA}")
_AND_RE = re.compile(_AND)
_POSSESSIVE_RE = re.compile(r"['\u2019]s\s*$")
_THE_BEFORE_RE = re.compile(r"\b[Tt]he\s+$")
_NOT_CITATION_AFTER_RE = re.compile(
    r"\s*(?:earthquakes?|events?|tsunamis?|hurricanes?|typhoons?|storms?|floods?|wildfires?"
    r"|editions?|versions?|revisions?|standards?|codes?|provisions?|specifications?"
    r"|guidelines?|database|census|survey)\b",
    re.IGNORECASE,
)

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


_FLOAT_DASH = _DASH + "~\u223c"
_SUBFIG = (
    r"(?:\s?\([a-z](?:\s*[,\-\u2013\u2014]\s*[a-z])*\)"
    r"(?:\s*[\-\u2013\u2014]\s*\([a-z]\))?"
    r"|[a-z](?:\s*[\-\u2013\u2014]\s*[a-z])?(?![a-z]))"
)
_FLOAT_NUM = rf"\d{{1,3}}(?!\d|\.\d){_SUBFIG}?"
_FLOAT_SEP = (
    rf"(?:\s*,\s*(?:and\s+)?|\s+and\s+|\s*&\s*|\s+(?:to|through)\s+|\s*[{_FLOAT_DASH}]\s*"
    r"|\s*(?:\ubc0f|\uc640|\uacfc)\s*)"
)
_FLOAT_REF_RE = re.compile(
    r"(?:(?P<fig>\b(?:Figures?|Figs?)\b\.?)|(?P<tab>\bTables?\b\.?)"
    rf"|(?P<kfig>(?<![{_HANGUL}])\uadf8\ub9bc)|(?P<ktab>(?<![{_HANGUL}])\ud45c))"
    rf"\s*(?P<nums>{_FLOAT_NUM}(?:{_FLOAT_SEP}{_FLOAT_NUM})*)",
    re.IGNORECASE,
)
_FLOAT_TOKEN_RE = re.compile(rf"(?P<num>\d{{1,3}}){_SUBFIG}?|(?P<sep>{_FLOAT_SEP})", re.IGNORECASE)
_RANGE_SEP_RE = re.compile(rf"^\s*(?:to|through|[{_FLOAT_DASH}])\s*$", re.IGNORECASE)
_CAPTION_LABEL_RE = re.compile(
    rf"^\s*[<\[]?\s*(?:Figures?|Figs?\.?|Tables?|\uadf8\ub9bc|\ud45c)\s*\d{{1,3}}[a-z]?"
    rf"\s*[>\]]?\s*[.:|{_DASH}]?\s*",
    re.IGNORECASE,
)


_LABEL_RE = re.compile(r"^\s*(?:\[\s*(\d{1,3})\s*\]|\(\s*(\d{1,3})\s*\)|(\d{1,3})\s*[.)](?!\d))")
_NUMBERED_HINT_RE = re.compile(
    r"(?<!un)numbered|\bnumeric\b|\[\s*1\s*\]|vancouver|superscript"
    r"|citation numbers?|cited as \[|use numbers",
    re.IGNORECASE,
)
_AUTHOR_DATE_HINT_RE = re.compile(
    r"author[\s\-]*(?:date|year)|harvard|\bapa\b|author\s*\(\s*year\s*\)|name[\s\-]*(?:and[\s\-]*)?year"
    r"|\(\s*author,?\s+year\s*\)",
    re.IGNORECASE,
)
_SUPERSCRIPT_HINT_RE = re.compile(r"superscript", re.IGNORECASE)
_NON_LETTER_RE = re.compile(r"[^\W\d_]+")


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
    """Return all citable body text of *paper_content* as one string (see :func:`body_parts`)."""
    return "\n\n".join(text for _pointer, _label, text in body_parts(paper_content))


_SENTENCE_END_RE = re.compile(r"(?<!\bet al)(?<!\bFig)(?<!\bEq)(?<!\bRef)[.!?]\s+(?=[^\Wa-z\d_])")
_QUOTE_CHARS = 160
_PARAGRAPH_FIELDS = ("/practical_applications", "/research_significance", "/data_availability")


def place_in(pointer: str, label: str, text: str, offset: int) -> dict:
    """``{"pointer", "where", "quote"}`` of *offset* in one passage of :func:`body_parts`.

    ``pointer`` is a JSON Pointer into the paper, ``where`` the heading path with the
    paragraph number, and ``quote`` the sentence around the offset.
    """
    begin = text.rfind("\n\n", 0, offset) + 1
    end = text.find("\n\n", offset)
    end = end if end >= 0 else len(text)
    stops = list(_SENTENCE_END_RE.finditer(text, begin, end))
    before = [m.end() for m in stops if m.end() <= offset]
    after = [m.start() + 1 for m in stops if m.end() > offset]
    begin = max([begin, offset - _QUOTE_CHARS, *before])
    end = min([end, begin + 2 * _QUOTE_CHARS, *after])
    if pointer.endswith("content") or pointer in _PARAGRAPH_FIELDS:
        paragraph = len(re.findall(r"\n\s*\n", text[:offset].lstrip())) + 1
        label = f"{label}, paragraph {paragraph}"
    return {"pointer": pointer, "where": label, "quote": " ".join(text[begin:end].split())}


def places(paper_content, positions) -> list[dict]:
    """:func:`place_in` for offsets of :func:`body_text`."""
    parts, start = [], 0
    for part in body_parts(paper_content):
        parts.append((start, part))
        start += len(part[2]) + 2
    found = []
    for position in positions:
        start, part = next(p for p in reversed(parts) if p[0] <= position)
        found.append(place_in(*part, position - start))
    return found


def body_parts(paper_content) -> list[tuple[str, str, str]]:
    """``(JSON pointer, heading path, text)`` of all citable body text.

    Included, in this order: the ``content`` of every section and subsection
    (any nesting depth; a list of paragraphs is joined), table captions,
    headers and cells, figure captions, ``practical_applications``,
    ``research_significance`` and the ``data_availability`` statement (which
    often cites a dataset).  A caption's own leading label
    ("Fig. 3.", "Table 2:", "그림 1") is removed so that a caption never
    "cites" its own float.  The abstract, title, keywords and highlights are
    excluded -- abstracts must not cite -- as is the reference list itself.
    """
    pc = paper_content if isinstance(paper_content, dict) else {}
    parts: list[tuple[str, str, str]] = []

    def walk(section: dict, pointer: str, path: str) -> None:
        label = " > ".join(p for p in (path, _text(section.get("heading")).strip()) if p)
        parts.append((f"{pointer}/content", label, _text(section.get("content"))))
        for i, sub in enumerate(_sections(section.get("subsections"))):
            walk(sub, f"{pointer}/subsections/{i}", label)

    for i, section in enumerate(_sections(pc.get("sections"))):
        walk(section, f"/sections/{i}", "")

    for i, table in enumerate(_items(pc.get("tables"))):
        where = (f"/tables/{i}", f"Table {i + 1}")
        if not isinstance(table, dict):
            parts.append((*where, _text(table)))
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
        parts.append((*where, " | ".join([caption] + cells)))

    for i, caption in enumerate(_items(pc.get("figure_captions"))):
        if isinstance(caption, dict):
            caption = caption.get("caption") or caption.get("text") or ""
        text = _strip_caption_label(_text(caption))
        parts.append((f"/figure_captions/{i}", f"Caption of figure {i + 1}", text))

    for key in ("practical_applications", "research_significance", "data_availability"):
        parts.append((f"/{key}", key.replace("_", " ").capitalize(), _text(pc.get(key))))

    return [part for part in parts if part[2].strip()]


def _mask_math(text: str) -> str:
    """Blank out LaTeX math (same length, so positions are preserved)."""
    return _MATH_RE.sub(lambda m: " " * len(m.group()), text or "")


def _expand_numeric(body: str) -> list[int] | None:
    """Numbers of a list such as ``1, 4-6`` (``None``: not a citation)."""
    numbers: list[int] = []
    for part in _NUM_PART_RE.finditer(body):
        start = int(part.group(1))
        end = int(part.group(2)) if part.group(2) else start
        if start < 1 or end < start or end > MAX_NUMBER or end - start > MAX_RANGE:
            return None
        numbers.extend(range(start, end + 1))
    return numbers


def _numeric_groups(body: str) -> list[tuple[list[int], str]] | None:
    """``(numbers, locator)`` of each ``;`` part of a bracket body (``None``: not a citation)."""
    groups = []
    for part in body.split(";"):
        m = _NUM_GROUP_RE.fullmatch(part)
        numbers = _expand_numeric(m.group("nums")) if m else None
        if not numbers:
            return None
        groups.append((numbers, m.group("tail") or ""))
    return groups


def _label_groups(body: str, labels: dict[str, int]) -> list[tuple[list, str]] | None:
    """Like :func:`_numeric_groups` for alphanumeric labels (``KL20, BDS22``).

    Only a group with a label of the list is a citation; its unknown labels
    stay strings.
    """
    groups: list[tuple[list, str]] = []
    for part in re.split(r"\s*[,;]\s*", body.strip()):
        if part in labels:
            groups.append(([labels[part]], ""))
        elif groups and re.fullmatch(_LOCATOR, part):
            groups[-1] = (groups[-1][0], f"{groups[-1][1]}, {part}")
        elif _ALPHA_LABEL_RE.match(f"[{part}]"):
            groups.append(([part], ""))
        else:
            return None
    known = any(isinstance(n, int) for numbers, _tail in groups for n in numbers)
    return groups if known else None


def _follows_cited_text(before: str) -> bool:
    """Can a superscript or ``(1,2)`` right after *before* be a citation (not an exponent)?"""
    if not _OWN_FORM_BEFORE_RE.search(before[-60:]):
        return False
    word = _OWN_FORM_WORD_RE.search(before[-60:])
    return not (word and word.group(1).lower() in _LABEL_WORDS | _NOT_CITED_AFTER)


@lru_cache(maxsize=64)
def _alpha_labels(refs: tuple[str, ...]) -> dict[str, int]:
    """1-based position of every unique ``[KL20]`` label of the list."""
    found = [m.group(1) if (m := _ALPHA_LABEL_RE.match(ref)) else None for ref in refs]
    return {label: i for i, label in enumerate(found, 1) if label and found.count(label) == 1}


def numeric_matches(text: str, refs=(), own_form: re.Pattern | None = None) -> list[tuple]:
    """``(start, end, groups, own)`` of every numbered or labelled citation in *text*.

    *groups* is a list of ``(numbers, locator)``: ``[1, 2, p. 45]`` gives
    ``[([1, 2], ", p. 45")]``.  *refs* supplies alphanumeric labels and
    *own_form* the regex of a journal's superscript or parenthesised form
    (``own`` is then true).
    """
    masked = _mask_math(text)
    labels = _alpha_labels(tuple(refs))
    out = []
    for m in _NUM_CITE_RE.finditer(masked):
        before = masked[: m.start()]
        if _INDEX_BEFORE_RE.search(before[-2:]):
            continue
        interval = _INTERVAL_BEFORE_RE.search(before[-40:])
        if interval and (not interval["word"] or _NUM_PAIR_RE.fullmatch(m["body"] or "")):
            continue
        if m.group("body") is None:
            groups = _numeric_groups(f"{m.group('a')}-{m.group('b')}")
        else:
            groups = _numeric_groups(m.group("body"))
            if groups is None and labels:
                groups = _label_groups(m.group("body"), labels)
            line_start = before.rfind("\n") + 1
            if (
                groups
                and sum(len(numbers) for numbers, _tail in groups) == 1
                and not groups[0][1]
                and not before[line_start:].strip()
                and _REF_LABEL_AFTER_RE.match(masked, m.end())
            ):
                continue
        if groups:
            out.append((m.start(), m.end(), groups, False))
    for m in own_form.finditer(masked) if own_form else ():
        groups = _numeric_groups(next(g for g in m.groups() if g))
        if groups and _follows_cited_text(masked[: m.start()]):
            out.append((m.start(), m.end(), groups, True))
    return sorted(out, key=lambda match: match[0])


def extract_numeric_citations(text: str) -> list[int]:
    """Return the reference numbers cited with square brackets in *text*.

    Numbers are returned in order of appearance, one entry per occurrence
    (duplicates kept), with ranges expanded: ``[1]``, ``[1,2]``, ``[1, 3]``,
    ``[2-5]``, ``[2–5]`` (en dash), ``[3]–[6]`` and ``[1, 4-6]`` are all
    recognised, with an optional locator (``[2, p. 45]``, ``[3, Ch. 4]``).  Not
    citations: brackets inside LaTeX math, intervals
    (``[0, 1]``, ``[0.8, 1.2]``, ``x ∈ [1, 10]``, "range [1, 5]"), indices on
    one-letter identifiers (``x[1]``), years and other numbers above
    :data:`MAX_NUMBER` (``[2020]``), and a single ``[n]`` label at the start
    of a line (a reference-list entry).
    """
    return [n for _s, _e, groups, _own in numeric_matches(text) for ns, _tail in groups for n in ns]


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


def _blank(match: re.Match) -> str:
    return " " * len(match.group())


def _mask_names(text: str, literals: tuple[str, ...]) -> str:
    """*text* (same length) with initials and Jr./Sr. blanked and *literals* as one-word names."""
    for i, literal in enumerate(literals):
        if literal in text:
            token = "Q" + chr(0x4E00 + i) * (len(literal) - 1)
            after = rf"(?=,?\s*[(\[]?\s*{_YEAR})" if literal[-1].isdigit() else r"(?!\w)"
            text = re.sub(rf"(?<!\w){re.escape(literal)}{after}", token, text)
    return _NAME_SUFFIX_RE.sub(_blank, _INITIALS_RE.sub(_blank, text))


def author_date_matches(text: str, refs=()) -> list[dict]:
    """Every author-date citation group in *text*, in order of position.

    A group is a dict with ``start``/``end`` (the parenthetical, or only the
    ``(2020)`` of a narrative citation), ``kind`` (``"paren"`` or
    ``"narrative"``), ``items`` and ``complete`` (False when a part of the
    parenthetical was not understood).  An item has ``position``, ``lead``
    ("see"), ``tail`` (", p. 45"), ``prose`` (the tail is free text) and
    ``citations`` (see :func:`extract_author_date_citations`).  Names of
    organisations and compound surnames are read from *refs*.
    """
    text = text or ""
    entries = _reference_entries(tuple(refs))
    names = {name for e in entries for name in e.names if re.search(r"[\s\d]", name)}
    literals = tuple(sorted(names, key=lambda name: (-len(name), name)))
    masked = _mask_names(_mask_math(text), literals)
    groups: list[dict] = []

    def restore(name: str) -> str:
        name = _LITERAL_TOKEN_RE.sub(lambda m: literals[ord(m.group(1)) - 0x4E00], name)
        return " ".join(name.split())

    def citation(year, raw, names, authors, et_al) -> dict:
        authors = [restore(a) for a in authors]
        return _citation(authors[0], year, raw, restore(names), authors, et_al)

    for m in _NARRATIVE_PAREN_RE.finditer(masked):
        line_start = masked.rfind("\n", 0, m.start()) + 1
        window = max(line_start, m.start() - 200)
        before = masked[window : m.start()]
        group = _narrative_group(before)
        if group is None:
            continue
        start = group[0]
        literal = _LITERAL_TOKEN_RE.match(group[2][0])
        if (_THE_BEFORE_RE.search(before[:start]) and not literal) or _NOT_CITATION_AFTER_RE.match(
            masked, m.end()
        ):
            continue
        alt = _narrative_group(before, compound=True)
        citations = []
        for year in _split_years(m.group("years") or m.group("byears")):
            cit = citation(year, text[window + start : m.end()], *group[1:])
            if alt is not None:
                cit["alternative"] = citation(year, text[window + alt[0] : m.end()], *alt[1:])
            citations.append(cit)
        item = {
            "position": window + start,
            "lead": "",
            "tail": m.group("tail") or m.group("btail") or "",
            "prose": False,
            "citations": citations,
        }
        groups.append(
            {
                "start": m.start(),
                "end": m.end(),
                "kind": "narrative",
                "items": [item],
                "complete": True,
            }
        )

    for m in _PAREN_RE.finditer(masked):
        body = m.group(m.lastgroup)
        items: list[dict] = []
        complete = True
        previous = None
        for start, end in _item_spans(body):
            part = body[start:end]
            im = _PAREN_ITEM_RE.fullmatch(part)
            found = im or (_YEARS_ONLY_RE.fullmatch(part) if previous else None)
            if im:
                previous = _item_names(im)
            elif not found:
                previous = None
            if not previous:
                complete = False
                continue
            raw = text[m.start() + 1 + start : m.start() + 1 + end]
            items.append(
                {
                    "position": m.start() + 1 + start,
                    "lead": part[: im.start("names")].strip() if im else "",
                    "tail": raw[slice(*found.span("tail"))] if found.group("tail") else "",
                    "prose": bool(im and im.group("prose")),
                    "citations": [
                        citation(year, raw, *previous)
                        for year in _split_years(found.group("years"))
                    ],
                }
            )
        if items and (complete or m.lastgroup == "paren"):
            groups.append(
                {
                    "start": m.start(),
                    "end": m.end(),
                    "kind": "paren",
                    "items": items,
                    "complete": complete,
                }
            )

    return sorted(groups, key=lambda g: g["items"][0]["position"])


def _item_spans(body: str) -> list[tuple[int, int]]:
    """Spans of the citations in ``A, 2020; B, 2021`` or ``A et al. 2020, B 2021``."""
    spans = []
    for part in re.finditer(r"[^;]+", body):
        start = part.start()
        for sep in _NEXT_ITEM_RE.finditer(body, part.start(), part.end()):
            if _YEAR_RE.search(body, start, sep.start()):
                spans.append((start, sep.start()))
                start = sep.end()
        spans.append((start, part.end()))
    return spans


def _item_names(match: re.Match) -> tuple[str, list[str], bool] | None:
    """``(names, authors, et_al)`` of a parenthetical item (``None``: not a citation)."""
    names = match.group("names")
    if match.group("corp") is not None:
        surname = re.split(r"[\s/]+", names.strip())[0]
        invalid = surname.lower() in _LABEL_WORDS | _FUNCTION_WORDS
        return None if invalid else (names, [surname], False)
    authors, et_al = _split_names(names)
    linked = et_al or bool(_AND_RE.search(names))
    if not authors or not all(_valid_author(a, linked) for a in authors):
        return None
    return names, authors, et_al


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
    (2021)", "Smith & Lee (2021)", "Smith's (2020)", "Smith et al. [2020]",
    "[Smith and Lee 2020]", "(Smith 2020, Lee 2021)", "(Smith, 2020)",
    "(Smith 2020)", "(Smith et al., 2020; Kim and Park, 2021a)", "(e.g.,
    Smith 2020, p. 5)", particles and punctuation in surnames ("van der Berg",
    "Al-Kodmany", "O'Brien", "Müller"), Korean names ("김철수 등(2020)",
    "(김철수, 이영희, 2021)") and corporate authors ("(FEMA, 2020)", "(ASCE
    7-22, 2022)" -- a designation only inside a parenthetical with a year).

    Not citations: "Fig. 3 (2020 data)", "Table (2)", "the Northridge (1994)
    earthquake", sentence words such as "However, Smith (2020)" (only "Smith"
    is taken) and anything inside LaTeX math.
    """
    return [
        cit
        for group in author_date_matches(text)
        for item in group["items"]
        for cit in item["citations"]
    ]


def _group_aliases(author: str, title: str) -> set[str]:
    """Other names of a group author: "ACI", "ACI Committee 522", "BS EN 1008", "ASCE 7".

    They come from an abbreviation in brackets, the capitals of the name, and the standard
    designations in the author or *title* of the entry, with and without their year.
    """
    bracket = _GROUP_ABBREVIATION_RE.search(author)
    if bracket:
        rest = author[bracket.end() :]
        aliases = {bracket[1], f"{bracket[1]}{rest}", author[: bracket.start()] + rest}
    else:
        aliases = {"".join(w[0] for w in author.split() if w[0].isupper())}
    for m in _DESIGNATION_RE.finditer(f"{author} | {title}"):
        short = f"{m['body']} {m['number']}"
        aliases |= {m[0].rstrip(".:"), short, re.sub(r"^(?:BS|DIN) (?=EN)", "", short)}
        if m["body"] == "ACI":
            aliases.add(f"ACI Committee {m['number']}")
    return {alias.strip() for alias in aliases if len(alias.strip()) > 2}


class _RefEntry:
    __slots__ = ("keys", "year", "suffix", "lead", "folded", "names")

    def __init__(self, ref: str):
        clean = strip_numbering(ref)
        family = first_author_family(ref) or ""
        if len(family) > 60 or family.strip() == clean.strip():
            family = ""
        parsed = parse_reference(ref)
        if parsed.parsed and parsed.authors:
            family = parsed.authors[0].literal or family
        self.names = {family} - {""}
        if parsed.parsed and parsed.authors and parsed.authors[0].literal:
            self.names |= _group_aliases(family, f"{parsed.number} | {parsed.title}")
        self.keys = {_name_key(n) for n in (*self.names, _strip_particles(family))} - {""}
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
    refs = tuple(normalize_references(references))
    if isinstance(citation, str):
        groups = author_date_matches(citation, refs)
        if not groups:
            return []
        citation = groups[0]["items"][0]["citations"][0]
    if not isinstance(citation, dict):
        return []
    entries = _reference_entries(refs)
    return _match_entries(citation, entries)


def float_tokens(match: re.Match) -> list[tuple[re.Match, bool]]:
    """``(number, does it end a range)`` tokens of a figure or table reference.

    *match* comes from ``_FLOAT_REF_RE``.  A singular label takes "and" and dash
    ranges but no comma list ("Fig. 3, 12 specimens" is only 3).
    """
    label = (match.group("fig") or match.group("tab") or "").lower()
    singular = bool(label) and not label.rstrip(".").endswith("s")
    tokens, ends_range = [], False
    for token in _FLOAT_TOKEN_RE.finditer(match.group("nums")):
        sep = token.group("sep")
        if sep is None:
            tokens.append((token, ends_range))
            ends_range = False
            continue
        bare = sep.strip().lower()
        if singular and (bare.startswith(",") or bare == "to"):
            break
        ends_range = bool(_RANGE_SEP_RE.match(sep))
    return tokens


def mask_locators(text: str, numeric_groups: list[tuple], author_date_groups: list[dict]) -> str:
    """*text* (same length) without the citations that hold a locator: "[3, Fig. 2]"."""
    for start, end in [m[:2] for m in numeric_groups if any(tail for _ns, tail in m[2])] + [
        (g["start"], g["end"])
        for g in author_date_groups
        if any(i["tail"] and not i["prose"] for i in g["items"])
    ]:
        text = text[:start] + " " * (end - start) + text[end:]
    return text


def _float_spans(text: str, kind: str) -> list[tuple[int, int]]:
    """``(position, number)`` of every figure (``kind="fig"``) or table reference."""
    out: list[tuple[int, int]] = []
    for m in _FLOAT_REF_RE.finditer(arabic_table_numbers(text or "")):
        if OTHER_PAPER_RE.match(m.string, m.end()):
            continue
        if kind == "fig" and not (m.group("fig") or m.group("kfig")):
            continue
        if kind == "tab" and not (m.group("tab") or m.group("ktab")):
            continue
        numbers: list[int] = []
        for token, ends_range in float_tokens(m):
            number = int(token.group("num"))
            if ends_range and numbers and numbers[-1] < number <= numbers[-1] + MAX_RANGE:
                numbers.extend(range(numbers[-1] + 1, number + 1))
            else:
                numbers.append(number)
        out.extend((m.start(), n) for n in numbers)
    return out


_SECTION_ID = (
    r"(?:\d{1,2}(?:\.\d{1,2}){0,3}(?![\w%]|\.\d)"
    rf"|{ROMAN}(?:-[A-Z](?:-?\d{{1,2}}[a-z]?)?)?(?!\w))"
)
_OWN_NUMBER_RES = {
    "figure": re.compile(rf"(\d{{1,3}})(?!\d|\.\d){_SUBFIG}?", re.IGNORECASE),
    "table": re.compile(rf"(\d{{1,3}}(?!\d|\.\d)|{ROMAN}){_SUBFIG}?"),
    "section": re.compile(rf"({_SECTION_ID})"),
}
_OWN_LABEL_RE = re.compile(
    r"\b(?:(?P<figure>Fig(?:ure)?s?\b\.?)|(?P<table>Tables?\b|TABLES?\b)"
    r"|(?P<section>Sections?\b|Secs?\.))\s*(?=[\dIVX])"
)
_OWN_SEP_RE = re.compile(_FLOAT_SEP)
_BEFORE_OWN_RE = re.compile(rf"{STANDARD}(?<!\.)(?:\s*[(\[][^()\[\]]*[)\]])?[,;:]?\s+[(\[]?$")
_OTHER_DOCUMENT_RE = re.compile(
    rf"\s+(?:of|in|from)\s+(?:(?:the\s+)?(?:{STANDARDS_BODIES})\b|(?:the|that|this|its|their)\s+"
    r"(?:[\w-]+\s+){0,3}(?i:codes?|standards?|specifications?|provisions|manual|guidelines?|"
    r"supplement\w*|companion|thesis|dissertation)\b)"
)
_CUT_RE = re.compile(r"[-–](?:\d|[IVX])")


def own_references(text: str, counts: dict, sections, refs=()) -> list[tuple]:
    """``(label end, start, end, kind, number)`` of each number in "Tables 2 and 3" or
    "Section III-C" that names a float or section of this paper.

    *counts* has the number of figures and tables, *sections* the section numbers as "3.3".
    References to other papers ("[5, Fig. 3]", with the list *refs*) and to standards
    ("Section 5.2 of ACI 318") are left out, as are lists with a number this paper does not have
    and cuts through a member ("Section 1-1").
    """
    if not _OWN_LABEL_RE.search(text):
        return []
    plain = mask_locators(text, numeric_matches(text), author_date_matches(text, refs))
    return _own_references(plain, counts, sections)


def _own_references(text: str, counts: dict, sections) -> list[tuple]:
    found = []
    for label in _OWN_LABEL_RE.finditer(text):
        kind = label.lastgroup
        word = label.group(kind)
        plural = word.rstrip(".").lower().endswith("s")
        spans, position = [], label.end()
        while token := _OWN_NUMBER_RES[kind].match(text, position):
            if spans and token.group()[0].isdigit() != text[spans[0][0]].isdigit():
                break
            spans.append((*token.span(1), arabic_number(token.group(1))))
            end = token.end()
            separator = plural and _OWN_SEP_RE.match(text, end)
            if not separator:
                break
            position = separator.end()
        known = sections if kind == "section" else range(1, counts.get(kind, 0) + 1)
        if (
            not spans
            or _CUT_RE.match(text, end)
            or (kind == "section" and len({n for *_span, n in spans}) < len(spans))
            or any((n if kind == "section" else int(n)) not in known for _s, _e, n in spans)
            or OTHER_PAPER_RE.match(text, end)
            or _OTHER_DOCUMENT_RE.match(text, end)
            or _BEFORE_OWN_RE.search(text, max(0, label.start() - 60), label.start())
        ):
            continue
        after_word = label.start() + len(word)
        found += [(after_word, start, stop, kind, number) for start, stop, number in spans]
    return found


def arabic_number(number: str) -> str:
    """ "III" as "3" and "III-C2" as "3.3.2"."""
    if number[0].isdigit():
        return number
    chapter, *rest = re.findall(r"^[IVX]+|[A-Za-z]|\d+", number)
    levels = [str(ord(part.upper()) - 64) if part.isalpha() else part for part in rest]
    return ".".join([str(ROMAN_NUMERALS.index(chapter) + 1), *levels])


def ieee_number(number: str) -> str:
    """ "3" as "III" and section "3.3.2" as "III-C2", as IEEEtran prints them."""
    first, *rest = (int(part) for part in number.split("."))
    forms = (lambda n: f"-{chr(64 + n)}", str, lambda n: chr(96 + n))
    return roman(first) + "".join(form(n) for form, n in zip(forms, rest, strict=False))


def other_numeral(text: str, start: int, end: int, is_roman: bool) -> bool:
    """Whether the number at ``text[start:end]`` is not Roman (or Arabic) as it should be.

    "Table 1a" passes: a letter after a Roman numeral is hard to read.
    """
    return text[start].isdigit() == is_roman and not text[end : end + 1].isalpha()


def numeral_styles(guideline: dict) -> dict[str, bool]:
    """``{"table": True, "section": False}``: whether the venue prints them as "II" and "III-C".

    A kind is missing where the guideline states no numbering.
    """
    from utils.word_generator import _heading_rules

    captions = str((guideline.get("figures_tables") or {}).get("table_caption_style"))
    numbering = _heading_rules(guideline)["numbering"]
    styles = {}
    if "{roman}" in captions or "{n}" in captions:
        styles["table"] = "{roman}" in captions
    if numbering in ("ieee", "arabic", "plain"):
        styles["section"] = numbering == "ieee"
    return styles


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


def section_numbers(sections) -> list[str]:
    """Outline numbers ("1", "2", "2.1") of the numbered headings, in document order."""
    from utils.word_generator import _as_sections, outline_numbers

    return [number for number in outline_numbers(_as_sections(sections)) if number]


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


def own_form_regex(guideline: dict | None) -> re.Pattern | None:
    """Regex of the superscript or ``(1,2)`` citations a guideline prescribes, if any."""
    if not guideline:
        return None
    renderer = style_for_journal(guideline).renderer
    superscript = _SUPERSCRIPT_CITE_RE if _expects_superscript(guideline) else None
    return _OWN_FORM_RES.get(renderer, superscript)


def _misnumbered(text: str, matches, numbers: list[int], entries) -> list[str]:
    """``Kim et al. [3]`` where Kim is the first author of another entry and absent from [3]."""
    out = []
    masked = _mask_names(_mask_math(text), ())
    for start, _end, groups, _own in matches:
        cited = [n for ns, _tail in groups for n in ns]
        group = _narrative_group(masked[max(masked.rfind("\n", 0, start) + 1, start - 200) : start])
        if len(cited) != 1 or cited[0] not in numbers or not group:
            continue
        name = group[2][0]
        entry = entries[numbers.index(cited[0])]
        pattern = _word_pattern(name, False)
        if (
            pattern
            and not pattern.search(entry.folded)
            and any(_name_key(name) in e.keys for e in entries)
        ):
            out.append(f"{' '.join(group[1].split())} [{cited[0]}]")
    return out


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


def _first_out_of_order(spans: list[tuple[int, int]], order: list[int]) -> list[int]:
    """Position of the first citation whose number comes after a larger one."""
    late = next((b for a, b in zip(order, order[1:], strict=False) if b < a), None)
    early = next((b for a, b in zip(order, order[1:], strict=False) if b > a + 1), late)
    return [next(position for position, n in spans if n == early)] if early else []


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


def _is_product(citation: dict, entries) -> bool:
    """Is it one word before a year, "MacBook Air (2022)", which is prose between ``[n]``?

    The name of a listed author is not: "Kim (2019)" lacks its entry when Kim's is of 2020.
    """
    return re.fullmatch(r"\S+\s*[(\[].*", citation["raw"]) is not None and not any(
        _name_key(citation["surname"]) in entry.keys for entry in entries
    )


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
        not ascending; never for alphabetical lists), ``figures`` /
        ``tables`` (``count``, ``cited``, ``missing``, ``uncited``,
        ``out_of_order``, ``first_appearance``),
        ``counts`` (numbers of numeric and author-date citations and of
        references), ``issues`` (``{"severity", "code", "message"}``, codes in
        :data:`ISSUE_CODES`; an issue found at certain passages also has
        ``places``, a list of :func:`place_in` results) and ``ok`` (no critical issue).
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
    spec = style_for_journal(guideline) if guideline else None
    own_form = _OWN_FORM_RES.get(spec.renderer) if spec else None
    numeric_groups = numeric_matches(text, refs, own_form)
    numeric = [
        (start, n, own)
        for start, _end, groups, own in numeric_groups
        for ns, _tail in groups
        for n in ns
    ]
    author_date_groups = author_date_matches(text, refs)
    author_date = [
        (item["position"], cit)
        for group in author_date_groups
        for item in group["items"]
        for cit in item["citations"]
        if not item["prose"] or _match_entries(cit, entries)
    ]
    if len(numeric) > sum(bool(_match_entries(cit, entries)) for _pos, cit in author_date):
        author_date = [
            (position, cit)
            for position, cit in author_date
            if _match_entries(cit, entries) or not _is_product(cit, entries)
        ]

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
    own_missing: list[str] = []
    for position, number, own in numeric:
        if number in valid:
            cited.add(number)
        elif own:
            own_missing.append(f"[{number}]")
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
    first_appearance = _dedupe(n for _pos, n, _own in numeric if n in valid)
    alphabetical = bool(spec and not spec.numbered) or bool(_alpha_labels(tuple(refs)))
    out_of_order = system == "numbered" and not alphabetical and not _is_ascending(first_appearance)
    misnumbered = _dedupe(_misnumbered(text, numeric_groups, numbers, entries))
    uses_own_form = any(own for _pos, _n, own in numeric)

    figure_list = _items(figures)
    figure_count = len(figure_list) if figure_list else len(_items(pc.get("figure_captions")))
    float_text = mask_locators(text, numeric_groups, author_date_groups)
    figure_report = _float_report(_float_spans(float_text, "fig"), figure_count)
    table_report = _float_report(_float_spans(float_text, "tab"), len(_items(pc.get("tables"))))

    issues: list[dict] = []

    def add(code: str, message: str, positions=()) -> None:
        issue = {"severity": ISSUE_CODES[code], "code": code, "message": message}
        if positions:
            issue["places"] = places(pc, list(positions)[:10])
        issues.append(issue)

    if cited_missing:
        add(
            "cited_missing",
            f"{len(cited_missing)} in-text citation(s) have no entry in the reference list: "
            f"{_listing(cited_missing)}",
            [position for position, _label in missing_events],
        )
    if own_missing:
        add(
            "own_form_mismatch",
            "Superscript or parenthesised citation(s) have no entry in the reference list: "
            f"{_listing(_dedupe(own_missing))}",
        )
    if uncited:
        if uses_own_form:
            add(
                "own_form_mismatch",
                f"{len(uncited)} reference(s) are not found among the superscript or "
                f"parenthesised citations: {_listing(f'[{n}]' for n in uncited)}",
            )
        elif system == "none" and guideline and _expects_superscript(guideline):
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
                + _listing(
                    f"[{n}]"
                    if spec and spec.numbered
                    else f"[{n}] {refs[numbers.index(n)][:60]}..."
                    for n in uncited
                ),
            )
    if out_of_order:
        add(
            "reference_out_of_order",
            "Numbered references are not cited in order of first appearance "
            f"(first citations: {_listing(first_appearance)}); 'paperfactory renumber' orders "
            "the list.",
            _first_out_of_order([(p, n) for p, n, _own in numeric], first_appearance),
        )
    if misnumbered:
        add(
            "author_number_mismatch",
            "The author named before a citation number is not an author of that entry: "
            f"{_listing(misnumbered)}; check the numbering.",
        )
    if ambiguous:
        add(
            "ambiguous_citation",
            f"{len(ambiguous)} author-date citation(s) match several references "
            f"(use a/b year suffixes or name a co-author): {_listing(ambiguous)}",
        )
    if system == "mixed":
        fewer = min((numeric, author_date), key=len)
        add(
            "mixed_systems",
            f"The text mixes numbered ({len(numeric)}) and author-date ({len(author_date)}) "
            "citations; use one citation system.",
            [item[0] for item in fewer],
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
        spans = _float_spans(float_text, kind[:3])
        if report["missing"]:
            add(
                f"{kind}_missing",
                f"{name}(s) {_listing(report['missing'])} cited in the text but the paper has "
                f"only {report['count']} {kind}(s).",
                [position for position, n in spans if n in report["missing"]],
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
                f"(first citations: {_listing(report['first_appearance'])}); "
                "'paperfactory renumber' orders them.",
                _first_out_of_order(spans, report["first_appearance"]),
            )

    own = _own_references(
        float_text, {"table": table_report["count"]}, section_numbers(pc.get("sections"))
    )
    for kind, is_roman in numeral_styles(guideline or {}).items():
        same_kind = [r for r in own if r[3] == kind]
        wrong = [r for r in same_kind if other_numeral(float_text, r[1], r[2], is_roman)]
        if kind == "section" and not is_roman and len(wrong) < len(same_kind):
            continue
        if wrong:
            _word_end, start, end, _kind, number = wrong[0]
            name = kind.capitalize()
            add(
                f"{kind}_numerals",
                f"{journal_label or 'The venue'} numbers its {kind}s "
                f"{'I, II, III' if is_roman else '1, 2, 3'}; write "
                f"'{name} {ieee_number(number) if is_roman else number}' instead of "
                f"'{name} {float_text[start:end]}' in the text.",
                [r[1] for r in wrong],
            )

    cited_missing = _dedupe(cited_missing + own_missing)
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
