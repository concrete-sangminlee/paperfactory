"""Word document generator for PaperFactory.

Supports all journals defined in guidelines/*.json.

Besides :func:`generate_word`, this module holds the small helpers that
normalise a ``paper_content`` dict (``None`` values, lists given as strings,
ragged tables, ...) and interpret journal guideline rules (heading numbering,
caption style, back-matter order).  :mod:`utils.latex_generator` and
:mod:`utils.pdf_generator` import them so that all three exporters agree.
"""

from __future__ import annotations

import datetime
import os
import re
import struct
import unicodedata
import warnings
from io import BytesIO
from xml.sax.saxutils import escape as _xml_escape

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.image.image import Image as DocxImage
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

from utils.blind_copy import review_figures
from utils.body_text import (
    Block,
    EquationNumbers,
    Inline,
    cited_floats,
    parse_blocks,
    parse_inline,
    plain_text,
)
from utils.equation_utils import render_equation_image
from utils.guidelines import (  # noqa: F401  (GUIDELINES_DIR/load_guideline are re-exported)
    GUIDELINES_DIR,
    UnknownJournalError,
    load_guideline,
    resolve_journal_key,
)
from utils.manuscript_model import (  # noqa: F401  (caption helpers are re-exported)
    _CAPTION_PREFIX_RE,
    _FIG_STEM_PREFIX_RE,
    ENGLISH_LABELS,
    KOREAN_LABELS,
    ROMAN_NUMERALS,
    author_block,
    corresponding_note,
    float_caption,
    float_rules,
    front_matter,
    orcid_note,
    output_stem,
    roman,
)
from utils.manuscript_model import default_caption as _default_caption  # noqa: F401
from utils.manuscript_model import describe_figure as _describe_figure  # noqa: F401
from utils.math_render import (
    MathParseError,
    latex_to_markup,
    latex_to_omml,
    latex_to_text,
    math_rows,
    mathtext_source,
)
from utils.paper_io import DEFAULT_PAPERS_DIR
from utils.reference_styles import reference_runs, style_for_journal

KOREAN_FONT = "Batang"


_HANGUL_RE = re.compile("[ᄀ-ᇿ㄰-㆏ꥠ-꥿가-힯ힰ-퟿]")
_BULLET_RE = re.compile(r"^\s*(?:[•●▪‣⁃*-])\s+")
_PAGE_BREAK_CHARS_RE = re.compile("[\x0b\x0c]")
_XML_INVALID_RE = re.compile("[\x00-\x08\x0e-\x1f\ud800-\udfff\ufffe\uffff]")


def _contains_hangul(text) -> bool:
    """Return True if *text* contains Korean (Hangul) characters."""
    return isinstance(text, str) and bool(_HANGUL_RE.search(text))


def _as_text(value, sep: str = ", ") -> str:
    """Coerce an optional ``paper_content`` value to a plain string.

    ``None`` becomes ``""``; lists/tuples are joined with *sep* (empty items are
    skipped); dicts contribute their ``name`` (author records) or their values.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return _clean_text(value)
    if isinstance(value, dict):
        if "name" in value:
            return _as_text(value["name"], sep)
        value = list(value.values())
    if isinstance(value, (list, tuple)):
        parts = (_as_text(v, sep).strip() for v in value)
        return sep.join(p for p in parts if p)
    return _clean_text(str(value))


def _clean_text(text: str) -> str:
    """Drop characters that cannot be stored in .docx XML or PDF text."""
    return _XML_INVALID_RE.sub("", _PAGE_BREAK_CHARS_RE.sub(" ", text))


def _all_text(value) -> str:
    """All strings inside a (nested) ``paper_content`` value, newline-joined."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, (list, tuple, set)):
        return "\n".join(_all_text(v) for v in value)
    return "" if value is None else str(value)


def _as_list(value) -> list:
    """Return *value* as a list: ``None`` -> ``[]``, scalars -> ``[value]``."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _as_items(value, split_lines: bool = True) -> list[str]:
    """Normalise a list-like value to a list of non-empty, stripped strings.

    A single string is split into lines when *split_lines* is true (the
    documented way of passing ``references`` as one string).
    """
    if isinstance(value, str):
        raw = value.splitlines() if split_lines else [value]
    else:
        raw = _as_list(value)
    items = []
    for item in raw:
        text = _as_text(item).strip()
        if text:
            items.append(text)
    return items


def _highlight_items(value) -> list[str]:
    """Highlights as a list of strings, without leading bullet characters."""
    return [_BULLET_RE.sub("", item) for item in _as_items(value)]


def _as_sections(value) -> list[dict]:
    """Normalise ``sections``/``subsections`` to a list of dicts.

    Plain strings are kept as heading-less sections instead of being dropped.
    """
    if isinstance(value, dict):
        value = [value]
    elif isinstance(value, str):
        value = [value]
    sections = []
    for sec in _as_list(value):
        if isinstance(sec, dict):
            sections.append(sec)
        else:
            text = _as_text(sec, "\n\n")
            if text.strip():
                sections.append({"heading": "", "content": text})
    return sections


def _section_parts(sec: dict) -> tuple[str, str, list[dict]]:
    """Return ``(heading, content, subsections)`` for one section dict."""
    heading = _as_text(sec.get("heading")).strip()
    content = _as_text(sec.get("content"), "\n\n")
    return heading, content, _as_sections(sec.get("subsections"))


def _notation_entries(value) -> list[tuple[str, str]]:
    """Normalise ``notation`` to ``[(symbol, definition), ...]``.

    Accepts the documented list of ``{"symbol", "definition"}`` dicts as well as
    ``(symbol, definition)`` pairs or a ``{symbol: definition}`` mapping.
    """
    if isinstance(value, dict):
        if set(value) <= {"symbol", "definition"}:
            raw = [value]
        else:
            raw = list(value.items())
    else:
        raw = _as_list(value)
    entries = []
    for entry in raw:
        if isinstance(entry, dict):
            symbol, definition = entry.get("symbol"), entry.get("definition")
        elif isinstance(entry, (list, tuple)):
            symbol = entry[0] if entry else ""
            definition = entry[1] if len(entry) > 1 else ""
        else:
            symbol, definition = entry, ""
        symbol, definition = _as_text(symbol).strip(), _as_text(definition).strip()
        if symbol or definition:
            entries.append((symbol, definition))
    return entries


def _table_parts(tbl_info) -> tuple[str, list[str], list[list[str]]]:
    """Return ``(caption, headers, rows)`` with every row padded to the same width."""
    if not isinstance(tbl_info, dict):
        return "", [], []
    caption = _as_text(tbl_info.get("caption")).strip()
    keys = _as_list(tbl_info.get("headers"))
    headers = [_as_text(h) for h in keys]
    rows = []
    for row in _as_list(tbl_info.get("rows")):
        if isinstance(row, dict):
            matches = keys and (all(k in row for k in keys) or all(k in keys for k in row))
            row = [row.get(k) for k in keys] if matches else list(row.values())
        rows.append([_as_text(cell) for cell in _as_list(row)])
    n_cols = max([len(headers)] + [len(r) for r in rows])
    if n_cols == 0:
        return caption, [], []
    if headers:
        headers += [""] * (n_cols - len(headers))
    rows = [r + [""] * (n_cols - len(r)) for r in rows]
    return caption, headers, rows


def _table_notes(tbl_info: dict) -> list[str]:
    """Lines printed under a table (``tbl["notes"]``: a string or a list)."""
    return _as_items(tbl_info.get("notes"))


def _figure_entries(figures, captions) -> list[tuple[str | None, str]]:
    """Pair figure paths with user captions, position by position.

    Returns one ``(path_or_None, caption_or_"")`` tuple per figure *or* caption,
    whichever list is longer, so neither surplus figures nor surplus captions
    are dropped.  A single path string is treated as a one-element list.
    """
    if isinstance(figures, (str, os.PathLike)):
        figures = [figures]
    paths = []
    for fig in _as_list(figures):
        if fig is None or fig == "":
            paths.append(None)
        elif isinstance(fig, (str, os.PathLike)):
            paths.append(os.fspath(fig))
        else:
            paths.append(str(fig))
    caps = [_as_text(c).strip() for c in (_as_list(captions) if captions else [])]
    count = max(len(paths), len(caps))
    return [
        (paths[i] if i < len(paths) else None, caps[i] if i < len(caps) else "")
        for i in range(count)
    ]


def _safe_stem(title, fallback: str = "paper", max_len: int = 50) -> str:
    """Filesystem-safe file stem derived from *title* (never empty)."""
    safe = re.sub(r"[^\w\s-]", "", _as_text(title))[:max_len].strip()
    safe = re.sub(r"\s+", "_", safe).strip("_-")
    return safe or fallback


def _output_stem(paper_content: dict, journal_key: str, ascii_only: bool = False) -> str:
    """``<safe title>_<canonical journal key>`` used for every output file.

    A short hash of the full title is added when the readable part loses
    information (long or non-Latin titles), so different papers never
    overwrite each other's files (:func:`utils.manuscript_model.output_stem`).
    """
    title = plain_text(_as_text(paper_content.get("title")))
    return output_stem(title, resolve_journal_key(journal_key), ascii_only)


def _resolve_output_dir(output_dir, default: str | None = None) -> str:
    """Absolute output directory (created if needed).

    *default* is the calling module's ``DEFAULT_PAPERS_DIR`` (looked up at call
    time so that it can be monkeypatched per module).
    """
    if output_dir is None or output_dir == "":
        path = os.path.abspath(default or DEFAULT_PAPERS_DIR)
    else:
        path = os.path.abspath(os.path.expanduser(os.fspath(output_dir)))
    os.makedirs(path, exist_ok=True)
    return path


def _check_content(paper_content) -> dict:
    if not isinstance(paper_content, dict):
        raise TypeError(f"paper_content must be a dict, got {type(paper_content).__name__}")
    return paper_content


def _primary_font(font) -> str:
    """First font of a guideline value such as ``"Times New Roman or Arial"``."""
    text = _as_text(font).strip()
    first = re.split(r"\s+or\s+|[,/;]", text, maxsplit=1)[0].strip()
    return first or "Times New Roman"


def _journal_features(guideline: dict, journal_key: str) -> dict:
    """Which optional front-matter blocks this journal uses."""
    publisher = _as_text(guideline.get("publisher")).lower()
    ms = guideline.get("manuscript_structure") or {}
    sections = [_as_text(s).strip().lower() for s in _as_list(ms.get("sections"))]
    key = _as_text(journal_key).lower()
    is_elsevier = "elsevier" in publisher
    is_asce = "american society of civil engineers" in publisher or "asce" in key
    return {
        "is_elsevier": is_elsevier,
        "is_asce": is_asce,
        "highlights": is_elsevier
        or bool(ms.get("highlights_required"))
        or any(s.startswith("highlights") for s in sections),
        "practical_applications": is_asce
        or "practical_applications" in ms
        or any(s.startswith("practical applications") for s in sections),
    }


def _heading_rules(guideline: dict) -> dict:
    """Interpret ``manuscript_structure.heading_format``.

    Returns the numbering scheme ("arabic" 1., 1.1.; "plain" 1, 1.1; "ieee" I., A., 1);
    "roman_chapters" I., 1.1, (1); from ``number_format`` or the word "numbered"), upper-casing of
    level-1 headings and bold/italic for levels 2 and 3.  Without a heading
    format the historical PaperFactory style (ASCE-like) is used.
    """
    hf = (guideline.get("manuscript_structure") or {}).get("heading_format") or {}
    if not isinstance(hf, dict):
        hf = {"style": _as_text(hf)}
    if not hf:
        return {
            "numbered": False,
            "numbering": "",
            "upper": True,
            "l2_bold": True,
            "l2_italic": False,
            "l3_bold": False,
            "l3_italic": True,
        }
    joined = " ".join(_as_text(v) for v in hf.values()).lower()
    level1 = _as_text(hf.get("level_1") or hf.get("major_headings")).lower()
    level2 = _as_text(hf.get("level_2")).lower()
    level3 = _as_text(hf.get("level_3")).lower()
    l2_italic = "italic" in level2
    numbering = _as_text(hf.get("number_format")) or (
        "arabic" if "numbered" in joined.replace("unnumbered", "") else ""
    )
    return {
        "numbered": bool(numbering),
        "numbering": numbering,
        "upper": any(w in level1 for w in ("capital", "uppercase", "upper case")),
        "l2_bold": "bold" in level2 or not l2_italic,
        "l2_italic": l2_italic,
        "l3_bold": "bold" in level3,
        "l3_italic": "italic" in level3 or not level3,
    }


_HEADING_NUMBER_RE = re.compile(r"^\s*(?:\d+(?:\.\d+)*\.|\d+(?:\.\d+)+)\s+")
_DOTTED_NUMBER_RE = re.compile(r"^\s*\d+(?:\.\d+)*\.\s+")
_QUANTITY_RE = re.compile(
    r"\s*\d+\.\d+\s+(?:[munkcdµμ]?m|[kMG]?(?:N|Pa|Hz|W)|kN[·-]?m|kg|g|s|ms|h|t|%|°C?|k?V|[kMG]?B)\b(?![-\u2013])"
)
_FIRST_NUMBER_RE = re.compile(r"^\s*(?:1\.?|I\.|Ⅰ\.?)\s+\S")
_AUTHOR_NUMBER_RE = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*\.?|[IVXLC]+\.|[Ⅰ-Ⅻ]\.?|[A-Z]\.|\(\d+\)|\d+\))\s+"
)
_UNNUMBERED_HEADINGS = (
    "abstract",
    "highlights",
    "graphical abstract",
    "keywords",
    "practical applications",
    "nomenclature",
    "notation",
    "abbreviations",
    "acknowledg",
    "data availability",
    "declaration",
    "credit",
    "author contributions",
    "funding",
    "conflict",
    "supplementa",
    "appendix",
    "appendices",
    "references",
    "bibliography",
)


def _strip_heading_number(text: str) -> str:
    """Remove a manual ``"1."``/``"2.3"`` prefix from a heading."""
    return _HEADING_NUMBER_RE.sub("", text or "", count=1)


def _is_unnumbered_heading(text: str) -> bool:
    """Back-matter style headings that journals never number."""
    return _strip_heading_number(text).strip().lower().startswith(_UNNUMBERED_HEADINGS)


def _walk_sections(sections: list[dict], level: int = 1):
    """Yield ``(level, heading, content)`` for every section at any depth."""
    for sec in sections:
        heading, content, subs = _section_parts(sec)
        yield level, heading, content
        yield from _walk_sections(subs, level + 1)


class _HeadingNumberer:
    """Produce ``"1."``, ``"1.1."``, ``"1.1.1."``, ... labels for numbered journals.

    Numbering is disabled when the author already numbered the headings
    (:func:`_author_numbered`), and back-matter headings (Acknowledgements,
    Appendix, ...) and their children stay unnumbered.  Up to :attr:`DEPTH` levels are numbered.
    """

    DEPTH = 6

    def __init__(self, enabled: bool, sections: list[dict] = (), numbering: str = "arabic"):
        self.numbering = numbering
        self.enabled = enabled and not (sections and _author_numbered(sections))
        self._counters = [0] * self.DEPTH
        self._active = [False] * self.DEPTH

    def label(self, level: int, text: str) -> str:
        depth = self.DEPTH
        idx = min(max(level, 1), depth) - 1
        if not self.enabled or not text:
            return text
        if _is_unnumbered_heading(text) or (idx > 0 and not self._active[idx - 1]):
            self._active[idx:] = [False] * (depth - idx)
            return text
        self._counters[idx] += 1
        self._active[idx] = True
        for j in range(idx + 1, depth):
            self._counters[j] = 0
            self._active[j] = False
        number = self._number(self._counters[: idx + 1])
        return f"{number} {_DOTTED_NUMBER_RE.sub('', text)}"

    def _number(self, counters: list[int]) -> str:
        level, last = len(counters), counters[-1]
        if self.numbering == "ieee" and level <= 4:
            letter = chr(64 + last) if last <= 26 else str(last)
            return (f"{roman(last)}.", f"{letter}.", f"{last})", f"{letter.lower()})")[level - 1]
        if self.numbering == "roman_chapters" and level <= 4:
            section = f"{counters[0]}.{last}"
            return (f"{roman(last)}.", section, f"({last})", f"{last})")[level - 1]
        return ".".join(str(c) for c in counters) + ("" if self.numbering == "plain" else ".")

    def position(self, level: int) -> tuple:
        """Outline numbers of the last labelled heading, down to *level*: ``(2, 1)``."""
        return tuple(self._counters[: min(max(level, 1), self.DEPTH)])


def _author_numbered(sections: list[dict]) -> bool:
    """True when the author typed the section numbers.

    Either the first numberable section starts with "1", "1." or "I.", or a
    typed number fits its place in the outline ("2.1 Data" as the first
    subsection).  "1.5 mm plate tests" and "2 mm plates" are plain headings.
    """
    outline = _HeadingNumberer(True)
    first = True
    for level, heading, _content in _walk_sections(sections):
        if not _strip_heading_number(heading).strip() or _is_unnumbered_heading(heading):
            continue
        outline.label(level, heading)
        if level == 1 and first:
            first = False
            if _FIRST_NUMBER_RE.match(heading):
                return True
        typed = _HEADING_NUMBER_RE.match(heading)
        parts = typed.group().strip().rstrip(".").split(".") if typed else []
        if len(parts) == level <= outline.DEPTH and int(parts[-1]) == outline._counters[level - 1]:
            return True
    return False


def outline_numbers(sections: list[dict]) -> list[str]:
    """Number ("2", "2.1") of each :func:`_walk_sections` heading; "" for one without.

    Also "" where the author typed another number than its place in the outline has.
    """
    outline, numbers = _HeadingNumberer(True), []
    author_numbered = _author_numbered(sections)
    for level, heading, _content in _walk_sections(sections):
        outline.label(level, heading)
        numbered = heading and outline._active[min(level, outline.DEPTH) - 1]
        number = ".".join(map(str, outline.position(level))) if numbered else ""
        typed = _HEADING_NUMBER_RE.match(heading) if author_numbered else None
        numbers.append("" if typed and typed.group().strip().rstrip(".") != number else number)
    return numbers


def _fits_outline(text: str, position: tuple) -> bool:
    """True when *text* starts with the number of its place in the outline.

    "28 day strength", "1.5 mm plates" and "C. elegans data" start with content.
    A section number may lag behind when an earlier heading has none.
    """
    typed = _AUTHOR_NUMBER_RE.match(text)
    if not typed:
        return False
    label = unicodedata.normalize("NFKC", typed.group()).strip().strip("()").rstrip(".")
    if re.fullmatch(r"\d+(?:\.\d+)+", label):
        parts = tuple(int(part) for part in label.split("."))
        if parts != position and _QUANTITY_RE.match(text):
            return False
        if len(parts) != len(position):
            return len(parts) > len(position)
        return parts[-1] == position[-1] or parts[:-1] == position[:-1]
    if re.match(r"\s*(?:\d+|[A-Z]\.)\s+[a-z]", text):
        return False
    count = position[-1]
    if len(position) == 1 and (label.isdigit() or len(label) > 1):
        numbers = [str(n) for n in range(1, count + 1)]
        return label in (*numbers, *ROMAN_NUMERALS[:count])
    return label in (str(count), chr(64 + count), *ROMAN_NUMERALS[count - 1 : count])


def _bare_heading(text: str, position: tuple = ()) -> str:
    """Heading without the number the author typed, for generators that number themselves.

    *position* (:meth:`_HeadingNumberer.position`) is given when the author numbered the
    headings; other number forms than "2." are then removed where they fit.
    """
    text = text or ""
    if position and _is_unnumbered_heading(text):
        return _strip_heading_number(text).strip()
    fits = position and _fits_outline(text, position)
    return (_AUTHOR_NUMBER_RE if fits else _DOTTED_NUMBER_RE).sub("", text, count=1).strip()


_BLOCK_ALIASES = {
    "notation": ("notation", "nomenclature"),
    "data_availability": ("data availability",),
    "acknowledgments": ("acknowledg",),
    "competing_interests": (
        "declaration of competing",
        "declaration of interest",
        "competing interest",
        "conflict of interest",
        "conflicts of interest",
    ),
    "credit": ("credit", "author contribution"),
    "funding": ("funding",),
    "ai_declaration": ("declaration of generative ai", "generative ai", "use of generative ai"),
    "references": ("references",),
    "tables": ("tables",),
    "figures": ("figure captions", "figures"),
}
_DEFAULT_LABELS = {
    "notation": "Notation",
    "data_availability": "Data Availability Statement",
    "acknowledgments": "Acknowledgments",
    "competing_interests": "Declaration of Competing Interest",
    "credit": "CRediT Author Statement",
    "funding": "Funding",
    "ai_declaration": (
        "Declaration of generative AI and AI-assisted technologies in the manuscript "
        "preparation process"
    ),
    "references": "References",
    "tables": "Tables",
    "figures": "Figures",
}
_STATEMENT_BLOCKS = (
    "data_availability",
    "acknowledgments",
    "competing_interests",
    "credit",
    "funding",
    "ai_declaration",
)


COMPETING_INTEREST_KEYS = (
    "conflict_of_interest",
    "conflicts_of_interest",
    "competing_interests",
    "declaration_of_competing_interest",
)
AI_DECLARATION_KEYS = (
    "ai_declaration",
    "generative_ai_declaration",
    "declaration_of_generative_ai",
)
CREDIT_KEYS = ("credit_statement", "credit_author_statement", "author_contributions")
FUNDING_KEYS = ("funding",)

_STATEMENT_KEYS = {
    "data_availability": ("data_availability",),
    "acknowledgments": ("acknowledgments", "acknowledgements"),
    "competing_interests": COMPETING_INTEREST_KEYS,
    "credit": CREDIT_KEYS,
    "funding": FUNDING_KEYS,
    "ai_declaration": AI_DECLARATION_KEYS,
}


def _first_text(paper_content: dict, keys) -> str:
    for key in keys:
        text = _as_text(paper_content.get(key), "\n\n").strip()
        if text:
            return text
    return ""


def _statements(paper_content: dict) -> dict:
    """Text of every back-matter statement block ("" when the paper has none)."""
    return {block: _first_text(paper_content, keys) for block, keys in _STATEMENT_KEYS.items()}


def _document_layout(guideline: dict) -> dict:
    """Where the back-matter blocks go, following ``manuscript_structure.sections``.

    Returns ``order`` (block names after the body), ``front_notation`` (True
    when the journal puts its Nomenclature before the Introduction),
    ``floats_at_end`` (tables/figures at the end of the manuscript rather than
    embedded after the body) and ``labels`` (heading text spelled as in the
    guideline, e.g. "Acknowledgements" vs "Acknowledgments").
    """
    ms = guideline.get("manuscript_structure") or {}
    raw_sections = [_as_text(s).strip() for s in _as_list(ms.get("sections"))]
    sections = [s.lower() for s in raw_sections]

    def position(block):
        for i, name in enumerate(sections):
            if name.startswith(_BLOCK_ALIASES[block]):
                return i
        return None

    floats_at_end = float_rules(guideline)["at_end"]
    back = ["notation", "credit", "data_availability", "funding", "acknowledgments"]
    back += ["competing_interests", "ai_declaration", "references"]
    order = back + ["tables", "figures"] if floats_at_end else ["tables", "figures"] + back
    anchors = {"credit": "acknowledgments", "funding": "acknowledgments"}
    anchors["ai_declaration"] = "references"
    floating = [b for b in anchors if position(b) is None]
    order = [b for b in order if b not in floating]

    intro = next((i for i, s in enumerate(sections) if s.startswith("introduction")), None)
    notation_pos = position("notation")
    front_notation = notation_pos is not None and intro is not None and notation_pos < intro
    if front_notation:
        order.remove("notation")

    listed = [b for b in order if position(b) is not None]
    slots = [i for i, b in enumerate(order) if position(b) is not None]
    for slot, block in zip(slots, sorted(listed, key=position), strict=True):
        order[slot] = block
    for block in [b for b in order if position(b) is None and b not in ("tables", "figures")]:
        if order.index(block) > order.index("references"):
            order.remove(block)
            order.insert(order.index("references"), block)
    for block in floating:
        order.insert(order.index(anchors[block]), block)

    labels = dict(_DEFAULT_LABELS)
    for block in ("notation", *_STATEMENT_BLOCKS, "references"):
        pos = position(block)
        if pos is not None:
            labels[block] = raw_sections[pos]
    return {
        "order": order,
        "front_notation": front_notation,
        "floats_at_end": floats_at_end,
        "labels": labels,
    }


def _labels(layout: dict, korean: bool = False) -> dict:
    """Heading labels: the guideline's spelling, or Korean for Korean manuscripts."""
    labels = {**ENGLISH_LABELS, **layout["labels"]}
    if korean:
        labels.update(KOREAN_LABELS)
    return labels


_REFERENCE_LABEL_RE = re.compile(
    r"^\s*(?:\[\d+\]|\d+[.)]|\d{1,3}(?=\s+[^\W\d_])|\[[^\W\d_]{1,4}\+?\d{2}[a-z]?\])\s"
)


def _reference_label_format(journal_key) -> str | None:
    """List label format ("[{n}] ", "{n}. ") of a numbered reference list, else None.

    Alphanumeric labels ("[KL22]") come from the entry itself, so they get None.
    """
    try:
        spec = style_for_journal(journal_key)
    except (UnknownJournalError, ValueError):
        return None
    return None if "{alpha}" in spec.label else spec.label or None


def _block_plain_text(block) -> str:
    """Plain text of a body block (for citation scanning)."""
    if block.kind == "para":
        items = [block.inlines]
    elif block.kind == "list":
        items = block.items
    else:
        return ""
    return " ".join("".join(i.text for i in inl if i.kind == "text") for inl in items)


def _check_figure_files(fig_entries, journal_key) -> None:
    """Warn about figure files that break the journal artwork rules."""
    from utils.figure_utils import FigureSpecWarning, check_figure_file

    for path, _caption in fig_entries:
        if path and os.path.isfile(path):
            for issue in check_figure_file(path, journal_key):
                warnings.warn(issue, FigureSpecWarning, stacklevel=3)


def _parse_margin(margin_str) -> float:
    """Return margin in inches parsed from a guideline margin string."""
    s = _as_text(margin_str).lower()
    if "1 inch" in s or "2.54" in s or "1in" in s:
        return 1.0
    match = re.search(r"([\d.]+)\s*(inch|in|cm|mm)", s)
    if match:
        try:
            val = float(match.group(1))
        except ValueError:
            return 1.0
        unit = match.group(2)
        if unit == "cm":
            return val / 2.54
        if unit == "mm":
            return val / 25.4
        return val
    return 1.0


def _line_spacing_value(spacing) -> float:
    """Line-spacing multiple for a guideline value ("single", "1.5", "double", 2)."""
    if isinstance(spacing, (int, float)) and not isinstance(spacing, bool):
        return float(spacing) if spacing > 0 else 2.0
    s = _as_text(spacing).strip().lower()
    if s.startswith("single"):
        return 1.0
    if s.startswith(("double", "two")):
        return 2.0
    if "half" in s:
        return 1.5
    match = re.match(r"(\d+(?:\.\d+)?)", s)
    if match and float(match.group(1)) > 0:
        return float(match.group(1))
    return 2.0


def _font_size(formatting: dict) -> float:
    size = formatting.get("font_size", 12)
    try:
        return float(size)
    except (TypeError, ValueError):
        match = re.match(r"\s*(\d+(?:\.\d+)?)", _as_text(size))
        return float(match.group(1)) if match else 12.0


def _apply_font(run, formatting: dict) -> None:
    run.font.name = _primary_font(formatting.get("font", "Times New Roman"))
    run.font.size = Pt(_font_size(formatting))
    if _contains_hangul(run.text):
        run._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), KOREAN_FONT)


def _set_spacing(paragraph, formatting: dict) -> None:
    paragraph.paragraph_format.line_spacing = _line_spacing_value(
        formatting.get("line_spacing", "double")
    )


class _WordContext:
    """Rendering state shared by the body helpers of one export."""

    def __init__(
        self, formatting: dict, numbers: EquationNumbers | None = None, equations="native"
    ):
        self.formatting = formatting
        self.numbers = numbers or EquationNumbers()
        self.equations = equations
        self.justified = _as_text(formatting.get("text_alignment")).lower().startswith("justif")
        indent = formatting.get("paragraph_indent")
        self.indent_in = (
            _parse_margin(indent) if indent and "first" in _as_text(indent).lower() else 0
        )
        self.text_width_in = 6.5
        self.warned: set = set()


def _style_plain_font(style, formatting: dict, size: float, bold, italic) -> None:
    """Give a built-in style the manuscript font, black, without theme fonts."""
    font = style.font
    font.name = formatting["font"]
    font.size = Pt(size)
    font.bold = bold
    font.italic = italic
    font.color.rgb = RGBColor(0, 0, 0)
    rfonts = style.element.get_or_add_rPr().get_or_add_rFonts()
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        rfonts.attrib.pop(qn(attr), None)
    rfonts.set(qn("w:eastAsia"), KOREAN_FONT)


def _setup_styles(doc, formatting: dict, rules: dict) -> None:
    """Normal, Title and Heading 1-4 styles following the guideline.

    Headings use Word's built-in Heading styles (navigation pane, outline view,
    table of contents) restyled to the manuscript font and the guideline's
    bold/italic rules.
    """
    size = _font_size(formatting)
    spacing = _line_spacing_value(formatting.get("line_spacing", "double"))
    normal = doc.styles["Normal"]
    normal.font.name = formatting["font"]
    normal.font.size = Pt(size)
    normal.element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), KOREAN_FONT)
    specs = {
        "Title": (size + 2, True, False),
        "Heading 1": (size, True, False),
        "Heading 2": (size, rules["l2_bold"], rules["l2_italic"]),
        "Heading 3": (size, rules["l3_bold"], rules["l3_italic"]),
        "Heading 4": (size, False, True),
    }
    for name, (sz, bold, italic) in specs.items():
        style = doc.styles[name]
        _style_plain_font(style, formatting, sz, bold, italic)
        pf = style.paragraph_format
        pf.line_spacing = spacing
        pf.space_before = Pt(12 if name in ("Heading 1", "Title") else 6)
        pf.space_after = Pt(0 if name != "Title" else 6)
        ppr = style.element.pPr
        if ppr is not None:
            for tag in ("w:pBdr",):
                child = ppr.find(qn(tag))
                if child is not None:
                    ppr.remove(child)
    doc.styles["Title"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER


def _upper_inlines(inlines):
    return [Inline(i.kind, i.text.upper(), i.style) if i.kind == "text" else i for i in inlines]


def _add_heading(doc, text: str, formatting: dict, level: int, rules: dict, ctx=None):
    """Heading paragraph in Word's ``Heading n`` style (n = 1-4)."""
    level = min(max(level, 1), 4)
    para = doc.add_paragraph(style=f"Heading {level}")
    para.alignment = WD_ALIGN_PARAGRAPH.LEFT
    inlines = parse_inline(text)
    if level == 1 and rules.get("upper", True):
        inlines = _upper_inlines(inlines)
    bold, italic = {
        1: (True, False),
        2: (rules.get("l2_bold", True), rules.get("l2_italic", False)),
        3: (rules.get("l3_bold", False), rules.get("l3_italic", True)),
        4: (False, True),
    }[level]
    _add_inlines(para, inlines, formatting, ctx, bold=bold, italic=italic)
    _set_spacing(para, formatting)
    return para


def _omml_element(latex: str, size: float, display: bool = False):
    element = parse_xml(latex_to_omml(latex, display=display))
    for rpr in element.iter(qn("w:rPr")):
        sz = OxmlElement("w:sz")
        sz.set(qn("w:val"), str(int(round(size * 2))))
        rpr.append(sz)
    return element


def _ref_text(item, ctx) -> str:
    number = ctx.numbers.lookup(item.text) if ctx is not None else None
    if number is None:
        if ctx is not None and item.text not in ctx.warned:
            ctx.warned.add(item.text)
            warnings.warn(f"Reference to unknown equation label {item.text!r}", stacklevel=4)
        return "(?)" if item.kind == "eqref" else "?"
    return f"({number})" if item.kind == "eqref" else str(number)


def _add_inlines(para, inlines, formatting: dict, ctx=None, bold=None, italic=None, size=None):
    """Append inline pieces as runs (text) and native OMML equations (math)."""
    size = size or _font_size(formatting)
    for item in inlines:
        if item.kind == "math":
            bare_script = item.text[:1] in ("^", "_")
            if getattr(ctx, "equations", "native") == "native" and not bare_script:
                try:
                    para._p.append(_omml_element(item.text, size))
                    continue
                except MathParseError:
                    pass
            _add_math_runs(para, item.text, formatting, size, item.style)
            continue
        elif item.kind in ("eqref", "ref"):
            text, style = _ref_text(item, ctx), item.style
        else:
            text, style = item.text, item.style
        run = para.add_run(text)
        _apply_font(run, formatting)
        run.font.size = Pt(size)
        if bold or "b" in style:
            run.bold = True
        elif bold is False:
            run.bold = False
        if italic or "i" in style:
            run.italic = True
        elif italic is False:
            run.italic = False
        if "sup" in style:
            run.font.superscript = True
        if "sub" in style:
            run.font.subscript = True


_MARKUP_TOKEN_RE = re.compile(r"<(/?)(i|b|sub|super)>|([^<]+)")


def _add_math_runs(para, latex: str, formatting: dict, size: float, style=frozenset()) -> None:
    """Inline math as text runs: italic variables, real sub/superscripts."""
    try:
        markup = latex_to_markup(latex)
    except MathParseError:
        markup = _xml_escape(latex_to_text(latex))
    active: list[str] = []
    for closing, tag, text in _MARKUP_TOKEN_RE.findall(markup):
        if tag:
            if closing and tag in active:
                active.remove(tag)
            elif not closing:
                active.append(tag)
            continue
        text = text.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
        run = para.add_run(text)
        _apply_font(run, formatting)
        run.font.size = Pt(size)
        run.italic = "i" in active or None
        run.bold = "b" in active or "b" in style or None
        if "sub" in active:
            run.font.subscript = True
        elif "super" in active:
            run.font.superscript = True


def _png_width_px(data: bytes) -> int:
    return struct.unpack(">I", data[16:20])[0]


def _fill_display_math(para, latex: str, formatting: dict, mode: str = "native") -> None:
    """Display equation in *para*: native OMML, else a mathtext image, else text.

    *mode* "image" skips OMML, "text" writes readable Unicode text only.
    """
    size = _font_size(formatting)
    if mode == "native":
        try:
            para._p.append(_omml_element(latex, size, display=True))
            return
        except MathParseError:
            pass
    if mode in ("native", "image"):
        try:
            images = [
                render_equation_image(mathtext_source(row), fontsize=size, dpi=600, fontset="stix")
                for row in math_rows(latex)
            ]
            for i, data in enumerate(images):
                run = para.add_run()
                if i:
                    run.add_break()
                run.add_picture(BytesIO(data), width=Inches(_png_width_px(data) / 600))
            return
        except Exception:
            pass
    _add_math_runs(para, latex, formatting, size)


def _add_equation(doc, block: Block, formatting: dict, ctx) -> None:
    """Centered display equation; numbered ones get a right-aligned "(n)"."""
    if block.number is None:
        para = doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _fill_display_math(para, block.latex, formatting, getattr(ctx, "equations", "native"))
        return
    width = ctx.text_width_in if ctx is not None else 6.5
    side = 0.7
    table = doc.add_table(rows=1, cols=3)
    table.autofit = False
    _set_borders(table, dict.fromkeys(("top", "left", "bottom", "right", "insideH", "insideV"), 0))
    widths = (side, max(1.0, width - 2 * side), side)
    for cell, w in zip(table.rows[0].cells, widths, strict=True):
        cell.width = Inches(w)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    middle = table.rows[0].cells[1].paragraphs[0]
    middle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _fill_display_math(middle, block.latex, formatting, getattr(ctx, "equations", "native"))
    number = table.rows[0].cells[2].paragraphs[0]
    number.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    _apply_font(number.add_run(f"({block.number})"), formatting)


def _new_list_numbering(doc, start: int, style: str):
    """A fresh numbering instance of the list *style* restarting at *start*."""
    try:
        style_ppr = doc.styles[style].element.pPr
        base_id = style_ppr.numPr.numId.val
        numbering = doc.part.numbering_part.numbering_definitions._numbering
        abstract_id = numbering.num_having_numId(base_id).abstractNumId.val
        num = numbering.add_num(abstract_id)
        num.add_lvlOverride(ilvl=0).add_startOverride(start)
        return num.numId
    except Exception:  # pragma: no cover - template without list numbering
        return None


def _add_list(doc, block: Block, formatting: dict, ctx) -> None:
    """List items in Word's "List Bullet"/"List Number" styles, "... 2"/"... 3" when nested."""
    running: dict[int, tuple] = {}
    for item, mark in zip(block.items, block.marks, strict=True):
        style = "List Bullet" if mark.number is None else "List Number"
        if mark.level:
            style += f" {min(mark.level + 1, 3)}"
        para = doc.add_paragraph(style=style)
        running = {level: run for level, run in running.items() if level <= mark.level}
        if mark.number is None:
            running.pop(mark.level, None)
        else:
            num_id, last = running.get(mark.level, (None, None))
            if last != mark.number - 1:
                num_id = _new_list_numbering(doc, mark.number, style)
            running[mark.level] = (num_id, mark.number)
            if num_id is not None:
                num_pr = para._p.get_or_add_pPr().get_or_add_numPr()
                num_pr.get_or_add_ilvl().val = 0
                num_pr.get_or_add_numId().val = num_id
        _add_inlines(para, item, formatting, ctx)
        _set_spacing(para, formatting)
        if ctx is not None and ctx.justified:
            para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def _add_paragraph(doc, block: Block, formatting: dict, ctx) -> None:
    para = doc.add_paragraph()
    _add_inlines(para, block.inlines, formatting, ctx)
    _set_spacing(para, formatting)
    if ctx is not None and ctx.justified:
        para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if ctx is not None and ctx.indent_in and not block.continuation:
        para.paragraph_format.first_line_indent = Inches(ctx.indent_in)


def _add_blocks(doc, text, formatting: dict, ctx, numbered: bool = True, after_block=None):
    """Render body text: paragraphs, lists and display equations."""
    for block in parse_blocks(_as_text(text, "\n\n"), ctx.numbers if numbered else None):
        if block.kind == "para":
            _add_paragraph(doc, block, formatting, ctx)
        elif block.kind == "list":
            _add_list(doc, block, formatting, ctx)
        else:
            _add_equation(doc, block, formatting, ctx)
        if after_block is not None:
            after_block(block)


_TBL_BORDER_SUCCESSORS = (
    "w:shd",
    "w:tblLayout",
    "w:tblCellMar",
    "w:tblLook",
    "w:tblCaption",
    "w:tblDescription",
    "w:tblPrChange",
)
_TC_BORDER_SUCCESSORS = (
    "w:shd",
    "w:noWrap",
    "w:tcMar",
    "w:textDirection",
    "w:tcFitText",
    "w:vAlign",
    "w:hideMark",
)


def _insert_in_order(parent, child, successors) -> None:
    """Insert *child* before the first existing successor (ECMA-376 order)."""
    for tag in successors:
        anchor = parent.find(qn(tag))
        if anchor is not None:
            anchor.addprevious(child)
            return
    parent.append(child)


def _border(element, name: str, on: bool, size: int = 4) -> None:
    b = element.find(qn(f"w:{name}"))
    if b is None:
        b = OxmlElement(f"w:{name}")
        element.append(b)
    if on:
        b.set(qn("w:val"), "single")
        b.set(qn("w:sz"), str(size))
        b.set(qn("w:space"), "0")
        b.set(qn("w:color"), "000000")
    else:
        b.set(qn("w:val"), "nil")


def _set_borders(table, values: dict, size: int = 4) -> None:
    tbl_xml = table._tbl
    tbl_pr = tbl_xml.tblPr if tbl_xml.tblPr is not None else tbl_xml._add_tblPr()
    borders = tbl_pr.find(qn("w:tblBorders"))
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        _insert_in_order(tbl_pr, borders, _TBL_BORDER_SUCCESSORS)
    for name in ("top", "left", "bottom", "right", "insideH", "insideV"):
        _border(borders, name, bool(values[name]), size)


def _cell_bottom_border(cell, size: int = 4) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        _insert_in_order(tc_pr, borders, _TC_BORDER_SUCCESSORS)
    _border(borders, "bottom", True, size)


def _table_no_vertical_borders(table, header: bool = False) -> None:
    """Horizontal rules only: top, below the header row and bottom (booktabs)."""
    _set_borders(
        table,
        {"top": 1, "bottom": 1, "insideH": 0, "left": 0, "right": 0, "insideV": 0},
        size=8,
    )
    if header and table.rows:
        for cell in table.rows[0].cells:
            _cell_bottom_border(cell)


def _table_full_borders(table) -> None:
    """Apply full grid borders to *table*."""
    _set_borders(table, dict.fromkeys(("top", "left", "bottom", "right", "insideH", "insideV"), 1))


def _keep_rows_whole(table, header: bool) -> None:
    """No row splits over a page break; the header row repeats on every page."""
    for i, row in enumerate(table.rows):
        tr_pr = row._tr.get_or_add_trPr()
        tr_pr.append(OxmlElement("w:cantSplit"))
        if header and i == 0:
            tr_pr.append(OxmlElement("w:tblHeader"))


def _write_cell(cell, text: str, formatting: dict, bold: bool = False, size_delta=-2, ctx=None):
    cell.text = ""
    p = cell.paragraphs[0]
    _add_inlines(
        p,
        parse_inline(text),
        formatting,
        ctx,
        bold=bold or None,
        size=_font_size(formatting) + size_delta,
    )
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER


def _add_caption(doc, text: str, formatting: dict, ctx=None, bold: bool = False) -> None:
    para = doc.add_paragraph()
    _add_inlines(para, parse_inline(text), formatting, ctx, bold=bold or None)
    _set_spacing(para, formatting)


def _insert_table(
    doc,
    tbl_info: dict,
    formatting: dict,
    no_vertical: bool,
    number: int = 0,
    caption_style=None,
    ctx=None,
    caption_below: bool = False,
) -> None:
    """Render one table dict (caption above, data, optional border style)."""
    caption, headers, rows = _table_parts(tbl_info)
    caption = float_caption("table", caption_style, number or 1, caption) if number else caption

    def add_caption():
        cap_para = doc.add_paragraph()
        _add_inlines(
            cap_para,
            parse_inline(caption),
            formatting,
            ctx,
            bold=True,
            size=_font_size(formatting) - 1,
        )
        _set_spacing(cap_para, formatting)
        cap_para.paragraph_format.keep_with_next = not caption_below

    if not caption_below:
        add_caption()
    if headers or rows:
        n_cols = len(headers) if headers else len(rows[0])
        table = doc.add_table(rows=(1 if headers else 0) + len(rows), cols=n_cols)
        table.style = "Table Grid"
        offset = 0
        if headers:
            for j, header in enumerate(headers):
                _write_cell(table.rows[0].cells[j], header, formatting, bold=True, ctx=ctx)
            offset = 1
        for i, row in enumerate(rows):
            for j, val in enumerate(row):
                _write_cell(table.rows[i + offset].cells[j], val, formatting, ctx=ctx)
        if no_vertical:
            _table_no_vertical_borders(table, header=bool(headers))
        else:
            _table_full_borders(table)
        _keep_rows_whole(table, header=bool(headers))
    for note in _table_notes(tbl_info):
        note_size = max(_font_size(formatting) - 3, 8)
        _add_inlines(doc.add_paragraph(), parse_inline(note), formatting, ctx, size=note_size)
    if caption_below:
        add_caption()
    doc.add_paragraph()


def _enable_line_numbers(section) -> None:
    """Continuous line numbering (reviewers cite line numbers)."""
    sect_pr = section._sectPr
    if sect_pr.find(qn("w:lnNumType")) is not None:
        return
    ln = OxmlElement("w:lnNumType")
    ln.set(qn("w:countBy"), "1")
    ln.set(qn("w:restart"), "continuous")
    anchor = None
    for tag in ("w:pgBorders", "w:paperSrc", "w:pgMar", "w:pgSz"):
        anchor = sect_pr.find(qn(tag))
        if anchor is not None:
            break
    if anchor is not None:
        anchor.addnext(ln)
    else:
        sect_pr.insert(0, ln)


def _add_page_number_footer(section, formatting: dict) -> None:
    """Centered ``PAGE`` field in the footer."""
    para = section.footer.paragraphs[0]
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        run = para.add_run()
        _apply_font(run, formatting)
        if kind:
            fld = OxmlElement("w:fldChar")
            fld.set(qn("w:fldCharType"), kind)
            run._r.append(fld)
        else:
            instr = OxmlElement("w:instrText")
            instr.set(qn("xml:space"), "preserve")
            instr.text = text
            run._r.append(instr)


def _picture_width(path: str, max_w: float, max_h: float):
    """Width (as a docx Length) that fits the image in ``max_w`` x ``max_h`` inches."""
    img = DocxImage.from_file(path)
    if not img.px_width or not img.px_height:
        return Inches(max_w)
    aspect = img.px_height / img.px_width
    width = max_w if max_w * aspect <= max_h else max_h / aspect
    return Inches(width)


def _add_author_block(doc, block, formatting: dict, letters: bool, korean: bool, ctx) -> None:
    """Author line with affiliation markers, affiliations, corresponding author, ORCID."""
    size = _font_size(formatting)
    if block.structured:
        para = doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for i, author in enumerate(block.authors):
            if i:
                _apply_font(para.add_run(", "), formatting)
            _apply_font(para.add_run(author.name), formatting)
            marks = block.author_markers(author, letters)
            if marks:
                sup = para.add_run(marks)
                _apply_font(sup, formatting)
                sup.font.superscript = True
        _set_spacing(para, formatting)
    elif block.plain:
        para = doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _apply_font(para.add_run(block.plain), formatting)
        _set_spacing(para, formatting)
    for idx, affiliation in enumerate(block.affiliations, 1):
        para = doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if block.show_affiliation_markers():
            sup = para.add_run(block.marker(idx, letters))
            _apply_font(sup, formatting)
            sup.font.superscript = True
        run = para.add_run(affiliation)
        _apply_font(run, formatting)
        run.italic = True
        run.font.size = Pt(size - 1)
    for note in (corresponding_note(block, korean), orcid_note(block)):
        if note:
            para = doc.add_paragraph()
            run = para.add_run(note)
            _apply_font(run, formatting)
            run.font.size = Pt(size - 1)


def _labelled_line(doc, label: str, text: str, formatting: dict, ctx) -> None:
    para = doc.add_paragraph()
    lab = para.add_run(f"{label}: ")
    lab.bold = True
    _apply_font(lab, formatting)
    _add_inlines(para, parse_inline(text), formatting, ctx)
    _set_spacing(para, formatting)


def _set_core_properties(doc, title: str, authors: str, keywords: str, guideline, korean):
    now = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0)
    props = doc.core_properties
    props.title = title[:255]
    props.author = authors[:255]
    props.last_modified_by = authors[:255]
    props.keywords = keywords[:255]
    props.subject = _as_text(guideline.get("journal_name") or guideline.get("name"))[:255]
    props.comments = ""
    props.category = "Manuscript"
    props.created = now
    props.modified = now
    props.revision = 1
    props.language = "ko-KR" if korean else "en-US"


def generate_word(
    paper_content: dict,
    journal_key: str,
    figures: list = None,
    output_dir: str = None,
    equations: str = "native",
) -> str:
    """Generate a Word .docx file from *paper_content* following the journal guidelines.

    Parameters
    ----------
    paper_content:
        Dict with keys: title, authors, affiliations, abstract, keywords, sections, tables,
        references, figure_captions, practical_applications, highlights,
        data_availability, acknowledgments, notation, conflict_of_interest,
        credit_statement / author_contributions, funding and ai_declaration
        (see :data:`_STATEMENT_KEYS` for accepted aliases).  Every key is optional;
        ``keywords``/``authors`` may be lists, ``references``/``highlights`` a
        newline-separated string.  ``authors`` may also be a list of dicts with
        ``name``, ``affiliations``, ``email``, ``orcid`` and ``corresponding``.
        Korean manuscripts may add ``title_en``, ``authors_en``,
        ``abstract_en`` and ``keywords_en`` (English front matter).  Body text
        supports the light markup of :mod:`utils.body_text` (lists, equations,
        ``*italic*``, ``**bold**``, ``^{sup}``, ``_{sub}``).
    journal_key:
        Key matching a file in guidelines/ (e.g. "asce_jse", "eng_structures");
        aliases accepted by :func:`utils.guidelines.resolve_journal_key` work too.
    figures:
        Optional list of paths to figure image files.  Missing or unreadable
        files are replaced by a visible placeholder; their captions are kept.
        Files that break the journal artwork rules (format, resolution) raise a
        :class:`utils.figure_utils.FigureSpecWarning`.
    output_dir:
        Directory in which to save the .docx file.  Defaults to
        outputs/papers/ inside the project root.
    equations:
        How LaTeX math is written: ``"native"`` (default) -- editable Word
        equations (OMML), numbered "(n)" at the right margin, with a rendered
        image for constructs outside the supported subset; ``"image"`` --
        display equations as images, inline math as Unicode text (for word
        processors without equation support); ``"text"`` -- Unicode text only.

    Returns
    -------
    str
        Absolute path to the saved .docx file.

    Raises
    ------
    utils.guidelines.UnknownJournalError
        If *journal_key* does not match any guideline.
    """
    paper_content = _check_content(paper_content)
    if equations not in ("native", "image", "text"):
        raise ValueError(f"equations must be 'native', 'image' or 'text', not {equations!r}")
    guideline = load_guideline(journal_key)
    output_dir = _resolve_output_dir(output_dir, DEFAULT_PAPERS_DIR)

    formatting = dict(guideline.get("formatting") or {})
    formatting["font"] = _primary_font(formatting.get("font"))
    fig_config = guideline.get("figures_tables") or {}
    features = _journal_features(guideline, journal_key)
    rules = _heading_rules(guideline)
    layout = _document_layout(guideline)
    placement = float_rules(guideline)
    front = front_matter(paper_content)
    korean = front["korean"]
    labels = _labels(layout, korean)
    letters = features["is_elsevier"]

    no_vertical_borders = "no vertical" in _as_text(fig_config.get("table_rules")).lower()
    table_caption_below = _as_text(fig_config.get("caption_position_table")).lower() == "below"

    doc = Document()

    section = doc.sections[0]
    page_size = _as_text(formatting.get("page_size", "US Letter"))
    if "A4" in page_size.upper():
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
    else:
        section.page_width = Inches(8.5)
        section.page_height = Inches(11)

    margin_str = _as_text(formatting.get("margins", "1 inch all sides"))
    margin_val = 1.0 if margin_str.lower() in ("standard", "") else _parse_margin(margin_str)
    section.top_margin = Inches(margin_val)
    section.bottom_margin = Inches(margin_val)
    section.left_margin = Inches(margin_val)
    section.right_margin = Inches(margin_val)
    usable_w = section.page_width.inches - 2 * margin_val
    usable_h = section.page_height.inches - 2 * margin_val

    if formatting.get("line_numbers"):
        _enable_line_numbers(section)
    if formatting.get("page_numbers"):
        _add_page_number_footer(section, formatting)

    _setup_styles(doc, formatting, rules)

    sections = _as_sections(paper_content.get("sections"))
    numberer = _HeadingNumberer(rules["numbered"], sections, rules["numbering"])
    numbers = EquationNumbers()
    for _level, _heading, content in _walk_sections(sections):
        numbers.scan(content)
    ctx = _WordContext(formatting, numbers, equations)
    ctx.text_width_in = usable_w

    def heading(text, level=1):
        return _add_heading(doc, text, formatting, level, rules, ctx)

    highlights = _highlight_items(paper_content.get("highlights"))
    if features["highlights"] and highlights:
        heading(labels["highlights"])
        for bullet in highlights:
            para = doc.add_paragraph(style="List Bullet")
            _add_inlines(para, parse_inline(bullet), formatting, ctx)
            _set_spacing(para, formatting)
        doc.add_paragraph()

    title_text = _as_text(front["title"]).strip() or "Untitled"
    title_para = doc.add_paragraph(style="Title")
    title_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _add_inlines(
        title_para,
        parse_inline(title_text),
        formatting,
        ctx,
        bold=True,
        size=_font_size(formatting) + 2,
    )
    _set_spacing(title_para, formatting)

    authors = author_block(paper_content.get("authors"), paper_content.get("affiliations"))
    _add_author_block(doc, authors, formatting, letters, korean, ctx)

    abstract = _as_text(front["abstract"], "\n\n")
    if abstract.strip():
        doc.add_paragraph()
        heading(labels["abstract"])
        _add_blocks(doc, abstract, formatting, ctx, numbered=False)

    keywords = _as_text(front["keywords"], "; ").strip()
    if keywords:
        _labelled_line(doc, labels["keywords"], keywords, formatting, ctx)

    english = front["english"]
    if english:
        doc.add_paragraph()
        en_title = _as_text(english["title"]).strip()
        if en_title:
            para = doc.add_paragraph()
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            _add_inlines(
                para,
                parse_inline(en_title),
                formatting,
                ctx,
                bold=True,
                size=_font_size(formatting) + 1,
            )
            _set_spacing(para, formatting)
        en_authors = author_block(english["authors"])
        if en_authors.names_text():
            para = doc.add_paragraph()
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            _apply_font(para.add_run(en_authors.names_text()), formatting)
        en_abstract = _as_text(english["abstract"], "\n\n")
        if en_abstract.strip():
            heading(ENGLISH_LABELS["abstract"])
            _add_blocks(doc, en_abstract, formatting, ctx, numbered=False)
        en_keywords = _as_text(english["keywords"], "; ").strip()
        if en_keywords:
            _labelled_line(doc, ENGLISH_LABELS["keywords"], en_keywords, formatting, ctx)

    practical = _as_text(paper_content.get("practical_applications"), "\n\n")
    if features["practical_applications"] and practical.strip():
        doc.add_paragraph()
        heading(labels["practical_applications"])
        _add_blocks(doc, practical, formatting, ctx, numbered=False)

    notation = _notation_entries(paper_content.get("notation"))

    def add_notation():
        doc.add_paragraph()
        heading(labels["notation"])
        tbl = doc.add_table(rows=len(notation), cols=2)
        tbl.style = "Table Grid"
        for i, (symbol, definition) in enumerate(notation):
            for cell, text in zip(tbl.rows[i].cells, (symbol, definition), strict=True):
                cell.text = ""
                _add_inlines(cell.paragraphs[0], parse_inline(text), formatting, ctx)
        if no_vertical_borders:
            _table_no_vertical_borders(tbl)
        doc.add_paragraph()

    if layout["front_notation"] and notation:
        add_notation()

    tables_data = [t for t in _as_list(paper_content.get("tables")) if isinstance(t, dict)]
    figures = review_figures(paper_content, figures, output_dir)
    fig_entries = _figure_entries(figures, paper_content.get("figure_captions"))
    _check_figure_files(fig_entries, journal_key)
    references = _as_items(paper_content.get("references"))
    at_end = layout["floats_at_end"]
    placed = set()
    cap_style = fig_config.get("figure_caption_style", "Fig. {n}. {desc}")
    max_w = max(1.0, min(5.5, usable_w))
    max_h = max(1.0, usable_h - 1.5)

    def figure_caption(n):
        fig_path, custom_caption = fig_entries[n - 1]
        return float_caption("figure", cap_style, n, custom_caption, fig_path)

    def render_table(n):
        _insert_table(
            doc,
            tables_data[n - 1],
            formatting,
            no_vertical_borders,
            number=n,
            caption_style=fig_config.get("table_caption_style"),
            ctx=ctx,
            caption_below=table_caption_below,
        )

    def render_figure(n):
        fig_path, _custom = fig_entries[n - 1]
        if fig_path:
            fig_para = doc.add_paragraph()
            fig_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            name = os.path.basename(fig_path)
            if os.path.isfile(fig_path):
                try:
                    from utils.figure_utils import raster_twin

                    image = raster_twin(fig_path)
                    width = _picture_width(image, max_w, max_h)
                    fig_para.add_run().add_picture(image, width=width)
                except Exception:
                    fig_para.add_run(f"[Figure {n}: {name} could not be embedded]")
            else:
                fig_para.add_run(f"[Figure {n}: {name} not found]")
            _set_spacing(fig_para, formatting)
            fig_para.paragraph_format.keep_with_next = True
        _add_caption(doc, figure_caption(n), formatting, ctx)

    def place_cited(block):
        if not placement["near_citation"]:
            return
        text = _block_plain_text(block)
        for kind, n in cited_floats(text):
            if (kind, n) in placed:
                continue
            if kind == "table" and 1 <= n <= len(tables_data):
                placed.add((kind, n))
                render_table(n)
            elif kind == "figure" and 1 <= n <= len(fig_entries):
                placed.add((kind, n))
                render_figure(n)

    for level, heading_text, body_text in _walk_sections(sections):
        if level == 1:
            doc.add_paragraph()
        if heading_text:
            heading(numberer.label(level, heading_text), level)
        if body_text.strip():
            _add_blocks(doc, body_text, formatting, ctx, after_block=place_cited)

    def add_tables():
        remaining = [n for n in range(1, len(tables_data) + 1) if ("table", n) not in placed]
        if not remaining:
            return
        if at_end:
            doc.add_page_break()
            heading(labels["tables"])
        for i, n in enumerate(remaining):
            if at_end and placement["separate_pages"] and i:
                doc.add_page_break()
            render_table(n)

    def add_figures():
        remaining = [n for n in range(1, len(fig_entries) + 1) if ("figure", n) not in placed]
        if not remaining:
            return
        if at_end and placement["caption_list"]:
            doc.add_page_break()
            heading(labels["figure_captions"])
            for n in range(1, len(fig_entries) + 1):
                _add_caption(doc, figure_caption(n), formatting, ctx)
        if at_end:
            doc.add_page_break()
            heading(labels["figures"])
        for i, n in enumerate(remaining):
            if at_end and placement["separate_pages"] and i:
                doc.add_page_break()
            render_figure(n)

    def add_statement(block):
        def render():
            doc.add_paragraph()
            heading(labels[block])
            _add_blocks(doc, statements[block], formatting, ctx, numbered=False)

        return render

    def add_references():
        doc.add_page_break()
        heading(labels["references"])
        label_format = _reference_label_format(journal_key)
        for n, ref in enumerate(references, 1):
            ref_para = doc.add_paragraph()
            ref_para.paragraph_format.left_indent = Inches(0.4)
            ref_para.paragraph_format.first_line_indent = Inches(-0.4)
            if label_format and not _REFERENCE_LABEL_RE.match(ref):
                _apply_font(ref_para.add_run(label_format.format(n=n)), formatting)
            for chunk, style in reference_runs(ref, journal_key):
                ref_run = ref_para.add_run(chunk)
                _apply_font(ref_run, formatting)
                if "i" in style:
                    ref_run.italic = True
                if "b" in style:
                    ref_run.bold = True
            _set_spacing(ref_para, formatting)

    statements = _statements(paper_content)
    blocks = {
        "notation": (add_notation, bool(notation) and not layout["front_notation"]),
        **{block: (add_statement(block), bool(statements[block])) for block in _STATEMENT_BLOCKS},
        "references": (add_references, bool(references)),
        "tables": (add_tables, bool(tables_data)),
        "figures": (add_figures, bool(fig_entries)),
    }
    for block in layout["order"]:
        render, present = blocks[block]
        if present:
            render()

    _set_core_properties(
        doc,
        plain_text(title_text),
        authors.names_text(),
        plain_text(keywords),
        guideline,
        korean,
    )
    output_path = os.path.join(output_dir, f"{_output_stem(paper_content, journal_key)}.docx")
    doc.save(output_path)
    return output_path
