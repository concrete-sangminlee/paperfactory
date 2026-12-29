"""Document-level helpers shared by the Word, PDF and LaTeX generators.

* structured authors with affiliations, e-mail, ORCID and a corresponding
  author (:func:`author_block`), backward compatible with a plain string;
* bilingual front matter for Korean manuscripts -- Korean title/abstract/
  keywords plus an English title/abstract/keywords block -- and Korean
  section labels (:func:`front_matter`, :data:`KOREAN_LABELS`);
* captions rebuilt from the journal caption style and the float's position
  (:func:`float_caption`), so .docx, .pdf and .tex number floats alike;
* float placement rules (:func:`float_rules`);
* collision-free output file stems (:func:`output_stem`).
"""

from __future__ import annotations

import hashlib
import os
import re
import unicodedata
import warnings
from dataclasses import dataclass, field

__all__ = [
    "KOREAN_LABELS",
    "AuthorBlock",
    "author_block",
    "float_caption",
    "float_rules",
    "front_matter",
    "is_korean_paper",
    "output_stem",
]

_HANGUL_RE = re.compile("[ᄀ-ᇿ㄰-㆏ꥠ-꥿가-힯ힰ-퟿]")


def _text(value, sep: str = ", ") -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return _text(value.get("name", list(value.values())), sep)
    if isinstance(value, (list, tuple)):
        return sep.join(t for t in (_text(v, sep).strip() for v in value) if t)
    return str(value)


def _hangul(text) -> bool:
    return bool(_HANGUL_RE.search(_text(text, " ")))


@dataclass
class Author:
    name: str
    affiliations: list = field(default_factory=list)
    email: str = ""
    orcid: str = ""
    corresponding: bool = False


@dataclass
class AuthorBlock:
    """Normalised author information of a paper.

    ``structured`` is False for the historical plain-string form, which the
    generators print unchanged on one line.
    """

    authors: list
    affiliations: list
    structured: bool
    plain: str = ""

    @property
    def names(self) -> list[str]:
        return [a.name for a in self.authors]

    def names_text(self) -> str:
        return ", ".join(self.names) if self.structured else self.plain

    @property
    def corresponding(self) -> list:
        return [a for a in self.authors if a.corresponding]

    def marker(self, index: int, letters: bool) -> str:
        """Affiliation marker for 1-based *index*: "a", "b", ... or "1", "2", ..."""
        if not letters:
            return str(index)
        out, n = "", index
        while n:
            n, rem = divmod(n - 1, 26)
            out = chr(97 + rem) + out
        return out

    def author_markers(self, author: Author, letters: bool) -> str:
        """Superscript text after an author name, e.g. "a,b,*"."""
        marks = []
        if self.show_affiliation_markers():
            marks = [self.marker(i, letters) for i in author.affiliations]
        if author.corresponding:
            marks.append("*")
        return ",".join(marks)

    def show_affiliation_markers(self) -> bool:
        return self.structured and len(self.affiliations) > 1


def _orcid(value) -> str:
    text = _text(value).strip()
    match = re.search(r"\d{4}-\d{4}-\d{4}-\d{3}[\dX]", text)
    return match.group() if match else text


def author_block(authors, affiliations=None) -> AuthorBlock:
    """Normalise ``paper_content["authors"]`` (+ optional ``affiliations``).

    Accepts a string ("A, B"), a list of names, or a list of dicts with
    ``name``, ``affiliation``/``affiliations`` (strings, or 1-based indices /
    keys into the top-level *affiliations* list or dict), ``email``, ``orcid``
    and ``corresponding`` (bool).
    """
    if isinstance(affiliations, str):
        affiliations = affiliations.splitlines()
    if isinstance(affiliations, dict):
        aff_keys = [str(k) for k in affiliations]
        aff_list = [_text(v).strip() for v in affiliations.values()]
    else:
        aff_list = [_text(a).strip() for a in (affiliations or []) if _text(a).strip()]
        aff_keys = []
    if isinstance(authors, dict):
        authors = [authors]
    if authors is None or isinstance(authors, str) or not any(isinstance(a, dict) for a in authors):
        plain = _text(authors).strip()
        if isinstance(authors, (list, tuple)):
            people = [Author(_text(a).strip()) for a in authors if _text(a).strip()]
        else:
            people = []
        block = AuthorBlock(people, aff_list, structured=False, plain=plain)
        for person in people:
            person.affiliations = list(range(1, len(aff_list) + 1)) if len(aff_list) == 1 else []
        return block

    resolved: list[str] = list(aff_list)
    people = []
    for raw in authors:
        if not isinstance(raw, dict):
            name = _text(raw).strip()
            if name:
                people.append(Author(name))
            continue
        name = _text(raw.get("name") or raw.get("full_name")).strip()
        if not name:
            continue
        affs = raw.get("affiliations", raw.get("affiliation"))
        if affs is None:
            affs = []
        elif not isinstance(affs, (list, tuple)):
            affs = [affs]
        indices = []
        for aff in affs:
            if isinstance(aff, bool):
                continue
            if isinstance(aff, int):
                if not 1 <= aff <= len(aff_list):
                    continue
                idx = aff
            elif str(aff) in aff_keys:
                idx = aff_keys.index(str(aff)) + 1
            else:
                text = _text(aff).strip()
                if not text:
                    continue
                if text not in resolved:
                    resolved.append(text)
                idx = resolved.index(text) + 1
            if idx not in indices:
                indices.append(idx)
        corresponding = raw.get("corresponding", raw.get("corresponding_author", False))
        people.append(
            Author(
                name=name,
                affiliations=indices,
                email=_text(raw.get("email")).strip(),
                orcid=_orcid(raw.get("orcid")),
                corresponding=bool(corresponding) and str(corresponding).lower() != "false",
            )
        )
    order: list[int] = []
    for person in people:
        for idx in person.affiliations:
            if idx not in order:
                order.append(idx)
    order += [i for i in range(1, len(resolved) + 1) if i not in order]
    renumber = {old: new for new, old in enumerate(order, 1)}
    for person in people:
        person.affiliations = [renumber[i] for i in person.affiliations]
    return AuthorBlock(people, [resolved[i - 1] for i in order], structured=True)


def corresponding_note(block: AuthorBlock, korean: bool = False) -> str:
    """ "* Corresponding author. E-mail address: x (Name)." ("" when none flagged)."""
    people = block.corresponding
    if not people:
        return ""
    parts = []
    for person in people:
        if person.email:
            parts.append(f"{person.email} ({person.name})")
    label = "교신저자" if korean else "Corresponding author"
    if not parts:
        return f"* {label}: {', '.join(p.name for p in people)}."
    mail = "E-mail" if korean else ("E-mail address" if len(parts) == 1 else "E-mail addresses")
    return f"* {label}. {mail}: {'; '.join(parts)}."


def orcid_note(block: AuthorBlock) -> str:
    ids = [f"{a.name} (https://orcid.org/{a.orcid})" for a in block.authors if a.orcid]
    return ("ORCID: " + "; ".join(ids)) if ids else ""


KOREAN_LABELS = {
    "abstract": "초록",
    "keywords": "핵심용어",
    "highlights": "연구 하이라이트",
    "practical_applications": "실무 적용",
    "notation": "기호",
    "data_availability": "데이터 가용성",
    "acknowledgments": "감사의 글",
    "competing_interests": "이해상충",
    "credit": "저자 기여",
    "funding": "연구비 지원",
    "ai_declaration": "생성형 AI 사용 고지",
    "references": "참고문헌",
    "tables": "표",
    "figures": "그림",
    "figure_captions": "그림 목록",
    "corresponding": "교신저자",
}
ENGLISH_LABELS = {
    "abstract": "Abstract",
    "keywords": "Keywords",
    "highlights": "Highlights",
    "practical_applications": "Practical Applications",
    "figure_captions": "Figure Captions",
}


def is_korean_paper(paper_content: dict) -> bool:
    """True when the manuscript text is Korean.

    ``paper_content["language"]`` ("ko"/"korean"/"한국어" or "en") decides when
    given; otherwise Hangul in the title, ``title_ko``, abstract or section
    headings makes the paper Korean.
    """
    lang = _text(paper_content.get("language")).strip().lower()
    if lang:
        return lang.startswith(("ko", "kr", "한국"))
    if paper_content.get("title_ko") or paper_content.get("abstract_ko"):
        return True
    sections = paper_content.get("sections") or []
    headings = [s.get("heading") for s in sections if isinstance(s, dict)]
    return any(
        _hangul(v) for v in (paper_content.get("title"), paper_content.get("abstract"), headings)
    )


def front_matter(paper_content: dict) -> dict:
    """Title/abstract/keywords in the manuscript language, plus the English block.

    Returns ``{"korean": bool, "title", "abstract", "keywords",
    "english": {"title", "authors", "abstract", "keywords"} | None}``.  For a
    Korean paper the primary block comes from ``title_ko``/``abstract_ko``/
    ``keywords_ko`` (falling back to ``title``/``abstract``/``keywords``) and
    the English block from ``title_en``/``authors_en``/``abstract_en``/
    ``keywords_en`` or a nested ``english`` dict; when ``*_ko`` fields are used,
    non-Korean ``title``/``abstract``/``keywords`` count as the English ones.
    English papers return ``english=None``.
    """
    korean = is_korean_paper(paper_content)
    nested = paper_content.get("english") if isinstance(paper_content.get("english"), dict) else {}

    def pick(field_name):
        ko = paper_content.get(f"{field_name}_ko")
        main = paper_content.get(field_name)
        en = paper_content.get(f"{field_name}_en") or nested.get(field_name)
        if korean and ko:
            primary = ko
            if not en and main and not _hangul(main):
                en = main
        else:
            primary = main
        return primary, en

    title, title_en = pick("title")
    abstract, abstract_en = pick("abstract")
    keywords, keywords_en = pick("keywords")
    authors_en = paper_content.get("authors_en") or nested.get("authors")
    english = None
    if korean and any(v for v in (title_en, abstract_en, keywords_en)):
        english = {
            "title": title_en,
            "authors": authors_en,
            "abstract": abstract_en,
            "keywords": keywords_en,
        }
    return {
        "korean": korean,
        "title": title,
        "abstract": abstract,
        "keywords": keywords,
        "english": english,
    }


ROMAN_NUMERALS = (
    "I II III IV V VI VII VIII IX X XI XII XIII XIV XV XVI XVII XVIII XIX XX "
    "XXI XXII XXIII XXIV XXV XXVI XXVII XXVIII XXIX XXX"
).split()
ROMAN = f"(?:{'|'.join(sorted(ROMAN_NUMERALS, key=len, reverse=True))})(?![\\w])"
_ROMAN_LABEL_RE = re.compile(rf"(?:Table|TABLE)\.?[\s~]+{ROMAN}")
_ROMAN_TABLES_RE = re.compile(
    rf"\b(?:Tables?|TABLES?)\.?[\s~]+{ROMAN}(?:(?:,\s*(?:and\s+)?|\s+(?:and|to|through)\s+|\s*[-–—&]\s*){ROMAN})*"
)


STANDARDS_BODIES = (
    "AASHTO|ACI|AIJ|AISC|AISI|API|ASCE|ASTM|ATC|AS|AWS|BS|CSA|DIN|EN|FEMA|GB|IBC|ISO|JGJ|JIS|KBC|KCS"
    "|KDS|KS|NEHRP|NIST|NZS|TMS|UBC"
)
STANDARD = (
    rf"(?<![A-Za-z])(?:(?:{STANDARDS_BODIES})(?:[/ ][A-Z]+)*[\s-]+(?:[A-Z]{{1,3}}[\s-]?)?"
    r"\d(?:[\w./:-]*\w)?(?:\s+\d(?:[\w./:-]*\w)?)*"
    r"|[A-Z]{2,}(?:[/ ][A-Z]+)* \d{3}(?:[\w./:-]*\w)?|Eurocode(?:\s+\d)?)"
)
OTHER_PAPER_RE = re.compile(
    rf"\s+(?:of|in|from)\s+(?:\[\d|Refs?\b|(?:the\s+)?{STANDARD}|"
    r"[^\W\d_][\w'’-]+(?:\s+et\s+al\b|(?:\s+and\s+[A-Z][\w'’-]+)?,?\s*[(\[]\d))"
)


def arabic_table_numbers(text: str) -> str:
    """Write "Table II" and "Tables I and III" as "Table 2" and "Tables 1 and 3"."""

    def arabic(match: re.Match) -> str:
        return str(ROMAN_NUMERALS.index(match.group()) + 1)

    return _ROMAN_TABLES_RE.sub(lambda m: re.sub(rf"\b{ROMAN}", arabic, m.group()), text)


def roman(number: int) -> str:
    """Upper-case Roman numeral; numbers above 30 stay Arabic."""
    return ROMAN_NUMERALS[number - 1] if 0 < number <= len(ROMAN_NUMERALS) else str(number)


_FIG_LABEL_RE = re.compile(
    r"^\s*(?:fig(?:ure)?s?\.?|그림)\s*(\d+)(?-i:[a-z])?(?=[\s.:—–|-]|$)\s*(?:[.:—–|-]\s*)?",
    re.IGNORECASE,
)
_TAB_LABEL_RE = re.compile(
    r"^\s*(?:tables?\.?|표)\s*(\d+)(?-i:[a-z])?(?=[\s.:—–|-]|$)\s*(?:[.:—–|-]\s*)?",
    re.IGNORECASE,
)
_FIG_STEM_PREFIX_RE = re.compile(
    r"^(?:fig(?:ure)?|tab(?:le)?)(?:[\s_-]*\d+[a-z]?)?(?:[\s_-]+|$)", re.IGNORECASE
)
_CAPTION_PREFIX_RE = re.compile(r"^(.*?\{n\}[^\w\s{]*\s*)")


def _arabic_label(caption: str | None, kind: str) -> str:
    caption = caption or ""
    match = _ROMAN_LABEL_RE.match(caption.lstrip()) if kind == "table" else None
    if not match:
        return caption
    return arabic_table_numbers(match.group()) + caption.lstrip()[match.end() :]


def strip_caption_label(caption: str, kind: str = "figure") -> str:
    """Drop a manual "Fig. 1." / "Table 2." / "그림 1." prefix from a caption."""
    pattern = _TAB_LABEL_RE if kind == "table" else _FIG_LABEL_RE
    return pattern.sub("", _arabic_label(caption, kind), count=1).strip()


def caption_label_number(caption: str, kind: str = "figure") -> int | None:
    pattern = _TAB_LABEL_RE if kind == "table" else _FIG_LABEL_RE
    match = pattern.match(_arabic_label(caption, kind))
    return int(match.group(1)) if match else None


def describe_figure(path) -> str:
    """Human-readable description derived from a figure file name.

    ``outputs/figures/fig_1_model_comparison.png`` -> ``"Model comparison"``.
    """
    if not path:
        return ""
    stem = os.path.splitext(os.path.basename(os.fspath(path)))[0]
    stem = _FIG_STEM_PREFIX_RE.sub("", stem)
    text = re.sub(r"\s+", " ", re.sub(r"[_-]+", " ", stem)).strip()
    return text[:1].upper() + text[1:]


def default_caption(style, number: int, desc: str = "") -> str:
    """Build a caption from a guideline style such as ``"Fig. {n}. Description."``.

    Guideline styles describe the caption *format*; the trailing example text
    ("Description.", "Caption text in sentence case.") must not leak into the
    manuscript, so only the label prefix up to ``{n}`` and its punctuation is
    kept.  An explicit ``{desc}`` placeholder is honoured when present.
    """
    style = _text(style) or "Fig. {n}. {desc}"
    printed = roman(number) if "{roman}" in style else str(number)
    style = style.replace("{roman}", "{n}")
    if "{n}" not in style:
        style = "Fig. {n}. {desc}"
    if "{desc}" in style:
        return style.replace("{n}", printed).replace("{desc}", desc).strip()
    match = _CAPTION_PREFIX_RE.match(style)
    prefix = match.group(1).replace("{n}", printed)
    if not desc:
        return prefix.rstrip().rstrip("—–-:").rstrip()
    if style.rstrip().endswith(".") and not desc.endswith((".", "?", "!")):
        desc += "."
    return prefix + desc


def caption_parts(style, kind: str = "figure") -> tuple[str, str]:
    """``(label word, separator)`` of a caption style: ("Fig.", ". "), ("Table", " ")."""
    style = _text(style) or ("Table {n}. {desc}" if kind == "table" else "Fig. {n}. {desc}")
    style = style.replace("{roman}", "{n}")
    if "{n}" not in style:
        style = "Table {n}. " if kind == "table" else "Fig. {n}. "
    word = style.split("{n}", 1)[0].strip()
    match = _CAPTION_PREFIX_RE.match(style)
    sep = match.group(1).split("{n}", 1)[1] if match else ". "
    return word, sep or " "


def float_caption(kind: str, style, number: int, caption: str = "", path=None) -> str:
    """Caption text for float *number* following the journal *style*.

    A label the author typed ("Table 2. ...") is replaced by the label for the
    float's actual position, so all three output formats number floats the
    same way; a differing typed number triggers a warning.
    """
    caption = (caption or "").strip()
    typed = caption_label_number(caption, kind)
    if typed is not None and typed != number:
        warnings.warn(
            f"{kind.title()} caption labelled {typed} is {kind} {number} by position; "
            f"renumbered to {number}: {caption[:60]!r}",
            stacklevel=3,
        )
    desc = strip_caption_label(caption, kind) if caption else describe_figure(path)
    default = "Table {n}. {desc}" if kind == "table" else "Fig. {n}. {desc}"
    return default_caption(style or default, number, desc)


def float_rules(guideline: dict) -> dict:
    """Interpret ``figures_tables`` placement rules.

    * ``near_citation``: embed each float after the paragraph that first cites
      it ("embedded in text near first citation", MDPI; "In the text", Techno-Press;
      conferences without a placement rule, whose papers print floats in the body);
    * ``at_end``: remaining floats follow the references instead of the body
      (also when the guideline states no placement);
    * ``separate_pages``: one float per page ("each on separate page", ASCE/ACI);
    * ``caption_list``: list all figure captions on a page of their own
      ("listed on separate page", ACI; "listed/provided in separate file").
    """
    ft = guideline.get("figures_tables") or {}
    placement = _text(ft.get("placement")).lower()
    caption_pos = _text(ft.get("caption_position_figure")).lower()
    near = placement.startswith("in the text") or ("near" in placement and "citation" in placement)
    near = near or (not placement and guideline.get("venue_type") == "conference")
    return {
        "near_citation": near,
        "at_end": not near
        and ("end" in placement or "separate" in placement or "embedded" not in placement),
        "separate_pages": "separate page" in placement,
        "caption_list": "listed" in caption_pos
        or ("separate" in caption_pos and "caption" not in placement),
    }


def output_stem(title, journal_key: str, ascii_only: bool = False, max_len: int = 50) -> str:
    """``<title>_<journal>`` file stem that never collides for different titles.

    The readable part keeps word characters (ASCII letters only with
    *ascii_only*: BibTeX cannot open non-ASCII file names).  When that loses
    information -- the title was truncated to *max_len* characters, or
    non-Latin characters (e.g. a Korean title) were dropped -- a short stable
    hash of the full title is appended, so two different papers never share
    an output file.
    """
    title = _text(title).strip()
    readable = re.sub(r"[^\w\s-]", "", title)
    lossy = False
    if ascii_only:
        folded = re.sub(r"[\u0300-\u036f]", "", unicodedata.normalize("NFKD", readable))
        lossy = any(c.isalnum() and not c.isascii() for c in folded)
        readable = folded.encode("ascii", "ignore").decode("ascii")
    if len(readable.strip()) > max_len:
        lossy = True
    readable = re.sub(r"\s+", "_", readable[:max_len].strip()).strip("_-")
    readable = re.sub(r"_+", "_", readable)
    if lossy:
        digest = hashlib.sha1(title.encode("utf-8")).hexdigest()[:6]
        readable = f"{readable or 'paper'}_{digest}"
    return f"{readable or 'paper'}_{journal_key}"
