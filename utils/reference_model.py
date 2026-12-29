"""Structured reference model and the single reference-string parser.

Every reference tool in PaperFactory (style conversion, journal formatting,
validation, BibTeX import/export, LaTeX export, Crossref verification) works
on the same :class:`Reference` record, produced from a free-text reference
by :func:`parse_reference` or from a BibTeX entry by
:func:`reference_from_bibtex`.

The parser understands the layouts used by the bundled journal guidelines:

* Elsevier numbered with titles --
  ``[1] F. Bre, J.M. Gimenez, Title, Energy Build. 158 (2018) 1429-1441.``
  (also ``X. Name et al.`` author blocks, books and standards);
* Elsevier Vancouver / Wiley -- ``Mangalathu S, Jeon J-S. Title. Eng Struct 2018;160:85–94.``;
* Elsevier Harvard -- ``Davenport, A.G., 1961. Title. Proc. Inst. Civ. Eng. 19, 449–472.``;
* APA / KSCE -- ``Lee, J., & Kim, D.-G. (2026). Title. Journal, 30(6), Article 100503.``;
* ASCE -- ``Beskos, D. E. 1987. "Title." Appl. Mech. Rev., 40 (1), 1-23.``;
* ACI (numbered and parenthetical) -- ``Bentz, E. C.; Vecchio, F. J.; and
  Collins, M. P., “Title,” ACI Structural Journal, V. 103, No. 4, July-Aug. 2006,
  pp. 614-624.``;
* MDPI -- ``Zhou, Y.; Liu, X. Title. Buildings 2024, 14, 1604.``

A reference that cannot be parsed confidently has ``parsed=False``; renderers
then keep its text unchanged instead of rewriting it.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field, replace

from utils.reference_utils import (
    _DOI_SPAN_RE,
    _URL_RE,
    extract_doi,
    extract_year,
    strip_numbering,
)
from utils.rich_text import strip_markup

__all__ = [
    "REFERENCE_TYPES",
    "Author",
    "Reference",
    "cite_key",
    "expand_page_range",
    "parse_reference",
    "parse_references",
    "reference_from_bibtex",
    "reference_from_fields",
    "to_bibtex",
]

REFERENCE_TYPES = (
    "article",
    "book",
    "chapter",
    "conference",
    "standard",
    "report",
    "thesis",
    "web",
    "misc",
)


def initial_tokens(given: str) -> list[str]:
    """Initials of a given name as tokens: 'J.M.' -> ['J', 'M'], 'L.-S.' -> ['L', '-S'].

    Accepts initials with or without periods ('DM', 'K-J'), spaced initials
    ('D. E.') and full given names ('Juan Manuel' -> ['J', 'M'],
    'Lee-Sun' -> ['L', '-S']).  Short abbreviations written with a period
    ('Th.') are kept as they are.
    """
    text = str(given or "").strip()
    if not text:
        return []
    if re.fullmatch(r"[A-Z](?:-?[A-Z]){0,5}", text):
        return [("-" if m.group(1) else "") + m.group(2) for m in re.finditer(r"(-)?([A-Z])", text)]
    tokens = []
    for word in text.split():
        for k, piece in enumerate(p for p in word.split("-") if p):
            hyphen = "-" if k else ""
            groups = re.fullmatch(r"(?:[^\W\d_][a-z]{0,2}\.)+", piece)
            if groups:
                for g in re.findall(r"([^\W\d_][a-z]{0,2})\.", piece):
                    tokens.append(hyphen + g[0].upper() + g[1:])
                    hyphen = ""
                continue
            letters = [c for c in piece if c.isalpha()]
            if letters:
                tokens.append(hyphen + letters[0].upper())
    return tokens


def format_initials(given: str, dots: bool = True, space: bool = False) -> str:
    """Render initials: 'J.M.' (dots), 'J. M.' (dots, space) or 'JM' (no dots).

    A hyphenated given name keeps its hyphen ('L.-S.', 'L-S').
    """
    tokens = initial_tokens(given)
    out = ""
    for i, tok in enumerate(tokens):
        hyphen = tok.startswith("-")
        letter = tok.lstrip("-")
        piece = letter + ("." if dots else "")
        if hyphen:
            out += "-" + piece
        elif i and space and dots:
            out += " " + piece
        else:
            out += piece
    return out


@dataclass
class Author:
    """One author: a person (``family`` + ``given``) or a ``literal`` name."""

    family: str = ""
    given: str = ""
    literal: str = ""
    suffix: str = ""

    @property
    def name(self) -> str:
        """Family name (or literal) used for sorting and in-text citations."""
        return self.literal or self.family

    def initials(self, dots: bool = True, space: bool = False) -> str:
        return format_initials(self.given, dots=dots, space=space)

    def to_dict(self) -> dict:
        if self.literal:
            return {"literal": self.literal}
        out = {"family": self.family, "given": self.given}
        if self.suffix:
            out["suffix"] = self.suffix
        return out


@dataclass
class Reference:
    """A structured bibliographic reference.

    ``pages`` is a page range with a plain hyphen and the full last page
    ("1429-1441", never the Vancouver short form "105-12"); a single article
    number ("105027", "e2430") goes to ``article_number``; a page count
    ("624 pp.") to ``extent``.  ``container`` is the journal, book or
    proceedings name as written; ``journal_abbrev`` an explicit abbreviation
    when one is known.  ``doi`` is bare (``10.xxxx/...``).
    """

    type: str = "article"
    authors: list[Author] = field(default_factory=list)
    et_al: bool = False
    editors: list[Author] = field(default_factory=list)
    title: str = ""
    container: str = ""
    journal_abbrev: str = ""
    volume: str = ""
    issue: str = ""
    pages: str = ""
    article_number: str = ""
    extent: str = ""
    year: str = ""
    year_suffix: str = ""
    month: str = ""
    edition: str = ""
    publisher: str = ""
    place: str = ""
    number: str = ""
    doi: str = ""
    url: str = ""
    accessed: str = ""
    note: str = ""
    extra: str = ""
    language: str = ""
    key: str = ""
    raw: str = ""
    parsed: bool = False
    layout: str = ""

    @property
    def journal(self) -> str:
        return self.container if self.type == "article" else ""

    @property
    def doi_url(self) -> str:
        return f"https://doi.org/{self.doi}" if self.doi else ""

    @property
    def link(self) -> str:
        return self.doi_url or self.url

    @property
    def first_author(self) -> str:
        return self.authors[0].name if self.authors else ""

    @property
    def text(self) -> str:
        """The reference text without its list number (and markup)."""
        return strip_markup(strip_numbering(self.raw))

    def to_dict(self) -> dict:
        """JSON-friendly dict (empty fields omitted)."""
        out: dict = {}
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if name in ("authors", "editors"):
                value = [a.to_dict() for a in value]
            if value not in ("", [], False, None):
                out[name] = value
        return out

    @classmethod
    def from_dict(cls, data: dict) -> Reference:
        data = dict(data or {})
        for name in ("authors", "editors"):
            data[name] = [
                a if isinstance(a, Author) else Author(**dict(a)) for a in data.get(name) or []
            ]
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    def to_fields(self) -> dict:
        """The legacy ``citation_converter._parse_ref`` field dict."""
        clean = self.text
        fields: dict = {"raw": self.raw, "clean": clean, "_parsed": self.parsed}
        if self.year:
            fields["year"] = self.year + self.year_suffix
        if self.doi:
            fields["doi"] = self.doi_url
        if self.url:
            fields["url"] = self.url
        if not self.parsed:
            return fields
        fields["authors_list"] = [a.to_dict() for a in self.authors]
        fields["authors"] = ", ".join(
            a.literal or f"{a.initials()} {a.family}".strip() for a in self.authors
        )
        fields["et_al"] = self.et_al
        fields["title"] = self.title
        if self.type == "article" and self.container:
            fields["journal"] = self.container
            for key in ("volume", "issue"):
                if getattr(self, key):
                    fields[key] = getattr(self, key)
            if self.pages or self.article_number:
                fields["pages"] = self.pages or self.article_number
        else:
            from utils.reference_styles import details_text

            rest = details_text(self, with_year=False)
            if rest:
                fields["rest"] = rest
        if self.extra:
            fields["extra"] = self.extra
        return fields


_PARTICLES = {
    "van",
    "von",
    "der",
    "den",
    "de",
    "del",
    "della",
    "di",
    "da",
    "du",
    "la",
    "le",
    "dos",
    "das",
    "ter",
    "ten",
    "bin",
    "ibn",
    "al",
    "el",
    "y",
    "zu",
}
_SUFFIXES = {"jr", "jr.", "sr", "sr.", "ii", "iii", "iv"}
_SUFFIX = r"(?:(?:Jr|Sr)\.?|II|III|IV)"
_EDITOR_MARK_RE = re.compile(r"\s*\((Eds?)\.?\)$", re.IGNORECASE)
_ET_AL = {"et al", "et al.", "et. al.", "et.al.", "others"}
_ET_AL_TAIL_RE = re.compile(r"\s*,?\s*\bet\.?\s*al\.?\s*$", re.IGNORECASE)
_JOURNAL_STOPWORDS = {"of", "and", "in", "the", "for", "on", "&", "de", "und", "a", "an", "to"}
_HANGUL_FIRST, _HANGUL_LAST = chr(0xAC00), chr(0xD7A3)
_OPEN_QUOTES = '"\u201c\u00ab'
_CLOSE_QUOTES = '"\u201d\u00bb'
_DASHES = "\u2010\u2011\u2012\u2013\u2014\u2212"


def _is_hangul(text: str) -> bool:
    return any(_HANGUL_FIRST <= ch <= _HANGUL_LAST for ch in text)


def _dotted(initials: str) -> str:
    """'I-C.' -> 'I.-C.', 'J. M.' -> 'J.M.'"""
    compact = initials.replace(" ", "")
    return re.sub(r"(?<![^\W\d_])([^\W\d_])-(?=[^\W\d_]\.)", r"\1.-", compact)


def _split_suffix(name: str) -> tuple[str, str]:
    """'Smith III' -> ('Smith', 'III'); names without a suffix get ''."""
    m = re.fullmatch(rf"(.+?)\s+({_SUFFIX})", name)
    return (m.group(1), m.group(2)) if m else (name, "")


def _is_initials(token: str) -> bool:
    """'F.', 'J.M.', 'J. M.', 'L.-S.', 'I-C.', 'Th.'"""
    compact = _dotted(token)
    groups = re.findall(r"([^\W\d_])([a-z]?)\.(-?)", compact)
    if not groups or "".join(a + b + "." + c for a, b, c in groups) != compact:
        return False
    return all(a.isupper() for a, _b, _c in groups)


def _is_surname(token: str) -> bool:
    words = token.split()
    if not 1 <= len(words) <= 4:
        return False
    if len(words) == 1 and words[0].lower() in _PARTICLES and words[0][:1].isupper():
        return len(words[0]) >= 2
    capitalised = 0
    if any(w.endswith(".") for w in words[:-1]):
        return False
    for word in words:
        if word.lower() in _PARTICLES:
            continue
        if not re.fullmatch(r"[^\W\d_][\w'\u2019.\-]*", word) or "_" in word:
            return False
        if not word[0].isupper():
            return False
        if word.endswith(".") and len(word) <= 3:
            return False
        if len(word.rstrip(".")) < 2 and not _is_hangul(word):
            return False
        capitalised += 1
    return capitalised >= 1


def _initials_first(token: str) -> Author | None:
    """'J.M. Gimenez' -> Author(family='Gimenez', given='J.M.')."""
    m = re.match(r"^((?:[^\W\d_][a-z]?\.\s?-?\s?|[^\W\d_]-(?=[^\W\d_]\.))+)\s*(.+)$", token)
    if not m:
        return None
    given = m.group(1).strip()
    family, suffix = _split_suffix(m.group(2).strip())
    if _is_initials(given) and _is_surname(family):
        return Author(family=family, given=_dotted(given), suffix=suffix)
    return None


_VANCOUVER_NAME_RE = re.compile(r"[^\W\d_][^,;]*?\s+(?!(?:II|III|IV)$)[A-Z](?:-?[A-Z]){0,4}")


def _wiley_name(token: str) -> Author | None:
    """'Boore DM' / 'Bathe K-J' -> Author (Vancouver / Wiley, initials without periods)."""
    m = re.match(r"^(.+?)\s+([A-Z](?:-?[A-Z]){0,4})$", token)
    if not m:
        return None
    family, suffix = _split_suffix(m.group(1))
    if not _is_surname(family):
        return None
    return Author(family=family, given=format_initials(m.group(2)), suffix=suffix)


def parse_authors(block: str) -> tuple[list[Author], bool] | None:
    """Parse an author block into ``(authors, et_al)``; ``None`` if it is not one.

    Handles initials-first ("F. Bre, J.M. Gimenez"), surname-first
    ("Bre, F., & Gimenez, J. M."), ASCE ("Evans, G. M., and J. C. Furlong"),
    ACI/MDPI semicolons ("Kim, S.; Lee, J."), Vancouver/Wiley ("Boore DM,
    Bathe K-J"), a trailing "et al." ("J. Tian et al.") and Korean names.
    """
    text = block.strip().strip(",;").strip()
    if not text or any(q in text for q in _OPEN_QUOTES + _CLOSE_QUOTES):
        return None
    editors = _EDITOR_MARK_RE.search(text)
    if editors:
        text = text[: editors.start()]
    et_al = False
    if _ET_AL_TAIL_RE.search(text):
        et_al = True
        text = _ET_AL_TAIL_RE.sub("", text).strip().strip(",;").strip()
        if not text:
            return None
    last_word = re.split(r"[\s,;]+", text)[-1]
    if text.endswith(".") and not re.fullmatch(r"(?:[^\W\d_](?:\.-?|-))+", last_word):
        if last_word.lower().rstrip(".") not in {"jr", "sr"}:
            text = text[:-1].rstrip()
    text = re.sub(r"\s*[,;]?\s*(?:&|\band\b)\s+", ", ", text)
    tokens = [t.strip() for t in re.split(r"[;,]", text) if t.strip()]
    authors: list[Author] = []
    pending = None
    closed = False
    for tok in tokens:
        low = tok.lower()
        if low in _ET_AL:
            if pending is not None:
                return None
            et_al = closed = True
            continue
        if closed:
            return None
        if low in _SUFFIXES and authors and pending is None:
            authors[-1].suffix = tok
            continue
        if pending is not None:
            given, suffix = _split_suffix(tok)
            if _is_initials(given):
                family, own = _split_suffix(pending)
                authors.append(Author(family=family, given=_dotted(given), suffix=suffix or own))
                pending = None
                continue
            return None
        if _is_initials(tok):
            return None
        name = _initials_first(tok) or _wiley_name(tok)
        if name:
            authors.append(name)
        elif _is_hangul(tok) and len(tok.split()) <= 2 and len(tok) <= 12:
            authors.append(Author(literal=tok))
        elif _is_surname(_split_suffix(tok)[0]):
            pending = tok
        else:
            return None
    if pending is not None:
        if authors or len(tokens) != 1:
            return None
        authors.append(Author(literal=pending))
    if not authors:
        return None
    if editors and authors[-1].family:
        authors[-1].suffix = f"({editors.group(1).capitalize()}.)"
    return authors, et_al


_ORGANISATION_RE = re.compile(
    r"\b(?:Committee|Institut(?:e|ion)|Society|Association|Agency|Ministry|Council|Cent(?:er|re)"
    r"|Organi[sz]ation|Administration|Corp(?:oration)?|Inc|Syst[e\u00e8]mes)\b|^fib$"
)
_MINISTRY_RE = re.compile(
    r"(?:Ministry|Department) of [A-Z][^.,:;()\d]*(?:, [A-Z][^.,:;()\d]*)*,? and [A-Z]"
    r"[^.,:;()\d]*(?: \([A-Z][\w&]+\))?"
)


def _organisation(text: str) -> Author | None:
    """'ACI Committee 318', 'Architectural Institute of Japan', 'fib' as a corporate author."""
    text = text.strip()
    if len(text.split()) > 10 or re.search(r"\.\s", text):
        return None
    if "," in text and not _MINISTRY_RE.fullmatch(text):
        return None
    return Author(literal=text) if _ORGANISATION_RE.search(text) else None


def _corporate_author(block: str) -> tuple[list[Author], bool] | None:
    """Accept a short corporate author ("ASCE", "ACI Committee 318") as a literal."""
    text = block.strip().strip(",;").strip()
    if text.endswith(".") and not text.endswith(").") and not re.search(r"\b[A-Z]\.$", text):
        text = text[:-1]
    text = text.rstrip(".") if text.endswith(").") else text
    if text == "fib" or _MINISTRY_RE.fullmatch(text):
        return [Author(literal=text)], False
    if not text or "," in text or any(q in text for q in _OPEN_QUOTES + _CLOSE_QUOTES):
        return None
    if len(text.split()) > 8 or not text[0].isupper():
        return None
    return [Author(literal=text)], False


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    """Split on *sep* outside parentheses, brackets and quotes."""
    parts, depth, quote, buf = [], 0, False, []
    for ch in text:
        if ch in _OPEN_QUOTES and not quote:
            quote = True
        elif ch in _CLOSE_QUOTES and quote:
            quote = False
        elif ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(depth - 1, 0)
        if ch == sep and depth == 0 and not quote:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf).strip())
    return [p for p in parts if p]


def _year_group(text: str, year: str | None) -> tuple[str, str] | None:
    """'Title (Place: Publisher, 2016)' -> ('Title', 'Place: Publisher') (Chicago notes)."""
    text = text.strip().rstrip(".").rstrip()
    if not year or not text.endswith(f", {year[:4]})"):
        return None
    depth = 0
    for i in range(len(text) - 1, -1, -1):
        depth += {")": 1, "(": -1}.get(text[i], 0)
        if depth == 0:
            inner = text[i + 1 : -len(year[:4]) - 3].strip()
            return (text[:i].rstrip(), inner) if inner else None
    return None


def _journal_like(name: str) -> bool:
    name = name.strip()
    if not name or len(name) > 120 or name.endswith(("?", "!")):
        return False
    if not re.search(r"[^\W\d_]{2}", name):
        return False
    if _is_hangul(name):
        return True
    words = name.split()
    if len(words) > 12:
        return False
    for word in words:
        bare = word.strip("().,:;-")
        if not bare or bare.lower() in _JOURNAL_STOPWORDS or not bare[0].isalpha():
            continue
        if not bare[0].isupper():
            return False
    return name[0].isupper() or name[0].isdigit()


_MONTH = r"(?:Jan|Feb|Mar|Apr|May|June?|July?|Aug|Sept?|Oct|Nov|Dec)[a-z]*\.?"
_MONTH_RE = re.compile(rf"^{_MONTH}(?:\s*[-/\u2013]\s*{_MONTH})?$")
_PAGES = (
    r"(?:\d+:\d+\s*[-\u2013\u2014]\s*\d+:\d+"
    r"|[A-Za-z]?\d+[A-Za-z]?(?:\s*[-\u2013\u2014]\s*[A-Za-z]?\d+[A-Za-z]?)?)"
)


def _loose_journal(name: str) -> bool:
    """A journal name in a structured tail; BibTeX lowercase words are allowed."""
    name = name.strip()
    if _journal_like(name):
        return True
    return (
        bool(name)
        and name[0].isupper()
        and len(name) <= 120
        and len(name.split()) <= 12
        and not re.search(r"[.?!]\s", name)
    )


_ARXIV = (
    r"(?:arXiv(?:\s+(?:e-?prints?|preprint))?[,:]?\s+)?arXiv:\s?"
    r"(?:\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?(?:\s*\[[\w.\-]+\])?"
)
_ARXIV_TAIL_RE = re.compile(
    rf"(?P<id>{_ARXIV})[.,;]?(?:\s*\(?(?P<year>(?:19|20)\d{{2}})[a-z]?\)?)?\.?", re.IGNORECASE
)
_IN_PRESS_RE = re.compile(
    r"(?:\s*\((?P<a>in press|forthcoming|accepted)\)"
    r"|,\s*(?P<b>in press|forthcoming|accepted)(?=\s*[.,]|\s*$))",
    re.IGNORECASE,
)


def _known_journal(name: str) -> bool:
    """A journal named in the abbreviation table (full or abbreviated) or abbreviated."""
    from utils.journal_abbrev import JOURNALS, is_abbreviated, same_journal

    name = name.strip()
    if name in JOURNALS or re.fullmatch(_ARXIV, name, re.IGNORECASE):
        return True
    if re.search(r"[,;:]", name) or not _journal_like(name.rstrip(".")):
        return False
    return is_abbreviated(name) or any(same_journal(name, full) for full in JOURNALS)


_THESIS_START_RE = re.compile(
    r"(?:Ph\.?\s?D\.?|Doctoral|Master'?s?|M\.?\s?Sc?\.?|MSc)\s*(?:thesis|dissertation)\b"
    r"|(?:thesis|dissertation)\b",
    re.IGNORECASE,
)


def _parse_tail(tail: str, year: str | None, quoted: bool = False) -> dict | None:
    """Parse the journal part of a reference (everything after a title, maybe a *quoted* one)."""
    tail = tail.strip().strip(",;").strip()
    if not tail:
        return None
    body = tail.rstrip(".")
    if _THESIS_START_RE.match(body):
        return None
    m = _ARXIV_TAIL_RE.fullmatch(tail)
    if m:
        out = {"container": m.group("id"), "type": "article"}
        return {**out, "_year": m.group("year")} if m.group("year") else out
    m = _IN_PRESS_RE.search(tail)
    if m:
        rest = " ".join(p for p in (tail[: m.start()], tail[m.end() :].strip(" .,")) if p)
        out = _parse_tail(rest, year)
        if out:
            return {**out, "note": (m.group("a") or m.group("b")).lower(), "type": "article"}
    m = re.match(
        r"^(?P<journal>.+?)\s+(?P<year>(?:18|19|20)\d{2})[a-z]?\s*;\s*(?P<vol>\w+)?\s*"
        r"(?:\((?P<issue>[^)]+)\))?\s*"
        r"(?::\s*(?P<pages>[\w\-\u2013]+|\d+:\d+[-\u2013]\d+:\d+))?$",
        body,
    )
    if m and _journal_like(m.group("journal")):
        out = {"container": m.group("journal").strip(), "_year": m.group("year")}
        for key, group in (("volume", "vol"), ("issue", "issue"), ("pages", "pages")):
            if m.group(group):
                out[key] = m.group(group)
        return out if ("volume" in out or "pages" in out) else None

    if year:
        m = re.match(
            rf"^(?P<journal>.+?)\s+{year[:4]}[a-z]?\s*,\s*(?P<vol>\d{{1,4}}[A-Za-z]?)"
            rf"(?:\s*\((?P<issue>[^)]+)\))?(?:\s*,\s*(?P<pages>{_PAGES}))?$",
            body,
        )
        if m and _journal_like(m.group("journal")):
            out = {"container": m.group("journal").strip(), "volume": m.group("vol")}
            if m.group("issue"):
                out["issue"] = m.group("issue")
            if m.group("pages"):
                out["pages"] = m.group("pages")
            out["_year"] = year[:4]
            out["_layout"] = "mdpi"
            return out

    m = re.match(
        r"^(?P<journal>[^\W\d_].*?[^\d\s,])\s+(?P<vol>\d+[A-Za-z]?)(?:,\s*(?P<issue>[\w\-/]+))?"
        r"\s*\((?:(?P<mon>[A-Z][a-z]+\.?)\s+)?(?P<year>(?:18|19|20)\d{2})[a-z]?\)"
        r"(?:,\s*(?P<pages>[A-Za-z]?\d+[A-Za-z]?(?:[\-\u2013][A-Za-z]?\d+[A-Za-z]?)?))?$",
        body,
    )
    if m and _loose_journal(m.group("journal")):
        out = {"container": m.group("journal").strip(), "volume": m.group("vol")}
        if m.group("issue"):
            out["issue"] = m.group("issue")
        if m.group("pages"):
            out["pages"] = m.group("pages")
        if m.group("mon"):
            out["month"] = m.group("mon")
        out["_year"] = m.group("year")
        return out

    m = re.match(
        rf"^(?P<journal>.+?[^\d\s,(])\s+(?P<vol>\d+[A-Za-z]?)(?:\s*\((?P<issue>[^)]+)\))?"
        rf"\s*,\s*(?P<pages>{_PAGES})$",
        body,
    )
    if (
        m
        and _loose_journal(m.group("journal"))
        and not re.search(r"\b(?:V|Vol|No)\.$", m.group("journal"), re.IGNORECASE)
    ):
        out = {"container": m.group("journal").strip(), "volume": m.group("vol")}
        if m.group("issue"):
            out["issue"] = m.group("issue")
        out["pages"] = m.group("pages")
        out["_layout"] = "harvard"
        return out

    m = re.match(
        r"^(?P<journal>.+?[^\d\s,])\s+(?P<vol>\d+[A-Za-z]?)"
        r"(?:,\s*no\.\s*(?P<issue>[^:()]+?)|\.(?P<dotted>\d[\d\-]*))?"
        r"(?:\s*\((?P<year>(?:18|19|20)\d{2})\))?\s*:\s*(?P<pages>[\w\-\u2013]+)$",
        body,
    )
    if (
        m
        and (m.group("issue") or (year and m.group("year") == year[:4]))
        and _journal_like(m.group("journal"))
    ):
        out = {"container": m.group("journal").strip(), "volume": m.group("vol")}
        issue = m.group("issue") or m.group("dotted")
        if issue:
            out["issue"] = issue.strip()
        out["pages"] = m.group("pages")
        return out

    m = re.match(
        r"^(?P<journal>.+?)\s+(?P<vol>\d+[A-Za-z]?)(?:\s*\((?P<issue>[^)]+)\))?\s*:\s*"
        r"(?P<pages>[\w\-\u2013]+)$",
        body,
    )
    if m and _journal_like(m.group("journal").rstrip(",")):
        out = {"container": m.group("journal").strip().rstrip(","), "volume": m.group("vol")}
        if m.group("issue"):
            out["issue"] = m.group("issue")
        out["pages"] = m.group("pages")
        return out

    m = re.match(
        r"^(?P<journal>[^\W\d_][^:;]*?),\s*(?P<vol>\d+[A-Za-z]?)(?:\((?P<issue>[^()]+)\))?:\s?"
        r"(?P<pages>[A-Za-z]?\d+[A-Za-z]?(?:[\-\u2013][A-Za-z]?\d+[A-Za-z]?)?)"
        r"(?:,\s*(?P<year>(?:18|19|20)\d{2})(?P<sfx>[a-z])?)?$",
        body,
    )
    if m and _loose_journal(m.group("journal")):
        out = {"container": m.group("journal").strip(), "volume": m.group("vol")}
        if m.group("issue"):
            out["issue"] = m.group("issue")
        out["pages"] = m.group("pages")
        if m.group("year"):
            out["_year"] = m.group("year")
        if m.group("sfx"):
            out["year_suffix"] = m.group("sfx")
        return out

    m = re.fullmatch(
        r"(?P<journal>[^\W\d_][^,:;]*?[^\d\s,])(?<!\bVol\.)\s+(?P<vol>(?!(?:19|20)\d\d\b)\d+[A-Za-z]?)"
        r"(?:\((?P<issue>[^()]+)\)|,\s*no\.\s*(?P<no>[\w\-/]+))?",
        body,
    )
    if m and (quoted or _known_journal(m["journal"])) and _journal_like(m["journal"]):
        issue = {"issue": m["issue"] or m["no"]} if m["issue"] or m["no"] else {}
        return {"container": m["journal"], "volume": m["vol"], **issue}

    tokens = _split_top_level(tail)
    if not tokens:
        return None
    if year:
        m = re.fullmatch(rf"(?P<journal>.+?)\s+\(?{year[:4]}[a-z]?\)?", body)
        if m and _known_journal(m.group("journal")):
            return {"container": m.group("journal").strip(), "_year": year[:4]}
    if (
        len(tokens) == 2
        and year
        and re.fullmatch(rf"(?:{_MONTH}\s+)?{year[:4]}[a-z]?\.?", tokens[1])
        and _known_journal(tokens[0])
    ):
        return {"container": tokens[0], "_year": year[:4]}
    if len(tokens) == 1:
        name = tokens[0]
        abbreviated = re.search(r"[A-Za-z]{1,12}\.(?:\s|-)", name)
        if re.search(r"[:;]|\b(?:18|19|20)\d{2}\b|\bed\.", name):
            return None
        if _journal_like(name.rstrip(".")) and (
            abbreviated
            or re.search(r"\b(?:Journal|Proceedings|Transactions|Review)\b", name)
            or _known_journal(name.rstrip("."))
        ):
            return {"container": name}
        return None
    from utils.journal_abbrev import JOURNALS

    n = next((k for k in range(len(tokens) - 1, 1, -1) if ", ".join(tokens[:k]) in JOURNALS), 1)
    tokens = [", ".join(tokens[:n])] + tokens[n:]
    journal = tokens[0]
    found_year = None
    if year and re.search(rf"\s{year[:4]}[a-z]?$", journal):
        journal = re.sub(rf"\s{year[:4]}[a-z]?$", "", journal).strip()
        found_year = year[:4]
    if not _loose_journal(journal) or re.match(r"In:?\s", journal):
        return None
    if (":" in journal or ";" in journal) and not _known_journal(journal):
        return None
    out: dict = {"container": journal}
    for tok in tokens[1:]:
        tok = tok.strip()
        tok_nodot = tok.rstrip(".") if not _MONTH_RE.match(tok) else tok
        m_vol_no = re.fullmatch(r"(?i:Vol)\.\s*(\w+)\s+Nos?\.?\s*([\w\-/]+)", tok_nodot)
        if m_vol_no:
            out["volume"], out["issue"] = m_vol_no.groups()
        elif re.fullmatch(r"(?:V|(?i:Vol)|Volume)\.?\s*(\w+)", tok_nodot):
            out["volume"] = re.fullmatch(r"(?:V|(?i:Vol)|Volume)\.?\s*(\w+)", tok_nodot).group(1)
        elif re.fullmatch(r"(?:(?i:No)|Issue|Iss)\.?\s*([\w\-/]+)", tok_nodot):
            out["issue"] = re.fullmatch(r"(?:(?i:No)|Issue|Iss)\.?\s*([\w\-/]+)", tok_nodot).group(
                1
            )
        elif re.fullmatch(r"(?i:Article|Art)\.?\s*(?:(?i:No)\.?\s*)?([\w\-]+)", tok_nodot):
            out["article_number"] = re.fullmatch(
                r"(?i:Article|Art)\.?\s*(?:(?i:No)\.?\s*)?([\w\-]+)", tok_nodot
            ).group(1)
        elif re.fullmatch(r"pp?\.\s*([\w\-\u2013]+)", tok_nodot):
            out["pages"] = re.fullmatch(r"pp?\.\s*([\w\-\u2013]+)", tok_nodot).group(1)
        elif re.fullmatch(r"(\d+[A-Za-z]?)\s*\(([^)]+)\)", tok_nodot):
            vm = re.fullmatch(r"(\d+[A-Za-z]?)\s*\(([^)]+)\)", tok_nodot)
            out["volume"], out["issue"] = vm.group(1), vm.group(2)
        elif re.fullmatch(r"\(([^)]+)\)", tok_nodot) and "volume" not in out:
            out["issue"] = tok_nodot.strip("()")
        elif re.fullmatch(r"[A-Za-z]?\d+[\-\u2013][A-Za-z]?\d+", tok_nodot):
            out["pages"] = tok_nodot
        elif year and tok_nodot == year[:4]:
            found_year = year[:4]
        elif re.fullmatch(r"\d+[A-Za-z]?", tok_nodot) and "volume" not in out:
            out["volume"] = tok_nodot
        elif re.fullmatch(r"e?\d+", tok_nodot) and "pages" not in out:
            out["pages"] = tok_nodot
        elif _MONTH_RE.match(tok):
            out["month"] = tok
        elif year and year[:4] in tok and len(tok) <= 24:
            month = tok.replace(year[:4], "").strip(" ,")
            if month and not _MONTH_RE.match(month):
                return None
            found_year = found_year or year[:4]
            if month:
                out["month"] = month
        elif (
            (re.fullmatch(r"[A-Z][A-Z&]{1,7}", tok_nodot) or _kssc_society(tok_nodot))
            and len(out) == 1
            and (
                re.search(r"\b(?:Vol|No|pp?)\.", tail)
                or re.search(r",\s*\d+[A-Za-z]?\s*(?:\([^)]*\))?\s*,\s*[A-Za-z]?\d", tail)
            )
        ):
            out["publisher"] = tok_nodot
            out["type"] = "conference" if _CONFERENCE_RE.search(out["container"]) else "article"
        else:
            return None
    if not any(k in out for k in ("volume", "pages", "article_number")):
        return None
    if found_year:
        out["_year"] = found_year
        if re.fullmatch(r"\d{5,}", out.get("volume", "")) and "pages" not in out:
            out.update(volume=found_year, pages=out["volume"])
    return out


_PUBLISHER_WORDS = re.compile(
    r"\b(?:Press|Publish\w*|Springer|Wiley|Elsevier|Pearson|McGraw|CRC|Prentice|Routledge|"
    r"Taylor|Francis|Butterworth|Telford|Blackwell|Sage|Academic|Inc|Ltd|LLC|GmbH|"
    r"International|Institute|Institution|Association|Society|Council|Committee|"
    r"Organi[sz]ation|University|Universit\w*|College|Agency|Department|Ministry|Federal|"
    r"Center|Centre|Laboratory|Foundation|Corp|Corporation|Company|Co\.|Bureau|Commission|"
    r"ASCE|ACI|ASTM|CEN|ISO|BSI|FEMA|NIST|AASHTO|KSCE|KCI|AIJ|RILEM|fib|IABSE|ICE|"
    r"ASME|IEEE|MDPI|Thomas)\b"
)
_COUNTRIES = {
    "uk",
    "usa",
    "us",
    "u.s.a.",
    "japan",
    "korea",
    "republic of korea",
    "south korea",
    "china",
    "germany",
    "switzerland",
    "netherlands",
    "the netherlands",
    "canada",
    "australia",
    "italy",
    "france",
    "singapore",
    "new zealand",
    "taiwan",
    "india",
    "spain",
    "portugal",
    "greece",
    "belgium",
    "sweden",
    "norway",
    "denmark",
    "austria",
}
_STANDARD_RE = re.compile(
    r"^(?:ASTM|ACI|EN|ISO|BS|AS|AS/NZS|NZS|CSA|KS|KDS|KCS|KBC|JIS|GB|ASCE(?:/SEI)?|AASHTO|IEC|"
    r"DIN|IS|AISC|FEMA|ATC|Eurocode|CEB|fib|NF|UNE|SIA)(?:\s+EN)?\s+(?:[A-Z]\s)?[A-Z]{0,3}-?\d[\w./:\-]*"
)
_REPORT_DESIGNATION_RE = re.compile(
    r"FEMA\s+P?-?\d[\w\-]*|NIST\s+GCR\s+\d[\w\-]*|ATC-\d[\w\-]*"
    r"|PEER\s+(?:Report\s+)?\d{4}/\d+|NUREG/CR-\d+"
)
_TITLE_STANDARD_RE = re.compile(r",\s*Standard\s+(?P<num>" + _STANDARD_RE.pattern[1:] + r")$")


def _is_designation(text: str) -> bool:
    """'FEMA P-58', 'EN 1992-1-1', 'ACI 318-19', 'NUREG/CR-6728'."""
    return bool(_REPORT_DESIGNATION_RE.fullmatch(text) or _STANDARD_RE.fullmatch(text))


_CONFERENCE_RE = re.compile(
    r"\b(?:Conference|Proceedings|Symposium|Congress|Workshop|Colloquium|Meeting|Convention)\b"
    r"|\b(?:Conf|Proc|Symp)\.",
    re.IGNORECASE,
)
_THESIS_RE = re.compile(
    r"\b(?:Ph\.?\s?D\.?|Doctoral|Master'?s?|M\.?Sc\.?|MSc)\b.*\b(?:thesis|dissertation)\b"
    r"|\b(?:thesis|dissertation)\b",
    re.IGNORECASE,
)
_REPORT_RE = re.compile(r"\b(?:Report|Technical Note)\b|\b(?:Rep|Tech\. Rep)\.", re.IGNORECASE)
_EDITION_RE = re.compile(
    r"^(?P<ed>\w+|\d+(?:st|nd|rd|th))\s+(?:ed\.?|edn\.?|edition)$", re.IGNORECASE
)
_EDITORS_RE = re.compile(r"^(?P<names>.+?)\s*\((?:Eds?|eds?)\.?\)$")


_EDITORS_FIRST_RE = re.compile(
    r"^in:?\s+(?P<names>[^()]+?)(?:\s*\((?:Eds?|eds?)\.?\)|,\s*(?:eds?|editors?)\.?)"
    r"\s*[,.]?\s+(?P<rest>.+)$",
    re.IGNORECASE,
)
_NAME_INV = r"[A-Z][\w'\-]+(?:\s[A-Z][\w'\-]+)*,\s*(?:[A-Z]\.\s?)+"
_EDITED_BY_RE = re.compile(
    rf"^(?P<container>[^,]+?),\s*Edited by\s+(?P<names>{_NAME_INV}"
    rf"(?:,?\s*(?:and\s+)?{_NAME_INV})*)(?:,\s*(?P<rest>.*))?$"
)


def _looks_like_place(text: str) -> bool:
    parts = [p.strip().lower() for p in re.split(r"[,()]", text) if p.strip()]
    return any(re.fullmatch(r"[a-z]{2}", p) for p in parts) or any(p in _COUNTRIES for p in parts)


def _is_publisher(text: str) -> bool:
    return bool(_PUBLISHER_WORDS.search(text))


_ABBREVIATION_WORDS = {
    "proc",
    "conf",
    "symp",
    "int",
    "natl",
    "univ",
    "dept",
    "inst",
    "assoc",
    "soc",
    "vol",
    "no",
    "eng",
    "struct",
    "civ",
    "mech",
    "res",
    "j",
    "rev",
    "trans",
    "tech",
    "rep",
    "co",
    "inc",
    "ltd",
}


def _sentences(text: str) -> list[str]:
    """Split ASCE-style detail sentences ("ACI 318-89. Farmington Hills, MI: ACI").

    A period after a common abbreviation ("Proc. 28th ISARC") does not end a sentence.
    """
    out, start = [], 0
    for m in re.finditer(r"(?<=[^\s.]{2})\.\s+(?=[A-Z0-9])", text):
        word = re.search(r"([A-Za-z]+)$", text[: m.start()])
        if word and word.group(1).lower() in _ABBREVIATION_WORDS:
            continue
        if word and len(word.group(1)) < 3 and word.group(1).lower() != "ed":
            continue
        out.append(text[start : m.start()])
        start = m.end()
    out.append(text[start:])
    return [p for p in out if p.strip()]


def _parse_details(text: str, year: str | None, layout: str) -> dict:
    """Structure the publisher part of a book, chapter, report, standard or paper."""
    out: dict = {}
    text = text.strip().strip(",;").strip()
    text = re.sub(r";\s*", ", ", text)
    text = re.sub(r",\s+(Inc|Ltd|LLC)\b", r" \1", text)
    if re.match(r"In\s+Proc\.,\s*", text):
        text = re.sub(r"^In\s+Proc\.,\s*", "in: ", text)
        out["type"] = "conference"
    text = re.sub(r"^[Ii]n\s+(?=[A-Z])(?!Press\b)", "in: ", text)
    m = re.match(
        r"^in:\s+(?P<book>[^()]+?)\s*\((?:Vol\.\s*(?P<vol>[^,()]+),\s*)?pp?\.\s*"
        r"(?P<pages>[^)]+)\)\.?\s*(?P<rest>.*)$",
        text,
    )
    if m:
        out["container"] = m.group("book").strip()
        out["pages"] = m.group("pages").strip()
        if m.group("vol"):
            out["volume"] = m.group("vol").strip()
        out["type"] = "conference" if _CONFERENCE_RE.search(m.group("book")) else "chapter"
        text = m.group("rest").strip().rstrip(".")
        if not text:
            return out
        if "," not in text and ":" not in text:
            out["publisher"] = text
            return out
    if text.endswith(".") and not re.search(
        r"\b(?:ed|pp|al|Inc|Ltd|Co)\.$|(?:\b[A-Z]\.){2,}$", text
    ):
        text = text[:-1].rstrip()
    if not text:
        return out
    m = _EDITED_BY_RE.match(text)
    if m:
        names = parse_authors(m.group("names"))
        if names:
            out["container"] = m.group("container").strip()
            out["editors"] = names[0]
            out["type"] = "chapter"
            text = m.group("rest") or ""
            if not text:
                return out
    m = _EDITORS_FIRST_RE.match(text)
    if m:
        names = parse_authors(m.group("names"))
        rest = m.group("rest") or ""
        book = re.match(
            r"(?P<book>.+?)(?:\s*\((?:Vol\.\s*(?P<vol>[^,()]+),\s*)?pp?\.\s*(?P<pages>[^)]+)\))?"
            r"(?:(?<!\b[A-Z])[.,]\s+(?P<rest>.*)|\.?$)",
            rest,
        )
        if names and book:
            out["editors"] = names[0]
            out["container"] = book.group("book").strip()
            if book.group("pages"):
                out["pages"] = book.group("pages").strip()
            if book.group("vol"):
                out["volume"] = book.group("vol").strip()
            out["type"] = "chapter"
            text = book.group("rest") or ""
            if not text:
                return out
    pre_words: list[str] = []
    post: list[str] = []
    colon = None
    seen_year = False
    sentences = _sentences(text) if layout in ("author_date", "sentence") else [text]
    numbers: list[str] = []
    expect_container = editing = False
    for s_idx, sentence in enumerate(sentences):
        seen_year = seen_year and not (s_idx and out.get("type") == "conference")
        sentence = sentence.strip()
        if not re.search(r"(?:\b[A-Z]\.){2,}$", sentence):
            sentence = sentence.rstrip(".")
        tokens = _split_top_level(sentence, ",")
        sent_words: list[str] = []
        sent_colon = None
        for tok in tokens:
            tok = tok.strip()
            keep_dot = re.search(r"\b(?:ed|pp)\.$|(?:\b[A-Z]\.){2,}$", tok)
            bare = tok if keep_dot else tok.rstrip(".")
            low = bare.lower()
            if editing:
                more = parse_authors(re.sub(r"^and\s+", "", bare))
                if more and all(a.family for a in more[0]):
                    out["editors"] += more[0]
                    continue
                editing = False
            if _is_designation(bare) and "number" not in out:
                out["number"] = bare
                continue
            if expect_container and "container" not in out and not re.search(r"\d{4}", bare):
                out["container"] = bare
                expect_container = False
                continue
            m_in = re.match(r"^in:?\s+(.+)$", bare, re.IGNORECASE)
            if m_in and (bare.lower().startswith("in:") or _CONFERENCE_RE.search(bare)):
                inner = m_in.group(1).strip()
                m_ed = _EDITORS_RE.match(inner)
                if m_ed:
                    names = parse_authors(m_ed.group("names"))
                    if names:
                        out["editors"] = names[0]
                        expect_container = True
                        continue
                group = _year_group(inner, year)
                if group:
                    inner = group[0]
                    sub = _parse_details(group[1], year, "elsevier")
                    if _CONFERENCE_RE.search(inner) and ":" not in group[1]:
                        sub = {"place": group[1]}
                    for key, value in sub.items():
                        out.setdefault(key, value)
                    seen_year = True
                out["container"] = inner
                if _CONFERENCE_RE.search(inner):
                    out["type"] = "conference"
                continue
            if re.match(
                r"(?i)(?:report|rep\.|technical report|tech\. rep\.|research report)\b", bare
            ):
                out["number"] = bare
                out["type"] = "report"
                continue
            m_ed = _EDITORS_RE.match(bare)
            if m_ed and "container" not in out:
                names = parse_authors(m_ed.group("names"))
                if names:
                    out["editors"] = names[0]
                    continue
            m_edition = _EDITION_RE.match(bare.rstrip("."))
            if m_edition:
                out["edition"] = m_edition.group("ed")
                continue
            if year and re.fullmatch(rf"{year[:4]}[a-z]?", bare):
                seen_year = True
                continue
            m_eb = re.fullmatch(r"edited by\s+(.+)", bare, re.IGNORECASE)
            if m_eb and "editors" not in out:
                names = parse_authors(m_eb.group(1).replace(" and ", ", "))
                if names:
                    out["editors"] = names[0]
                    editing = True
                    continue
            if re.fullmatch(r"[A-Za-z]?\d+[\-\u2013][A-Za-z]?\d+", bare) and "pages" not in out:
                out["pages"] = bare
                continue
            m_pp = re.fullmatch(r"(?:pp?|pages)(?:\.\s*|\s+)(\d.*)", bare)
            if m_pp:
                out["pages"] = m_pp.group(1)
                continue
            if re.fullmatch(r"\d+\s*pp\.?", tok):
                out["extent"] = tok if tok.endswith(".") else tok + "."
                continue
            m_vol = re.fullmatch(r"(?:Vol|vol|V)\.\s*(\S+)", bare)
            if m_vol:
                out["volume"] = m_vol.group(1)
                continue
            if re.match(r"^(?:accessed|retrieved)\b", low):
                out["accessed"] = re.sub(r"^(?:accessed|retrieved)\s*:?\s*", "", bare, flags=re.I)
                continue
            if low in ("in press", "forthcoming", "accepted"):
                out["note"] = bare
                continue
            if _THESIS_RE.search(bare) and len(bare) < 60:
                out["type"] = "thesis"
                out["note"] = bare
                continue
            if _CONFERENCE_RE.search(bare) and "container" not in out and not seen_year:
                out["container"] = bare
                out["type"] = "conference"
                continue
            if seen_year:
                post.append(tok)
                continue
            if ":" in bare and sent_colon is None and not re.search(r"https?:", bare):
                left, _, right = bare.partition(":")
                sent_colon = (sent_words + [left.strip()], [right.strip()])
                sent_words = []
                continue
            if sent_colon is not None:
                sent_colon[1].append(bare)
            else:
                sent_words.append(bare)
        if sent_colon is not None:
            colon = sent_colon
            pre_words += sent_words
        elif len(sentences) > 1 and s_idx < len(sentences) - 1:
            numbers += sent_words
        else:
            pre_words += sent_words

    publisher = place = ""
    if colon is not None:
        left, right = ", ".join(colon[0]), ", ".join(colon[1])
        place_first = (_looks_like_place(left) or _is_publisher(right)) and not (
            _is_publisher(left) and not _is_publisher(right)
        )
        if not place_first and not _is_publisher(left) and not _is_publisher(right):
            place_first = layout == "author_date"
        publisher, place = (right, left) if place_first else (left, right)
        numbers += pre_words
    elif pre_words:
        idx = next((i for i, w in enumerate(pre_words) if _is_publisher(w)), None)
        city_state = len(pre_words) == 2 and re.fullmatch(r"[A-Z]{2}|D\.C\.", pre_words[1])
        if idx is None and (city_state or out.get("type") == "conference"):
            place = ", ".join(pre_words)
        else:
            idx = idx or 0
            numbers += pre_words[:idx]
            publisher = pre_words[idx]
            place = ", ".join(pre_words[idx + 1 :])
    if publisher:
        out["publisher"] = publisher
    if place:
        out["place"] = place
    if numbers:
        out["number"] = ", ".join(([out["number"]] if out.get("number") else []) + numbers)
    if post:
        out["extra"] = ", ".join(post)
    return out


_TITLE_EDITION_RE = re.compile(
    r"(?:\s*\((?P<a>\w+)\s+ed(?:n|ition)?\.?\)|,\s*(?P<b>\w+)\s+ed(?:n|ition)?\.?)\s*$",
    re.IGNORECASE,
)


_TITLE_REPORT_RE = re.compile(
    r"\s*\((?P<num>(?:Technical\s+)?(?:Report|Rep\.)\s+(?:No\.\s*)?[^()]+)\)$"
)


_BRACKET_THESIS_RE = re.compile(
    r"^(?P<title>[^\[\]]+?)\s*\[(?P<note>[^\[\],]*\b(?:thesis|dissertation)\b[^\[\],]*)"
    r"(?:,\s*(?P<pub>[^\[\]]+))?\]\.?(?P<rest>.*)$",
    re.IGNORECASE,
)
_TITLE_THESIS_RE = re.compile(
    r"\s*\[(?P<note>[^\[\],]*\b(?:thesis|dissertation)\b[^\[\],]*)(?:,\s*(?P<pub>[^\[\]]+))?\]$",
    re.IGNORECASE,
)


def _split_title(rest: str, year: str | None) -> tuple[str, dict]:
    """Split "Title. Journal, Vol, Pages" into a title and the parsed tail.

    An edition written after a book title ("Title (5th ed.)", "Title, fifth ed.")
    is returned as ``edition``.
    """
    m = _BRACKET_THESIS_RE.match(rest.strip())
    if m:
        tail = {"note": m.group("note").strip(), "type": "thesis"}
        if m.group("pub"):
            tail["publisher"] = m.group("pub").strip()
        if m.group("rest").strip(" ."):
            tail["rest"] = m.group("rest").strip()
        return m.group("title").strip().rstrip("."), tail
    title, tail = _split_title_raw(rest, year)
    m = re.match(r"(Part\s+[\w\-]+:\s.+?)\.\s+(?=\S)", tail.get("rest", ""))
    if m:
        title = f"{title}. {m.group(1)}"
        tail = {**tail, "rest": tail["rest"][m.end() :]}
    m = _TITLE_REPORT_RE.search(title)
    if m and not tail.get("container") and not tail.get("number"):
        tail = {**tail, "number": m.group("num"), "type": "report"}
        title = title[: m.start()].rstrip(" ,")
    m = re.search(rf"\s*\((?P<num>{_REPORT_DESIGNATION_RE.pattern})\)$", title)
    if m and not tail.get("container") and not tail.get("number"):
        tail = {**tail, "number": m.group("num"), "type": "report"}
        title = title[: m.start()].rstrip(" ,")
    m = _TITLE_THESIS_RE.search(title)
    if m and not tail.get("container"):
        extra = {"note": m.group("note").strip(), "type": "thesis"}
        if m.group("pub"):
            extra["publisher"] = m.group("pub").strip()
        tail = {**tail, **extra}
        title = title[: m.start()].rstrip(" ,")
    m = _TITLE_EDITION_RE.search(title)
    if m and not tail.get("container"):
        tail = {**tail, "edition": m.group("a") or m.group("b")}
        title = title[: m.start()].rstrip(" ,")
    return title, tail


def _split_title_raw(rest: str, year: str | None) -> tuple[str, dict]:
    rest = rest.strip()
    m = re.search(r",\s+in:\s", rest)
    if m and not re.search(r"[.?!]\s", rest[: m.start()]):
        return rest[: m.start()].strip(), {"rest": rest[m.start() + 1 :].strip()}
    if rest and rest[0] in _OPEN_QUOTES:
        close = min((i for i in (rest.find(q, 1) for q in _CLOSE_QUOTES) if i > 0), default=-1)
        if close > 0:
            title = rest[1:close].strip().rstrip(",.").strip()
            tail = rest[close + 1 :].strip().lstrip(".,;: ")
            parsed = _parse_tail(tail, year, quoted=True)
            return title, (parsed or ({"rest": tail} if tail.rstrip(".") else {}))
    for m in re.finditer(r"[.?!](?=\s+\S)", rest):
        right = rest[m.end() :].strip()
        parsed = _parse_tail(right, year)
        if parsed:
            title = rest[: m.end()].strip()
            return (title[:-1] if title.endswith(".") else title), parsed
        if m.group() in "?!" and re.match(r"In:?\s+[A-Z]", right):
            return rest[: m.end()].strip(), {"rest": right}
        book = re.match(r"In\s+([A-Z][^.]*)\.\s", right)
        if m.group() == "." and book and _CONFERENCE_RE.search(book.group(1)):
            return rest[: m.start()].strip(), {"rest": right}
    m = re.search(r"(?<!\b[A-Z])[.?!]\s+", rest)
    if m:
        title = rest[: m.start() + 1].strip()
        title = title[:-1] if title.endswith(".") else title
        return title, {"rest": rest[m.end() :].strip()}
    if "; " in rest:
        title, _, tail = rest.partition("; ")
        return title.strip(), {"rest": tail.strip()}
    if ", " in rest:
        title, _, tail = rest.partition(", ")
        return title.strip(), {"rest": tail.strip()}
    return rest.rstrip("."), {}


def _parse_author_date(work: str, year: str | None) -> dict | None:
    """Authors (Year). Title. ... -- APA, Harvard, ASCE, KSCE, ACI parenthetical."""
    if year:
        y = re.escape(year[:4])
        pattern = rf"\(\s*{y}([a-z])?\s*\)|(?<![\w\-]){y}([a-z])?(?![\w\-])"
    else:
        pattern = r"\(\s*n\.\s?d\.\s*\)()()|(?<![\w.])n\.\s?d\.(?=[\s,]|$)()()"
    for m in re.finditer(pattern, work):
        block = work[: m.start()].strip().rstrip(",")
        after = work[m.end() :]
        parenthesised = m.group(0).startswith("(")
        if after.strip() and not re.match(r"\s*[.,:]", after) and not parenthesised and year:
            continue
        if block.endswith(":") and _STANDARD_RE.match(block):
            continue
        names = parse_authors(block)
        if not parenthesised and (not names or all(a.literal for a in names[0])):
            names = full_name_authors(block) or names
        names = names or _corporate_author(block)
        if not names:
            continue
        title, tail = _split_title(after.lstrip(" .,:"), year)
        if not title:
            continue
        out = {"authors": names[0], "et_al": names[1], "title": title, "_layout": "author_date"}
        out.update(tail)
        suffix = m.group(1) or m.group(2)
        if suffix:
            out["year_suffix"] = suffix
        return out
    return None


_KSSC_HEAD_RE = re.compile(r"^(?P<authors>.+?)\s*\(\s*(?P<year>\d{4})(?P<sfx>[a-z])?\s*\)\s+(?=\S)")
_KSSC_VOL_RE = re.compile(r"^Vol\.\s?(?P<v>\d+[A-Za-z]?)$")
_KSSC_NO_RE = re.compile(r"^No\.\s?(?P<v>[\w\-]+)$")
_KSSC_PP_RE = re.compile(rf"^pp\.\s?(?P<v>{_PAGES})$")
_KSSC_DEGREE_RE = re.compile(
    r"^(?:Ph\.\s?D\.|Doctoral|Master'?s|M\.\s?S\.|M\.\s?Sc\.)\s*(?:Dissertation|Thesis)$",
    re.IGNORECASE,
)
_KSSC_REPORT_RE = re.compile(r"\bReport\b|\bSpecial Publication\b", re.IGNORECASE)
_KSSC_EDITION_RE = re.compile(r"\s*\((?P<ed>\d+(?:st|nd|rd|th))\s+[Ee]d\.\)$")


def _kssc_society(token: str) -> bool:
    """A society or publisher between the journal name and the volume ("KSSC", "Elsevier")."""
    bare = token.strip()
    if re.fullmatch(r"[A-Z][A-Za-z&]{1,9}", bare) and sum(c.isupper() for c in bare) >= 2:
        return True
    return bool(re.fullmatch(r"(?:Elsevier|Springer|Wiley|Taylor & Francis|Sage)(?:\s+\w+)?", bare))


def _parse_kssc(work: str, year: str | None) -> dict | None:
    """J. Korean Soc. Steel Constr. (한국강구조학회 논문집): one comma-separated sentence::

        Ga, N.D., Lee, G.J., and Cho, A.R. (1996) Composite Behaviors of Shear Studs,
        Journal of Korean Society of Steel Construction, KSSC, Vol.11, No.1,
        pp.111-120 (in Korean).

    Only entries with a parenthesised year followed directly by the title (no period)
    and a KSSC detail token (``Vol.11``, ``pp.222-232``, a degree or a report) qualify.
    """
    m = _KSSC_HEAD_RE.match(work)
    if not m or (year and m.group("year") != year[:4]):
        return None
    rest = work[m.end() :].strip().rstrip(".").strip()
    if re.search(r"[\"“”]", rest) or rest.startswith((".", ",")):
        return None
    tokens = _split_top_level(rest, ",")
    if len(tokens) < 2:
        return None

    def kind(tok: str) -> str:
        if _KSSC_VOL_RE.match(tok):
            return "vol"
        if _KSSC_NO_RE.match(tok):
            return "no"
        if _KSSC_PP_RE.match(tok):
            return "pp"
        if _KSSC_DEGREE_RE.match(tok):
            return "degree"
        if _KSSC_REPORT_RE.search(tok) and re.search(r"\d", tok):
            return "report"
        return ""

    marks = [i for i, t in enumerate(tokens) if kind(t)]
    if not marks:
        if len(tokens) >= 2 and _known_journal(tokens[-1]) and not re.search(r"\.\s", tokens[0]):
            names = parse_authors(m.group("authors")) or _corporate_author(m.group("authors"))
            if names:
                return {
                    "authors": names[0],
                    "et_al": names[1],
                    "title": ", ".join(tokens[:-1]),
                    "container": tokens[-1],
                    "type": "article",
                    "_layout": "kssc",
                }
        return None
    first = marks[0]
    if re.search(r"[a-z]{3}\.\s+[A-Z][a-z]{3,}\s+[a-z]", tokens[0]):
        return None
    names = parse_authors(m.group("authors")) or _corporate_author(m.group("authors"))
    if not names:
        return None
    out: dict = {"authors": names[0], "et_al": names[1], "_layout": "kssc"}
    if m.group("sfx"):
        out["year_suffix"] = m.group("sfx")
    pre, post = tokens[:first], tokens[first:]
    if kind(post[0]) in ("degree", "report"):
        out["type"] = "thesis" if kind(post[0]) == "degree" else "report"
        out["title"] = ", ".join(pre)
        out["note" if out["type"] == "thesis" else "number"] = post[0]
        after = post[1:]
        if after:
            out["publisher"] = after[0]
        if len(after) > 1:
            out["place"] = ", ".join(after[1:])
        return out
    for tok in post:
        k = kind(tok)
        if k == "vol":
            out["volume"] = _KSSC_VOL_RE.match(tok).group("v")
        elif k == "no":
            out["issue"] = _KSSC_NO_RE.match(tok).group("v")
        elif k == "pp":
            out["pages"] = _KSSC_PP_RE.match(tok).group("v")
        elif re.fullmatch(r"[A-Za-z]?\d+[A-Za-z]?", tok) and "volume" in out:
            out["article_number"] = tok
        else:
            return None
    if len(pre) < 2:
        return None
    pre = _merge_edited_by(pre)
    edited = next((i for i, t in enumerate(pre) if t.startswith("Edited by ")), None)
    conf = next((i for i, t in enumerate(pre) if i and _CONFERENCE_RE.search(t)), None)
    if edited and edited >= 2:
        editors = parse_authors(pre[edited][len("Edited by ") :])
        if not editors:
            return None
        out.update(container=pre[edited - 1], editors=editors[0], type="chapter")
        out["title"] = ", ".join(pre[: edited - 1])
        after = pre[edited + 1 :]
    elif conf is not None:
        out.update(container=pre[conf], type="conference", title=", ".join(pre[:conf]))
        after = pre[conf + 1 :]
    else:
        if len(pre) >= 3 and _kssc_society(pre[-1]):
            out["publisher"] = pre[-1]
            pre = pre[:-1]
        out.update(container=pre[-1], type="article", title=", ".join(pre[:-1]))
        after = []
    if after:
        out["publisher"] = after[0]
        if len(after) > 1:
            out["place"] = ", ".join(after[1:])
    ed = _KSSC_EDITION_RE.search(out["title"])
    if ed:
        out["title"] = out["title"][: ed.start()]
        out["edition"] = ed.group("ed")
    return out


_JKSMI_HEAD_RE = re.compile(
    r"^(?P<authors>.+?)\s*\(\s*(?P<year>\d{4})(?P<sfx>[a-z])?\s*\),\s+(?=\S)"
)
_JKSMI_VOL_RE = re.compile(r"^(?P<v>\d+[A-Za-z]?)(?:\((?P<i>[^()]+)\))?$")
_JKSMI_PAGES_RE = re.compile(r"^[A-Za-z]?\d+[A-Za-z]?\s*[-\u2013]\s*[A-Za-z]?\d+[A-Za-z]?$")


def _jksmi_authors(block: str) -> tuple[list[Author], bool] | None:
    names = parse_authors(block)
    if names:
        return names
    text = block.strip().rstrip(",").strip()
    if re.fullmatch(r"[A-Z][^()]{2,80}\([A-Z][A-Za-z&]{1,12}\)", text):
        return [Author(literal=text)], False
    return _corporate_author(block)


def _publishes(token: str) -> bool:
    return not _is_designation(token) and (_kssc_society(token) or _is_publisher(token))


def _parse_jksmi(work: str, year: str | None) -> dict | None:
    """J. Korea Inst. Struct. Maint. Insp. (한국구조물진단유지관리공학회 논문집)::

        Barone, G., and Frangopol, D. M. (2014), Title, Structural Safety, Elsevier,
        48, 40–50.
        Ministry of Land, Infrastructure and Transport (MOLIT) (2012), Title, MOLIT,
        Sejong, Korea (in Korean).

    A comma after the parenthesised year, then comma-separated elements: the journal
    (with an optional society or publisher) before ``volume(issue)`` and pages, or
    the publisher and place of a book or report.
    """
    m = _JKSMI_HEAD_RE.match(work)
    if not m or (year and m.group("year") != year[:4]):
        return None
    rest = work[m.end() :].strip().rstrip(".").strip()
    if re.search(r"[\"“”]", rest) or rest.startswith((".", ",")):
        return None
    tokens = _split_top_level(rest, ",")
    if len(tokens) < 2:
        return None
    if re.search(r"[a-z]{3}\.\s+[A-Z][a-z]{3,}\s+[a-z]", tokens[0]):
        return None
    names = _jksmi_authors(m.group("authors"))
    if not names:
        return None
    out: dict = {"authors": names[0], "et_al": names[1], "_layout": "jksmi"}
    if m.group("sfx"):
        out["year_suffix"] = m.group("sfx")
    body = list(tokens)
    if len(body) == 2 and _known_journal(body[-1]):
        out.update(title=body[0], container=body[-1], type="article")
        return out
    if len(body) >= 3 and re.fullmatch(r"\d+\s*pp?\.?", body[-1]):
        out["extent"] = re.sub(r"\s*pp?\.?$", " pp.", body.pop())
    page = ""
    last = body[-1]
    if len(body) >= 3 and (_JKSMI_PAGES_RE.match(last) or re.fullmatch(r"[A-Za-z]?\d+", last)):
        page = body[-1]
        vol = _JKSMI_VOL_RE.match(body[-2])
        if vol and len(body) >= 4:
            body = body[:-2]
            if len(body) >= 3 and _kssc_society(body[-1]):
                out["publisher"] = body.pop()
            out.update(container=body[-1], title=", ".join(body[:-1]), volume=vol.group("v"))
            if vol.group("i"):
                out["issue"] = vol.group("i")
            out["type"] = "conference" if _CONFERENCE_RE.search(body[-1]) else "article"
            if _JKSMI_PAGES_RE.match(page):
                out["pages"] = re.sub(r"\s*[-\u2013]\s*", "-", page)
            else:
                out["article_number"] = page
            return out
        if not _JKSMI_PAGES_RE.match(page):
            return None
        body = body[:-1]
        out["pages"] = re.sub(r"\s*[-\u2013]\s*", "-", page)
    body = _merge_edited_by(body)
    edited = next((i for i, t in enumerate(body) if t.startswith("Edited by ")), None)
    deg = next(
        (
            i
            for i, t in enumerate(body)
            if i and (_KSSC_DEGREE_RE.match(t) or re.fullmatch(r"(?i)thesis|dissertation", t))
        ),
        None,
    )
    if edited and edited >= 2:
        editors = parse_authors(body[edited][len("Edited by ") :])
        if not editors:
            return None
        out.update(
            title=", ".join(body[: edited - 1]), container=body[edited - 1],
            editors=editors[0], type="chapter",
        )  # fmt: skip
        after = body[edited + 1 :]
    elif deg is not None:
        out.update(type="thesis", title=", ".join(body[:deg]), note=body[deg])
        after = body[deg + 1 :]
    else:
        conf = next((i for i, t in enumerate(body) if i and _CONFERENCE_RE.search(t)), None)
        if conf is not None:
            out.update(type="conference", title=", ".join(body[:conf]), container=body[conf])
            after = body[conf + 1 :]
        else:
            pub = next(
                (
                    i
                    for i, t in enumerate(body)
                    if i and (_is_designation(body[i - 1]) or _publishes(t))
                ),
                None,
            )
            if pub is None:
                return None
            head, after = body[:pub], body[pub:]
            out["type"] = "book"
            while len(head) >= 2:
                tok = head[-1]
                ed = re.fullmatch(r"(?i)(\d+(?:st|nd|rd|th)|[a-z]+)\s+ed(?:ition|\.)?", tok)
                if ed and (ed.group(1)[0].isdigit() or ed.group(1).lower() in _ORDINALS.values()):
                    out["edition"] = ed.group(1)
                elif re.search(r"\d", tok) and re.fullmatch(r"[A-Z][\w./ -]*\d[\w./-]*", tok):
                    out["number"] = tok
                    out["type"] = "standard" if _STANDARD_RE.match(tok) else "report"
                else:
                    break
                head = head[:-1]
            out["title"] = ", ".join(head)
    if out.get("number") and len(after) == 2 and re.fullmatch(r"[A-Z]{2}", after[1]):
        out["place"], after = ", ".join(after), []
    if after:
        out["publisher"] = after[0]
    if len(after) > 1:
        out["place"] = ", ".join(after[1:])
    if not out.get("title"):
        return None
    return out


_COSEIK_PP_RE = re.compile(
    r"^pp\.\s?(?P<a>[A-Za-z]?\d+[A-Za-z]?)\s*[~\u223c\u301c]\s*(?P<b>[A-Za-z]?\d+[A-Za-z]?)$"
)
_COSEIK_P_RE = re.compile(r"^p\.\s?(?P<n>[A-Za-z]?\d+[A-Za-z]?)$")
_COSEIK_VOL_RE = re.compile(r"^(?P<v>\d+[A-Za-z]?)(?:\((?P<i>[^()]+)\))?$")


def _parse_coseik(work: str, year: str | None) -> dict | None:
    """J. Comput. Struct. Eng. Inst. Korea (한국전산구조공학회 논문집)::

        Elkady, A., Lignos, D.G. (2015) Title, Earthq. Eng. Struct. Dyn., 44(8),
        pp.1289~1307.
        Connor, J.J. (1976) Analysis of Structural Member System, Ronald Press
        Company, New York, p.342.
        ATC (1996) Title, ATC-40, Applied Technology Council, California, p.630.

    Only entries that end in a tilde page range (``pp.893~895``) or a ``p.N`` token
    qualify; ``p.N`` is an article number after a volume and the page count of a
    book or report otherwise.
    """
    m = _KSSC_HEAD_RE.match(work)
    if not m or (year and m.group("year") != year[:4]):
        return None
    rest = work[m.end() :].strip().rstrip(".").strip()
    if re.search(r"[\"“”]", rest) or rest.startswith((".", ",")):
        return None
    tokens = _split_top_level(rest, ",")
    if len(tokens) < 3:
        return None
    last = tokens[-1]
    pp, single = _COSEIK_PP_RE.match(last), _COSEIK_P_RE.match(last)
    unpaged = _COSEIK_VOL_RE.match(last) and tokens[-2][-1] == "." and _known_journal(tokens[-2])
    if not (pp or single or unpaged):
        return None
    if re.search(r"[a-z]{3}\.\s+[A-Z][a-z]{3,}\s+[a-z]", tokens[0]):
        return None
    names = parse_authors(m.group("authors")) or _corporate_author(m.group("authors"))
    if not names:
        return None
    out: dict = {"authors": names[0], "et_al": names[1], "_layout": "coseik"}
    if m.group("sfx"):
        out["year_suffix"] = m.group("sfx")
    body = tokens if unpaged else tokens[:-1]
    vol = _COSEIK_VOL_RE.match(body[-1]) if len(body) >= 3 else None
    if vol:
        container = body[-2]
        out.update(title=", ".join(body[:-2]), container=container, volume=vol.group("v"))
        if vol.group("i"):
            out["issue"] = vol.group("i")
        out["type"] = "conference" if _CONFERENCE_RE.search(container) else "article"
        if pp:
            out["pages"] = f"{pp.group('a')}-{pp.group('b')}"
        elif single:
            out["article_number"] = single.group("n")
        return out
    if pp:
        if len(body) < 2:
            return None
        body = _merge_edited_by(body)
        edited = next((i for i, t in enumerate(body) if t.startswith("Edited by ")), None)
        if edited and edited >= 2:
            editors = parse_authors(body[edited][len("Edited by ") :])
            if not editors:
                return None
            after = body[edited + 1 :]
            out.update(
                title=", ".join(body[: edited - 1]), container=body[edited - 1],
                editors=editors[0], type="chapter",
            )  # fmt: skip
            if after:
                out["publisher"] = after[0]
            if len(after) > 1:
                out["place"] = ", ".join(after[1:])
            out["pages"] = f"{pp.group('a')}-{pp.group('b')}"
            return out
        out.update(title=", ".join(body[:-1]), container=body[-1], type="conference")
        out["pages"] = f"{pp.group('a')}-{pp.group('b')}"
        if not _CONFERENCE_RE.search(body[-1]):
            out["type"] = "chapter"
        return out
    out["extent"] = f"{single.group('n')} pp."
    deg = next((i for i, t in enumerate(body) if i and _KSSC_DEGREE_RE.match(t)), None)
    if deg is not None:
        out.update(type="thesis", title=", ".join(body[:deg]), note=body[deg])
        after = body[deg + 1 :]
        if after:
            out["publisher"] = after[0]
        if len(after) > 1:
            out["place"] = ", ".join(after[1:])
        return out
    if len(body) < 3:
        return None
    out["publisher"], out["place"] = body[-2], body[-1]
    title = body[:-2]
    if len(title) >= 2 and (m_ed := _EDITION_RE.match(title[-1])):
        out["edition"] = m_ed.group("ed")
        title.pop()
    if (
        len(title) >= 2
        and re.search(r"\d", title[-1])
        and re.fullmatch(
            r"(?:[A-Z][\w./]*[\s-]?)+\d[\w./-]*|(?i:(?:report|rep\.|no\.)\s.+)", title[-1]
        )
    ):
        out["number"] = title.pop()
        out["type"] = "report"
    else:
        out["type"] = "book"
    out["title"] = ", ".join(title)
    ed = re.search(r"\s*\((?P<ed>\d+(?:st|nd|rd|th))\s+[Ee]d\.\)$", out["title"])
    if ed:
        out["title"] = out["title"][: ed.start()]
        out["edition"] = ed.group("ed")
    return out


def _merge_edited_by(tokens: list[str]) -> list[str]:
    """Rejoin "Edited by Frost, W., and Smith, J." split at its commas."""
    out: list[str] = []
    for tok in tokens:
        if (
            out
            and out[-1].startswith("Edited by ")
            and (
                re.fullmatch(r"(?:[A-Z]\.\s?-?)+", tok)
                or re.match(r"and\s+[^,]+$", tok)
                or (re.fullmatch(r"[A-Z][\w'\-]+", tok) and re.search(r"[A-Z]\.$", out[-1]))
            )
        ):
            out[-1] = f"{out[-1]}, {tok}"
        else:
            out.append(tok)
    return out


_KCI_SPLIT_RE = re.compile(r"(?<!\b[A-Z])(?<!\bNo)(?<!\bVol)(?<!\bpp)(?<!\bed)\.\s+(?=[A-Z(\d])")
_KCI_THESIS_RE = re.compile(
    r"^(?:Ph\.\s?D\.|Doctoral|Master'?s|M\.\s?S\.?|M\.\s?Sc\.?)\s*(?:Thesis|Dissertation)$",
    re.IGNORECASE,
)
_KCI_STANDARD_TITLE_RE = re.compile(
    r"^(?P<title>.+?)\s*\((?P<num>[^()]+)\)(?:\s+(?!and\s)(?P<rest>.+))?$"
)


def _parse_kci(work: str, year: str | None) -> dict | None:
    """J. Korea Concr. Inst. (한국콘크리트학회 논문집) books, reports, theses and standards::

        Bishop, A. W. (1993) Title. USA, Illinois: Portland Cement Association. No. CM-92.
        Jayapalan, P., and Raj, A. (2013) Title. Ph.D. Thesis. Georgia Institute of Technology.
        KCI (2024) Title (KCS 14 20 10). Sejong, Korea: Ministry of Land, ... (KCI).

    The year is in parentheses without a period; the elements are sentences.  Journal
    articles ("Title. ACI Structural Journal 79(4), 257-269.") are left to the
    general author-date parser.
    """
    m = _KSSC_HEAD_RE.match(work)
    if not m or (year and m.group("year") != year[:4]):
        return None
    rest = work[m.end() :].strip()
    if re.search(r"[\"“”]", rest):
        return None
    sentences = [s.strip().rstrip(".").strip() for s in _KCI_SPLIT_RE.split(rest)]
    sentences = [s for s in sentences if s]
    if not sentences:
        return None
    out: dict = {"title": sentences[0]}
    m_ed = _TITLE_EDITION_RE.search(sentences[0])
    if m_ed:
        out["title"], out["edition"] = (
            sentences[0][: m_ed.start()],
            m_ed.group("a") or m_ed.group("b"),
        )
    std = _KCI_STANDARD_TITLE_RE.match(sentences[0])
    if std and _STANDARD_RE.match(std.group("num")):
        out["title"], out["number"], out["type"] = std.group("title"), std.group("num"), "standard"
        if std.group("rest"):
            sentences.insert(1, std.group("rest").rstrip("."))
    elif len(sentences) < 2:
        return None
    for sentence in sentences[1:]:
        if _KCI_THESIS_RE.match(sentence):
            out["type"], out["note"] = "thesis", sentence
        elif out.get("type") == "thesis" and "publisher" not in out:
            out["publisher"] = sentence
        elif re.match(r"^No\.\s*\S", sentence) or _REPORT_RE.search(sentence):
            out["number"] = re.sub(r"^No\.\s*", "", sentence)
            out.setdefault("type", "report")
        elif m_ed := _EDITION_RE.match(sentence):
            out["edition"] = m_ed.group("ed")
        elif (m_pp := re.fullmatch(rf"(?:pp?\.?\s*)?({_PAGES})", sentence)) and re.search(
            r"\d\s*[-\u2013]\s*\d", sentence
        ):
            out["pages"] = m_pp.group(1)
        elif "place" not in out and "container" in out and _looks_like_place(sentence):
            out["place"] = sentence
        elif m_in := re.match(r"^In:?\s+(?P<c>[^,]+)(?:,\s*(?P<r>.+))?$", sentence):
            out["container"] = m_in.group("c").strip()
            if m_in.group("r"):
                key = "place" if _looks_like_place(m_in.group("r")) else "number"
                out[key] = m_in.group("r").strip()
            out["type"] = "conference" if _CONFERENCE_RE.search(sentence) else "chapter"
        elif ":" in sentence and "publisher" not in out and not _parse_tail(sentence, year):
            place, _, publisher = sentence.rpartition(":")
            out["place"], out["publisher"] = place.strip(), publisher.strip()
        elif (
            "publisher" not in out
            and not re.search(r"\d", sentence)
            and (_kssc_society(sentence) or _is_publisher(sentence))
            and not re.search(r"\b(?:Journal|Transactions|Review|Letters)\b", sentence)
        ):
            publisher, _, place = sentence.partition(", ")
            if place and _is_publisher(publisher) and not _is_publisher(place):
                out["publisher"], out["place"] = publisher, place
            else:
                out["publisher"] = sentence
        else:
            return None
    if "publisher" not in out and out.get("type") not in ("thesis", "conference", "chapter"):
        return None
    names = parse_authors(m.group("authors")) or _corporate_author(m.group("authors"))
    if not names:
        return None
    out.update({"authors": names[0], "et_al": names[1], "_layout": "kci"})
    if m.group("sfx"):
        out["year_suffix"] = m.group("sfx")
    out.setdefault("type", "book")
    return out


_NLM_NAME_RE = re.compile(
    r"^(?P<family>[^\W\d_][\w'\-]*(?:\s[a-z]+)*(?:\s[^\W\d_][\w'\-]+)*?)"
    rf"(?:\s(?P<suffix>{_SUFFIX}))?\s(?P<ini>[A-Z](?:-?[A-Z]){{0,3}})$"
)
_NLM_SPLIT_RE = re.compile(
    r"(?<!\bNo)(?<!\bVol)(?<!\bSt)\.\s+(?=[A-Z\[(]|p\.\s)|(?<!\bNo)(?<!\bp)\.\s+(?=\d)"
)
_NLM_DATE = (
    r"(?P<year>(?:18|19|20)\d{2})(?P<sfx>[a-z])?"
    r"(?:\s(?P<mon>[A-Z][a-z]{2}(?:-[A-Z][a-z]{2})?(?:\s\d{1,2}(?:-\d{1,2})?)?))?"
)
_NLM_ARTICLE_RE = re.compile(rf"^(?P<journal>.+?)\.\s{_NLM_DATE};(?P<loc>[^;\s]+)\.?$")
_NLM_LOC_RE = re.compile(r"^(?P<vol>[^():]+)?(?:\((?P<iss>[^()]+)\))?(?::(?P<pages>.+))?$")
_NLM_PUB_RE = re.compile(rf"^(?P<pub>.+?);\s*c?{_NLM_DATE}(?:\s*\[cited\s(?P<cited>[^\]]+)\])?$")
_NLM_THESIS_RE = re.compile(
    r"\s*\[(?P<kind>[^\[\]]*(?:dissertation|thesis)[^\[\]]*)\]$", re.IGNORECASE
)


def _nlm_authors(block: str) -> tuple[list[Author], bool] | None:
    authors: list[Author] = []
    et_al = False
    for tok in (t.strip() for t in block.split(",")):
        if tok.lower() in ("et al", "et al."):
            et_al = True
            continue
        m = _NLM_NAME_RE.match(tok)
        if not m or et_al:
            return None
        given = "".join(c + "." if c.isalpha() else c for c in m.group("ini"))
        authors.append(
            Author(family=m.group("family"), given=given, suffix=m.group("suffix") or "")
        )
    return (authors, et_al) if authors else None


def _parse_nlm(work: str, year: str | None) -> dict | None:
    """NLM / Citing Medicine (J. Earthq. Eng. Soc. Korea, 한국지진공학회 논문집)::

        Ghith A, Ezzeldin M. Title. J Struct Eng. 2019 Aug;145(8):04019080.
        Federal Emergency Management Agency. Title. 2nd ed. Washington (DC):
        Federal Emergency Management Agency; c2018 Dec. 340 p. Report No.: FEMA P-58-1.
        Author A. Title [dissertation]. Place: University; 2002.

    Author names without periods ("Eem SH") or a corporate author, then elements
    separated by periods; the date follows the journal ("2018 Apr;22(3):113-119")
    or the publisher ("Place: Publisher; c2002").
    """
    parts = re.split(r"(?<!\b[JS]r)\.\s", work, maxsplit=1)
    if len(parts) < 2 or not parts[1]:
        return None
    head, rest = parts
    names = _nlm_authors(head)
    corporate = None
    standard = None
    if names is None:
        sm = _STANDARD_RE.match(head)
        if sm and sm.end() == len(head):
            standard = head
        elif re.search(r"\d|\b[A-Z]\.", head) or len(head) > 120:
            return None
        else:
            corporate = head
    out: dict = {"_layout": "nlm"}
    if standard:
        out["number"], out["type"] = standard, "standard"
    elif names:
        out["authors"], out["et_al"] = names
    else:
        out["authors"], out["et_al"] = [Author(literal=corporate)], False
    rest = rest.strip()
    title, tsep, tail = rest.partition(". ")
    article_ok = tsep and not standard and not (corporate and "," in corporate)
    m = _NLM_ARTICLE_RE.match(tail) if article_ok else None
    if m and not re.search(r"[:;]\s", m.group("journal")):
        loc = _NLM_LOC_RE.match(m.group("loc").rstrip("."))
        if not loc:
            return None
        out.update(title=title.strip(), container=m.group("journal").strip(), type="article")
        out["_year"] = m.group("year")
        if m.group("sfx"):
            out["year_suffix"] = m.group("sfx")
        if m.group("mon"):
            out["month"] = m.group("mon")
        if loc.group("vol"):
            out["volume"] = loc.group("vol").strip()
        if loc.group("iss"):
            out["issue"] = loc.group("iss").strip()
        if loc.group("pages"):
            pages = loc.group("pages").strip()
            out["pages" if re.search(r"\d\s*-\s*\d", pages) else "article_number"] = pages
        if year and out["_year"] != year[:4]:
            return None
        return out
    sentences = [x.strip() for x in _NLM_SPLIT_RE.split(rest.rstrip("."))]
    pub_at = next((i for i, x in enumerate(sentences) if i and _NLM_PUB_RE.match(x)), None)
    if pub_at is None:
        return None
    pm = _NLM_PUB_RE.match(sentences[pub_at])
    place, colon, publisher = pm.group("pub").partition(": ")
    if colon:
        out["place"], out["publisher"] = place.strip(), publisher.strip()
    else:
        out["publisher"] = pm.group("pub").strip()
    out["_year"] = pm.group("year")
    if pm.group("sfx"):
        out["year_suffix"] = pm.group("sfx")
    if pm.group("mon"):
        out["month"] = pm.group("mon")
    if pm.group("cited"):
        out["accessed"] = pm.group("cited")
    title_parts = [sentences[0]]
    for x in sentences[1:pub_at]:
        if m_ed := _EDITION_RE.match(x):
            out["edition"] = m_ed.group("ed")
        elif x.startswith("In: "):
            container = x[4:].strip()
            ed = re.match(r"^(?P<names>[^.]+?),\s*editors?$", container)
            if ed:
                editors = _nlm_authors(ed.group("names"))
                if not editors:
                    return None
                out["editors"] = editors[0]
                continue
            out["container"] = container
            out["type"] = "conference" if _CONFERENCE_RE.search(container) else "chapter"
        elif "container" not in out and _CONFERENCE_RE.search(x) and len(title_parts) == 1:
            out["container"], out["type"] = x, "conference"
        elif "container" not in out and "editors" in out:
            out["container"] = x
            out["type"] = "conference" if _CONFERENCE_RE.search(x) else "chapter"
        elif "number" not in out and (
            _is_designation(x) or re.fullmatch(r"[A-Z]{1,6}-?\d[\w.\-]*", x)
        ):
            out["number"] = x
            out["type"] = "standard" if _STANDARD_RE.match(x) else "report"
        else:
            title_parts.append(x)
    title = ". ".join(title_parts)
    tm = _NLM_THESIS_RE.search(title)
    if tm:
        title = title[: tm.start()]
        out["type"] = "thesis"
        kind = tm.group("kind")
        out["note"] = {
            "dissertation": "Ph.D. Dissertation",
            "master's thesis": "Master's Thesis",
        }.get(kind.lower(), kind)
    elif title.endswith(" [Internet]"):
        title = title[: -len(" [Internet]")]
        out["type"] = "web"
    out["title"] = title.strip()
    for x in sentences[pub_at + 1 :]:
        if m_x := re.fullmatch(r"(\d+)\s*p", x):
            out["extent"] = f"{m_x.group(1)} pp."
        elif m_p := re.fullmatch(r"p\.\s*(?P<p>" + _PAGES + ")", x):
            out["pages"] = m_p.group("p")
        elif x.startswith("Report No.:"):
            out["number"] = x[len("Report No.:") :].strip()
            out["type"] = "report"
        elif x.startswith("Available from:"):
            continue
        elif "number" not in out:
            out["number"] = x
            if _STANDARD_RE.match(x) or re.search(r"\bStd\b", x):
                out.setdefault("type", "standard")
        else:
            return None
    if year and out["_year"] != year[:4]:
        return None
    out.setdefault("type", "book")
    return out


_JAIK_HEAD_RE = re.compile(
    r"^(?P<authors>.+?)\s*\(\s*(?P<year>\d{4})(?P<sfx>[a-z])?\s*\)\.\s+(?=\S)"
)
_JAIK_VOL_RE = re.compile(r"^(?P<vol>\d+[A-Za-z]?)(?:\((?P<iss>[^()]+)\))?$")
_JAIK_DEGREE_RE = re.compile(
    r"^(?:(?:Ph\.\s?D\.|Doctoral|Master'?s|M\.\s?S\.|M\.\s?Sc\.)\s*)?(?:Dissertation|Thesis)$",
    re.IGNORECASE,
)


def _ltwa_word(word: str) -> bool:
    """An abbreviated journal word ("Eng", "Struct"), not one that ends titles ("arch", "Weld")."""
    from utils.journal_abbrev import LTWA

    global _LTWA_WORDS
    if _LTWA_WORDS is None:
        _LTWA_WORDS = {v.rstrip(".").lower() for v in LTWA.values() if v.endswith(".")}
        _LTWA_WORDS -= set(
            "arch clean coast coat front light model period plan press process stud test top "
            "weld".split()
        )
    return word[0].isupper() and word.lower() in _LTWA_WORDS


_LTWA_WORDS: set[str] | None = None


def _parse_jaik(work: str, year: str | None) -> dict | None:
    """J. Archit. Inst. Korea (대한건축학회논문집): APA head, then one comma-separated sentence::

    Kim, H. G., Yang, K. H., & Kim, J. P. (2024). Title, Journal of the Korea
    Concrete Institute, 36(6), 553-560.
    Hwang, J. H. (2013). Title, Thesis, Hanyang University, Korea.
    Amemiya, T. (1985). Advanced Econometrics, Cambridge, Harvard University Press, 135.
    MOLIT. (2021). KDS 14 20 66: Title, Sejong, Korea: MOLIT.
    """
    m = _JAIK_HEAD_RE.match(work)
    if not m or (year and m.group("year") != year[:4]):
        return None
    rest = work[m.end() :].strip().rstrip(".").strip()
    if not rest or re.search(r"[\"“”]", rest):
        return None
    if any(
        re.search(r"[?!]\s+\S", t) and not t.rstrip().endswith(("?", "!")) for t in rest.split(",")
    ):
        return None
    for brk in re.finditer(r"(\S+)\.(?=\s+\S)", rest):
        if "." not in brk.group(1) and not _ltwa_word(brk.group(1)):
            return None
    tokens = [t.strip() for t in _split_top_level(rest) if t.strip()]
    if len(tokens) < 2:
        return None
    block = m.group("authors").strip()
    names = parse_authors(block.replace(" & ", " and ")) or _corporate_author(block.rstrip("."))
    if not names and not re.search(r"\b[A-Z]\.|\d", block) and len(block) <= 120:
        names = ([Author(literal=block.rstrip(". "))], False)
    if not names:
        return None
    out: dict = {"authors": names[0], "et_al": names[1], "_layout": "jaik"}
    if m.group("sfx"):
        out["year_suffix"] = m.group("sfx")
    vol_at = next(
        (
            i
            for i, t in enumerate(tokens)
            if i >= 2 and _JAIK_VOL_RE.match(t) and not tokens[i - 1].isdigit()
        ),
        None,
    )
    degree_at = next((i for i, t in enumerate(tokens) if i and _JAIK_DEGREE_RE.match(t)), None)
    if (
        vol_at is not None
        and len(tokens) - vol_at <= 2
        and degree_at is None
        and ("(" in tokens[vol_at] or vol_at + 1 < len(tokens))
    ):
        vm = _JAIK_VOL_RE.match(tokens[vol_at])
        container_at = vol_at - 1
        if container_at >= 2 and _kssc_society(tokens[container_at]):
            out["publisher"] = tokens[container_at]
            container_at -= 1
        if re.search(r"[?!]\s", tokens[container_at]):
            return None
        out["container"] = tokens[container_at]
        out["title"] = ", ".join(tokens[:container_at])
        out["volume"] = vm.group("vol")
        if vm.group("iss"):
            out["issue"] = vm.group("iss")
        if vol_at + 1 < len(tokens):
            loc = tokens[vol_at + 1]
            if not re.fullmatch(_PAGES, loc):
                return None
            out["pages" if re.search(r"\d\s*[-–]\s*\d", loc) else "article_number"] = loc
        out["type"] = "conference" if _CONFERENCE_RE.search(out["container"]) else "article"
        return out if out["title"] else None
    if degree_at is not None:
        out["type"], out["note"] = "thesis", tokens[degree_at]
        out["title"] = ", ".join(tokens[:degree_at])
        after = tokens[degree_at + 1 :]
        if after and after[-1].isdigit():
            out["extent"] = after.pop()
        if after:
            out["publisher"] = after[0]
        if len(after) > 1:
            out["place"] = ", ".join(after[1:])
        return out
    if (
        degree_at is None
        and len(tokens) >= 3
        and re.fullmatch(r"\d+\s*[-\u2013]\s*\d+", tokens[-1])
        and any(_CONFERENCE_RE.search(t) for t in tokens[1:-1])
    ):
        conf_at = max(i for i, t in enumerate(tokens[:-1]) if i and _CONFERENCE_RE.search(t))
        out.update(title=", ".join(tokens[:conf_at]), container=tokens[conf_at], type="conference")
        out["pages"] = tokens[-1]
        middle = tokens[conf_at + 1 : -1]
        if middle:
            out["publisher"] = ", ".join(middle)
        return out
    if vol_at is None and degree_at is None and len(tokens) >= 2 and _known_journal(tokens[-1]):
        out.update(title=", ".join(tokens[:-1]), container=tokens[-1], type="article")
        return out
    ed_at = next((i for i, t in enumerate(tokens) if i and _EDITION_RE.match(t)), None)
    split = ed_at if ed_at is not None else 1
    title = ", ".join(tokens[:split])
    after = tokens[split:]
    std = re.match(r"^(?P<num>[^:]+?):\s+(?P<title>.+)$", title)
    if std and _STANDARD_RE.match(std.group("num")):
        out.update(number=std.group("num"), title=std.group("title"), type="standard")
        joined = ", ".join(after)
        place, colon, publisher = joined.rpartition(": ")
        if colon:
            out["place"], out["publisher"] = place, publisher
        elif joined:
            out["publisher"] = joined
        return out
    out["title"] = title
    if after and after[-1].isdigit():
        out["extent"] = after.pop()
    if after and (m_ed := _EDITION_RE.match(after[0])):
        out["edition"] = m_ed.group("ed")
        after = after[1:]
    if after and (_REPORT_RE.search(after[0]) or re.match(r"^No\.\s", after[0])):
        out["number"], out["type"] = after.pop(0), "report"
    if len(after) >= 2 and (
        (_is_publisher(after[0]) and not _is_publisher(after[-1]))
        or (_looks_like_place(after[-1]) and not _looks_like_place(after[0]))
    ):
        out["publisher"], out["place"] = after[0], ", ".join(after[1:])
    elif len(after) >= 2:
        out["place"], out["publisher"] = ", ".join(after[:-1]), after[-1]
    elif after:
        out["publisher"] = after[0]
    out.setdefault("type", "book")
    return out


def _inverted_names(block: str) -> tuple[list[Author], bool] | None:
    """'Vamvatsikos, Dimitrios, and C. Allin Cornell' (MLA, Chicago notes) -> authors."""
    text = block.strip().rstrip(".").strip()
    et_al = bool(_ET_AL_TAIL_RE.search(text))
    text = _ET_AL_TAIL_RE.sub("", text).strip().rstrip(",")
    family, comma, rest = text.partition(", ")
    given, *others = re.split(r",\s+and\s+|,\s+|\s+and\s+", rest)
    first = _full_name(f"{given} {family}") if comma and _is_surname(family) else None
    authors = [first, *(_full_name(name) for name in others)]
    return (authors, et_al) if None not in authors else None


def _is_book_chapter(tail: str) -> bool:
    """'Book, Publisher, Place, 2005, pp. 1-10' after a quoted title (ACI layout)."""
    tokens = _split_top_level(tail)
    return (
        len(tokens) > 3
        and bool(re.match(r"pp\.\s*\d", tokens[-1]))
        and not re.match(r"[Ii]n:?\s", tokens[0])
        and not re.search(r"\d", tokens[0])
        and not _EDITION_RE.match(tokens[0])
        and not _THESIS_RE.search(tokens[0])
        and not _CONFERENCE_RE.search(tokens[0])
        and not _is_publisher(tokens[0])
        and _is_publisher(tokens[1])
    )


def _parse_scopus(work: str, year: str | None) -> dict | None:
    """Vamvatsikos, D., Cornell, C.A. Title (2002) Journal, 31 (3), pp. 491-514. (Scopus)"""
    m = re.search(rf"\s\({year[:4]}\)\s+(?=\S)", work) if year else None
    if not m or parse_authors(work[: m.start()]):
        return None
    names = title = None
    for stop in re.finditer(r"\.(?=\s+\S)", work[: m.start()]):
        found = parse_authors(work[: stop.end()])
        if found:
            names, title = found, work[stop.end() : m.start()].strip()
    tail = _parse_tail(work[m.end() :], year) if names and title else None
    if not tail or not tail.get("container") or "volume" not in tail:
        return None
    return {"authors": names[0], "et_al": names[1], "title": title, "_layout": "scopus", **tail}


def _parse_quoted(work: str, year: str | None) -> dict | None:
    """Authors, "Title," Journal, V. x, No. y, Date, pp. z. -- ACI style."""
    m = re.search(r"[\"\u201c](.+?)[\"\u201d]", work)
    if not m:
        return None
    block = work[: m.start()].strip().rstrip(",")
    names = parse_authors(block) or _inverted_names(block) or _corporate_author(block)
    if not names:
        return None
    title = m.group(1).strip().rstrip(",.").strip()
    tail = work[m.end() :].strip().lstrip(".,;: ")
    out = {"authors": names[0], "et_al": names[1], "title": title, "_layout": "quoted"}
    tail_fields = _parse_tail(tail, year)
    if not tail_fields and _is_book_chapter(tail):
        tail = f"in: {tail}"
    out.update(tail_fields or ({"rest": tail} if tail.rstrip(".") else {}))
    return out


_ACI_NAME = (
    r"[A-Z][\w'’\-]+(?:\s[A-Z][\w'’\-]+)*,\s[A-Z]\.(?:[\s\-]?[A-Z]\.)*(?:,\s(?:Jr\.|Sr\.|I{2,3}))?"
)
_ACI_BOOK_RE = re.compile(
    rf"(?P<names>{_ACI_NAME}(?:(?:[;,]\s(?:and\s)?|\sand\s){_ACI_NAME})*),\s"
    r"(?P<body>[^\"\u201c]+,\s(?:19|20)\d{2}(?:,\s\d+\spp)?)\.?"
)
_NOT_A_BOOK_RE = re.compile(
    r"\b(?:V|No|Vol)\.\s?\d|\bpp\.\s?\d|,\s[Ii]n:?\s|\b(?:J\.|Journal)\s"
    r"|,\s(?!(?:19|20)\d{2},\s\d+\spp)\d+(?:\s?\(\d+\))?,\s"
)
_BOOK_PUBLISHER_RE = re.compile(
    rf"{_PUBLISHER_WORDS.pattern}|\b(?:Publications|Dover|Macmillan|Kluwer|Addison|Sohn)\b"
)


def _parse_aci_book(work: str, year: str | None) -> dict | None:
    """Park, R., and Paulay, T., Title, [edition,] Publisher, Place, Year[, 769 pp]. -- ACI book.

    Without quotation marks only a known publisher shows where the title ends.
    """
    m = _ACI_BOOK_RE.fullmatch(work.strip())
    if not m or _NOT_A_BOOK_RE.search(m["body"]):
        return None
    tokens = re.split(r",\s+(?!(?:Inc|Ltd|LLC)\b)", m["body"])
    ends = (
        i
        for i, token in enumerate(tokens)
        if i and any(r.search(token) for r in (_EDITION_RE, _THESIS_RE, _BOOK_PUBLISHER_RE))
    )
    end = next(ends, None)
    names = parse_authors(m["names"]) or _inverted_names(m["names"])
    title = ", ".join(tokens[: end or 0])
    if not title or not names or re.search(r"^(?:and|et al)\b|\.\s|,\s\w\.", title):
        return None
    return {
        "authors": names[0],
        "et_al": names[1],
        "title": title,
        "rest": ", ".join(tokens[end:]),
        "_layout": "quoted",
    }


_ELSEVIER_JOURNAL_RE = re.compile(
    r"^(?P<journal>.*?[^\d\s(])\s*(?:\s(?P<vol>\d+[A-Za-z]?))?\s*(?:\((?P<issue>[^()]+)\)\s*)?"
    r"\(\s*(?P<year>(?:18|19|20)\d{2})(?P<suffix>[a-z])?\s*\)\s*(?P<pages>.*)$"
)


def _parse_elsevier(work: str, year: str | None) -> dict | None:
    """A. Author, B. Author, Title, Journal Vol (Issue) (Year) Pages.

    A book ending in a Chicago group, "Title (Place: Publisher, Year)", is read too.
    """
    group = _year_group(work, year)
    details = _parse_details(group[1], year, "elsevier") if group else {}
    tokens = _split_top_level(group[0] if group else work)
    authors: list[Author] = []
    et_al = False
    i = 0
    out: dict = {"_layout": "elsevier"}
    if (
        tokens
        and _STANDARD_RE.match(tokens[0])
        and not re.search(r"\.\s", tokens[0])
        and len(tokens) >= (2 if group else 3)
    ):
        out.update(number=tokens[0], type="standard", authors=[], et_al=False, title=tokens[1])
        rest = ", ".join(tokens[2:])
        out.update(_parse_details(rest, year, "elsevier"))
        out.update(details)
        out["type"] = "standard"
        return out
    if (
        tokens
        and len(tokens) >= (2 if group else 3)
        and re.fullmatch(r"[A-Z][A-Z&/\-]{1,9}(?:\s*\([^)]*\))?", tokens[0])
    ):
        authors, i = [Author(literal=tokens[0])], 1
    elif len(tokens) >= (2 if group else 3):
        head = ", ".join(tokens[:2])
        if _MINISTRY_RE.fullmatch(re.split(r"\.\s", head)[0]) and not _MINISTRY_RE.fullmatch(head):
            return None
        size = 2 if _MINISTRY_RE.fullmatch(head) else 1
        organisation = _organisation(", ".join(tokens[:size]))
        if organisation:
            authors, i = [organisation], size
    while i < len(tokens) and not et_al:
        parsed = parse_authors(tokens[i])
        if not parsed or _VANCOUVER_NAME_RE.fullmatch(_ET_AL_TAIL_RE.sub("", tokens[i])):
            if tokens[i].lower() in _ET_AL and authors:
                et_al = True
                i += 1
                continue
            break
        if any(a.literal and not _is_hangul(a.literal) for a in parsed[0]):
            break
        authors.extend(parsed[0])
        et_al = et_al or parsed[1]
        i += 1
    if not authors or i >= len(tokens) or re.match(r"(?:and|&|et al)\b", tokens[i]):
        return None
    out.update(authors=authors, et_al=et_al)
    for j in range(i + 1, len(tokens)):
        entry = ", ".join(tokens[j:])
        in_press = _IN_PRESS_RE.search(entry)
        if _ARXIV_TAIL_RE.fullmatch(entry) or (
            in_press and _known_journal(entry[: in_press.start()])
        ):
            return {**out, "title": ", ".join(tokens[i:j]), **_parse_tail(entry, year)}
        m = _ELSEVIER_JOURNAL_RE.match(tokens[j])
        if m and _journal_like(m.group("journal")):
            out["title"] = ", ".join(tokens[i:j])
            out["container"] = m.group("journal").strip()
            if m.group("vol"):
                out["volume"] = m.group("vol")
            if m.group("issue"):
                out["issue"] = m.group("issue").strip()
            if m.group("suffix"):
                out["year_suffix"] = m.group("suffix")
            pages = m.group("pages").strip().rstrip(".").strip()
            if pages:
                out["pages"] = pages
            out["_year"] = m.group("year")
            if j + 1 < len(tokens):
                extra = ", ".join(tokens[j + 1 :]).rstrip(".")
                out["note" if _IN_PRESS_RE.fullmatch(f", {extra}") else "extra"] = extra
            return out
    end = i + 1
    for k in range(i + 1, len(tokens)):
        if re.match(
            r"(?:\w+ ed\.|\d+(?:st|nd|rd|th) ed\.|in:|vol\.)", tokens[k], re.IGNORECASE
        ) or _CONFERENCE_RE.search(tokens[k]):
            end = k
            break
    out["title"] = ", ".join(tokens[i:end]).rstrip(".")
    if end < len(tokens):
        out["rest"] = ", ".join(tokens[end:])
    if details:
        out["rest"] = ", ".join(p for p in (out.get("rest"), group[1]) if p)
    return out


def _full_name(token: str) -> Author | None:
    """'Martin A Fischler', 'Rob J de Haas', 'PY Mok' -> Author (given names spelled out)."""
    if _ORGANISATION_RE.search(token):
        return None
    token, suffix = _split_suffix(token)
    words = token.split()
    if not 2 <= len(words) <= 6:
        return None
    start = next(
        (i for i in range(1, len(words) - 1) if words[i].lower() in _PARTICLES),
        len(words) - 1,
    )
    given, family = words[:start], words[start:]
    for word in given:
        initial = word.isalpha() and word.isupper() and len(word) <= 3
        if not (initial or _is_initials(word) or re.fullmatch(_NAME_WORD, word)):
            return None
    last = family[-1]
    if not re.fullmatch(_NAME_WORD, last) or len(last) < 2 or _PUBLISHER_WORDS.search(token):
        return None
    if not all(
        w.lower() in _PARTICLES or (re.fullmatch(_NAME_WORD, w) and w[0].isupper()) for w in family
    ):
        return None
    given = [_dotted(w) if _is_initials(w) else w for w in given]
    return Author(family=" ".join(family), given=" ".join(given), suffix=suffix)


_NAME_WORD = (
    r"(?:[A-Z][-'\u2019])?[^\W\d_][^\W\d_]*[a-z\u00df-\u024f][^\W\d_]*(?:[-'\u2019][^\W\d_]+)*"
)


def full_name_authors(block: str) -> tuple[list[Author], bool] | None:
    """'Ondřej Chum and Jiří Matas', 'A B, C D, and E F, et al.' (given names first)."""
    text = block.strip().rstrip(".").strip()
    et_al = bool(_ET_AL_TAIL_RE.search(text))
    text = _ET_AL_TAIL_RE.sub("", text).strip().rstrip(",").strip()
    tokens = [t for t in re.split(r",\s+and\s+|,\s+|\s+and\s+", text) if t]
    authors = [_full_name(t) for t in tokens]
    if not authors or None in authors:
        return None
    if not any(re.search(r"[a-z]", w) for a in authors for w in a.given.split()):
        return None
    return authors, et_al


def _parse_full_names(work: str, year: str | None) -> dict | None:
    """Ondřej Chum and Jiří Matas. Title. Journal, 30(8):1472–1482, 2008. (natbib / ACM)"""
    m = re.search(
        r"(?<![\s.][A-Z])(?<![\s.][A-Z][A-Z])(?:(?<!\s[JS]r)\.\s+|\.\s+(?!and\s))(?=\S)", work
    )
    if not m or not m.start():
        return None
    names = full_name_authors(work[: m.start()])
    if not names:
        return None
    after = work[m.end() :]
    out = {"authors": names[0], "et_al": names[1], "_layout": "sentence"}
    if year:
        ym = re.match(rf"{year[:4]}([a-z]?)\.\s+", after)
        if ym:
            after = after[ym.end() :]
            if ym.group(1):
                out["year_suffix"] = ym.group(1)
    title, tail = _split_title(after.strip(), year)
    if not title:
        return None
    out["title"] = title
    out.update(tail)
    return out


def _parse_ieee_short(work: str, year: str | None) -> dict | None:
    """Z. Zhou et al., IEEE TED, vol. 71, no. 8, pp. 4445–4452, 2024. (no title: VLSI, IEDM)"""
    if not re.search(r"\b(?:vol|pp)\.", work):
        return None
    tokens = _split_top_level(work)
    if len(tokens) < 3:
        return None
    names = parse_authors(tokens[0])
    if not names or not names[1]:
        return None
    tail = _parse_tail(", ".join(tokens[1:]), year)
    if not tail or not tail.get("container") or tail.get("container") != tokens[1]:
        return None
    out = {"authors": names[0], "et_al": True, "title": "", "_layout": "ieee_short"}
    out.update(tail)
    return out


def _parse_lncs(work: str, year: str | None) -> dict | None:
    """Geiger, A., Lenz, P.: Title. Journal 32(11), 1231–1237 (2013) (Springer LNCS)."""
    m = re.search(r"\s*\((?:18|19|20)\d{2}(?P<sfx>[a-z]?)\)\.?$", work)
    if not m:
        return None
    suffix = m.group("sfx")
    body = work[: m.start()]
    for colon in re.finditer(r":\s+", body):
        block = body[: colon.start()]
        names = parse_authors(block)
        if not names and not re.search(r"\.\s(?:19|20)\d{2}\b", block):
            names = _corporate_author(block)
        if not names:
            continue
        rest = body[colon.end() :]
        out = {"authors": names[0], "et_al": names[1], "_layout": "lncs"}
        if suffix:
            out["year_suffix"] = suffix
        book = re.match(r"(?P<title>.+?[^\s.]{2}[.?!])\s+In:\s+(?P<book>.+)$", rest)
        if not book:
            title, tail = _split_title(rest, year)
            if not title:
                return None
            out["title"] = title
            out.update(tail)
            return out
        out["title"] = book.group("title").rstrip(".")
        container, pub = book.group("book"), ""
        pm = re.search(r"[.,]\s+pp\.\s+(?P<pages>[^\s.]+)\.?(?:\s+(?P<pub>.+))?$", container)
        if pm:
            out["pages"], pub, container = (
                pm.group("pages"),
                pm.group("pub") or "",
                container[: pm.start()],
            )
        elif ". " in container:
            container, _, pub = container.rpartition(". ")
        out["container"] = container.rstrip(".")
        conference = not pub or _CONFERENCE_RE.search(container)
        out["type"] = "conference" if conference else "chapter"
        if pub:
            for key, value in _parse_details(pub, year, "elsevier").items():
                out.setdefault(key, value)
        return out
    return None


def _parse_sentence(work: str, year: str | None) -> dict | None:
    """Boore DM, Atkinson GM. Title. Journal 2008; 24(1):99-138. (Wiley/Vancouver/MDPI)"""
    best = None
    for m in re.finditer(r"\.(?=\s+\S)", work):
        block = work[: m.end()]
        names = parse_authors(block.rstrip(".")) or parse_authors(block)
        if names:
            best = (m.end(), names)
    if not best:
        m = re.match(r"([^.;,]{2,60}?)\.\s+(?=[A-Z])", work)
        if m and _STANDARD_RE.match(m.group(1)):
            title, tail = _split_title(work[m.end() :].strip(), year)
            out = {"authors": [], "et_al": False, "title": title, "_layout": "sentence"}
            out.update(tail)
            number = m.group(1).strip()
            if year and number.endswith(f":{year[:4]}"):
                number = number[:-5]
            out.update(number=number, type="standard")
            return out
        m = re.match(
            r"([^.]{2,80}?\))\.\s+(?=[A-Z])|([A-Z][A-Za-z&/\- ]{1,60}?)\.\s+(?=[A-Z])", work
        )
        names = _corporate_author(m.group(1) or m.group(2)) if m else None
        if not names:
            m = re.match(r"([^.;:]{3,100}?)\.\s+(?=\S)", work)
            organisation = _organisation(m.group(1)) if m else None
            names = ([organisation], False) if organisation else None
        if not names or not year or year[:4] not in work[m.end() :]:
            return None
        best = (m.end(), names)
    end, names = best
    title, tail = _split_title(work[end:].strip(), year)
    if not title:
        return None
    out = {"authors": names[0], "et_al": names[1], "title": title, "_layout": "sentence"}
    out.update(tail)
    return out


def expand_page_range(pages: str) -> str:
    """Normalise a page range: plain hyphen, full last page ('105–12' -> '105-112')."""
    text = re.sub(rf"\s*[{_DASHES}-]+\s*", "-", str(pages or "").strip())
    m = re.fullmatch(r"(\d+)-(\d+)", text)
    if m:
        first, last = m.groups()
        if len(last) < len(first) and int(first[: len(first) - len(last)] + last) > int(first):
            text = f"{first}-{first[: len(first) - len(last)]}{last}"
    return text


def _quotations(text: str) -> list[tuple[int, int, int]]:
    """``(start, end, depth)`` of every quotation; a straight mark opens one before a word."""
    stack, spans = [], []
    for m in re.finditer(r"[\"\u201c\u201d\u00ab\u00bb]", text):
        i = m.start()
        opens = m.group() in "\u201c\u00ab" or (
            m.group() == '"'
            and re.search(r"(?:^|[\s(\[\"\u201c\u2018'])$", text[:i])
            and re.match(r"[\w(\"\u201c\u2018']", text[i + 1 :])
        )
        if opens:
            stack.append(i)
        elif stack:
            spans.append((stack.pop(), i + 1, len(stack)))
    return sorted(spans)


def _marks_title(work: str, start: int, end: int) -> bool:
    """Do the quotation marks at *start* and *end* enclose the title (not words of it)?"""
    if start == 0 or not re.search(r"\w", work[end:]):
        return True
    if not re.search(r"[.,;)\d]\s*$", work[:start]):
        return False
    if re.search(r"[.,?!]\s*$", work[: end - 1]) or re.match(r"\s*(?:[.,;]|$)", work[end:]):
        return True
    return len(work[start:end].split()) > 3 and not re.match(r"\s+[a-z]", work[end:])


_TITLE_WORD = r"(?:[A-Z]\.(?:-?[A-Z]\.)*|[^\W\d_a-z][\w'\u2019-]+)"
_TITLE_NAME = rf"(?:{_TITLE_WORD} )*[^\W\d_a-z][\w'\u2019-]+"
_DISCUSSED_RE = re.compile(
    rf"(?: by {_TITLE_NAME}(?:(?:, {_TITLE_NAME})*,? and {_TITLE_NAME})?(?: \([^()]*\))?)?"
    r"(?: \[[^\[\]\d]*\d[^\[\]]*\])?"
)


def _mask_quotations(work: str) -> tuple[str, list[str]]:
    """*work* with the quotations inside its title as opaque words, and their texts.

    'Closure to "Shear strength of beams" by A. Kim' and 'Erratum to "..." [Eng. Struct. 95
    (2007) 9-27]' have quotation marks, periods and years that do not delimit the title.
    :func:`_unmask` puts the text back.
    """
    spans = _quotations(work)
    title = next((s for s in spans if s[2] == 0 and _marks_title(work, *s[:2])), None)
    kept, position, texts = [], 0, []
    for start, end, depth in spans:
        if start < position or (title and (depth == 0 and start >= title[0])):
            continue
        end = _DISCUSSED_RE.match(work, end).end()
        kept.append(f"{work[position:start]}Q{chr(_MASK + len(texts)) * 2}")
        texts.append(work[start:end])
        position = end
    return "".join(kept) + work[position:], texts


_MASK = 0xE000


def _unmask(item, texts: list[str]) -> None:
    """Put the masked quotations back into the fields of a reference and of its people."""
    for name, value in vars(item).items():
        if isinstance(value, str) and name != "raw":
            restored = re.sub(
                r"Q([\ue000-\uf8ff])\1", lambda m: texts[ord(m.group(1)) - _MASK], value
            )
            setattr(item, name, restored)


_LANGUAGE_RE = re.compile(
    r"\s*[(\[]\s*in\s+(Korean|Japanese|Chinese|German|French|Spanish|Italian|Portuguese"
    r"|Russian)(?:\s*,\s*with\s+(?:an\s+)?English\s+abstract)?\s*[)\]]",
    re.IGNORECASE,
)


def _clean_work(clean: str) -> tuple[str, dict]:
    fields: dict = {}
    doi = extract_doi(clean)
    if doi:
        fields["doi"] = doi
    work = _DOI_SPAN_RE.sub(" ", clean)
    url = _URL_RE.search(work)
    if url:
        fields["url"] = url.group().rstrip(".,;)")
    work = _URL_RE.sub(" ", work)
    m = _LANGUAGE_RE.search(work)
    if m:
        fields["language"] = m.group(1).capitalize()
        work = work[: m.start()] + work[m.end() :]
    m = re.search(r"\(\s*(?:accessed|retrieved)\s*:?\s*([^)]+)\)", work, re.IGNORECASE)
    if m:
        fields["accessed"] = m.group(1).strip()
        work = work[: m.start()] + work[m.end() :]
    work = re.sub(
        r"\b(?:DOI|doi|[Aa]vailable at|Retrieved from|URL)\s*:?\s*(?=[.,;]?\s*$)", "", work
    )
    work = re.sub(r"\s+", " ", work).strip().strip(",;").strip()
    work = re.sub(r"[\s,;]*\.\s*$", ".", work)
    return work, fields


def parse_reference(text) -> Reference:
    """Parse one reference string (any supported layout) into a :class:`Reference`."""
    if isinstance(text, Reference):
        return text
    raw = "" if text is None else str(text)
    clean = strip_markup(strip_numbering(raw))
    ref = Reference(raw=raw)
    work, ids = _clean_work(clean)
    ref.doi = ids.get("doi", "")
    ref.url = ids.get("url", "") if not (ref.doi and "doi.org" in ids.get("url", "")) else ""
    ref.accessed = ids.get("accessed", "")
    ref.language = ids.get("language", "")
    work, quotations = _mask_quotations(work)
    dated = re.match(
        r"(?P<name>[^.,:;\"\u201c]{3,80}),\s(?P<year>(?:19|20)\d{2})[a-z]?[.,]\s", work
    )
    if dated and not (dated.group("name").isupper() or _organisation(dated.group("name"))):
        dated = None
    dated = dated or re.search(r"\([^()]*:[^()]*,\s(?P<year>(?:19|20)\d{2})\)\.?$", work)
    year_int = dated.group("year") if dated else extract_year(work if quotations else clean)
    year = str(year_int) if year_int else None
    if year:
        ref.year = year

    parsed = None
    for parser in (
        _parse_nlm,
        _parse_scopus,
        _parse_jaik,
        _parse_kssc,
        _parse_coseik,
        _parse_jksmi,
        _parse_kci,
        _parse_lncs,
        _parse_ieee_short,
        _parse_author_date,
        _parse_quoted,
        _parse_aci_book,
        _parse_elsevier,
        _parse_full_names,
        _parse_sentence,
    ):
        parsed = parser(work, year)
        if parsed and re.fullmatch(r"(?:[A-Z]\.\s?)+", parsed.get("title") or ""):
            parsed = None
        if parsed and (parsed.get("title") or parsed.get("_layout") == "ieee_short"):
            break
        parsed = None
    if not parsed:
        return ref

    found_year = parsed.pop("_year", None)
    if found_year and not ref.year:
        ref.year = found_year
    layout = parsed.pop("_layout", "")
    ref.layout = layout
    rest = parsed.pop("rest", None)
    if rest:
        details = _parse_details(rest, year, layout)
        for key, value in details.items():
            parsed.setdefault(key, value)
    for key, value in parsed.items():
        if key == "authors":
            ref.authors = value
        elif key == "editors":
            ref.editors = value
        elif hasattr(ref, key):
            setattr(ref, key, value)
    if ref.container and ", " in ref.title:
        from utils.journal_abbrev import JOURNALS

        title, _, word = ref.title.rpartition(", ")
        if f"{word}, {ref.container}" in JOURNALS:
            ref.title, ref.container = title, f"{word}, {ref.container}"
    if ref.pages:
        ref.pages = expand_page_range(ref.pages)
        if "-" not in ref.pages and not ref.extent:
            if ref.type == "article" or ref.container and ref.volume:
                ref.article_number, ref.pages = ref.pages, ""
    ref.type = _infer_type(ref, parsed)
    if ref.type in ("book", "report", "misc") and not ref.number:
        m = _TITLE_STANDARD_RE.search(ref.title)
        if m:
            ref.title = ref.title[: m.start()].rstrip(" ,")
            ref.number = m.group("num")
            ref.type = "standard"
    ref.parsed = True
    for item in (ref, *ref.authors, *ref.editors) if quotations else ():
        _unmask(item, quotations)
    return ref


def _infer_type(ref: Reference, parsed: dict) -> str:
    explicit = parsed.get("type")
    if (
        explicit in ("standard", "thesis", "article")
        or (explicit == "report" and ref.layout == "nlm")
        or (explicit and ref.layout in ("coseik", "jksmi"))
    ):
        return explicit
    if (
        "container" in parsed
        and any(k in parsed for k in ("volume", "issue", "article_number"))
        and not any(k in parsed for k in ("publisher", "edition", "editors"))
    ):
        return "article"
    if ref.container and ref.layout and "pages" in parsed and not ref.publisher:
        if not _CONFERENCE_RE.search(ref.container) and explicit != "conference":
            return "article"
    if explicit == "conference" or (ref.container and _CONFERENCE_RE.search(ref.container)):
        return "conference"
    if ref.number and _STANDARD_RE.match(ref.number):
        return "standard"
    if ref.container:
        return "chapter" if (ref.editors or ref.publisher) else "article"
    if explicit == "report" or (
        ref.number
        and (_REPORT_RE.search(ref.number) or _REPORT_DESIGNATION_RE.fullmatch(ref.number))
    ):
        return "report"
    if ref.url and not ref.doi and not (ref.edition or ref.place or ref.editors or ref.publisher):
        return "web"
    if ref.publisher or ref.edition or ref.place:
        return "book"
    return "misc"


def parse_references(references) -> list[Reference]:
    """Parse a list (or newline-separated string) of references."""
    from utils.reference_utils import normalize_references

    return [parse_reference(r) for r in normalize_references(references)]


def reference_from_fields(fields: dict) -> Reference:
    """Build a :class:`Reference` from a legacy ``_parse_ref``-style field dict."""
    fields = dict(fields or {})
    if not fields.get("_parsed", True) and fields.get("clean") is not None:
        return parse_reference(fields.get("raw") or fields.get("clean"))
    ref = Reference(raw=fields.get("raw", ""), parsed=bool(fields.get("_parsed", True)))
    for a in fields.get("authors_list") or []:
        ref.authors.append(
            Author(**{k: v for k, v in a.items() if k in Author.__dataclass_fields__})
        )
    ref.et_al = bool(fields.get("et_al"))
    ref.title = fields.get("title", "")
    ref.month = str(fields.get("month") or "")
    year = str(fields.get("year") or "")
    m = re.fullmatch(r"(\d{4})([a-z]?)", year)
    if m:
        ref.year, ref.year_suffix = m.groups()
    doi = fields.get("doi") or ""
    ref.doi = extract_doi(doi) or ""
    ref.url = fields.get("url", "")
    if fields.get("journal"):
        ref.type = "article"
        ref.container = fields["journal"]
        ref.volume = str(fields.get("volume") or "")
        ref.issue = str(fields.get("issue") or "")
        pages = expand_page_range(fields.get("pages") or "")
        if pages and "-" not in pages:
            ref.article_number = pages
        else:
            ref.pages = pages
    elif fields.get("rest"):
        details = _parse_details(fields["rest"], ref.year or None, "elsevier")
        for key, value in details.items():
            if key == "editors":
                ref.editors = value
            elif hasattr(ref, key):
                setattr(ref, key, value)
        ref.type = _infer_type(ref, details)
    else:
        ref.type = "misc"
    ref.extra = fields.get("extra", "") or ref.extra
    return ref


_BIB_TYPES = {
    "article": "article",
    "book": "book",
    "booklet": "book",
    "inbook": "chapter",
    "incollection": "chapter",
    "inproceedings": "conference",
    "conference": "conference",
    "proceedings": "book",
    "phdthesis": "thesis",
    "mastersthesis": "thesis",
    "thesis": "thesis",
    "techreport": "report",
    "report": "report",
    "standard": "standard",
    "online": "web",
    "electronic": "web",
    "www": "web",
    "misc": "misc",
    "unpublished": "misc",
    "manual": "book",
    "dataset": "web",
    "software": "web",
}

_ORDINALS = {
    1: "first",
    2: "second",
    3: "third",
    4: "fourth",
    5: "fifth",
    6: "sixth",
    7: "seventh",
    8: "eighth",
    9: "ninth",
    10: "tenth",
}


def _title_case_caps(text: str) -> str:
    """'ENGINEERING STRUCTURES' -> 'Engineering Structures' (only for ALL-CAPS text)."""
    if not text or not any(c.isalpha() for c in text) or text != text.upper():
        return text
    small = {"of", "and", "in", "the", "for", "on", "at", "to", "a", "an", "&"}
    words = text.lower().split()
    out = []
    for i, word in enumerate(words):
        if i and word in small:
            out.append(word)
        elif re.fullmatch(r"[a-z]{2,4}", word) and word in {"aci", "asce", "ksce", "ieee", "mdpi"}:
            out.append(word.upper())
        else:
            out.append("-".join(p[:1].upper() + p[1:] for p in word.split("-")))
    return " ".join(out)


def reference_from_bibtex(entry: dict) -> Reference:
    """Convert a raw BibTeX entry (from :func:`utils.bibtex_import.parse_bib_entries`)."""
    from utils.bibtex_import import _latex_to_text, _parse_names  # noqa: PLC0415

    def get(*keys: str) -> str:
        for key in keys:
            value = entry.get(key)
            if value:
                return _latex_to_text(value)
        return ""

    btype = (entry.get("_type") or "misc").lower()
    ref = Reference(type=_BIB_TYPES.get(btype, "misc"), key=entry.get("_key", ""), parsed=True)
    ref.layout = "bibtex"
    ref.authors, ref.et_al = _parse_names(entry.get("author", ""))
    ref.editors, _ = _parse_names(entry.get("editor", ""))
    if ref.editors and not ref.authors and ref.type in ("book", "conference"):
        ref.authors, ref.editors = ref.editors, []
        ref.authors[-1].suffix = "(Eds.)" if len(ref.authors) > 1 else "(Ed.)"
    ref.title = get("title").rstrip(".")
    journal = get("journal", "journaltitle")
    if journal:
        ref.container = _title_case_caps(journal)
    else:
        ref.container = get("booktitle")
    ref.journal_abbrev = get("shortjournal", "journal-abbrev", "journalabbrev", "iso4")
    ref.volume = get("volume")
    ref.issue = get("number", "issue") if ref.type == "article" else get("issue")
    pages = get("pages")
    if pages:
        pages = expand_page_range(pages)
        if "-" in pages or ref.type != "article":
            ref.pages = pages
        else:
            ref.article_number = pages
    art = get("eid", "art_number", "article-number", "articleno", "article_number")
    if art and not ref.pages:
        ref.article_number = art
    year = get("year")
    if not year:
        m = re.match(r"\s*(\d{4})", entry.get("date", "") or "")
        year = m.group(1) if m else ""
    m = re.fullmatch(r"(\d{4})([a-z]?)", year)
    if m:
        ref.year, ref.year_suffix = m.groups()
    else:
        ref.year = year
    ref.month = get("month")
    edition = get("edition")
    if edition:
        m = re.fullmatch(r"(\d+)(?:st|nd|rd|th)?(?:\s*ed(?:ition|n)?\.?)?", edition, re.I)
        if m and int(m.group(1)) in _ORDINALS:
            edition = _ORDINALS[int(m.group(1))]
        else:
            edition = re.sub(r"\s*ed(?:ition|n)?\.?$", "", edition, flags=re.I)
        ref.edition = edition
    ref.publisher = get("publisher", "institution", "school", "organization")
    ref.place = get("address", "location")
    if ref.type == "thesis":
        ref.note = "PhD thesis" if btype == "phdthesis" else get("type") or "Master's thesis"
    if ref.type == "report" or ref.type == "standard" or btype in ("misc", "manual"):
        ref.number = get("number")
    doi = get("doi")
    if doi:
        ref.doi = extract_doi(doi) or doi.strip()
    eprint = re.sub(r"(?i)^arxiv:", "", get("eprint").strip())
    if eprint and get("archiveprefix", "eprinttype").lower() == "arxiv" and not ref.container:
        ref.type, ref.container = "article", f"arXiv preprint arXiv:{eprint}"
        ref.doi = ref.doi or "10.48550/arXiv." + re.sub(r"v\d+$", "", eprint)
    url = re.sub(r"\\url\{([^}]*)\}", r"\1", entry.get("url", "") or "")
    howpub = entry.get("howpublished", "") or ""
    m = re.search(r"\\url\{([^}]*)\}", howpub)
    if not url and m:
        url = m.group(1)
        howpub = ""
    if ref.container.startswith("arXiv preprint") and "arxiv.org/abs/" in url:
        url = ""
    ref.url = "" if ref.doi and "doi.org" in url else _latex_to_text(url) if url else ""
    if howpub and not ref.publisher:
        ref.publisher = _latex_to_text(howpub)
    accessed = get("urldate")
    note = get("note")
    m = re.match(r"^\s*(?:accessed|retrieved)\s*:?\s*(.+)$", note, re.I)
    if m:
        accessed = accessed or m.group(1).strip().rstrip(".")
        note = ""
    ref.accessed = accessed
    if note and ref.type != "thesis":
        ref.note = note
    if ref.type == "misc" and ref.url and not ref.publisher and not ref.doi:
        ref.type = "web"
    if not ref.title and not ref.authors and not ref.container:
        ref.parsed = bool(note)
        ref.note = note
    return ref


def _ascii(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


_KEY_STOPWORDS = {"a", "an", "the", "of", "on", "in", "for", "and", "to", "with", "by", "at"}


def cite_key(ref: Reference) -> str:
    """Stable cite key ``firstauthorYEARword`` (e.g. ``beskos1987boundary``)."""
    if ref.key:
        return ref.key
    if not ref.parsed:
        words = re.findall(r"[A-Za-z]+", _ascii(ref.text))
        return (words[0].lower() if words else "ref") + (ref.year or "")
    name = ref.first_author or ref.number or ref.container or "ref"
    name_part = re.sub(r"[^a-z]", "", _ascii(name.split()[-1] if ref.authors else name).lower())
    if ref.authors and not ref.authors[0].literal:
        name_part = re.sub(r"[^a-z]", "", _ascii(ref.authors[0].family).lower())
    word = ""
    for w in re.findall(r"[A-Za-z]+", _ascii(ref.title)):
        if w.lower() not in _KEY_STOPWORDS:
            word = w.lower()
            break
    return (name_part[:20] or "ref") + (ref.year or "") + word


def _bib_name(author: Author, escape) -> str:
    """BibTeX name: ``{Corporate}``, ``Family, J. M.`` or ``Family, Jr., Given``.

    Initials are written spaced ("J. M.") so that BibTeX sees two given names.
    """
    if author.literal:
        return "{" + escape(author.literal) + "}"
    given = author.given
    if given and re.fullmatch(r"(?:[^\W\d_][a-z]{0,2}\.\s?-?\s?)+|[A-Z](?:-?[A-Z]){0,5}", given):
        given = author.initials(space=True)
    family = escape(author.family)
    given = escape(given)
    if author.suffix:
        return f"{family}, {escape(author.suffix)}, {given}".strip(", ")
    return f"{family}, {given}" if given else family


def to_bibtex(ref: Reference, key: str | None = None, escape=None) -> str:
    """One BibTeX entry for *ref* (``escape`` escapes text values for LaTeX)."""
    escape = escape or (lambda s: s)
    key = key or cite_key(ref)
    text = strip_numbering(strip_markup(ref.raw)) if ref.raw else ""
    if not ref.parsed:
        return f"@misc{{{key},\n  note = {{{escape(text)}}},\n}}\n"
    btype = {
        "article": "article",
        "book": "book",
        "chapter": "incollection",
        "conference": "inproceedings",
        "report": "techreport",
        "thesis": "phdthesis",
        "standard": "misc",
        "web": "misc",
        "misc": "misc",
    }[ref.type if ref.type in REFERENCE_TYPES else "misc"]
    if ref.type == "thesis" and ref.note and re.search(r"master", ref.note, re.I):
        btype = "mastersthesis"
    if ref.type == "chapter" and not ref.publisher and not ref.editors:
        btype = "inproceedings"
    fields: list[tuple[str, str]] = []
    names = [_bib_name(replace(a, suffix=a.suffix.partition("(")[0]), escape) for a in ref.authors]
    if ref.et_al:
        names.append("others")
    if names:
        edited = ref.authors[-1].suffix.startswith("(Ed")
        fields.append(("editor" if edited else "author", " and ".join(names)))
    if ref.editors:
        fields.append(("editor", " and ".join(_bib_name(a, escape) for a in ref.editors)))
    if ref.title:
        fields.append(("title", ref.title))
    if btype == "article":
        fields.append(("journal", ref.container))
    elif btype in ("incollection", "inproceedings") and ref.container:
        fields.append(("booktitle", ref.container))
    if ref.edition:
        fields.append(("edition", ref.edition))
    for name, value in (
        ("volume", ref.volume),
        ("number", ref.issue if btype == "article" else ref.number),
        ("pages", ref.pages or ref.article_number),
        ("month", ref.month),
        ("year", ref.year + ref.year_suffix if ref.year else ""),
    ):
        if value:
            fields.append((name, value))
    if ref.publisher:
        label = {"techreport": "institution", "phdthesis": "school", "mastersthesis": "school"}
        fields.append((label.get(btype, "publisher"), ref.publisher))
    if ref.place:
        fields.append(("address", ref.place))
    if ref.type == "standard" and ref.number and btype == "misc":
        fields.append(("howpublished", ref.number))
    if ref.doi:
        fields.append(("doi", ref.doi))
    if ref.url:
        fields.append(("url", ref.url))
    notes = [n for n in (ref.note, ref.extra) if n and ref.type != "thesis"]
    if ref.language:
        notes.append(f"(in {ref.language})")
    if ref.accessed:
        notes.append(f"Accessed {ref.accessed}")
    if notes:
        fields.append(("note", "; ".join(notes)))
    lines = [f"@{btype}{{{key},"]
    for name, value in fields:
        if name in ("doi", "url"):
            value = re.sub(r"[\s{}%\\]", "", value)
            lines.append(f"  {name} = {{{value}}},")
        elif name == "pages":
            lines.append(f"  {name} = {{{re.sub(r'-+', '--', value)}}},")
        elif name in ("author", "editor"):
            lines.append(f"  {name} = {{{value}}},")
        elif name == "title":
            lines.append(f"  {name} = {{{{{escape(value)}}}}},")
        else:
            lines.append(f"  {name} = {{{escape(value)}}},")
    lines.append("}")
    return "\n".join(lines) + "\n"
