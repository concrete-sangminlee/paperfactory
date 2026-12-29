"""Import references from BibTeX (.bib) files into paper_content format.

The parser follows the BibTeX grammar closely enough for real-world files
exported by Zotero, Mendeley, JabRef, Google Scholar and publishers:

* entries delimited by braces or parentheses, closed anywhere on a line;
* field values in ``{...}`` (arbitrarily nested), ``"..."``, bare numbers or
  ``@string`` macros (month abbreviations are predefined), joined with ``#``;
* ``@comment``, ``@preamble`` and ``@string`` blocks are not references;
* LaTeX accents and escapes (``{\\'e}``, ``\\"{u}``, ``\\ss``, ``\\&``) are
  converted to Unicode and protective braces are removed;
* author lists in all three BibTeX name forms ("First von Last",
  "von Last, First", "von Last, Jr, First"), ``and others`` and
  brace-protected corporate authors.
"""

from __future__ import annotations

import re
import unicodedata

_MONTHS = {
    "jan": "January",
    "feb": "February",
    "mar": "March",
    "apr": "April",
    "may": "May",
    "jun": "June",
    "jul": "July",
    "aug": "August",
    "sep": "September",
    "oct": "October",
    "nov": "November",
    "dec": "December",
}

_ACCENTS = {
    "'": 0x0301,
    "`": 0x0300,
    "^": 0x0302,
    '"': 0x0308,
    "~": 0x0303,
    "=": 0x0304,
    ".": 0x0307,
    "u": 0x0306,
    "v": 0x030C,
    "H": 0x030B,
    "c": 0x0327,
    "k": 0x0328,
    "r": 0x030A,
    "d": 0x0323,
    "b": 0x0331,
}

_SPECIAL_LETTERS = {
    "ss": 0x00DF,
    "aa": 0x00E5,
    "AA": 0x00C5,
    "ae": 0x00E6,
    "AE": 0x00C6,
    "oe": 0x0153,
    "OE": 0x0152,
    "o": 0x00F8,
    "O": 0x00D8,
    "l": 0x0142,
    "L": 0x0141,
    "i": 0x0131,
    "j": 0x0237,
}

_ENTRY_START_RE = re.compile(r"@\s*([A-Za-z]+)\s*([{(])")
_FIELD_NAME_RE = re.compile(r"[A-Za-z][\w\-:.+/]*")
_BARE_VALUE_RE = re.compile(r"[^\s,#{}\"()]+")
_EN_DASH, _EM_DASH = chr(0x2013), chr(0x2014)


def _read_bib(bib_path: str) -> str:
    with open(bib_path, "rb") as f:
        data = f.read()
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def import_bib(bib_path: str) -> list:
    """Parse a .bib file and return a list of formatted reference strings.

    Parameters
    ----------
    bib_path : str
        Path to .bib file (UTF-8, with or without BOM; Latin-1 is accepted
        as a fallback).

    Returns
    -------
    list[str]
        Numbered reference strings suitable for paper_content["references"]
        (generic Elsevier-like layout; use
        :func:`utils.citation_converter.format_references` for a journal's
        exact style).  :func:`import_bib_records` keeps the structured
        records and their cite keys.
    """
    return parse_bib_string(_read_bib(bib_path))


def import_bib_records(bib_path: str) -> list:
    """Parse a .bib file into structured :class:`~utils.reference_model.Reference` records.

    Each record keeps its BibTeX cite key (``record.key``), entry type and
    fields, so it can be rendered in any journal style or written back to
    BibTeX by the LaTeX export (``paper_content["reference_records"]``).
    """
    return parse_bib_records(_read_bib(bib_path))


def parse_bib_records(bib_content: str) -> list:
    """Structured records of a BibTeX string (entries without content are skipped)."""
    from utils.reference_model import reference_from_bibtex

    records = []
    for entry in parse_bib_entries(bib_content):
        ref = reference_from_bibtex(entry)
        if ref.title or ref.authors or ref.container or ref.note:
            records.append(ref)
    return records


def parse_bib_string(bib_content: str) -> list:
    """Parse BibTeX content string into formatted references.

    Entries that carry no usable information are skipped and the remaining
    references are numbered consecutively from ``[1]``.
    """
    from utils.reference_styles import render

    refs = []
    for ref in parse_bib_records(bib_content):
        if not ref.title and not ref.authors and not ref.container:
            refs.append(f"[{len(refs) + 1}] {ref.note}")
            continue
        refs.append(render(ref, "numbered", len(refs) + 1))
    return refs


def parse_bib_entries(bib_content: str) -> list[dict]:
    """Return the raw entries of a BibTeX string as dicts.

    Field names are lower-cased; values have macros expanded but keep their
    LaTeX markup.  ``_type`` and ``_key`` hold the entry type and cite key.
    """
    return _extract_entries(bib_content or "")


def _find_closing(text: str, start: int, opener: str) -> int | None:
    """Index of the delimiter closing an entry opened just before *start*."""
    depth = 0
    paren = 1
    in_quote = False
    i = start
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if opener == "{":
            if ch == "{":
                depth += 1
            elif ch == "}":
                if depth == 0:
                    return i
                depth -= 1
        else:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth = max(depth - 1, 0)
            elif ch == '"' and depth == 0:
                in_quote = not in_quote
            elif depth == 0 and not in_quote:
                if ch == "(":
                    paren += 1
                elif ch == ")":
                    paren -= 1
                    if paren == 0:
                        return i
        i += 1
    return None


def _read_braced(text: str, i: int) -> tuple[str, int]:
    """Read a ``{...}`` group starting at ``text[i] == '{'``; return (inner, next index)."""
    depth = 0
    j = i
    while j < len(text):
        ch = text[j]
        if ch == "\\":
            j += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1 : j], j + 1
        j += 1
    return text[i + 1 :], len(text)


def _read_quoted(text: str, i: int) -> tuple[str, int]:
    """Read a ``"..."`` value (braces may protect inner quotes)."""
    depth = 0
    j = i + 1
    while j < len(text):
        ch = text[j]
        if ch == "\\":
            j += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(depth - 1, 0)
        elif ch == '"' and depth == 0:
            return text[i + 1 : j], j + 1
        j += 1
    return text[i + 1 :], len(text)


def _parse_fields(body: str, macros: dict | None = None) -> dict:
    """Parse BibTeX ``name = value`` pairs (values may be concatenated with #)."""
    macros = macros if macros is not None else dict(_MONTHS)
    fields: dict = {}
    i, n = 0, len(body)
    while i < n:
        while i < n and (body[i].isspace() or body[i] == ","):
            i += 1
        m = _FIELD_NAME_RE.match(body, i)
        if not m:
            nxt = body.find(",", i + 1)
            if nxt < 0:
                break
            i = nxt
            continue
        name = m.group().lower()
        i = m.end()
        while i < n and body[i].isspace():
            i += 1
        if i >= n or body[i] != "=":
            nxt = body.find(",", i)
            if nxt < 0:
                break
            i = nxt
            continue
        i += 1
        parts = []
        while True:
            while i < n and body[i].isspace():
                i += 1
            if i >= n:
                break
            ch = body[i]
            if ch == "{":
                value, i = _read_braced(body, i)
                parts.append(value)
            elif ch == '"':
                value, i = _read_quoted(body, i)
                parts.append(value)
            else:
                vm = _BARE_VALUE_RE.match(body, i)
                if not vm:
                    break
                token = vm.group()
                i = vm.end()
                parts.append(token if token.isdigit() else macros.get(token.lower(), token))
            while i < n and body[i].isspace():
                i += 1
            if i < n and body[i] == "#":
                i += 1
                continue
            break
        fields[name] = "".join(parts).strip()
    return fields


def _extract_entries(content: str) -> list:
    """Extract individual BibTeX entries from content."""
    entries = []
    macros = dict(_MONTHS)
    pos = 0
    while True:
        m = _ENTRY_START_RE.search(content, pos)
        if not m:
            break
        entry_type = m.group(1).lower()
        start = m.end()
        end = _find_closing(content, start, m.group(2))
        body = content[start:] if end is None else content[start:end]
        pos = len(content) if end is None else end + 1

        if entry_type in ("comment", "preamble"):
            continue
        if entry_type == "string":
            macros.update({k.lower(): v for k, v in _parse_fields(body, macros).items()})
            continue

        cite_key, sep, rest = body.partition(",")
        if not sep or "=" in cite_key:
            cite_key, rest = "", body if "=" in body else ""
        fields = _parse_fields(rest, macros)
        fields["_type"] = entry_type
        fields["_key"] = cite_key.strip()
        entries.append(fields)

    return entries


def _combine(letter: str, accent: str) -> str:
    if letter in ("\\i", "i"):
        letter = "i"
    elif letter in ("\\j", "j"):
        letter = "j"
    return unicodedata.normalize("NFC", letter + chr(_ACCENTS[accent]))


_MATH_RE = re.compile(r"(?<!\\)\$((?:[^$\\]|\\.)*)\$")
_SCRIPT_RE = re.compile(r"([\^_])(?:\{([^{}]*)\}|([^\s{}\\]))")


def _math_to_text(m: re.Match) -> str:
    """Inline math as text: symbols in Unicode, "nd" ordinals plain, ``^{2}``/``_{c}`` kept.

    The braces of a kept script are NUL/SOH placeholders, which :func:`_latex_to_text`
    turns back into braces.
    """
    from utils.math_render import _SYMBOLS

    def script(s: re.Match) -> str:
        body = s.group(2) or s.group(3) or ""
        ordinal = s.group(1) == "^" and body in ("st", "nd", "rd", "th")
        return body if ordinal else f"{s.group(1)}\x00{body}\x01"

    body = re.sub(r"\\([A-Za-z]+)\s*", lambda c: _SYMBOLS.get(c.group(1), c.group(1)), m.group(1))
    return _SCRIPT_RE.sub(script, body)


_FONT_SWITCH_RE = re.compile(
    r"\\(?:em|it|sl|sc|bf|rm|sf|tt|cal|normalfont|boldmath"
    r"|(?:it|sl|sc|up|em)shape|(?:bf|md)series|(?:rm|sf|tt)family)(?![A-Za-z])\s*"
)


def _latex_to_text(value: str) -> str:
    """Convert LaTeX markup in a BibTeX value to plain Unicode text."""
    if not value:
        return ""
    text = _FONT_SWITCH_RE.sub("", value)
    fmt = re.compile(
        r"\\(?:textit|textbf|textrm|textsf|textsc|texttt|textup|emph|mathrm|mathit|"
        r"mbox|text|url|href\{[^{}]*\})\s*\{([^{}]*)\}"
    )
    for _ in range(5):
        new = fmt.sub(r"\1", text)
        if new == text:
            break
        text = new
    text = re.sub(
        r"\\([`'^\"~=.])\s*(?:\{\s*(\\[ij]|[A-Za-z])\s*\}|(\\[ij](?![A-Za-z])|[A-Za-z]))",
        lambda m: _combine(m.group(2) or m.group(3), m.group(1)),
        text,
    )
    text = re.sub(
        r"\\([uvHckrdb])(?:\s*\{\s*(\\[ij]|[A-Za-z])\s*\}|\s+([A-Za-z]))",
        lambda m: _combine(m.group(2) or m.group(3), m.group(1)),
        text,
    )
    for name in sorted(_SPECIAL_LETTERS, key=len, reverse=True):
        text = re.sub(rf"\\{name}(?![A-Za-z])\s*", chr(_SPECIAL_LETTERS[name]), text)
    text = _MATH_RE.sub(_math_to_text, text)
    text = re.sub(r"(?<!\\)\$", "", text)
    for escaped, plain in (
        ("\\&", "&"),
        ("\\%", "%"),
        ("\\$", "$"),
        ("\\#", "#"),
        ("\\_", "_"),
        ("\\{", "\x00"),
        ("\\}", "\x01"),
    ):
        text = text.replace(escaped, plain)
    text = text.replace("---", _EM_DASH).replace("--", _EN_DASH)
    text = re.sub(r"(?<!\\)~", " ", text)
    text = re.sub(r"\\[,;: ]", " ", text)
    text = re.sub(r"\\([A-Za-z]+)\s*", r"\1", text)
    text = text.replace("{", "").replace("}", "")
    text = text.replace("\x00", "{").replace("\x01", "}")
    return re.sub(r"\s+", " ", text).strip()


def _split_top(text: str, separator: str) -> list[str]:
    """Split *text* on *separator* (a regex) at brace depth 0."""
    parts, depth, last = [], 0, 0
    i = 0
    pattern = re.compile(separator, re.IGNORECASE)
    while i < len(text):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(depth - 1, 0)
        elif depth == 0:
            m = pattern.match(text, i)
            if m and m.end() > i:
                parts.append(text[last:i])
                last = i = m.end()
                continue
        i += 1
    parts.append(text[last:])
    return [p.strip() for p in parts]


def _initials(first: str) -> str:
    """'Juan Manuel' -> 'J.M.', 'Lee-Sun' -> 'L.-S.', 'Jack P.' -> 'J.P.', 'KT' -> 'K.T.'"""
    from utils.reference_model import format_initials

    return format_initials(_scholar_initials(first))


def _format_name(raw: str) -> str | None:
    """Format one BibTeX name as 'F.M. von Last Jr.'; ``None`` for 'others'."""
    author = _split_name(raw)
    if author is None or author == "":
        return author
    if author.literal:
        return author.literal
    initials = author.initials()
    formatted = f"{initials} {author.family}" if initials else author.family
    if author.suffix:
        formatted += f" {author.suffix}"
    return formatted.strip()


def _format_authors(author_str: str) -> str:
    """Format BibTeX author string (Last, First and Last, First → F. Last, F. Last)."""
    formatted = []
    et_al = False
    for raw in _split_top(author_str or "", r"\s+and\s+"):
        name = _format_name(raw)
        if name is None:
            et_al = True
        elif name:
            formatted.append(name)
    text = ", ".join(formatted)
    if et_al:
        text = f"{text}, et al." if text else "et al."
    return text


def _scholar_initials(given: str) -> str:
    """Google Scholar / Scopus exports write initials without periods ("KT", "Kenny CS")."""
    out = []
    for word in given.split():
        if re.fullmatch(r"[A-Z]{2,3}", word):
            out.append("".join(f"{c}." for c in word))
        else:
            out.append(word)
    return " ".join(out)


def _split_name(raw: str):
    """One BibTeX name -> :class:`~utils.reference_model.Author` (``None`` for 'others')."""
    from utils.reference_model import Author

    name = raw.strip().strip(",")
    if not name:
        return ""
    if name.lower() == "others":
        return None
    if name.startswith("{") and name.endswith("}"):
        inner, end = _read_braced(name, 0)
        if end == len(name):
            return Author(literal=_latex_to_text(inner))
    parts = _split_top(name, r",")
    jr = ""
    if len(parts) == 1:
        words = [w for w in _split_top(name, r"\s+") if w]
        if len(words) == 1:
            return Author(literal=_latex_to_text(words[0]))
        von_start = next(
            (k for k in range(1, len(words) - 1) if _latex_to_text(words[k])[:1].islower()),
            len(words) - 1,
        )
        first = " ".join(words[:von_start])
        family = " ".join(words[von_start:])
    else:
        family = parts[0]
        if len(parts) >= 3:
            jr, first = parts[1], ", ".join(parts[2:])
        else:
            first = parts[1]
    given = _scholar_initials(_latex_to_text(first))
    return Author(family=_latex_to_text(family), given=given, suffix=_latex_to_text(jr))


def _parse_names(author_str: str):
    """BibTeX ``A and B and others`` -> ``(list[Author], et_al)``."""
    authors = []
    et_al = False
    for raw in _split_top(author_str or "", r"\s+and\s+"):
        author = _split_name(raw)
        if author is None:
            et_al = True
        elif author:
            authors.append(author)
    return authors, et_al
