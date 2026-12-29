"""Located changes between two versions of a paper, and the promises of the response letter.

* :func:`list_changes` -- every change with its place ("Section 3.3, paragraph 1",
  "Table 3, row “GBR”, column “MAE”", "References") and its text before and after;
* :func:`check_promises` -- places, quotations, citations and values that a response
  names and the revised paper does not have;
* :func:`stale_cross_references` / :func:`update_cross_references` -- unchanged sentences
  that name a section, figure or table by a number it no longer has;
* :func:`letter_quotes` -- the changed text to print under each response.

Sections are counted 1, 2, 2.1 ... in the order of the outline, also for journals that
print no numbers.  A number that only moved ("[12]" to "[13]", "Fig. 5" to "Fig. 6" for the
same figure) is not a change.  Everything here is a warning: a response may be right in
words this module does not read.
"""

from __future__ import annotations

import copy
import hashlib
import os
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from utils import citation_check as cc
from utils.body_text import EquationNumbers, plain_text
from utils.citation_rewrite import renumber_mentions
from utils.manuscript_model import OTHER_PAPER_RE, STANDARD, strip_caption_label
from utils.reference_utils import normalize_references, strip_numbering
from utils.revision_tracker import (
    _TEXT_FIELDS,
    _caption,
    _flatten,
    _ref_key,
    align,
    by_reviewer,
    overlap,
    pair_floats,
    pair_tables,
    table_changes,
)
from utils.word_generator import (
    _HEADING_NUMBER_RE,
    _author_numbered,
    _HeadingNumberer,
    _strip_heading_number,
)

__all__ = [
    "check_promises",
    "letter_quotes",
    "list_changes",
    "stale_cross_references",
    "update_cross_references",
]

_NUMBER = r"\d{1,2}(?:\.\d{1,2})*(?!\.?\d)"
_SEPARATOR = r"(?:\s*,\s*(?:and\s+)?|\s+(?:and|to|through)\s+|\s*[-–—]\s*)"
_SECTION_RE = re.compile(
    rf"\bSections\s+{_NUMBER}(?:{_SEPARATOR}{_NUMBER})*"
    rf"|\b(?:Section|Sect?\.)\s+{_NUMBER}(?:\s*[-–—]\s*{_NUMBER})?"
    rf"|(?<![\d.]){_NUMBER}\s*절"
)
_NUMBER_RE = re.compile(_NUMBER)
_CODE_WORD = r"(?:[Cc]ode|[Ss]tandard|[Ss]pecification|[Pp]rovision|[Cc]ommentary)s?"
_OTHER_DOCUMENT_BEFORE_RE = re.compile(
    rf"(?:{STANDARD}(?:\s*\[[\d,\s–-]+\])?(?:의|,|\s*\()?\s*제?|(?:기준|시방서|지침)의?\s+제?"
    r"|(?:\b(?:[A-Z]{2,}(?:[./-]\w+)*|Eurocode)\s+\d[\w/:-]*(?:\.\d+)*,?"
    rf"|\b(?:[A-Z]{{2,}}|{_CODE_WORD})|(?<!\d)\d{{4}}[a-z]?\)?,?|\[\d+,)\s+)$"
)
_OTHER_DOCUMENT_AFTER_RE = re.compile(
    r"(?:\([a-z\d]{1,3}\))*(?:\s+(?:of|in)\s+(?:(?:the\s+)?(?:[A-Z]{2,}|Eurocode|EN\b)"
    rf"|(?:the\s+)?(?:[A-Z][\w-]*\s+)+{_CODE_WORD}\b|the\s+{_CODE_WORD}\b)|\s*[,(]\s*{STANDARD})"
)
_CHUNK_RE = re.compile(r"\S.*?(?=\s*\n[ \t]*\n|\s*\Z)", re.DOTALL)
_LIST_NUMBER_RE = re.compile(r"^\s*\d{1,3}[.)]\s+")
_SKIPPED_FIELDS = {"figure_captions", "figures", "graphical_abstract"}
_LANGUAGES = {"_en": " (English)", "_ko": " (Korean)"}


@dataclass
class _Section:
    number: str
    path: str
    pointer: str
    heading: str
    content: str


@dataclass
class _Block:
    """One paragraph, heading or front-matter field: ``where`` is its place in reader's terms."""

    kind: str
    where: str
    text: str
    pointer: str
    label: str
    source: str
    offset: int = 0

    @property
    def place(self) -> dict:
        return cc.place_in(self.pointer, self.label, self.source, self.offset)


def _outline(paper: dict) -> list[_Section]:
    """Every section in reading order with the number a reader cites it by ("" when none)."""
    roots = cc._sections(paper.get("sections"))
    typed = _author_numbered(roots)
    numberer = _HeadingNumberer(True)
    out: list[_Section] = []

    def walk(section: dict, pointer: str, path: str, level: int) -> None:
        heading = cc._text(section.get("heading")).strip()
        bare = _strip_heading_number(heading) or heading
        label = numberer.label(level, bare)
        number = label.split(" ", 1)[0].rstrip(".") if label != bare else ""
        if typed and (match := _HEADING_NUMBER_RE.match(heading)):
            number = match.group().strip().rstrip(".")
        path = f"{path} > {bare}" if path else bare
        content = cc._text(section.get("content"))
        out.append(_Section(number, path, pointer, bare, content))
        for i, sub in enumerate(cc._sections(section.get("subsections"))):
            walk(sub, f"{pointer}/subsections/{i}", path, level + 1)

    for i, section in enumerate(roots):
        walk(section, f"/sections/{i}", "", 1)
    return out


def _where(section: _Section) -> str:
    return f"Section {section.number}" if section.number else f"“{section.heading}”"


def _blocks(paper: dict) -> list[_Block]:
    blocks = []
    for field, keys in _TEXT_FIELDS:
        if field in _SKIPPED_FIELDS:
            continue
        for key in keys:
            value = paper.get(key)
            where = field.replace("_", " ").capitalize() + _LANGUAGES.get(key[-3:], "")
            items = enumerate(value) if isinstance(value, list) else [("", value)]
            for i, item in items:
                if text := _flatten(item).strip():
                    pointer = f"/{key}" if i == "" else f"/{key}/{i}"
                    blocks.append(_Block(where, where, text, pointer, where, text))
    for section in _outline(paper):
        where, pointer = _where(section), f"{section.pointer}/heading"
        if section.heading:
            blocks.append(
                _Block("heading", where, section.heading, pointer, section.path, section.heading)
            )
        for n, chunk in enumerate(_CHUNK_RE.finditer(section.content), 1):
            blocks.append(
                _Block(
                    "text",
                    f"{where}, paragraph {n}",
                    chunk.group(),
                    f"{section.pointer}/content",
                    section.path,
                    section.content,
                    chunk.start(),
                )
            )
    return blocks


def _moved_floats(pairs: dict[int, int], old: list[str], new: list[str]) -> dict[int, int]:
    """``{old number: new number}`` of the items whose caption is the same and unique.

    The numbers of the sections, figures and tables that a caption names do not count.
    """
    old, new = (
        [_SECTION_RE.sub("#", cc._FLOAT_REF_RE.sub("#", c)) for c in captions]
        for captions in (old, new)
    )
    return {
        i + 1: j + 1
        for j, i in pairs.items()
        if i != j and old[i] == new[j] and old.count(old[i]) == new.count(new[j]) == 1
    }


def _figure_items(paper: dict, same_files: set) -> list[tuple]:
    """``(caption, content)`` per figure.

    The content is empty when there is no file to read and for *same_files*, which both
    versions name: the earlier picture has been overwritten and cannot be compared.
    """
    captions = [strip_caption_label(_flatten(c)) for c in cc._items(paper.get("figure_captions"))]
    files = [str(f) for f in cc._items(paper.get("figures"))]
    items = []
    for n in range(max(len(captions), len(files))):
        content: Counter = Counter()
        if n < len(files) and os.path.isfile(files[n]) and files[n] not in same_files:
            with open(files[n], "rb") as f:
                content[hashlib.sha256(f.read()).hexdigest()] = 1
        items.append((captions[n] if n < len(captions) else "", content))
    return items


class _Versions:
    """Both versions with their paragraphs, figures and tables paired."""

    def __init__(self, old: dict, new: dict):
        self.old, self.new = old, new
        self.refs = [normalize_references(p.get("references")) for p in (old, new)]
        self.outlines = [_outline(p) for p in (old, new)]
        files = [{str(f) for f in cc._items(p.get("figures"))} for p in (old, new)]
        self.figures = [_figure_items(p, files[0] & files[1]) for p in (old, new)]
        self.tables = [cc._items(p.get("tables")) for p in (old, new)]
        self.figure_pairs = pair_floats(*self.figures)
        self.table_pairs = pair_tables(*self.tables)
        figure_captions = [[caption for caption, _file in items] for items in self.figures]
        table_captions = [[_caption(t) for t in tables] for tables in self.tables]
        self.moved = {
            "fig": _moved_floats(self.figure_pairs, *figure_captions),
            "tab": _moved_floats(self.table_pairs, *table_captions),
            "section": self._moved_sections(),
        }
        blocks, new_blocks = _blocks(old), _blocks(new)
        keys = [(b.kind, _comparable(self.updated(b.text), self.refs[0])) for b in blocks]
        new_keys = [(b.kind, _comparable(b.text, self.refs[1])) for b in new_blocks]
        self.captions = [
            (
                _Block("caption", "", items[0][i], "", "", ""),
                _Block(
                    "caption", f"{name} {j + 1}", items[1][j], pointer.format(j), name, items[1][j]
                ),
            )
            for name, pointer, pairs, items in (
                ("Fig.", "/figure_captions/{}", self.figure_pairs, figure_captions),
                ("Table", "/tables/{}/caption", self.table_pairs, table_captions),
            )
            for j, i in sorted(pairs.items())
        ]
        self.pairs = [
            (
                None if i is None else blocks[i],
                None if j is None else new_blocks[j],
                None not in (i, j) and keys[i] == new_keys[j],
            )
            for i, j in align(keys, new_keys, _similarity)
        ]

    def _moved_sections(self) -> dict[str, str]:
        numbers = []
        for outline in self.outlines:
            names = Counter(s.path.lower() for s in outline)
            numbers.append(
                {p: s.number for s in outline if s.number and names[p := s.path.lower()] == 1}
            )
        old, new = numbers
        return {n: new[path] for path, n in old.items() if new.get(path, n) != n}

    def updated(self, text: str) -> str:
        """Text of the old version with the numbers its sections and floats have now."""
        if self.moved["fig"] or self.moved["tab"]:
            text = renumber_mentions(text, self.moved, self.refs[0])
        if not self.moved["section"]:
            return text
        for match in reversed(_section_mentions(text)):
            body = _NUMBER_RE.sub(
                lambda n: self.moved["section"].get(n.group(), n.group()), match.group()
            )
            text = text[: match.start()] + body + text[match.end() :]
        return text


def _section_mentions(text: str) -> list[re.Match]:
    """Mentions of a section of this paper ("Section 5 of ACI 318" is not one)."""
    return [
        m
        for m in _SECTION_RE.finditer(text)
        if not OTHER_PAPER_RE.match(text, m.end())
        and not _OTHER_DOCUMENT_AFTER_RE.match(text, m.end())
        and not _OTHER_DOCUMENT_BEFORE_RE.search(text[max(0, m.start() - 40) : m.start()])
    ]


def _comparable(text: str, refs: list[str]) -> str:
    """*text* with white space, its list number and the numbers of its citations evened out."""
    numbers = cc._reference_numbers(refs)
    for start, end, groups, _own in reversed(cc.numeric_matches(text, refs)):
        cited = [
            (_ref_key(refs[numbers.index(n)]) if n in numbers else str(n)) + tail
            for ns, tail in groups
            for n in ns
        ]
        text = f"{text[:start]}[{'; '.join(sorted(cited))}]{text[end:]}"
    return " ".join(_LIST_NUMBER_RE.sub("", text).split())


@lru_cache(maxsize=4096)
def _words(text: str) -> Counter:
    return Counter(re.findall(r"\w+", text.lower()))


def _similarity(a: tuple, b: tuple) -> float:
    return overlap(_words(a[1]), _words(b[1])) if a[0] == b[0] else 0.0


def _sentences(text: str) -> list[tuple[int, str]]:
    """``(offset, sentence)`` pieces of *text*."""
    starts = [0, *(m.end() for m in cc._SENTENCE_END_RE.finditer(text))]
    ends = [*starts[1:], len(text)]
    return [(a, text[a:b].rstrip()) for a, b in zip(starts, ends, strict=True)]


def list_changes(old: dict, new: dict) -> list[dict]:
    """Every change between two ``paper_content`` versions.

    Each is ``{"kind": "edited" | "added" | "removed", "type", "where", "before",
    "after"}``; ``type`` is "text", "heading", "field", "table", "cell", "caption",
    "image" or "reference".  ``before`` and ``after`` keep the markup of the paper.  What
    the revised paper still holds has ``places`` (:func:`utils.citation_check.place_in`).
    Figure files are compared when both versions name files that can be read.
    """
    return _changes(_Versions(old, new))


def _changes(versions: _Versions) -> list[dict]:
    changes = []

    def add(type_: str, where: str, before: str, after: str, place: dict | None = None) -> None:
        kind = "edited" if before and after else "added" if after else "removed"
        change = {"kind": kind, "type": type_, "where": where, "before": before, "after": after}
        if place:
            change["places"] = [place]
        changes.append(change)

    for a, b, same in versions.pairs:
        if same:
            continue
        kind = (b or a).kind if (b or a).kind in ("text", "heading") else "field"
        if b is None:
            add(kind, versions.updated(a.where).split(", paragraph")[0], a.text, "")
        elif a is None or a.text != b.text:
            add(kind, b.where, a.text if a else "", b.text, b.place)

    old_tables, tables = versions.tables
    for j, table in enumerate(tables):
        where, caption = f"Table {j + 1}", _caption(table)
        place = cc.place_in(f"/tables/{j}", where, caption, 0)
        i = versions.table_pairs.get(j)
        if i is None:
            add("table", where, "", caption or where, place)
            continue
        old_caption = _caption(old_tables[i])
        if caption not in (old_caption, versions.updated(old_caption)):
            add("caption", where, old_caption, caption, place)
        for cell in table_changes(old_tables[i], table):
            add("cell", f"{where}, {cell['where']}", cell["before"], cell["after"], place)
    for i in range(len(old_tables)):
        if i not in versions.table_pairs.values():
            add("table", f"Table {i + 1} of the earlier version", _caption(old_tables[i]), "")

    old_figures, figures = versions.figures
    for j, (caption, file) in enumerate(figures):
        where = f"Fig. {j + 1}"
        place = cc.place_in(f"/figure_captions/{j}", where, caption, 0)
        i = versions.figure_pairs.get(j)
        if i is None:
            add("figure", where, "", caption or where, place)
            continue
        old_caption, old_file = old_figures[i]
        if caption not in (old_caption, versions.updated(old_caption)):
            add("caption", where, old_caption, caption, place)
        if file and old_file and file != old_file:
            add("image", where, "earlier image", "new image", place)
    for i, (caption, _file) in enumerate(old_figures):
        if i not in versions.figure_pairs.values():
            add("figure", f"Fig. {i + 1} of the earlier version", caption or f"Fig. {i + 1}", "")

    old_refs, refs = versions.refs
    old_keys, keys = ([_ref_key(r) for r in entries] for entries in (old_refs, refs))
    for n, (ref, key) in enumerate(zip(refs, keys, strict=True)):
        if key not in old_keys:
            place = cc.place_in(f"/references/{n}", "References", ref, 0)
            add("reference", "References", "", strip_numbering(ref), place)
    for ref, key in zip(old_refs, old_keys, strict=True):
        if key not in keys:
            add("reference", "References", strip_numbering(ref), "")
    return changes


def stale_cross_references(old: dict, new: dict) -> list[dict]:
    """Unchanged sentences that cite a section, figure or table by its former number.

    Each is ``{"code": "stale_reference", "message", "before", "after", "places"}``;
    ``after`` is the sentence with the present numbers ("" when the section is gone).
    """
    return _stale(_Versions(old, new))


def _stale(versions: _Versions) -> list[dict]:
    old_numbers, numbers = ({s.number for s in o} - {""} for o in versions.outlines)
    gone = old_numbers - numbers - set(versions.moved["section"])
    found = []
    for a, b in [pair[:2] for pair in versions.pairs] + versions.captions:
        if a is None or b is None:
            continue
        unchanged = {" ".join(s.split()) for _offset, s in _sentences(a.text)}
        for offset, sentence in _sentences(b.text):
            if " ".join(sentence.split()) not in unchanged:
                continue
            after = versions.updated(sentence)
            lost = [
                m.group()
                for m in _section_mentions(sentence)
                if gone & set(_NUMBER_RE.findall(m.group()))
            ]
            if after != sentence:
                mentions = (
                    [m.group() for p in (cc._FLOAT_REF_RE, _SECTION_RE) for m in p.finditer(text)]
                    for text in (sentence, after)
                )
                renamed = [f"{x} is now {y}" for x, y in zip(*mentions, strict=False) if x != y]
                message = "; ".join(renamed) or f"should read: {after}"
            elif lost:
                message, after = f"{', '.join(lost)} no longer exists", ""
            else:
                continue
            found.append(
                {
                    "code": "stale_reference",
                    "message": f"{b.where}: {message}, but the sentence was not changed",
                    "before": sentence,
                    "after": after,
                    "places": [cc.place_in(b.pointer, b.label, b.source, b.offset + offset)],
                }
            )
    return found


def update_cross_references(old: dict, new: dict) -> tuple[dict, list[dict]]:
    """*new* with the sentences of :func:`stale_cross_references` corrected, and that list."""
    paper = copy.deepcopy(new)
    stale = stale_cross_references(old, new)
    for finding in stale:
        if not finding["after"]:
            continue
        *path, last = finding["places"][0]["pointer"].strip("/").split("/")
        node = paper
        for key in path:
            node = node[int(key) if isinstance(node, list) else key]
        last = int(last) if isinstance(node, list) else last
        before, after = finding["before"], finding["after"]
        if isinstance(node[last], list):
            node[last] = [
                p.replace(before, after, 1) if isinstance(p, str) else p for p in node[last]
            ]
        elif isinstance(node[last], str):
            node[last] = node[last].replace(before, after, 1)
    return paper, stale


_QUOTE_RE = re.compile(r"(?:(?<!\d)\"|“)([^\"“”]*)[\"”]")
_MIN_QUOTE = 15
_ELLIPSIS_RE = re.compile(r"\[?(?:\.\.\.|…)\]?")
_ADDED_BEFORE_RE = re.compile(
    r"(?:\b(?:now\b|added|inserted|new (?:sentence|paragraph|text|passage)|rewritten"
    r"|revised (?:to|as)|replaced)|추가|수정|변경|반영)[^.;\"“”]{0,60}$",
    re.IGNORECASE,
)
_BESIDE_RE = re.compile(
    r"\b(?:after|before|following|beginning|starting|from|instead of|see)\b[^.;\"“”]{0,40}$",
    re.IGNORECASE,
)
_REMOVED_RE = re.compile(
    r"\b(?:remov|delet|omit|dropp|no longer|replac|withdr|instead of|merg|mov(?:ed|ing)|former"
    r"|previous|earlier|original|old\b|not\b)|삭제|제외|대체|이동|기존|않",
    re.IGNORECASE,
)
_NO_CHANGE_RE = re.compile(
    r"\b(?:no (?:further |additional )?changes?|none|not (?:been )?(?:changed|modified|revised)"
    r"|unchanged|already|kept|retained|remains?|see|refer to|checked|confirmed|verified|correct"
    r"|renumbered|is now (?:Section|Table|Fig))\b"
    r"|\b(?:as|is|are) (?:stated|given|described|explained|shown|reported)\b"
    r"|변경\s*없|수정하지|이미|유지|확인|참조",
    re.IGNORECASE,
)
_CITING_RE = re.compile(
    r"\bwe (?:(?:have|now|also|therefore) )*(?:cite|add|includ|refer)"
    r"|\b(?:is|are|was|were|been) (?:(?:now|also) )?(?:added|cited|included|discussed)\b"
    r"|추가하|인용하",
    re.IGNORECASE,
)
_VALUE = r"(?<![\w.])[-−]?\d[\d,]*(?:\.\d+)?"
_FROM_TO_RE = re.compile(
    rf"\b(?:chang|correct|revis|updat|fix|amend|replac)\w*\b[^.;\"“”]{{0,60}}?\bfrom\s+(?P<a>{_VALUE})"
    rf"\S*\s+to\s+(?P<b>{_VALUE})"
    r"(?!\s*(?:figures?|tables?|references?|pages?|words?|sections?|paragraphs?|characters?)\b)"
    rf"|(?P<c>{_VALUE})\S{{0,3}}에서\s+(?P<d>{_VALUE})\S{{0,3}}(?:으)?로\s*(?:수정|변경|정정)",
    re.IGNORECASE,
)
_MOVED_RE = re.compile(r"\bmov(?:ed|ing)\b|이동|옮", re.IGNORECASE)
_IMAGE_TEXT = r"\b(?:axis|axes|legends?|labels?|colou?r ?bars?|dpi)\b|[xyz]\s*축|가로축|세로축|범례"
_IMAGE_TEXT_RE = re.compile(_IMAGE_TEXT, re.IGNORECASE)
_IN_FIGURE_RE = re.compile(rf"\bfig(?:ure)?s?\b|그림|{_IMAGE_TEXT}", re.IGNORECASE)


def _flat(text: str) -> str:
    """Words of *text* without markup, case and punctuation."""
    return re.sub(r"[\W_]+", " ", plain_text(text).lower()).strip()


def _has_value(value: str, text: str) -> bool:
    number = re.escape(value.replace(",", ""))
    return bool(re.search(rf"(?<![\d.]){number}(?!\.?\d)", text.replace(",", "")))


def _quotes(text: str) -> list[re.Match]:
    """Quotations of *text* that are long enough to be looked up."""
    return [m for m in _QUOTE_RE.finditer(text) if len(m[1]) >= _MIN_QUOTE]


def _quoted_parts(quote: str) -> list[str]:
    return [part for piece in _ELLIPSIS_RE.split(quote) if (part := _flat(piece))]


def _cited_floats(text: str) -> list[str]:
    figures, tables = cc.extract_figure_references(text), cc.extract_table_references(text)
    return [f"Fig. {n}" for n in figures] + [f"Table {n}" for n in tables]


def _named_changes(text: str, versions: _Versions, changes: list[dict]) -> tuple[list, list]:
    """``(places named by number, changes the text names)`` of one description of changes.

    A change is named by its place, by words quoted from it or by the citation of an added
    or removed reference; else by the figure or table that its text cites.  A heading or
    field name counts only without a numbered place.
    """
    places = []
    for match in _section_mentions(text):
        detail = re.match(r",?\s*\(?paragraph\s+(\d+)", text[match.end() :], re.IGNORECASE)
        numbers = _NUMBER_RE.findall(match.group())
        places += [f"Section {n}" + (f", paragraph {detail[1]}" if detail else "") for n in numbers]
    places = list(dict.fromkeys(places + _cited_floats(text)))

    def at(place: str, change: dict) -> bool:
        return re.match(rf"{re.escape(place)}(?!\d)", change["where"]) is not None

    quotes = [_quoted_parts(q[1]) for q in _quotes(text)]
    refs = versions.refs[1] + versions.refs[0]
    cited = {
        _ref_key(refs[k - 1])
        for group in cc.author_date_matches(text, refs)
        for item in group["items"]
        for citation in item["citations"]
        for k in cc.match_author_date(citation, refs)
    }
    named = []
    for change in changes:
        after = _flat(change["after"])
        reference = change["type"] == "reference"
        if (
            any(at(place, change) for place in places)
            or any(parts and all(p in after for p in parts) for parts in quotes)
            or (reference and _ref_key(change["after"] or change["before"]) in cited)
        ):
            named.append(change)
    if places and not named:
        sections = [place.split(",")[0] for place in places]
        present = [versions.updated(place) for place in places + sections]
        named = [
            c
            for c in changes
            if any(at(place, c) for place in present)
            or (c["type"] == "text" and set(_cited_floats(c["after"])) & set(places))
        ]
    if places or named:
        return places, named
    headings = {_where(s): s.heading for o in versions.outlines for s in o}
    for change in changes:
        where = change["where"].split(", ")[0]
        name = headings.get(where, where)
        end = "" if cc._is_hangul(name[-1:]) else r"\b"
        match = re.search(rf"\b{re.escape(name)}{end}", text, re.IGNORECASE) if name else None
        if match and not match.group()[0].islower():
            named.append(change)
    return places, named


def check_promises(record: dict, old: dict, new: dict) -> dict:
    """Compare the responses of a revision record with both versions of the paper.

    Returns ``{"issues": [...], "unnamed": [...]}``.  An issue is ``{"comment": id,
    "reviewer", "number", "code", "message"}``, with ``places`` where a passage is meant.
    Codes: ``quote_missing``, ``quote_unchanged``, ``no_section``, ``no_figure``,
    ``no_table``, ``place_unchanged``, ``citation_missing`` and ``value_change``.
    ``unnamed`` holds the changes (:func:`list_changes`) that no response names.
    """
    versions = _Versions(old, new)
    changes = _changes(versions)
    texts = []
    for k, paper in enumerate((old, new)):
        passages = [pair[k].text for pair in versions.pairs if pair[k]]
        tables = _flatten(paper.get("tables"))
        texts.append(_flat("\n".join([*passages, cc.body_text(paper), tables, *versions.refs[k]])))
    issues = []
    unnamed = {id(c) for c in changes}
    for reviewer, number, comment in by_reviewer(record):
        if comment.get("status") != "addressed":
            continue
        response, did = (str(comment.get(k) or "") for k in ("response", "changes_made"))
        places, named = _named_changes(did, versions, changes)
        unnamed -= {id(c) for c in named}
        found = [
            *_broken_quotes(did, response, _flat(comment.get("comment") or ""), versions, texts),
            *_broken_places(did, places, named, versions),
            *_missing_citations(did, response, versions),
            *_missing_values(did, changes),
        ]
        who = {"comment": comment["id"], "reviewer": reviewer, "number": number}
        for code, message, passages in found:
            issue = {**who, "code": code, "message": message}
            issues.append({**issue, "places": passages} if passages else issue)
    return {"issues": issues, "unnamed": [c for c in changes if id(c) in unnamed]}


def _broken_quotes(did: str, response: str, asked: str, versions: _Versions, texts: list[str]):
    """Quotations that are in neither version, or new ones that were there before.

    Words printed inside a picture (an axis label) cannot be looked up.
    """
    old_text, new_text = texts
    for source in (did, response):
        for match in _quotes(source):
            quote, before = match[1], source[: match.start()]
            claimed = _ADDED_BEFORE_RE.search(before) and not _BESIDE_RE.search(before)
            parts = _quoted_parts(quote)
            if not parts or _flat(quote) in asked or not (source is did or claimed):
                continue
            shown = f"“{quote[:90]}”"
            if not all(p in new_text or p in old_text for p in parts):
                if not _IMAGE_TEXT_RE.search(source):
                    yield "quote_missing", f"quoted text is not in the revised paper: {shown}", []
            elif (
                claimed
                and not _MOVED_RE.search(source)
                and all(p in new_text and p in old_text for p in parts)
            ):
                here = [b.place for _a, b, _s in versions.pairs if b and parts[0] in _flat(b.text)]
                yield (
                    "quote_unchanged",
                    f"quoted text was already in the submitted paper: {shown}",
                    here[:1],
                )


def _broken_places(did: str, places: list[str], named: list[dict], versions: _Versions):
    """Named sections, figures and tables that do not exist or are the same in both versions."""
    old_sections, sections = ({s.number for s in o} for o in versions.outlines)
    counts = {"Fig.": len(versions.figures[1]), "Table": len(versions.tables[1])}
    codes = {"Section": "no_section", "Fig.": "no_figure", "Table": "no_table"}
    removed = bool(_REMOVED_RE.search(did))
    missing = False
    for kind, n in dict.fromkeys(tuple(p.split(",")[0].split(" ")) for p in places):
        exists = n in sections if kind == "Section" else int(n) <= counts[kind]
        if not exists and not (removed and (kind != "Section" or n in old_sections)):
            missing = True
            yield codes[kind], f"{kind} {n} does not exist in the revised paper", []
    unread = {f"Fig. {n}" for n, (_c, file) in enumerate(versions.figures[1], 1) if not file}
    if not places or named or missing or unread & set(places) or _NO_CHANGE_RE.search(did):
        return
    numbers = {p.split(",")[0].removeprefix("Section ") for p in places}
    passages = [
        cc.place_in(f"{s.pointer}/content", s.path, s.content, 0)
        for s in versions.outlines[1]
        if s.number in numbers
    ]
    yield "place_unchanged", f"{', '.join(places)}: the same in both versions", passages


def _missing_citations(did: str, response: str, versions: _Versions):
    """Works said to be cited that the revised reference list does not have."""
    old_refs, refs = versions.refs
    citing = [s for _offset, s in _sentences(response) if _CITING_RE.search(s)]
    for sentence in [s for _offset, s in _sentences(did)] + citing:
        if _REMOVED_RE.search(sentence):
            continue
        for group in cc.author_date_matches(sentence, refs + old_refs):
            for citation in (c for item in group["items"] for c in item["citations"]):
                if not cc.match_author_date(citation, refs):
                    name = f"{citation['names']} ({citation['year']})"
                    yield "citation_missing", f"{name} is not in the revised references", []


def _missing_values(did: str, changes: list[dict]):
    """Corrections "from X to Y" outside the figures whose values are not among the changes."""
    text = " ".join(s for _offset, s in _sentences(did) if not _IN_FIGURE_RE.search(s))
    for match in _FROM_TO_RE.finditer(text):
        a, b = match["a"] or match["c"], match["b"] or match["d"]
        if not (
            any(_has_value(a, c["before"]) for c in changes)
            and any(_has_value(b, c["after"]) for c in changes)
        ):
            yield "value_change", f"no change from {a} to {b} was found", []


class _PrintedLines:
    """Finds text in the ``line_log`` of :func:`utils.pdf_generator.generate_pdf`."""

    def __init__(self, log: list[tuple[str, int]], numbered: bool):
        self.numbered = numbered
        self.text, self.lines = "", []
        for n, (line, page) in enumerate(log, 1):
            letters = self._letters(line)
            self.text += letters
            self.lines += [(page, n)] * len(letters)

    @staticmethod
    def _letters(text: str) -> str:
        return re.sub(r"[\W_]+", "", plain_text(text).lower())

    def find(self, sentences: list[str]) -> str:
        """``page 24, lines 562–567`` of the *sentences* that occur once, else ""."""
        ends = []
        for sentence in sentences:
            letters = self._letters(sentence)
            head, tail = letters[:40], letters[-40:]
            start = self.text.find(head) if len(head) >= 12 else -1
            stop = self.text.find(tail, start)
            if start >= 0 and stop >= 0 and self.text.find(head, start + 1) < 0:
                ends += [self.lines[start], self.lines[stop + len(tail) - 1]]
        if not ends:
            return ""
        (page, first), (last_page, last) = min(ends), max(ends)
        pages = f"page {page}" if page == last_page else f"pages {page}–{last_page}"
        if not self.numbered:
            return pages
        return f"{pages}, line {first}" if first == last else f"{pages}, lines {first}–{last}"


_MAX_QUOTED_WORDS = 120
_MAX_CELLS = 6


def letter_quotes(record: dict, old: dict, new: dict, line_log=None, line_numbers=True) -> dict:
    """The changed text named by each response: ``{comment id: [(place, text), ...]}``.

    An edited paragraph gives its changed sentences, a table cell "before → after", a new
    figure or table its caption.  *line_log* (:func:`utils.pdf_generator.generate_pdf`)
    adds the page and, with *line_numbers*, the lines of the PDF.
    """
    versions = _Versions(old, new)
    changes = _changes(versions)
    printed = _PrintedLines(line_log, line_numbers) if line_log else None
    numbers = EquationNumbers()
    for section in versions.outlines[1]:
        numbers.scan(section.content)

    def references(match: re.Match) -> str:
        number = numbers.lookup(match[2].strip()) or "?"
        return f"({number})" if match[1] else str(number)

    def quoted(change: dict) -> tuple[str, str] | None:
        where, before, after = change["where"], change["before"], change["after"]
        if change["type"] == "cell":
            return where, f"{before or '—'} → {after or '—'}"
        if change["type"] == "image":
            return where, after
        old_sentences = {_flat(s) for _o, s in _sentences(before)}
        parts, last = [], -2
        for k, (_offset, sentence) in enumerate(_sentences(after or before)):
            if re.search(r"[^\W\d]", sentence) and (
                not after or _flat(sentence) not in old_sentences
            ):
                if parts and k != last + 1:
                    parts.append("[…]")
                parts.append(sentence)
                last = k
        if not parts:
            return None
        if printed and after and change["type"] in ("text", "field"):
            lines = printed.find([p for p in parts if p != "[…]"]) or printed.find([after])
            where += f" ({lines})" if lines else ""
        words = re.sub(r"\\(eq)?ref\s*\{([^{}]*)\}", references, " ".join(parts)).split()
        text = " ".join(words[:_MAX_QUOTED_WORDS]) + (
            " […]" if len(words) > _MAX_QUOTED_WORDS else ""
        )
        return where, f"“{text}”" if after else f"removed: “{text}”"

    quotes = {}
    for comment in record["comments"]:
        if comment.get("status") != "addressed":
            continue
        did = str(comment.get("changes_made") or "")
        _places, named = _named_changes(did, versions, changes)
        cells = Counter(c["where"].split(",")[0] for c in named if c["type"] == "cell")
        entries = []
        for change in named:
            table = change["where"].split(",")[0]
            if change["type"] == "cell" and cells[table] > _MAX_CELLS:
                entry = (table, f"{cells[table]} entries changed")
            elif change["type"] == "heading" and change["kind"] == "edited":
                entry = (change["where"], f"heading: “{change['after']}”")
            else:
                entry = quoted(change)
            if entry and entry not in entries:
                entries.append(entry)
        if entries:
            quotes[comment["id"]] = entries
    return quotes
