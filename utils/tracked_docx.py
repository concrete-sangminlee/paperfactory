"""Marked copies of a revision: Word tracked changes and latexdiff.

:func:`marked_manuscript` exports two versions of a paper and marks their
differences.  :func:`track_docx` compares two .docx files written by
:func:`utils.word_generator.generate_word` block by block and word by word, and
writes a copy of the newer file in which every difference is a tracked change.
Accepting all changes gives the newer manuscript, rejecting them the older one.
"""

from __future__ import annotations

import copy
import datetime
import hashlib
import re
import shutil
import subprocess
import tempfile
import warnings
from collections import Counter
from difflib import SequenceMatcher
from io import BytesIO
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from lxml import etree

from utils.latex_generator import generate_latex
from utils.manuscript_model import author_block
from utils.paper_io import DEFAULT_PAPERS_DIR
from utils.revision_tracker import align, overlap
from utils.word_generator import generate_word

__all__ = ["marked_manuscript", "track_docx"]

_TOKEN_RE = re.compile(r"\s+|[\w'’-]+(?:[.,]\d+)*|[^\w\s]")
_P, _TABLE, _ROW, _RUN, _TEXT, _LINK, _PPR, _RPR, _NUM_ID, _ID = (
    qn(f"w:{name}") for name in "p tbl tr r t hyperlink pPr rPr numId id".split()
)
_BOOKMARKS = {qn("w:bookmarkStart"), qn("w:bookmarkEnd")}
_BLIP, _EMBED = qn("a:blip"), qn("r:embed")
_PICTURE = "{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}docPr"
_VAL = qn("w:val")
_OBJECT_WEIGHT = 5


class _Tracker:
    """The two packages and the change marks, pictures and lists written to the newer one."""

    def __init__(self, old, new, author: str, date: str):
        self.old, self.new = old.part, new.part
        self.author, self.date = author, date
        body = new.element.body
        self.last_id = max((int(b.get(_ID)) for b in body.iter(*_BOOKMARKS)), default=0)
        self.last_picture = max((int(p.get("id")) for p in body.iter(_PICTURE)), default=0)
        self.num_ids: dict[int, int] = {}
        self.count: Counter = Counter()

    def mark(self, kind: str):
        """An empty ``w:ins``, ``w:del`` or ``w:pPrChange`` with a new id."""
        self.last_id += 1
        element = OxmlElement(f"w:{kind}")
        for name, value in (
            ("id", str(self.last_id)),
            ("author", self.author),
            ("date", self.date),
        ):
            element.set(qn(f"w:{name}"), value)
        return element

    def imported(self, element):
        """A copy of an *element* of the older file whose picture and list ids fit the newer."""
        element = copy.deepcopy(element)
        for bookmark in list(element.iter(*_BOOKMARKS)):
            bookmark.getparent().remove(bookmark)
        for blip in element.iter(_BLIP):
            image = BytesIO(self.old.related_parts[blip.get(_EMBED)].blob)
            blip.set(_EMBED, self.new.get_or_add_image(image)[0])
        for picture in element.iter(_PICTURE):
            self.last_picture += 1
            picture.set("id", str(self.last_picture))
        for num_id in element.iter(_NUM_ID):
            num_id.set(_VAL, str(self._list_id(int(num_id.get(_VAL)))))
        return element

    def _list_id(self, old_id: int) -> int:
        if old_id not in self.num_ids:
            source = self.old.numbering_part.element.num_having_numId(old_id)
            num = self.new.numbering_part.element.add_num(source.abstractNumId.val)
            num.extend(copy.deepcopy(o) for o in source.findall(qn("w:lvlOverride")))
            self.num_ids[old_id] = num.numId
        return self.num_ids[old_id]

    def pair_lists(self, old_p, new_p) -> None:
        """Let deleted items of the list of *old_p* join the list of *new_p*."""
        a, b = (p.find(f".//{_NUM_ID}") for p in (old_p, new_p))
        if None not in (a, b) and _list_start(a, self.old) == _list_start(b, self.new):
            self.num_ids.setdefault(int(a.get(_VAL)), int(b.get(_VAL)))

    def changed(self, kind: str, pieces) -> list:
        """The elements of *pieces* inside ``w:ins``/``w:del`` (a link holds its ``w:ins``)."""
        out = []
        for element in _join(pieces):
            is_link = element.tag == _LINK
            if kind == "del":
                for name, deleted in (("t", "delText"), ("instrText", "delInstrText")):
                    for text in list(element.iter(qn(f"w:{name}"))):
                        text.tag = qn(f"w:{deleted}")
            elif is_link:
                inserted = self.mark(kind)
                inserted.extend(list(element))
                element.append(inserted)
                out.append(element)
                continue
            if not out or out[-1].tag != qn(f"w:{kind}"):
                out.append(self.mark(kind))
            out[-1].extend(list(element) if is_link else [element])
        self.count[kind] += bool(out)
        return out

    def whole_paragraph(self, paragraph, *kinds: str) -> None:
        """Track all of *paragraph*, its paragraph mark included."""
        _fill(paragraph, self.changed(kinds[0], _pieces(paragraph, self.new)))
        ppr = paragraph.get_or_add_pPr()
        rpr = ppr.find(_RPR)
        if rpr is None:
            rpr = OxmlElement("w:rPr")
            ppr.insert_element_before(rpr, "w:sectPr", "w:pPrChange")
        for i, kind in enumerate(kinds):
            rpr.insert(i, self.mark(kind))

    def whole_block(self, block, kind: str) -> None:
        """Track all of a paragraph, table or table row."""
        for row in block.iter(_ROW):
            row.get_or_add_trPr().append(self.mark(kind))
        for paragraph in list(block.iter(_P)):
            self.whole_paragraph(paragraph, kind)

    def paragraph(self, old_p, new_p) -> None:
        """Turn *new_p* into the marked-up form of both paragraphs."""
        if _layout(old_p, self.old) != _layout(new_p, self.new):
            before = old_p.find(_PPR)
            before = OxmlElement("w:pPr") if before is None else self.imported(before)
            for rpr in before.findall(_RPR):
                before.remove(rpr)
            change = self.mark("pPrChange")
            change.append(before)
            new_p.get_or_add_pPr().append(change)
            self.count["format"] += 1
        old, new = _pieces(old_p, self.old), _pieces(new_p, self.new)
        old_keys, new_keys = [key for key, _e in old], [key for key, _e in new]
        if old_keys == new_keys:
            return
        elements = []
        for same, i1, i2, j1, j2 in _spans(old_keys, new_keys):
            if same:
                elements += _join(new[j1:j2])
                continue
            gone = [
                (key, [self.imported(e) for e in group if e.tag not in _BOOKMARKS])
                for key, group in old[i1:i2]
            ]
            elements += self.changed("del", gone) + self.changed("ins", new[j1:j2])
        _fill(new_p, elements)

    def table(self, old_table, new_table) -> None:
        """Compare two tables of the same width row by row and cell by cell."""
        old_rows, new_rows = old_table.findall(_ROW), new_table.findall(_ROW)
        for i, j, place in self._places(old_rows, new_rows, new_rows[0].addprevious):
            if i is None:
                self.whole_block(new_rows[j], "ins")
            elif j is None:
                row = self.imported(old_rows[i])
                place(row)
                self.whole_block(row, "del")
            else:
                paragraphs = zip(old_rows[i].iter(_P), new_rows[j].iter(_P), strict=True)
                for old_p, new_p in list(paragraphs):
                    self.paragraph(old_p, new_p)

    def _places(self, old_blocks, new_blocks, first):
        """``(old index, new index, place)`` in order; ``place(e)`` puts *e* at this position."""
        keys = [
            [_content(b, part) for b in blocks]
            for blocks, part in ((old_blocks, self.old), (new_blocks, self.new))
        ]
        last = [first]

        def place(element) -> None:
            last[0](element)
            last[0] = element.addnext

        for i, j in align(*keys, _similarity):
            yield i, j, place
            if j is not None:
                last[0] = new_blocks[j].addnext

    def body(self, old_body, new_body) -> None:
        old_blocks, new_blocks = (
            [b for b in body if b.tag in (_P, _TABLE)] for body in (old_body, new_body)
        )
        for i, j, place in self._places(old_blocks, new_blocks, new_body[0].addprevious):
            if None not in (i, j) and old_blocks[i].tag == _P:
                self.pair_lists(old_blocks[i], new_blocks[j])
                self.paragraph(old_blocks[i], new_blocks[j])
                continue
            if None not in (i, j) and _columns(old_blocks[i]) == _columns(new_blocks[j]):
                self.table(old_blocks[i], new_blocks[j])
                continue
            if i is not None:
                block = self.imported(old_blocks[i])
                place(block)
                self.whole_block(block, "del")
                if block.tag == _TABLE:
                    separator = OxmlElement("w:p")
                    place(separator)
                    self.whole_paragraph(separator, "ins", "del")
            if j is not None:
                self.whole_block(new_blocks[j], "ins")


def _xml(element) -> bytes:
    return etree.tostring(element, method="c14n", exclusive=True)


def _list_start(num_id, part) -> str:
    """First number of the list that a ``w:numId`` element points to ("" for bullets)."""
    num = part.numbering_part.element.num_having_numId(int(num_id.get(_VAL)))
    start = num.find(f"{qn('w:lvlOverride')}/{qn('w:startOverride')}")
    return start.get(_VAL) if start is not None else ""


def _layout(paragraph, part) -> bytes:
    """Paragraph properties as comparable XML; a list is known by its first number."""
    ppr = copy.deepcopy(paragraph.find(_PPR))
    if ppr is None:
        return b""
    for num_id in ppr.iter(_NUM_ID):
        num_id.set(_VAL, _list_start(num_id, part))
    for child in ppr.findall(_RPR):
        ppr.remove(child)
    return _xml(ppr) if len(ppr) else b""


def _pieces(paragraph, part) -> list[tuple]:
    """``(key, elements)`` of a paragraph: one piece per word, field, link, equation or picture.

    A bookmark stays with the piece that follows it and is not a difference.
    """
    pieces, waiting, field, depth = [], [], [], 0
    for child in paragraph:
        if child.tag == _PPR:
            continue
        if child.tag in _BOOKMARKS:
            waiting.append(child)
            continue
        ends = [c.get(qn("w:fldCharType")) for c in child.iter(qn("w:fldChar"))]
        depth += ends.count("begin")
        if depth:
            field += [*waiting, child]
            waiting = []
            depth -= ends.count("end")
            if not depth:
                pieces.append(((("field", _plain(field)), b""), field))
                field = []
            continue
        rpr = child.find(_RPR) if child.tag == _RUN else None
        style = _xml(rpr) if rpr is not None else b""
        if child.tag == _RUN and {c.tag for c in child} - {_RPR} == {_TEXT}:
            for token in _TOKEN_RE.findall(_plain([child])):
                run = OxmlElement("w:r")
                if rpr is not None:
                    run.append(copy.deepcopy(rpr))
                text = OxmlElement("w:t")
                text.set(qn("xml:space"), "preserve")
                text.text = token
                run.append(text)
                pieces.append(((token, style), [*waiting, run]))
                waiting = []
            continue
        images = [b.get(_EMBED) for b in child.iter(_BLIP)]
        if child.tag == _LINK:
            key = ("link", _plain([child]))
        elif images:
            key = tuple(hashlib.sha256(part.related_parts[i].blob).digest() for i in images)
        else:
            key = _xml(child)
        pieces.append(((key, style), [*waiting, child]))
        waiting = []
    if waiting and pieces:
        pieces[-1][1].extend(waiting)
    return pieces


def _plain(elements) -> str:
    return "".join(t.text or "" for element in elements for t in element.iter(_TEXT))


def _join(pieces) -> list:
    """The elements of *pieces*, neighbouring words of one format put back into one run."""
    out, last_style, last_text = [], b"", None
    for (key, style), elements in pieces:
        is_word = isinstance(key, str)
        if is_word and last_text is not None and style == last_style and len(elements) == 1:
            last_text.text += key
            continue
        out += elements
        last_style, last_text = style, elements[-1].find(_TEXT) if is_word else None
    return out


def _fill(paragraph, elements) -> None:
    for child in list(paragraph):
        if child.tag != _PPR:
            paragraph.remove(child)
    paragraph.extend(elements)


def _spans(old_keys, new_keys) -> list[list]:
    """``[same, i1, i2, j1, j2]`` runs; a lone short word between two changes joins them."""
    ops = SequenceMatcher(None, old_keys, new_keys, False).get_opcodes()
    spans: list[list] = []
    for k, (tag, *ends) in enumerate(ops):
        kept = "".join(
            key if isinstance(key, str) else "####" for key, _s in old_keys[slice(*ends[:2])]
        )
        inner = 0 < k < len(ops) - 1
        same = tag == "equal" and not (inner and ends[1] - ends[0] <= 3 and len(kept.strip()) <= 3)
        if spans and spans[-1][0] == same:
            spans[-1][2], spans[-1][4] = ends[1], ends[3]
        else:
            spans.append([same, *ends])
    return spans


def _content(block, part) -> tuple:
    """Hashable content of a block: tag, paragraph style and, per paragraph, pieces and layout."""
    style = block.find(f"{_PPR}/{qn('w:pStyle')}")
    paragraphs = list(block.iter(_P))
    return (
        block.tag,
        style.get(_VAL) if style is not None else "",
        tuple(tuple(key for key, _e in _pieces(p, part)) for p in paragraphs),
        tuple(_layout(p, part) for p in paragraphs),
    )


def _similarity(a: tuple, b: tuple) -> float:
    """Shared part of the words of two blocks; an equation or picture counts as several."""
    if a[:2] != b[:2]:
        return 0.0
    counts = []
    for _tag, _style, paragraphs, _layouts in (a, b):
        count: Counter = Counter()
        for key, _s in (piece for pieces in paragraphs for piece in pieces):
            if not isinstance(key, str):
                count[key] += _OBJECT_WEIGHT
            elif key.strip():
                count[key] += 1
        counts.append(count)
    return overlap(*counts) if any(counts) else 1.0


def _columns(table) -> int:
    return len(table.findall(f"{qn('w:tblGrid')}/{qn('w:gridCol')}"))


def track_docx(old_path, new_path, out_path, author: str = "Authors", date=None) -> dict:
    """Write *out_path*: the newer manuscript with tracked changes against the older one.

    *date* is a ``datetime`` (default: now).  Returns the number of ``insertions``,
    ``deletions`` and ``format_changes``.
    """
    date = date or datetime.datetime.now(datetime.timezone.utc)
    old, new = Document(old_path), Document(new_path)
    tracker = _Tracker(old, new, author, date.strftime("%Y-%m-%dT%H:%M:%SZ"))
    tracker.body(old.element.body, new.element.body)
    new.save(out_path)
    names = {"ins": "insertions", "del": "deletions", "format": "format_changes"}
    return {name: tracker.count[kind] for kind, name in names.items()}


def marked_manuscript(
    old: dict,
    new: dict,
    journal_key: str,
    output_dir: str = None,
    author: str = None,
    formats=("docx",),
) -> dict:
    """Export the revised paper with its differences from the submitted one marked.

    *old* and *new* are ``paper_content`` dicts with their figure files in ``figures``.
    ``"docx"`` is a Word file with tracked changes by *author* (default: the
    corresponding author of *new*), ``"latex"`` the output of ``latexdiff``.  Returns
    ``{"docx": path, "tex": path, "insertions", "deletions", "format_changes"}`` for the
    formats asked for.  Raises ``FileNotFoundError`` when latexdiff is not installed.
    """
    if "latex" in formats and not shutil.which("latexdiff"):
        raise FileNotFoundError(
            "latexdiff is not installed; it is in the TeX distributions and in the "
            "latexdiff package of Debian and Ubuntu"
        )
    output_dir = Path(output_dir or DEFAULT_PAPERS_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    result = {}
    with tempfile.TemporaryDirectory() as tmp, warnings.catch_warnings():
        warnings.simplefilter("ignore")

        def export(generate) -> list:
            return [
                generate(paper, journal_key, paper.get("figures"), output_dir=f"{tmp}/{name}")
                for name, paper in (("old", old), ("new", new))
            ]

        if "docx" in formats:
            before, after = export(generate_word)
            result["docx"] = str(output_dir / f"{Path(after).stem}_marked.docx")
            corresponding = author_block(new.get("authors")).corresponding
            author = author or (corresponding[0].name if corresponding else "Authors")
            result |= track_docx(before, after, result["docx"], author)
        if "latex" in formats:
            (before, _bib), (after, bib) = export(generate_latex)
            marked = output_dir / f"{Path(after).stem}_marked.tex"
            marked.write_text(_latexdiff(before, after), encoding="utf-8")
            shutil.copy2(bib, output_dir)
            pictures = Path(after).with_name(f"{Path(after).stem}_figures")
            if pictures.is_dir():
                shutil.copytree(pictures, output_dir / pictures.name, dirs_exist_ok=True)
            result["tex"] = str(marked)
    return result


_DIFF_BEFORE_END_RE = re.compile(r"(\\DIF\w+FL)[ \t]*(?=\\end\{)")
_DELETED_LAST_ROW_RE = re.compile(r"(\\DIFdelendFL)[ \t]*(?=\\bottomrule)")
_BIBLIOGRAPHY_RE = re.compile(r"\\begin\{thebibliography\}\{\d+\}")


def _latexdiff(before: str, after: str) -> str:
    """latexdiff of two exported .tex files, repaired so that every document class compiles.

    Its frames around new pictures break tables with a new last row, a deleted last row
    loses the ``\\\\`` before the rule, and endfloat (ASCE) needs ``\\end{figure}`` on a line
    of its own.  A reference list whose length changed would leave its deleted first entries
    outside the list, so *before* gets the ``\\begin{thebibliography}`` of *after*.
    """
    if begin := _BIBLIOGRAPHY_RE.search(Path(after).read_text(encoding="utf-8")):
        text = Path(before).read_text(encoding="utf-8")
        text = _BIBLIOGRAPHY_RE.sub(lambda _old: begin[0], text)
        Path(before).write_text(text, encoding="utf-8")
    command = ["latexdiff", "--graphics-markup=none", "--exclude-textcmd=author", before, after]
    done = subprocess.run(command, capture_output=True)
    if done.returncode:
        message = done.stderr.decode("utf-8", "replace").strip().splitlines()
        raise RuntimeError(f"latexdiff failed: {message[-1] if message else done.returncode}")
    text = _DELETED_LAST_ROW_RE.sub(r"\1 \\\\\n", done.stdout.decode("utf-8"))
    return _DIFF_BEFORE_END_RE.sub(r"\1\n", text)
