"""Light body-text markup shared by the Word, PDF and LaTeX generators.

``paper_content`` text fields are plain strings.  This module turns them into
a small document model that every generator renders the same way:

Blocks (:func:`parse_blocks`)
    * paragraphs, separated by a blank line (single line breaks inside a
      paragraph are spaces, as in LaTeX and Markdown);
    * bullet lists -- lines starting with ``- ``, ``* `` or ``• ``;
    * numbered lists -- lines starting with ``1. `` or ``1) ``;
    * display equations -- ``$$...$$`` or ``\\[...\\]``, numbered in document
      order; ``\\label{eq:name}`` inside the equation names it, and
      ``\\ref{eq:name}``/``\\eqref{eq:name}`` in the text cites its number.  A
      number written after the equation (``$$...$$ (3)``, as produced by
      :func:`utils.equation_utils.number_equations`) is replaced.

Inline markup (:func:`parse_inline`)
    ``*italic*``, ``**bold**``, ``^{superscript}``, ``_{subscript}``, inline
    math ``$...$``/``\\(...\\)``; ``\\*``, ``\\$``, ``\\^`` and ``\\_`` are
    literal characters.  Braces are required for scripts, so ``50_000`` and
    ``m^2`` stay literal text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from utils.equation_utils import DISPLAY_EQ_PATTERN, INLINE_EQ_PATTERN
from utils.math_render import split_label
from utils.rich_text import parse_markup

__all__ = [
    "Block",
    "EquationNumbers",
    "Inline",
    "cited_floats",
    "parse_blocks",
    "parse_inline",
    "plain_text",
]


@dataclass
class Inline:
    """One inline piece.

    ``kind`` is "text", "math" (LaTeX source), "eqref" (``\\eqref{label}``,
    printed "(n)") or "ref" (``\\ref{label}``, printed "n").
    """

    kind: str
    text: str
    style: frozenset = frozenset()  # subset of {"b", "i", "sup", "sub"}


@dataclass
class Block:
    """``kind`` is "para", "list" or "equation"."""

    kind: str
    inlines: list = field(default_factory=list)  # para
    items: list = field(default_factory=list)  # list: list of inline lists
    ordered: bool = False
    start: int = 1
    latex: str = ""  # equation
    number: int | None = None
    label: str | None = None
    continuation: bool = False  # para directly after an equation (no indent)


class EquationNumbers:
    """Shared display-equation counter and ``\\label`` -> number map.

    :meth:`scan` pre-assigns numbers in document order so that a reference
    may precede its equation; :meth:`next` hands them out while rendering.
    """

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.count = 0
        self.labels: dict[str, int] = {}
        self._scanned = 0

    def scan(self, text: str) -> None:
        for match in DISPLAY_EQ_PATTERN.finditer(text or ""):
            self._scanned += 1
            latex = match.group(1) if match.group(1) is not None else match.group(2)
            _, label = split_label(latex or "")
            if label and label not in self.labels:
                self.labels[label] = self._scanned

    def next(self) -> int:
        self.count += 1
        return self.count

    def lookup(self, label: str) -> int | None:
        return self.labels.get(label)


_EQ_NUMBER_AFTER = re.compile(r"^[ \t]*\(\d{1,3}\)")
_BULLET_RE = re.compile(r"^[ \t]*[-*•][ \t]+(\S.*)$")
_NUMBERED_RE = re.compile(r"^[ \t]*(\d{1,3})[.)][ \t]+(\S.*)$")
_EQREF_RE = re.compile(r"\\(eq)?ref\s*\{([^{}]*)\}")
_SCRIPT_RE = re.compile(r"(?<!\\)\^\{([^{}]*)\}|(?<!\\)_\{([^{}]*)\}")
_PH_BASE = 0xF0000  # supplementary private-use plane: never in real text


def _protect(text: str):
    """Replace inline math and eq. references by placeholder characters."""
    stash: list[Inline] = []

    def keep(item: Inline) -> str:
        stash.append(item)
        return chr(_PH_BASE + len(stash) - 1)

    def math(m):
        latex = m.group(1) if m.group(1) is not None else m.group(2)
        return keep(Inline("math", (latex or "").strip()))

    text = INLINE_EQ_PATTERN.sub(math, text)
    text = _EQREF_RE.sub(
        lambda m: keep(Inline("eqref" if m.group(1) else "ref", m.group(2).strip())), text
    )
    text = text.replace("\\$", keep(Inline("text", "$")))
    text = text.replace("\\^", keep(Inline("text", "^"))).replace("\\_", keep(Inline("text", "_")))
    # Scripts become placeholders too, so that "*C*_{p}" still closes the italics.
    text = _SCRIPT_RE.sub(
        lambda m: keep(
            Inline("sup", m.group(1)) if m.group(1) is not None else Inline("sub", m.group(2))
        ),
        text,
    )
    return text, stash


def parse_inline(text) -> list[Inline]:
    """Inline pieces of *text* (see the module docstring for the markup)."""
    text = "" if text is None else str(text)
    if not text:
        return []
    protected, stash = _protect(text)
    out: list[Inline] = []

    def add(kind: str, chunk: str, style: frozenset) -> None:
        if not chunk:
            return
        if out and kind == "text" and out[-1].kind == "text" and out[-1].style == style:
            out[-1] = Inline("text", out[-1].text + chunk, style)
        else:
            out.append(Inline(kind, chunk, style))

    def add_text(chunk: str, style: frozenset) -> None:
        pos = 0
        for ph in re.finditer(r"[\U000F0000-\U000FFFFD]", chunk):
            add("text", chunk[pos : ph.start()], style)
            item = stash[ord(ph.group()) - _PH_BASE]
            if item.kind in ("sup", "sub"):
                for sub in parse_inline(item.text):
                    extra = {item.kind} if sub.kind == "text" else set()
                    add(sub.kind, sub.text, (style | sub.style | extra) - {"sup", "sub"} | extra)
            elif item.kind == "text":
                add("text", item.text, style)
            else:
                add(item.kind, item.text, style - {"sup", "sub"})
            pos = ph.end()
        add("text", chunk[pos:], style)

    for chunk, rstyle in parse_markup(protected):
        add_text(chunk, frozenset(rstyle))
    return out


def plain_text(text) -> str:
    """Readable plain text of marked-up *text* (markup removed, math as Unicode)."""
    from utils.equation_utils import _latex_to_readable

    out = []
    for item in parse_inline(text):
        if item.kind == "math":
            out.append(_latex_to_readable(item.text))
        elif item.kind in ("eqref", "ref"):
            out.append(f"({item.text})" if item.kind == "eqref" else item.text)
        else:
            out.append(item.text)
    return "".join(out)


def _paragraph_blocks(chunk: str) -> list[Block]:
    """Blocks of one blank-line separated chunk (a paragraph and/or list)."""
    blocks: list[Block] = []
    para_lines: list[str] = []
    current: Block | None = None

    def flush_para():
        if para_lines:
            text = " ".join(line.strip() for line in para_lines).strip()
            if text:
                blocks.append(Block("para", inlines=parse_inline(text)))
            para_lines.clear()

    item_lines: list[str] = []

    def flush_item():
        if current is not None and item_lines:
            current.items.append(parse_inline(" ".join(s.strip() for s in item_lines)))
            item_lines.clear()

    for line in chunk.split("\n"):
        bullet = _BULLET_RE.match(line)
        numbered = None if bullet else _NUMBERED_RE.match(line)
        if bullet or numbered:
            ordered = bool(numbered)
            flush_item()
            if current is None or current.ordered != ordered:
                flush_para()
                start = int(numbered.group(1)) if numbered else 1
                current = Block("list", ordered=ordered, start=start)
                blocks.append(current)
            item_lines.append(numbered.group(2) if numbered else bullet.group(1))
        elif current is not None and line[:1] in (" ", "\t") and line.strip():
            item_lines.append(line)  # indented continuation of a list item
        else:
            flush_item()
            current = None
            para_lines.append(line)
    flush_item()
    flush_para()
    return blocks


def parse_blocks(text, numbers: EquationNumbers | None = None) -> list[Block]:
    """Blocks of *text*.

    Display equations get the next number from *numbers* (unnumbered when it
    is ``None`` or disabled, e.g. in an abstract).
    """
    text = "" if text is None else str(text)
    blocks: list[Block] = []
    pos = 0
    after_equation = False
    for match in DISPLAY_EQ_PATTERN.finditer(text):
        before = text[pos : match.start()]
        blocks += _text_blocks(before, after_equation)
        latex = match.group(1) if match.group(1) is not None else match.group(2)
        latex, label = split_label((latex or "").strip())
        number = numbers.next() if numbers is not None and numbers.enabled else None
        blocks.append(Block("equation", latex=latex.strip(), number=number, label=label))
        pos = match.end()
        stale = _EQ_NUMBER_AFTER.match(text, pos)
        if stale:
            pos = stale.end()
        after_equation = True
    blocks += _text_blocks(text[pos:], after_equation)
    return blocks


def _text_blocks(text: str, after_equation: bool) -> list[Block]:
    blocks: list[Block] = []
    # Text that continues the sentence of a preceding equation ("where ...")
    # is a continuation paragraph unless separated by a blank line.
    continuing = after_equation and not re.match(r"[ \t]*\n[ \t]*\n", text)
    for i, chunk in enumerate(re.split(r"\n[ \t]*\n", text)):
        new = _paragraph_blocks(chunk)
        if i == 0 and continuing and new and new[0].kind == "para":
            new[0].continuation = True
        blocks += new
    return blocks


_FLOAT_CITE_RE = re.compile(
    r"\b(?P<kind>Figs?\.|Figures?|Tables?|Tabs?\.)\s*(?P<nums>\d+[a-z]?"
    r"(?:\s*(?:,|and|&|to|[-–—])\s*\d+[a-z]?)*)"
    r"|(?P<kkind>그림|표)\s*(?P<knums>\d+(?:\s*[,~∼-]\s*\d+)*)",
    re.IGNORECASE,
)


def cited_floats(text) -> list[tuple[str, int]]:
    """``("figure"|"table", n)`` citations in *text*, in order of appearance.

    Understands "Fig. 3", "Figs. 2 and 4", "Figures 2–4", "Table 1", "Tables
    1-3" and the Korean "그림 3"/"표 2".
    """
    found: list[tuple[str, int]] = []
    for m in _FLOAT_CITE_RE.finditer(str(text or "")):
        if m.group("kind"):
            kind = "table" if m.group("kind").lower().startswith("tab") else "figure"
            nums = m.group("nums")
        else:
            kind = "table" if m.group("kkind") == "표" else "figure"
            nums = m.group("knums")
        values = [int(n) for n in re.findall(r"\d+", nums)]
        if re.search(r"\d\s*(?:to|[-–—~∼])\s*\d", nums) and len(values) == 2:
            values = list(range(values[0], values[1] + 1)) if values[1] - values[0] < 50 else values
        for n in values:
            if (kind, n) not in found:
                found.append((kind, n))
    return found
