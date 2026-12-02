"""Light inline markup for reference strings: ``*italic*`` and ``**bold**``.

Journal reference styles italicise journal names, book titles or volume
numbers (APA, MDPI, ASCE, Wiley).  Reference strings stay plain strings in
``paper_content["references"]``; when a renderer is asked for markup it wraps
those parts in Markdown-style asterisks, and the Word, PDF and LaTeX
generators turn the markup into real italic/bold runs -- so raw asterisks
never reach a manuscript.  ``\\*`` is a literal asterisk.

>>> parse_markup("Smith (2020). Title. *Eng. Struct.*, *12*, 1-2.")[1]
('Eng. Struct.', 'i')
>>> strip_markup("*Buildings* **2024**, *14*, 1604.")
'Buildings 2024, 14, 1604.'
"""

from __future__ import annotations

import re

__all__ = ["Run", "escape_markup", "has_markup", "parse_markup", "runs_to_markup", "strip_markup"]

#: A run of text and its style: "" (plain), "i" (italic), "b" (bold) or "bi".
Run = tuple[str, str]

_TOKEN_RE = re.compile(
    r"\\\*"  # escaped asterisk
    r"|\*\*(?=\S)(?P<bold>.+?)(?<=\S)\*\*(?!\*)"
    r"|(?<![\w*])\*(?=[^\s*])(?P<ital>.+?)(?<=[^\s\\*])\*(?![\w*])",
    re.DOTALL,
)


def has_markup(text: str) -> bool:
    """True when *text* contains italic/bold markup."""
    return any(m.group("bold") or m.group("ital") for m in _TOKEN_RE.finditer(str(text or "")))


def parse_markup(text: str, base: str = "") -> list[Run]:
    """Split *text* into ``(text, style)`` runs (adjacent runs of one style merged)."""
    text = "" if text is None else str(text)
    runs: list[Run] = []

    def add(chunk: str, style: str) -> None:
        if not chunk:
            return
        if runs and runs[-1][1] == style:
            runs[-1] = (runs[-1][0] + chunk, style)
        else:
            runs.append((chunk, style))

    pos = 0
    for m in _TOKEN_RE.finditer(text):
        add(text[pos : m.start()], base)
        if m.group() == "\\*":
            add("*", base)
        elif m.group("bold") is not None:
            style = "".join(sorted(set(base + "b")))
            for chunk, st in parse_markup(m.group("bold"), style):
                add(chunk, st)
        else:
            style = "".join(sorted(set(base + "i")))
            for chunk, st in parse_markup(m.group("ital"), style):
                add(chunk, st)
        pos = m.end()
    add(text[pos:], base)
    return runs


def strip_markup(text: str) -> str:
    """Plain text of a marked-up string (asterisk markup removed)."""
    return "".join(chunk for chunk, _ in parse_markup(text))


def escape_markup(text: str) -> str:
    """Escape literal asterisks so that they survive :func:`parse_markup`."""
    return str(text or "").replace("*", "\\*")


def runs_to_markup(runs) -> str:
    """Join ``(text, style)`` runs back into a marked-up string."""
    out = []
    for chunk, style in runs:
        if not chunk:
            continue
        chunk = escape_markup(chunk)
        lead = len(chunk) - len(chunk.lstrip())
        trail = len(chunk) - len(chunk.rstrip())
        core = chunk.strip()
        if not core or not style:
            out.append(chunk)
            continue
        if "i" in style:
            core = f"*{core}*"
        if "b" in style:
            core = f"**{core}**"
        out.append(chunk[:lead] + core + (chunk[len(chunk) - trail :] if trail else ""))
    return "".join(out)
