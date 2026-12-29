"""Generate journal-formatted LaTeX documents for PaperFactory.

The ``.tex`` file follows the journal guideline (document class, paper size,
spacing, line numbers, heading numbering, back-matter order).  A conference whose guideline
names its class (``formatting.latex``, see :mod:`utils.latex_classes`) is typeset in that
class.  "Fig. 3", "Table 3" and "Section 3.2" in the text become ``\\ref``s.  elsarticle and
ascelike documents take their list from the companion ``.bib`` file
(``\\nocite{*}``); the ``article`` class has no journal ``.bst``, so there the
references are typeset as written, in a ``thebibliography`` environment.  Body
citations that match the list become ``\\cite``/``\\citep`` when the printed text
stays the same.  The ``.bib`` is built
from the structured reference model (:mod:`utils.reference_model`): free-text
references are parsed by the same parser as the citation converter and become
``@article``, ``@book``, ``@incollection``, ``@inproceedings``, ``@techreport``,
``@phdthesis`` or ``@misc`` entries with stable ``firstauthorYEARword`` cite
keys; ``paper_content["reference_records"]`` (e.g. from
:func:`utils.bibtex_import.import_bib_records`) is used as is, keeping the
original cite keys.  A reference that cannot be parsed is kept verbatim
(``@misc`` with a ``note``), so no reference text is ever lost or garbled.
"""

from __future__ import annotations

import os
import re
import shutil
import unicodedata
import warnings
from math import ceil

from reportlab.pdfbase.pdfmetrics import stringWidth

from utils.blind_copy import ANONYMOUS_AUTHORS, review_figures
from utils.body_text import (
    EquationNumbers,
    Inline,
    cited_floats,
    parse_blocks,
    parse_inline,
    plain_text,
)
from utils.citation_check import author_date_matches, numeric_matches, own_references
from utils.citation_rewrite import _resolve, in_text_citation
from utils.equation_utils import DISPLAY_EQ_PATTERN, INLINE_EQ_PATTERN
from utils.figure_utils import figure_inches
from utils.guidelines import (
    UnknownJournalError,
    load_guideline,
    reference_style_family,
    resolve_journal_key,
)
from utils.latex_classes import front_matter_lines, preamble, style_missing, venue_class
from utils.manuscript_model import (
    author_block,
    caption_parts,
    corresponding_note,
    float_rules,
    front_matter,
    is_korean_paper,
    orcid_note,
    strip_caption_label,
)
from utils.math_render import TAG_RE
from utils.paper_io import DEFAULT_PAPERS_DIR
from utils.reference_model import Reference, cite_key, parse_reference, to_bibtex
from utils.reference_styles import reference_runs, style_for_journal
from utils.rich_text import escape_markup, parse_markup
from utils.word_generator import (
    _REFERENCE_LABEL_RE,
    _all_text,
    _as_items,
    _as_list,
    _as_sections,
    _as_text,
    _author_numbered,
    _bare_heading,
    _check_content,
    _check_figure_files,
    _contains_hangul,
    _describe_figure,
    _document_layout,
    _figure_entries,
    _heading_rules,
    _HeadingNumberer,
    _highlight_items,
    _is_unnumbered_heading,
    _journal_features,
    _labels,
    _line_spacing_value,
    _notation_entries,
    _output_stem,
    _parse_margin,
    _resolve_output_dir,
    _statements,
    _table_notes,
    _table_parts,
    _walk_sections,
    outline_numbers,
)


def _latex_stem(paper_content: dict, journal_key: str) -> str:
    """ASCII-only ``<title>_<journal>`` stem for the .tex/.bib pair.

    BibTeX cannot read a ``\\bibdata`` name containing non-ASCII characters (kotex
    turns Hangul into ``\\unihangulchar`` macros), so accents are folded to ASCII
    and other scripts are dropped; a short hash of the full title is then added
    so that, e.g., two Korean papers never share ``paper_<journal>.tex``.
    """
    return _output_stem(paper_content, journal_key, ascii_only=True)


_DOCUMENT_CLASSES = {
    "asce_jse": "ascelike",
    "aci_sj": "article",
    "jweia": "elsarticle",
    "jbe": "elsarticle",
    "eng_structures": "elsarticle",
    "eesd": "article",
    "thin_walled": "elsarticle",
    "cem_con_comp": "elsarticle",
    "comput_struct": "elsarticle",
    "autom_constr": "elsarticle",
    "struct_safety": "elsarticle",
    "const_build_mat": "elsarticle",
    "steel_comp_struct": "elsarticle",
    "ksce_jce": "elsarticle",
    "ksce_kr": "article",
    "jkci": "article",
    "jkssc": "article",
    "jeesk": "article",
    "jaik": "article",
    "jksmi": "article",
    "jcoseik": "article",
    "jkibc": "article",
    "jkosham": "article",
    "kjcem": "article",
    "jweik": "article",
    "ijhe": "article",
    "jktua": "article",
    "ijcsm": "article",
    "ijss": "article",
    "scs": "article",
    "sem": "article",
    "was": "article",
    "cac": "article",
    "eas": "article",
    "sss": "article",
    "buildings_mdpi": "article",
}

_LATEX_SPECIAL = {
    "&": r"\&",
    "%": r"\%",
    "#": r"\#",
    "_": r"\_",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "<": r"\textless{}",
    ">": r"\textgreater{}",
    "|": r"\textbar{}",
}

# fmt: off
_GREEK = {
    "α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "varepsilon",
    "ϵ": "epsilon", "ζ": "zeta", "η": "eta", "θ": "theta", "ϑ": "vartheta",
    "ι": "iota", "κ": "kappa", "λ": "lambda", "μ": "mu", "ν": "nu", "ξ": "xi",
    "π": "pi", "ρ": "rho", "ς": "varsigma", "σ": "sigma", "τ": "tau",
    "υ": "upsilon", "φ": "varphi", "ϕ": "phi", "χ": "chi", "ψ": "psi",
    "ω": "omega", "Γ": "Gamma", "Δ": "Delta", "Θ": "Theta", "Λ": "Lambda",
    "Ξ": "Xi", "Π": "Pi", "Σ": "Sigma", "Υ": "Upsilon", "Φ": "Phi", "Ψ": "Psi",
    "Ω": "Omega",
    "\u2206": "Delta",
    "\u2126": "Omega",
}
_MATH_SYMBOLS = {
    "≤": r"\leq", "≥": r"\geq", "≠": r"\neq", "≈": r"\approx", "≅": r"\cong",
    "≃": r"\simeq", "≡": r"\equiv", "∼": r"\sim", "∝": r"\propto", "∞": r"\infty",
    "∑": r"\sum", "∏": r"\prod", "∫": r"\int", "√": r"\surd", "∂": r"\partial",
    "∇": r"\nabla", "∈": r"\in", "∉": r"\notin", "⊂": r"\subset", "∩": r"\cap",
    "∪": r"\cup", "→": r"\rightarrow", "←": r"\leftarrow", "↔": r"\leftrightarrow",
    "⇒": r"\Rightarrow", "⇔": r"\Leftrightarrow", "↑": r"\uparrow", "↓": r"\downarrow",
    "∀": r"\forall", "∃": r"\exists", "⋅": r"\cdot", "∘": r"\circ", "−": "-",
    "∓": r"\mp", "≪": r"\ll", "≫": r"\gg", "∠": r"\angle", "⊥": r"\perp",
    "∥": r"\parallel", "′": r"^{\prime}", "″": r"^{\prime\prime}",
    "℃": r"^{\circ}\mathrm{C}",
    "ℝ": r"\mathbb{R}", "ℕ": r"\mathbb{N}", "ℤ": r"\mathbb{Z}", "ℚ": r"\mathbb{Q}",
    "ℂ": r"\mathbb{C}", "ℓ": r"\ell", "∅": r"\emptyset", "≲": r"\lesssim",
    "≳": r"\gtrsim", "∴": r"\therefore", "∵": r"\because", "⌈": r"\lceil",
    "⌉": r"\rceil", "⌊": r"\lfloor", "⌋": r"\rfloor", "⊆": r"\subseteq",
    "⊕": r"\oplus", "⊗": r"\otimes", "∧": r"\wedge", "∨": r"\vee", "∣": r"\mid",
    "∗": r"\ast", "≜": r"\triangleq", "∙": r"\bullet", "●": r"\bullet", "○": r"\circ",
    "■": r"\blacksquare", "□": r"\square", "▲": r"\blacktriangle", "△": r"\triangle",
    "▼": r"\blacktriangledown", "▽": r"\triangledown", "◆": r"\blacklozenge",
    "◇": r"\lozenge", "★": r"\bigstar",
    "⅓": r"\tfrac{1}{3}", "⅔": r"\tfrac{2}{3}", "⅛": r"\tfrac{1}{8}",
    "⅜": r"\tfrac{3}{8}", "⅝": r"\tfrac{5}{8}", "⅞": r"\tfrac{7}{8}",
}
_UNIT_SQUARES = {
    "㎜": "mm", "㎝": "cm", "㎞": "km", "㎟": "mm2", "㎠": "cm2", "㎡": "m2", "㎢": "km2",
    "㎣": "mm3", "㎤": "cm3", "㎥": "m3", "㎎": "mg", "㎏": "kg", "㎐": "Hz", "㎑": "kHz",
    "㎒": "MHz", "㎩": "Pa", "㎪": "kPa", "㎫": "MPa", "㎬": "GPa", "㎳": "ms",
}
_TEXT_SPACES = {
    "\u2002": " ", "\u2003": " ", "\u2009": r"\,", "\u200a": r"\,", "\u202f": r"\,",
    "\u200b": "", "\u2060": "",
}
_COMBINING_ACCENTS = {
    "\u0300": ("`", "grave"), "\u0301": ("'", "acute"), "\u0302": ("^", "hat"),
    "\u0303": ("~", "tilde"), "\u0304": ("=", "bar"), "\u0305": ("=", "bar"),
    "\u0306": ("u", "breve"), "\u0307": (".", "dot"), "\u0308": ('"', "ddot"),
    "\u030a": ("r", "mathring"), "\u030c": ("v", "check"), "\u0323": ("d", "underline"),
    "\u0331": ("b", "underline"), "\u0332": ("b", "underline"), "\u20d7": ("", "vec"),
}
# fmt: on
_UNICODE_LATEX = {ch: f"\\ensuremath{{\\{name}}}" for ch, name in _GREEK.items()}
_UNICODE_LATEX.update({ch: f"\\ensuremath{{{cmd}}}" for ch, cmd in _MATH_SYMBOLS.items()})
_UNICODE_LATEX.update({"‰": r"\textperthousand{}", "✓": r"\ensuremath{\checkmark}"})
for _digit, _sup in zip("0456789+-", "⁰⁴⁵⁶⁷⁸⁹⁺⁻", strict=True):
    _UNICODE_LATEX[_sup] = f"\\textsuperscript{{{_digit}}}"
_UNICODE_LATEX.update({"ⁿ": r"\textsuperscript{n}", "ⁱ": r"\textsuperscript{i}"})
for _digit, _sub in zip(
    "0123456789+-aehijklmnoprstuvx", "₀₁₂₃₄₅₆₇₈₉₊₋ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ", strict=True
):
    _UNICODE_LATEX[_sub] = f"\\textsubscript{{{_digit}}}"
for _square, _unit in _UNIT_SQUARES.items():
    _UNICODE_LATEX[_square] = re.sub(r"(\d)", r"\\textsuperscript{\1}", _unit)
_UNICODE_LATEX.update(_TEXT_SPACES)
_UNICODE_RE = re.compile("|".join(re.escape(ch) for ch in _UNICODE_LATEX))

_INPUTENC_RE = re.compile(
    "[\x00-\x7f\u00a0-\u017e\u0192\u01c4-\u01d4\u01e2\u01e3\u01e6-\u01eb\u01f0\u01f4\u01f5"
    "\u0218-\u021b\u0232\u0233\u0237\u02c7\u02d8\u02d9\u02db\u02dd\u1e9e\u1ef2\u1ef3\u200c"
    "\u2010-\u2016\u2018-\u201a\u201c-\u201e\u2020-\u2022\u2026\u2030\u2031\u2039-\u203b"
    "\u2044\u20a9\u20ab\u20ac\u2116\u2117\u2120\u2122\u2127\u212e\u25e6\u25ef\u27e8\u27e9"
    "\ufb00-\ufb06\ufeff]"
)
_KOTEX_RE = re.compile(
    "[\u1100-\u11ff\u2460-\u27bf\u2e80-\u9fff\uac00-\ud7ff\uf900-\ufaff\uff00-\uffef]"
)
_ACCENTED_RE = re.compile(rf"([^\W_])([{''.join(_COMBINING_ACCENTS)}]+)")


def _pdflatex_characters(text: str, math: bool = False) -> str:
    """Rewrite the characters pdfLaTeX's inputenc cannot set as LaTeX commands.

    Text is composed first (NFC); an accented letter that inputenc still lacks
    ("ễ", "x̄") is decomposed into accent commands, innermost accent first.
    """
    text = "".join(
        ch if _INPUTENC_RE.match(ch) or _contains_hangul(ch) else unicodedata.normalize("NFD", ch)
        for ch in unicodedata.normalize("NFC", text)
    )

    def accented(match) -> str:
        base, marks = match.groups()
        marks = sorted(marks, key=unicodedata.combining, reverse=True)
        in_text = not math and base.isascii() and all(_COMBINING_ACCENTS[m][0] for m in marks)
        for mark in marks:
            text_accent, math_accent = _COMBINING_ACCENTS[mark]
            base = f"\\{text_accent if in_text else math_accent}{{{base}}}"
        if in_text:
            return f"{{{base}}}"
        return base if math else f"\\ensuremath{{{base}}}"

    return _UNICODE_RE.sub(lambda m: _UNICODE_LATEX[m.group()], _ACCENTED_RE.sub(accented, text))


def _warn_unsupported_characters(source: str, kotex: bool) -> None:
    """One warning listing the characters pdfLaTeX will drop with an error."""
    missing = sorted(
        ch for ch in set(source) if not (_INPUTENC_RE.match(ch) or kotex and _KOTEX_RE.match(ch))
    )
    if missing:
        listed = ", ".join(f"{ch} (U+{ord(ch):04X})" for ch in missing)
        warnings.warn(
            f"pdfLaTeX cannot typeset these characters; replace them or compile with "
            f"XeLaTeX/LuaLaTeX: {listed}",
            UserWarning,
            stacklevel=3,
        )


def _escape_text_segment(part: str) -> str:
    escaped = part.replace("\\", "\x00BACKSLASH\x00")
    escaped = escaped.replace("{", r"\{").replace("}", r"\}")
    escaped = escaped.replace("$", r"\$")
    for char, replacement in _LATEX_SPECIAL.items():
        escaped = escaped.replace(char, replacement)
    escaped = escaped.replace("\x00BACKSLASH\x00", r"\textbackslash{}")
    return _pdflatex_characters(escaped)


def _math_source(latex: str) -> str:
    """Math source for pdfLaTeX: Unicode Greek/symbols become commands."""
    latex = re.sub(r"(?<!\\)%", r"\\%", (latex or "").strip())
    return _pdflatex_characters(latex, math=True)


def _escape_inline(text: str) -> str:
    """Escape text, keeping inline math (``$..$`` and ``\\(..\\)`` -> ``$..$``)."""
    result, pos = [], 0
    for match in INLINE_EQ_PATTERN.finditer(text):
        latex = match.group(1) if match.group(1) is not None else match.group(2)
        if not (latex or "").strip():
            continue
        result.append(_escape_segment_with_dollars(text[pos : match.start()]))
        result.append(f"${_math_source(latex)}$")
        pos = match.end()
    result.append(_escape_segment_with_dollars(text[pos:]))
    return "".join(result)


def _escape_segment_with_dollars(text: str) -> str:
    return r"\$".join(_escape_text_segment(part) for part in text.split("\\$"))


def _escape_latex(text) -> str:
    """Escape LaTeX special characters while preserving math.

    Inline math ``$..$`` (Pandoc rules: "$5 and $10" is not math) and
    ``\\(..\\)`` is emitted as ``$..$``; display math ``$$..$$`` and ``\\[..\\]``
    as ``\\[..\\]``; ``\\$`` is a literal dollar.  Greek letters and common math
    symbols outside math are mapped to ``\\ensuremath`` commands so that
    pdfLaTeX can typeset them.  ``None`` and non-strings are accepted.
    """
    text = _as_text(text)
    result, pos = [], 0
    for match in DISPLAY_EQ_PATTERN.finditer(text):
        latex = match.group(1) if match.group(1) is not None else match.group(2)
        result.append(_escape_inline(text[pos : match.start()]))
        result.append("\\[" + _math_source(latex) + "\\]")
        pos = match.end()
    result.append(_escape_inline(text[pos:]))
    return "".join(result)


def _latex_inline(text) -> str:
    """LaTeX for marked-up text: ``*italic*``, ``**bold**``, ``^{sup}``, ``_{sub}``,
    inline math and ``\\ref``/``\\eqref`` (see :mod:`utils.body_text`)."""
    return "".join(_latex_inline_items(parse_inline(_as_text(text))))


def _label_name(label: str) -> str:
    """A label usable in \\label/\\ref (no braces, backslashes, #, %, ~)."""
    return re.sub(r"[{}\\#%~\s]", "", label or "") or "eq"


def _inline_line(text) -> str:
    """:func:`_latex_inline` for single-line contexts (captions, cells, headings)."""
    return _latex_inline(" ".join(_as_text(text).split()))


_OUTER_ENVS = {
    "align": "aligned",
    "align*": "aligned",
    "gather": "gathered",
    "gather*": "gathered",
    "multline": "gathered",
    "multline*": "gathered",
    "eqnarray": "aligned",
    "eqnarray*": "aligned",
}
_ENV_NAME_RE = re.compile(r"\\(begin|end)\{(\w+\*?)\}")


def _equation_body(latex: str) -> str:
    latex = _ENV_NAME_RE.sub(
        lambda m: f"\\{m.group(1)}{{{_OUTER_ENVS.get(m.group(2), m.group(2))}}}", latex
    )
    if "eqnarray" in latex:  # pragma: no cover - rare
        latex = latex.replace("&=&", "&=")
    return _math_source(TAG_RE.sub("", latex))


def _latex_list(block) -> str:
    """Nested ``itemize``/``enumerate`` environments of a list block."""
    lines: list[str] = []
    envs: list[str] = []
    for item, mark in zip(block.items, block.marks, strict=True):
        env = "itemize" if mark.number is None else "enumerate"
        while len(envs) > mark.level + 1 or (len(envs) == mark.level + 1 and envs[-1] != env):
            lines.append(f"\\end{{{envs.pop()}}}")
        if len(envs) == mark.level:
            envs.append(env)
            lines.append(f"\\begin{{{env}}}")
            if mark.number not in (None, 1):
                counter = "enum" + "i" * envs.count("enumerate")
                counter = {"enumiiii": "enumiv"}.get(counter, counter)
                lines.append(f"\\setcounter{{{counter}}}{{{mark.number - 1}}}")
        lines.append(f"\\item {''.join(_latex_inline_items(item))}")
    lines += [f"\\end{{{env}}}" for env in reversed(envs)]
    return "\n".join(lines)


def _latex_blocks(text, numbers: EquationNumbers | None = None) -> str:
    """LaTeX for body text: paragraphs, itemize/enumerate, numbered equations."""
    out: list[str] = []
    for block in parse_blocks(_as_text(text, "\n\n"), numbers):
        if block.kind == "para":
            para = "".join(_latex_inline_items(block.inlines))
            if block.continuation and out:
                out[-1] += "\n" + para
            else:
                out.append(para)
        elif block.kind == "list":
            out.append(_latex_list(block))
        else:
            body = _equation_body(block.latex)
            if block.number is None:
                eq = f"\\[\n{body}\n\\]"
            else:
                label = _label_name(block.label or f"eq:{block.number}")
                eq = f"\\begin{{equation}}\n{body}\n\\label{{{label}}}\n\\end{{equation}}"
            if out and not out[-1].endswith(("\\end{itemize}", "\\end{enumerate}")):
                out[-1] += "\n" + eq
            else:
                out.append(eq)
    return "\n\n".join(out)


_URL_RE = re.compile(r"https?://[!#-\[\]_a-z|~]+")

_LONG_PATH_RE = re.compile(r"(?=[\w.~-]*/)[\w.~/-]{30,}", re.ASCII)


def _escape_with_paths(text: str) -> str:
    r"""Escaped text in which a long file path may break after a slash or underscore."""
    out, pos = [], 0
    for match in _LONG_PATH_RE.finditer(text):
        out.append(_escape_text_segment(text[pos : match.start()]))
        out.append(re.sub(r"(/|\\_)", r"\1\\allowbreak{}", _escape_text_segment(match.group())))
        pos = match.end()
    out.append(_escape_text_segment(text[pos:]))
    return "".join(out)


def _escape_with_urls(text: str) -> str:
    r"""Escaped text whose web addresses are breakable, clickable ``\url``s."""
    out, pos = [], 0
    for match in _URL_RE.finditer(text):
        url = match.group().rstrip(".,;:!?'")
        while url.endswith((")", "]")) and url.count(url[-1]) > url.count("(["[url[-1] == "]"]):
            url = url[:-1].rstrip(".,;:!?'")
        out.append(_escape_with_paths(text[pos : match.start()]))
        out.append("\\url{" + re.sub(r"([%#])", r"\\\1", url) + "}")
        pos = match.start() + len(url)
    out.append(_escape_with_paths(text[pos:]))
    return "".join(out)


def _latex_inline_items(inlines) -> list[str]:
    out = []
    for item in inlines:
        if item.kind == "math":
            chunk = f"${_math_source(item.text)}$"
        elif item.kind == "eqref":
            chunk = f"\\eqref{{{_label_name(item.text)}}}"
        elif item.kind == "ref":
            chunk = f"\\ref{{{_label_name(item.text)}}}"
        else:
            chunk = _escape_with_urls(item.text)
        style = item.style
        if "sup" in style:
            chunk = f"\\textsuperscript{{{chunk}}}"
        if "sub" in style:
            chunk = f"\\textsubscript{{{chunk}}}"
        if "i" in style:
            chunk = f"\\textit{{{chunk}}}"
        if "b" in style:
            chunk = f"\\textbf{{{chunk}}}"
        out.append(chunk)
    return out


def _escape_line(text) -> str:
    """Escape text for a single-line context (headings, captions, table cells).

    Blank lines would end the paragraph inside a macro argument or a tabular
    cell, which is a LaTeX error, so all whitespace runs collapse to one space.
    """
    return _escape_latex(" ".join(_as_text(text).split()))


def _get_document_class(journal_key: str) -> str:
    """Return the LaTeX document class for a journal (``"article"`` if unknown)."""
    try:
        key = resolve_journal_key(journal_key)
    except UnknownJournalError:
        return _DOCUMENT_CLASSES.get(journal_key, "article")
    if key in _DOCUMENT_CLASSES:
        return _DOCUMENT_CLASSES[key]
    publisher = _as_text(load_guideline(key).get("publisher")).lower()
    if "elsevier" in publisher:
        return "elsarticle"
    if "american society of civil engineers" in publisher:
        return "ascelike"
    return "article"


def _author_year(guideline: dict) -> bool:
    """True when the journal's reference style is author-date (Harvard, APA, ASCE)."""
    refs = guideline.get("references") or {}
    family = reference_style_family(refs.get("style")) or reference_style_family(refs.get("format"))
    return family == "author_date"


def _strip_caption_label(caption: str, kind: str = "figure") -> str:
    """Drop a manual "Fig. 1." / "Table 2." prefix; LaTeX numbers floats itself."""
    return strip_caption_label(caption, kind)


def _keyword_list(value) -> list[str]:
    if isinstance(value, (list, tuple)):
        return _as_items(value)
    text = _as_text(value)
    sep = ";" if ";" in text else ","
    return [kw.strip() for kw in text.split(sep) if kw.strip()]


_PDFLATEX_IMAGE_TYPES = (".png", ".jpg", ".jpeg", ".pdf", ".eps")


def _bundle_figures(fig_entries, output_dir: str, stem: str) -> list[str | None]:
    """Copy figure files next to the .tex (``<stem>_figures/``) with unique names.

    Returns the path to use in ``\\includegraphics`` (relative, "/"-separated)
    per figure, or None for a missing/unreadable file.  TIFF, BMP and GIF files
    are converted to PNG because pdfLaTeX cannot include them.
    """
    folder = f"{stem}_figures"
    rel_paths: list[str | None] = []
    for n, (path, _caption) in enumerate(fig_entries, 1):
        if not path or not os.path.isfile(path):
            rel_paths.append(None)
            continue
        base, ext = os.path.splitext(os.path.basename(path))
        safe = re.sub(r"[^A-Za-z0-9_-]", "_", base).strip("_") or "figure"
        os.makedirs(os.path.join(output_dir, folder), exist_ok=True)
        ext = ext.lower()
        target_ext = ext if ext in _PDFLATEX_IMAGE_TYPES else ".png"
        name = f"fig{n}_{safe}{target_ext}"
        target = os.path.join(output_dir, folder, name)
        try:
            if target_ext == ext:
                if os.path.abspath(path) != os.path.abspath(target):
                    shutil.copyfile(path, target)
            else:
                from PIL import Image as PILImage

                with PILImage.open(path) as img:
                    img.save(target, "PNG", dpi=img.info.get("dpi", (300, 300)))
        except Exception:
            rel_paths.append(None)
            continue
        rel_paths.append(f"{folder}/{name}")
    return rel_paths


def _latex_heading(command: str, text: str, position: tuple = ()) -> str:
    clean = _bare_heading(text, position)
    star = "*" if _is_unnumbered_heading(clean) else ""
    return f"\\{command}{star}{{{_inline_line(clean)}}}"


_SECTION_COMMANDS = ("section", "subsection", "subsubsection", "paragraph", "subparagraph")


_SECTION_NUMBER_FORMATS = {
    "ieee": [
        r"\renewcommand{\thesection}{\Roman{section}.}",
        r"\renewcommand{\thesubsection}{\Alph{subsection}.}",
        r"\renewcommand{\thesubsubsection}{\arabic{subsubsection})}",
        r"\renewcommand{\theparagraph}{\alph{paragraph})}",
    ],
    "roman_chapters": [
        r"\renewcommand{\thesection}{\Roman{section}.}",
        r"\renewcommand{\thesubsection}{\arabic{section}.\arabic{subsection}}",
        r"\renewcommand{\thesubsubsection}{(\arabic{subsubsection})}",
        r"\renewcommand{\theparagraph}{\arabic{paragraph})}",
    ],
}
_COLUMN_PADDING = 12.0
_CM_TO_TIMES_WIDTH = 1.08
_MAX_FLOAT_LINES = 25
_MAX_PART_LINES = 40
_MAX_FIGURE = 0.8
_CAPTION_POINTS = 56.0


def _text_width(text: str, size: float) -> float:
    return stringWidth(text, "Times-Roman", size) * _CM_TO_TIMES_WIDTH


def _table_layout(headers, rows, size: float, available: float) -> tuple[str, float, int]:
    """``(column spec, scale, printed lines)`` of a table.

    ``l c c`` when the table fits the text width, else wrapping ``p{}`` columns,
    each at least as wide as its longest word so that columns never overprint.
    A *scale* below 1 is the reduction the whole table then needs to fit.
    """
    cells = [[plain_text(c) for c in row] for row in ([headers] if headers else []) + list(rows)]
    columns = list(zip(*cells, strict=True))
    natural = [max(_text_width(c, size) for c in col) + _COLUMN_PADDING for col in columns]
    if sum(natural) <= available:
        return "l" + "c" * (len(columns) - 1), 1.0, len(cells)
    widths = [
        max((_text_width(w, size) for c in col for w in _URL_RE.sub("", c).split()), default=0)
        + _COLUMN_PADDING
        for col in columns
    ]
    spare = available - sum(widths)
    if spare > 0:
        demand = [n - w for n, w in zip(natural, widths, strict=True)]
        widths = [w + spare * d / sum(demand) for w, d in zip(widths, demand, strict=True)]
    text_widths = [w - _COLUMN_PADDING for w in widths]
    lines = sum(
        max(ceil(_text_width(c, size) / max(w, 1)) for c, w in zip(row, text_widths, strict=True))
        for row in cells
    )
    spec = "".join(
        f">{{\\raggedright\\arraybackslash}}p{{{w / available:.3f}\\linewidth}}"
        for w in text_widths
    )
    return spec, min(1.0, available / sum(widths)), lines


def _placed_layout(headers, rows, size: float, column: float, text_width: float | None):
    """``(spans both columns, column spec, scale, printed lines)`` of a table.

    A table spans both columns of a two-column page (*text_width* given) when it does not
    fit one column as it is.
    """
    if not headers and not rows:
        return False, "", 1.0, 0
    layout = _table_layout(headers, rows, size, column)
    if text_width and (layout[1] < 1 or "p{" in layout[0]):
        return True, *_table_layout(headers, rows, size, text_width)
    return False, *layout


def float_pages(venue, figures, tables) -> float:
    """Pages that the figure files and tables take in a *venue* class, captions included."""
    page = venue.text if venue.two_column else None
    total = 0.0
    for path in figures:
        size = figure_inches(path) or (None, None)
        wide, width = venue.figure_width(size[0])
        height = min(width * size[1] / size[0], _MAX_FIGURE * venue.height) if size[0] else 180
        total += (height + _CAPTION_POINTS) / venue.height / (2 if page and not wide else 1)
    for table in tables:
        _caption, headers, rows = _table_parts(table)
        size = venue.table_size
        wide, _spec, scale, lines = _placed_layout(headers, rows, size, venue.column, page)
        height = lines * 1.2 * size * scale + _CAPTION_POINTS
        total += height / venue.height / (2 if page and not wide else 1)
    return total


def _latex_table(
    tbl_info: dict,
    number: int,
    caption_below: bool = False,
    size: float = 10.0,
    available: float = 430.0,
    text_width: float | None = None,
) -> list[str]:
    """Table float; a table too long for one page becomes a ``longtable``.

    On a two-column page (*text_width* given) a table that does not fit one column spans
    both, and a long one is split, because ``longtable`` works in one column only.
    """
    caption, headers, rows = _table_parts(tbl_info)
    caption_tex = f"\\caption{{{_inline_line(_strip_caption_label(caption, 'table'))}}}"
    label = f"\\label{{tab:{number}}}"
    body = [" & ".join(_inline_line(c) for c in row) + r" \\" for row in rows]
    body = ["{}" + line if line.startswith("[") else line for line in body]
    notes = "".join(_inline_line(note) + r"\par " for note in _table_notes(tbl_info)).strip()
    head = [r"\toprule"]
    if headers:
        head += [" & ".join(_inline_line(h) for h in headers) + r" \\", r"\midrule"]
    wide, spec, scale, n_lines = _placed_layout(headers, rows, size, available, text_width)
    env = "table*" if wide else "table"
    if text_width and n_lines > _MAX_PART_LINES and len(rows) > 1:
        return _table_parts_over_pages(
            tbl_info,
            number,
            len(rows) * _MAX_PART_LINES // n_lines or 1,
            (caption_below, size, available, text_width),
        )
    if n_lines > _MAX_FLOAT_LINES and not text_width:
        return _latex_longtable(caption_tex + label, spec, scale, size, head, body, notes)
    where = "tp" if wide or n_lines > _MAX_FLOAT_LINES else "htbp"
    lines = [f"\\begin{{{env}}}[{where}]", r"\centering"]
    if not caption_below:
        lines += [caption_tex, label]
    if spec:
        shrink = scale < 1
        if shrink:
            lines.append(r"\resizebox{\linewidth}{!}{%")
        lines += [f"\\begin{{tabular}}{{{spec}}}", *head, *body, r"\bottomrule"]
        lines.append(r"\end{tabular}}" if shrink else r"\end{tabular}")
    if notes:
        lines.append(f"\\par\\smallskip{{\\footnotesize\\raggedright {notes}}}")
    if caption_below:
        lines += [caption_tex, label]
    lines += [f"\\end{{{env}}}", ""]
    return lines


def _table_parts_over_pages(tbl_info: dict, number: int, size: int, layout: tuple) -> list[str]:
    """Floats of *size* rows each, with one number and "(continued)" captions."""
    caption, headers, rows = _table_parts(tbl_info)
    lines = []
    for start in range(0, len(rows), size):
        part = {"caption": caption, "headers": headers, "rows": rows[start : start + size]}
        if start:
            bare = strip_caption_label(caption, "table").rstrip(". ")
            part["caption"] = f"{bare.removesuffix(' (continued)')} (continued)."
            lines.append(r"\addtocounter{table}{-1}")
        if start + size >= len(rows):
            part["notes"] = tbl_info.get("notes")
        block = _latex_table(part, number, *layout)
        lines += [line for line in block if not start or line != f"\\label{{tab:{number}}}"]
    return lines


_ASCELIKE_KEEP_FLOAT_ORDER = r"\documentclass[Journal,InsideFigs]{ascelike}"
_ASCELIKE_LONGTABLE_CAPTION = r"""\makeatletter
\long\def\LT@makecaption#1#2#3{\LT@mcol\LT@cols c{\hbox to\z@{\hss\parbox[t]\LTcapwidth{%
  \centering\sffamily\bfseries #2. #3\endgraf\vskip\baselineskip}\hss}}}
\makeatother"""


def _latex_longtable(caption, spec, scale, size, head, body, notes="") -> list[str]:
    """Single-spaced table that continues over pages, repeating its header.

    A longtable cannot go into ``\\resizebox``; a too wide one is set in Times, whose
    widths shrink in proportion (Computer Modern gets relatively wider below 8 pt).
    """
    lines = [r"\begingroup", r"\renewcommand{\baselinestretch}{1}\selectfont"]
    if scale < 1:
        spec = re.sub(r"p\{([\d.]+)", lambda m: f"p{{{float(m.group(1)) * scale:.4f}", spec)
        lines += [
            f"\\fontsize{{{size * scale:.1f}}}{{{size * scale * 1.2:.1f}}}"
            r"\fontfamily{ptm}\selectfont",
            f"\\setlength{{\\tabcolsep}}{{{_COLUMN_PADDING / 2 * scale:.2f}pt}}",
        ]
    return [
        *lines,
        r"\setlength{\LTcapwidth}{\linewidth}",
        f"\\begin{{longtable}}{{{spec}}}",
        caption + r" \\",
        *head,
        r"\endfirsthead",
        *head,
        r"\endhead",
        r"\bottomrule",
        r"\endfoot",
        *body,
        r"\end{longtable}",
        *([f"{{\\footnotesize\\noindent\\raggedright {notes}\\par}}"] if notes else []),
        r"\endgroup",
        "",
    ]


def _latex_figure(
    path, custom_caption: str, number: int, include: str | None = "", venue=None
) -> list[str]:
    """Figure float.  *include* is the bundled file path ("" = the file name of
    *path*, None = missing file: a framed placeholder keeps the document compilable).
    In a *venue* class the figure keeps its own width up to the column or page width."""
    caption = (
        _strip_caption_label(custom_caption, "figure") if custom_caption else _describe_figure(path)
    )
    env, where, width = "figure", "htbp", "0.9\\textwidth"
    if venue:
        size = figure_inches(path)
        wide, points = venue.figure_width(size and size[0])
        env, where = ("figure*", "tp") if wide else ("figure", "htbp")
        full = points == (venue.text if wide else venue.column)
        width = r"\linewidth" if full else f"{points:.0f}pt"
    lines = [f"\\begin{{{env}}}[{where}]", r"\centering"]
    if path:
        if include is None:
            name = _escape_line(os.path.basename(path))
            lines.append(
                f"\\fbox{{\\parbox{{0.6\\linewidth}}{{\\centering\\vspace{{2em}}"
                f"[Figure {number}: {name} not found]\\vspace{{2em}}}}}}"
            )
        else:
            lines.append(
                f"\\includegraphics[width={width},height={_MAX_FIGURE}\\textheight,keepaspectratio]"
                f"{{{include or os.path.basename(path)}}}"
            )
    lines += [f"\\caption{{{_inline_line(caption)}}}", f"\\label{{fig:{number}}}"]
    lines += [f"\\end{{{env}}}", ""]
    return lines


def _latex_notation(label: str, entries, two_column: bool = False) -> list[str]:
    if two_column:
        items = [f"\\item[{{{_inline_line(s)}}}] {_inline_line(d)}" for s, d in entries]
        head = f"\\section*{{{_escape_line(label)}}}"
        return [head, r"\begin{description}", *items, r"\end{description}", ""]
    lines = [
        f"\\section*{{{_escape_line(label)}}}",
        r"\begin{longtable}[l]{@{}lp{0.75\linewidth}@{}}",
    ]
    for symbol, definition in entries:
        lines.append(f"{_inline_line(symbol)} & {_inline_line(definition)} \\\\")
    lines += [r"\end{longtable}", r"\addtocounter{table}{-1}", ""]
    return lines


_CAPTION_SEPARATORS = {".": "period", ":": "colon", "": "space"}


def _caption_setup(fig_config: dict) -> list[str]:
    """``caption`` package settings reproducing the journal caption style."""
    fig_word, fig_sep = caption_parts(fig_config.get("figure_caption_style"), "figure")
    tab_word, tab_sep = caption_parts(fig_config.get("table_caption_style"), "table")
    lines = [r"\usepackage{caption}"]

    def separator(sep: str, name: str) -> str:
        core = sep.strip()
        if core in _CAPTION_SEPARATORS:
            return _CAPTION_SEPARATORS[core]
        lines.append(f"\\DeclareCaptionLabelSeparator{{{name}}}{{{_escape_line(core)}}}")
        return name

    fig_sep_name = separator(fig_sep, "pffig")
    tab_sep_name = separator(tab_sep, "pftab")
    lines.append(f"\\captionsetup[figure]{{labelsep={fig_sep_name}}}")
    lines.append(f"\\captionsetup[table]{{labelsep={tab_sep_name}}}")
    if "{roman}" in str(fig_config.get("table_caption_style")):
        lines.append(r"\renewcommand{\thetable}{\Roman{table}}")
    lines.append(
        f"\\AtBeginDocument{{\\renewcommand{{\\figurename}}{{{_escape_line(fig_word)}}}"
        f"\\renewcommand{{\\tablename}}{{{_escape_line(tab_word)}}}}}"
    )
    return lines


def _elsarticle_authors(block, korean: bool) -> list[str]:
    """``\\author[a]{..}``/``\\affiliation``/``\\cortext``/``\\ead`` lines (elsarticle)."""
    if not block.structured:
        lines = [f"\\author{{{_escape_line(block.plain)}}}"] if block.plain else []
        return lines + [
            f"\\affiliation{{organization={{{_escape_line(a)}}}}}" for a in block.affiliations
        ]
    lines = []
    for author in block.authors:
        labels = ",".join(f"aff{i}" for i in author.affiliations)
        option = f"[{labels}]" if labels else ""
        corr = "\\corref{cor1}" if author.corresponding else ""
        lines.append(f"\\author{option}{{{_escape_line(author.name)}{corr}}}")
        if author.email:
            lines.append(f"\\ead{{{_escape_line(author.email)}}}")
        if author.orcid:
            lines.append(f"% ORCID: {author.orcid}")
    if block.corresponding:
        lines.append(f"\\cortext[cor1]{{{'교신저자' if korean else 'Corresponding author.'}}}")
    for i, affiliation in enumerate(block.affiliations, 1):
        lines.append(f"\\affiliation[aff{i}]{{organization={{{_escape_line(affiliation)}}}}}")
    return lines


def _article_authors(block, korean: bool) -> str:
    """``\\author{...}`` laid out as in Word and PDF: names with superscript markers,
    then each affiliation once, in a box because ``\\author`` itself never wraps."""
    names = _escape_line(block.plain)
    others = ""
    if block.structured:
        names = ", ".join(
            _escape_line(a.name)
            + (f"\\textsuperscript{{{marks}}}" if (marks := block.author_markers(a, True)) else "")
            for a in block.authors
        )
        others = "; ".join(
            f"{a.email} ({a.name})" for a in block.authors if a.email and not a.corresponding
        )
    small = [
        (
            f"\\textsuperscript{{{block.marker(i, True)}}}"
            if block.show_affiliation_markers()
            else ""
        )
        + _escape_line(affiliation)
        for i, affiliation in enumerate(block.affiliations, 1)
    ]
    notes = [corresponding_note(block, korean), f"E-mail: {others}" if others else ""]
    small += [_escape_with_urls(note) for note in (*notes, orcid_note(block)) if note]
    lines = [names, *(f"{{\\small {line}}}" for line in small)]
    content = "\\\\\n".join(line for line in lines if line)
    return f"\\author{{\\parbox{{0.95\\textwidth}}{{\\centering {content}}}}}"


def _english_block(english: dict) -> list[str]:
    """English title/authors/abstract/keywords of a Korean manuscript."""
    lines = ["", r"\begin{center}"]
    title = _as_text(english.get("title")).strip()
    if title:
        lines.append(f"{{\\large\\bfseries {_inline_line(title)}\\par}}")
    names = author_block(english.get("authors")).names_text()
    if names:
        lines.append(f"\\vspace{{4pt}}{{{_escape_line(names)}\\par}}")
    lines.append(r"\end{center}")
    abstract = _as_text(english.get("abstract"), "\n\n").strip()
    if abstract:
        lines += [r"\noindent\textbf{Abstract}\par", _latex_blocks(abstract), ""]
    keywords = _keyword_list(english.get("keywords"))
    if keywords:
        kw_text = "; ".join(_inline_line(kw) for kw in keywords)
        lines.append(f"\\noindent\\textbf{{Keywords:}} {kw_text}")
    lines.append("")
    return lines


def _reference_label(ref: str) -> tuple[str, str]:
    """``("[3]", "Kim, S. ...")``: the number or alpha label an entry starts with."""
    match = _REFERENCE_LABEL_RE.match(ref)
    return (match.group().strip(), ref[match.end() :]) if match else ("", ref)


def _author_year_text(ref: Reference, spec, doc_class: str) -> tuple[str, str]:
    """``("Kim and Lee", "2020")`` as the document's ``\\citep`` prints the reference."""
    year = (ref.year + ref.year_suffix) if ref.year else "n.d."
    who = in_text_citation(ref, spec).removesuffix(year).rstrip(" ,")
    return (who.replace(" & ", " and ") if doc_class == "elsarticle" else who), year


def _short_title(paper_content: dict, title: str) -> str:
    """Running title: ``short_title``, or a title (up to its colon) short enough for one."""
    short = _as_text(paper_content.get("short_title")).strip()
    return short or next((t for t in (title, title.split(":")[0]) if len(t) <= 75), "")


def _ccs_lines(value) -> list[str]:
    """The block copied from the ACM CCS tool (dl.acm.org/ccs), kept verbatim."""
    text = _as_text(value, "\n")
    xml = re.findall(r"\\begin\{CCSXML\}.*?\\end\{CCSXML\}", text, re.DOTALL)
    return xml + re.findall(r"\\ccsdesc(?:\[\d+\])?\{[^{}]+\}", text)


def _thebibliography(references, bib, journal_key: str, guideline: dict) -> list[str]:
    """The reference list as written in the paper, i.e. in the journal's own format."""
    spec = style_for_journal(guideline)
    alpha = "{alpha}" in spec.label
    entries, labels = [], [""]
    for n, (text, (ref, key)) in enumerate(zip(references, bib, strict=True), 1):
        label, body = _reference_label(text)
        option = ""
        if alpha:
            labels.append(label.strip("[]"))
            option = f"[{{{_escape_line(labels[-1])}}}]" if label else ""
        elif _author_year(guideline):
            who, year = _author_year_text(ref, spec, "article")
            option = f"[{{{_escape_line(who)}({year})}}]"
            body = spec.label.format(n=n) + body
        inlines = [
            Inline(item.kind, item.text, item.style | frozenset(style))
            for chunk, style in reference_runs(body, journal_key)
            for item in parse_inline(escape_markup(chunk))
        ]
        entries.append(f"\\bibitem{option}{{{key}}} {''.join(_latex_inline_items(inlines))}")
    widest = _escape_line(max(labels, key=len)) or str(len(references))
    return [
        f"\\begin{{thebibliography}}{{{widest}}}",
        *entries,
        r"\end{thebibliography}",
        "",
    ]


_MARK_RE = re.compile("\ue000(\\d+)\ue001")


def _citation_edits(references, bib, guideline: dict, doc_class: str):
    """``text -> (start, end, command)`` of the citations that match the list.

    Only citations the ``\\cite`` command prints as
    written are replaced: ascending number groups inside the list, alpha labels, and
    parenthetical author-year groups in the exact form of the citation style.
    """
    spec = style_for_journal(guideline)
    keys = [key for _ref, key in bib]
    labels = [_reference_label(r)[0] for r in references]

    def alpha_edits(text):
        by_label = {label.strip("[]"): key for label, key in zip(labels, keys, strict=True)}
        for match in re.finditer(r"\[([^\[\]\n]{2,120})\]", text):
            cited = [by_label.get(part.strip()) for part in re.split("[,;]", match.group(1))]
            if all(cited):
                yield match.start(), match.end(), f"\\cite{{{','.join(cited)}}}"

    def number_edits(text):
        if any(label and int(re.sub(r"\D", "", label)) != n for n, label in enumerate(labels, 1)):
            return
        for start, end, groups, own_form in numeric_matches(text):
            if own_form or len(groups) > 1 or groups[0][1]:
                continue
            numbers = groups[0][0]
            if numbers == sorted(set(numbers)) and 1 <= numbers[0] <= numbers[-1] <= len(keys):
                cited = [keys[n - 1] for n in numbers]
                yield start, end, f"\\cite{{{','.join(cited)}}}"

    def printable(ref):
        """ascelike.bst keeps only the last four characters of a year ("2020a")."""
        labelled = doc_class == "article" or ref.year
        return ref.parsed and labelled and not (doc_class == "ascelike" and ref.year_suffix)

    def author_year_edits(text):
        sep = " " if doc_class == "ascelike" else ", "
        for match in author_date_matches(text, references):
            start, end, items = match["start"], match["end"], match["items"]
            resolved = [_resolve(item, references) for item in items]
            if match["kind"] != "paren" or not match["complete"] or None in resolved:
                continue
            indices = [i for group in resolved for i in group]
            if not all(printable(bib[i][0]) for i in indices):
                continue
            lead = items[0]["lead"]
            cited = [_author_year_text(bib[i][0], spec, doc_class) for i in indices]
            printed = "; ".join(who + sep + year for who, year in cited)
            printed = f"({lead} {printed})" if lead else f"({printed})"
            if len({who for who, _ in cited}) < len(cited) or printed != text[start:end]:
                continue
            group = ",".join(keys[i] for i in indices)
            if doc_class != "ascelike":
                note = f"[{_escape_line(lead)}][]" if lead else ""
                yield start, end, f"\\citep{note}{{{group}}}"
            elif lead:
                yield start, end, f"({_escape_line(lead)} \\citeNP{{{group}}})"
            else:
                yield start, end, f"\\cite{{{group}}}"

    if _author_year(guideline):
        return author_year_edits
    return alpha_edits if "{alpha}" in spec.label else number_edits


def _link_edits(references, counts: dict, sections, roman_sections: bool):
    """``text -> (start, end, command)`` of the figures, tables and sections of this paper.

    "Section II" may be a place in a tunnel where the venue numbers its sections 1, 2, 3.
    """
    names = {"figure": "fig", "table": "tab", "section": "sec"}

    def edits(text):
        for word_end, start, end, kind, number in own_references(
            text, counts, sections, references
        ):
            if kind == "section" and not (roman_sections or text[start].isdigit()):
                continue
            if text[word_end:start].isspace():
                yield word_end, end, f"~\\ref{{{names[kind]}:{number}}}"
            else:
                yield start, end, f"\\ref{{{names[kind]}:{number}}}"

    return edits


def _mark_commands(paper_content: dict, finders):
    """Replace what the *finders* find by marks; return ``(content, commands)``.

    ``commands[i]`` takes the place of mark *i* once the caller has escaped the text.
    """
    commands: list[str] = []

    def mark(value, label_end=0):
        if isinstance(value, str):
            out, pos = [], 0
            for start, end, command in sorted(e for find in finders for e in find(value)):
                if start >= max(pos, label_end):
                    out += [value[pos:start], f"\ue000{len(commands)}\ue001"]
                    commands.append(command)
                    pos = end
            return "".join([*out, value[pos:]])
        if isinstance(value, (list, tuple)):
            return [mark(v) for v in value]
        if isinstance(value, dict):
            return {
                k: v if k == "heading" else caption(v) if k == "caption" else mark(v)
                for k, v in value.items()
            }
        return value

    def caption(value):
        kinds = ("figure", "table")
        text = _as_text(value).strip()
        return mark(text, max(len(text) - len(strip_caption_label(text, k)) for k in kinds))

    fields = ("sections", "tables", "data_availability")
    marked = {k: mark(paper_content[k]) for k in fields if k in paper_content}
    if "figure_captions" in paper_content:
        marked["figure_captions"] = [caption(c) for c in _as_list(paper_content["figure_captions"])]
    return {**paper_content, **marked}, commands


def _article_size(guideline: dict) -> float:
    """The size of the article class nearest to the guideline's: 10, 11 or 12 pt."""
    size = (guideline.get("formatting") or {}).get("font_size")
    if not isinstance(size, (int, float)):
        size = 10 if guideline.get("venue_type") == "conference" else 12
    return float(min(max(int(size), 10), 12))


def _manuscript_preamble(
    guideline: dict,
    doc_class: str,
    references: bool,
    kotex: bool,
    depth: int,
    korean_labels: dict | None,
) -> tuple[list[str], float, float]:
    """``(lines, text size, text width)`` of an elsarticle, ascelike or article manuscript."""
    formatting = guideline.get("formatting") or {}
    rules = _heading_rules(guideline)
    lines = []
    text_size, text_width = 10.0, 468.0

    if doc_class == "elsarticle":
        options = "review,3p,authoryear" if _author_year(guideline) else "review,3p"
        lines.append(f"\\documentclass[{options}]{{elsarticle}}")
    elif doc_class == "ascelike":
        lines.append(r"\documentclass[Journal]{ascelike}")
        text_size = 12.0
    else:
        text_size = _article_size(guideline)
        letter = "letter" in _as_text(formatting.get("page_size")).lower()
        paper = "letterpaper" if letter else "a4paper"
        lines.append(f"\\documentclass[{text_size:.0f}pt,{paper}]{{article}}")

    lines.append(r"\usepackage[T1]{fontenc}")
    lines.append(r"\usepackage[utf8]{inputenc}")
    if kotex:
        lines.append(r"\usepackage{kotex}")
    lines.append(r"\usepackage{amsmath}")
    lines.append(r"\ifdefined\Bbbk\else\usepackage{amssymb}\fi")
    lines.append(r"\usepackage{graphicx}")
    lines.append(r"\usepackage{booktabs}")
    lines.append(r"\usepackage{array}")
    lines.append(r"\usepackage{longtable}")
    if doc_class == "ascelike":
        lines.append(_ASCELIKE_LONGTABLE_CAPTION)
    if doc_class == "article":
        margins = _as_text(formatting.get("margins", "1 inch"))
        margin = 1.0 if margins.lower() in ("standard", "") else _parse_margin(margins)
        lines.append(f"\\usepackage[margin={margin:.2f}in]{{geometry}}")
        text_width = ((8.5 if letter else 8.27) - 2 * margin) * 72.27
        spacing = _line_spacing_value(formatting.get("line_spacing", "double"))
        if spacing >= 2:
            lines += [r"\usepackage{setspace}", r"\doublespacing"]
        elif spacing > 1:
            lines += [r"\usepackage{setspace}", r"\onehalfspacing"]
    if doc_class != "ascelike":
        lines += _caption_setup(guideline.get("figures_tables") or {})
    if formatting.get("line_numbers"):
        lines.append(r"\usepackage{lineno}")
        lines.append(r"\linenumbers")
    lines.append(r"\usepackage{xurl}")
    lines.append(r"\usepackage{hyperref}")
    lines.append(r"\urlstyle{same}")

    lines += _SECTION_NUMBER_FORMATS.get(rules["numbering"], [])
    if not rules["numbered"]:
        lines.append(r"\setcounter{secnumdepth}{0}")
    elif depth > 3:
        lines.append(f"\\setcounter{{secnumdepth}}{{{min(depth, 5)}}}")
    if korean_labels:
        labels = korean_labels
        names = (
            f"\\def\\abstractname{{{labels['abstract']}}}\\def\\refname{{{labels['references']}}}"
        )
        lines.append(f"\\AtBeginDocument{{{names}}}")
        if doc_class == "elsarticle":
            lines.append(f"\\abstracttitle{{{labels['abstract']}}}")
            lines.append(f"\\keywordtitle{{{labels['keywords']}}}")
    label_format = style_for_journal(guideline).label
    if references and doc_class == "elsarticle":
        if _author_year(guideline):
            lines.append(r"\bibliographystyle{elsarticle-harv}")
        else:
            lines += [r"\biboptions{sort&compress}", r"\bibliographystyle{elsarticle-num}"]
    elif references and doc_class == "article" and "{alpha}" not in label_format:
        if _author_year(guideline):
            lines.append(r"\usepackage[round]{natbib}")
        else:
            lines.append(r"\usepackage[numbers,sort&compress]{natbib}")
            number = label_format.format(n="#1").strip().replace("[#1]", "[{#1}]")
            lines.append(f"\\renewcommand{{\\bibnumfmt}}[1]{{{number}}}")
    return lines, text_size, text_width


def generate_latex(
    paper_content: dict,
    journal_key: str,
    figures: list = None,
    output_dir: str = None,
) -> tuple:
    """Generate LaTeX .tex and .bib files.

    Parameters
    ----------
    paper_content:
        Dict with keys: title, authors, abstract, keywords, sections (with
        nested subsections of any depth), tables, references, figure_captions,
        highlights, practical_applications, notation, data_availability,
        acknowledgments, conflict_of_interest, credit_statement /
        author_contributions, funding, ai_declaration.  Every key is optional.
        ``authors`` may be a list of dicts (affiliations, email, ORCID,
        corresponding); Korean papers may add ``title_en``/``abstract_en``/
        ``keywords_en``.  Body text supports the markup of
        :mod:`utils.body_text`: display equations become numbered
        ``equation`` environments with ``\\label``s.
    journal_key:
        Key matching a journal (e.g. "asce_jse", "eng_structures"); aliases
        accepted by :func:`utils.guidelines.resolve_journal_key` work too.
    figures:
        Optional list of paths to figure image files.  They are copied into
        ``<stem>_figures/`` next to the .tex (TIFF/BMP/GIF converted to PNG),
        so the export folder compiles on its own (e.g. on Overleaf); a missing
        file becomes a framed placeholder.
    output_dir:
        Directory in which to save output files. Defaults to
        outputs/papers/ inside the project root.

    Returns
    -------
    tuple[str, str]
        (tex_path, bib_path) absolute paths to the generated files.  Both share
        the ``<title>_<journal>`` stem, so exports for different journals never
        overwrite each other's bibliography.

    Raises
    ------
    utils.guidelines.UnknownJournalError
        If *journal_key* does not match any guideline.
    """
    paper_content = _check_content(paper_content)
    guideline = load_guideline(journal_key)
    key = resolve_journal_key(journal_key)
    output_dir = _resolve_output_dir(output_dir, DEFAULT_PAPERS_DIR)
    stem = _latex_stem(paper_content, key)

    doc_class = _get_document_class(key)
    blind = paper_content.get("authors") == ANONYMOUS_AUTHORS
    venue = None if is_korean_paper(paper_content) else venue_class(guideline, blind)
    references = _as_items(paper_content.get("references"))
    bib = _bib_items(references, paper_content.get("reference_records"))
    fig_config = guideline.get("figures_tables") or {}
    features = _journal_features(guideline, key)
    rules = _heading_rules(guideline)
    layout = _document_layout(guideline)
    placement = float_rules(guideline)
    front = front_matter(paper_content)
    korean = front["korean"]
    labels = _labels(layout, korean)

    title = _as_text(front["title"]).strip() or "Untitled"
    authors = author_block(paper_content.get("authors"), paper_content.get("affiliations"))
    abstract = _as_text(front["abstract"], "\n\n").strip()
    keywords = _keyword_list(front["keywords"])
    highlights = _highlight_items(paper_content.get("highlights"))
    practical = _as_text(paper_content.get("practical_applications"), "\n\n").strip()
    sections = _as_sections(paper_content.get("sections"))
    deepest = venue.heading_levels if venue else len(_SECTION_COMMANDS)
    linked_levels = venue.numbered_levels if venue else deepest
    if not venue and (not rules["numbered"] or rules["numbering"] in _SECTION_NUMBER_FORMATS):
        linked_levels = 0
    section_ids = [
        number if number.count(".") < linked_levels else "" for number in outline_numbers(sections)
    ]
    cited = [cited_floats(plain_text(content)) for _level, _h, content in _walk_sections(sections)]
    figures = review_figures(paper_content, figures, output_dir)
    tables = [t for t in _as_list(paper_content.get("tables")) if isinstance(t, dict)]
    n_figures = len(_figure_entries(figures, paper_content.get("figure_captions")))
    counts = {"figure": n_figures, "table": len(tables)}
    roman_sections = rules["numbering"] == "ieee"
    finders = [_link_edits(references, counts, set(section_ids) - {""}, roman_sections)]
    if references:
        finders.append(_citation_edits(references, bib, guideline, doc_class))
    paper_content, commands = _mark_commands(paper_content, finders)
    sections = _as_sections(paper_content.get("sections"))
    notation = _notation_entries(paper_content.get("notation"))
    tables = [t for t in _as_list(paper_content.get("tables")) if isinstance(t, dict)]
    fig_entries = _figure_entries(figures, paper_content.get("figure_captions"))
    _check_figure_files(fig_entries, key)
    includes = _bundle_figures(fig_entries, output_dir, stem)
    statements = _statements(paper_content)
    depth = max((level for level, _h, _c in _walk_sections(sections)), default=1)

    kotex = _contains_hangul(_all_text(paper_content))
    if venue:
        lines = preamble(venue, _author_year(guideline), kotex)
        text_size, text_width = venue.table_size, venue.column
    else:
        lines, text_size, text_width = _manuscript_preamble(
            guideline, doc_class, bool(references), kotex, depth, labels if korean else None
        )
    lines.append("")
    lines.append(r"\begin{document}")
    lines.append("")
    cites = any(command.startswith(r"\cite{") for command in commands)
    if cites and doc_class == "elsarticle" and not _author_year(guideline):
        lines.append("% Keeps the numbers of the list; delete to number by first citation.")
        lines += [f"\\nocite{{{','.join(key for _ref, key in bib)}}}", ""]

    two_column = bool(venue and venue.two_column)
    show_highlights = features["highlights"] and highlights
    english = front["english"]
    if venue and venue.package and not os.path.isfile(f"{output_dir}/{venue.package}.sty"):
        warnings.warn(style_missing(venue), UserWarning, stacklevel=2)
    if venue and venue.name != "article":
        name = re.sub(r"\s*\([^()]*\)$", "", _as_text(guideline.get("journal_name")))
        parts = {
            "title": _inline_line(title),
            "short": _inline_line(_short_title(paper_content, title)),
            "authors": authors,
            "abstract": _latex_blocks(abstract),
            "keywords": [_inline_line(keyword) for keyword in keywords],
            "ccs": _ccs_lines(paper_content.get("ccs_concepts")),
            "venue": name,
            "venue_short": _as_text(guideline.get("abbreviation")),
        }
        front_lines, facts = front_matter_lines(venue, parts, _escape_line)
        lines += front_lines
        if facts:
            warnings.warn(
                f"fill in what only the authors know in {stem}.tex: {'; '.join(facts)}",
                UserWarning,
                stacklevel=2,
            )
    elif doc_class == "elsarticle":
        lines.append(r"\begin{frontmatter}")
        lines.append(f"\\title{{{_inline_line(title)}}}")
        lines += _elsarticle_authors(authors, korean)
        if abstract:
            lines += [r"\begin{abstract}", _latex_blocks(abstract), r"\end{abstract}"]
        if show_highlights:
            lines.append(r"\begin{highlights}")
            lines += [f"\\item {_inline_line(h)}" for h in highlights]
            lines.append(r"\end{highlights}")
        if keywords:
            lines.append(r"\begin{keyword}")
            lines.append(" \\sep ".join(_inline_line(kw) for kw in keywords))
            lines.append(r"\end{keyword}")
        lines.append(r"\end{frontmatter}")
        if english:
            lines += _english_block(english)
    else:
        lines.append(f"\\title{{{_inline_line(title)}}}")
        lines.append(_article_authors(authors, korean))
        lines.append(r"\maketitle")
        if abstract:
            lines += [r"\begin{abstract}", _latex_blocks(abstract), r"\end{abstract}"]
        if keywords and not venue:
            kw_text = "; ".join(_inline_line(kw) for kw in keywords)
            label = _escape_line(labels["keywords"])
            lines.append(f"\\noindent\\textbf{{{label}:}} {kw_text}")
        if english:
            lines += _english_block(english)
        if show_highlights:
            lines += ["", f"\\section*{{{_escape_line(labels['highlights'])}}}", r"\begin{itemize}"]
            lines += [f"\\item {_inline_line(h)}" for h in highlights]
            lines.append(r"\end{itemize}")
    lines.append("")

    if features["practical_applications"] and practical:
        lines += [
            f"\\section*{{{_escape_line(labels['practical_applications'])}}}",
            _latex_blocks(practical),
            "",
        ]
    if layout["front_notation"] and notation:
        lines += _latex_notation(labels["notation"], notation, two_column)

    placed: set = set()
    table_caption_below = _as_text(fig_config.get("caption_position_table")).lower() == "below"

    def float_lines(kind, n):
        counter = [f"\\setcounter{{{kind}}}{{{n - 1}}}"] if placement["near_citation"] else []
        if kind == "table":
            page = venue.text if two_column else None
            layout = (table_caption_below, text_size, text_width, page)
            return counter + _latex_table(tables[n - 1], n, *layout)
        path, caption = fig_entries[n - 1]
        return counter + _latex_figure(path, caption, n, includes[n - 1], venue)

    author_numbered = _author_numbered(sections)
    outline = _HeadingNumberer(True)
    numbers = EquationNumbers()
    for _level, _heading, content in _walk_sections(sections):
        numbers.scan(content)
    for i, (level, heading, content) in enumerate(_walk_sections(sections)):
        if heading:
            command = _SECTION_COMMANDS[min(level, deepest) - 1]
            outline.label(level, heading)
            position = outline.position(level) if author_numbered else ()
            lines.append(_latex_heading(command, heading, position))
            if section_ids[i]:
                lines[-1] += f"\\label{{sec:{section_ids[i]}}}"
        if content.strip():
            lines.append(_latex_blocks(content, numbers))
            if placement["near_citation"]:
                for kind, n in cited[i]:
                    if (kind, n) not in placed and 1 <= n <= counts[kind]:
                        placed.add((kind, n))
                        lines += [""] + float_lines(kind, n)
        lines.append("")

    separate = layout["floats_at_end"] and placement["separate_pages"]
    for block in layout["order"]:
        if block in ("tables", "figures"):
            kind = block[:-1]
            count = len(tables) if kind == "table" else len(fig_entries)
            for n in range(1, count + 1):
                if (kind, n) in placed:
                    continue
                lines += float_lines(kind, n)
                if separate:
                    lines += [r"\clearpage", ""]
        elif block == "notation" and notation and not layout["front_notation"]:
            lines += _latex_notation(labels["notation"], notation, two_column)
        elif statements.get(block):
            text = _latex_blocks(statements[block])
            if venue and venue.name == "acmart" and block == "acknowledgments":
                lines += [r"\begin{acks}", text, r"\end{acks}", ""]
                continue
            command = "subsubsection" if venue and venue.name == "llncs" else "section"
            lines += [f"\\{command}*{{{_escape_line(labels[block])}}}", text, ""]
        elif block == "references":
            lines.append(r"\label{pf:body-end}")
            if references and doc_class == "article":
                lines += _thebibliography(references, bib, key, guideline)
            elif references:
                lines += [r"\nocite{*}", f"\\bibliography{{{stem}}}", ""]

    lines.append(r"\end{document}")

    if doc_class == "ascelike" and r"\endhead" in lines:
        lines[0] = _ASCELIKE_KEEP_FLOAT_ORDER

    source = _MARK_RE.sub(lambda m: commands[int(m.group(1))], "\n".join(lines) + "\n")
    entries = [to_bibtex(ref, bib_key, escape=_bib_escape) for ref, bib_key in bib]
    printed = source if doc_class == "article" else source + "".join(entries)
    _warn_unsupported_characters(printed, kotex)

    tex_path = os.path.join(output_dir, f"{stem}.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(source)

    bib_path = os.path.join(output_dir, f"{stem}.bib")
    with open(bib_path, "w", encoding="utf-8") as f:
        f.write("\n".join(entries))

    return tex_path, bib_path


def _bib_escape(text: str) -> str:
    """Escape for a BibTeX field value.

    BibTeX counts every ``{``/``}`` (it does not understand ``\\{``), so literal
    braces become ``\\textbraceleft{}``/``\\textbraceright{}`` to keep the value
    balanced; one stray brace would otherwise break the whole .bib file.
    ``*italic*``/``**bold**`` markup becomes ``\\textit``/``\\textbf``.
    """
    out = []
    for chunk, style in parse_markup(_as_text(text)):
        escaped = _escape_line(chunk)
        escaped = escaped.replace(r"\{", r"\textbraceleft{}").replace(r"\}", r"\textbraceright{}")
        if "i" in style:
            escaped = f"\\textit{{{escaped}}}"
        if "b" in style:
            escaped = f"\\textbf{{{escaped}}}"
        out.append(escaped)
    return "".join(out)


def _parse_reference(ref_text: str) -> dict:
    """BibTeX fields of a free-text reference (via :func:`parse_reference`).

    Kept for backward compatibility; ``author``/``title``/``journal`` are only
    returned when the reference was parsed.
    """
    ref = parse_reference(_as_text(ref_text))
    fields: dict = {}
    if ref.doi:
        fields["doi"] = ref.doi
    if ref.year:
        fields["year"] = ref.year + ref.year_suffix
    if not ref.parsed:
        return fields
    names = [
        a.literal or (f"{a.family}, {a.initials(space=True)}" if a.given else a.family)
        for a in ref.authors
    ]
    if ref.et_al:
        names.append("others")
    if names:
        fields["author"] = " and ".join(names)
    fields["title"] = ref.title
    if ref.type == "article" and ref.container:
        fields["journal"] = ref.container
    for key, value in (
        ("volume", ref.volume),
        ("number", ref.issue),
        ("pages", ref.pages or ref.article_number),
    ):
        if value:
            fields[key] = value
    return {k: v for k, v in fields.items() if v}


def _bib_items(references, records=None) -> list[tuple[Reference, str]]:
    """``(reference, cite key)`` per list entry, with unique, stable cite keys.

    *records* (``paper_content["reference_records"]``: :class:`Reference`
    objects or their dicts) are used instead of parsing when there is one per
    reference; their own cite keys are kept.
    """
    refs = [r for r in _as_items(references) if _as_text(r).strip()]
    items = []
    if isinstance(records, (list, tuple)) and len(records) == len(refs) and records:
        for rec in records:
            if isinstance(rec, Reference):
                items.append(rec)
            elif isinstance(rec, dict):
                items.append(Reference.from_dict(rec))
            else:
                items = []
                break
    if not items:
        items = [parse_reference(_as_text(r)) for r in refs]
    used: set[str] = set()
    out = []
    for ref in items:
        base = re.sub(r"[^A-Za-z0-9_:\-]", "", cite_key(ref)) or "ref"
        key, n = base, 0
        while key in used:
            key = base + "abcdefghijklmnopqrstuvwxyz"[n % 26] + ("" if n < 26 else str(n // 26))
            n += 1
        used.add(key)
        out.append((ref, key))
    return out


def bib_entries(references, records=None) -> list[str]:
    """BibTeX entries for a reference list (see :func:`_bib_items`)."""
    return [to_bibtex(ref, key, escape=_bib_escape) for ref, key in _bib_items(references, records)]
