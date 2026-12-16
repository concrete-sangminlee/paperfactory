"""Generate journal-formatted LaTeX documents for PaperFactory.

The ``.tex`` file follows the journal guideline (document class, paper size,
spacing, line numbers, heading numbering, back-matter order) and cites every
entry of the companion ``.bib`` file via ``\\nocite{*}``.  The ``.bib`` is built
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

from reportlab.pdfbase.pdfmetrics import stringWidth

from utils.body_text import EquationNumbers, cited_floats, parse_blocks, parse_inline, plain_text
from utils.equation_utils import DISPLAY_EQ_PATTERN, INLINE_EQ_PATTERN
from utils.guidelines import (
    UnknownJournalError,
    load_guideline,
    reference_style_family,
    resolve_journal_key,
)
from utils.manuscript_model import (
    author_block,
    caption_parts,
    float_rules,
    front_matter,
    strip_caption_label,
)
from utils.reference_model import Reference, cite_key, parse_reference, to_bibtex
from utils.rich_text import parse_markup
from utils.word_generator import (
    _all_text,
    _as_items,
    _as_list,
    _as_sections,
    _as_text,
    _check_content,
    _check_figure_files,
    _contains_hangul,
    _describe_figure,
    _document_layout,
    _figure_entries,
    _heading_rules,
    _highlight_items,
    _is_unnumbered_heading,
    _journal_features,
    _labels,
    _line_spacing_value,
    _notation_entries,
    _output_stem,
    _parse_margin,
    _resolve_output_dir,
    _safe_stem,
    _statements,
    _strip_heading_number,
    _table_parts,
    _walk_sections,
)


def _latex_stem(paper_content: dict, journal_key: str) -> str:
    """ASCII-only ``<title>_<journal>`` stem for the .tex/.bib pair.

    BibTeX cannot read a ``\\bibdata`` name containing non-ASCII characters (kotex
    turns Hangul into ``\\unihangulchar`` macros), so accents are folded to ASCII
    and other scripts are dropped; a short hash of the full title is then added
    so that, e.g., two Korean papers never share ``paper_<journal>.tex``.
    """
    return _output_stem(paper_content, journal_key, ascii_only=True)


DEFAULT_PAPERS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "papers"
)

#: Document class per journal.  Journals not listed here (e.g. custom guidelines
#: from ``PAPERFACTORY_GUIDELINES_DIR``) are mapped from their publisher.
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
    "ksce_jce": "elsarticle",  # Elsevier from 2025
    "ksce_kr": "article",  # Korean text via kotex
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
    "ijcsm": "article",  # Springer Nature
    "ijss": "article",
    "scs": "article",  # Techno-Press
    "sem": "article",
    "buildings_mdpi": "article",
}

_LATEX_SPECIAL = {
    "&": r"\&",
    "%": r"\%",
    "#": r"\#",
    "_": r"\_",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    # OT1/T1 text fonts render these ASCII characters as other glyphs (e.g. "<" as "¡").
    "<": r"\textless{}",
    ">": r"\textgreater{}",
    "|": r"\textbar{}",
}

# Characters that pdfLaTeX's utf8 input encoding does not know (Greek letters and
# math symbols are common in engineering text: "σ ≤ 0.5 μm").  Latin-1 characters
# such as ° ± × ² µ are supported natively and need no mapping.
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
    "\u2206": "Delta",  # INCREMENT
    "\u2126": "Omega",  # OHM SIGN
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
}
# fmt: on
_UNICODE_LATEX = {ch: f"\\ensuremath{{\\{name}}}" for ch, name in _GREEK.items()}
_UNICODE_LATEX.update({ch: f"\\ensuremath{{{cmd}}}" for ch, cmd in _MATH_SYMBOLS.items()})
_UNICODE_LATEX.update({"‰": r"\textperthousand{}", "✓": r"\ensuremath{\checkmark}"})
for _digit, _sup in zip("0456789+-", "⁰⁴⁵⁶⁷⁸⁹⁺⁻", strict=True):
    _UNICODE_LATEX[_sup] = f"\\textsuperscript{{{_digit}}}"
for _digit, _sub in zip("0123456789", "₀₁₂₃₄₅₆₇₈₉", strict=True):
    _UNICODE_LATEX[_sub] = f"\\textsubscript{{{_digit}}}"
_UNICODE_RE = re.compile("|".join(re.escape(ch) for ch in _UNICODE_LATEX))


def _escape_text_segment(part: str) -> str:
    escaped = part.replace("\\", "\x00BACKSLASH\x00")
    escaped = escaped.replace("{", r"\{").replace("}", r"\}")
    escaped = escaped.replace("$", r"\$")
    for char, replacement in _LATEX_SPECIAL.items():
        escaped = escaped.replace(char, replacement)
    escaped = escaped.replace("\x00BACKSLASH\x00", r"\textbackslash{}")
    return _UNICODE_RE.sub(lambda m: _UNICODE_LATEX[m.group()], escaped)


def _math_source(latex: str) -> str:
    """Math source for pdfLaTeX: Unicode Greek/symbols become commands."""
    return _UNICODE_RE.sub(lambda m: _UNICODE_LATEX[m.group()], (latex or "").strip())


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
    # An escaped dollar ("\$5") is a literal dollar sign, not a backslash + "$".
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


#: Top-level multi-line environments that cannot sit inside ``equation``.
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
    return _math_source(latex)


def _latex_blocks(text, numbers: EquationNumbers | None = None) -> str:
    """LaTeX for body text: paragraphs, itemize/enumerate, numbered equations."""
    out: list[str] = []
    for block in parse_blocks(_as_text(text, "\n\n"), numbers):
        if block.kind == "para":
            para = "".join(_latex_inline_items(block.inlines))
            if block.continuation and out:
                out[-1] += "\n" + para  # no blank line: the sentence continues
            else:
                out.append(para)
        elif block.kind == "list":
            env = "enumerate" if block.ordered else "itemize"
            lines = [f"\\begin{{{env}}}"]
            if block.ordered and block.start != 1:
                lines.append(f"\\setcounter{{enumi}}{{{block.start - 1}}}")
            lines += [f"\\item {''.join(_latex_inline_items(item))}" for item in block.items]
            lines.append(f"\\end{{{env}}}")
            out.append("\n".join(lines))
        else:
            body = _equation_body(block.latex)
            if block.number is None:
                eq = f"\\[\n{body}\n\\]"
            else:
                label = _label_name(block.label or f"eq:{block.number}")
                eq = f"\\begin{{equation}}\n{body}\n\\label{{{label}}}\n\\end{{equation}}"
            if out and not out[-1].endswith(("\\end{itemize}", "\\end{enumerate}")):
                out[-1] += "\n" + eq  # display math belongs to its paragraph
            else:
                out.append(eq)
    return "\n\n".join(out)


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
            chunk = _escape_text_segment(item.text)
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
    # A journal that accepts both families (ACI) keeps the numbered default.
    return family == "author_date"


def _bibliography_style(doc_class: str, guideline: dict) -> str:
    numbered = not _author_year(guideline)
    if doc_class == "elsarticle":
        return "elsarticle-num" if numbered else "elsarticle-harv"
    if doc_class == "ascelike":
        return "ascelike"
    # unsrtnat keeps citation order (plain would re-sort numbered lists alphabetically)
    # and, unlike unsrt, prints the doi/url fields; plainnat is its author-year twin.
    return "unsrtnat" if numbered else "plainnat"


def _strip_caption_label(caption: str, kind: str = "figure") -> str:
    """Drop a manual "Fig. 1." / "Table 2." prefix; LaTeX numbers floats itself."""
    return strip_caption_label(caption, kind)


def _keyword_list(value) -> list[str]:
    if isinstance(value, (list, tuple)):
        return _as_items(value)
    text = _as_text(value)
    sep = ";" if ";" in text else ","
    return [kw.strip() for kw in text.split(sep) if kw.strip()]


def _graphics_dirs(paths, output_dir: str) -> list[str]:
    """``\\graphicspath`` entries (relative to *output_dir*) for the figure files."""
    dirs = []
    for path in paths:
        if not path:
            continue
        directory = os.path.dirname(os.path.abspath(path))
        if directory == output_dir:
            continue
        try:
            rel = os.path.relpath(directory, output_dir)
        except ValueError:  # different drive on Windows
            rel = directory
        rel = rel.replace(os.sep, "/").rstrip("/") + "/"
        if rel not in dirs:
            dirs.append(rel)
    return dirs


#: File types pdfLaTeX includes directly; others are converted to PNG on export.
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


def _latex_heading(command: str, text: str) -> str:
    clean = _strip_heading_number(text).strip()
    star = "*" if _is_unnumbered_heading(clean) else ""
    return f"\\{command}{star}{{{_inline_line(clean)}}}"


_SECTION_COMMANDS = ("section", "subsection", "subsubsection", "paragraph", "subparagraph")


def _estimated_width(cells, size: float = 10.0) -> float:
    return max((stringWidth(plain_text(c), "Times-Roman", size) for c in cells), default=0) + 12


def _table_column_spec(headers, rows, available: float = 430.0) -> str:
    """``l c c`` when the table fits the text width, else wrapping ``p{}`` columns."""
    n_cols = len(headers) if headers else (len(rows[0]) if rows else 0)
    columns = [
        [*(headers[j : j + 1] if headers else []), *(r[j] for r in rows)] for j in range(n_cols)
    ]
    natural = [_estimated_width(col) for col in columns]
    if sum(natural) <= available:
        return "l" + "c" * (n_cols - 1)
    total = sum(natural)
    usable = max(0.5, 1 - 0.035 * n_cols)  # leave room for \tabcolsep
    minimum = usable / (2 * n_cols)
    fractions = [max(minimum, usable * w / total) for w in natural]
    scale = usable / sum(fractions)
    return "".join(
        f">{{\\raggedright\\arraybackslash}}p{{{f * scale:.3f}\\linewidth}}" for f in fractions
    )


def _latex_table(tbl_info: dict, number: int, caption_below: bool = False) -> list[str]:
    caption, headers, rows = _table_parts(tbl_info)
    caption_lines = [
        f"\\caption{{{_inline_line(_strip_caption_label(caption, 'table'))}}}",
        f"\\label{{tab:{number}}}",
    ]
    lines = [r"\begin{table}[htbp]", r"\centering"]
    if not caption_below:
        lines += caption_lines
    n_cols = len(headers) if headers else (len(rows[0]) if rows else 0)
    if n_cols:
        lines.append(f"\\begin{{tabular}}{{{_table_column_spec(headers, rows)}}}")
        lines.append(r"\toprule")
        if headers:
            lines.append(" & ".join(_inline_line(h) for h in headers) + r" \\")
            lines.append(r"\midrule")
        for row in rows:
            lines.append(" & ".join(_inline_line(c) for c in row) + r" \\")
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
    if caption_below:
        lines += caption_lines
    lines += [r"\end{table}", ""]
    return lines


def _latex_figure(path, custom_caption: str, number: int, include: str | None = "") -> list[str]:
    """Figure float.  *include* is the bundled file path ("" = the file name of
    *path*, None = missing file: a framed placeholder keeps the document compilable)."""
    caption = (
        _strip_caption_label(custom_caption, "figure") if custom_caption else _describe_figure(path)
    )
    lines = [r"\begin{figure}[htbp]", r"\centering"]
    if path:
        if include is None:
            name = _escape_line(os.path.basename(path))
            lines.append(
                f"\\fbox{{\\parbox{{0.6\\textwidth}}{{\\centering\\vspace{{2em}}"
                f"[Figure {number}: {name} not found]\\vspace{{2em}}}}}}"
            )
        else:
            lines.append(
                "\\includegraphics[width=0.9\\textwidth,height=0.8\\textheight,keepaspectratio]"
                f"{{{include or os.path.basename(path)}}}"
            )
    lines += [f"\\caption{{{_inline_line(caption)}}}", f"\\label{{fig:{number}}}"]
    lines += [r"\end{figure}", ""]
    return lines


def _latex_notation(label: str, entries) -> list[str]:
    lines = [f"\\section*{{{_escape_line(label)}}}", r"\begin{tabular}{@{}lp{0.75\linewidth}@{}}"]
    for symbol, definition in entries:
        lines.append(f"{_inline_line(symbol)} & {_inline_line(definition)} \\\\")
    lines += [r"\end{tabular}", ""]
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


def _thanks_authors(block, korean: bool) -> str:
    """``\\author{...}`` with affiliations as ``\\thanks`` footnotes (article, ascelike)."""
    if not block.structured:
        thanks = "".join(f"\\thanks{{{_escape_line(a)}}}" for a in block.affiliations)
        return f"\\author{{{_escape_line(block.plain)}{thanks}}}"
    parts = []
    for author in block.authors:
        notes = [block.affiliations[i - 1] for i in author.affiliations]
        if author.corresponding:
            label = "교신저자" if korean else "Corresponding author"
            notes.append(f"{label}. E-mail: {author.email}" if author.email else label)
        elif author.email:
            notes.append(f"E-mail: {author.email}")
        if author.orcid:
            notes.append(f"ORCID: https://orcid.org/{author.orcid}")
        thanks = "".join(f"\\thanks{{{_escape_line(n)}}}" for n in notes if n)
        parts.append(f"{_escape_line(author.name)}{thanks}")
    return "\\author{" + ", ".join(parts) + "}"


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
    formatting = guideline.get("formatting") or {}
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
    notation = _notation_entries(paper_content.get("notation"))
    tables = [t for t in _as_list(paper_content.get("tables")) if isinstance(t, dict)]
    fig_entries = _figure_entries(figures, paper_content.get("figure_captions"))
    _check_figure_files(fig_entries, key)
    includes = _bundle_figures(fig_entries, output_dir, stem)
    references = _as_items(paper_content.get("references"))
    statements = _statements(paper_content)
    depth = max((level for level, _h, _c in _walk_sections(sections)), default=1)

    lines = []

    # ------------------------------------------------------------------
    # Preamble
    # ------------------------------------------------------------------
    if doc_class == "elsarticle":
        # elsarticle loads natbib in numbers mode unless told otherwise; author-date
        # journals (JWEIA: Elsevier Harvard, KSCE: APA) need author-year labels.
        options = "review,3p,authoryear" if _author_year(guideline) else "review,3p"
        lines.append(f"\\documentclass[{options}]{{elsarticle}}")
    elif doc_class == "ascelike":
        lines.append(r"\documentclass[Journal]{ascelike}")
    else:
        size = _as_text(formatting.get("font_size", 12)).strip()
        size = size if size in ("10", "11", "12") else "12"
        letter = "letter" in _as_text(formatting.get("page_size")).lower()
        paper = "letterpaper" if letter else "a4paper"
        lines.append(f"\\documentclass[{size}pt,{paper}]{{article}}")

    lines.append(r"\usepackage[T1]{fontenc}")
    lines.append(r"\usepackage[utf8]{inputenc}")
    if _contains_hangul(_all_text(paper_content)):
        lines.append(r"\usepackage{kotex}")
    if doc_class == "ascelike":
        # ascelike (v3) already loads amsmath and newtxmath; amssymb on top of
        # newtxmath is a fatal "Command \\Bbbk already defined" error.
        lines.append(r"\usepackage{amsmath}")
    else:
        lines.append(r"\usepackage{amsmath,amssymb}")
    lines.append(r"\usepackage{graphicx}")
    lines.append(r"\usepackage{booktabs}")
    lines.append(r"\usepackage{array}")
    if doc_class == "article":
        margins = _as_text(formatting.get("margins", "1 inch"))
        margin = 1.0 if margins.lower() in ("standard", "") else _parse_margin(margins)
        lines.append(f"\\usepackage[margin={margin:.2f}in]{{geometry}}")
        spacing = _line_spacing_value(formatting.get("line_spacing", "double"))
        if spacing >= 2:
            lines += [r"\usepackage{setspace}", r"\doublespacing"]
        elif spacing > 1:
            lines += [r"\usepackage{setspace}", r"\onehalfspacing"]
    if doc_class != "ascelike":
        # ascelike typesets ASCE captions ("FIG. 1.") itself.
        lines += _caption_setup(fig_config)
    if formatting.get("line_numbers"):
        lines.append(r"\usepackage{lineno}")
        lines.append(r"\linenumbers")
    lines.append(r"\usepackage{hyperref}")

    if not rules["numbered"]:
        lines.append(r"\setcounter{secnumdepth}{0}")
    elif depth > 3:
        lines.append(f"\\setcounter{{secnumdepth}}{{{min(depth, 5)}}}")
    if korean:
        names = (
            f"\\def\\abstractname{{{labels['abstract']}}}\\def\\refname{{{labels['references']}}}"
        )
        lines.append(f"\\AtBeginDocument{{{names}}}")
        if doc_class == "elsarticle":
            lines.append(f"\\abstracttitle{{{labels['abstract']}}}")
            lines.append(f"\\keywordtitle{{{labels['keywords']}}}")
    if references and doc_class == "ascelike":
        # ascelike issues \\bibliographystyle{ascelike} itself (v2.3 of 2013 in
        # \\AtEndOfClass, v3 of 2025 likewise); a second one makes BibTeX stop with
        # "Illegal, another \\bibstyle command".
        pass
    elif references:
        if doc_class == "article":
            natbib = "numbers" if not _author_year(guideline) else "round"
            lines.append(f"\\usepackage[{natbib}]{{natbib}}")
        lines.append(f"\\bibliographystyle{{{_bibliography_style(doc_class, guideline)}}}")
    lines.append("")
    lines.append(r"\begin{document}")
    lines.append("")

    # ------------------------------------------------------------------
    # Title block
    # ------------------------------------------------------------------
    show_highlights = features["highlights"] and highlights
    english = front["english"]
    if doc_class == "elsarticle":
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
        lines.append(_thanks_authors(authors, korean))
        lines.append(r"\maketitle")
        if abstract:
            lines += [r"\begin{abstract}", _latex_blocks(abstract), r"\end{abstract}"]
        if keywords:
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
        lines += _latex_notation(labels["notation"], notation)

    # ------------------------------------------------------------------
    # Floats near their first citation (MDPI) and sections of any depth
    # ------------------------------------------------------------------
    placed: set = set()
    table_caption_below = _as_text(fig_config.get("caption_position_table")).lower() == "below"

    def float_lines(kind, n):
        if kind == "table":
            return _latex_table(tables[n - 1], n, caption_below=table_caption_below)
        path, caption = fig_entries[n - 1]
        return _latex_figure(path, caption, n, includes[n - 1])

    numbers = EquationNumbers()
    for _level, _heading, content in _walk_sections(sections):
        numbers.scan(content)
    for level, heading, content in _walk_sections(sections):
        if heading:
            command = _SECTION_COMMANDS[min(level, len(_SECTION_COMMANDS)) - 1]
            lines.append(_latex_heading(command, heading))
        if content.strip():
            lines.append(_latex_blocks(content, numbers))
            if placement["near_citation"]:
                for kind, n in cited_floats(plain_text(content)):
                    count = len(tables) if kind == "table" else len(fig_entries)
                    if (kind, n) not in placed and 1 <= n <= count:
                        placed.add((kind, n))
                        lines += [""] + float_lines(kind, n)
        lines.append("")

    # ------------------------------------------------------------------
    # Back matter and floats, in the order the journal guideline lists them
    # ------------------------------------------------------------------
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
            lines += _latex_notation(labels["notation"], notation)
        elif statements.get(block):
            lines += [
                f"\\section*{{{_escape_line(labels[block])}}}",
                _latex_blocks(statements[block]),
                "",
            ]
        elif block == "references" and references:
            # Nothing in the body uses \cite, so without \nocite BibTeX would
            # produce an empty reference list.
            lines += [r"\nocite{*}", f"\\bibliography{{{stem}}}", ""]

    lines.append(r"\end{document}")

    # Write .tex
    tex_path = os.path.join(output_dir, f"{stem}.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    # Write .bib
    bib_path = os.path.join(output_dir, f"{stem}.bib")
    entries = bib_entries(references, paper_content.get("reference_records"))
    with open(bib_path, "w", encoding="utf-8") as f:
        f.write("\n".join(entries))

    return tex_path, bib_path


# ---------------------------------------------------------------------------
# References -> BibTeX
# ---------------------------------------------------------------------------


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


def _bib_entry(key: str, ref) -> list[str]:
    """One BibTeX entry (as lines) for a reference string or :class:`Reference`."""
    record = ref if isinstance(ref, Reference) else parse_reference(_as_text(ref))
    return to_bibtex(record, key, escape=_bib_escape).rstrip("\n").split("\n") + [""]


def bib_entries(references, records=None) -> list[str]:
    """BibTeX entries for a reference list, with unique, stable cite keys.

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
        out.append(to_bibtex(ref, key, escape=_bib_escape))
    return out


def _safe_filename(title: str) -> str:
    """Return a filesystem-safe stem derived from *title* (never empty)."""
    return _safe_stem(title)
