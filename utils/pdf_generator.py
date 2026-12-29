"""Generate journal-formatted PDF documents for PaperFactory.

Uses reportlab for direct PDF generation without LaTeX compilation.

Page size, margins, font size, line spacing, line numbers, paragraph indent,
heading styles, section order, caption style, float placement and the
journal-specific blocks (highlights, practical applications, nomenclature)
follow the journal guideline.  Body text supports the light markup of
:mod:`utils.body_text` (lists, ``*italic*``, ``**bold**``, ``^{sup}``,
``_{sub}``); display equations are typeset with matplotlib mathtext and
numbered, inline math becomes italic/sub/superscript text.

Fonts: the text uses the standard Times fonts.  Characters they cannot encode
switch, run by run, to an embedded Unicode font -- DejaVu Serif, then DejaVu
Sans (shipped with matplotlib) for Greek letters and math symbols, and a Korean TrueType font
(Nanum, Noto KR, Un, Baekmuk, Malgun, AppleMyungjo, or the file named by
``PAPERFACTORY_KOREAN_FONT``) for Hangul -- so every glyph is embedded and the
PDF renders in any viewer.  Without a Korean TrueType font the non-embedded
Adobe CID fonts are used, with a warning.  Characters that no available font
has are listed in one warning per document.
"""

from __future__ import annotations

import importlib.util
import itertools
import os
import re
import warnings
from io import BytesIO

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4, letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch, mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.flowables import HRFlowable

from utils.blind_copy import review_figures
from utils.body_text import EquationNumbers, cited_floats, parse_blocks, parse_inline, plain_text
from utils.equation_utils import render_equation_image
from utils.guidelines import load_guideline
from utils.manuscript_model import (
    ENGLISH_LABELS,
    author_block,
    corresponding_note,
    float_caption,
    float_rules,
    front_matter,
    orcid_note,
)
from utils.math_render import MathParseError, latex_to_markup, latex_to_text, math_rows
from utils.math_render import mathtext_source as _mathtext_source
from utils.paper_io import DEFAULT_PAPERS_DIR
from utils.reference_styles import reference_runs
from utils.word_generator import (
    _REFERENCE_LABEL_RE,
    _all_text,
    _as_items,
    _as_list,
    _as_sections,
    _as_text,
    _block_plain_text,
    _check_content,
    _check_figure_files,
    _contains_hangul,
    _default_caption,  # noqa: F401  (kept for backward compatibility)
    _describe_figure,  # noqa: F401
    _document_layout,
    _figure_entries,
    _font_size,
    _heading_rules,
    _HeadingNumberer,
    _highlight_items,
    _journal_features,
    _labels,
    _line_spacing_value,
    _notation_entries,
    _output_stem,
    _parse_margin,
    _reference_label_format,
    _resolve_output_dir,
    _statements,
    _table_notes,
    _table_parts,
    _walk_sections,
)

_BASE_FONTS = {
    "regular": "Times-Roman",
    "bold": "Times-Bold",
    "italic": "Times-Italic",
    "bold_italic": "Times-BoldItalic",
}
_KOREAN_CID_FONTS = {
    "regular": "HYSMyeongJo-Medium",
    "bold": "HYGothic-Medium",
    "italic": "HYSMyeongJo-Medium",
    "bold_italic": "HYGothic-Medium",
}
_DEJAVU_FILES = {
    "regular": "DejaVuSerif.ttf",
    "bold": "DejaVuSerif-Bold.ttf",
    "italic": "DejaVuSerif-Italic.ttf",
    "bold_italic": "DejaVuSerif-BoldItalic.ttf",
}
_DEJAVU_SANS_FILES = {
    "regular": "DejaVuSans.ttf",
    "bold": "DejaVuSans-Bold.ttf",
    "italic": "DejaVuSans-Oblique.ttf",
    "bold_italic": "DejaVuSans-BoldOblique.ttf",
}
_KOREAN_TTF_CANDIDATES = (
    ("NanumMyeongjo.ttf", "NanumMyeongjoBold.ttf"),
    ("NotoSerifKR-Regular.ttf", "NotoSerifKR-Bold.ttf"),
    ("UnBatang.ttf", "UnBatangBold.ttf"),
    ("batang.ttf", None),
    ("NanumGothic.ttf", "NanumGothicBold.ttf"),
    ("NotoSansKR-Regular.ttf", "NotoSansKR-Bold.ttf"),
    ("malgun.ttf", "malgunbd.ttf"),
    ("AppleMyungjo.ttf", None),
    ("AppleGothic.ttf", None),
    ("UnDotum.ttf", "UnDotumBold.ttf"),
)
_KOREAN_TTF_NAMES = {"regular": "PF-Korean", "bold": "PF-Korean-Bold"}
_FONT_DIRS = (
    "/usr/share/fonts",
    "/usr/local/share/fonts",
    "~/.fonts",
    "~/.local/share/fonts",
    "/Library/Fonts",
    "/System/Library/Fonts",
    "~/Library/Fonts",
    os.path.join(os.environ.get("WINDIR", "C:\\Windows"), "Fonts"),
)
_registered: dict = {}


def _register_family(fonts: dict) -> None:
    pdfmetrics.registerFontFamily(
        fonts["regular"],
        normal=fonts["regular"],
        bold=fonts["bold"],
        italic=fonts["italic"],
        boldItalic=fonts["bold_italic"],
    )


def _dejavu_dirs() -> list[str]:
    dirs = []
    spec = importlib.util.find_spec("matplotlib")
    if spec and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            dirs.append(os.path.join(loc, "mpl-data", "fonts", "ttf"))
    dirs.append("/usr/share/fonts/truetype/dejavu")
    return dirs


def _dejavu_fonts(files: dict):
    """Register one DejaVu family once; return its font names or None if unavailable."""
    key = files["regular"]
    if key not in _registered:
        _registered[key] = None
        names = {k: f"PF-{os.path.splitext(v)[0]}" for k, v in files.items()}
        for directory in _dejavu_dirs():
            paths = {k: os.path.join(directory, f) for k, f in files.items()}
            if all(os.path.isfile(p) for p in paths.values()):
                try:
                    for k, path in paths.items():
                        pdfmetrics.registerFont(TTFont(names[k], path))
                    _register_family(names)
                    _registered[key] = names
                except Exception:  # pragma: no cover - corrupt font file
                    continue
                break
    return _registered[key]


def _font_index() -> dict:
    """Lower-cased font file name -> path for the usual system font folders."""
    if "index" not in _registered:
        index = {}
        for directory in _FONT_DIRS:
            directory = os.path.expanduser(directory)
            if not os.path.isdir(directory):
                continue
            for root, _dirs, files in os.walk(directory):
                for name in files:
                    if name.lower().endswith((".ttf", ".ttc")):
                        index.setdefault(name.lower(), os.path.join(root, name))
        _registered["index"] = index
    return _registered["index"]


def _find_korean_ttf() -> tuple[str | None, str | None]:
    """Paths of a Korean TrueType font (regular, bold) or ``(None, None)``."""
    env = os.environ.get("PAPERFACTORY_KOREAN_FONT")
    if env and os.path.isfile(os.path.expanduser(env)):
        bold = os.environ.get("PAPERFACTORY_KOREAN_FONT_BOLD")
        bold = (
            os.path.expanduser(bold) if bold and os.path.isfile(os.path.expanduser(bold)) else None
        )
        return os.path.expanduser(env), bold
    index = _font_index()
    for regular, bold in _KOREAN_TTF_CANDIDATES:
        path = index.get(regular.lower())
        if path:
            return path, index.get(bold.lower()) if bold else None
    return None, None


def _korean_fonts() -> dict:
    """Font family for Hangul runs: an embedded TrueType font, else Adobe CID (warns)."""
    if "korean" not in _registered:
        regular, bold = _find_korean_ttf()
        fonts = None
        if regular:
            try:
                pdfmetrics.registerFont(TTFont(_KOREAN_TTF_NAMES["regular"], regular))
                bold_name = _KOREAN_TTF_NAMES["regular"]
                if bold:
                    pdfmetrics.registerFont(TTFont(_KOREAN_TTF_NAMES["bold"], bold))
                    bold_name = _KOREAN_TTF_NAMES["bold"]
                fonts = {
                    "regular": _KOREAN_TTF_NAMES["regular"],
                    "bold": bold_name,
                    "italic": _KOREAN_TTF_NAMES["regular"],
                    "bold_italic": bold_name,
                }
            except Exception:
                fonts = None
        if fonts is None:
            warnings.warn(
                "No Korean TrueType font found (install e.g. fonts-nanum or set "
                "PAPERFACTORY_KOREAN_FONT to a .ttf file); falling back to non-embedded "
                "Adobe CID fonts, which many PDF viewers cannot display.",
                stacklevel=3,
            )
            for name in set(_KOREAN_CID_FONTS.values()):
                pdfmetrics.registerFont(UnicodeCIDFont(name))
            fonts = dict(_KOREAN_CID_FONTS)
        _register_family(fonts)
        _registered["korean"] = fonts
    return _registered["korean"]


def _needs_unicode_font(text: str) -> bool:
    """True if the standard (WinAnsi-encoded) PDF fonts cannot show *text*."""
    try:
        text.encode("cp1252")
    except UnicodeEncodeError:
        return True
    return False


def _select_fonts(text: str) -> dict:
    """Base font family for a document (fallback fonts are applied per run)."""
    if _contains_hangul(text):
        _korean_fonts()
    return _BASE_FONTS


_HANGUL_CHAR_RE = re.compile("[ᄀ-ᇿ㄰-㆏ꥠ-꥿가-힯ힰ-퟿\u3000-\u303f]")


_missing_glyphs: set[str] = set()


def _has_glyph(font_name: str, char: str) -> bool:
    """True when the registered font can draw *char* (CID fonts are not checked)."""
    face = pdfmetrics.getFont(font_name).face
    return ord(char) in getattr(face, "charToGlyph", (ord(char),))


def _fallback_font(char: str, variant: str) -> str | None:
    """Embedded font for a character outside WinAnsi, None for the text font.

    A character that no available font has is added to ``_missing_glyphs``.
    """
    if not _needs_unicode_font(char):
        return None
    dejavu = [
        fonts[variant] for fonts in map(_dejavu_fonts, (_DEJAVU_FILES, _DEJAVU_SANS_FILES)) if fonts
    ]
    if _HANGUL_CHAR_RE.match(char):
        candidates = [_korean_fonts()[variant], *dejavu]
    elif any(_has_glyph(name, char) for name in dejavu) or not _find_korean_ttf()[0]:
        candidates = dejavu
    else:
        candidates = [*dejavu, _korean_fonts()[variant]]
    for name in candidates:
        if _has_glyph(name, char):
            return name
    _missing_glyphs.add(char)
    return candidates[0] if candidates else None


_VARIANTS = {(0, 0): "regular", (1, 0): "bold", (0, 1): "italic", (1, 1): "bold_italic"}


def _fontify(markup: str, base_font: str = "Times-Roman") -> str:
    """Wrap characters the Times fonts cannot encode in ``<font>`` tags.

    Hangul goes to the Korean font, other non-WinAnsi characters (Greek, math)
    to the first font that has them (:func:`_fallback_font`), in the
    bold/italic variant implied by *base_font* and the enclosing ``<b>``/``<i>``
    tags.  Text already inside a ``<font>`` tag is left alone, so the function
    is idempotent.
    """
    if not _needs_unicode_font(markup):
        return markup
    bold0 = "bold" in base_font.lower()
    italic0 = "italic" in base_font.lower() or "oblique" in base_font.lower()
    depth = {"b": 0, "i": 0, "font": 0}
    out = []
    for part in re.split(r"(<[^>]*>)", markup):
        if not part:
            continue
        if part.startswith("<"):
            tag = re.match(r"</?\s*(\w+)", part)
            name = tag.group(1).lower() if tag else ""
            if name in depth and not part.endswith("/>"):
                depth[name] += -1 if part.startswith("</") else 1
            out.append(part)
            continue
        if depth["font"] > 0:
            out.append(part)
            continue
        variant = _VARIANTS[(int(bold0 or depth["b"] > 0), int(italic0 or depth["i"] > 0))]
        families, previous = [], None
        for char in part:
            if not char.isspace():
                previous = _fallback_font(char, variant)
            families.append(previous)
        pos = 0
        for family, group in itertools.groupby(families):
            n = len(list(group))
            text, pos = part[pos : pos + n], pos + n
            out.append(f'<font name="{family}">{text}</font>' if family else text)
    return "".join(out)


class _FontParagraph(Paragraph):
    """Paragraph whose text gets per-run fallback fonts (see :func:`_fontify`)."""

    def __init__(self, text, style=None, *args, **kwargs):
        if isinstance(text, str):
            text = _fontify(text, getattr(style, "fontName", None) or "Times-Roman")
        super().__init__(text, style, *args, **kwargs)


def _build_styles(fonts: dict = None, formatting: dict = None, rules: dict = None):
    """Create paragraph styles; sizes, spacing and indents follow *formatting*.

    Without *formatting* the historical compact layout (10 pt body) is used.
    """
    fonts = fonts or _BASE_FONTS
    rules = rules or {}
    styles = getSampleStyleSheet()
    if formatting:
        size = _font_size(formatting)
        spacing = _line_spacing_value(formatting.get("line_spacing", "double"))
        indent_spec = formatting.get("paragraph_indent")
        indent = (
            _parse_margin(indent_spec) * inch
            if indent_spec and "first" in _as_text(indent_spec).lower()
            else 0
        )
        justified = _as_text(formatting.get("text_alignment", "justified")).lower()
        align = TA_JUSTIFY if justified.startswith("justif") else TA_LEFT
    else:
        size, spacing, indent, align = 10.0, 13 / 11.5, 0, TA_JUSTIFY
    leading = round(size * 1.15 * spacing, 2)
    small = max(size - 1, 8)

    def font(bold, italic):
        return fonts[
            {(0, 0): "regular", (1, 0): "bold", (0, 1): "italic", (1, 1): "bold_italic"}[
                (int(bool(bold)), int(bool(italic)))
            ]
        ]

    styles.add(
        ParagraphStyle(
            "PaperTitle",
            parent=styles["Title"],
            fontSize=size + 4,
            leading=(size + 4) * 1.25,
            spaceAfter=6,
            alignment=TA_CENTER,
            fontName=fonts["bold"],
        )
    )
    styles.add(
        ParagraphStyle(
            "Authors",
            parent=styles["Normal"],
            fontSize=size + 1,
            leading=(size + 1) * 1.3,
            alignment=TA_CENTER,
            fontName=fonts["regular"],
            spaceAfter=4,
        )
    )
    styles.add(
        ParagraphStyle(
            "Affiliation",
            parent=styles["Normal"],
            fontSize=small,
            leading=small * 1.3,
            alignment=TA_CENTER,
            fontName=fonts["italic"],
        )
    )
    styles.add(
        ParagraphStyle(
            "TitleNote",
            parent=styles["Normal"],
            fontSize=small,
            leading=small * 1.3,
            fontName=fonts["regular"],
            spaceBefore=2,
        )
    )
    styles.add(
        ParagraphStyle(
            "AbstractHeading",
            parent=styles["Heading2"],
            fontSize=size + 1 if not formatting else size,
            fontName=fonts["bold"],
            spaceAfter=4,
            keepWithNext=1,
        )
    )
    styles.add(
        ParagraphStyle(
            "AbstractBody",
            parent=styles["Normal"],
            fontSize=size,
            leading=leading,
            fontName=fonts["regular" if formatting else "italic"],
            alignment=TA_JUSTIFY,
            leftIndent=0 if formatting else 20,
            rightIndent=0 if formatting else 20,
            spaceAfter=12,
        )
    )
    styles.add(
        ParagraphStyle(
            "SectionHeading",
            parent=styles["Heading1"],
            fontSize=size + (0 if formatting else 2),
            leading=leading,
            fontName=fonts["bold"],
            spaceBefore=16,
            spaceAfter=6,
            keepWithNext=1,
        )
    )
    styles.add(
        ParagraphStyle(
            "SubsectionHeading",
            parent=styles["Heading2"],
            fontSize=size + (0 if formatting else 1),
            leading=leading,
            fontName=font(rules.get("l2_bold", True), rules.get("l2_italic", True)),
            spaceBefore=10,
            spaceAfter=4,
            keepWithNext=1,
        )
    )
    styles.add(
        ParagraphStyle(
            "SubsubsectionHeading",
            parent=styles["Heading3"],
            fontSize=size,
            leading=leading,
            fontName=font(rules.get("l3_bold", False), rules.get("l3_italic", True)),
            spaceBefore=8,
            spaceAfter=3,
            keepWithNext=1,
        )
    )
    styles.add(
        ParagraphStyle(
            "Level4Heading",
            parent=styles["Heading4"],
            fontSize=size,
            leading=leading,
            fontName=fonts["italic"],
            spaceBefore=6,
            spaceAfter=2,
            keepWithNext=1,
        )
    )
    styles["BodyText"].fontSize = size
    styles["BodyText"].leading = leading
    styles["BodyText"].fontName = fonts["regular"]
    styles["BodyText"].alignment = align
    styles["BodyText"].spaceAfter = 6
    styles["BodyText"].firstLineIndent = indent
    styles.add(ParagraphStyle("BodyContinued", parent=styles["BodyText"], firstLineIndent=0))
    styles.add(
        ParagraphStyle(
            "ListItem",
            parent=styles["BodyText"],
            firstLineIndent=0,
            leftIndent=24,
            bulletIndent=8,
            bulletFontName=fonts["regular"],
            bulletFontSize=size,
            spaceAfter=2,
        )
    )
    styles.add(
        ParagraphStyle(
            "Caption",
            parent=styles["Normal"],
            fontSize=small,
            leading=small * (1.25 if not formatting else 1.15 * spacing),
            fontName=fonts["italic"] if not formatting else fonts["regular"],
            alignment=TA_CENTER,
            spaceBefore=4,
            spaceAfter=10,
        )
    )
    styles.add(ParagraphStyle("CaptionList", parent=styles["Caption"], alignment=TA_LEFT))
    styles.add(
        ParagraphStyle(
            "Reference",
            parent=styles["Normal"],
            fontSize=small,
            leading=small * (1.25 if not formatting else 1.15 * spacing),
            fontName=fonts["regular"],
            leftIndent=20,
            firstLineIndent=-20,
            spaceAfter=2,
        )
    )
    styles.add(
        ParagraphStyle(
            "Keywords",
            parent=styles["Normal"],
            fontSize=size,
            leading=leading,
            fontName=fonts["regular"],
            spaceAfter=12,
        )
    )
    styles.add(
        ParagraphStyle(
            "HighlightBullet",
            parent=styles["ListItem"],
            leftIndent=14,
            bulletIndent=4,
            bulletFontName="Times-Roman",
        )
    )
    styles.add(
        ParagraphStyle(
            "TableCell",
            parent=styles["Normal"],
            fontSize=small if formatting else 9,
            leading=(small if formatting else 9) * 1.2,
            fontName=fonts["regular"],
            alignment=TA_CENTER,
        )
    )
    styles.add(
        ParagraphStyle(
            "TableNote",
            parent=styles["TableCell"],
            fontSize=max(styles["TableCell"].fontSize - 1, 8),
            alignment=TA_LEFT,
            spaceBefore=3,
        )
    )
    styles.add(ParagraphStyle("TableHeader", parent=styles["TableCell"], fontName=fonts["bold"]))
    styles.add(
        ParagraphStyle(
            "EqNumber",
            parent=styles["TableCell"],
            alignment=TA_RIGHT,
            fontSize=size,
            leading=size * 1.2,
        )
    )
    styles.add(
        ParagraphStyle("EqText", parent=styles["TableCell"], fontSize=size, leading=size * 1.4)
    )
    return styles


_XML_INVALID_RE = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f]")


def _safe_xml(text) -> str:
    """Escape XML special characters for reportlab Paragraph (``None``-safe)."""
    text = _XML_INVALID_RE.sub("", _as_text(text))
    text = text.replace("&", "&amp;")
    text = text.replace("<", "&lt;")
    text = text.replace(">", "&gt;")
    return text


def _reference_xml(ref, journal_key, label: str = "") -> str:
    """Reportlab markup of a reference: italic/bold runs as <i>/<b> (no raw asterisks)."""
    out = [_safe_xml(label)] if label else []
    for chunk, style in reference_runs(_as_text(ref), journal_key):
        text = _safe_xml(chunk)
        if "i" in style:
            text = f"<i>{text}</i>"
        if "b" in style:
            text = f"<b>{text}</b>"
        out.append(text)
    return "".join(out)


def _inline_xml(inlines, numbers: EquationNumbers | None = None) -> str:
    """Reportlab markup for inline pieces (text styles, inline math, eq. refs)."""
    out = []
    for item in inlines:
        if item.kind == "math":
            try:
                text = latex_to_markup(item.text)
            except MathParseError:
                text = f"<i>{_safe_xml(latex_to_text(item.text))}</i>"
        elif item.kind in ("eqref", "ref"):
            number = numbers.lookup(item.text) if numbers is not None else None
            label = "?" if number is None else str(number)
            text = f"({label})" if item.kind == "eqref" else label
        else:
            text = _safe_xml(item.text)
        style = item.style
        if "sup" in style:
            text = f"<super>{text}</super>"
        if "sub" in style:
            text = f"<sub>{text}</sub>"
        if "i" in style:
            text = f"<i>{text}</i>"
        if "b" in style:
            text = f"<b>{text}</b>"
        out.append(text)
    return "".join(out)


def _markup_xml(text, numbers=None) -> str:
    """Reportlab markup for one line of marked-up text."""
    return _inline_xml(parse_inline(_as_text(text)), numbers)


def _column_widths(data, style, available: float) -> list[float]:
    """Natural column widths, shrunk proportionally to fit *available* points."""
    n_cols = len(data[0])
    padding = 14
    natural = [
        max(
            pdfmetrics.stringWidth(plain_text(row[j]), style.fontName, style.fontSize)
            for row in data
        )
        + padding
        for j in range(n_cols)
    ]
    total = sum(natural)
    if total <= available:
        return natural
    minimum = available / (2 * n_cols)
    widths = [max(minimum, available * w / total) for w in natural]
    scale = available / sum(widths)
    return [w * scale for w in widths]


def _build_table(headers, rows, styles, available: float, numbers=None):
    """Booktabs-style table (no shading, no vertical rules) with wrapping cells."""
    data = ([headers] if headers else []) + rows
    if not data or not data[0]:
        return None
    widths = _column_widths(data, styles["TableCell"], available)
    cells = [
        [
            _FontParagraph(
                _markup_xml(c, numbers),
                styles["TableHeader" if headers and i == 0 else "TableCell"],
            )
            for c in row
        ]
        for i, row in enumerate(data)
    ]
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LINEABOVE", (0, 0), (-1, 0), 1, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 1, colors.black),
    ]
    if headers:
        commands.append(("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black))
    table = Table(cells, colWidths=widths, repeatRows=1 if headers else 0)
    table.setStyle(TableStyle(commands))
    return table


def _figure_flowable(path: str, max_w: float, max_h: float):
    """Image scaled to fit ``max_w`` x ``max_h`` points with its aspect ratio kept.

    Raises if the file is not a readable raster image, so the caller can show a
    placeholder instead of failing at ``doc.build`` time.
    """
    from PIL import Image as PILImage

    from utils.figure_utils import raster_twin

    path = raster_twin(path)
    with PILImage.open(path) as probe:
        probe.load()
        width, height = probe.size
    if not width or not height:
        raise ValueError(f"Image has no size: {path}")
    scale = min(max_w / width, max_h / height)
    img = Image(path, width=width * scale, height=height * scale)
    img.hAlign = "CENTER"
    return img


_EQ_DPI = 600


def _equation_flowables(latex: str, size: float, max_w: float, styles) -> list:
    """Display equation as mathtext image(s), one per line; text as a fallback."""
    images = []
    try:
        for row in math_rows(latex):
            data = render_equation_image(
                _mathtext_source(row), fontsize=size, dpi=_EQ_DPI, fontset="stix"
            )
            reader = ImageReader(BytesIO(data))
            w, h = reader.getSize()
            scale = 72 / _EQ_DPI
            if w * scale > max_w:
                scale = max_w / w
            img = Image(BytesIO(data), width=w * scale, height=h * scale)
            img.hAlign = "CENTER"
            images.append(img)
        return images
    except Exception:
        try:
            markup = latex_to_markup(latex)
        except MathParseError:
            markup = _safe_xml(latex_to_text(latex))
        return [_FontParagraph(markup, styles["EqText"])]


def _equation_table(latex: str, number, size: float, frame_w: float, styles):
    """Centered equation with a right-aligned "(n)" in a borderless table."""
    side = 0.6 * inch
    middle_w = frame_w - 2 * side
    content = _equation_flowables(latex, size, middle_w - 6, styles)
    label = _FontParagraph(f"({number})", styles["EqNumber"]) if number is not None else ""
    table = Table([["", content, label]], colWidths=[side, middle_w, side])
    table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ALIGN", (1, 0), (1, 0), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def _page_number_drawer(font: str):
    def draw(canvas, doc):
        canvas.saveState()
        canvas.setFont(font, 9)
        canvas.drawCentredString(doc.pagesize[0] / 2, doc.bottomMargin / 2, str(doc.page))
        canvas.restoreState()

    return draw


def _logged_paragraph_class(log: list, font: str | None):
    """Paragraph subclass that adds ``(text, page)`` of every printed line to *log*.

    With a *font* it draws the continuous line number, the length of *log*, in the left margin.
    """

    class LoggedParagraph(_FontParagraph):
        def draw(self):
            super().draw()
            lines = getattr(getattr(self, "blPara", None), "lines", None) or []
            style = self.style
            canvas = self.canv
            canvas.saveState()
            if font:
                canvas.setFont(font, 8)
                canvas.setFillColor(colors.grey)
            for i, line in enumerate(lines):
                words = line[1] if isinstance(line, tuple) else [w.text for w in line.words]
                log.append((" ".join(words), canvas.getPageNumber()))
                if font:
                    y = self.height - style.fontSize - i * style.leading
                    canvas.drawRightString(-0.25 * inch, y, str(len(log)))
            canvas.restoreState()

    return LoggedParagraph


def generate_pdf(
    paper_content: dict,
    journal_key: str,
    figures: list = None,
    output_dir: str = None,
    line_log: list = None,
) -> str:
    """Generate a PDF document from paper content.

    Parameters
    ----------
    paper_content : dict
        Dict with keys: title, authors, abstract, keywords, sections,
        references, tables, figure_captions, highlights, etc.  Every key is
        optional; ``keywords``/``authors`` may be lists, ``authors`` a list of
        dicts with affiliations; Korean papers may add ``title_en``,
        ``abstract_en``, ``keywords_en``.  See :func:`utils.word_generator.generate_word`.
    journal_key : str
        Journal key (e.g. "jweia", "eng_structures") or an alias accepted by
        :func:`utils.guidelines.resolve_journal_key`.
    figures : list, optional
        List of figure image file paths.  Missing or unreadable files are
        replaced by a placeholder; their captions are kept.
    output_dir : str, optional
        Output directory. Defaults to outputs/papers/.
    line_log : list, optional
        Receives ``(text, page)`` of every text line in reading order; entry *n* is the
        line numbered *n + 1* at journals with line numbers.

    Returns
    -------
    str
        Absolute path to the generated PDF file.

    Raises
    ------
    utils.guidelines.UnknownJournalError
        If *journal_key* does not match any guideline.
    """
    paper_content = _check_content(paper_content)
    _missing_glyphs.clear()
    guideline = load_guideline(journal_key)
    output_dir = _resolve_output_dir(output_dir, DEFAULT_PAPERS_DIR)

    formatting = guideline.get("formatting") or {}
    fig_config = guideline.get("figures_tables") or {}
    features = _journal_features(guideline, journal_key)
    rules = _heading_rules(guideline)
    layout = _document_layout(guideline)
    placement = float_rules(guideline)
    front = front_matter(paper_content)
    korean = front["korean"]
    labels = _labels(layout, korean)
    fonts = _select_fonts(_all_text(paper_content))
    styles = _build_styles(fonts, formatting, rules)
    size = _font_size(formatting)
    letters = features["is_elsevier"]

    def heading(text):
        return text.upper() if rules["upper"] else text

    title = _as_text(front["title"]).strip() or "Untitled"
    authors = author_block(paper_content.get("authors"), paper_content.get("affiliations"))
    keywords = _as_text(front["keywords"], "; ").strip()
    pdf_path = os.path.join(output_dir, f"{_output_stem(paper_content, journal_key)}.pdf")

    pagesize = letter if "letter" in _as_text(formatting.get("page_size")).lower() else A4
    margins = _as_text(formatting.get("margins", "standard"))
    margin = 25 * mm if margins.lower().startswith("standard") else _parse_margin(margins) * inch
    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=pagesize,
        topMargin=margin,
        bottomMargin=margin,
        leftMargin=margin,
        rightMargin=margin,
        title=plain_text(title),
        author=authors.names_text(),
        subject=_as_text(guideline.get("journal_name")),
        keywords=plain_text(keywords),
        creator="PaperFactory",
    )
    frame_w = pagesize[0] - 2 * margin
    frame_h = pagesize[1] - 2 * margin

    line_numbers = bool(formatting.get("line_numbers"))
    Para = _FontParagraph
    if line_numbers or line_log is not None:
        log = [] if line_log is None else line_log
        Para = _logged_paragraph_class(log, fonts["regular"] if line_numbers else None)

    sections = _as_sections(paper_content.get("sections"))
    numberer = _HeadingNumberer(rules["numbered"], sections, rules["numbering"])
    numbers = EquationNumbers()
    for _level, _heading, content in _walk_sections(sections):
        numbers.scan(content)

    def xml(text):
        return _markup_xml(text, numbers)

    def blocks(text, numbered=True, style=None, after_block=None) -> list:
        out = []
        body = style or styles["BodyText"]
        parsed = parse_blocks(_as_text(text, "\n\n"), numbers if numbered else None)
        for block in parsed:
            if block.kind == "para":
                para_style = styles["BodyContinued"] if block.continuation else body
                out.append(Para(_inline_xml(block.inlines, numbers), para_style))
            elif block.kind == "list":
                for item, mark in zip(block.items, block.marks, strict=True):
                    bullet = "•" if mark.number is None else f"{mark.number}."
                    base = styles["ListItem"]
                    shift = 16 * mark.level
                    item_style = ParagraphStyle(
                        f"ListItem{mark.level}",
                        parent=base,
                        leftIndent=base.leftIndent + shift,
                        bulletIndent=base.bulletIndent + shift,
                    )
                    out.append(Para(_inline_xml(item, numbers), item_style, bulletText=bullet))
            else:
                out.append(_equation_table(block.latex, block.number, size, frame_w, styles))
            if after_block is not None:
                out.extend(after_block(block))
        return out

    story = []

    story.append(Para(xml(title), styles["PaperTitle"]))
    if authors.structured:
        parts = []
        for author in authors.authors:
            marks = authors.author_markers(author, letters)
            parts.append(_safe_xml(author.name) + (f"<super>{marks}</super>" if marks else ""))
        story.append(Para(", ".join(parts), styles["Authors"]))
    elif authors.plain:
        story.append(Para(_safe_xml(authors.plain), styles["Authors"]))
    for idx, affiliation in enumerate(authors.affiliations, 1):
        mark = (
            f"<super>{authors.marker(idx, letters)}</super>"
            if authors.show_affiliation_markers()
            else ""
        )
        story.append(Para(mark + _safe_xml(affiliation), styles["Affiliation"]))
    for note in (corresponding_note(authors, korean), orcid_note(authors)):
        if note:
            story.append(Para(_safe_xml(note), styles["TitleNote"]))

    story.append(Spacer(1, 4))
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.grey))
    story.append(Spacer(1, 6))

    abstract_flowables = blocks(front["abstract"], numbered=False, style=styles["AbstractBody"])
    if abstract_flowables:
        story.append(Para(_safe_xml(heading(labels["abstract"])), styles["AbstractHeading"]))
        story.extend(abstract_flowables)
    if keywords:
        story.append(
            Para(
                f"<b>{_safe_xml(labels['keywords'])}:</b> {xml(keywords)}",
                styles["Keywords"],
            )
        )

    english = front["english"]
    if english:
        if _as_text(english["title"]).strip():
            story.append(Spacer(1, 8))
            story.append(Para(xml(english["title"]), styles["Authors"]))
        en_authors = author_block(english["authors"]).names_text()
        if en_authors:
            story.append(Para(_safe_xml(en_authors), styles["Affiliation"]))
        en_abstract = blocks(english["abstract"], numbered=False, style=styles["AbstractBody"])
        if en_abstract:
            story.append(
                Para(_safe_xml(heading(ENGLISH_LABELS["abstract"])), styles["AbstractHeading"])
            )
            story.extend(en_abstract)
        en_keywords = _as_text(english["keywords"], "; ").strip()
        if en_keywords:
            story.append(Para(f"<b>Keywords:</b> {xml(en_keywords)}", styles["Keywords"]))

    highlights = _highlight_items(paper_content.get("highlights"))
    if features["highlights"] and highlights:
        story.append(Para(_safe_xml(heading(labels["highlights"])), styles["SectionHeading"]))
        for hl in highlights:
            story.append(Para(xml(hl), styles["HighlightBullet"], bulletText="•"))
        story.append(Spacer(1, 8))

    practical = blocks(paper_content.get("practical_applications"), numbered=False)
    if features["practical_applications"] and practical:
        story.append(
            Para(
                (_safe_xml(heading(labels["practical_applications"]))),
                styles["SectionHeading"],
            )
        )
        story.extend(practical)

    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.grey))

    notation = _notation_entries(paper_content.get("notation"))

    def section_heading(label):
        return Para(_safe_xml(heading(label)), styles["SectionHeading"])

    def add_notation():
        story.append(section_heading(labels["notation"]))
        story.append(_build_table([], [list(e) for e in notation], styles, frame_w, numbers))

    if layout["front_notation"] and notation:
        add_notation()

    tables = [t for t in _as_list(paper_content.get("tables")) if isinstance(t, dict)]
    figures = review_figures(paper_content, figures, output_dir)
    fig_entries = _figure_entries(figures, paper_content.get("figure_captions"))
    _check_figure_files(fig_entries, journal_key)
    references = _as_items(paper_content.get("references"))
    placed = set()
    table_cap_style = fig_config.get("table_caption_style", "Table {n}. {desc}")
    fig_cap_style = fig_config.get("figure_caption_style", "Fig. {n}. {desc}")
    table_caption_below = _as_text(fig_config.get("caption_position_table")).lower() == "below"
    max_w = min(6.0 * inch, frame_w)
    max_h = frame_h * 0.65

    def figure_caption(n):
        fig_path, custom_caption = fig_entries[n - 1]
        return float_caption("figure", fig_cap_style, n, custom_caption, fig_path)

    def table_flowables(n):
        caption, headers, rows = _table_parts(tables[n - 1])
        caption = float_caption("table", table_cap_style, n, caption)
        cap = _FontParagraph(xml(caption), styles["Caption"])
        block = [Spacer(1, 10)] + ([] if table_caption_below else [cap])
        table = _build_table(headers, rows, styles, frame_w, numbers)
        if table is not None:
            block.append(table)
        for note in _table_notes(tables[n - 1]):
            block.append(_FontParagraph(xml(note), styles["TableNote"]))
        if table_caption_below:
            block.append(cap)
        return [KeepTogether(block), Spacer(1, 10)]

    def figure_flowables(n):
        fig_path, _custom = fig_entries[n - 1]
        block = [Spacer(1, 10)]
        if fig_path:
            name = _safe_xml(os.path.basename(fig_path))
            if os.path.isfile(fig_path):
                try:
                    block.append(_figure_flowable(fig_path, max_w, max_h))
                except Exception:
                    text = f"[Figure {n}: {name} could not be loaded]"
                    block.append(_FontParagraph(text, styles["Caption"]))
            else:
                block.append(_FontParagraph(f"[Figure {n}: {name} not found]", styles["Caption"]))
        block.append(_FontParagraph(xml(figure_caption(n)), styles["Caption"]))
        return [KeepTogether(block)]

    def place_cited(block):
        if not placement["near_citation"]:
            return []
        out = []
        for kind, n in cited_floats(_block_plain_text(block)):
            if (kind, n) in placed:
                continue
            if kind == "table" and 1 <= n <= len(tables):
                placed.add((kind, n))
                out += table_flowables(n)
            elif kind == "figure" and 1 <= n <= len(fig_entries):
                placed.add((kind, n))
                out += figure_flowables(n)
        return out

    heading_styles = {
        1: "SectionHeading",
        2: "SubsectionHeading",
        3: "SubsubsectionHeading",
    }
    for level, sec_heading, content in _walk_sections(sections):
        if sec_heading:
            text = numberer.label(level, sec_heading)
            if level == 1:
                text = heading(text)
            style = styles[heading_styles.get(level, "Level4Heading")]
            story.append(Para(xml(text), style))
        story.extend(blocks(content, after_block=place_cited))

    at_end = layout["floats_at_end"]
    statements = _statements(paper_content)

    def add_tables():
        remaining = [n for n in range(1, len(tables) + 1) if ("table", n) not in placed]
        for i, n in enumerate(remaining):
            if at_end and placement["separate_pages"] and i:
                story.append(PageBreak())
            story.extend(table_flowables(n))

    def add_figures():
        remaining = [n for n in range(1, len(fig_entries) + 1) if ("figure", n) not in placed]
        if not remaining:
            return
        if at_end and placement["caption_list"]:
            story.append(PageBreak())
            story.append(section_heading(labels["figure_captions"]))
            for n in range(1, len(fig_entries) + 1):
                story.append(Para(xml(figure_caption(n)), styles["CaptionList"]))
            story.append(PageBreak())
        for i, n in enumerate(remaining):
            if at_end and placement["separate_pages"] and i:
                story.append(PageBreak())
            story.extend(figure_flowables(n))

    def add_section(block):
        def render():
            story.append(Spacer(1, 10))
            story.append(section_heading(labels[block]))
            story.extend(blocks(statements[block], numbered=False))

        return render

    def add_references():
        story.append(section_heading(labels["references"]))
        label_format = _reference_label_format(journal_key)
        for n, ref in enumerate(references, 1):
            label = ""
            if label_format and not _REFERENCE_LABEL_RE.match(ref):
                label = label_format.format(n=n)
            story.append(Para(_reference_xml(ref, journal_key, label), styles["Reference"]))

    blocks_map = {
        "notation": (add_notation, bool(notation) and not layout["front_notation"]),
        **{block: (add_section(block), bool(text.strip())) for block, text in statements.items()},
        "references": (add_references, bool(references)),
        "tables": (add_tables, bool(tables)),
        "figures": (add_figures, bool(fig_entries)),
    }
    for block in layout["order"]:
        render, present = blocks_map[block]
        if present:
            render()

    draw_page_number = _page_number_drawer(fonts["regular"])
    if formatting.get("page_numbers", True):
        doc.build(story, onFirstPage=draw_page_number, onLaterPages=draw_page_number)
    else:
        doc.build(story)
    if _missing_glyphs:
        warnings.warn(
            "No available font has these characters; the PDF shows empty boxes for them: "
            + " ".join(sorted(_missing_glyphs)),
            stacklevel=2,
        )
    return pdf_path
