"""Standardized figure styling for PaperFactory research outputs.

Besides the house style, this module reads the journal artwork rules from the
guidelines (``figures_tables``: line-art / halftone resolution, accepted file
formats, column widths): :func:`get_figure_spec`, ``save_figure(...,
journal_key=...)``, ``get_figsize(..., journal_key=...)`` and
:func:`check_figure_file`, which the manuscript generators run on export.
"""

import os
import re

import matplotlib.pyplot as plt

from utils.paper_io import OUTPUTS_ROOT

FIGURES_DIR = os.path.join(OUTPUTS_ROOT, "figures")


def luminance(color: str) -> float:
    """Grayscale luminance (0 = black, 255 = white) of a ``#rrggbb`` colour."""
    h = color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return 0.299 * r + 0.587 * g + 0.114 * b


_PALETTES = {
    "default": [
        "#0b3d91",
        "#e69f00",
        "#2ca02c",
        "#000000",
        "#7b3294",
        "#4f9fd9",
        "#f09bc0",
        "#67000d",
    ],
    "muted": [
        "#4878d0",
        "#ee854a",
        "#6acc64",
        "#d65f5f",
        "#956cb4",
        "#8c613c",
        "#dc7ec0",
        "#797979",
    ],
    "grayscale": [
        "#000000",
        "#333333",
        "#555555",
        "#777777",
        "#999999",
        "#bbbbbb",
        "#dddddd",
        "#444444",
    ],
}

_FIGSIZES = {
    "single": (3.5, 2.8),
    "double": (7.0, 4.5),
    "square": (3.5, 3.5),
    "single_tall": (3.5, 5.0),
    "double_tall": (7.0, 7.0),
}


def setup_style():
    """Apply publication-quality matplotlib style. Call once at top of script.

    Uses Times New Roman with DejaVu Serif as fallback for Linux/CI environments
    where Times New Roman is not installed.
    """
    plt.rcParams.update(
        {
            "font.family": ["serif"],
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 12,
            "legend.fontsize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "xtick.top": True,
            "ytick.right": True,
            "axes.linewidth": 0.8,
            "grid.linewidth": 0.5,
            "grid.alpha": 0.3,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "figure.dpi": 100,
            "figure.constrained_layout.use": True,
            "mathtext.fontset": "dejavuserif",
        }
    )


def get_colors(palette: str = "default") -> list[str]:
    """Return a list of 8 colors for the given palette name.

    ``"default"`` is B&W print safe (distinct grey levels, see ``_PALETTES``);
    ``"muted"`` is not; ``"grayscale"`` is grey only.
    """
    if palette not in _PALETTES:
        raise ValueError(f"Unknown palette '{palette}'. Choose from: {list(_PALETTES.keys())}")
    return list(_PALETTES[palette])


class FigureSpecWarning(UserWarning):
    """A figure file does not meet the journal artwork rules (format, resolution)."""


_WIDTH_KEYS = {
    "single": "single_column",
    "single_tall": "single_column",
    "square": "single_column",
    "double": "double_column",
    "double_tall": "double_column",
    "one_half": "one_half_column",
}
_KIND_DPI_KEYS = {
    "line": ("resolution_line_art_dpi", "figure_resolution_line_art"),
    "combination": ("resolution_combination_dpi",),
    "halftone": (
        "resolution_halftone_dpi",
        "resolution_photo_dpi",
        "figure_resolution_photo",
        "resolution_dpi",
    ),
}
_FORMAT_EXT = {"TIFF": "tiff", "EPS": "eps", "PDF": "pdf", "PNG": "png", "JPEG": "jpg"}
_VECTOR = {"pdf", "eps", "ps", "svg"}


def _mm(text) -> float | None:
    match = re.search(r"(\d+(?:\.\d+)?)\s*mm", str(text or ""))
    return float(match.group(1)) if match else None


def get_figure_spec(journal_key: str) -> dict:
    """Artwork rules of a journal from its guideline.

    Returns ``{"dpi": {"line", "combination", "halftone"}, "formats": [...],
    "widths_mm": {"single_column", ...}}``.  Missing values fall back to the
    general resolution (or 300 dpi); line art falls back to 1000 dpi only when
    the guideline gives no general resolution either.
    """
    from utils.guidelines import load_guideline

    ft = load_guideline(journal_key).get("figures_tables") or {}

    def first(keys):
        for key in keys:
            value = ft.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
                return int(value)
        return None

    general = first(("resolution_dpi",))
    halftone = first(_KIND_DPI_KEYS["halftone"]) or 300
    combination = first(_KIND_DPI_KEYS["combination"]) or general or max(halftone, 500)
    line = first(_KIND_DPI_KEYS["line"]) or general or 1000
    aliases = {"TIF": "TIFF", "JPG": "JPEG"}
    formats = [aliases.get(str(f).upper(), str(f).upper()) for f in ft.get("file_formats") or []]
    widths = {}
    for key, value in (ft.get("figure_widths") or {}).items():
        mm = _mm(value)
        if mm:
            widths[key] = mm
    return {
        "dpi": {"line": line, "combination": combination, "halftone": halftone},
        "formats": formats,
        "widths_mm": widths,
    }


_LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1, 1, 1)), (0, (1, 1)), "-"]
_MARKERS = ["o", "s", "^", "D", "v", "x", "P", "*"]


def get_styles(n: int = 8, palette: str = "default") -> list[dict]:
    """``n`` line styles that stay distinguishable in grayscale print.

    Each item is a dict of ``color``, ``linestyle`` and ``marker`` that can be
    passed straight to ``ax.plot(x, y, **style)``; colours, dash patterns and
    markers all differ between consecutive series (cycling after 8).
    """
    colors = get_colors(palette)
    return [
        {
            "color": colors[i % len(colors)],
            "linestyle": _LINESTYLES[i % len(_LINESTYLES)],
            "marker": _MARKERS[i % len(_MARKERS)],
        }
        for i in range(max(int(n), 0))
    ]


def get_figsize(size: str = "single", journal_key: str = None) -> tuple[float, float]:
    """Return (width, height) in inches for standard figure sizes.

    With *journal_key*, the width follows the journal's ``figure_widths``
    (e.g. 90 mm single column for Elsevier) and the height keeps the
    standard aspect ratio.  ``"one_half"`` (1.5 column) needs a journal width.
    """
    if journal_key is not None:
        widths = get_figure_spec(journal_key)["widths_mm"]
        key = _WIDTH_KEYS.get(size)
        if key is None:
            raise ValueError(f"Unknown size '{size}'. Choose from: {list(_WIDTH_KEYS)}")
        if key in widths:
            base_w, base_h = _FIGSIZES.get(size, _FIGSIZES["double"])
            width = widths[key] / 25.4
            return (round(width, 3), round(width * base_h / base_w, 3))
        if size == "one_half":
            raise ValueError(f"Journal '{journal_key}' defines no 1.5-column width")
    if size not in _FIGSIZES:
        raise ValueError(f"Unknown size '{size}'. Choose from: {list(_FIGSIZES.keys())}")
    return _FIGSIZES[size]


def _image_info(path: str) -> tuple[str, float | None]:
    """``(format, dpi)`` of an image file (dpi None when unknown or vector)."""
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    ext = {"tif": "tiff", "jpeg": "jpg"}.get(ext, ext)
    if ext in _VECTOR:
        return ext, None
    try:
        from PIL import Image

        with Image.open(path) as img:
            dpi = img.info.get("dpi")
            fmt = (img.format or ext).lower()
            fmt = {"jpeg": "jpg"}.get(fmt, fmt)
            return fmt, (float(dpi[0]) if dpi and dpi[0] else None)
    except Exception:
        return ext, None


def figure_inches(path) -> tuple[float, float] | None:
    """Width and height of an image at its own resolution; None when the file states none."""
    from PIL import Image

    try:
        if str(path).lower().endswith((".pdf", ".eps")):
            with open(path, "rb") as f:
                box = re.search(
                    rb"(?:/MediaBox\s*\[|%%BoundingBox:)\s*([-\d.]+(?:\s+[-\d.]+){3})", f.read()
                )
            left, bottom, right, top = map(float, box.group(1).split())
            return (right - left) / 72, (top - bottom) / 72
        dpi = _image_info(path)[1]
        with Image.open(path) as img:
            return (img.width / dpi, img.height / dpi) if dpi else None
    except (AttributeError, OSError, TypeError, ValueError, Image.DecompressionBombError):
        return None


def check_figure_file(path: str, journal_key: str, kind: str = "line") -> list[str]:
    """Problems of one figure file against the journal artwork rules.

    *kind* is "line" (charts, the usual matplotlib output), "combination" or
    "halftone" (photographs).  Checks the file format against the guideline's
    ``file_formats`` and the embedded raster resolution against the required
    dpi.  Returns human-readable issues (empty when the file complies).
    """
    if not path or not os.path.isfile(path):
        return [f"{path}: file not found"]
    spec = get_figure_spec(journal_key)
    fmt, dpi = _image_info(path)
    issues = []
    allowed = {_FORMAT_EXT.get(f, f.lower()) for f in spec["formats"]}
    if allowed and fmt not in allowed:
        issues.append(
            f"{os.path.basename(path)}: format {fmt.upper()} not accepted "
            f"(journal accepts {', '.join(spec['formats'])})"
        )
    if fmt not in _VECTOR:
        required = spec["dpi"].get(kind, spec["dpi"]["line"])
        if dpi is not None and dpi + 0.5 < required:
            issues.append(
                f"{os.path.basename(path)}: {dpi:.0f} dpi is below the {required} dpi "
                f"required for {kind} art"
                + (" (300 dpi suffices for photographs)" if kind == "line" else "")
            )
    return issues


def save_figure(
    fig,
    name: str,
    output_dir: str = None,
    fmt: str = None,
    close: bool = True,
    journal_key: str = None,
    kind: str = "line",
    dpi: int = None,
) -> str:
    """Save figure with standard settings (DPI=300, tight bbox, white background).

    With *journal_key*, the resolution and format follow the journal artwork
    rules for *kind* ("line", "combination" or "halftone"): e.g. 1000-dpi
    TIFF line art for ACI, a vector PDF for Elsevier.  An explicit *fmt* or
    *dpi* wins.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save.
    name : str
        File name stem; may contain sub-directories (created as needed).  An
        extension matching ``fmt`` is not duplicated ("fig1.png" -> "fig1.png").
    output_dir : str, optional
        Output directory (default: ``outputs/figures/``; "" = current directory).
    fmt : str
        File format / extension, with or without a leading dot (default
        "png", or the journal's preferred format with *journal_key*).
    close : bool
        Close the figure in pyplot after saving (default True) so that scripts
        generating many figures do not leak memory.  The Figure object stays
        usable, e.g. ``fig.savefig(...)`` in another format still works.
    journal_key, kind, dpi : optional
        Journal artwork rules (see above) and an explicit resolution.

    Returns
    -------
    str
        The saved file path.
    """
    if output_dir is None:
        output_dir = FIGURES_DIR
    if journal_key is not None:
        spec = get_figure_spec(journal_key)
        if dpi is None:
            dpi = spec["dpi"].get(kind, spec["dpi"]["line"])
        if fmt is None:
            fmt = _preferred_format(spec["formats"], kind)
    fmt = str(fmt or "png").strip().lstrip(".").lower() or "png"
    dpi = int(dpi or 300)
    filename = name if name.lower().endswith(f".{fmt}") else f"{name}.{fmt}"
    path = os.path.normpath(os.path.join(output_dir, filename))
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    try:
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white", format=fmt)
        if fmt in VECTOR_FORMATS:
            fig.savefig(
                os.path.splitext(path)[0] + ".png", dpi=300, bbox_inches="tight", facecolor="white"
            )
    finally:
        if close:
            plt.close(fig)
    return path


VECTOR_FORMATS = ("pdf", "eps", "ps", "svg")


def raster_twin(path) -> str:
    """The PNG that :func:`save_figure` writes next to a vector figure, else *path*.

    Word, the PDF exporter and the graphical abstract cannot embed PDF/EPS/SVG.
    """
    path = os.fspath(path)
    stem, ext = os.path.splitext(path)
    if ext.lower().lstrip(".") in VECTOR_FORMATS and os.path.isfile(stem + ".png"):
        return stem + ".png"
    return path


def _preferred_format(formats: list[str], kind: str) -> str:
    """Best file format among a journal's accepted ones for *kind* of artwork.

    Vector PDF/EPS for line art when accepted (resolution-independent), else
    TIFF, PNG, JPEG (photographs only).
    """
    if not formats:
        return "png"
    order = ["PDF", "EPS", "TIFF", "PNG"] if kind == "line" else ["TIFF", "PNG", "PDF", "EPS"]
    if kind == "halftone":
        order.append("JPEG")
    for name in order:
        if name in formats:
            return _FORMAT_EXT[name]
    return "png"
