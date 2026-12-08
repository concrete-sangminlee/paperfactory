"""Standardized figure styling for PaperFactory research outputs."""

import os

import matplotlib.pyplot as plt

FIGURES_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "figures"
)


def luminance(color: str) -> float:
    """Grayscale luminance (0 = black, 255 = white) of a ``#rrggbb`` colour."""
    h = color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return 0.299 * r + 0.587 * g + 0.114 * b


_PALETTES = {
    # B&W print safe: distinct hues *and* distinct grey levels.  In grayscale the
    # first four colours are >= 50/255 apart and all eight >= 20/255 apart
    # (tested); pair them with ``get_styles()`` linestyles/markers when more than
    # four series share one plot.
    "default": [
        "#0b3d91",  # dark blue   (L =  56)
        "#e69f00",  # orange      (L = 162)
        "#2ca02c",  # green       (L = 112)
        "#000000",  # black       (L =   0)
        "#7b3294",  # purple      (L =  83)
        "#4f9fd9",  # sky blue    (L = 142)
        "#f09bc0",  # pink        (L = 185)
        "#67000d",  # dark red    (L =  32)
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


def get_figsize(size: str = "single") -> tuple[float, float]:
    """Return (width, height) in inches for standard figure sizes."""
    if size not in _FIGSIZES:
        raise ValueError(f"Unknown size '{size}'. Choose from: {list(_FIGSIZES.keys())}")
    return _FIGSIZES[size]


def save_figure(
    fig, name: str, output_dir: str = None, fmt: str = "png", close: bool = True
) -> str:
    """Save figure with standard settings (DPI=300, tight bbox, white background).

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
        File format / extension, with or without a leading dot.
    close : bool
        Close the figure in pyplot after saving (default True) so that scripts
        generating many figures do not leak memory.  The Figure object stays
        usable, e.g. ``fig.savefig(...)`` in another format still works.

    Returns
    -------
    str
        The saved file path.
    """
    if output_dir is None:
        output_dir = FIGURES_DIR
    fmt = str(fmt).strip().lstrip(".").lower() or "png"
    filename = name if name.lower().endswith(f".{fmt}") else f"{name}.{fmt}"
    # normpath: names like "sub/dir/fig" must not yield mixed separators on Windows
    path = os.path.normpath(os.path.join(output_dir, filename))
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    try:
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white", format=fmt)
    finally:
        if close:
            plt.close(fig)
    return path
