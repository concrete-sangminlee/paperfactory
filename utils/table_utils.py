"""Standardized academic table generation for PaperFactory."""

import csv
import math
import os
import re

import matplotlib

matplotlib.use("Agg")
from matplotlib.cbook import is_math_text
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties

from utils.body_text import parse_inline, plain_text
from utils.math_render import latex_to_text, mathtext_source

TABLES_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "data"
)

_NUMBER_RE = re.compile(r"[-+]?(?:\d[\d,]*(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")

_LINE_SPACING = 1.25
_PAD_PT = 8.0
_VPAD_PT = 5.0
_RULE_WIDTH = 0.8
_MIN_FONT = 7.0
_MARGIN_PT = 4.0
_MATH_FONT = "dejavuserif"


def create_table_figure(
    headers: list,
    rows: list,
    caption: str = "",
    col_widths: list = None,
    highlight_best: str = None,
    highlight_col: int = None,
    output_dir: str = None,
    name: str = "table",
    caption_position: str = "above",
    font_size: float = 9.0,
    max_width: float = 7.0,
) -> str:
    """Render a table as a journal-style (booktabs) figure image.

    The table follows the rules shared by the supported journals' guidelines
    (``figures_tables.table_rules`` / ``caption_position_table``): horizontal
    rules only (top, below the header, bottom), no vertical rules, no shading,
    serif font, caption above.  Column widths come from the measured text
    extents; long cells are word-wrapped so that the table fits ``max_width``
    inches (7.0 = double column) and row heights grow with the wrapped lines,
    so realistic tables (many rows, long text) do not overflow their cells.

    Manuscript tables should stay editable: put them in ``paper_content["tables"]``
    (exported as real Word/LaTeX tables); use this image only for slides,
    supplements or graphical abstracts.  Cells and caption accept the inline
    markup of :mod:`utils.body_text` (``$math$``, ``*italic*``, ``m^{2}``).

    Parameters
    ----------
    headers : list[str]
        Column header labels.
    rows : list[list[str]]
        Table data rows.
    caption : str
        Table caption (above the table by default).
    col_widths : list[float], optional
        Relative column widths.  Auto-calculated from the text if None.
    highlight_best : str, optional
        "max" or "min" — highlight (bold) the best value in highlight_col.
    highlight_col : int, optional
        Column index (0-based) to apply highlight_best.
    output_dir : str, optional
        Directory for output. Defaults to outputs/data/.
    name : str
        Filename stem (without extension).
    caption_position : str
        "above" (all supported journals) or "below".
    font_size : float
        Body font size in points (shrunk, down to 7 pt, only when the unbreakable
        content cannot fit ``max_width`` otherwise).
    max_width : float
        Maximum table width in inches.

    Returns
    -------
    str
        Path to saved PNG file.
    """
    if output_dir is None:
        output_dir = TABLES_DIR

    n_cols = len(headers)
    if n_cols == 0:
        raise ValueError("headers must not be empty")
    rows = _normalize_rows(rows, n_cols)
    n_rows = len(rows)
    headers = ["" if h is None else str(h) for h in headers]

    if col_widths is not None and len(col_widths) != n_cols:
        raise ValueError(f"col_widths has {len(col_widths)} entries but there are {n_cols} columns")
    if caption_position not in ("above", "below"):
        raise ValueError(f"caption_position must be 'above' or 'below', got {caption_position!r}")

    mode = None
    if highlight_best and highlight_col is not None:
        mode = str(highlight_best).strip().lower()
        if mode not in ("max", "min"):
            raise ValueError(f"highlight_best must be 'max' or 'min', got {highlight_best!r}")
        if not -n_cols <= highlight_col < n_cols:
            raise ValueError(f"highlight_col {highlight_col} is out of range for {n_cols} columns")
        highlight_col %= n_cols

    os.makedirs(output_dir, exist_ok=True)

    marked_rows = [[_mathtext(cell) for cell in row] for row in rows]
    layout = layout_table(
        [_mathtext(h) for h in headers], marked_rows, col_widths, font_size, max_width
    )
    rows = [[plain_text(cell) for cell in row] for row in rows]
    fs = layout["font_size"]
    widths_pt, heights_pt = layout["col_widths"], layout["row_heights"]
    if not n_rows:
        heights_pt = heights_pt[:1]
    table_w, table_h = sum(widths_pt), sum(heights_pt)

    caption_lines = _wrap_text(_mathtext(str(caption)), table_w, fs) if caption else []
    caption_h = (len(caption_lines) * fs * _LINE_SPACING + fs * 0.6) if caption_lines else 0.0
    fig_w_pt = table_w + 2 * _MARGIN_PT
    fig_h_pt = table_h + caption_h + 2 * _MARGIN_PT

    fig = Figure(figsize=(fig_w_pt / 72.0, fig_h_pt / 72.0))
    table_bottom = _MARGIN_PT + (caption_h if caption_position == "below" else 0.0)
    ax = fig.add_axes(
        [
            _MARGIN_PT / fig_w_pt,
            table_bottom / fig_h_pt,
            table_w / fig_w_pt,
            table_h / fig_h_pt,
        ]
    )
    ax.axis("off")

    if n_rows:
        table = ax.table(
            cellText=layout["rows"],
            colLabels=layout["headers"],
            colWidths=[w / table_w for w in widths_pt],
            cellLoc="center",
            bbox=[0, 0, 1, 1],
        )
    else:
        table = ax.table(
            cellText=[layout["headers"]],
            colWidths=[w / table_w for w in widths_pt],
            cellLoc="center",
            bbox=[0, 0, 1, 1],
        )
    table.auto_set_font_size(False)
    table.set_fontsize(fs)

    last = len(heights_pt) - 1
    numeric_cols = _numeric_columns(rows, n_cols)
    for (r, c), cell in table.get_celld().items():
        cell.set_height(heights_pt[r] / table_h)
        cell.set_facecolor("white")
        cell.set_edgecolor("black")
        cell.PAD = (_PAD_PT / 2) / widths_pt[c]
        edges = ("T" if r == 0 else "") + ("B" if (r == 0 and n_rows) or r == last else "")
        cell.visible_edges = edges or "open"
        cell.set_linewidth(_RULE_WIDTH)
        cell.set_text_props(
            fontsize=fs,
            family="serif",
            math_fontfamily=_MATH_FONT,
            color="black",
            multialignment="center",
        )
        if r == 0 and n_rows:
            cell.set_text_props(fontweight="bold")
        if not numeric_cols[c]:
            cell._loc = "left"
            cell.set_text_props(horizontalalignment="left", multialignment="left")

    if mode:
        for i in _best_row_indices(rows, highlight_col, mode):
            table[i + 1, highlight_col].set_text_props(fontweight="bold")

    if caption_lines:
        top = fig_h_pt - _MARGIN_PT if caption_position == "above" else _MARGIN_PT + caption_h
        fig.text(
            _MARGIN_PT / fig_w_pt,
            top / fig_h_pt,
            "\n".join(caption_lines),
            ha="left",
            va="top",
            fontsize=fs,
            family="serif",
            math_fontfamily=_MATH_FONT,
            linespacing=_LINE_SPACING,
        )

    path = os.path.join(output_dir, f"{name}.png")
    fig.savefig(path, dpi=300, facecolor="white")
    return path


def _font(size: float) -> FontProperties:
    return FontProperties(family="serif", size=size, math_fontfamily=_MATH_FONT)


def _mathtext(text: str) -> str:
    """matplotlib text for a marked-up string: styles and math as ``$...$`` words.

    Every ``$...$`` piece is free of spaces, so word wrapping never splits one.
    Math that mathtext cannot typeset, and styled words with characters outside
    its fonts, stay readable text.
    """
    out = []
    for item in parse_inline(text):
        if item.kind == "math":
            piece = "$" + re.sub(r"\s+", "{}", mathtext_source(item.text, display=False)) + "$"
            try:
                text_width(piece)
            except ValueError:
                piece = latex_to_text(item.text).replace("$", r"\$")
            out.append(piece)
            continue
        face = "mathbf" if "b" in item.style else "mathit" if "i" in item.style else "mathrm"
        script = "^" if "sup" in item.style else "_" if "sub" in item.style else ""
        for word in re.split(r"(\s+)", item.text):
            if item.style and re.fullmatch(r"[A-Za-z0-9.,:;()+*/='-]+", word):
                if not script:
                    word = word.replace("-", rf"}}\text{{-}}\{face}{{")
                out.append(f"${script}{{\\{face}{{{word}}}}}$")
            else:
                out.append(word.replace("$", r"\$"))
    return "".join(out)


_RENDERER = None


def text_width(text: str, size: float = 9.0) -> float:
    """Rendered width of single-line ``text`` in points (serif font, ``size`` pt).

    ``$...$`` is measured as mathtext, as matplotlib draws it.
    """
    global _RENDERER
    if not text:
        return 0.0
    if _RENDERER is None:
        from matplotlib.backends.backend_agg import RendererAgg

        _RENDERER = RendererAgg(10, 10, 72)
    is_math = bool(is_math_text(text))
    if not is_math:
        text = text.replace(r"\$", "$")
    width, _h, _d = _RENDERER.get_text_width_height_descent(text, _font(size), ismath=is_math)
    return float(width)


def _wrap_text(text: str, width_pt: float, size: float) -> list:
    """Greedy word wrap of ``text`` to ``width_pt`` points (explicit newlines kept)."""
    lines = []
    for paragraph in str(text).split("\n"):
        words = paragraph.split()
        if not words:
            lines.append("")
            continue
        line = words[0]
        for word in words[1:]:
            candidate = f"{line} {word}"
            if text_width(candidate, size) <= width_pt:
                line = candidate
            else:
                lines.append(line)
                line = word
        lines.append(line)
    return lines


def _line_width(cell: str, size: float) -> float:
    return max((text_width(line, size) for line in cell.split("\n")), default=0.0)


def _is_numeric_cell(cell: str) -> bool:
    """Numbers such as "0.93 ± 0.01" or "1,234.5" must never be split over lines."""
    return bool(cell.strip()) and not re.search(r"[^\W\d_]{2,}", cell)


def _word_width(cell: str, size: float) -> float:
    if _is_numeric_cell(cell):
        return _line_width(cell, size)
    return max((text_width(word, size) for word in cell.split()), default=0.0)


def layout_table(
    headers: list,
    rows: list,
    col_widths: list = None,
    font_size: float = 9.0,
    max_width: float = 7.0,
) -> dict:
    """Column widths, wrapped cell text and row heights (in points) for a table.

    Returns ``{"font_size", "col_widths", "row_heights", "headers", "rows"}``;
    ``row_heights[0]`` is the header row.  Every wrapped line fits its column
    (only a single word wider than the whole ``max_width`` could not).
    """
    n_cols = len(headers)
    cells = [["" if h is None else str(h) for h in headers]]
    cells += [["" if v is None else str(v) for v in row] for row in rows]
    limit = max_width * 72.0
    fs = float(font_size)
    while True:
        natural = [max(_line_width(r[c], fs) for r in cells) + _PAD_PT for c in range(n_cols)]
        minimum = [max(_word_width(r[c], fs) for r in cells) + _PAD_PT for c in range(n_cols)]
        if sum(minimum) <= limit or fs <= _MIN_FONT:
            break
        fs = max(_MIN_FONT, fs - 0.5)

    target = min(sum(natural), limit)
    if col_widths is not None:
        total = float(sum(col_widths)) or 1.0
        widths = [max(minimum[c], target * col_widths[c] / total) for c in range(n_cols)]
    elif sum(natural) <= limit:
        widths = natural
    else:
        widths = _fill_widths(natural, minimum, limit)

    wrapped = [
        [
            row[c]
            if _is_numeric_cell(row[c])
            else "\n".join(_wrap_text(row[c], widths[c] - _PAD_PT + 0.01, fs))
            for c in range(n_cols)
        ]
        for row in cells
    ]
    heights = [
        max(cell.count("\n") + 1 for cell in row) * fs * _LINE_SPACING + _VPAD_PT for row in wrapped
    ]
    return {
        "font_size": fs,
        "col_widths": widths,
        "row_heights": heights,
        "headers": wrapped[0],
        "rows": wrapped[1:],
    }


def _fill_widths(natural: list, minimum: list, limit: float) -> list:
    """Share ``limit`` points between columns like an HTML auto table layout.

    Columns whose natural (unwrapped) width fits a fair share of the remaining
    space keep it, so short labels such as "Model 3" never wrap; the rest of the
    width goes to the long columns in proportion to their natural width.
    """
    n = len(natural)
    widths = [None] * n
    remaining, open_cols = limit, list(range(n))
    while open_cols:
        share = remaining / len(open_cols)
        fixed = [c for c in open_cols if natural[c] <= share]
        if not fixed:
            break
        for c in fixed:
            widths[c] = natural[c]
            remaining -= natural[c]
        open_cols = [c for c in open_cols if c not in fixed]
    if open_cols:
        total = sum(natural[c] for c in open_cols) or 1.0
        for c in open_cols:
            widths[c] = remaining * natural[c] / total
        short = sum(max(minimum[c] - widths[c], 0.0) for c in open_cols)
        if short:
            for c in open_cols:
                widths[c] = max(widths[c], minimum[c])
            excess = sum(widths) - limit
            donors = sorted(open_cols, key=lambda c: widths[c] - minimum[c], reverse=True)
            for c in donors:
                if excess <= 0:
                    break
                give = min(widths[c] - minimum[c], excess)
                widths[c] -= give
                excess -= give
    return widths


def _numeric_columns(rows: list, n_cols: int) -> list:
    """True for columns whose non-empty body cells are all numbers."""
    flags = []
    for c in range(n_cols):
        cells = [str(r[c]).strip() for r in rows if c < len(r) and str(r[c]).strip()]
        flags.append(bool(cells) and all(_is_numeric_cell(v) for v in cells))
    return flags


def _normalize_rows(rows: list, n_cols: int) -> list:
    """Convert cells to strings and pad short rows to ``n_cols`` cells."""
    normalized = []
    for i, row in enumerate(rows or []):
        cells = ["" if c is None else str(c) for c in row]
        if len(cells) > n_cols:
            raise ValueError(f"Row {i} has {len(cells)} cells but there are {n_cols} headers")
        normalized.append(cells + [""] * (n_cols - len(cells)))
    return normalized


def _parse_number(cell) -> float:
    """Return the leading finite number in a cell, or None if there is none."""
    text = str(cell).strip().replace("−", "-")
    match = _NUMBER_RE.match(text)
    if not match:
        return None
    try:
        value = float(match.group().replace(",", ""))
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _best_row_indices(rows: list, col: int, mode: str) -> list:
    values = [(i, _parse_number(row[col])) for i, row in enumerate(rows)]
    values = [(i, v) for i, v in values if v is not None]
    if not values:
        return []
    best = max(v for _, v in values) if mode == "max" else min(v for _, v in values)
    return [i for i, v in values if v == best]


def save_table_csv(
    headers: list,
    rows: list,
    name: str = "table",
    output_dir: str = None,
) -> str:
    """Save table data as a CSV file.

    Returns
    -------
    str
        Path to saved CSV file.
    """
    if output_dir is None:
        output_dir = TABLES_DIR
    os.makedirs(output_dir, exist_ok=True)

    path = os.path.join(output_dir, f"{name}.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)
    return path


def _format_value(value, decimals: int, thousands: bool) -> str:
    if value is None:
        return "N/A"
    value = float(value)
    if math.isnan(value):
        return "N/A"
    if math.isinf(value):
        return "∞" if value > 0 else "-∞"
    text = f"{value:,.{decimals}f}" if thousands else f"{value:.{decimals}f}"
    if text.startswith("-") and float(text[1:].replace(",", "")) == 0:
        text = text[1:]
    return text


def _decimals_for(value, decimals: int, sig_figs: int) -> int:
    """``decimals``, raised so that a non-zero ``value`` keeps ``sig_figs`` digits."""
    try:
        v = abs(float(value))
    except (TypeError, ValueError):
        return decimals
    if not math.isfinite(v) or v == 0:
        return decimals
    needed = sig_figs - 1 - math.floor(math.log10(v))
    return max(decimals, needed)


def format_number(value: float, decimals: int = 4, sig_figs: int = None) -> str:
    """Format a number for table display.

    Thousands separators are used for magnitudes of 1,000 or more (including
    values that round up to 1,000), negative zero is printed without a sign and
    NaN/None as "N/A".  With ``sig_figs``, small non-zero values keep that many
    significant digits instead of rounding to zero (``format_number(3.2e-6,
    sig_figs=2)`` -> ``"0.0000032"``).
    """
    if sig_figs:
        decimals = _decimals_for(value, decimals, int(sig_figs))
    return _format_value(value, decimals, thousands=True)


def format_mean_std(mean: float, std: float, decimals: int = 4) -> str:
    """Format mean ± std for table display.

    A non-zero standard deviation never prints as zero: the number of decimals
    is raised until it shows one significant digit (``format_mean_std(0.00012,
    0.00003)`` -> ``"0.00012 ± 0.00003"``).
    """
    try:
        nonzero_std = std is not None and math.isfinite(float(std)) and float(std) != 0
    except (TypeError, ValueError):
        nonzero_std = False
    if nonzero_std:
        decimals = _decimals_for(std, decimals, 1)
    return f"{_format_value(mean, decimals, False)} ± {_format_value(std, decimals, False)}"


def format_p_value(p: float, threshold: float = 0.0001, decimals: int = 3) -> str:
    """Format a p-value: ``"p < 0.0001"`` below ``threshold``, else ``"p = 0.012"``.

    Values that would round to zero are never printed as ``p = 0.000``.
    """
    if p is None:
        return "p = N/A"
    p = float(p)
    if math.isnan(p):
        return "p = N/A"
    if p < threshold:
        return f"p < {_format_value(threshold, _decimals_for(threshold, 0, 1), False)}"
    digits = _decimals_for(p, decimals, 1)
    text = _format_value(p, digits, False)
    while p < 0.05 <= float(text) and digits < 8:
        digits += 1
        text = _format_value(p, digits, False)
    return f"p = {text}"
