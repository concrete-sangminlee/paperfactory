"""Compose a graphical abstract from result figures and a short text panel.

A fallback for when PaperBanana is not connected, or when the journal forbids
AI-generated artwork (JBE): the image is built with matplotlib only, from the
paper's own figure files, in the landscape aspect of Elsevier graphical
abstracts and at least the journal's minimum pixel size (JBE: 531 x 1328 px).

    from utils.graphical_abstract import make_graphical_abstract

    path = make_graphical_abstract(
        ["outputs/figures/fig_3.png", "outputs/figures/fig_5.png"],
        ["RF predicts peak Cp with R2 = 0.94", "22% lower RMSE than peak-factor method"],
        "jbe",
        "outputs/figures/graphical_abstract.png",
    )
    paper_content["graphical_abstract"] = path
"""

from __future__ import annotations

import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
from matplotlib.figure import Figure

#: Default output size (pixels): Elsevier's recommended 13 x 5 cm at 300 dpi.
DEFAULT_SIZE = (1535, 591)
DPI = 300
MAX_FIGURES = 3


def minimum_size(journal_key: str | None) -> tuple[int, int] | None:
    """``(width, height)`` in pixels from the guideline's ``graphical_abstract_note``.

    The note's "531 x 1328 pixels" (height x width, Elsevier convention) is read
    as a landscape minimum: the larger number is the width.
    """
    if not journal_key:
        return None
    from utils.guidelines import load_guideline

    ms = load_guideline(journal_key).get("manuscript_structure") or {}
    note = str(ms.get("graphical_abstract_note") or "")
    m = re.search(r"(\d{3,5})\s*[x×]\s*(\d{3,5})\s*pixels", note, re.IGNORECASE)
    if not m:
        return None
    a, b = int(m.group(1)), int(m.group(2))
    return max(a, b), min(a, b)


def make_graphical_abstract(
    figure_paths: list,
    text_lines: list,
    journal_key: str | None = None,
    out_path: str = "outputs/figures/graphical_abstract.png",
    title: str = "",
    size: tuple[int, int] | None = None,
) -> str:
    """Compose a landscape graphical abstract and return its path.

    Parameters
    ----------
    figure_paths : list[str]
        Up to three existing result-figure images (PNG/JPG), shown side by side.
    text_lines : list[str]
        Key findings for the text panel on the left (2-4 short lines).
    journal_key : str, optional
        Journal whose minimum pixel size (``graphical_abstract_note``) must be
        met; the result is checked with ``check_paper``'s own rule.
    out_path : str
        Output PNG path (directories are created).
    title : str
        Optional heading of the text panel.
    size : (width, height), optional
        Pixel size; defaults to 1535 x 591 (13 x 5 cm at 300 dpi), enlarged to
        the journal minimum when needed.

    Raises
    ------
    ValueError
        No figure and no text, or a missing / unreadable figure file.
    """
    figure_paths = [str(p) for p in (figure_paths or [])][:MAX_FIGURES]
    text_lines = [str(t).strip() for t in (text_lines or []) if str(t).strip()]
    if not figure_paths and not text_lines:
        raise ValueError("Give at least one figure file or one line of text")
    missing = [p for p in figure_paths if not os.path.isfile(p)]
    if missing:
        raise ValueError(f"Figure file(s) not found: {', '.join(missing)}")

    width, height = size or DEFAULT_SIZE
    need = minimum_size(journal_key)
    if need:
        scale = max(need[0] / width, need[1] / height, 1.0)
        width, height = int(round(width * scale)) + 1, int(round(height * scale)) + 1

    fig = Figure(figsize=(width / DPI, height / DPI), dpi=DPI, facecolor="white")
    n_fig = len(figure_paths)
    text_share = 0.34 if text_lines or title else 0.0
    if not n_fig:
        text_share = 1.0
    margin = 0.02
    if text_share:
        ax = fig.add_axes([margin, margin, text_share - 2 * margin, 1 - 2 * margin])
        ax.axis("off")
        from utils.table_utils import _wrap_text

        # Wrap by measured text width so that nothing runs into the figures.
        panel_pt = (text_share - 2 * margin) * width / DPI * 72.0
        font = 6.0
        title_font = 7.0
        bullets = []
        for line in text_lines:
            wrapped = _wrap_text(line, panel_pt - font, font)
            bullets.append("• " + "\n   ".join(wrapped))
        if title:
            ax.text(
                0.0,
                0.56 if bullets else 0.5,
                # Bold glyphs are ~10 % wider than the regular ones _wrap_text measures.
                "\n".join(_wrap_text(title, panel_pt * 0.88, title_font)),
                ha="left",
                va="bottom" if bullets else "center",
                fontsize=title_font,
                fontweight="bold",
                family="serif",
                linespacing=1.15,
                transform=ax.transAxes,
            )
        if bullets:
            ax.text(
                0.0,
                0.50 if title else 0.5,
                "\n\n".join(bullets),
                ha="left",
                va="top" if title else "center",
                fontsize=font,
                family="serif",
                linespacing=1.2,
                transform=ax.transAxes,
            )
    if n_fig:
        images = []
        for path in figure_paths:
            try:
                images.append(mpimg.imread(path))
            except Exception as exc:  # noqa: BLE001 - unreadable image
                raise ValueError(f"Cannot read figure {path}: {exc}") from None
        # Panels keep their aspect ratio and share one height, as large as the
        # area allows, so the figures fill the space instead of floating in it.
        gap = 0.015 * width
        area_w = (1 - text_share - margin) * width - gap * (n_fig - 1)
        area_h = (1 - 2 * margin) * height
        ratios = [im.shape[1] / im.shape[0] for im in images]
        panel_h = min(area_h, area_w / sum(ratios))
        used_w = panel_h * sum(ratios) + gap * (n_fig - 1)
        x = text_share * width + ((1 - text_share - margin) * width - used_w) / 2
        y = (height - panel_h) / 2
        for image, ratio in zip(images, ratios, strict=True):
            panel_w = panel_h * ratio
            ax = fig.add_axes([x / width, y / height, panel_w / width, panel_h / height])
            ax.imshow(image, interpolation="lanczos")
            ax.axis("off")
            x += panel_w + gap

    directory = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(directory, exist_ok=True)
    fig.savefig(out_path, dpi=DPI, facecolor="white")

    if journal_key:
        from utils.guidelines import load_guideline
        from utils.quality_checker import graphical_abstract_status

        ok, message = graphical_abstract_status(
            {"graphical_abstract": out_path}, load_guideline(journal_key)
        )
        if not ok:
            raise ValueError(f"Graphical abstract does not meet {journal_key}: {message}")
    return out_path
