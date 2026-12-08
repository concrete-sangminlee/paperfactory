"""ana-10: the default palette is documented as B&W print safe, so it must be."""

import itertools

import matplotlib

matplotlib.use("Agg")

import pytest

from utils.figure_utils import get_colors, get_styles, luminance


def test_luminance_reference_values():
    assert luminance("#000000") == 0
    assert luminance("#ffffff") == pytest.approx(255)
    # The old tab10 pair that collapsed to the same grey (100 vs 92).
    assert abs(luminance("#1f77b4") - luminance("#d62728")) < 10


def test_first_four_default_colors_far_apart_in_grayscale():
    levels = [luminance(c) for c in get_colors()[:4]]
    assert min(abs(a - b) for a, b in itertools.combinations(levels, 2)) >= 45


def test_all_default_colors_distinct_in_grayscale():
    levels = [luminance(c) for c in get_colors()]
    assert min(abs(a - b) for a, b in itertools.combinations(levels, 2)) >= 18
    # Consecutive series (the usual 2-3 line plot) are clearly separated.
    assert all(abs(a - b) >= 40 for a, b in itertools.pairwise(levels))


def test_default_colors_visible_on_white_paper():
    assert all(luminance(c) <= 200 for c in get_colors())


def test_get_styles_pairs_colors_with_dashes_and_markers():
    styles = get_styles(8)
    assert len(styles) == 8
    assert [s["color"] for s in styles] == get_colors()
    assert len({str(s["linestyle"]) for s in styles[:7]}) == 7
    assert len({s["marker"] for s in styles}) == 8
    assert get_styles(10)[8] == styles[0]
    assert get_styles(0) == []


def test_get_styles_usable_with_plot():
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    for i, style in enumerate(get_styles(3)):
        ax.plot([0, 1], [i, i + 1], **style)
    assert len(ax.lines) == 3
    plt.close(fig)
