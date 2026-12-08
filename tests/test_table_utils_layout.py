"""ana-11: journal table rules (booktabs, caption above) and no overflowing cells."""

import matplotlib

matplotlib.use("Agg")

import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from utils.table_utils import (
    create_table_figure,
    format_mean_std,
    format_number,
    format_p_value,
    layout_table,
)


def _render(monkeypatch, tmp_path, *args, **kwargs):
    captured = []
    original = Figure.savefig

    def spy(self, *a, **k):
        captured.append(self)
        return original(self, *a, **k)

    monkeypatch.setattr(Figure, "savefig", spy)
    path = create_table_figure(*args, output_dir=str(tmp_path), **kwargs)
    fig = captured[-1]
    FigureCanvasAgg(fig).draw()
    return path, fig


def _realistic():
    headers = ["Model", "Feature set", "R2", "RMSE (kPa)", "MAE (kPa)", "Training time (s)", "Note"]
    rows = []
    for i in range(12):
        rows.append(
            [
                f"Gradient boosting regressor variant {i}",
                "Statistical, spectral and spatial-directional features of the record",
                format_mean_std(0.93 + i / 1000, 0.0123),
                format_mean_std(0.1946 + i / 100, 0.0071),
                format_mean_std(0.1268, 0.0042),
                format_number(1234.5 + i, 1),
                "Hyper-parameters tuned with nested grid search over 5 folds",
            ]
        )
    return headers, rows


def test_realistic_table_has_no_overflowing_cell(monkeypatch, tmp_path):
    headers, rows = _realistic()
    _path, fig = _render(monkeypatch, tmp_path, headers, rows, caption="Table 2. Results.")
    renderer = fig.canvas.get_renderer()
    table = fig.axes[0].tables[0]
    fig_box = fig.bbox
    overflow = []
    for (r, c), cell in table.get_celld().items():
        cell_box = cell.get_window_extent(renderer)
        text_box = cell.get_text().get_window_extent(renderer)
        if text_box.width > cell_box.width + 1 or text_box.height > cell_box.height + 1:
            overflow.append((r, c, text_box.width / cell_box.width))
        assert fig_box.x0 - 1 <= cell_box.x0 and cell_box.x1 <= fig_box.x1 + 1
    assert overflow == []
    assert fig.get_figwidth() <= 7.0 + 0.2


def test_booktabs_rules_no_shading(monkeypatch, tmp_path):
    headers, rows = _realistic()
    _path, fig = _render(monkeypatch, tmp_path, headers, rows[:3])
    cells = fig.axes[0].tables[0].get_celld()
    for (r, _c), cell in cells.items():
        assert matplotlib.colors.to_hex(cell.get_facecolor()) == "#ffffff"
        edges = cell.visible_edges
        assert "L" not in edges and "R" not in edges  # no vertical rules
        if r == 0:
            assert edges == "TB"
        elif r == 3:
            assert edges == "B"
        else:
            assert edges in ("", "open")


def test_caption_is_above_by_default(monkeypatch, tmp_path):
    _path, fig = _render(monkeypatch, tmp_path, ["A", "B"], [["1", "2"]], caption="Table 1. X.")
    renderer = fig.canvas.get_renderer()
    caption = fig.texts[0].get_window_extent(renderer)
    table_box = fig.axes[0].tables[0].get_window_extent(renderer)
    assert caption.y0 >= table_box.y1 - 1
    _path, fig = _render(
        monkeypatch, tmp_path, ["A"], [["1"]], caption="Table 1. X.", caption_position="below"
    )
    renderer = fig.canvas.get_renderer()
    assert fig.texts[0].get_window_extent(renderer).y1 <= (
        fig.axes[0].tables[0].get_window_extent(renderer).y0 + 1
    )


def test_invalid_caption_position(tmp_path):
    with pytest.raises(ValueError, match="caption_position"):
        create_table_figure(["A"], [["1"]], caption_position="left", output_dir=str(tmp_path))


def test_layout_wraps_long_text_and_grows_rows():
    long = "a very long descriptive cell text that cannot possibly fit on a single line " * 2
    layout = layout_table(["Name", "Description"], [["x", long]], max_width=4.0)
    assert sum(layout["col_widths"]) <= 4.0 * 72 + 0.5
    assert "\n" in layout["rows"][0][1]
    assert layout["row_heights"][1] > layout["row_heights"][0]


def test_small_values_never_print_as_zero():
    assert format_mean_std(0.00012, 0.00003) == "0.00012 ± 0.00003"
    assert format_number(3.2e-6, sig_figs=2) == "0.0000032"
    assert format_number(3.2e-6) == "0.0000"  # default unchanged
    assert format_p_value(3e-7) == "p < 0.0001"
    assert format_p_value(0.0123) == "p = 0.012"
    assert format_p_value(0.0004) == "p = 0.0004"
    assert format_p_value(float("nan")) == "p = N/A"
