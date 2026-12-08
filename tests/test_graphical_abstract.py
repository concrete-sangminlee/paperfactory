"""pipe-12: a graphical abstract can be built without PaperBanana and is checked for real."""

import os

import matplotlib

matplotlib.use("Agg")
import pytest
from matplotlib.figure import Figure
from PIL import Image

from utils.graphical_abstract import make_graphical_abstract, minimum_size
from utils.quality_checker import check_paper
from utils.submission_utils import generate_cover_letter, submission_checklist


def _figure(path):
    fig = Figure(figsize=(3, 2))
    ax = fig.subplots()
    ax.plot([0, 1, 2], [0, 1, 4])
    fig.savefig(path, dpi=100)
    return str(path)


def test_jbe_minimum_size_is_parsed():
    assert minimum_size("jbe") == (1328, 531)
    assert minimum_size("jweia") is None
    assert minimum_size(None) is None


def test_make_graphical_abstract_meets_jbe_minimum(tmp_path):
    figs = [_figure(tmp_path / f"f{i}.png") for i in range(2)]
    out = make_graphical_abstract(
        figs, ["RF predicts peak Cp with R2 = 0.94", "22% lower RMSE"], "jbe",
        str(tmp_path / "ga" / "graphical_abstract.png"), title="Peak wind pressure",
    )  # fmt: skip
    with Image.open(out) as img:
        width, height = img.size
    assert width >= 1328 and height >= 531 and width > height


def test_text_only_and_figure_only(tmp_path):
    assert os.path.isfile(
        make_graphical_abstract([], ["One finding"], None, str(tmp_path / "a.png"))
    )
    fig = _figure(tmp_path / "f.png")
    assert os.path.isfile(make_graphical_abstract([fig], [], "jweia", str(tmp_path / "b.png")))


def test_invalid_inputs(tmp_path):
    with pytest.raises(ValueError, match="at least one"):
        make_graphical_abstract([], [], None, str(tmp_path / "x.png"))
    with pytest.raises(ValueError, match="not found"):
        make_graphical_abstract([str(tmp_path / "nope.png")], ["x"], None, str(tmp_path / "x.png"))


def test_too_small_image_fails_the_jbe_check(tmp_path):
    small = tmp_path / "small.png"
    Image.new("RGB", (600, 300), "white").save(small)
    result = check_paper({"graphical_abstract": str(small)}, "jbe")
    check = next(c for c in result["checks"] if c["name"] == "graphical_abstract")
    assert not check["passed"] and "minimum" in check["message"]


@pytest.mark.parametrize("value", ["outputs/figures/does_not_exist.png", True])
def test_missing_file_is_not_accepted_or_claimed(value):
    paper = {"title": "T", "abstract": "A.", "authors": "A", "graphical_abstract": value}
    items = submission_checklist(paper, "jweia")["items"]
    assert not next(i for i in items if i["check"] == "graphical_abstract")["passed"]
    with pytest.warns(UserWarning):
        letter = generate_cover_letter({**paper, "abstract": ""}, "jweia")
    assert "graphical abstract is provided" not in letter


def test_real_file_is_accepted_and_claimed(tmp_path):
    fig = _figure(tmp_path / "f.png")
    ga = make_graphical_abstract([fig], ["Finding"], "jweia", str(tmp_path / "ga.png"))
    paper = {
        "title": "T",
        "abstract": "Results show 0.9.",
        "authors": "A",
        "graphical_abstract": ga,
    }
    items = submission_checklist(paper, "jweia")["items"]
    assert next(i for i in items if i["check"] == "graphical_abstract")["passed"]
    assert "graphical abstract is provided" in generate_cover_letter(paper, "jweia")
