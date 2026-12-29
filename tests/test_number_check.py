"""Do the numbers of a manuscript agree with each other and with its result files?"""

import json
import shutil
from io import BytesIO
from pathlib import Path

import pytest
from _paper_fixtures import figure_files, passing_paper

import cli
from utils.ai_reviewer import review_paper
from utils.claim_evidence import (
    _pointer,
    review_claims,
    review_uploaded_claims,
    suggest_claims,
)
from utils.evidence_bundle import build_evidence_zip, verify_evidence_zip
from utils.number_check import check_numbers, result_numbers
from utils.quality_checker import check_paper
from utils.submission_utils import generate_cover_letter, submission_checklist
from utils.table_check import plain, printed_numbers

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
MANUSCRIPTS = {
    "sample": EXAMPLES / "sample_paper.json",
    "tpu": EXAMPLES / "demo_tpu_ml/paper/paper_content.json",
    "seismic": EXAMPLES / "demo_seismic_dl/paper/paper_content.json",
    "korean": EXAMPLES / "demo_ksce_kr/paper/paper_content.json",
    "concrete": EXAMPLES / "measured_concrete/results/paper_content.json",
    "nile": EXAMPLES / "measured_nile/results/paper_content.json",
}


def _load(name):
    return json.loads(MANUSCRIPTS[name].read_text(encoding="utf-8"))


def _paper(text="", headers=None, rows=None, caption="Table 1. Results.", **fields):
    tables = [{"caption": caption, "headers": headers, "rows": rows}] if headers else []
    return {"sections": [{"heading": "Results", "content": text}], "tables": tables, **fields}


def _found(paper, severity="warning"):
    return [i["code"] for i in check_numbers(paper)["issues"] if i["severity"] == severity]


@pytest.mark.parametrize("name", MANUSCRIPTS)
def test_bundled_manuscripts_have_no_findings(name):
    report = check_numbers(_load(name))
    assert report["issues"] == []
    assert report["checked"]


INJECTED = [
    ("tpu", "/abstract", "RMSE = 0.195)", "RMSE = 0.159)", {"untraced", "text_table"}),
    ("tpu", "/abstract", "by 41% relative", "by 47% relative", {"percent_change"}),
    ("tpu", "/highlights/1", "0.938", "0.983", {"text_table"}),
    ("tpu", "MAE = 0.1268", "MAE = 0.1268", "MAE = 0.1286", {"untraced", "text_table"}),
    ("tpu", "smallest for RF", "RF (0.0157)", "RF (0.0175)", {"text_table"}),
    ("tpu", "by 21.8% relative", "by 21.8%", "by 28.7%", {"percent_change"}),
    ("tpu", "/tables/2/rows/1/3", "0.1915", "0.2115", {"interval"}),
    ("tpu", "/tables/3/rows/0/1", "+/- 0.0066", "+/- 0.6600", {"spread"}),
    ("sample", "/abstract", "5,184 samples", "5,814 samples", {"untraced"}),
    ("seismic", "/abstract", "accuracy (83.6%", "accuracy (86.3%", {"untraced", "text_table"}),
    ("seismic", "t(4) = 0.23", "(p = 0.832)", "(p = 0.032)", {"p_value"}),
    ("seismic", "chi-squared = 24.8", "= 24.8, p", "= 2.48, p", {"p_value"}),
    ("seismic", "/tables/2/rows/1/3", "29.4%", "24.9%", {"count_share"}),
    ("seismic", "/tables/2/rows/2/2", "940", "490", {"count_share"}),
    ("korean", "/abstract", "정확도 83.6%", "정확도 86.3%", {"untraced", "text_table"}),
    ("korean", "/abstract_en", "83.6%", "86.3%", {"untraced", "text_table"}),
    ("korean", "t(4) = 0.23", "(p = 0.832)", "(p = 0.032)", {"p_value"}),
    ("concrete", "RMSE of 4.83 MPa", "4.83 MPa", "4.38 MPa", {"text_table"}),
    ("concrete", "RMSE of 4.83 MPa", "4.83 MPa", "4.83 GPa", {"unit"}),
    ("concrete", "95% CI 0.82", "CI 0.82 to 1.56", "CI 1.82 to 2.56", {"interval"}),
    ("nile", "error of 10.80", "10.80 km³", "10.80 m³", {"unit"}),
]


def _place(paper, where):
    """Container and key of a JSON Pointer, or of the section text that contains *where*."""
    if where.startswith("/"):
        parent, _slash, key = where.rpartition("/")
        holder = _pointer(paper, parent) if parent else paper
        return holder, int(key) if isinstance(holder, list) else key
    stack = list(paper["sections"])
    while stack:
        section = stack.pop(0)
        if where in (section.get("content") or ""):
            return section, "content"
        stack += section.get("subsections") or []
    raise AssertionError(where)


@pytest.mark.parametrize(("name", "where", "old", "new", "codes"), INJECTED)
def test_an_injected_error_is_a_warning_with_its_passage(name, where, old, new, codes):
    paper = _load(name)
    holder, key = _place(paper, where)
    assert old in holder[key]
    holder[key] = holder[key].replace(old, new, 1)
    issues = [i for i in check_numbers(paper)["issues"] if i["severity"] == "warning"]
    assert {i["code"] for i in issues} == codes
    for issue in issues:
        for place in issue["places"]:
            assert _pointer(paper, place["pointer"]) and place["where"] and place["quote"]


CORRECT = """The splitting tensile strength increased from 2.10 MPa to 3.40 MPa (62%).
The RMSE fell by 12.4% from 1.21 MPa to 1.06 MPa after tuning.
Raising the temperature from 20 °C to 600 °C reduced the compressive strength by 45%.
The strength dropped by 45% from 20 °C to 600 °C.
The compressive strength increased by 15% from 28 to 90 days.
Annual consumption increased by 12% from 2010 to 2020.
The residual drift dropped from 1.8% to 1.2%, a reduction of 33%.
The residual drift dropped from 1.8% to 1.2%, i.e. by 0.6 percentage points.
Accuracy rose from 80% to 90%, which halves the error rate (a 50% reduction in errors).
Raising the axial load ratio from 0.1 to 0.3 increased the peak load by 18%.
Specimen S2 reached 152 kN, 9.4% higher than the 139 kN of the control specimen S1.
R2 reached 101 kN, R7 128 kN (26.7% higher than R2), and that of R8 was 146 kN.
The crack opened at 6 MPa, and the modulus was 6.27 GPa.
The stiffness decreased from 41.2 kN/mm to 20.6 kN/mm, 50% of its initial value.
Toughness rose by 265% (PGF2, 1376.9 kN vs. 376.9 kN for the control).
The proportion of cracked specimens was 40%, and 25%, 20% and 30% of them were retested.
Clear-sky days account for 72% of the season, with radiation being 15–20% higher.
Of the 120 connections, 52.5% failed in bearing, 30.8% in net section and 16.7% in shear.
The effect was significant, F(2, 27) = 5.21, p = 0.012, and t(28) = 3.10, p = 0.004.
The groups did not differ, F(1, 38) = 0.42, p > 0.05; χ²(3, N = 210) = 11.34, p = 0.010.
The correlation was strong, r(48) = 0.71, p < 0.001, and z = 1.96, p = 0.050.
At z = 2.0 m, p = 0.45 kPa was measured.
The one-tailed test gave t(118) = 1.70, p = .046.
The ratio was 1.08 (95% CI: 1.02, 1.15) and the bias -0.4 MPa (95% CI -1.1 to 0.3 MPa).
The R² values were 0.956/0.972/0.970/0.969 for the four optimizers.
The accuracy was 83.6% (95% CI 0.81 to 0.86), and the R² was 0.878 ± 0.024 (95% CI [0.834, 0.919]).
The correlation was weak (r = 0.292, p = 0.012, n = 74, 95% CI [0.058, 0.494]).
Rates rose (68.6%, 95% CI 63.1%-73.7%) compared with the control (43.5%, 95% CI 42.0%-44.9%).
The load increased from 20 kN to 80 kN (80% of the capacity).
The strength increased from 35.2 MPa to 43.3 MPa, about 12% higher than the prediction.
S2 failed at 152 kN with a deflection 35% larger than that of S1 (139 kN).
The strength increased by 35% from day 7 to 28, and the loss was 3% from epoch 60 to 2000.
The high sulfate content of the 20% ash mortar (4.82%) compared to the control (3.14%) matters.
Damage occurred in 19.8% of the beams, with higher rates in type S than in type T (26.2% vs 13.6%).
Inconsistent data show that a 50% rise in humidity cuts the yield by 24% and the output by 36%.
The span was 12.5 m and the bar diameter was 12.5 mm.
The compressive strength was 30.5 MPa and the elastic modulus was 30.5 GPa.
보강 후 최대 하중은 152 kN에서 171 kN으로 12.5% 증가하였다.
수평 변위는 24.0 mm에서 18.0 mm로 25% 감소하였다."""


@pytest.mark.parametrize("sentence", CORRECT.splitlines())
def test_correct_sentences_give_no_finding(sentence):
    assert check_numbers(_paper(sentence))["issues"] == []


@pytest.mark.parametrize(
    ("sentence", "code", "severity"),
    [
        ("The strength rose from 2.10 MPa to 3.40 MPa (72%).", "percent_change", "warning"),
        (
            "Accuracy rose from 80.5% to 83.6%, by 3.9 percentage points.",
            "percent_change",
            "warning",
        ),
        ("S2 reached 152 kN, 19.4% higher than the 139 kN of S1.", "percent_change", "warning"),
        ("The drift fell from 1.8% to 1.2%, a reduction of 50%.", "percent_change", "info"),
        ("하중은 152 kN에서 171 kN으로 21.5% 증가하였다.", "percent_change", "warning"),
        (
            "50% of the error is below 5 MPa, 37% is above and 24% is unknown.",
            "percent_sum",
            "warning",
        ),
        ("The effect was significant, F(2, 27) = 2.51, p = 0.012.", "p_value", "warning"),
        ("$F(1, 19) = 0.77$, $p = 1.2 \\times 10^{-5}$", "p_value", "warning"),
        ("χ²(3, N = 210) = 1.34, p = 0.010.", "p_value", "warning"),
        ("The slope was small, r(48) = 0.17, p < 0.001.", "p_value", "warning"),
        ("The groups differed, t(44) = -2.49, p = .01.", "p_value", "info"),
        ("The bias was -0.4 MPa (95% CI 0.1 to 0.3 MPa).", "interval", "warning"),
        ("The strength rose by 33% (43.3 MPa vs. 35.2 MPa).", "percent_change", "warning"),
        ("The strength of 45.24 GPa exceeds the mean strength of 45.24 MPa.", "unit", "warning"),
    ],
)
def test_wrong_sentences_are_reported(sentence, code, severity):
    assert [(i["code"], i["severity"]) for i in check_numbers(_paper(sentence))["issues"]] == [
        (code, severity)
    ]


def test_a_correction_explains_a_larger_p_value():
    text = "The pair differed, t(28) = 2.30, p = 0.087."
    assert _found(_paper(text)) == ["p_value"]
    assert _found(_paper(text + " P-values were adjusted with the Holm method.")) == []


METRICS = ["Model", "R²", "RMSE (MPa)", "MAE (MPa)"]
SCORES = [
    ["Random Forest (RF)", "0.938", "1.946", "1.268"],
    ["Gradient Boosting", "0.932", "2.044", "1.326"],
    ["Ridge", "0.899", "2.488", "1.573"],
    ["Naive", "0.823", "3.304", "2.312"],
]


@pytest.mark.parametrize(
    ("text", "severity"),
    [
        ("RF reached an RMSE of 1.946 MPa and Ridge an RMSE of 2.49 MPa (Table 1).", None),
        ("The R² was 0.938 (RF), 0.932 (gradient boosting) and 0.90 (Ridge).", None),
        ("Kim et al. reported that RF reached an RMSE of 1.496 MPa.", None),
        ("RF reached an RMSE of 1.496 MPa in earlier work (Kim and Lee, 2020; Park 2021a).", None),
        ("RF의 RMSE는 1.496 MPa로 보고되었다(홍길동, 2020).", None),
        ("Without pruning RF had an RMSE of 1.846 MPa, against 1.946 MPa in Table 1.", None),
        ("Histogram Gradient Boosting had an RMSE of 2.488 MPa.", None),
        ("RF outperformed rivals such as CatBoost (RMSE = 2.044 MPa).", None),
        ("RF is better than Ridge with an RMSE of 1.946 MPa.", None),
        ("RF reached an RMSE of 1.496 MPa.", "warning"),
        ("RF reached an RMSE of 2.044 MPa.", "warning"),
        ("As Table 1 shows, RF reached an RMSE of 1.956 MPa.", "warning"),
        ("RF reached an RMSE of 1.94 MPa.", "info"),
        ("As Table 1 shows, RF reached an RMSE of 1.713 MPa.", "info"),
        ("RF lowers the RMSE by 41% relative to the naive estimate.", None),
        ("RF lowers the RMSE and shortens training by 47% relative to the naive estimate.", None),
        ("RF lowers the RMSE by 47% relative to the naive estimate.", "warning"),
    ],
)
def test_results_text_against_the_named_row(text, severity):
    issues = check_numbers(_paper(text, METRICS, SCORES))["issues"]
    assert [i["severity"] for i in issues] == ([severity] if severity else [])
    if severity == "warning":
        assert issues[0]["places"][-1]["pointer"].startswith("/tables/0/rows/")


@pytest.mark.parametrize(
    ("abstract", "severity"),
    [
        ("The RMSE was 1.95 MPa, i.e. 1,946 kPa, and the R² was 93.8%.", None),
        ("The fibre ratio was 0.80%.", None),
        ("With 95% confidence, 12 models [101] were compared in 2024 using ISO 13822.", None),
        ("The method dates from the 1990s.", None),
        ("The error was 1.8 MPa for 520 specimens.", "warning"),
        ("The mean strength was 45.24 MPa.", "info"),
        ("The RMSE was 41% lower than the naive one.", "info"),
        ("The model explains over 75% of the variance, and the bias is below 0.05 MPa.", "info"),
        ("분산의 75% 이상을 설명한다.", "info"),
        (["The error was 1.8 MPa."], "warning"),
        ("The best RMSE was 0.938 MPa.", "warning"),
    ],
)
def test_summary_numbers_are_traced_to_the_body(abstract, severity):
    body = "The mean strength was 45.2 MPa at a fibre ratio (%) of 0.80."
    paper = _paper(body, METRICS, SCORES, abstract=abstract)
    assert {i["severity"] for i in check_numbers(paper)["issues"]} == ({severity} - {None})


def test_a_metric_named_inside_its_cell_is_found():
    rows = [[f"Set {i}", f"Recall = 0.{85 + i}0, precision = 0.{70 + i}0"] for i in range(4)]
    paper = _paper("", ["Data", "Scores"], rows, abstract="The best recall was 0. 880.")
    assert check_numbers(paper)["issues"] == []


def test_the_last_conclusions_section_is_a_summary():
    paper = _paper("The peak load was 152 kN.")
    paper["sections"].append(
        {"heading": "5. Conclusions", "subsections": [{"content": "The peak load was 125 kN."}]}
    )
    (issue,) = check_numbers(paper)["issues"]
    assert issue["places"][0]["pointer"] == "/sections/1/subsections/0/content"


def _table(headers, *rows, caption="Table 1. Results."):
    return _found(_paper("", headers, [list(r) for r in rows], caption))


@pytest.mark.parametrize(
    ("headers", "rows", "code"),
    [
        (["Model", "RMSE", "MAE"], [("A", "0.34", "0.40")], "mae_rmse"),
        (["모델", "평균제곱근오차", "평균절대오차 (MAE)"], [("가", "0.34", "0.40")], "mae_rmse"),
        (["Model", "RMSE", "MSE"], [("A", "0.30", "0.19")], "mse_rmse"),
        (["Model", "R²"], [("A", "1.02")], "metric_range"),
        (
            ["Model", "Precision", "Recall", "F1"],
            [("A", "0.889", "0.884", "0.897")],
            "f1_bound",
        ),
        (
            ["Model", "R²", "RMSE", "Range"],
            [*((*r[:3], f"0.1-{r[1]}") for r in SCORES), ("Lasso", "0.938", "3.304", "-")],
            "rmse_r2",
        ),
        (["Model", "RMSE", "95% CI"], [("A", "4.83", "5.39 to 6.31")], "interval"),
        (["Model", "Accuracy"], [("A", "0.834 ± 0.612")], "spread"),
        (
            ["Part", "Mass (kg)"],
            [("a", "10"), ("b", "20"), ("c", "30"), ("Total", "66")],
            "column_total",
        ),
        (["Mode", "Share (%)"], [("a", "31.3"), ("b", "34.9"), ("c", "39.3")], "percent_sum"),
        (
            ["Group", "Members n (%)"],
            [("a", "40 (32.5)"), ("b", "60 (48.8)"), ("c", "14 (11.4)"), ("d", "9 (47.7)")],
            "count_share",
        ),
        (
            ["Source", "SS", "df", "MS", "F", "p"],
            [
                ("Mix", "24.0", "2", "12.0", "1.20", "0.003"),
                ("Error", "270.0", "27", "10.0", "", ""),
            ],
            "anova",
        ),
    ],
)
def test_table_relations(headers, rows, code):
    assert _table(headers, *rows) == [code]


@pytest.mark.parametrize(
    ("headers", "rows"),
    [
        (["Fold mean", "RMSE", "MSE"], [("A", "0.30", "0.11")]),
        (["Values × 100", "RMSE", "MSE"], [("A", "84.97 ± 2.43", "72.44 ± 4.20")]),
        (["Negated scores", "RMSE", "MAE"], [("A", "-0.40", "-0.30")]),
        (["Model", "RMSE improvement", "MAE"], [("A", "0.10", "0.40")]),
        (["Model", "R²", "Adeq Precision"], [("A", "0.95", "42.1")]),
        (["Model", "AVG. Accuracy [%]", "STD. Accuracy [%]"], [("A", "92.93", "1.09")]),
        (["Model", "Accuracy (%)"], [("A", "99.97"), ("B", "1.2")]),
        (["Curve", "Passing percentage 4.75"], [("Upper", "39"), ("Lower", "25"), ("Mix", "43")]),
        (["Material", "Water"], [("a", "350"), ("b", "173"), ("Total", "990")]),
        (["Test", "R1", "R2", "R3"], [("Load (kN)", "57.4", "101.6", "99.0")]),
        (["Load (kN)", "UPCC-R2"], [("Peak", "101.56")]),
        (
            ["Pain", "Yes, n (%)"],
            [("All", "85 (48.6)"), ("a", "10 (11.8)"), ("b", "30 (35.3)"), ("c", "45 (52.9)")],
        ),
        (
            ["Workers", "n (%)"],
            [
                ("Smokers", "69 (39.4)"),
                ("Non-smokers", "106 (60.6)"),
                ("Under 20 a day", "48 (69.6)"),
                ("Over 20 a day", "21 (30.4)"),
                ("Local", "152 (86.9)"),
                ("Foreign", "23 (13.2)"),
                ("Trained", "88 (50.3)"),
                ("Untrained", "87 (49.7)"),
                ("Day shift", "100 (57.1)"),
                ("Night shift", "75 (42.9)"),
            ],
        ),
        (["Group", "n", "%"], [("a", "10", "20"), ("b", "11", "31"), ("c", "9", "40")]),
        (["Model", "RMSE (kN)", "MAE (%)"], [("A", "3.1", "5.2")]),
        (["Sensor", "Accuracy (mm)", "Sensitivity (mV/g)"], [("LVDT", "1.2", "100.2")]),
        (["Load cell", "Accuracy"], [("A", "1.2%")]),
        (
            ["Study", "R²", "RMSE"],
            [*(tuple(r[:3]) for r in SCORES), ("Kim et al. (2020)", "0.920", "4.812")],
        ),
        (
            ["Model", "Target", "R²", "RMSE"],
            [*((r[0], "fc", *r[1:3]) for r in SCORES), ("Ridge", "ft", "0.920", "0.212")],
        ),
        (["Model", "Accuracy (%)", "95% CI"], [("A", "83.6", "0.812-0.858")]),
        (["Model", "RMSE", "95% CI of difference"], [("A", "4.83", "0.12 to 0.62")]),
        (["Model", "R²", "CV R²", "95% CI"], [("A", "0.042", "-0.017 ± 0.067", "0.019-0.085")]),
        (
            ["Source", "SS", "df", "MS", "F", "p"],
            [
                ("Linear vs Mean", "24.0", "2", "12.0", "99", "0.500"),
                ("Lack of Fit", "30.0", "3", "10.0", "5.00", "0.050"),
                ("Pure Error", "10.0", "5", "2.0", "", ""),
                ("Total", "64.0", "10", "", "", ""),
                ("Mix", "24.0", "2", "12.0", "1.20", "0.317"),
                ("Residual", "270.0", "27", "10.0", "", ""),
            ],
        ),
    ],
)
def test_tables_that_only_look_wrong(headers, rows):
    assert _table(headers, *rows) == []


def test_shares_below_100_percent_may_leave_a_rest_out():
    rows = [["1", "72.1"], ["2", "15.3"], ["3", "6.2"]]
    paper = _paper("", ["Mode", "Mass participation percentage (%)"], rows)
    assert _found(paper) == [] and _found(paper, "info") == ["percent_sum"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("0.82-1.56 (−0.4 MPa)", [(0.82, ""), (1.56, ""), (-0.4, "MPa")]),
        (
            r"$1.2 \times 10^{-3}$, 3 × 10⁴ and 100 × 200 mm",
            [(0.0012, ""), (3e4, ""), (100, ""), (200, "mm")],
        ),
        ("5{,}184 of 12\u202f000 (43.2\\%)", [(5184, ""), (12000, ""), (43.2, "%")]),
        ("ratio 1/250 of S2 at R² 0.9 and m³ 7", [(1, ""), (0.9, ""), (7, "")]),
        ("\uf0b7 2.5 kN-m, 1e400, " + "9" * 400, [(2.5, "kN·m")]),
        ("1.36–1.40 GPa", [(1.36, "GPa"), (1.40, "GPa")]),
        ("CI 2.10,8.49 for 1,234", [(2.1, ""), (8.49, ""), (1234, "")]),
    ],
)
def test_printed_numbers(text, expected):
    found = [(n.value, n.unit) for n in printed_numbers(plain(text))]
    assert found[: len(expected)] == [(pytest.approx(v), unit) for v, unit in expected]


def test_result_numbers_leave_labels_and_levels_out():
    text = "In Fig. 120 and [212], 5,184 samples at p < 0.01 and 90% confidence gave 83.6% in 2021."
    assert [n.raw for n in result_numbers(text)] == ["5,184", "83.6"]


def test_the_gate_the_checklist_the_review_and_the_letter_report_wrong_numbers(tmp_path):
    figures = figure_files(tmp_path, 7)
    paper = passing_paper("eng_structures")
    paper["sections"][2]["content"] += " The R² was 0.95."
    check = _gate(check_paper(paper, "eng_structures", figures=figures))
    assert check["passed"] and check["severity"] == "warning" and check["value"] == []

    paper["sections"][2]["content"] += " The model achieved an RMSE of 4.83 MPa."
    paper["abstract"] += " The model achieved an RMSE of 4.38 MPa. It reduced costs by 61%."
    paper["abstract"] += " It improved the R² to 0.77 and showed a bias of 1.23 MPa."
    result = check_paper(paper, "eng_structures", figures=figures)
    check = _gate(result)
    assert not check["passed"] and result["passed"]
    assert check["message"].count("Abstract: ") == 3 and "1 more" in check["message"]
    assert check["issues"][0]["places"][0]["pointer"] == "/abstract"
    checklist = submission_checklist(paper, "eng_structures", figures=figures, quality=result)
    (item,) = [i for i in checklist["items"] if i.get("check") == "number_consistency"]
    assert not item["passed"] and not item["required"]
    assert "4.38" in str(review_paper(paper, "eng_structures", figures=figures, quality=result))
    letter = generate_cover_letter(paper, "eng_structures", checklist=checklist)
    assert "4.38" not in letter and "61%" not in letter


def test_a_doubtful_table_without_caption_leaves_the_letter_its_findings():
    paper = passing_paper("eng_structures")
    paper["abstract"] = "Beams were tested. The model achieved an RMSE of 4.83 MPa."
    paper["sections"][2]["content"] += " The RMSE was 4.83 MPa."
    paper["tables"].append({"headers": ["Model", "RMSE", "MAE"], "rows": [["A", "0.3", "0.4"]]})
    paper["tables"].append(
        {"headers": ["Mode", "Share (%)"], "rows": [["a", "40"], ["b", "40"], ["c", "25"]]}
    )
    assert set(_found(paper)) >= {"mae_rmse", "percent_sum"}
    assert "4.83" in generate_cover_letter(paper, "eng_structures")


def _gate(result):
    return next(c for c in result["checks"] if c["name"] == "number_consistency")


RESULTS = {
    "tpu": ["analysis_results.json"],
    "seismic": ["analysis_results.json"],
    "concrete": ["results.json"],
    "nile": ["results.json", "table_1.csv"],
}


@pytest.mark.parametrize("name", RESULTS)
def test_suggested_claims_pass_the_evidence_review(name):
    folder, paper = MANUSCRIPTS[name].parent, _load(name)
    files = {file: (folder / file).read_bytes() for file in RESULTS[name]}
    suggested = suggest_claims(paper, files)
    assert suggested["claims"]
    assert suggested["total"] == sum(suggested[k] for k in ("traced", "ambiguous", "untraced"))
    assert review_claims({**paper, "claims": suggested["claims"]}, folder)["complete_links"]
    if name == "concrete":
        assert suggested["traced"] == suggested["total"] == 27


def test_suggestions_need_a_distinct_value_and_a_matching_word():
    paper = _paper("The RMSE was 4.83 MPa. The bias was 0.21 MPa. The drift was 0.35%.")
    values = {"rmse": 4.828, "a": {"bias": 0.21}, "b": {"bias": 0.2101}, "raw": [0.0035] * 300}
    suggested = suggest_claims(paper, {"r.json": json.dumps(values).encode()})
    assert [n["status"] for n in suggested["numbers"]] == ["traced", "ambiguous", "untraced"]
    assert [c["text"] for c in suggested["claims"]] == ["The RMSE was 4.83 MPa."]
    table = suggest_claims(paper, {"t.csv": b"model,rmse\nforest,4.828\n"})
    assert table["traced"] == 1 and table["claims"] == []
    korean = suggest_claims(paper, {"t.csv": "모델,rmse\n숲,4.828\n".encode("cp949")})
    assert korean["traced"] == 1


def test_suggestions_skip_passages_that_claims_cannot_refer_to():
    text = "The RMSE was 4.83 MPa."
    paper = _paper([text], english={"abstract": text}, highlights=[text, text], title="T")
    paper["sections"].append({"heading": "Discussion", "content": f"{text} Yes. {text}"})
    files = {"r.json": b'{"rmse": 4.828}'}
    claims = suggest_claims(paper, files)["claims"]
    passages = ["/highlights/0", "/highlights/1", "/sections/1/content"]
    assert [c["passage"] for c in claims] == passages
    assert review_uploaded_claims({**paper, "claims": claims}, files)["complete_links"]


def _changed_claim(old, new):
    paper = _load("concrete")
    for item, key in [
        *((s, "content") for s in paper["sections"]),
        *((c, "text") for c in paper["claims"]),
    ]:
        item[key] = item[key].replace(old, new)
    return paper


@pytest.mark.parametrize(
    ("old", "new", "issue"),
    [
        (
            "was 1.21 MPa (95% CI 0.82 to 1.56",
            "was 2.21 MPa (95% CI 1.82 to 2.56",
            "does not appear",
        ),
        ("0.82 to 1.56 MPa)", "0.82 to 1.65 MPa)", "1.65 MPa has no evidence value"),
        (
            "6.04 MPa with mixture-level folds",
            "6.04 MPa with mixture-level folds, 73% higher",
            "73% has no",
        ),
        (
            "4.83 MPa with specimen-level folds and 6.04",
            "6.04 MPa with specimen-level folds and 4.83",
            "swapped",
        ),
        ("RMSE of 4.83 MPa", "RMSE of 4.83 GPa", "4.83 GPa here, 4.83 MPa elsewhere"),
    ],
)
def test_every_number_of_a_claim_needs_its_evidence(old, new, issue):
    paper, folder = _changed_claim(old, new), MANUSCRIPTS["concrete"].parent
    issues = [i for claim in review_claims(paper, folder)["claims"] for i in claim["issues"]]
    assert len(issues) == 1 and issue in issues[0]


def _claim_issues(text, results, links):
    evidence = [{"artifact": "r.json", "pointer": p, "value": v} for p, v in links]
    claim = {"passage": "/sections/0/content", "text": text, "evidence": evidence}
    artifacts = {"r.json": json.dumps(results).encode()}
    report = review_uploaded_claims(_paper(text, claims=[claim]), artifacts)
    return report["claims"][0]["issues"]


@pytest.mark.parametrize(
    ("text", "issue"),
    [
        ("The RMSE of RF and SVR was 1.95 and 2.80 MPa, respectively.", None),
        ("RF and SVR reached an RMSE of 1.95 MPa and an RMSE of 2.80 MPa.", None),
        ("Random Forest reached 2.80 MPa and SVR 1.95 MPa.", "swapped"),
        ("RF reached 1.95 MPa and SVR 2.80 MPa [101, p. 145].", None),
        ("RF (1.95 MPa) beat SVR (2.80 MPa) on a 300 mm by 300 mm slab.", "300 mm has no evidence"),
    ],
)
def test_two_linked_values(text, issue):
    results = {"random_forest": {"rmse": 1.946}, "svr": {"rmse": 2.801}}
    links = [("/random_forest/rmse", 1.946), ("/svr/rmse", 2.801)]
    issues = _claim_issues(text, results, links)
    assert len(issues) == bool(issue) and (issue or "") in "".join(issues)


def test_an_evidence_bundle_saved_under_the_earlier_rules_still_verifies():
    paper = _changed_claim("0.82 to 1.56 MPa)", "0.82 to 1.65 MPa)")
    artifacts = {"results.json": (MANUSCRIPTS["concrete"].parent / "results.json").read_bytes()}
    earlier = review_uploaded_claims(paper, artifacts, legacy_rules=True)
    assert earlier["complete_links"]
    result = verify_evidence_zip(BytesIO(build_evidence_zip(paper, artifacts, earlier)))
    assert result["legacy_rules"] and all(result["reports_match"].values())


def _run(capsys, *argv):
    code = cli.main([str(a) for a in argv])
    return code, *capsys.readouterr()


def test_check_numbers_command(tmp_path, capsys):
    folder = tmp_path / "paper"
    shutil.copytree(MANUSCRIPTS["concrete"].parent, folder)
    paper, claims = folder / "paper_content.json", tmp_path / "claims.json"
    code, out, _err = _run(
        capsys, "check-numbers", "-p", paper, "--results", "results.json", "-o", claims
    )
    assert code == 0 and "Numbers with a saved source: 27 of 27" in out
    assert "4 claims proposed" in out
    assert len(json.loads(claims.read_text(encoding="utf-8"))) == 4

    text = paper.read_text(encoding="utf-8").replace("RMSE of 4.83 MPa", "RMSE of 4.38 MPa")
    paper.write_text(text, encoding="utf-8")
    assert _run(capsys, "check-numbers", "-p", paper)[0] == 0
    code, out, _err = _run(capsys, "check-numbers", "-p", paper, "--strict")
    assert code == 1 and "[WARNING] Results, paragraph 1" in out and "4.38" in out
    code, out, _err = _run(capsys, "check-numbers", "-p", paper, "--strict", "--json")
    assert code == 1 and json.loads(out)["issues"][0]["code"] == "text_table"


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["-o", "claims.json"], "add --results"),
        (["--results", "{outside}"], "expected a result file in the folder"),
        (["--results", "{folder}/missing.json"], "expected a result file in the folder"),
        (["--results", "{folder}/results.json", "-o", "{folder}/paper_content.json"], "separate"),
        (["--results", "open_quote.csv"], "open_quote.csv: "),
    ],
)
def test_check_numbers_refuses_unsafe_files(tmp_path, capsys, options, message):
    folder, outside = tmp_path / "paper", tmp_path / "outside.json"
    shutil.copytree(MANUSCRIPTS["concrete"].parent, folder)
    outside.write_text("{}", encoding="utf-8")
    (folder / "open_quote.csv").write_text('a,b\n1,"x\n', encoding="utf-8")
    paper = folder / "paper_content.json"
    before = paper.read_bytes()
    options = [o.format(folder=folder, outside=outside) for o in options]
    code, _out, err = _run(capsys, "check-numbers", "-p", paper, *options)
    assert code == 1 and message in err
    assert paper.read_bytes() == before
