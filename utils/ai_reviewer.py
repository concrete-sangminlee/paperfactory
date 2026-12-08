"""AI-powered pre-submission paper review simulation.

Analyzes paper_content structure and generates reviewer-style critique
using rule-based heuristics (no LLM API required).  The expected section
structure, abstract limit and highlights rules come from the journal
guideline when ``journal_key`` is known.

The review shares the severity model of :func:`utils.quality_checker.check_paper`
(see that module's docstring): every failed *critical* check becomes a major
comment, so a paper that fails the quality gate can never receive an
"Accept" or "Minor revision" decision; failed *warning* checks become minor
comments (zero comparisons with prior work or zero stated limitations are
major).  On top of that the reviewer adds content heuristics (introduction
gap statement, methodology detail, validation strategy, ...).  Those depend on
the study type -- ``"ml"``, ``"experimental"``, ``"numerical"``, ``"review"`` or
``"general"`` -- passed in or detected from the text, so that an experimental
paper is not asked for a train-test split and a review article is not asked
for a Results section.  Every section and subsection of a category is read
(e.g. "Results" and "Discussion" together).
"""

from __future__ import annotations

import datetime
import re

from utils.guidelines import UnknownJournalError, load_guideline
from utils.quality_checker import (
    MIN_BODY_WORDS,
    MIN_FIGURES,
    MIN_RECENT_RATIO,
    MIN_REFERENCES,
    MIN_TABLES,
    RECENT_YEARS,
    _count_body_words,
    analyze_sections,
    category_sections,
    check_paper,
    classify_heading,
    critical_failures,
    iter_sections,
    list_of,
    text_of,
)
from utils.reference_utils import extract_year, normalize_references

#: Sections every research paper needs: (category, label used in comments).
_CORE_SECTIONS = (
    ("introduction", "INTRODUCTION"),
    ("methodology", "METHODOLOGY"),
    ("results", "RESULTS"),
    ("conclusions", "CONCLUSION"),
)

STUDY_TYPES = ("ml", "experimental", "numerical", "review", "general")

_TEMPLATE_STUDY_TYPES = {
    "ml_comparison": "ml",
    "experimental": "experimental",
    "numerical": "numerical",
    "review": "review",
}

_METRIC_TERMS = (
    "r2",
    "r²",
    "r^2",
    "r-squared",
    "coefficient of determination",
    "rmse",
    "mae",
    "mse",
    "mape",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "auc",
    "error",
    # Korean
    "결정계수",
    "정확도",
    "정밀도",
    "재현율",
    "오차",
)

# Content cue words.  English and Korean (KCI-style manuscripts) are both listed
# so that a Korean paper is not given false "missing gap/validation/..." comments.
_HANGUL_RE = re.compile(r"[\uac00-\ud7a3]")
_OBJECTIVE_TERMS = (
    "this study", "this paper", "this work", "the present", "this review",
    "본 연구", "본 논문", "이 연구", "본고", "본 고", "연구 목적", "목적으로",
)  # fmt: skip
_GAP_TERMS = (
    "gap", "limitation", "however", "despite", "lacking", "lack of",
    "공백", "한계", "그러나", "하지만", "부족", "미흡", "연구되지 않", "다루지 않",
)  # fmt: skip
_RANDOM_TERMS = ("random", "랜덤", "무작위", "난수")
_SEED_TERMS = ("seed", "시드")
_FIG_TABLE_RE = re.compile(r"\btables?\b|\bfig\.|\bfigures?\b|(?:표|그림)\s*\d", re.IGNORECASE)
_COMPARISON_TERMS = (
    "compar", "outperform", "superior", "baseline", "prior", "consistent with",
    "비교", "기준 모델", "기준모델", "선행 연구", "선행연구", "기존 연구", "기존연구",
    "우수", "일치",
)  # fmt: skip
_FUTURE_TERMS = ("limitation", "future", "further", "한계", "향후", "추후")
_ABSTRACT_RESULT_TERMS = (
    "result", "found", "achieved", "show", "demonstrate", "reveal", "indicate",
    "결과", "나타났", "나타내", "확인", "달성", "보였", "밝혔",
)  # fmt: skip
_NOVELTY_TERMS = (
    "novel", "first time", "for the first", "contribution", "unique", "new approach",
    "proposed",
    "새로운", "최초", "처음으로", "독창", "기여", "제안", "신규",
)  # fmt: skip


def _has_any(text: str, terms) -> bool:
    low = text.lower()
    return any(t in low for t in terms)


def _length_factor(text: str) -> float:
    """Word-count thresholds for Korean text (eojeol are ~1.5 English words): 0.65."""
    letters = re.findall(r"[^\W\d_]", text)
    hangul = len(_HANGUL_RE.findall(text))
    return 0.65 if letters and hangul / len(letters) > 0.5 else 1.0


_ML_RE = re.compile(
    r"machine learning|deep learning|neural network|random forest|gradient boost|xgboost|"
    r"lightgbm|support vector|\bsvm\b|\bcnn\b|\blstm\b|\bann\b|training (?:set|data)|"
    r"hyperparameter|cross-validation|classifier|regression model|"
    r"기계\s*학습|머신\s*러닝|딥\s*러닝|심층\s*학습|신경망|랜덤\s*포레스트|그래디언트\s*부스팅|"
    r"교차\s*검증|분류기|회귀\s*모델|학습\s*데이터|하이퍼\s*파라미터",
    re.IGNORECASE,
)
_NUMERICAL_RE = re.compile(
    r"finite[- ]element|\bfe model|\bfem\b|numerical model|numerical simulation|opensees|abaqus|"
    r"ansys|ls-dyna|\bcfd\b|mesh|유한\s*요소|수치\s*해석|수치\s*모델|요소망|메쉬",
    re.IGNORECASE,
)
_EXPERIMENTAL_RE = re.compile(
    r"specimens?|test(?:ing)? program|tested|loading protocol|laboratory|test setup|"
    r"strain gauges?|\blvdts?\b|actuator|wind tunnel|shake table|"
    r"실험체|시험체|재하|실험\s*프로그램|풍동|진동대|변형률\s*게이지|가력",
    re.IGNORECASE,
)
_ML_VALIDATION_RE = re.compile(
    r"cross-validation|cross validation|validation set|test set|hold-?out|train(?:ing)?[- /]test|"
    r"out-of-fold|k-fold|leave-one|"
    r"교차\s*검증|검증\s*(?:데이터|집합|세트)|시험\s*(?:데이터|집합|세트)|"
    r"테스트\s*(?:데이터|집합|세트)|학습\s*/\s*시험|홀드\s*아웃",
    re.IGNORECASE,
)
_MODEL_VALIDATION_RE = re.compile(
    r"validat|verif|calibrat|benchmark|compared (?:with|to|against) (?:the )?(?:test|experiment)|"
    r"검증|보정|벤치마크|실험\s*결과와\s*비교",
    re.IGNORECASE,
)

#: Warning checks of check_paper that are not content issues for a reviewer.
_NON_REVIEW_WARNINGS = {"figure_files", "journal_sections", "page_estimate"}


def detect_study_type(paper_content: dict) -> str:
    """Guess the study type: ml, experimental, numerical, review or general.

    ``paper_content['study_type']`` and a template key (``_template``) win;
    otherwise the title (review articles) and method keywords decide.
    """
    paper_content = paper_content or {}
    explicit = text_of(paper_content.get("study_type")).strip().lower()
    if explicit in STUDY_TYPES:
        return explicit
    template = text_of(paper_content.get("_template")).strip().lower()
    if template in _TEMPLATE_STUDY_TYPES:
        return _TEMPLATE_STUDY_TYPES[template]
    title = text_of(paper_content.get("title"))
    if re.search(r"\breview\b|state[- ]of[- ]the[- ]art|\bsurvey\b", title, re.IGNORECASE):
        return "review"
    method_text = " ".join(
        _get_full_text(s) for s in _category_sections(paper_content, ["methodology"])
    ) or " ".join(_get_full_text(s) for s in iter_sections(paper_content.get("sections")))
    text = method_text + " " + title + " " + text_of(paper_content.get("abstract"))
    scores = {
        "ml": len(_ML_RE.findall(text)),
        "numerical": len(_NUMERICAL_RE.findall(text)),
        "experimental": len(_EXPERIMENTAL_RE.findall(text)),
    }
    if scores["ml"] >= 3:
        return "ml"
    best = max(("numerical", "experimental"), key=lambda k: scores[k])
    if scores[best] >= 2:
        return best
    return "ml" if scores["ml"] else "general"


def review_paper(
    paper_content: dict,
    journal_key: str,
    figures: list = None,
    study_type: str | None = None,
    quality: dict | None = None,
) -> dict:
    """Simulate a peer review of the paper.

    Returns a structured review with comments organized by section,
    severity (major/minor), and category, plus ``study_type`` and ``quality``
    (the check_paper verdict the review is built on; ``None`` for an unknown
    journal).  *quality* may pass a precomputed :func:`check_paper` result.
    """
    paper_content = paper_content or {}
    try:
        guideline = load_guideline(journal_key)
    except UnknownJournalError:
        guideline = None  # generic review without journal-specific rules
    journal_name = (guideline or {}).get("journal_name", "the journal")
    if guideline is not None and quality is None:
        quality = check_paper(paper_content, journal_key, figures=figures)
    study_type = (study_type or "").strip().lower() or detect_study_type(paper_content)
    if study_type not in STUDY_TYPES:
        raise ValueError(f"Unknown study_type '{study_type}'. Use one of {STUDY_TYPES}.")
    is_review = study_type == "review"
    qc = {c["name"]: c for c in (quality or {}).get("checks", [])}

    comments = []
    sections = iter_sections(paper_content.get("sections"))
    abstract = text_of(paper_content.get("abstract"))
    refs = normalize_references(paper_content.get("references"))

    # 0. Quality gate: critical failures are major, warnings minor.
    for check in critical_failures(quality):
        comments.append(_comment("major", "Quality gate", check["message"]))
    for check in (quality or {}).get("checks", []):
        if check["passed"] or check["severity"] != "warning":
            continue
        if check["name"] in _NON_REVIEW_WARNINGS:
            continue
        if check["name"] == "prior_comparisons" and is_review:
            continue
        severity = "minor"
        if check["name"] in ("prior_comparisons", "limitations") and not check.get("value"):
            severity = "major"
        comments.append(_comment(severity, "Quality gate", check["message"]))

    # 1. Structural completeness (synonyms, numbered and Korean headings understood)
    generic = analyze_sections(paper_content, None, figures=figures)
    found = generic["found"]
    gate_reported_sections = "required_sections" in qc and not qc["required_sections"]["passed"]
    for category, label in _CORE_SECTIONS:
        if is_review and category in ("methodology", "results"):
            continue
        if category in ("introduction", "conclusions") and gate_reported_sections:
            continue
        if category not in found:
            comments.append(
                _comment(
                    "major",
                    "Structure",
                    f"Missing '{label}' section. Most journals require this section.",
                )
            )
    if guideline:
        journal_analysis = analyze_sections(paper_content, guideline, figures=figures)
        for name in journal_analysis["missing"]:
            categories = classify_heading(name)
            if name.lower() == "main body" or {"methodology", "results"} & set(categories):
                continue  # already reported as a core section above
            comments.append(
                _comment(
                    "minor",
                    "Structure",
                    f"{journal_name} expects a '{name}' section in its manuscript structure.",
                )
            )

    # 2. Introduction quality
    intro_text = _category_full_text(paper_content, ["introduction", "literature_review"])
    if _category_sections(paper_content, ["introduction"]):
        intro_words = len(intro_text.split())
        if intro_words < 500 * _length_factor(intro_text):
            comments.append(
                _comment(
                    "major",
                    "Introduction",
                    f"Introduction is too brief ({intro_words} words). A thorough literature "
                    "review typically requires 800-1500 words to establish context, review "
                    "prior work, identify research gaps, and state objectives.",
                )
            )
        if not _has_any(intro_text, _OBJECTIVE_TERMS):
            comments.append(
                _comment(
                    "minor",
                    "Introduction",
                    "Introduction should explicitly state the objectives/contributions of this "
                    "study.",
                )
            )
        if not is_review and not _has_any(intro_text, _GAP_TERMS):
            comments.append(
                _comment(
                    "major",
                    "Introduction",
                    "Introduction should identify clear research gaps that motivate this work.",
                )
            )

    # 3. Methodology (every methods section / subsection read together)
    method_text = _category_full_text(paper_content, ["methodology", "theory"])
    if _category_sections(paper_content, ["methodology"]) and not is_review:
        if _has_any(method_text, _RANDOM_TERMS) and not _has_any(method_text, _SEED_TERMS):
            comments.append(
                _comment(
                    "minor",
                    "Methodology",
                    "If random processes are used, specify the random seed for reproducibility.",
                )
            )
        whole = (method_text + " " + _category_full_text(paper_content, ["results"])).lower()
        if study_type == "ml" and not _ML_VALIDATION_RE.search(whole):
            comments.append(
                _comment(
                    "major",
                    "Methodology",
                    "No validation strategy described. Cross-validation or a train-test split "
                    "should be specified for the machine-learning models.",
                )
            )
        elif study_type == "numerical" and not _MODEL_VALIDATION_RE.search(whole):
            comments.append(
                _comment(
                    "major",
                    "Methodology",
                    "The numerical model is not validated. Compare it with test results or a "
                    "benchmark solution before using it for parametric studies.",
                )
            )
        elif study_type == "general" and not _MODEL_VALIDATION_RE.search(whole):
            comments.append(
                _comment(
                    "minor",
                    "Methodology",
                    "Describe how the method or model was validated.",
                )
            )
        if len(method_text.split()) < 300 * _length_factor(method_text):
            comments.append(
                _comment(
                    "major",
                    "Methodology",
                    "Methodology section is too brief. Provide sufficient detail for "
                    "reproducibility.",
                )
            )

    # 4. Results quality (Results and Discussion sections read together)
    results_text = _category_full_text(paper_content, ["results", "discussion"]).lower()
    if results_text and not is_review:
        if not _FIG_TABLE_RE.search(results_text):
            comments.append(
                _comment(
                    "major",
                    "Results",
                    "Results should reference specific tables and figures to support claims.",
                )
            )
        if "prior_comparisons" not in qc and not _has_any(results_text, _COMPARISON_TERMS):
            comments.append(
                _comment(
                    "major", "Results", "Results should compare with existing methods or baselines."
                )
            )
        if study_type == "ml":
            if not any(w in results_text for w in _METRIC_TERMS):
                comments.append(
                    _comment(
                        "minor",
                        "Results",
                        "Include quantitative performance metrics (R², RMSE, accuracy, F1, etc.).",
                    )
                )
        elif not re.search(r"\d", results_text):
            comments.append(
                _comment("minor", "Results", "Report quantitative results (values, errors).")
            )

    # 5. Conclusions
    conc_text = _category_full_text(paper_content, ["conclusions"])
    if _category_sections(paper_content, ["conclusions"]):
        if "limitations" not in qc and not _has_any(conc_text, _FUTURE_TERMS):
            comments.append(
                _comment(
                    "minor",
                    "Conclusions",
                    "Conclusions should discuss limitations and suggest future research "
                    "directions.",
                )
            )
        if len(conc_text.split()) < 150 * _length_factor(conc_text):
            comments.append(
                _comment(
                    "minor",
                    "Conclusions",
                    "Conclusions section is brief. Summarize key findings and their implications.",
                )
            )

    # 6-8. Without a journal (no quality gate): the same thresholds as check_paper.
    if quality is None:
        comments.extend(_generic_gate_comments(paper_content, refs, abstract, figures))

    if not _has_any(abstract, _ABSTRACT_RESULT_TERMS):
        comments.append(
            _comment("minor", "Abstract", "Abstract should include specific quantitative results.")
        )

    # 9. Novelty
    all_text = " ".join(_get_full_text(s) for s in sections)
    if not _has_any(all_text, _NOVELTY_TERMS):
        comments.append(
            _comment(
                "major",
                "Novelty",
                "The manuscript should clearly state its novel contributions compared to "
                "existing work.",
            )
        )

    # Decision
    major_count = sum(1 for c in comments if c["severity"] == "major")
    minor_count = sum(1 for c in comments if c["severity"] == "minor")

    if major_count == 0 and minor_count <= 2:
        decision = "Accept with minor revisions"
    elif major_count == 0:
        decision = "Minor revision required"
    elif major_count <= 2:
        decision = "Major revision required"
    elif major_count <= 5:
        decision = "Major revision required (significant concerns)"
    else:
        decision = "Reject and resubmit"

    return {
        "decision": decision,
        "major_issues": major_count,
        "minor_issues": minor_count,
        "total_issues": len(comments),
        "comments": comments,
        "study_type": study_type,
        "quality": None
        if quality is None
        else {
            "passed": quality.get("passed"),
            "score": quality.get("score"),
            "critical_failures": [c["name"] for c in critical_failures(quality)],
        },
        "summary": (
            f"Review Decision: {decision}\n"
            f"Issues found: {major_count} major, {minor_count} minor\n"
            + (
                "\n".join(
                    f"  [{c['severity'].upper()}] ({c['section']}) {c['comment']}" for c in comments
                )
            )
        ),
    }


def _generic_gate_comments(paper_content: dict, refs: list, abstract: str, figures) -> list:
    """Reference / figure / table / length comments for a review without a journal.

    The thresholds are check_paper's (CLAUDE.md): hard minimums are major.
    """
    comments = []
    if len(refs) < MIN_REFERENCES:
        comments.append(
            _comment(
                "major",
                "References",
                f"Only {len(refs)} references cited (minimum {MIN_REFERENCES}). A comprehensive "
                "literature review typically requires 20-40 references for a full-length "
                "research paper.",
            )
        )
    recent_count = sum(1 for r in refs if _has_recent_year(r))
    if refs and recent_count / len(refs) < MIN_RECENT_RATIO:
        comments.append(
            _comment(
                "minor",
                "References",
                f"Only {recent_count}/{len(refs)} references are from the last {RECENT_YEARS} "
                "years. Include more recent publications to demonstrate awareness of current "
                "developments.",
            )
        )
    figure_list = list_of(figures)
    n_figs = len(figure_list) if figure_list else len(list_of(paper_content.get("figure_captions")))
    n_tables = len(list_of(paper_content.get("tables")))
    if n_figs < MIN_FIGURES:
        comments.append(
            _comment(
                "major",
                "Figures",
                f"Only {n_figs} figures (minimum {MIN_FIGURES}). Add visualizations that support "
                "the analysis.",
            )
        )
    if n_tables < MIN_TABLES:
        comments.append(
            _comment(
                "major",
                "Tables",
                f"Only {n_tables} tables (minimum {MIN_TABLES}). Include comparison tables.",
            )
        )
    body_words = _count_body_words(paper_content)
    if body_words < MIN_BODY_WORDS:
        comments.append(
            _comment(
                "major",
                "Length",
                f"The body has {body_words} words (minimum {MIN_BODY_WORDS}).",
            )
        )
    abstract_words = len(abstract.split())
    if abstract_words < 100 * _length_factor(abstract):
        comments.append(
            _comment(
                "minor",
                "Abstract",
                f"Abstract is very brief ({abstract_words} words). Include purpose, methods, key "
                "results, and conclusions.",
            )
        )
    return comments


def _comment(severity: str, section: str, comment: str) -> dict:
    return {"severity": severity, "section": section, "comment": comment}


def _find_section(sections: list, keyword: str) -> dict:
    """Return the first section whose heading contains *keyword* (case-insensitive)."""
    for s in iter_sections(sections):
        if keyword.upper() in text_of(s.get("heading")).upper():
            return s
    return None


def _section_for(sections: list, heading: str | None) -> dict | None:
    """Return the section (or nested subsection) whose heading is *heading*."""
    if not heading:
        return None
    stack = list(iter_sections(sections))
    while stack:
        sec = stack.pop(0)
        if text_of(sec.get("heading")).strip() == heading:
            return sec
        stack.extend(iter_sections(sec.get("subsections")))
    return None


def _category_sections(paper_content: dict, categories: list) -> list:
    """Sections/subsections classified into *categories*, plus positionally inferred ones.

    A heading :func:`analyze_sections` assigns to a category by position (an
    unrecognised heading between Introduction and Results is the methods section)
    is included too.
    """
    out = category_sections(paper_content, categories)
    found = analyze_sections(paper_content, None)["found"]
    for cat in categories:
        sec = _section_for(paper_content.get("sections"), found.get(cat))
        if sec is not None and all(sec is not s for s in out):
            out.append(sec)
    return out


def _category_full_text(paper_content: dict, categories: list) -> str:
    """Text of every section/subsection classified into one of *categories*."""
    return " ".join(_get_full_text(s) for s in _category_sections(paper_content, categories))


def _get_full_text(section: dict) -> str:
    """Section content plus all nested subsection content."""
    parts = [text_of(section.get("content"))]
    for sub in iter_sections(section.get("subsections")):
        parts.append(_get_full_text(sub))
    return " ".join(p for p in parts if p)


def _has_recent_year(ref: str, years: int = RECENT_YEARS) -> bool:
    current_year = datetime.date.today().year
    year = extract_year(ref, current_year)
    return year is not None and year >= current_year - years
