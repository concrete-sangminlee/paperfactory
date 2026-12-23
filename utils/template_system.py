"""Paper template system for common research types.

Provides skeleton paper_content dicts with pre-filled section headings,
suggested content outlines, and recommended figure/table plans.
"""

import copy

from utils.guidelines import load_guideline, resolve_journal_key

TEMPLATES = {
    "ml_comparison": {
        "name": "ML Model Comparison Study",
        "description": "Compare multiple ML/DL models on the same dataset with cross-validation",
        "sections": [
            {
                "heading": "INTRODUCTION",
                "outline": [
                    "Problem statement and engineering motivation",
                    "Literature review of existing ML approaches (15+ refs)",
                    "Research gaps: lack of systematic comparison, missing feature analysis",
                    "Objectives: (1) compare N models, (2) feature importance, (3) error analysis",
                ],
            },
            {
                "heading": "METHODOLOGY",
                "subsections": [
                    {
                        "heading": "Data description",
                        "outline": ["Source, size, features, target variable"],
                    },
                    {
                        "heading": "Feature engineering",
                        "outline": ["Feature categories, extraction methods, normalization"],
                    },
                    {
                        "heading": "ML models",
                        "outline": ["Model architectures, hyperparameters, training details"],
                    },
                    {
                        "heading": "Evaluation protocol",
                        "outline": [
                            "K-fold CV, metrics (R², RMSE, MAE or Accuracy, F1)",
                            "Model comparison on the same folds: corrected resampled t-test "
                            "(Nadeau and Bengio, 2003; stats_utils.corrected_resampled_ttest), "
                            "Holm-adjusted for 3+ models -- never a plain paired t-test or "
                            "RM-ANOVA on fold scores",
                        ],
                    },
                ],
            },
            {
                "heading": "RESULTS AND DISCUSSION",
                "subsections": [
                    {
                        "heading": "Overall performance comparison",
                        "outline": ["Table + scatter plots"],
                    },
                    {
                        "heading": "Feature importance analysis",
                        "outline": ["Bar chart, physical interpretation"],
                    },
                    {
                        "heading": "Comparison with existing studies",
                        "outline": ["Literature comparison (3+ studies)"],
                    },
                    {
                        "heading": "Error analysis",
                        "outline": ["Residuals, Q-Q plot, parameter-dependent errors"],
                    },
                ],
            },
            {
                "heading": "CONCLUSIONS",
                "outline": [
                    "Summary of key findings (numbered)",
                    "Limitations (3+)",
                    "Future work directions",
                ],
            },
        ],
        "figures_plan": [
            "Data distribution/visualization",
            "Feature importance ranking",
            "Model comparison scatter plots",
            "Cross-validation box plots",
            "Error analysis (residuals, Q-Q)",
            "Parameter-dependent error plot",
        ],
        "tables_plan": [
            "Overall performance comparison",
            "Cross-validation statistics (mean ± std)",
            "Feature summary table",
            "Dataset parameters",
        ],
    },
    "experimental": {
        "name": "Experimental Study",
        "description": "Wind tunnel, shake table, or material testing with data analysis",
        "sections": [
            {
                "heading": "INTRODUCTION",
                "outline": [
                    "Engineering context and motivation",
                    "Review of previous experimental studies",
                    "Limitations of existing data/knowledge",
                    "Scope and objectives of the present study",
                ],
            },
            {
                "heading": "EXPERIMENTAL PROGRAM",
                "subsections": [
                    {"heading": "Test specimens", "outline": ["Geometry, materials, fabrication"]},
                    {
                        "heading": "Test setup and instrumentation",
                        "outline": ["Equipment, sensors, data acquisition"],
                    },
                    {"heading": "Loading protocol", "outline": ["Loading type, rate, sequence"]},
                ],
            },
            {
                "heading": "RESULTS",
                "subsections": [
                    {"heading": "Observed behavior", "outline": ["Failure modes, crack patterns"]},
                    {
                        "heading": "Load-displacement response",
                        "outline": ["Hysteresis curves, envelope curves"],
                    },
                    {"heading": "Strain distribution", "outline": ["Strain gauge data analysis"]},
                ],
            },
            {
                "heading": "DISCUSSION",
                "subsections": [
                    {
                        "heading": "Comparison with code predictions",
                        "outline": ["ACI, ASCE, Eurocode comparison"],
                    },
                    {"heading": "Parametric effects", "outline": ["Effect of key variables"]},
                    {"heading": "Design implications", "outline": ["Practical recommendations"]},
                ],
            },
            {
                "heading": "CONCLUSIONS",
                "outline": [
                    "Key experimental findings",
                    "Comparison with analytical predictions",
                    "Practical design recommendations",
                    "Limitations and future work",
                ],
            },
        ],
        "figures_plan": [
            "Test setup photograph/schematic",
            "Specimen geometry and reinforcement details",
            "Failure mode photographs",
            "Load-displacement curves",
            "Strain distribution plots",
            "Parametric comparison charts",
        ],
        "tables_plan": [
            "Specimen details and material properties",
            "Test matrix",
            "Summary of test results",
            "Comparison with code predictions",
        ],
    },
    "numerical": {
        "name": "Numerical/Computational Study",
        "description": "FEM, CFD, or other computational analysis with validation",
        "sections": [
            {
                "heading": "INTRODUCTION",
                "outline": [
                    "Problem background",
                    "Review of numerical studies",
                    "Limitations of existing approaches",
                    "Objectives and scope",
                ],
            },
            {
                "heading": "NUMERICAL MODEL",
                "subsections": [
                    {"heading": "Model description", "outline": ["Software, element types, mesh"]},
                    {"heading": "Material models", "outline": ["Constitutive laws, parameters"]},
                    {
                        "heading": "Boundary conditions and loading",
                        "outline": ["Supports, loads, analysis type"],
                    },
                    {
                        "heading": "Model validation",
                        "outline": ["Comparison with experimental data"],
                    },
                ],
            },
            {
                "heading": "PARAMETRIC STUDY",
                "subsections": [
                    {
                        "heading": "Parameters investigated",
                        "outline": ["Variable ranges, analysis matrix"],
                    },
                    {"heading": "Results", "outline": ["Effect of each parameter"]},
                ],
            },
            {
                "heading": "DISCUSSION",
                "outline": [
                    "Physical interpretation of results",
                    "Comparison with analytical solutions",
                    "Practical implications",
                ],
            },
            {
                "heading": "CONCLUSIONS",
                "outline": [
                    "Model validation results",
                    "Key parametric findings",
                    "Design recommendations",
                    "Limitations",
                ],
            },
        ],
        "figures_plan": [
            "FEM mesh and model geometry",
            "Validation: numerical vs experimental",
            "Deformation/stress contour plots",
            "Parametric study results",
            "Sensitivity analysis charts",
            "Design chart/nomogram",
        ],
        "tables_plan": [
            "Material properties used",
            "Model validation comparison",
            "Parametric study matrix",
            "Summary of key results",
        ],
    },
    "review": {
        "name": "Review/State-of-the-Art Paper",
        "description": "Comprehensive literature review with classification and gap analysis",
        "sections": [
            {
                "heading": "INTRODUCTION",
                "outline": [
                    "Topic definition and scope",
                    "Motivation for the review",
                    "Review methodology (search strategy, databases, criteria)",
                    "Paper organization",
                ],
            },
            {
                "heading": "CLASSIFICATION FRAMEWORK",
                "outline": [
                    "Taxonomy of reviewed studies",
                    "Classification criteria",
                ],
            },
            {
                "heading": "REVIEW OF METHODS",
                "subsections": [
                    {
                        "heading": "Category 1",
                        "outline": ["Methods, key findings, strengths/limitations"],
                    },
                    {
                        "heading": "Category 2",
                        "outline": ["Methods, key findings, strengths/limitations"],
                    },
                    {
                        "heading": "Category 3",
                        "outline": ["Methods, key findings, strengths/limitations"],
                    },
                ],
            },
            {
                "heading": "DISCUSSION",
                "subsections": [
                    {
                        "heading": "Comparative analysis",
                        "outline": ["Performance comparison across categories"],
                    },
                    {
                        "heading": "Research gaps",
                        "outline": ["Identified gaps and unresolved challenges"],
                    },
                    {"heading": "Future directions", "outline": ["Promising research directions"]},
                ],
            },
            {
                "heading": "CONCLUSIONS",
                "outline": [
                    "Summary of the state of the art",
                    "Key research gaps",
                    "Recommended future research priorities",
                ],
            },
        ],
        "figures_plan": [
            "Publication trend chart (papers per year)",
            "Classification taxonomy diagram",
            "Distribution of reviewed studies by application and structure type",
            "Performance comparison chart",
            "Summary of datasets and validation strategies in reviewed studies",
            "Research gap visualization",
        ],
        "tables_plan": [
            "Summary of reviewed studies",
            "Method comparison matrix",
            "Research gap classification",
        ],
    },
}


def list_templates() -> list:
    """List available paper templates."""
    return [
        {"key": k, "name": v["name"], "description": v["description"]} for k, v in TEMPLATES.items()
    ]


def get_template(template_key: str) -> dict:
    """Get a specific template (an independent copy; mutating it is safe).

    Keys are case-insensitive and may use hyphens or spaces ("ML-Comparison").
    """
    key = template_key
    if isinstance(key, str):
        key = key.strip().lower().replace("-", "_").replace(" ", "_")
    if key not in TEMPLATES:
        available = ", ".join(TEMPLATES.keys())
        raise KeyError(f"Unknown template '{template_key}'. Available: {available}")
    return copy.deepcopy(TEMPLATES[key])


def _outline_text(outline: list) -> str:
    return "[OUTLINE]\n" + "\n".join(f"- {item}" for item in outline) if outline else ""


def generate_skeleton(template_key: str, topic: str = "", journal_key: str = "") -> dict:
    """Generate a paper_content skeleton from a template.

    Returns a paper_content dict with pre-filled section headings and
    outline comments that can be filled in during the pipeline.  Every
    placeholder ("[FILL ...]", "[PLAN] ...", "[OUTLINE]") and every planned
    table without rows fails the critical ``placeholders`` gate of
    :func:`utils.quality_checker.check_paper` (and blocks ``paperfactory export
    --strict`` / ``finalize``) until it is replaced by real content.

    If ``journal_key`` is given it is validated (and normalised, e.g.
    ``"JWEIA"`` -> ``"jweia"``) through :mod:`utils.guidelines`; the journal's
    abstract word limit and keyword count are used in the placeholders, and the
    skeleton follows ``manuscript_structure.sections`` and the journal's
    required elements: highlights, Practical Applications (ASCE), Research
    Significance section (ACI), novelty statement (EESD), CRediT / Author
    Contributions, Funding and the declarations (see ``_apply_journal_structure``).

    Raises
    ------
    KeyError
        Unknown ``template_key``.
    utils.guidelines.UnknownJournalError
        Unknown ``journal_key`` (a ``FileNotFoundError``/``ValueError`` subclass).
    """
    template = get_template(template_key)
    canonical_key = template_key.strip().lower().replace("-", "_").replace(" ", "_")

    structure = {}
    if journal_key:
        journal_key = resolve_journal_key(journal_key)
        structure = load_guideline(journal_key).get("manuscript_structure", {})
    word_limit = structure.get("abstract_word_limit") or 250
    keywords_count = structure.get("keywords_count") or "3-7"

    sections = []
    for sec_template in template["sections"]:
        section = {
            "heading": sec_template["heading"],
            "content": _outline_text(sec_template.get("outline", [])),
        }

        subsections = []
        for sub_template in sec_template.get("subsections", []):
            subsections.append(
                {
                    "heading": sub_template["heading"],
                    "content": _outline_text(sub_template.get("outline", [])),
                }
            )

        if subsections:
            section["subsections"] = subsections
        sections.append(section)

    skeleton = {
        "title": f"[FILL] {topic}" if topic else "[FILL TITLE]",
        "authors": "[FILL AUTHORS]",
        "abstract": f"[FILL ABSTRACT — max {word_limit} words]",
        "keywords": f"[FILL KEYWORDS — {keywords_count} terms separated by semicolons]",
        "sections": sections,
        "tables": [
            {"caption": f"[PLAN] {t}", "headers": [], "rows": []}
            for t in template.get("tables_plan", [])
        ],
        "references": [],
        "figure_captions": [f"[PLAN] {f}" for f in template.get("figures_plan", [])],
        "data_availability": "[FILL]",
        "_template": canonical_key,
        "_journal": journal_key,
    }
    skeleton["ai_declaration"] = "[FILL generative-AI declaration]"
    skeleton["conflict_of_interest"] = "[FILL competing-interest declaration]"
    if journal_key:
        _apply_journal_structure(skeleton, load_guideline(journal_key), canonical_key)
    elif structure.get("highlights_required") or structure.get("highlights_recommended"):
        skeleton["highlights"] = ["[FILL HIGHLIGHT — 3-5 bullet points, max 85 characters each]"]
    return skeleton


def _guideline_names(structure: dict) -> list:
    return [str(n).strip().lower() for n in structure.get("sections") or []]


_KOREAN_HEADINGS = {
    "INTRODUCTION": "서론",
    "METHODOLOGY": "연구 방법",
    "EXPERIMENTAL PROGRAM": "실험 방법",
    "NUMERICAL MODEL": "수치해석 모델",
    "PARAMETRIC STUDY": "매개변수 해석 결과",
    "CLASSIFICATION FRAMEWORK": "분류 체계",
    "REVIEW OF METHODS": "기존 방법 검토",
    "RESULTS": "결과",
    "DISCUSSION": "고찰",
    "RESULTS AND DISCUSSION": "결과 및 고찰",
    "CONCLUSIONS": "결론",
}


def _apply_bilingual_front_matter(skeleton: dict, structure: dict) -> None:
    """Korean headings and the English front matter of journals with an English abstract."""
    skeleton["language"] = "ko"
    skeleton["abstract"] = "[FILL KOREAN ABSTRACT]"
    skeleton["title_en"] = "[FILL ENGLISH TITLE]"
    skeleton["authors_en"] = "[FILL ENGLISH AUTHOR NAMES]"
    skeleton["abstract_en"] = (
        f"[FILL ENGLISH ABSTRACT — max {structure.get('abstract_word_limit') or 250} words]"
    )
    skeleton["keywords_en"] = (
        f"[FILL ENGLISH KEYWORDS — {structure.get('keywords_count') or '3-7'} terms "
        "separated by semicolons]"
    )
    for section in skeleton["sections"]:
        section["heading"] = _KOREAN_HEADINGS.get(section["heading"], section["heading"])


def _apply_journal_structure(skeleton: dict, guideline: dict, template_key: str) -> None:
    """Add the journal's required elements and sections (``manuscript_structure``).

    * front/back matter the journal lists or requires: highlights (with the
      journal's count and character limit), Practical Applications (ASCE),
      novelty statement (EESD), CRediT statement or MDPI Author Contributions,
      Funding, author agreement / data-driven policy reminders (EESD);
    * body sections of ``manuscript_structure.sections`` that the template does
      not cover (e.g. ACI "RESEARCH SIGNIFICANCE" right after the Introduction,
      separate Results/Discussion), found with the same matcher as
      ``check_paper()``'s ``journal_sections`` check;
    * Korean headings and English title, authors, abstract and keywords when the
      journal takes a Korean manuscript with an English abstract.
    """
    from utils.quality_checker import (
        analyze_sections,
        classify_heading,
        highlight_rules,
        journal_requirements,
        missing_mandatory_sections,
    )

    structure = guideline.get("manuscript_structure", {}) or {}
    names = _guideline_names(structure)
    req = journal_requirements(guideline)

    if req["highlights"] or "highlights" in names:
        rules = highlight_rules(guideline)
        lo, hi = rules.get("min") or 3, rules.get("max") or 5
        max_chars = rules.get("max_chars") or 85
        skeleton["highlights"] = [
            f"[FILL HIGHLIGHT {i + 1} — {lo}-{hi} bullet points, max {max_chars} characters each]"
            for i in range(lo)
        ]
    if structure.get("practical_applications") or "practical applications" in names:
        skeleton["practical_applications"] = (
            "[FILL PRACTICAL APPLICATIONS — 150-200 words, plain language for practitioners]"
        )
    if req["novelty_statement"]["required"]:
        skeleton["novelty_statement"] = "[FILL novelty statement — bulleted, < 100 words]"
    if "author contributions" in names:
        skeleton["author_contributions"] = "[FILL author contributions (CRediT roles)]"
    elif structure.get("credit_author_statement") or "credit author statement" in names:
        skeleton["credit_statement"] = "[FILL CRediT author statement]"
    if "funding" in names:
        skeleton["funding"] = "[FILL funding statement]"
    if req["author_agreement"]:
        skeleton["author_agreement"] = "[FILL author agreement — confirm all authors agreed]"
    if req["data_driven_policy"]:
        skeleton["data_driven_policy_statement"] = (
            "[FILL compliance with the journal's data-driven methods policy]"
        )

    sections = skeleton["sections"]
    for name in analyze_sections(skeleton, guideline)["missing"]:
        cats = classify_heading(name)
        heading = name.upper()
        if "research_significance" in cats:
            limit = req["research_significance"].get("max_words") or 100
            new = {
                "heading": heading,
                "content": _outline_text(
                    [f"Significance of the work to the research community (max {limit} words)"]
                ),
            }
            position = 1 + next(
                (
                    i
                    for i, s in enumerate(sections)
                    if "introduction" in classify_heading(s["heading"])
                ),
                -1,
            )
            sections.insert(position, new)
            continue
        if "results" in cats:
            discussion = next(
                (s for s in sections if classify_heading(s["heading"]) == ["discussion"]), None
            )
            combined = next(
                (
                    s
                    for s in sections
                    if {"results", "discussion"} <= set(classify_heading(s["heading"]))
                ),
                None,
            )
            if discussion is not None and "discussion" in cats:
                discussion["heading"] = heading
                continue
            if combined is not None and "discussion" not in cats:
                combined["heading"] = heading
                index = sections.index(combined)
                sections.insert(
                    index + 1,
                    {
                        "heading": "DISCUSSION",
                        "content": _outline_text(
                            ["Interpretation", "Comparison with prior studies", "Limitations"]
                        ),
                    },
                )
                continue
            if discussion is not None and template_key == "review":
                discussion["heading"] = "RESULTS AND DISCUSSION"
                continue
        conclusions = next(
            (i for i, s in enumerate(sections) if "conclusions" in classify_heading(s["heading"])),
            len(sections),
        )
        sections.insert(
            conclusions,
            {"heading": heading, "content": _outline_text([f"Content of the {name} section"])},
        )
    for name in [
        *(structure.get("mandatory_sections") or []),
        *(structure.get("mandatory_statements") or []),
    ]:
        if name in missing_mandatory_sections(skeleton, guideline):
            sections.append({"heading": name, "content": f"[FILL {name}]"})
    if structure.get("abstract_language") == "en":
        _apply_bilingual_front_matter(skeleton, structure)
