"""Validate generated paper content against journal quality criteria.

Besides :func:`check_paper`, this module hosts the paper_content helpers the
other checkers (submission checklist, AI reviewer) share:

* tolerant accessors -- :func:`text_of`, :func:`list_of`, :func:`iter_sections`,
  :func:`parse_keywords`, :func:`parse_highlights` (``None`` values, keywords
  given as a list or as a ``"a; b"`` / ``"a, b"`` string, highlights given as a
  newline-separated string, ...);
* journal rules read from the guideline -- :func:`parse_range`,
  :func:`highlight_rules`, :func:`journal_requirements`;
* :func:`analyze_sections` -- maps the guideline's
  ``manuscript_structure.sections`` onto the paper's headings using synonyms
  ("Methods", "Materials and Methods", "Proposed framework", numbered
  headings, Korean headings, a combined "Results and Discussion", ...), and
  maps front/back matter (Abstract, Highlights, References, Data
  Availability, ...) onto the matching paper_content fields;
* the shared gate helpers -- :func:`resolve_figures`, :func:`find_placeholders`,
  :func:`count_limitations`, :func:`count_prior_comparisons`,
  :func:`critical_failures`.

Severity model (shared by :func:`check_paper`,
:func:`utils.submission_utils.submission_checklist` and
:func:`utils.ai_reviewer.review_paper`)
-----------------------------------------------------------------------------

Every check has one severity:

* ``critical`` -- a CLAUDE.md hard minimum (body >= 6,000 words, >= 6 figure
  files, >= 15 unique references, Introduction/Conclusions (at a conference only
  when its guideline lists them), title, abstract,
  citations consistent with the reference list, no template placeholders) or
  an item the *journal guideline* makes mandatory (abstract/title/keyword
  limits, required highlights, graphical abstract, data availability,
  competing-interest and generative-AI declarations, novelty statement,
  Research Significance, word-equivalent cap, ...).  Any failed critical check
  makes ``passed`` False; the submission checklist is then never ``ready`` and
  the reviewer never returns an "Accept"/"Minor revision" decision.
* ``warning`` -- CLAUDE.md quality targets and journal recommendations
  (>= 3 tables, >= 50 % recent references, >= 3 comparisons with prior work,
  >= 3 limitations, journal structure, optional sections, length estimates).
  They lower the score and become checklist advisory items / reviewer minor
  comments.
* ``info`` -- informational only.

Score (0-100)
-------------

``score = 100 - sum(penalty)`` over failed checks, where
``penalty = weight * (0.5 + 0.5 * shortfall)`` with the fixed weights
``critical 20 / warning 5 / info 1`` (:data:`SEVERITY_WEIGHTS`) and
``shortfall`` in [0, 1] the relative distance from the limit for numeric
checks (``1 - value/minimum`` or ``(value - maximum)/maximum``; 1 for pass/fail
checks).  The weights do not depend on how many checks a journal has, so the
same defect costs the same everywhere.  The result is then banded: a paper with
any failed critical check scores at most :data:`FAIL_SCORE_CAP` (59), a paper
that passes every critical check at least :data:`PASS_SCORE_FLOOR` (60), so the
score never contradicts PASS/FAIL.  Each check reports its ``penalty``.
"""

from __future__ import annotations

import datetime
import os
import re

from utils.guidelines import (  # noqa: F401  (GUIDELINES_DIR re-exported)
    GUIDELINES_DIR,
    load_guideline,
    reference_style_family,
)
from utils.reference_model import parse_reference
from utils.reference_utils import (
    check_duplicates,
    detect_citation_style,
    extract_year,
    has_doi,
    normalize_references,
    strip_numbering,
)
from utils.rule_sources import rule_source, source_note

MIN_BODY_WORDS = 6000
MIN_FIGURES = 6
MIN_TABLES = 3
MIN_REFERENCES = 15
MIN_RECENT_RATIO = 0.5
MIN_COMPARISONS = 3
MIN_LIMITATIONS = 3
RECENT_YEARS = 5
PAGE_ESTIMATE_MARGIN = 0.5

DEFAULT_HIGHLIGHT_RULES = {"min": 3, "max": 5, "max_chars": 85}

SEVERITY_CRITICAL = "critical"
SEVERITY_WARNING = "warning"
SEVERITY_INFO = "info"
SEVERITY_WEIGHTS = {SEVERITY_CRITICAL: 20, SEVERITY_WARNING: 5, SEVERITY_INFO: 1}
FAIL_SCORE_CAP = 59
PASS_SCORE_FLOOR = 60

IMAGE_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
    ".eps",
    ".pdf",
    ".svg",
    ".gif",
    ".bmp",
)

_RASTER_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".gif", ".bmp")

PLACEHOLDER_RE = re.compile(
    r"\[\s*(?:FILL|PLAN|OUTLINE|TODO|TBD|PLACEHOLDER|INSERT|CITATION NEEDED|NAME OF|TOOL NAME|"
    r"AUTHOR NAMES?|FUNDER NAME|GRANT NUMBERS?)\b[^\]]*\]"
    r"|\[\?+\]"
    r"|\b(?:Figs?|Figures?|Tables?|Eqs?|Sections?|Refs?)\.?\s*\?\?"
    r"|lorem ipsum",
    re.IGNORECASE,
)
_SLOT_RE = re.compile(
    r"\[\s*YOUR\b[^\]]*\]|<insert [^>]*here>"
    r"|(?<!')\[(?-i:REF|CITE)\]"
    r"(?!(?:[\s,]*(?:and|or)?\s*\[\w+\])*\s*"
    r"(?:(?:token|tag|marker|symbol|placeholder)s?\b|토큰|태그|기호))",
    re.IGNORECASE,
)
_QUOTED_RE = re.compile(
    "(?<!\\d)\"[^\"]*\"|\u201c[^\u201d]*\u201d|``[^`']{0,300}''|`[^`]*`"
    r"|\b(?i:token|marker)\s+\[\w+\]"
    r"|\b(?i:tokens|markers)\s+(?:\[\w+\][\s,]*(?:and\b|or\b)?\s*){2,}"
)
_DEBT_LIST_RE = re.compile(
    r"\b(?:TODO|FIXME|HACK|XXX)s?(?:(?:\s*[/,]\s*(?:(?:and|or)\s+)?|\s+(?:and|or)\s+)"
    r"(?:TODO|FIXME|HACK|XXX)s?\b)+"
)
_DEBT_NOUN_RE = re.compile(
    r"\bTODOs?[\s-]+(?:comment|marker|tag|annotation|keyword)s?\b|\bTODO\s*(?:주석|표시|태그)"
)
_TODO_NOUN_RE = re.compile(r"\b(?:[Aa]n?|[Ee]ach|[Ee]very|contain(?:s|ing)?) TODOs?\b(?!\s*[:(])")
_BARE_PLACEHOLDER_RE = re.compile(
    r"(?<![\"'`\u2018\u201c])(?<!such as )(?<!FIXME, )(?<!FIXME and )(?<!Part )"
    r"(?<![A-Za-z0-9_])(?:TODO(?!,? (?:and|or)\b|, FIXME\b)|TBD|(?!XXX-[A-Z]\d)XXX+)"
    r"(?![A-Za-z0-9_])"
    r"(?![\s-]+(?:comment|marker|tag|annotation|keyword)s?\b)"
)
_TBD_ACRONYM_RE = re.compile(
    r"\b(?!to[\s-]be|th(?:e|is|at)\b)t\w*[\s-]+b\w*[\s-]+d\w*(?:\s*\(TBD(?:,\s*\w+)?\)|,\s*TBD\))",
    re.IGNORECASE,
)
_DECLARATION_PLACEHOLDER_RE = re.compile(r"\[\s*(?:REASON|TOOL)\b[^\]]*\]", re.IGNORECASE)

COI_RE = re.compile(
    r"competing (?:financial )?interests?|conflict(?:s|ing)? (?:of )?interests?|"
    r"nothing to declare|이해\s*(?:상충|충돌|관계(?!자))",
    re.IGNORECASE,
)
AI_USE_RE = re.compile(
    r"generative ai|\bai[- ]assisted|artificial intelligence|large language model|\bllms?\b|"
    r"chatgpt|\bclaude\b|\bgpt-?\d|\bpaperfactory\b|\bai (?:tool|model|agent|system)s?\b|"
    r"생성형\s*(?:ai|인공지능)|인공지능\s*도구|ai\s*(?:도구|사용)",
    re.IGNORECASE,
)

COI_HEADING = (
    r"competing interest|conflicts? of interest|conflicting interest|"
    r"(?:declaration|disclosure)s? of interest|이해\s*(?:상충|충돌)|"
    r"^이해\s*관계$|이해\s*관계(?!자).*(?:상충|충돌|선언|공개|명시|고지|없음)"
)
DATA_HEADING = (
    r"data[- ]availability|availability of (?:the )?data|data and code availability|"
    r"(?:데이터|자료)(?:의)?\s*(?:가용성|이용\s*가능성)"
)
AI_HEADING = (
    r"generative ai|genai|use of ai\b|"
    r"ai[- ]assisted (?:language |text )?(?:editing|technolog|tool|writing|copy)|"
    r"^(?:use|usage|declaration|disclosure) of (?:ai|llms?|large language models?)"
    r"(?= (?:use|usage|tools?)\b|$)|"
    r"content generated by ai|"
    r"^(?:ai|llms?|large language models?)(?: tools?)?"
    r"(?: (?:use|usage|methodology|disclosure|statement|declaration))+$|"
    r"(?:생성형\s*(?:ai|인공지능)|(?:ai|인공지능)\s*도구).*(?:사용|활용)$|"
    r"(?:ai|인공지능).*(?:공개|선언|고지|명시|내역|여부)$"
)
COI_FIELDS = (
    "conflict_of_interest",
    "conflicts_of_interest",
    "competing_interests",
    "declaration_of_interest",
    "declaration_of_competing_interest",
)
AI_FIELDS = ("ai_declaration", "generative_ai_declaration", "declaration_of_generative_ai")

MANUAL_REFERENCE_TYPES = {
    "standard",
    "book",
    "chapter",
    "report",
    "thesis",
    "web",
    "conference",
}


def check_paper(
    paper_content: dict,
    journal_key: str,
    figures: list = None,
    verify_references: bool = False,
    compiled: dict | None = None,
) -> dict:
    """Run all quality checks on a paper_content dict.

    Parameters
    ----------
    paper_content:
        Dict with keys: title, authors, abstract, keywords, sections,
        references, tables, figure_captions, highlights, etc.  Optional keys
        read by the gates: ``figures`` (figure file paths, used when *figures*
        is not given), ``graphical_abstract`` (image path),
        ``conflict_of_interest``, ``ai_declaration``, ``novelty_statement``,
        ``limitations`` / ``comparisons`` (lists from Step 4) and
        ``ai_generated_figures`` (paths of AI-generated images, e.g. PaperBanana
        output), ``text_authorship`` (``"human"`` when the authors wrote the
        text, required by venues that ban AI-written text) and
        ``manually_verified_references`` (see :func:`manually_verified`).
    journal_key:
        Key matching a journal guideline (e.g. "jweia").
    figures:
        Optional list of figure file paths.  Only distinct, readable image files
        count toward the figure minimum; missing, unreadable or repeated files
        fail the critical ``figure_files`` check.  Without any figure files the
        count falls back to the (non placeholder) figure captions and a
        ``figure_files`` warning says so.
    verify_references:
        When True, also look every reference up on Crossref (network access;
        see :mod:`utils.reference_verifier`) and add a critical
        ``references_verified`` check.
    compiled:
        Page counts of :func:`utils.latex_build.measure_pages`; the ``page_limit``
        warning then uses them instead of an estimate.

    Returns
    -------
    dict with keys:
        - passed (bool): True if all critical checks pass
        - score (int): 0-100 quality score (formula in the module docstring)
        - checks (list[dict]): individual check results (name, passed,
          severity, message, value, limit, penalty, ...)
        - summary (str): human-readable summary
        - journal (str): the journal's full name
        - critical_failures (list[str]): names of the failed critical checks
    """
    paper_content = paper_content or {}
    guideline = load_guideline(journal_key)
    ms = guideline.get("manuscript_structure", {}) or {}
    req = journal_requirements(guideline)
    checks: list[dict] = []

    def add(name, passed, severity, message, value=None, limit=None, shortfall=None, **extra):
        check = {
            "name": name,
            "passed": bool(passed),
            "value": value,
            "severity": severity,
            "message": message,
        }
        if limit is not None:
            check["limit"] = limit
        if shortfall is not None:
            check["shortfall"] = round(min(max(float(shortfall), 0.0), 1.0), 3)
        if source := rule_source(guideline, name, severity == SEVERITY_CRITICAL):
            check["rule_source"] = source
        check.update(extra)
        checks.append(check)
        return check

    placeholders = find_placeholders(paper_content)
    add(
        "placeholders",
        not placeholders,
        SEVERITY_CRITICAL,
        "Placeholders: none"
        if not placeholders
        else f"Unfilled template placeholders / empty tables in: {', '.join(placeholders[:10])}"
        + (" ..." if len(placeholders) > 10 else ""),
        value=placeholders,
    )

    abstract_text, abstract_label = abstract_for_limit(paper_content, guideline)
    abstract_words = len(abstract_text.split())
    abstract_limit = ms.get("abstract_word_limit") or 300
    add(
        "abstract_word_count",
        0 < abstract_words <= abstract_limit,
        SEVERITY_CRITICAL,
        f"{abstract_label}: {abstract_words} words (limit: {abstract_limit})"
        + (
            " -- add the English abstract (abstract_en)"
            if not abstract_words and abstract_label != "Abstract"
            else ""
        ),
        value=abstract_words,
        limit=abstract_limit,
        shortfall=1.0 if not abstract_words else _over(abstract_words, abstract_limit),
    )
    abstract_min = ms.get("abstract_word_minimum")
    if abstract_min:
        add(
            "abstract_word_minimum",
            abstract_words >= abstract_min,
            SEVERITY_WARNING,
            f"Abstract: {abstract_words} words (journal minimum: {abstract_min})",
            value=abstract_words,
            limit=abstract_min,
            shortfall=_under(abstract_words, abstract_min),
        )
    abstract_chars = len(abstract_text.strip())
    abstract_char_limit = ms.get("abstract_char_limit")
    if abstract_char_limit:
        add(
            "abstract_char_limit",
            abstract_chars <= abstract_char_limit,
            SEVERITY_CRITICAL,
            f"{abstract_label}: {abstract_chars} characters (limit: {abstract_char_limit})",
            value=abstract_chars,
            limit=abstract_char_limit,
            shortfall=_over(abstract_chars, abstract_char_limit),
        )

    body_words = _count_body_words(paper_content)
    min_body = min_body_words(guideline)
    add(
        "body_word_count",
        body_words >= min_body,
        SEVERITY_CRITICAL,
        f"Body: {body_words} words (min: {min_body})",
        value=body_words,
        limit=min_body,
        shortfall=_under(body_words, min_body),
    )
    word_limit = ms.get("word_limit")
    if isinstance(word_limit, int) and word_limit > 0:
        add(
            "body_word_limit",
            body_words <= word_limit,
            SEVERITY_WARNING,
            f"Body: {body_words} words (journal limit: about {word_limit} words "
            "for the whole paper)",
            value=body_words,
            limit=word_limit,
            shortfall=_over(body_words, word_limit),
        )
    char_limit = ms.get("char_limit")
    if char_limit:
        body_chars = sum(map(len, _all_section_texts(paper_content)))
        add(
            "body_char_limit",
            body_chars < char_limit,
            SEVERITY_CRITICAL,
            f"Body: {body_chars:,} characters (venue rule: fewer than {char_limit:,})",
            value=body_chars,
            limit=char_limit,
            shortfall=_over(body_chars, char_limit),
        )

    language = str(guideline.get("language") or "")
    if "korean" not in language.lower():
        korean_text = korean_parts(paper_content)
        add(
            "manuscript_language",
            not korean_text,
            SEVERITY_CRITICAL if language else SEVERITY_WARNING,
            "Manuscript language: OK"
            if not korean_text
            else f"Written in Korean: {', '.join(korean_text)}; this venue publishes in "
            f"{language or 'English (assumed; the guideline has no language)'}",
            value=korean_text,
        )

    if ms.get("english_elements"):
        non_english = non_english_elements(paper_content, guideline)
        add(
            "english_elements",
            not non_english,
            SEVERITY_WARNING,
            "English-only parts: OK"
            if not non_english
            else "Write these in English (journal rule): " + "; ".join(non_english),
            value=non_english,
        )

    analysis = analyze_sections(paper_content, guideline, figures=figures)
    paper_sections = analysis["headings"]
    missing = analysis["critical_missing"]
    add(
        "required_sections",
        len(missing) == 0,
        SEVERITY_CRITICAL,
        f"Sections: {len(paper_sections)} found" + (f", missing: {missing}" if missing else ""),
        value=paper_sections,
        missing=missing,
    )
    core_missing = analysis["missing"]
    n_core = len(analysis["required"])
    message = f"Journal structure: {n_core - len(core_missing)}/{n_core} core body sections"
    if core_missing:
        message += f", missing: {core_missing}"
    if analysis["inferred"]:
        message += f" (inferred: {analysis['inferred']})"
    add(
        "journal_sections",
        not core_missing,
        SEVERITY_WARNING,
        message,
        value=analysis["matched"],
        missing=core_missing,
        optional_missing=analysis["optional_missing"],
        inferred=analysis["inferred"],
        front_back_matter=analysis["matter"],
    )
    if ms.get("mandatory_sections") or ms.get("mandatory_statements"):
        absent = missing_mandatory_sections(paper_content, guideline)
        add(
            "mandatory_sections",
            not absent,
            SEVERITY_CRITICAL,
            "Sections the venue makes mandatory: "
            + ("present" if not absent else f"missing {', '.join(absent)}"),
            value=absent,
        )

    refs = normalize_references(paper_content.get("references"))
    duplicates = check_duplicates(refs)
    duplicate_idx = {d["index_b"] for d in duplicates}
    unique_refs = [r for i, r in enumerate(refs) if i not in duplicate_idx]
    n_refs = len(unique_refs)
    min_refs = min_references(guideline)
    add(
        "reference_count",
        n_refs >= min_refs,
        SEVERITY_CRITICAL,
        f"References: {n_refs} unique (min: {min_refs})"
        + (f"; {len(refs) - n_refs} duplicate(s) not counted" if duplicates else ""),
        value=n_refs,
        limit=min_refs,
        shortfall=_under(n_refs, min_refs),
    )
    add(
        "duplicate_references",
        not duplicates,
        SEVERITY_CRITICAL,
        "Duplicate references: none"
        if not duplicates
        else "Duplicate references: "
        + ", ".join(f"[{d['index_a'] + 1}] = [{d['index_b'] + 1}]" for d in duplicates[:8]),
        value=len(duplicates),
    )

    current_year = datetime.date.today().year
    years = [extract_year(ref, current_year) for ref in unique_refs]
    recent_count = sum(1 for y in years if y is not None and y >= current_year - RECENT_YEARS)
    recent_ratio = recent_count / max(n_refs, 1)
    add(
        "recent_references",
        recent_ratio >= MIN_RECENT_RATIO,
        SEVERITY_WARNING,
        f"Recent refs (last {RECENT_YEARS}yr): {recent_count}/{n_refs} ({recent_ratio:.0%})",
        value=f"{recent_ratio:.0%}",
        limit=f"{MIN_RECENT_RATIO:.0%}",
        shortfall=_under(recent_ratio, MIN_RECENT_RATIO),
    )

    journal_style = (guideline.get("references", {}) or {}).get("style", "")
    family = reference_style_family(journal_style)
    detected = {"numbered": "numbered", "author-date": "author_date"}.get(
        detect_citation_style(unique_refs)
    )
    if family and detected:
        add(
            "reference_style",
            detected == family,
            SEVERITY_WARNING,
            f"Reference list style: {detected.replace('_', '-')} (journal: {journal_style})",
            value=detected,
            limit=family,
        )
    if refs and (not family or not detected or detected == family):
        from utils.reference_styles import style_for_journal
        from utils.reference_utils import validate_references

        style_issues = [
            i
            for i in validate_references(refs, guideline)
            if i.get("code") in ("format", "author_limit", "numbering", "list_order")
        ]
        bad = sorted({i["index"] for i in style_issues if isinstance(i.get("index"), int)})
        example = next((i for i in style_issues if i.get("expected")), None)
        note = f"{len(bad)}/{len(refs)} entries deviate" if bad else ""
        if example:
            note += f"; e.g. #{example['index'] + 1} should read: {example['expected']}"
        elif style_issues:
            note += f"; {style_issues[0]['issue']}"
        spec = style_for_journal(guideline, "parenthetical" if detected == "author_date" else None)
        elsevier = "elsevier" in str(guideline.get("publisher", "")).lower()
        add(
            "reference_format",
            not bad,
            SEVERITY_WARNING if elsevier else SEVERITY_CRITICAL,
            f"Reference entries ({spec.name}): " + (note or "OK"),
            value=len(bad),
            limit=len(refs),
            style=spec.name,
            note=note,
        )
    if unique_refs:
        n_doi = sum(1 for r in unique_refs if has_doi(r))
        add(
            "reference_dois",
            n_doi >= 0.5 * n_refs,
            SEVERITY_WARNING,
            f"References with DOI: {n_doi}/{n_refs}",
            value=n_doi,
            limit=n_refs,
            shortfall=_under(n_doi, 0.5 * n_refs),
        )

    fig = resolve_figures(paper_content, figures)
    n_figures = fig["count"]
    min_figs = min_figures(guideline)
    message = f"Figures: {n_figures} (min: {min_figs})"
    if fig["source"] == "captions":
        message += " — counted from figure captions; no figure files supplied"
    elif fig["missing"]:
        message += f" — {len(fig['missing'])} listed file(s) not found"
    unusable = fig["invalid"] + [f"{p} (listed more than once)" for p in fig["repeated"]]
    add(
        "figure_count",
        n_figures >= min_figs,
        SEVERITY_CRITICAL,
        message,
        value=n_figures,
        limit=min_figs,
        shortfall=_under(n_figures, min_figs),
        source=fig["source"],
    )
    if fig["source"] == "files":
        add(
            "figure_files",
            not fig["missing"] and not unusable,
            SEVERITY_CRITICAL,
            f"Figure files: {len(fig['existing'])} found"
            + (f", missing: {', '.join(fig['missing'][:6])}" if fig["missing"] else "")
            + (f", unusable: {', '.join(unusable[:6])}" if unusable else ""),
            value=len(fig["existing"]),
            missing=fig["missing"],
            unusable=unusable,
        )
        if misplaced := _misnumbered_figures(fig["listed"]):
            names = [os.path.basename(p) for p in fig["listed"]]
            add(
                "figure_order",
                False,
                SEVERITY_CRITICAL if names == sorted(names) else SEVERITY_WARNING,
                "Figure order: check the files listed under another number: "
                + ", ".join(misplaced[:6]),
                value=len(misplaced),
                limit=0,
            )
        n_captions, n_listed = fig["captions"], len(fig["listed"])
        add(
            "figure_captions",
            n_captions >= n_listed,
            SEVERITY_CRITICAL,
            f"Figure captions: {n_captions} for {n_listed} figure file(s)"
            + ("" if n_captions >= n_listed else " — every figure needs a caption"),
            value=n_captions,
            limit=n_listed,
        )
        if n_captions > n_listed:
            add(
                "figure_caption_count",
                False,
                SEVERITY_WARNING,
                f"Figure captions: {n_captions} captions but only {n_listed} figure file(s)",
                value=n_captions,
                limit=n_listed,
            )
    else:
        add(
            "figure_files",
            False,
            SEVERITY_WARNING,
            "Figure files: none supplied (pass figures= or paper_content['figures']); "
            "exports would contain no images",
            value=0,
            missing=[],
        )

    if leftover := raw_latex(paper_content):
        add(
            "raw_latex",
            False,
            SEVERITY_WARNING,
            f"LaTeX that would be printed literally or not resolved: {', '.join(leftover[:6])}",
            value=len(leftover),
            limit=0,
        )

    tables = list_of(paper_content.get("tables"))
    n_tables = sum(1 for t in tables if table_is_filled(t))
    min_tabs = min_tables(guideline)
    add(
        "table_count",
        n_tables >= min_tabs,
        SEVERITY_CRITICAL,
        f"Tables: {n_tables} (min: {min_tabs})"
        + (
            f"; {len(tables) - n_tables} empty table(s) not counted"
            if len(tables) > n_tables
            else ""
        ),
        value=n_tables,
        limit=min_tabs,
        shortfall=_under(n_tables, min_tabs),
    )

    kw_list = parse_keywords(paper_content.get("keywords"))
    kw_min, kw_max = parse_range(ms.get("keywords_count"))
    kw_min = kw_min or 1
    kw_ok = len(kw_list) >= kw_min and (kw_max is None or len(kw_list) <= kw_max)
    kw_limit = f"{kw_min}-{kw_max}" if kw_max else f"{kw_min}+"
    add(
        "keywords",
        kw_ok,
        SEVERITY_CRITICAL if req["keywords_required"] else SEVERITY_WARNING,
        f"Keywords: {len(kw_list)}" + ("" if kw_ok else f" (journal requires {kw_limit})"),
        value=len(kw_list),
        limit=kw_limit,
    )
    for check in _bilingual_checks(paper_content, ms, (kw_min, kw_max), kw_limit):
        add(**check)

    highlights = parse_highlights(paper_content.get("highlights"))
    if req["highlights"] == "required" or (req["highlights"] == "recommended" and highlights):
        rules = highlight_rules(guideline)
        n_hl = len(highlights)
        count_ok = n_hl >= rules["min"] and (rules["max"] is None or n_hl <= rules["max"])
        over = [
            i + 1
            for i, h in enumerate(highlights)
            if rules["max_chars"] and len(h) > rules["max_chars"]
        ]
        verb = "required" if req["highlights"] == "required" else "encouraged"
        message = f"Highlights: {n_hl} ({verb} by journal: {rules['min']}-{rules['max']})"
        if over:
            message += f"; highlight(s) {over} exceed {rules['max_chars']} characters"
        add(
            "highlights",
            count_ok and not over,
            SEVERITY_CRITICAL if req["highlights"] == "required" else SEVERITY_WARNING,
            message,
            value=n_hl,
            limit=f"{rules['min']}-{rules['max']}",
            char_limit=rules["max_chars"],
            over_char_limit=over,
        )

    title = text_of(paper_content.get("title")).strip()
    add("title", len(title) > 10, SEVERITY_CRITICAL, f"Title: {len(title)} chars", value=len(title))
    authors = authors_text(paper_content.get("authors"))
    add(
        "authors",
        bool(authors),
        SEVERITY_CRITICAL,
        f"Authors: {authors[:60]}" if authors else "Authors: missing",
        value=bool(authors),
    )
    title_max = ms.get("title_max_characters")
    if title_max:
        add(
            "title_length",
            len(title) <= title_max,
            SEVERITY_CRITICAL,
            f"Title: {len(title)} chars (journal maximum: {title_max})",
            value=len(title),
            limit=title_max,
            shortfall=_over(len(title), title_max),
        )
    if req["title_rule"] and title:
        bad_start = re.match(req["title_rule"], title, re.IGNORECASE)
        add(
            "title_style",
            not bad_start,
            SEVERITY_WARNING,
            "Title style: OK"
            if not bad_start
            else f"Title starts with '{bad_start.group(0).strip()}' ({ms.get('title_note')})",
            value=title[:40],
        )

    pa_words = len(text_of(paper_content.get("practical_applications")).split())
    pa_required = bool(ms.get("practical_applications_required", True))
    if ms.get("practical_applications") and (pa_required or pa_words):
        pa_min, pa_max = parse_range(ms.get("practical_applications"))
        pa_ok = pa_words > 0 and (
            (pa_min is None or pa_words >= pa_min) and (pa_max is None or pa_words <= pa_max)
        )
        add(
            "practical_applications",
            pa_ok,
            SEVERITY_CRITICAL if pa_required else SEVERITY_WARNING,
            f"Practical Applications: {pa_words} words"
            + (f" (journal requires {pa_min}-{pa_max})" if pa_min and pa_max else ""),
            value=pa_words,
            limit=f"{pa_min}-{pa_max}" if pa_min and pa_max else None,
        )

    headings_all = _all_headings(paper_content)
    data_avail = bool(text_of(paper_content.get("data_availability")).strip()) or any(
        re.search(DATA_HEADING, normalize_heading(h)) for h in headings_all
    )
    da_severity = {"required": SEVERITY_CRITICAL, "encouraged": SEVERITY_WARNING}.get(
        req["data_availability"], SEVERITY_INFO
    )
    add(
        "data_availability",
        data_avail,
        da_severity,
        f"Data availability: {'present' if data_avail else 'missing'}"
        + (" (required by journal)" if not data_avail and da_severity == SEVERITY_CRITICAL else ""),
        value=data_avail,
    )

    if req["competing_interests"]:
        coi = has_coi_statement(paper_content)
        add(
            "competing_interests",
            coi,
            SEVERITY_CRITICAL,
            "Competing interests declaration: "
            + ("present" if coi else f"missing (required: '{req['competing_interests']}')"),
            value=coi,
        )
    ai = req["ai_declaration"]
    if ai["required"]:
        declared = has_ai_declaration(paper_content)
        add(
            "ai_declaration",
            declared,
            SEVERITY_CRITICAL,
            "Generative-AI declaration: " + ("present" if declared else f"missing — {ai['where']}"),
            value=declared,
        )
    else:
        declared = has_ai_declaration(paper_content)
        add(
            "ai_declaration",
            declared,
            SEVERITY_WARNING,
            "Generative-AI declaration: "
            + (
                "present"
                if declared
                else "missing — the guideline has no AI rule, but PaperFactory manuscripts are "
                "AI-assisted; disclose it as the publisher's policy requires"
            ),
            value=declared,
        )
    if ai["language_only"]:
        add(
            "ai_use_policy",
            False,
            SEVERITY_WARNING,
            f"AI policy: {ai['note']} PaperFactory drafts the whole manuscript with AI; the "
            "authors must rewrite it so that AI was used for language improvement only.",
            value=ai["note"],
        )
    if ai["text_prohibited"]:
        human = str(paper_content.get("text_authorship") or "").strip().lower() == "human"
        add(
            "ai_text_policy",
            human,
            SEVERITY_CRITICAL,
            "AI-written text: "
            + (
                "the authors state they wrote the text (text_authorship: human)"
                if human
                else "this venue does not accept text written by generative AI — "
                f"{ai['text_rule'] or ai['note']} The authors must write the manuscript "
                "themselves and then set text_authorship to 'human'."
            ),
            value=human,
        )
    if ai["artwork_forbidden"]:
        ai_figs = [str(p) for p in list_of(paper_content.get("ai_generated_figures"))]
        add(
            "ai_artwork",
            not ai_figs,
            SEVERITY_CRITICAL,
            "AI-generated artwork: "
            + (
                "none recorded (list PaperBanana output in 'ai_generated_figures')"
                if not ai_figs
                else f"{len(ai_figs)} AI-generated image(s) not permitted — {ai['artwork_note']}"
            ),
            value=ai_figs,
        )

    ga = paper_content.get("graphical_abstract")
    if req["graphical_abstract"] == "required" or _has_value(ga):
        ga_ok, ga_msg = graphical_abstract_status(paper_content, guideline)
        add(
            "graphical_abstract",
            ga_ok,
            SEVERITY_CRITICAL if req["graphical_abstract"] == "required" else SEVERITY_WARNING,
            f"Graphical abstract: {ga_msg}",
            value=text_of(ga) if isinstance(ga, str) else bool(ga),
        )

    nov = req["novelty_statement"]
    if nov["required"]:
        nov_words = len(text_of(paper_content.get("novelty_statement")).split())
        cap = nov["max_words"]
        within = cap is None or (nov_words < cap if nov.get("exclusive") else nov_words <= cap)
        nov_ok = nov_words > 0 and within
        add(
            "novelty_statement",
            nov_ok,
            SEVERITY_CRITICAL,
            f"Novelty statement: {nov_words} words"
            + (
                f" (required, {'<' if nov.get('exclusive') else '<='} {cap} words)"
                if cap
                else " (required)"
            ),
            value=nov_words,
            limit=nov["max_words"],
        )
    rs = req["research_significance"]
    if rs["required"]:
        rs_text = _category_text(paper_content, "research_significance")
        rs_words = len(rs_text.split())
        rs_ok = rs_words > 0 and (rs["max_words"] is None or rs_words <= rs["max_words"])
        add(
            "research_significance",
            rs_ok,
            SEVERITY_CRITICAL,
            "Research Significance: "
            + (f"{rs_words} words" if rs_words else "section missing")
            + (f" (journal limit: {rs['max_words']} words)" if rs["max_words"] else ""),
            value=rs_words,
            limit=rs["max_words"],
            shortfall=_over(rs_words, rs["max_words"]) if rs_words and rs["max_words"] else None,
        )
    if req["max_word_equivalents"]:
        cap = req["max_word_equivalents"]
        low, high, detail = word_equivalents(paper_content, guideline, n_figures, n_tables)
        add(
            "word_equivalents",
            low <= cap,
            SEVERITY_CRITICAL,
            f"Word-equivalents: at least {low:,} (journal cap: {cap:,}; {detail})",
            value=low,
            limit=cap,
            shortfall=_over(low, cap),
        )
        if low <= cap < high:
            add(
                "word_equivalents_upper",
                False,
                SEVERITY_WARNING,
                f"Word-equivalents: up to {high:,} if figures/tables are larger than half a "
                f"page (cap {cap:,}); check the final layout",
                value=high,
                limit=cap,
            )
    if req["max_pages_single_spaced"]:
        cap = req["max_pages_single_spaced"]
        pages = estimate_single_spaced_pages(paper_content, n_figures, n_tables)
        add(
            "page_estimate",
            pages <= cap,
            SEVERITY_WARNING,
            f"Length: about {pages:.0f} single-spaced pages incl. figures/tables "
            f"(journal guidance: {cap}; rough estimate)",
            value=round(pages, 1),
            limit=cap,
        )

    page_limit = ms.get("page_limit")
    if isinstance(page_limit, int) and page_limit > 0:
        with_references = bool(ms.get("page_limit_includes_references"))
        pages = (compiled or {}).get("pages" if with_references else "body_pages")
        margin = 0.0
        if pages:
            measured = (
                f"{pages} pages {'with' if with_references else 'before'} the references, "
                "statements included, counted in the compiled "
                + ("approximate layout" if compiled["approximate"] else "LaTeX")
            )
        else:
            margin = PAGE_ESTIMATE_MARGIN
            pages = estimate_venue_pages(
                paper_content, guideline, n_figures, n_tables, fig["existing"]
            )
            measured = (
                f"about {pages:.0f} pages {'incl.' if with_references else 'excl.'} references, "
                "estimated from the words, figure sizes and table rows"
            )
        add(
            "page_limit",
            pages <= page_limit + margin,
            SEVERITY_WARNING,
            f"Length: {measured} (venue limit: {page_limit} pages)",
            value=round(pages, 1),
            limit=page_limit,
            shortfall=_over(pages, page_limit),
        )
    n_cmp = count_prior_comparisons(paper_content, guideline)
    add(
        "prior_comparisons",
        n_cmp >= MIN_COMPARISONS,
        SEVERITY_WARNING,
        f"Comparisons with cited prior studies: {n_cmp} (min: {MIN_COMPARISONS})",
        value=n_cmp,
        limit=MIN_COMPARISONS,
        shortfall=_under(n_cmp, MIN_COMPARISONS),
    )
    n_lim = count_limitations(paper_content)
    add(
        "limitations",
        n_lim >= MIN_LIMITATIONS,
        SEVERITY_WARNING,
        f"Limitations stated: {n_lim} (min: {MIN_LIMITATIONS})",
        value=n_lim,
        limit=MIN_LIMITATIONS,
        shortfall=_under(n_lim, MIN_LIMITATIONS),
    )

    from utils.citation_check import check_citations

    citations = check_citations(paper_content, journal_key, figures=figures)
    cite_critical = [i for i in citations["issues"] if i["severity"] == "critical"]
    cite_warnings = [i for i in citations["issues"] if i["severity"] == "warning"]
    add(
        "citations",
        not cite_critical,
        SEVERITY_CRITICAL,
        "Citations: "
        + (
            "consistent with the reference list, figures and tables"
            if not cite_critical
            else "; ".join(i["message"] for i in cite_critical)
        ),
        value=[i["code"] for i in cite_critical],
    )
    add(
        "citation_format",
        not cite_warnings,
        SEVERITY_WARNING,
        "Citation format: "
        + ("OK" if not cite_warnings else "; ".join(i["message"] for i in cite_warnings)),
        value=[i["code"] for i in cite_warnings],
    )

    from utils.number_check import check_numbers

    numbers = [i for i in check_numbers(paper_content)["issues"] if i["severity"] == "warning"]
    found = [f"{i['places'][0]['where']}: {i['message']}" for i in numbers[:3]]
    found += [f"{len(numbers) - 3} more (paperfactory check-numbers)"] if len(numbers) > 3 else []
    add(
        "number_consistency",
        not numbers,
        SEVERITY_WARNING,
        "Number consistency: " + ("; ".join(found) or "OK"),
        value=[i["code"] for i in numbers],
        issues=numbers,
    )

    if verify_references:
        from utils.reference_verifier import verify_references as _verify_online

        report = _verify_online(refs, online=True)
        unverified = [r for r in report["results"] if r["status"] != "verified"]
        manual = manually_verified(paper_content, refs, unverified)
        bad = [r for r in unverified if r not in manual]
        counts = dict(report["counts"])
        if manual:
            counts["no_doi"] -= len(manual)
            counts["manually_confirmed"] = len(manual)
        add(
            "references_verified",
            bool(report["results"]) and (not bad if manual else report["ok"]),
            SEVERITY_CRITICAL,
            "References verified on Crossref: "
            + f"{len(report['results']) - len(unverified)}/{len(report['results'])}"
            + (
                "; no DOI, NOT checked online, confirmed by the authors "
                "('manually_verified_references'): "
                + "; ".join(f"[{r['index']}] {_unlabelled(r['reference'])[:80]}" for r in manual)
                if manual
                else ""
            )
            + (
                " (unverified: "
                + ", ".join(f"[{r['index']}] {r['status']}" for r in bad[:8])
                + (" ..." if len(bad) > 8 else "")
                + ")"
                if bad
                else ""
            )
            + (
                ". Check a standard, book, report, thesis, proceedings paper or web page that has "
                "no DOI by hand and list its text in 'manually_verified_references'"
                if any(_can_confirm_by_hand(r) for r in bad)
                else ""
            ),
            value=counts,
            manually_confirmed=[r["reference"] for r in manual],
        )

    score = compute_score(checks)
    all_critical_pass = all(c["passed"] for c in checks if c["severity"] == SEVERITY_CRITICAL)

    failed = [c for c in checks if not c["passed"]]
    lines = [f"Quality Score: {score}/100"]
    lines.append(f"Status: {'PASS' if all_critical_pass else 'FAIL'}")
    lines.append(f"Checks: {sum(1 for c in checks if c['passed'])}/{len(checks)} passed")
    if failed:
        lines.append("Issues:")
        order = {SEVERITY_CRITICAL: 0, SEVERITY_WARNING: 1, SEVERITY_INFO: 2}
        for c in sorted(failed, key=lambda c: order.get(c["severity"], 3)):
            note = source_note(c.get("rule_source"))
            lines.append(
                f"  [{c['severity'].upper()}] {c['message']}" + (f" — {note}" if note else "")
            )

    return {
        "passed": all_critical_pass,
        "score": score,
        "checks": checks,
        "summary": "\n".join(lines),
        "journal": guideline.get("journal_name", journal_key),
        "critical_failures": [c["name"] for c in failed if c["severity"] == SEVERITY_CRITICAL],
    }


def _unlabelled(reference) -> str:
    """A reference without its list number, emphasis marks and extra spaces."""
    return " ".join(strip_numbering(text_of(reference)).replace("*", "").split())


def _can_confirm_by_hand(result: dict) -> bool:
    """A reference without a DOI whose type (never a journal article) often has none."""
    if result["status"] != "no_doi":
        return False
    return parse_reference(result.get("reference")).type in MANUAL_REFERENCE_TYPES


def manually_verified(paper_content: dict, references: list, results: list[dict]) -> list[dict]:
    """The *results* the authors confirm by hand in ``manually_verified_references``.

    Each entry is the reference text or a part of it found in exactly one entry of
    *references* (not a list number, which changes when the list is reordered).
    Only references without a DOI that are not journal articles can be confirmed.
    """
    texts = [_unlabelled(r).casefold() for r in references]
    confirmed = set()
    for entry in list_of(paper_content.get("manually_verified_references")):
        wanted = _unlabelled(entry).casefold()
        matches = [t for t in texts if wanted and wanted in t]
        if len(matches) == 1:
            confirmed.add(matches[0])
    return [
        r
        for r in results
        if _unlabelled(r.get("reference")).casefold() in confirmed and _can_confirm_by_hand(r)
    ]


def _under(value, minimum) -> float:
    """Relative shortfall of *value* below *minimum* (0 when met)."""
    if not minimum:
        return 0.0
    return max(0.0, 1.0 - float(value) / float(minimum))


def _over(value, maximum) -> float:
    """Relative excess of *value* above *maximum* (0 when met, capped at 1)."""
    if not maximum:
        return 0.0
    return min(1.0, max(0.0, (float(value) - float(maximum)) / float(maximum)))


def compute_score(checks: list[dict]) -> int:
    """Score 0-100 from check results; sets each check's ``penalty``.

    See the module docstring: fixed weights per severity, partial credit by
    shortfall, banded so FAIL <= 59 < 60 <= PASS.
    """
    total = 0.0
    any_critical_failed = False
    for c in checks:
        if c.get("passed"):
            c["penalty"] = 0
            continue
        severity = c.get("severity", SEVERITY_WARNING)
        weight = SEVERITY_WEIGHTS.get(severity, SEVERITY_WEIGHTS[SEVERITY_WARNING])
        shortfall = c.get("shortfall")
        fraction = 1.0 if shortfall is None else 0.5 + 0.5 * min(max(shortfall, 0.0), 1.0)
        c["penalty"] = round(weight * fraction, 1)
        total += weight * fraction
        any_critical_failed = any_critical_failed or severity == SEVERITY_CRITICAL
    score = int(round(max(0.0, 100.0 - total)))
    if any_critical_failed:
        return min(score, FAIL_SCORE_CAP)
    return max(score, PASS_SCORE_FLOOR)


def critical_failures(result: dict) -> list[dict]:
    """The failed critical checks of a :func:`check_paper` result."""
    return [
        c
        for c in (result or {}).get("checks", [])
        if c.get("severity") == SEVERITY_CRITICAL and not c.get("passed")
    ]


def min_body_words(guideline: dict | None) -> int:
    """The body-length minimum: the guideline's ``min_body_words`` or 6,000."""
    ms = (guideline or {}).get("manuscript_structure") or {}
    value = ms.get("min_body_words")
    return value if isinstance(value, int) and value > 0 else MIN_BODY_WORDS


def _minimum(guideline: dict | None, key: str, default: int) -> int:
    value = ((guideline or {}).get("manuscript_structure") or {}).get(key)
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return default


def min_figures(guideline: dict | None) -> int:
    """The figure minimum: the guideline's ``min_figures`` or 6."""
    return _minimum(guideline, "min_figures", MIN_FIGURES)


def min_tables(guideline: dict | None) -> int:
    """The table minimum: the guideline's ``min_tables`` (0 allowed) or 3."""
    return _minimum(guideline, "min_tables", MIN_TABLES)


def min_references(guideline: dict | None) -> int:
    """The reference minimum: the guideline's ``min_references`` or 15."""
    return _minimum(guideline, "min_references", MIN_REFERENCES)


def abstract_for_limit(paper_content: dict, guideline: dict | None) -> tuple[str, str]:
    """``(text, label)`` of the abstract the journal's word limit applies to.

    With ``manuscript_structure.abstract_language == "en"`` a Korean manuscript is
    checked on its English abstract (``abstract_en`` / ``english.abstract``).
    """
    from utils.manuscript_model import front_matter

    ms = (guideline or {}).get("manuscript_structure") or {}
    if str(ms.get("abstract_language") or "").lower().startswith("en"):
        front = front_matter(paper_content)
        if front["korean"]:
            english = front["english"] or {}
            return text_of(english.get("abstract")), "English abstract"
    return text_of(paper_content.get("abstract")), "Abstract"


_HANGUL_RE = re.compile("[\u1100-\u11ff\u3130-\u318f\uac00-\ud7a3]")


def hangul_share(text) -> float:
    """Share of the letters of *text* that are Hangul (0 without letters)."""
    letters = sum(ch.isalpha() for ch in text_of(text))
    return len(_HANGUL_RE.findall(text_of(text))) / letters if letters else 0.0


def korean_parts(paper_content: dict) -> list[str]:
    """Which of title, abstract and body are written mainly in Korean."""
    parts = {
        "title": paper_content.get("title"),
        "abstract": paper_content.get("abstract"),
        "body": _all_section_texts(paper_content),
    }
    return [name for name, text in parts.items() if hangul_share(text) > 0.5]


def _bilingual_checks(paper_content: dict, ms: dict, keyword_range: tuple, keyword_limit: str):
    """Korean-abstract limit, English title and English keywords of a Korean manuscript.

    Yields keyword arguments of one check each; nothing for an English manuscript
    or a journal without ``abstract_language: "en"``.
    """
    from utils.manuscript_model import front_matter

    front = front_matter(paper_content)
    if not front["korean"] or not str(ms.get("abstract_language") or "").lower().startswith("en"):
        return
    english = front["english"] or {}
    title = text_of(english.get("title")).strip()
    yield {
        "name": "english_title",
        "passed": bool(title) and not _HANGUL_RE.search(title),
        "severity": SEVERITY_CRITICAL,
        "message": f"English title: {title or 'missing'} (title_en)",
        "value": title,
    }
    korean_abstract = text_of(front["abstract"]).strip()
    if not _HANGUL_RE.search(korean_abstract):
        korean_abstract = ""
    max_chars, words = ms.get("korean_abstract_max_chars"), ms.get("korean_abstract_words")
    if max_chars or words:
        low, high = parse_range(words) if words else (1, max_chars)
        size = len(korean_abstract.split()) if words else len(korean_abstract)
        unspaced = len(re.sub(r"\s", "", korean_abstract))
        unclear = bool(max_chars) and not ms.get("korean_abstract_chars_with_spaces")
        unit = "words" if words else f"characters with spaces, {unspaced} without"
        yield {
            "name": "korean_abstract",
            "passed": low <= size <= high,
            "severity": SEVERITY_WARNING
            if unclear and unspaced <= high < size
            else SEVERITY_CRITICAL,
            "message": f"Korean abstract: {size} {unit} (journal rule: {low}-{high})",
            "value": size,
            "limit": high,
            "shortfall": _over(size, high) if size > high else _under(size, low),
        }
    kw_min, kw_max = keyword_range
    n_english = len(parse_keywords(english.get("keywords")))
    yield {
        "name": "english_keywords",
        "passed": n_english >= kw_min and (kw_max is None or n_english <= kw_max),
        "severity": SEVERITY_CRITICAL,
        "message": f"English keywords: {n_english} (keywords_en; journal requires {keyword_limit})",
        "value": n_english,
        "limit": keyword_limit,
    }
    n_korean = len(parse_keywords(front["keywords"]))
    yield {
        "name": "keyword_pairs",
        "passed": n_korean == n_english,
        "severity": SEVERITY_WARNING,
        "message": f"Keywords: {n_korean} Korean and {n_english} English (give the same terms)",
        "value": [n_korean, n_english],
    }


def missing_mandatory_sections(paper_content: dict, guideline: dict) -> list[str]:
    """Names in the guideline's ``mandatory_sections`` / ``mandatory_statements`` not found.

    A section needs a non-empty section or appendix with that name, at any level; a
    statement may also be a sentence of the body.  Names match without a final "s"
    ("Ethics" ~ "ethical") and with hyphens read as spaces.
    """
    ms = guideline.get("manuscript_structure") or {}
    headings = []

    def collect(items) -> None:
        for item in list_of(items):
            if not isinstance(item, dict):
                headings.append(text_of(item).strip().split("\n")[0])
            elif _section_text(item).strip():
                headings.append(item.get("heading") or item.get("title"))
                collect(iter_sections(item.get("subsections")))

    collect(iter_sections(paper_content.get("sections")))
    collect(paper_content.get("appendices"))
    collect(paper_content.get("appendix"))
    names = "\n".join(normalize_heading(h) for h in headings).replace("-", " ")
    body = "\n".join(_all_section_texts(paper_content)).lower()

    def absent(name: str, text: str) -> bool:
        return name.lower().rstrip("s") not in text

    return [n for n in ms.get("mandatory_sections") or [] if absent(n, names)] + [
        n for n in ms.get("mandatory_statements") or [] if absent(n, names + "\n" + body)
    ]


def non_english_elements(paper_content: dict, guideline: dict | None) -> list[str]:
    """Parts the journal wants in English (``english_elements``) that contain Hangul."""
    from utils.manuscript_model import front_matter

    ms = (guideline or {}).get("manuscript_structure") or {}
    wanted = ms.get("english_elements") or []
    found: list[str] = []
    if "abstract" in wanted:
        text, label = abstract_for_limit(paper_content, guideline)
        if label == "Abstract" and front_matter(paper_content)["korean"]:
            text = text_of((front_matter(paper_content)["english"] or {}).get("abstract"))
        if _HANGUL_RE.search(text):
            found.append("English abstract")
    if "references" in wanted:
        refs = normalize_references(paper_content.get("references") or [])
        bad = [i + 1 for i, r in enumerate(refs) if _HANGUL_RE.search(str(r))]
        if bad:
            found.append(
                "references " + ", ".join(map(str, bad[:8])) + (" ..." if len(bad) > 8 else "")
            )
    if "figure_captions" in wanted:
        caps = paper_content.get("figure_captions") or []
        bad = [i + 1 for i, c in enumerate(caps) if _HANGUL_RE.search(text_of(c))]
        if bad:
            found.append("figure captions " + ", ".join(map(str, bad)))
    if "table_captions" in wanted:
        tables = paper_content.get("tables") or []
        bad = [
            i + 1
            for i, t in enumerate(tables)
            if isinstance(t, dict) and _HANGUL_RE.search(text_of(t.get("caption")))
        ]
        if bad:
            found.append("table captions " + ", ".join(map(str, bad)))
    return found


def journal_requirements(guideline: dict) -> dict:
    """Mandatory / recommended items of a journal, read from its guideline.

    Keys: ``keywords_required`` (bool), ``highlights`` / ``graphical_abstract``
    (``"required"``, ``"recommended"`` or ``None``), ``data_availability``
    (``"required"``, ``"encouraged"`` or ``None``), ``competing_interests``
    (section name or ``""``), ``ai_declaration`` (dict: required, where, note,
    language_only, artwork_forbidden, artwork_note, text_prohibited, text_rule),
    ``novelty_statement`` and
    ``research_significance`` (dict: required, max_words; the novelty statement
    also has ``exclusive``, True when the note says "less than N words"),
    ``max_word_equivalents``, ``max_pages_single_spaced``, ``title_rule``
    (regex of forbidden title starts or ``None``), ``author_agreement`` and
    ``data_driven_policy`` (reminder text or ``""``).
    """
    guideline = guideline or {}
    ms = guideline.get("manuscript_structure", {}) or {}
    notes = guideline.get("submission_notes", {}) or {}
    ft = guideline.get("figures_tables", {}) or {}
    sections = [normalize_heading(s) for s in ms.get("sections") or []]

    def listed(pattern: str) -> str:
        for raw, low in zip(ms.get("sections") or [], sections, strict=False):
            if re.search(pattern, low):
                return str(raw)
        return ""

    da_note = text_of(notes.get("data_availability")).lower()
    if re.search(r"mandatory|required|must|expected", da_note) or listed(r"data availability"):
        data_availability = "required"
    elif da_note:
        data_availability = "encouraged"
    else:
        data_availability = None

    coi_section = listed(r"competing interest|conflicts? of interest")
    ethics = text_of(notes.get("ethical_requirements"))
    if not coi_section and (
        notes.get("competing_interests")
        or re.search(r"competing interests? statement is required", ethics, re.I)
    ):
        coi_section = "Declaration of Competing Interest"

    ai_text = " ".join(
        text_of(notes.get(k)) for k in ("ai_declaration", "ai_disclosure", "ai_policy")
    ).strip()
    ai_section = listed(r"generative ai")
    artwork_note = text_of(ft.get("ai_artwork_note")).strip()
    artwork_forbidden = bool(
        re.search(r"not permitted|prohibited|not allowed", artwork_note, re.I)
        or re.search(r"artwork not permitted|for artwork not permitted", ai_text, re.I)
    )
    if ai_section:
        where = f"add the section '{ai_section}' before the references (field 'ai_declaration')"
    elif re.search(r"acknowledg", ai_text, re.I):
        where = "disclose the AI use in the Acknowledgments or field 'ai_declaration'"
    else:
        where = "add an AI-use declaration (field 'ai_declaration')"
    ai = {
        "required": bool(ai_section or ai_text),
        "where": where,
        "note": ai_text,
        "language_only": bool(re.search(r"language improvement only", ai_text, re.I)),
        "artwork_forbidden": artwork_forbidden,
        "artwork_note": artwork_note
        or ("Generative AI for artwork not permitted." if artwork_forbidden else ""),
        "text_prohibited": notes.get("ai_text_prohibited") is True,
        "text_rule": text_of(notes.get("ai_text_rule")).strip(),
    }

    nov_note = text_of(ms.get("novelty_statement_note"))
    m = re.search(
        r"(less than|fewer than|max(?:imum)?|up to|at most)\s*(\d+)\s*words", nov_note, re.I
    )
    rs_limit = ms.get("research_significance_limit")
    title_note = text_of(ms.get("title_note"))
    title_rule = None
    if title_note and re.search(r"not begin", title_note, re.I):
        title_rule = r"^\s*(?:(?:a|an|the)\b|(?:analysis|theory|study|investigation) of\b)"

    def level(required_key: str, recommended_key: str) -> str | None:
        if ms.get(required_key):
            return "required"
        if ms.get(recommended_key):
            return "recommended"
        return None

    return {
        "keywords_required": bool(listed(r"^key ?words$")),
        "highlights": level("highlights_required", "highlights_recommended"),
        "graphical_abstract": level(
            "graphical_abstract_required", "graphical_abstract_recommended"
        ),
        "data_availability": data_availability,
        "competing_interests": coi_section,
        "ai_declaration": ai,
        "novelty_statement": {
            "required": bool(ms.get("novelty_statement_required")),
            "max_words": int(m.group(2)) if m else None,
            "exclusive": bool(m and m.group(1).lower() in ("less than", "fewer than")),
            "note": nov_note,
        },
        "research_significance": {
            "required": bool(ms.get("research_significance_required")),
            "max_words": int(rs_limit) if isinstance(rs_limit, int) else None,
        },
        "max_word_equivalents": ms.get("max_word_equivalents") or None,
        "max_pages_single_spaced": ms.get("max_pages_single_spaced") or None,
        "title_rule": title_rule,
        "author_agreement": text_of(ms.get("author_agreement")),
        "data_driven_policy": text_of(ms.get("data_driven_policy")),
    }


def authors_text(authors) -> str:
    """Author names as text (list of names or ``{"name"}``/``{"given","family"}`` dicts)."""
    if isinstance(authors, (list, tuple)):
        names = []
        for a in authors:
            if isinstance(a, dict):
                a = a.get("name") or " ".join(
                    str(a.get(k, "")) for k in ("given", "family") if a.get(k)
                )
            if a:
                names.append(str(a).strip())
        return ", ".join(n for n in names if n)
    return text_of(authors).strip()


def file_exists(path) -> bool:
    """True if *path* is an existing file, found the way the exporters open it."""
    return isinstance(path, (str, os.PathLike)) and os.path.isfile(path)


def _image_problem(path: str) -> str:
    """Why an existing file cannot be used as an image (``""`` when it can).

    Only raster files are opened; EPS, PDF and SVG are checked by name and size.
    """
    if not path.lower().endswith(IMAGE_EXTENSIONS):
        return "is not an image file"
    from PIL import Image

    try:
        if not os.path.getsize(path):
            return "is empty"
        if path.lower().endswith(_RASTER_EXTENSIONS):
            with Image.open(path) as img:
                img.load()
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return "cannot be read as an image"
    return ""


def _figure_path(item) -> str | None:
    if isinstance(item, dict):
        item = item.get("path") or item.get("file") or item.get("filename")
    if isinstance(item, os.PathLike):
        item = os.fspath(item)
    return item.strip() if isinstance(item, str) and item.strip() else None


def _distinct_debt_words(match: re.Match) -> str:
    """Drop a list such as "TODO, FIXME and HACK"; keep a repeated value ("XXX, XXX")."""
    words = set(re.findall(r"TODO|FIXME|HACK|XXX", match.group()))
    return "" if len(words) > 1 else match.group()


def is_placeholder(text, tbd_is_acronym: bool = False) -> bool:
    """True if *text* contains a template placeholder (``[FILL]``, ``[PLAN] ...``, TODO).

    Prompt slots and tokens (``[Your answer here]``, ``[CITE]``) may stand in quotes, and
    TBD may be an acronym that *text* or, with *tbd_is_acronym*, the paper defines
    ("through-bolt diameter (TBD)").  A text about TODO comments may use the word.
    """
    text = text_of(text)
    if PLACEHOLDER_RE.search(text) or _SLOT_RE.search(_QUOTED_RE.sub(" ", text)):
        return True
    if tbd_is_acronym or _TBD_ACRONYM_RE.search(text):
        text = text.replace("TBD", "")
    prose = _DEBT_NOUN_RE.sub("", _DEBT_LIST_RE.sub(_distinct_debt_words, text))
    if prose != text:
        text = _TODO_NOUN_RE.sub("", prose)
    return bool(_BARE_PLACEHOLDER_RE.search(text))


def resolve_figures(paper_content: dict, figures=None) -> dict:
    """Figure files of a paper: ``figures`` or else ``paper_content['figures']``.

    Returns ``{"source": "files"|"captions", "listed", "existing", "missing",
    "invalid", "repeated", "captions", "count"}``: ``existing`` holds the distinct,
    readable image files, ``invalid`` a note per file that is not one, ``repeated``
    the paths of files listed before.  ``count`` is the number of ``existing`` files
    or, when no file is listed, of non-placeholder figure captions.
    """
    paper_content = paper_content or {}
    listed = [p for p in (_figure_path(f) for f in list_of(figures)) if p]
    if not listed:
        listed = [p for p in (_figure_path(f) for f in list_of(paper_content.get("figures"))) if p]
    captions = [c for c in list_of(paper_content.get("figure_captions")) if not is_placeholder(c)]
    if listed:
        existing, missing, invalid, repeated = [], [], [], []
        seen = set()
        for path in listed:
            if not file_exists(path):
                missing.append(path)
            elif os.path.realpath(path) in seen:
                repeated.append(path)
            else:
                seen.add(os.path.realpath(path))
                if problem := _image_problem(path):
                    invalid.append(f"{path} {problem}")
                else:
                    existing.append(path)
        return {
            "source": "files",
            "listed": listed,
            "existing": existing,
            "missing": missing,
            "invalid": invalid,
            "repeated": repeated,
            "captions": len(captions),
            "count": len(existing),
        }
    return {
        "source": "captions",
        "listed": [],
        "existing": [],
        "missing": [],
        "invalid": [],
        "repeated": [],
        "captions": len(captions),
        "count": len(captions),
    }


def _misnumbered_figures(paths: list) -> list[str]:
    """``Fig. 2 is fig_10.png`` notes when the files are numbered 1..N but listed out of order."""
    names = [os.path.basename(str(p)) for p in paths]
    found = [re.match(r"fig(?:ure)?[ _.-]*(\d+)(?![a-z\d])", n, re.I) for n in names]
    numbers = [int(m.group(1)) if m else None for m in found]
    if None in numbers or sorted(numbers) != list(range(1, len(names) + 1)):
        return []
    return [
        f"Fig. {i} is {name}"
        for i, (name, n) in enumerate(zip(names, numbers, strict=True), 1)
        if n != i
    ]


_LATEX_COMMAND_RE = re.compile(r"\\(?:begin|end|cite[pt]?|textbf|textit|emph)\s*\{[^{}]*\}")


def raw_latex(paper_content: dict) -> list[str]:
    """LaTeX left in the body that the exporters print literally or cannot resolve."""
    from utils.body_text import EquationNumbers, parse_blocks

    texts = _all_section_texts(paper_content)
    numbers = EquationNumbers()
    for text in texts:
        numbers.scan(text)
    found = []
    for text in texts:
        found += [
            m.group(0)
            for m in re.finditer(r"\\(?:eq)?ref\s*\{([^{}]*)\}", text)
            if numbers.lookup(m.group(1).strip()) is None
        ]
        for block in parse_blocks(text, numbers):
            for inlines in [block.inlines, *block.items]:
                plain = "".join(i.text for i in inlines if i.kind == "text")
                found += re.findall(
                    r"\\(?:begin|end|cite[pt]?|textbf|textit|emph)\s*\{[^{}]*\}", plain
                )
    return list(dict.fromkeys(found))


def table_is_filled(table) -> bool:
    """A table counts when it has at least one row with a non-empty cell and no placeholder."""
    if not isinstance(table, dict):
        return False
    if is_placeholder(table.get("caption")):
        return False
    for row in list_of(table.get("rows")):
        cells = row if isinstance(row, (list, tuple)) else [row]
        if any(text_of(c).strip() for c in cells):
            return True
    return False


def find_placeholders(paper_content: dict) -> list[str]:
    """Locations of template placeholders and empty tables in *paper_content*.

    Every text field is scanned (keys starting with ``_`` are internal and
    skipped) for ``[FILL ...]``, ``[PLAN] ...``, ``[OUTLINE]``, ``[TODO]``,
    ``[NAME OF TOOL / SERVICE]``, ``[REF]``, ``[?]``, "Fig. ??", leftover
    ``TODO``/``TBD``/``XXX`` and "lorem ipsum"; ``[REASON]`` and ``[TOOL]`` count
    only in an AI declaration.  Tables without any filled row are reported as
    ``tables[i] (empty)``.
    """
    found: list[str] = []
    tbd_is_acronym = bool(_TBD_ACRONYM_RE.search("\n".join(_all_section_texts(paper_content))))

    def walk(value, where: str, declaration: bool = False) -> None:
        if isinstance(value, str):
            if is_placeholder(value, tbd_is_acronym) or (
                declaration and _DECLARATION_PLACEHOLDER_RE.search(value)
            ):
                found.append(where)
        elif isinstance(value, dict):
            heading = normalize_heading(value.get("heading"))
            declaration = declaration or bool(re.search(AI_HEADING, heading))
            for key, sub in value.items():
                if isinstance(key, str) and key.startswith("_"):
                    continue
                walk(sub, f"{where}.{key}" if where else str(key), declaration or key in AI_FIELDS)
        elif isinstance(value, (list, tuple)):
            for i, sub in enumerate(value):
                walk(sub, f"{where}[{i}]", declaration)

    walk(paper_content or {}, "")
    for i, table in enumerate(list_of((paper_content or {}).get("tables"))):
        if (
            isinstance(table, dict)
            and not table_is_filled(table)
            and not is_placeholder(table.get("caption"))
        ):
            found.append(f"tables[{i}] (empty)")
    return found


def has_coi_statement(paper_content: dict) -> bool:
    """A competing-interest statement: a dedicated field, a heading, or acknowledgment text."""
    paper_content = paper_content or {}
    if any(text_of(paper_content.get(f)).strip() for f in COI_FIELDS):
        return True
    if any(re.search(COI_HEADING, normalize_heading(h)) for h in _all_headings(paper_content)):
        return True
    ack = text_of(paper_content.get("acknowledgments") or paper_content.get("acknowledgements"))
    return bool(COI_RE.search(ack))


def has_ai_declaration(paper_content: dict) -> bool:
    """A generative-AI disclosure: a dedicated field, a heading, or acknowledgment text."""
    paper_content = paper_content or {}
    if any(text_of(paper_content.get(f)).strip() for f in AI_FIELDS):
        return True
    if any(re.search(AI_HEADING, normalize_heading(h)) for h in _all_headings(paper_content)):
        return True
    ack = text_of(paper_content.get("acknowledgments") or paper_content.get("acknowledgements"))
    return bool(AI_USE_RE.search(ack))


def graphical_abstract_status(paper_content: dict, guideline: dict | None = None) -> tuple:
    """``(ok, message)`` for ``paper_content['graphical_abstract']``.

    It must be the path of an existing image file; a minimum pixel size in the
    guideline's ``graphical_abstract_note`` ("Min 531 x 1328 pixels") is checked
    for raster images.
    """
    ga = (paper_content or {}).get("graphical_abstract")
    path = _figure_path(ga)
    if not path:
        return False, "missing" if not _has_value(ga) else "not an image file path"
    if not file_exists(path):
        return False, f"file not found: {path}"
    if problem := _image_problem(path):
        return False, f"{path} {problem}"
    note = text_of(
        ((guideline or {}).get("manuscript_structure") or {}).get("graphical_abstract_note")
    )
    m = re.search(r"(\d{3,5})\s*[x×]\s*(\d{3,5})\s*pixels", note, re.IGNORECASE)
    if m and path.lower().endswith(_RASTER_EXTENSIONS):
        from PIL import Image

        need = sorted((int(m.group(1)), int(m.group(2))))
        with Image.open(path) as img:
            size = sorted(img.size)
        if size[0] < need[0] or size[1] < need[1]:
            return False, f"{path} is {size[1]}x{size[0]} px; journal minimum {need[1]}x{need[0]}"
    return True, path


def _all_headings(paper_content: dict) -> list[str]:
    out = []
    stack = list(iter_sections((paper_content or {}).get("sections")))
    while stack:
        sec = stack.pop(0)
        out.append(text_of(sec.get("heading")).strip())
        stack.extend(iter_sections(sec.get("subsections")))
    return out


def _section_text(sec: dict) -> str:
    parts = [text_of(sec.get("content"))]
    for sub in iter_sections(sec.get("subsections")):
        parts.append(_section_text(sub))
    return "\n\n".join(p for p in parts if p)


def category_sections(paper_content: dict, categories) -> list[dict]:
    """Every section/subsection whose heading falls in one of *categories*.

    A matching section brings its subsections along (they are not repeated).
    """
    if isinstance(categories, str):
        categories = [categories]
    wanted = set(categories)
    out = []
    stack = list(iter_sections((paper_content or {}).get("sections")))
    while stack:
        sec = stack.pop(0)
        if wanted & set(classify_heading(sec.get("heading"))):
            out.append(sec)
            continue
        stack = list(iter_sections(sec.get("subsections"))) + stack
    return out


def _category_text(paper_content: dict, categories) -> str:
    return "\n\n".join(_section_text(s) for s in category_sections(paper_content, categories))


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[\uac00-\ud7a3])")
_ABBREV_END_RE = re.compile(r"(?:\bet al|\be\.g|\bi\.e|\bFigs?|\bEqs?|\bRefs?|\bvs|\bNo)\.$")


def split_sentences(text: str) -> list[str]:
    """Rough sentence split that keeps "et al." / "Fig." / "e.g." inside the sentence."""
    out: list[str] = []
    for piece in _SENTENCE_SPLIT_RE.split(re.sub(r"\s+", " ", text_of(text)).strip()):
        if out and _ABBREV_END_RE.search(out[-1]):
            out[-1] += " " + piece
        elif piece:
            out.append(piece)
    return out


_LIMITATION_RE = re.compile(
    r"\blimitations?\b|\blimited (?:to|by)\b|\b(?:does|do|did) not (?:account|consider|capture|"
    r"include|address|represent|reflect)|\b(?:was|were|is|are) not (?:considered|included|"
    r"modell?ed|accounted for|validated|addressed)|\bnot (?:considered|accounted for)\b|"
    r"\bbeyond the scope\b|\bcaveats?\b|\bfuture (?:work|research|stud(?:y|ies))\b|"
    r"\bfurther (?:work|research|stud(?:y|ies)|validation)\b|\brequires? (?:further )?"
    r"validation\b|\bshould be (?:validated|extended|verified|confirmed)\b|\brestricted to\b|"
    r"\bremains? to be\b|\bshortcomings?\b|한계|향후\s*(?:연구|과제)|추가\s*(?:연구|검증)|"
    r"(?:고려|반영|포함|검증)(?:하지|되지)\s*않|제한적",
    re.IGNORECASE,
)
_ENUM_ITEM_RE = re.compile(
    r"(?:^|\s)(?:\(\d{1,2}\)|\(?[ivx]{1,4}\)|\d{1,2}\)|[-•*]\s)|"
    r"\b(?:First|Second|Third|Fourth|Fifth|Finally|Lastly)(?:ly)?,",
)
_UPPER = "".join(chr(c) for c in range(0x41, 0x250) if chr(c).isupper())
_CITED_NAMES = (
    rf"[{_UPPER}][A-Za-zÀ-ɏ'’\-]+(?:\s+et al\.?|\s+(?:and|&)\s+[{_UPPER}][\w'’\-]+)?"
    r"|[가-힣]{2,4}(?:\s*(?:등|외))?"
)
_CITATION_RE = re.compile(
    r"\[\s*\d{1,3}(?:\s*[,–\-]\s*\d{1,3})*\s*\]"
    rf"|\(\s*(?:{_CITED_NAMES}),?\s*(?:19|20)\d{{2}}[a-z]?"
    rf"|(?<!\w)(?:{_CITED_NAMES})\s*\(\s*(?:19|20)\d{{2}}"
)
_PAREN_NUMBER_RE = re.compile(r"\(\d{1,3}(?:\s*[,–\-]\s*\d{1,3})*\)")
_COMPARISON_RE = re.compile(
    r"compar|consistent with|in (?:good |close |broad )?agreement|agrees? (?:well |closely )?"
    r"with|in line with|similar to|(?:higher|lower|smaller|larger|greater|better|worse) than|"
    r"outperform|exceed|than (?:those |that |the values? )?reported|reported (?:by|in)|"
    r"relative to|\bversus\b|\bvs\.?\b|in contrast|contrary to|\bwhereas\b|confirm|corroborat|"
    r"\bdiffer|\bmatch(?:es|ed)?\b|비교|일치|유사|부합|차이|보다\s",
    re.IGNORECASE,
)


def count_limitations(paper_content: dict) -> int:
    """Number of limitations stated in the paper.

    ``paper_content['limitations']`` (a list, e.g. from Step 4) wins.  Otherwise a
    "Limitations" section/subsection counts its enumerated items (or, without
    an enumeration, its sentences); else sentences outside the Introduction and
    Literature Review that state a limitation ("does not account for", "future
    work", "limited to", ...) are counted.
    """
    paper_content = paper_content or {}
    explicit = list_of(paper_content.get("limitations"))
    if explicit:
        return len(explicit)
    best = 0
    stack = list(iter_sections(paper_content.get("sections")))
    while stack:
        sec = stack.pop(0)
        if re.search(r"limitation|한계", normalize_heading(sec.get("heading"))):
            text = _section_text(sec)
            items = len(_ENUM_ITEM_RE.findall(text))
            best = max(best, items if items >= 2 else len(split_sentences(text)))
        stack.extend(iter_sections(sec.get("subsections")))
    if best:
        return best
    return sum(
        1
        for s in split_sentences(
            _body_text_excluding(paper_content, ("introduction", "literature_review"))
        )
        if _LIMITATION_RE.search(s)
    )


def count_prior_comparisons(paper_content: dict, guideline: dict | None = None) -> int:
    """Number of sentences comparing this study's results with cited prior work.

    ``paper_content['comparisons']`` (a list, e.g. from Step 4) wins.  Otherwise
    sentences outside the Introduction / Literature Review / Theory sections
    that contain both an in-text citation ("[12]", "(Smith et al., 2021)",
    "Smith et al. (2021)", "Kim(2013)") and a comparison cue ("consistent with",
    "lower than", "compared with", ...) are counted.  "(1,2)" is a citation only when
    the *guideline*'s in-text format shows parenthesised numbers.
    """
    paper_content = paper_content or {}
    explicit = list_of(paper_content.get("comparisons"))
    if explicit:
        return len(explicit)
    text = _body_text_excluding(paper_content, ("introduction", "literature_review", "theory"))
    in_text = text_of(((guideline or {}).get("references") or {}).get("format"))
    numbers = _PAREN_NUMBER_RE if _PAREN_NUMBER_RE.search(in_text) else None
    return sum(
        1
        for s in split_sentences(text)
        if _COMPARISON_RE.search(s)
        and (_CITATION_RE.search(s) or (numbers is not None and numbers.search(s)))
    )


def _body_text_excluding(paper_content: dict, categories: tuple) -> str:
    excluded = set(categories)
    parts = []

    def visit(sec: dict) -> None:
        if excluded & set(classify_heading(sec.get("heading"))):
            return
        parts.append(text_of(sec.get("content")))
        for sub in iter_sections(sec.get("subsections")):
            visit(sub)

    for sec in iter_sections((paper_content or {}).get("sections")):
        visit(sec)
    return "\n\n".join(p for p in parts if p)


def word_equivalents(paper_content: dict, guideline: dict, n_figures: int, n_tables: int):
    """``(low, high, detail)`` word-equivalent estimate (ACI rule).

    Text words cover title, authors, biographies, abstract, keywords, body,
    acknowledgments, notation, references and appendices.  ``low`` counts every
    figure/table as "smaller than half a page" and no wide display equations;
    ``high`` counts them as larger than half a page plus every display equation
    as wide.  The weights come from ``manuscript_structure.word_equivalents``.
    """
    ms = (guideline or {}).get("manuscript_structure", {}) or {}
    weq = ms.get("word_equivalents") or {}
    paper_content = paper_content or {}
    text_fields = (
        "title",
        "authors",
        "author_bios",
        "biographies",
        "author_biographies",
        "abstract",
        "keywords",
        "acknowledgments",
        "acknowledgements",
        "notation",
        "nomenclature",
        "references",
        "appendices",
        "appendix",
    )
    words = _count_body_words(paper_content)
    for field in text_fields:
        value = paper_content.get(field)
        if isinstance(value, (list, tuple)):
            words += sum(len(_flatten_text(v).split()) for v in value)
        else:
            words += len(_flatten_text(value).split())
    try:
        from utils.equation_utils import extract_equations

        n_display = sum(
            1
            for s in _all_section_texts(paper_content)
            for eq in extract_equations(s)
            if eq.get("type") == "display"
        )
    except Exception:  # noqa: BLE001 - equation parsing is best effort
        n_display = 0
    fig_s, fig_l = weq.get("figure_small", 150), weq.get("figure_large", 350)
    tab_s, tab_l = weq.get("table_small", 200), weq.get("table_large", 550)
    eq_w = weq.get("display_equation_wide", 50)
    low = words + n_figures * fig_s + n_tables * tab_s
    high = words + n_figures * fig_l + n_tables * tab_l + n_display * eq_w
    detail = (
        f"{words:,} text words + {n_figures} figure(s) and {n_tables} table(s) at "
        f"{fig_s}/{tab_s} words each"
    )
    return low, high, detail


def estimate_single_spaced_pages(paper_content: dict, n_figures: int, n_tables: int) -> float:
    """Rough single-spaced page count: ~550 words per page, half a page per figure/table."""
    paper_content = paper_content or {}
    words = _count_body_words(paper_content)
    for field in ("abstract", "references", "acknowledgments", "appendices"):
        value = paper_content.get(field)
        if isinstance(value, (list, tuple)):
            words += sum(len(_flatten_text(v).split()) for v in value)
        else:
            words += len(_flatten_text(value).split())
    return words / 550.0 + 0.5 * (n_figures + n_tables)


def estimate_venue_pages(
    paper_content: dict, guideline: dict, n_figures: int, n_tables: int, figures=()
) -> float:
    """Page count of a conference paper in its template, without compiling it.

    Words per page of the venue's class plus the printed area of the figure files and the
    tables (calibration in ``guidelines/SOURCES.md``).  A float of unknown size counts 0.15
    page.  Where neither the class nor a common two-column page is known, or the figures
    have pages of their own, a page holds 1,000 words in two columns or 500 in one.
    """
    from utils.latex_classes import page_layout

    paper_content = paper_content or {}
    ms = guideline.get("manuscript_structure") or {}
    words = _count_body_words(paper_content) + len(
        _flatten_text(paper_content.get("abstract")).split()
    )
    if ms.get("page_limit_includes_references"):
        words += len(_flatten_text(paper_content.get("references")).split())
    page = page_layout(guideline)
    if page is None:
        layout = str((guideline.get("formatting") or {}).get("layout") or "")
        per_page = 1000.0 if layout.startswith("two-column") else 500.0
        return words / per_page + 0.15 * (n_figures + n_tables)

    from utils.latex_generator import float_pages
    from utils.word_generator import _statements

    words += len(_flatten_text(_statements(paper_content)).split())
    tables = [t for t in list_of(paper_content.get("tables")) if table_is_filled(t)]
    unknown = max(n_figures - len(figures), 0) + max(n_tables - len(tables), 0)
    title_block = 0.25
    return (
        title_block
        + words / page.words_per_page
        + float_pages(page, figures, tables)
        + 0.15 * unknown
    )


def _flatten_text(value) -> str:
    if isinstance(value, dict):
        return " ".join(_flatten_text(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return " ".join(_flatten_text(v) for v in value)
    return text_of(value)


def _all_section_texts(paper_content: dict) -> list[str]:
    return [_section_text(s) for s in iter_sections((paper_content or {}).get("sections"))]


def _count_body_words(paper_content: dict) -> int:
    """Count words in all section content (excluding abstract, references).

    Subsections are counted at any nesting depth (the Word generator renders
    three heading levels).
    """

    def count(sec: dict) -> int:
        total = len(text_of(sec.get("content")).split())
        for sub in iter_sections(sec.get("subsections")):
            total += count(sub)
        return total

    return sum(count(sec) for sec in iter_sections((paper_content or {}).get("sections")))


def text_of(value) -> str:
    """Return *value* as text: ``None`` -> ``""``, a list of paragraphs is joined."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return "\n\n".join(text_of(v) for v in value if v is not None)
    return str(value)


def list_of(value) -> list:
    """Return *value* as a list: ``None`` -> ``[]``, a string -> its non-empty lines."""
    if value is None:
        return []
    if isinstance(value, str):
        return [line.strip() for line in value.splitlines() if line.strip()]
    if isinstance(value, dict):
        return [value]
    if isinstance(value, (list, tuple, set)):
        return [v for v in value if v is not None and not (isinstance(v, str) and not v.strip())]
    return [value]


def iter_sections(value) -> list[dict]:
    """Return the section dicts of *value* (``None`` and non-dict items tolerated)."""
    out = []
    for item in list_of(value):
        if isinstance(item, dict):
            out.append(item)
        elif isinstance(item, str):
            out.append({"heading": "", "content": item})
    return out


def parse_keywords(value) -> list[str]:
    """Return keywords from a list or a ``"a; b"`` / ``"a, b"`` / multi-line string."""
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(k).strip() for k in value if k is not None and str(k).strip()]
    text = re.sub(r"^\s*(?:key\s*words?|index terms)\s*[:\-]\s*", "", str(value), flags=re.I)
    separator = r"[;\n]" if ";" in text else r"[,\n]"
    return [k.strip().rstrip(".") for k in re.split(separator, text) if k.strip().rstrip(".")]


_BULLET_RE = re.compile(
    r"^\s*(?:[-*" + "".join(map(chr, (0x2022, 0x2023, 0x25AA, 0x25CF, 0x2013, 0xB7))) + r"]"
    r"|\(?\d{1,2}[.)])\s*"
)


def parse_highlights(value) -> list[str]:
    """Return highlights from a list or a newline-separated (optionally bulleted) string."""
    if value is None:
        return []
    items = list_of(value) if isinstance(value, str) else list_of(list(value))
    out = []
    for item in items:
        text = _BULLET_RE.sub("", text_of(item)).strip()
        if text:
            out.append(text)
    return out


def parse_range(spec, default: tuple = (None, None)) -> tuple:
    """Parse a guideline count spec: ``"1-7"`` -> (1, 7), ``"up to 9"`` -> (None, 9),
    ``"150-200 words"`` -> (150, 200), ``5`` -> (None, 5)."""
    if spec is None or spec is False:
        return default
    if isinstance(spec, bool):
        return default
    if isinstance(spec, int):
        return (None, spec)
    text = str(spec).lower()
    m = re.search(r"(\d+)\s*(?:-|\u2013|to)\s*(\d+)", text)
    if m:
        return int(m.group(1)), int(m.group(2))
    m = re.search(
        r"(?:up to|max(?:imum)?\.?|at most|no more than|not exceed(?:ing)?)\s*(\d+)", text
    )
    if m:
        return None, int(m.group(1))
    m = re.search(r"(?:at least|min(?:imum)?\.?)\s*(\d+)", text)
    if m:
        return int(m.group(1)), None
    m = re.fullmatch(r"\s*(\d+)\s*", text)
    if m:
        return None, int(m.group(1))
    return default


def highlight_rules(guideline: dict) -> dict:
    """Return ``{"min", "max", "max_chars"}`` for highlights from the guideline.

    Reads ``manuscript_structure.highlights_note`` (e.g. "3-5 bullet points,
    max 85 characters each including spaces"); optional explicit keys
    ``highlights_count`` / ``highlights_max_characters`` take precedence.
    """
    ms = (guideline or {}).get("manuscript_structure", {}) or {}
    rules = dict(DEFAULT_HIGHLIGHT_RULES)
    note = str(ms.get("highlights_note") or "")
    m = re.search(r"(\d+)\s*(?:-|\u2013|to)\s*(\d+)\s*(?:bullet|highlight|item|point)", note, re.I)
    if m:
        rules["min"], rules["max"] = int(m.group(1)), int(m.group(2))
    m = re.search(
        r"(?:max(?:imum)?\.?|up to|at most|no more than)\s*(\d+)\s*char", note, re.IGNORECASE
    )
    if m:
        rules["max_chars"] = int(m.group(1))
    if ms.get("highlights_count") is not None:
        lo, hi = parse_range(ms["highlights_count"])
        rules["min"], rules["max"] = lo or rules["min"], hi or rules["max"]
    if ms.get("highlights_max_characters"):
        rules["max_chars"] = int(ms["highlights_max_characters"])
    return rules


_STRONG_PATTERNS = {
    "introduction": r"\bintroduction\b|서론|머리말|들어가(?:며|는\s*말)",
    "conclusions": r"\bconclu(?:sion|sions|ding)\b|\b(?:closing|final) remarks\b|^summary$|"
    r"^summary and\b|결론|맺음말|맺는\s*말|^마무리(?:하며)?$|마무리\s*말",
    "results": r"\bresults?\b|\bfindings\b|결과",
    "discussion": r"\bdiscussions?\b|고찰|논의|토의",
    "methodology": r"\bmethods?\b|\bmethodolog(?:y|ies)\b|\bmaterials?\b|"
    r"\bexperimental (?:program(?:me)?|setup|set-up|procedure|design|campaign|details|work)\b|"
    r"\banalytical program(?:me)?\b|\btest (?:program(?:me)?|setup|set-up|procedure|specimens?)\b|"
    r"\bresearch design\b|\bproposed (?:framework|method|methodology|approach|model|system)\b|"
    r"방법",
    "theory": r"\btheor(?:y|ies|etical)\b|\bformulation\b|\bgoverning equations?\b|이론",
    "literature_review": r"\bliterature\b|\brelated (?:work|works|studies|research)\b|"
    r"\bstate[- ]of[- ](?:the[- ])?art\b|\bprevious (?:studies|research|work)\b|선행\s*연구|문헌",
    "research_significance": r"\bsignificance\b|의의",
}

_WEAK_PATTERNS = (
    (
        "methodology",
        r"\bexperiment(?:s|al)?\b|\bnumerical\b|\bmodel(?:s|l?ing)?\b|\bsimulations?\b|"
        r"\bframework\b|\bapproach\b|\bdata(?:sets?)?\b|\bfinite[- ]element\b|\bprocedures?\b|"
        r"\bspecimens?\b|\bsetup\b|실험|해석|모델",
    ),
    (
        "results",
        r"\bcase stud(?:y|ies)\b|\bparametric\b|\bvalidation\b|\bcomparisons?\b|"
        r"\bperformance\b|\bevaluation\b|\bapplications?\b|\bsensitivity\b",
    ),
    ("theory", r"\bbackground\b|\bpreliminar(?:y|ies)\b|\bfundamentals?\b|\bconcepts?\b"),
    ("literature_review", r"\breview\b"),
)

_MATTER = (
    (r"^title( page)?$", ("title",), None),
    (r"author names|affiliation", ("authors", "affiliations"), None),
    (r"biograph", ("author_bios", "biographies", "author_biographies"), r"biograph"),
    (r"^abstract$", ("abstract",), r"^abstract$"),
    (r"^key ?words$", ("keywords",), r"^key ?words$"),
    (r"^highlights$", ("highlights",), r"^highlights$"),
    (r"graphical abstract", ("graphical_abstract",), r"graphical abstract"),
    (r"practical applications?", ("practical_applications",), r"practical applications?"),
    (r"nomenclature|notation", ("notation", "nomenclature"), r"nomenclature|notation"),
    (r"acknowledg", ("acknowledgments", "acknowledgements"), r"acknowledg"),
    (r"^references$|bibliography", ("references",), r"^references$|bibliography"),
    (r"appendi", ("appendices", "appendix"), r"^appendi"),
    (DATA_HEADING, ("data_availability",), DATA_HEADING),
    (COI_HEADING, COI_FIELDS, COI_HEADING),
    (AI_HEADING, AI_FIELDS, AI_HEADING),
    (
        r"credit|author contributions?",
        ("credit_statement", "credit_author_statement", "author_contributions"),
        r"credit|author contributions?",
    ),
    (r"^funding$", ("funding",), r"^funding$"),
    (
        r"supplement",
        ("supplemental_materials", "supplementary_materials", "supplementary_material"),
        r"supplement",
    ),
    (r"^tables$", ("tables",), None),
    (r"figure captions", ("figure_captions",), None),
    (r"^figures$", ("figures", "figure_captions"), None),
)

_CRITICAL_LABELS = {"introduction": "INTRODUCTION", "conclusions": "CONCLUSION"}

DEFAULT_SECTIONS = ["Introduction", "Methodology", "Results", "Conclusions"]

_HEADING_NUMBER_RE = re.compile(
    r"^\s*(?:(?:section|chapter)\s+)?(?:\d+(?:\.\d+)*\.?|[ivxlcdm]+\.|[a-z]\.)\s*[:.)\-]?\s+",
    re.IGNORECASE,
)
_ROMAN_NUMERAL_RE = re.compile("^[\u2160-\u217f]+[.)]?\\s*")
_SPACED_HANGUL_RE = re.compile(r"(?<![가-힣])(?:[가-힣] )+[가-힣](?![가-힣])")


def normalize_heading(heading) -> str:
    """'2.1. Materials & Methods' -> 'materials and methods'; '제1장 서론', 'Ⅰ. 서 론' -> '서론'."""
    text = " ".join(text_of(heading).split())
    text = re.sub(r"^제?\s*\d+\s*장\s*", "", text)
    text = _ROMAN_NUMERAL_RE.sub("", text)
    text = _HEADING_NUMBER_RE.sub("", text, count=1)
    text = _SPACED_HANGUL_RE.sub(lambda m: m.group().replace(" ", ""), text)
    text = text.replace("&", " and ").replace("/", " / ").lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip(" .:;-")


def classify_heading(heading) -> list[str]:
    """Return the body-section categories a heading belongs to (may be several)."""
    text = normalize_heading(heading)
    if not text or _is_matter_heading(text):
        return []
    strong = [cat for cat, pattern in _STRONG_PATTERNS.items() if re.search(pattern, text)]
    if strong:
        return strong
    for cat, pattern in _WEAK_PATTERNS:
        if re.search(pattern, text):
            return [cat]
    return []


def expected_categories(guideline: dict | None) -> set[str]:
    """Body-section categories a paper needs: all, or those a conference's guideline lists."""
    if (guideline or {}).get("venue_type") != "conference":
        return set(_STRONG_PATTERNS)
    names = (guideline.get("manuscript_structure") or {}).get("sections") or DEFAULT_SECTIONS
    return {cat for name in names for cat in classify_heading(name)}


def _matter_rule(name: str):
    low = normalize_heading(name)
    for name_re, fields, heading_re in _MATTER:
        if re.search(name_re, low):
            return fields, heading_re
    return None


def _is_matter_heading(heading: str) -> bool:
    low = normalize_heading(heading)
    return any(h_re and re.search(h_re, low) for _n, _f, h_re in _MATTER)


def _requirement(name: str, categories: list[str], ms: dict) -> str:
    """'critical', 'core' or 'optional' for a guideline body section."""
    if any(c in _CRITICAL_LABELS for c in categories):
        return "critical"
    if "methodology" in categories or "results" in categories:
        return "core"
    if categories == ["discussion"]:
        return "core"
    if "research_significance" in categories:
        return "core" if ms.get("research_significance_required") else "optional"
    return "optional"


def analyze_sections(paper_content: dict, guideline: dict | None = None, figures=None) -> dict:
    """Map the guideline's section list onto the paper's headings and fields.

    Returns a dict with:

    * ``headings`` -- the paper's top-level headings (upper case);
    * ``critical_required`` / ``critical_missing`` -- ``"INTRODUCTION"`` / ``"CONCLUSION"``
      if needed (see :func:`expected_categories`) / needed and absent;
    * ``required`` / ``missing`` -- core body sections of the journal structure
      (e.g. Methodology, Results, Discussion, Main Body) and those not found;
    * ``optional_missing`` -- optional body sections not found (Theory,
      Literature Review, ...);
    * ``matched`` -- guideline section -> paper heading (or ``field:<name>``);
    * ``inferred`` -- guideline section -> heading assigned by position (an
      unrecognised heading between Introduction and Results counts as the
      methods section, one between methods and Conclusions as results);
    * ``matter`` -- front/back-matter guideline entries -> present (bool);
      these are satisfied by paper_content fields and never fail the check.
    """
    paper_content = paper_content or {}
    ms = (guideline or {}).get("manuscript_structure", {}) or {}
    names = [str(s) for s in (ms.get("sections") or DEFAULT_SECTIONS)]

    sections = iter_sections(paper_content.get("sections"))
    headings = [text_of(s.get("heading")).strip() for s in sections]
    top_cats = [[] if _is_matter_heading(h) else classify_heading(h) for h in headings]
    sub_headings = []
    for sec in sections:
        stack = list(iter_sections(sec.get("subsections")))
        while stack:
            sub = stack.pop(0)
            sub_headings.append(text_of(sub.get("heading")).strip())
            stack.extend(iter_sections(sub.get("subsections")))

    def find(category: str, include_subsections: bool = True) -> str | None:
        for heading, cats in zip(headings, top_cats, strict=True):
            if category in cats:
                return heading
        if include_subsections:
            for heading in sub_headings:
                if category in classify_heading(heading):
                    return heading
        return None

    found = {cat: find(cat, cat not in _CRITICAL_LABELS) for cat in _STRONG_PATTERNS}

    inferred_cats: dict[str, str] = {}
    unclassified = [
        i for i, (h, cats) in enumerate(zip(headings, top_cats, strict=True)) if h and not cats
    ]
    unclassified = [i for i in unclassified if not _is_matter_heading(headings[i])]

    def index_of(category: str) -> int | None:
        return next((i for i, cats in enumerate(top_cats) if category in cats), None)

    intro_i = index_of("introduction")
    concl_i = index_of("conclusions")
    lower = intro_i if intro_i is not None else -1
    upper = concl_i if concl_i is not None else len(headings)
    pool = [i for i in unclassified if lower < i < upper]
    if found["methodology"] is None and pool:
        results_i = index_of("results")
        candidates = [i for i in pool if results_i is None or i < results_i]
        if candidates:
            inferred_cats["methodology"] = headings[candidates[0]]
            pool.remove(candidates[0])
    if found["results"] is None and pool:
        method_i = index_of("methodology")
        candidates = [i for i in pool if method_i is None or i > method_i]
        if candidates:
            inferred_cats["results"] = headings[candidates[-1]]
    for cat, heading in inferred_cats.items():
        found[cat] = heading

    expected = expected_categories(guideline)
    critical = {cat: label for cat, label in _CRITICAL_LABELS.items() if cat in expected}
    critical_missing = [label for cat, label in critical.items() if found.get(cat) is None]

    body_headings = [
        h
        for h, cats in zip(headings, top_cats, strict=True)
        if h and not _is_matter_heading(h) and not any(c in _CRITICAL_LABELS for c in cats)
    ]

    required, missing, optional_missing = [], [], []
    matched: dict = {}
    inferred: dict = {}
    matter: dict = {}
    for name in names:
        rule = _matter_rule(name)
        if rule is not None:
            fields, heading_re = rule
            present = any(_has_value(paper_content.get(f)) for f in fields)
            if "figures" in fields and list_of(figures):
                present = True
            if not present and heading_re:
                present = any(
                    re.search(heading_re, normalize_heading(h)) for h in headings + sub_headings
                )
            matter[name] = present
            if present:
                field = next((f for f in fields if _has_value(paper_content.get(f))), None)
                matched[name] = f"field:{field}" if field else "heading"
            continue

        low = normalize_heading(name)
        if low == "main body":
            required.append(name)
            if body_headings:
                matched[name] = body_headings[0]
            else:
                missing.append(name)
            continue

        categories = [c for c in _STRONG_PATTERNS if re.search(_STRONG_PATTERNS[c], low)]
        if not categories:
            categories = classify_heading(name)
        requirement = _requirement(name, categories, ms)
        if requirement == "critical":
            cat = next(c for c in categories if c in _CRITICAL_LABELS)
            if found.get(cat):
                matched[name] = found[cat]
            continue
        needed = ["results"] if "results" in categories else categories[:1] or [low]
        heading = next((found.get(c) for c in needed if found.get(c)), None)
        if requirement == "core":
            required.append(name)
        if heading:
            matched[name] = heading
            if any(inferred_cats.get(c) == heading for c in needed):
                inferred[name] = heading
        elif requirement == "core":
            missing.append(name)
        else:
            optional_missing.append(name)

    return {
        "headings": [h.upper() for h in headings],
        "critical_required": list(critical.values()),
        "critical_missing": critical_missing,
        "required": required,
        "missing": missing,
        "optional_missing": optional_missing,
        "matched": matched,
        "inferred": inferred,
        "matter": matter,
        "found": {k: v for k, v in found.items() if v},
    }


def _has_value(value) -> bool:
    if value is None or value is False:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, dict, set)):
        return len(value) > 0
    return True
