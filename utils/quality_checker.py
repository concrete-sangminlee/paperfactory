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
  files, >= 15 unique references, Introduction/Conclusions, title, abstract,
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
    PROJECT_ROOT,
    load_guideline,
    reference_style_family,
)
from utils.reference_utils import (
    check_duplicates,
    detect_citation_style,
    extract_year,
    has_doi,
    normalize_references,
)
from utils.rule_sources import rule_source, source_note

# Minimum thresholds from CLAUDE.md pipeline requirements
MIN_BODY_WORDS = 6000
MIN_FIGURES = 6
MIN_TABLES = 3
MIN_REFERENCES = 15
MIN_RECENT_RATIO = 0.5  # 50% of references within 5 years
MIN_COMPARISONS = 3
MIN_LIMITATIONS = 3
RECENT_YEARS = 5

#: Highlights rule used when a guideline's ``highlights_note`` does not say otherwise.
DEFAULT_HIGHLIGHT_RULES = {"min": 3, "max": 5, "max_chars": 85}

SEVERITY_CRITICAL = "critical"
SEVERITY_WARNING = "warning"
SEVERITY_INFO = "info"
#: Fixed score penalty of a failed check per severity (see the module docstring).
SEVERITY_WEIGHTS = {SEVERITY_CRITICAL: 20, SEVERITY_WARNING: 5, SEVERITY_INFO: 1}
FAIL_SCORE_CAP = 59
PASS_SCORE_FLOOR = 60

#: Image types accepted as figure / graphical-abstract files.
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

#: Template placeholders ("[FILL ...]", "[PLAN] ...", "[OUTLINE]", "TODO", ...).
PLACEHOLDER_RE = re.compile(
    r"\[\s*(?:FILL|PLAN|OUTLINE|TODO|TBD|PLACEHOLDER|INSERT|CITATION NEEDED)\b[^\]]*\]"
    r"|lorem ipsum",
    re.IGNORECASE,
)
_BARE_PLACEHOLDER_RE = re.compile(r"\b(?:TODO|TBD|XXX+)\b")  # case-sensitive bare markers

#: Text in an acknowledgment that declares competing interests.
COI_RE = re.compile(
    r"competing (?:financial )?interests?|conflicts? of interests?|nothing to declare",
    re.IGNORECASE,
)
#: Text that discloses the use of generative AI.
AI_USE_RE = re.compile(
    r"generative ai|\bai[- ]assisted|artificial intelligence|large language model|\bllms?\b|"
    r"chatgpt|\bclaude\b|\bgpt-?\d|\bpaperfactory\b|\bai (?:tool|model|agent|system)s?\b",
    re.IGNORECASE,
)


def check_paper(
    paper_content: dict,
    journal_key: str,
    figures: list = None,
    verify_references: bool = False,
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
        output).
    journal_key:
        Key matching a journal guideline (e.g. "jweia").
    figures:
        Optional list of figure file paths.  Only files that exist count toward
        the figure minimum; missing files fail the critical ``figure_files``
        check.  Without any figure files the count falls back to the (non
        placeholder) figure captions and a ``figure_files`` warning says so.
    verify_references:
        When True, also look every reference up on Crossref (network access;
        see :mod:`utils.reference_verifier`) and add a critical
        ``references_verified`` check.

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

    # 0. Template placeholders and empty tables must never reach an export.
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

    # 1. Abstract word count (on the English abstract when the journal's limit is for
    #    it, e.g. a Korean-language journal whose papers carry an English abstract)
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

    # 2. Body word count (a guideline's min_body_words, e.g. eojeol for a
    #    Korean-language journal, replaces the 6,000-word English minimum)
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
    # Journal length cap (e.g. KSCE J. Civ. Eng.: about 8,000 words; extra pages are
    # allowed for a fee, so this is a warning).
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

    # Parts the journal publishes in English (e.g. references and captions of a
    # Korean-language journal).
    if ms.get("english_elements"):
        korean_parts = non_english_elements(paper_content, guideline)
        add(
            "english_elements",
            not korean_parts,
            SEVERITY_WARNING,
            "English-only parts: OK"
            if not korean_parts
            else "Write these in English (journal rule): " + "; ".join(korean_parts),
            value=korean_parts,
        )

    # 3. Required sections: Introduction and Conclusions are critical; the other
    #    core body sections of the journal's structure are a separate warning.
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

    # 4. References count (unique entries: duplicates do not count)
    refs = normalize_references(paper_content.get("references"))
    duplicates = check_duplicates(refs)
    duplicate_idx = {d["index_b"] for d in duplicates}
    unique_refs = [r for i, r in enumerate(refs) if i not in duplicate_idx]
    n_refs = len(unique_refs)
    add(
        "reference_count",
        n_refs >= MIN_REFERENCES,
        SEVERITY_CRITICAL,
        f"References: {n_refs} unique (min: {MIN_REFERENCES})"
        + (f"; {len(refs) - n_refs} duplicate(s) not counted" if duplicates else ""),
        value=n_refs,
        limit=MIN_REFERENCES,
        shortfall=_under(n_refs, MIN_REFERENCES),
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

    # 5. Recent references ratio (publication year, not DOI/page digits)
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

    # Reference list style family and DOI coverage (Elsevier "Your Paper Your Way"
    # accepts any consistent style at first submission, so these are warnings).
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
        # Entry-level format (author format, element order, journal abbreviation,
        # numbering, list order) from utils.reference_utils.validate_references.
        # Elsevier applies its own style at proof stage and accepts any consistent
        # style at submission, so it is a warning there and critical elsewhere.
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

    # 6. Figures: existing files (or, without files, the non-placeholder captions)
    fig = resolve_figures(paper_content, figures)
    n_figures = fig["count"]
    message = f"Figures: {n_figures} (min: {MIN_FIGURES})"
    if fig["source"] == "captions":
        message += " — counted from figure captions; no figure files supplied"
    elif fig["missing"]:
        message += f" — {len(fig['missing'])} listed file(s) not found"
    add(
        "figure_count",
        n_figures >= MIN_FIGURES,
        SEVERITY_CRITICAL,
        message,
        value=n_figures,
        limit=MIN_FIGURES,
        shortfall=_under(n_figures, MIN_FIGURES),
        source=fig["source"],
    )
    if fig["source"] == "files":
        add(
            "figure_files",
            not fig["missing"],
            SEVERITY_CRITICAL,
            f"Figure files: {len(fig['existing'])} found"
            + (f", missing: {', '.join(fig['missing'][:6])}" if fig["missing"] else ""),
            value=len(fig["existing"]),
            missing=fig["missing"],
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

    # 7. Tables count (a table needs headers or rows with content)
    tables = list_of(paper_content.get("tables"))
    n_tables = sum(1 for t in tables if table_is_filled(t))
    add(
        "table_count",
        n_tables >= MIN_TABLES,
        SEVERITY_CRITICAL,
        f"Tables: {n_tables} (min: {MIN_TABLES})"
        + (
            f"; {len(tables) - n_tables} empty table(s) not counted"
            if len(tables) > n_tables
            else ""
        ),
        value=n_tables,
        limit=MIN_TABLES,
        shortfall=_under(n_tables, MIN_TABLES),
    )

    # 8. Keywords (count range from the guideline, e.g. "1-7", "up to 9"); critical
    #    when the journal's structure lists Keywords.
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

    # 9. Highlights: count and character limit (critical when required, a warning
    #    when merely encouraged but provided)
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

    # 10. Title present; journal title rules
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

    # 11. Practical Applications (ASCE journals; when the section is optional it is
    #     only checked if provided)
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

    # 12. Data availability statement (critical where the guideline requires it)
    headings_all = _all_headings(paper_content)
    data_avail = bool(text_of(paper_content.get("data_availability")).strip()) or any(
        "data availability" in normalize_heading(h) for h in headings_all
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

    # 13. Declarations the journal makes mandatory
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

    # 14. Graphical abstract: an existing image file when required or provided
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

    # 15. Journal-specific hard items
    nov = req["novelty_statement"]
    if nov["required"]:
        nov_words = len(text_of(paper_content.get("novelty_statement")).split())
        cap = nov["max_words"]
        # "less than 100 words" excludes 100 itself; "max 100 words" includes it.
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

    # 16. Step 4 criteria: comparisons with prior studies and stated limitations
    n_cmp = count_prior_comparisons(paper_content)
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

    # 17-18. In-text citations vs reference list; Fig./Table references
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

    # 19. Optional online verification of every reference (Crossref)
    if verify_references:
        from utils.reference_verifier import verify_references as _verify_online

        report = _verify_online(refs, online=True)
        bad = [r for r in report["results"] if r["status"] != "verified"]
        add(
            "references_verified",
            bool(report["results"]) and report["ok"],
            SEVERITY_CRITICAL,
            "References verified on Crossref: "
            + f"{len(report['results']) - len(bad)}/{len(report['results'])}"
            + (
                " (unverified: "
                + ", ".join(f"[{r['index']}] {r['status']}" for r in bad[:8])
                + (" ..." if len(bad) > 8 else "")
                + ")"
                if bad
                else ""
            ),
            value=report["counts"],
        )

    score = compute_score(checks)
    all_critical_pass = all(c["passed"] for c in checks if c["severity"] == SEVERITY_CRITICAL)

    # Summary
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


# ── Scoring ──────────────────────────────────────────────────────────────────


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


# ── Journal requirements (from the guideline data) ──────────────────────────


def min_body_words(guideline: dict | None) -> int:
    """The body-length minimum: the guideline's ``min_body_words`` or 6,000."""
    ms = (guideline or {}).get("manuscript_structure") or {}
    value = ms.get("min_body_words")
    return value if isinstance(value, int) and value > 0 else MIN_BODY_WORDS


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
    language_only, artwork_forbidden, artwork_note), ``novelty_statement`` and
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

    # Data availability
    da_note = text_of(notes.get("data_availability")).lower()
    if re.search(r"mandatory|required|must|expected", da_note) or listed(r"data availability"):
        data_availability = "required"
    elif da_note:
        data_availability = "encouraged"
    else:
        data_availability = None

    # Competing interests
    coi_section = listed(r"competing interest|conflicts? of interest")
    ethics = text_of(notes.get("ethical_requirements"))
    if not coi_section and (
        notes.get("competing_interests")
        or re.search(r"competing interests? statement is required", ethics, re.I)
    ):
        coi_section = "Declaration of Competing Interest"

    # Generative AI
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
    }

    # Novelty statement (EESD) and Research Significance (ACI)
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


# ── Shared gate helpers ──────────────────────────────────────────────────────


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
    """True if *path* is an existing file (relative paths: cwd or the project root)."""
    if not isinstance(path, (str, os.PathLike)) or not str(path).strip():
        return False
    path = os.fspath(path)
    return os.path.isfile(path) or (
        not os.path.isabs(path) and os.path.isfile(os.path.join(PROJECT_ROOT, path))
    )


def _figure_path(item) -> str | None:
    if isinstance(item, dict):
        item = item.get("path") or item.get("file") or item.get("filename")
    if isinstance(item, os.PathLike):
        item = os.fspath(item)
    return item.strip() if isinstance(item, str) and item.strip() else None


def is_placeholder(text) -> bool:
    """True if *text* contains a template placeholder (``[FILL]``, ``[PLAN] ...``, TODO)."""
    text = text_of(text)
    return bool(PLACEHOLDER_RE.search(text) or _BARE_PLACEHOLDER_RE.search(text))


def resolve_figures(paper_content: dict, figures=None) -> dict:
    """Figure files of a paper: ``figures`` or else ``paper_content['figures']``.

    Returns ``{"source": "files"|"captions", "listed", "existing", "missing",
    "captions", "count"}`` where ``count`` is the number of existing files or,
    when no file is listed, of non-placeholder figure captions.
    """
    paper_content = paper_content or {}
    listed = [p for p in (_figure_path(f) for f in list_of(figures)) if p]
    if not listed:
        listed = [p for p in (_figure_path(f) for f in list_of(paper_content.get("figures"))) if p]
    captions = [c for c in list_of(paper_content.get("figure_captions")) if not is_placeholder(c)]
    if listed:
        existing = [p for p in listed if file_exists(p)]
        missing = [p for p in listed if not file_exists(p)]
        return {
            "source": "files",
            "listed": listed,
            "existing": existing,
            "missing": missing,
            "captions": len(captions),
            "count": len(existing),
        }
    return {
        "source": "captions",
        "listed": [],
        "existing": [],
        "missing": [],
        "captions": len(captions),
        "count": len(captions),
    }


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
    ``TODO``/``TBD``/``XXX`` and "lorem ipsum"; tables without any filled row
    are reported as ``tables[i] (empty)``.
    """
    found: list[str] = []

    def walk(value, where: str) -> None:
        if isinstance(value, str):
            if is_placeholder(value):
                found.append(where)
        elif isinstance(value, dict):
            for key, sub in value.items():
                if isinstance(key, str) and key.startswith("_"):
                    continue
                walk(sub, f"{where}.{key}" if where else str(key))
        elif isinstance(value, (list, tuple)):
            for i, sub in enumerate(value):
                walk(sub, f"{where}[{i}]")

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
    fields = (
        "conflict_of_interest",
        "conflicts_of_interest",
        "competing_interests",
        "declaration_of_interest",
        "declaration_of_competing_interest",
    )
    if any(text_of(paper_content.get(f)).strip() for f in fields):
        return True
    if any(
        re.search(r"competing interest|conflicts? of interest", normalize_heading(h))
        for h in _all_headings(paper_content)
    ):
        return True
    ack = text_of(paper_content.get("acknowledgments") or paper_content.get("acknowledgements"))
    return bool(COI_RE.search(ack))


def has_ai_declaration(paper_content: dict) -> bool:
    """A generative-AI disclosure: a dedicated field, a heading, or acknowledgment text."""
    paper_content = paper_content or {}
    fields = ("ai_declaration", "generative_ai_declaration", "declaration_of_generative_ai")
    if any(text_of(paper_content.get(f)).strip() for f in fields):
        return True
    if any(
        re.search(r"generative ai|ai[- ]assisted|use of ai\b", normalize_heading(h))
        for h in _all_headings(paper_content)
    ):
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
    if not path.lower().endswith(IMAGE_EXTENSIONS):
        return False, f"{path} is not an image file"
    if not file_exists(path):
        return False, f"file not found: {path}"
    note = text_of(
        ((guideline or {}).get("manuscript_structure") or {}).get("graphical_abstract_note")
    )
    m = re.search(r"(\d{3,5})\s*[x×]\s*(\d{3,5})\s*pixels", note, re.IGNORECASE)
    if m and path.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff", ".gif", ".bmp")):
        need = sorted((int(m.group(1)), int(m.group(2))))
        try:
            from PIL import Image

            full = path if os.path.isfile(path) else os.path.join(PROJECT_ROOT, path)
            with Image.open(full) as img:
                size = sorted(img.size)
        except Exception:  # noqa: BLE001 - unreadable image
            return False, f"{path} cannot be read as an image"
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


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")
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
    r"\bremains? to be\b|\bshortcomings?\b",
    re.IGNORECASE,
)
_ENUM_ITEM_RE = re.compile(
    r"(?:^|\s)(?:\(\d{1,2}\)|\(?[ivx]{1,4}\)|\d{1,2}\)|[-•*]\s)|"
    r"\b(?:First|Second|Third|Fourth|Fifth|Finally|Lastly)(?:ly)?,",
)
_CITATION_RE = re.compile(
    r"\[\s*\d{1,3}(?:\s*[,–\-–]\s*\d{1,3})*\s*\]"
    r"|\(\s*[A-Z][A-Za-z'À-ſ\-]+(?:\s+et al\.?|\s+(?:and|&)\s+[A-Z][\w'\-]+)?,?\s*"
    r"(?:19|20)\d{2}[a-z]?"
    r"|\b[A-Z][A-Za-z'\-]+(?:\s+et al\.?|\s+(?:and|&)\s+[A-Z][\w'\-]+)\s*\(\s*(?:19|20)\d{2}"
)
_COMPARISON_RE = re.compile(
    r"compar|consistent with|in (?:good |close |broad )?agreement|agrees? (?:well |closely )?"
    r"with|in line with|similar to|(?:higher|lower|smaller|larger|greater|better|worse) than|"
    r"outperform|exceed|than (?:those |that |the values? )?reported|reported (?:by|in)|"
    r"relative to|\bversus\b|\bvs\.?\b|in contrast|contrary to|\bwhereas\b|confirm|corroborat|"
    r"\bdiffer|\bmatch(?:es|ed)?\b",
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
        if re.search(r"limitation", normalize_heading(sec.get("heading"))):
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


def count_prior_comparisons(paper_content: dict) -> int:
    """Number of sentences comparing this study's results with cited prior work.

    ``paper_content['comparisons']`` (a list, e.g. from Step 4) wins.  Otherwise
    sentences outside the Introduction / Literature Review / Theory sections
    that contain both an in-text citation ("[12]", "(Smith et al., 2021)",
    "Smith et al. (2021)") and a comparison cue ("consistent with", "lower
    than", "compared with", ...) are counted.
    """
    paper_content = paper_content or {}
    explicit = list_of(paper_content.get("comparisons"))
    if explicit:
        return len(explicit)
    text = _body_text_excluding(paper_content, ("introduction", "literature_review", "theory"))
    return sum(
        1 for s in split_sentences(text) if _CITATION_RE.search(s) and _COMPARISON_RE.search(s)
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


# ── paper_content accessors ──────────────────────────────────────────────────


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


# ── Section analysis ─────────────────────────────────────────────────────────

#: Unambiguous heading synonyms per body-section category (normalised, lower case).
_STRONG_PATTERNS = {
    "introduction": r"\bintroduction\b|서론|머리말",
    "conclusions": r"\bconclu(?:sion|sions|ding)\b|\b(?:closing|final) remarks\b|^summary$|"
    r"^summary and\b|결론|맺음말",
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

#: Weaker hints, used (in this priority order) only when no strong pattern matches.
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

#: Front/back matter: (regex on the guideline section name, paper_content fields,
#: regex on a body heading that also satisfies it).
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
    (r"data availability", ("data_availability",), r"data availability"),
    (
        r"competing interest|conflicts? of interest",
        (
            "conflict_of_interest",
            "conflicts_of_interest",
            "competing_interests",
            "declaration_of_interest",
            "declaration_of_competing_interest",
        ),
        r"competing interest|conflicts? of interest",
    ),
    (
        r"generative ai",
        ("ai_declaration", "generative_ai_declaration", "declaration_of_generative_ai"),
        r"generative ai",
    ),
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

#: Structure assumed when no guideline is available.
DEFAULT_SECTIONS = ["Introduction", "Methodology", "Results", "Conclusions"]

_HEADING_NUMBER_RE = re.compile(
    r"^\s*(?:(?:section|chapter)\s+)?(?:\d+(?:\.\d+)*\.?|[ivxlcdm]+\.|[a-z]\.)\s*[:.)\-]?\s+",
    re.IGNORECASE,
)


def normalize_heading(heading) -> str:
    """'2.1. Materials & Methods' -> 'materials and methods'; '제1장 서론', '1. 서 론' -> '서론'."""
    text = text_of(heading).strip()
    text = re.sub(r"^\s*제?\s*\d+\s*장\s*", "", text)
    text = _HEADING_NUMBER_RE.sub("", text, count=1)
    # Korean journals letter-space short headings ("서 론", "결 론", "결 론 및 제 언").
    tokens = text.split()
    if len(tokens) > 1 and all(len(t) == 1 and "\uac00" <= t <= "\ud7a3" for t in tokens):
        text = "".join(tokens)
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
    * ``critical_missing`` -- ``"INTRODUCTION"`` / ``"CONCLUSION"`` if absent;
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

    # Positional inference for unrecognised top-level headings.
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

    critical_missing = [label for cat, label in _CRITICAL_LABELS.items() if found.get(cat) is None]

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
        # "Results and Discussion" is satisfied by a results section; a separately
        # listed "Discussion" needs a discussion heading (or a combined one).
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
