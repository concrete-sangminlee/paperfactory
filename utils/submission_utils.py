"""Submission workflow utilities: checklist, cover letter, journal reformatting."""

from __future__ import annotations

import copy
import re
import warnings
from datetime import datetime

from utils.citation_check import (
    body_text,
    ieee_number,
    numeral_styles,
    other_numeral,
    own_references,
    section_numbers,
)
from utils.citation_rewrite import citation_update_note, convert_manuscript, map_texts
from utils.guidelines import (  # noqa: F401  (re-exported)
    GUIDELINES_DIR,
    UnknownJournalError,
    format_rule,
    reference_style_family,
    resolve_journal_key,
)
from utils.guidelines import load_guideline as _load_guideline
from utils.manuscript_model import ROMAN_NUMERALS, author_block, front_matter
from utils.number_check import check_numbers
from utils.quality_checker import (
    abstract_for_limit,
    analyze_sections,
    authors_text,
    check_paper,
    critical_failures,
    has_coi_statement,
    highlight_rules,
    is_placeholder,
    iter_sections,
    journal_requirements,
    list_of,
    min_body_words,
    min_figures,
    min_references,
    min_tables,
    normalize_heading,
    parse_highlights,
    parse_keywords,
    parse_range,
    resolve_figures,
    text_of,
)
from utils.reference_styles import (
    style_for_journal,
)
from utils.reference_utils import (
    check_duplicates,
    detect_citation_style,
    normalize_references,
)
from utils.rule_sources import rule_source

_CREDIT_FIELDS = ("credit_statement", "credit_author_statement", "author_contributions")


def submission_checklist(
    paper_content: dict,
    journal_key: str,
    figures: list = None,
    quality: dict | None = None,
    *,
    verify_references: bool = False,
) -> dict:
    """Generate a journal-specific submission checklist.

    Returns dict with 'items' (list of check dicts), 'ready' (bool), 'journal'
    (full name), 'journal_key' and 'quality' (the :func:`check_paper` verdict
    the checklist is built on: passed, score, critical_failures).  Each item
    has 'description', 'passed', 'note', 'required' and, when it mirrors a
    :func:`check_paper` check, 'check' (the check name).

    Severity model (shared with check_paper and review_paper): an item is
    *required* exactly when the check_paper check it mirrors is critical;
    advisory items (``required=False``: journal recommendations, CLAUDE.md
    quality targets) are reported but do not affect 'ready'.  Every failed
    critical check_paper check appears as a failing required item, so a paper
    that fails check_paper is never 'ready'.

    *quality* may pass a precomputed ``check_paper(paper_content, journal_key,
    figures=figures)`` result (e.g. with Crossref verification) to avoid
    recomputing it. Otherwise verify_references opts into online lookups.
    checks_passed covers the checks performed. ready also requires actual
    figure files and successful reference verification.
    """
    paper_content = paper_content or {}
    guideline = _load_guideline(journal_key)
    ms = guideline.get("manuscript_structure", {}) or {}
    req = journal_requirements(guideline)
    if quality is None:
        quality = check_paper(
            paper_content, journal_key, figures=figures, verify_references=verify_references
        )
    qc = {c["name"]: c for c in quality.get("checks", [])}
    items = []

    def mirror(description: str, name: str, note: str | None = None, default=None):
        """An item mirroring check_paper's *name* check (skipped if it was not run)."""
        check = qc.get(name)
        if check is None:
            if default is not None:
                items.append(_check(description, default, note or "", required=False))
                items[-1]["check"] = name
            return
        item = _check(
            description,
            check["passed"],
            note=check["message"] if note is None else note,
            required=check["severity"] == "critical",
        )
        item["check"] = name
        items.append(item)

    title = text_of(paper_content.get("title")).strip()
    items.append(_check("Title page present", bool(title) and not is_placeholder(title)))
    items[-1]["check"] = "title"
    mirror("Authors listed", "authors", note="")
    abstract_text, abstract_label = abstract_for_limit(paper_content, guideline)
    n_abstract = len(abstract_text.split())
    limit = ms.get("abstract_word_limit") or 300
    mirror(
        f"{abstract_label} within word limit",
        "abstract_word_count",
        note=f"{n_abstract}/{limit} words" if n_abstract else f"{abstract_label} is empty",
    )
    if ms.get("abstract_word_minimum"):
        mirror(
            f"Abstract meets journal minimum ({ms['abstract_word_minimum']}+ words)",
            "abstract_word_minimum",
            note=f"{n_abstract} words",
        )
    if ms.get("abstract_word_recommended_minimum"):
        minimum = ms["abstract_word_recommended_minimum"]
        items.append(
            _check(
                f"Abstract length as recommended ({minimum}-{limit} words)",
                n_abstract >= minimum,
                note=f"{n_abstract} words; advisory (journal template)",
                required=False,
            )
        )
        items[-1]["check"] = "abstract_word_recommended_minimum"
    keywords = parse_keywords(paper_content.get("keywords"))
    items.append(
        _check(
            "Keywords provided",
            bool(keywords),
            note="" if req["keywords_required"] else "Optional for this journal",
            required=req["keywords_required"],
        )
    )
    items[-1]["check"] = "keywords"
    kw_min, kw_max = parse_range(ms.get("keywords_count"))
    if keywords and (kw_min or kw_max):
        mirror(
            f"Keywords count within journal range ({ms['keywords_count']})",
            "keywords",
            note=f"{len(keywords)} keywords",
        )
    if ms.get("title_max_characters"):
        mirror(
            f"Title within {ms['title_max_characters']} characters",
            "title_length",
            note=f"{len(title)} characters",
        )
    if "title_style" in qc:
        mirror("Title style follows the journal's rule", "title_style")

    hl_required = req["highlights"] == "required"
    if req["highlights"]:
        hl = parse_highlights(paper_content.get("highlights"))
        rules = highlight_rules(guideline)
        items.append(
            _check(
                f"Highlights provided ({rules['min']}-{rules['max']} items)",
                rules["min"] <= len(hl) <= rules["max"],
                note=f"{len(hl)} provided" + ("" if hl_required else "; encouraged, not required"),
                required=hl_required,
            )
        )
        items[-1]["check"] = "highlights"
        if hl:
            over = [f"#{i + 1} ({len(h)})" for i, h in enumerate(hl) if len(h) > rules["max_chars"]]
            items.append(
                _check(
                    "Highlights within character limit",
                    not over,
                    note=f"max {rules['max_chars']} characters each"
                    + (f"; too long: {', '.join(over)}" if over else ""),
                    required=hl_required,
                )
            )
            items[-1]["check"] = "highlights"

    if "graphical_abstract" in qc:
        ga_note = qc["graphical_abstract"]["message"]
        if not qc["graphical_abstract"]["passed"]:
            ga_note += (
                " — compose one from your own result figures (matplotlib/figure_utils)"
                if req["ai_declaration"]["artwork_forbidden"]
                else " — use PaperBanana generate_diagram, or compose one with matplotlib"
            )
        mirror("Graphical abstract prepared", "graphical_abstract", note=ga_note)

    if ms.get("practical_applications"):
        mirror(
            "Practical Applications section provided",
            "practical_applications",
            note=str(ms["practical_applications"]),
            default=bool(text_of(paper_content.get("practical_applications")).strip()),
        )

    analysis = analyze_sections(paper_content, guideline, figures=figures)
    for sec in analysis["critical_required"]:
        items.append(_check(f"Section '{sec}' present", sec not in analysis["critical_missing"]))
        items[-1]["check"] = "required_sections"
    for name in analysis["required"]:
        found = analysis["matched"].get(name)
        items.append(
            _check(
                f"Section '{name}' present (journal structure)",
                name not in analysis["missing"],
                note=f"Matched: {found}" if found else "Advisory — does not affect 'ready'",
                required=False,
            )
        )
        items[-1]["check"] = "journal_sections"
    mirror("Sections the venue makes mandatory", "mandatory_sections")
    mirror("Research Significance within the journal limit", "research_significance")
    body_min = min_body_words(guideline)
    mirror(f"Body length ({body_min:,}+ words)", "body_word_count")
    mirror("Manuscript written in the venue's language", "manuscript_language")
    mirror("English title (title_en)", "english_title")
    mirror("Korean abstract within the journal limit", "korean_abstract")
    mirror("English keywords (keywords_en)", "english_keywords")
    mirror("Korean and English keywords match in number", "keyword_pairs")
    mirror("Abstract, references and captions in English (journal rule)", "english_elements")
    mirror("Length within the journal's word limit", "body_word_limit")
    mirror("Abstract within the venue's character limit", "abstract_char_limit")
    mirror("Text within the venue's character limit", "body_char_limit")
    mirror("Word-equivalents within the journal cap", "word_equivalents")
    mirror("Word-equivalents within the cap with large figures/tables", "word_equivalents_upper")
    mirror("Length within the journal's page guidance", "page_estimate")
    mirror("Length within the venue's page limit", "page_limit")
    asked, wording = format_rule(guideline)
    if asked:
        items.append(_check(f"Submit as {asked}", True, note=wording, required=False))
        items[-1]["check"] = "submission_formats"
    mirror("No template placeholders or empty tables", "placeholders")

    refs = normalize_references(paper_content.get("references"))
    mirror(f"References present ({min_references(guideline)}+)", "reference_count")
    mirror("References include DOIs", "reference_dois", default=False)
    duplicates = check_duplicates(refs)
    mirror(
        "No duplicate references",
        "duplicate_references",
        note=", ".join(f"#{d['index_a'] + 1} = #{d['index_b'] + 1}" for d in duplicates),
    )
    if "reference_style" in qc:
        style = guideline.get("references", {}).get("style", "")
        detected = qc["reference_style"]["value"]
        mirror(
            f"Reference list style matches journal ({style})",
            "reference_style",
            note=f"Detected {detected.replace('_', '-')} references",
        )
    mirror("Recent references (50%+ from the last 5 years)", "recent_references")
    if "reference_format" in qc:
        mirror(
            f"Reference entries follow the journal format ({qc['reference_format']['style']})",
            "reference_format",
            note=qc["reference_format"]["note"],
        )

    fig = resolve_figures(paper_content, figures)
    mirror(
        f"Figures included ({min_figures(guideline)}+)",
        "figure_count",
        note=f"{fig['count']} found"
        + (" (from captions; no figure files supplied)" if fig["source"] == "captions" else "")
        + (f"; missing files: {', '.join(fig['missing'][:4])}" if fig["missing"] else ""),
    )
    mirror("Figure files exist and are distinct, readable images", "figure_files")
    if fig["existing"]:
        from utils.figure_utils import check_figure_file

        artwork = [i for p in fig["existing"] for i in check_figure_file(p, journal_key)]
        items.append(
            _check(
                "Figure files meet the journal's artwork rules",
                not artwork,
                note="; ".join(artwork),
                required=False,
            )
        )
        items[-1]["check"] = "figure_artwork"
    if "figure_captions" in qc:
        mirror("Figure captions provided", "figure_captions")
    else:
        items.append(_check("Figure captions provided", fig["captions"] >= fig["count"]))
        items[-1]["check"] = "figure_captions"

    mirror(f"Tables included ({min_tables(guideline)}+)", "table_count")

    mirror("Comparisons with prior studies (3+)", "prior_comparisons")
    mirror("Limitations stated (3+)", "limitations")

    mirror("Data availability statement", "data_availability", note="")

    if "competing_interests" in qc:
        mirror("Conflict of interest statement", "competing_interests")
    else:
        items.append(
            _check(
                "Conflict of interest statement",
                has_coi_statement(paper_content),
                note="Not listed in this journal's guideline; advisory",
                required=False,
            )
        )
        items[-1]["check"] = "competing_interests"
    mirror("Generative-AI use declared", "ai_declaration")
    mirror("AI use within the journal's policy", "ai_use_policy")
    mirror("No AI-generated artwork (journal policy)", "ai_artwork")
    mirror("Text written by the authors (venue bans AI-written text)", "ai_text_policy")
    mirror("Novelty statement provided", "novelty_statement")
    if ms.get("credit_author_statement"):
        items.append(
            _check(
                "CRediT author statement",
                any(text_of(paper_content.get(f)).strip() for f in _CREDIT_FIELDS),
                note="Recommended by the journal (author contributions)",
                required=False,
            )
        )
        items[-1]["check"] = "credit_statement"
    if req["author_agreement"]:
        items.append(
            _check(
                "Author agreement file prepared",
                bool(text_of(paper_content.get("author_agreement")).strip()),
                note=req["author_agreement"] + " (separate file; reminder)",
                required=False,
            )
        )
        items[-1]["check"] = "author_agreement"
    if req["data_driven_policy"]:
        items.append(
            _check(
                "Data-driven methods policy reviewed",
                bool(text_of(paper_content.get("data_driven_policy_statement")).strip()),
                note=req["data_driven_policy"] + " (reminder)",
                required=False,
            )
        )

        items[-1]["check"] = "data_driven_policy"
    if ms.get("anonymous_review"):
        identifying = [
            f for f in ("acknowledgments", "funding") if text_of(paper_content.get(f)).strip()
        ]
        items.append(
            _check(
                "Anonymised review copy prepared",
                False,
                note="Double-blind review: remove author names, affiliations, acknowledgments "
                "and funding from the submitted copy"
                + (f" (this manuscript has: {', '.join(identifying)})" if identifying else "")
                + " (reminder)",
                required=False,
            )
        )
        items[-1]["check"] = "anonymous_review"
    venue_checklist = (guideline.get("submission_notes") or {}).get("checklist")
    if isinstance(venue_checklist, dict) and venue_checklist.get("name"):
        name = venue_checklist["name"]
        included = any(
            normalize_heading(name) in normalize_heading(h)
            for h in (s.get("heading") for s in iter_sections(paper_content.get("sections")))
        )
        items.append(
            _check(
                f"{name} completed",
                included,
                note=("Mandatory for this venue; " if venue_checklist.get("mandatory") else "")
                + text_of(venue_checklist.get("note"))
                + " (reminder)",
                required=False,
            )
        )
        items[-1]["check"] = "venue_checklist"
    mirror(
        "In-text citations match the reference list and figure/table numbering",
        "citations",
        note="; ".join(m.strip() for m in qc.get("citations", {}).get("message", "").split(";")[:3])
        if not qc.get("citations", {}).get("passed", True)
        else "",
    )
    mirror("Numbers agree between abstract, text and tables", "number_consistency")
    mirror("References verified on Crossref", "references_verified")

    blocked = {i.get("check") for i in items if i.get("required") and not i["passed"]}
    for check in critical_failures(quality):
        if check["name"] not in blocked:
            item = _check(f"Quality gate: {check['name']}", False, note=check["message"])
            item["check"] = check["name"]
            items.append(item)

    for item in items:
        if key := item.get("check"):
            if source := rule_source(guideline, key, item["required"]):
                item["rule_source"] = source

    checks_passed = bool(quality.get("passed", True)) and all(
        item["passed"] for item in items if item.get("required", True)
    )
    verification = qc.get("references_verified")
    if verification is None:
        reference_status = "not_run"
    elif verification["passed"]:
        reference_status = "verified"
    else:
        counts = verification.get("value") or {}
        has_invalid = any(counts.get(key) for key in ("mismatch", "not_found", "no_doi"))
        reference_status = "unavailable" if counts.get("error") and not has_invalid else "failed"

    return {
        "items": items,
        "checks_passed": checks_passed,
        "reference_verification": reference_status,
        "ready": checks_passed and fig["source"] == "files" and reference_status == "verified",
        "journal": guideline.get("journal_name", journal_key),
        "journal_key": resolve_journal_key(journal_key),
        "quality": {
            "passed": quality.get("passed"),
            "score": quality.get("score"),
            "critical_failures": [c["name"] for c in critical_failures(quality)],
        },
    }


_RESULT_CUE_RE = re.compile(
    r"\bachiev|\breduc|\bimprov|\boutperform|\bshow|\bdemonstrat|\breveal|\bidentif|"
    r"\bfound\b|\bconfirm|\byield(?:s|ed)\b|\bgave\b|\bincreas|\bdecreas|\bpropos|\bdevelop|"
    r"\bindicat|\bprovid|\benabl|\bcontribut|"
    r"\b(?:lower|higher|smaller|better|faster) than\b",
    re.IGNORECASE,
)
_CAVEAT_CUE_RE = re.compile(
    r"\bhowever\b|\blimitation|\blimited\b|\brequires? (?:further )?validation|\bunderestimat|"
    r"\boverestimat|\blarger errors?\b|\berrors? (?:were|was|are|is) larger|\bfuture\b|"
    r"\bfurther (?:work|research|stud)|\bcould not\b|\bremains? to\b|\bcaveat|"
    r"\bnot (?:field-)?validated\b",
    re.IGNORECASE,
)


def key_findings(abstract: str, limit: int = 3, doubtful=()) -> list[str]:
    """Up to *limit* abstract sentences that report results or contributions.

    Sentences with a result verb ("achieved", "reduced", "outperformed",
    "identified", ...) are chosen, quantitative ones first, and returned in
    their original order; sentences that state limitations or caveats
    ("however", "requires validation", "underestimated", ...) or that contain one of the
    *doubtful* quotations are never chosen.
    """
    sentences = _sentences(abstract)
    ranked = sorted(
        (
            (0 if re.search(r"\d", s) else 1, i)
            for i, s in enumerate(sentences)
            if _RESULT_CUE_RE.search(s)
            and not _CAVEAT_CUE_RE.search(s)
            and not any(quote in s or s in quote for quote in doubtful)
        )
    )
    chosen = sorted(i for _rank, i in ranked[:limit])
    return [sentences[i] for i in chosen]


def _corresponding_author(paper_content: dict, english_authors) -> str:
    """Name, affiliations and e-mail of each author marked ``corresponding``.

    The English block of a bilingual paper names its authors in the same order.
    """
    affiliations = paper_content.get("affiliations")
    block = author_block(paper_content.get("authors"), affiliations)
    english = author_block(english_authors, affiliations)
    if english.corresponding:
        block = english
    plain = re.split(r"[,;&]|\band\b", english.plain)
    names = english.names or [name.strip() for name in plain if name.strip()]
    if len(names) != len(block.authors):
        names = block.names
    return "\n\n".join(
        "\n".join(
            [name, *(block.affiliations[i - 1] for i in author.affiliations)]
            + ([f"E-mail: {author.email}"] if author.email else [])
        )
        for name, author in zip(names, block.authors, strict=True)
        if author.corresponding
    )


def generate_cover_letter(
    paper_content: dict,
    journal_key: str,
    editor_name: str = "Editor-in-Chief",
    novelty: str | None = None,
    corresponding_author: str | None = None,
    checklist: dict | None = None,
    figures: list = None,
    revision: dict | None = None,
) -> str:
    """Generate a cover letter for journal submission.

    The key-findings paragraph uses abstract sentences that report results
    (never limitations, nor numbers that :func:`check_numbers` warns about).
    Statements that the manuscript complies with the journal's guidelines, that
    highlights or a graphical abstract are included, and that generative-AI use
    is declared are made only when
    :func:`submission_checklist` (pass *checklist* to reuse one) confirms them.
    Author declarations are included only when supplied as text in
    `paper_content["cover_letter_declaration"]`.
    *novelty* (default: ``paper_content["cover_letter_novelty"]``) adds a paragraph
    on the contribution; *corresponding_author* (default: the authors marked
    ``corresponding``, with affiliation and e-mail) is added below the signature.
    A conference letter is addressed to the program chairs.  With a *revision* record
    (:mod:`utils.revision_tracker`) the letter submits the revised version and names the
    response to its comments.  A missing title,
    abstract or author list triggers a ``UserWarning``.
    """
    paper_content = paper_content or {}
    guideline = _load_guideline(journal_key)
    journal_name = guideline.get("journal_name", journal_key)
    title = text_of(paper_content.get("title")).strip()
    authors = authors_text(paper_content.get("authors"))
    abstract = text_of(paper_content.get("abstract")).strip()
    keyword_field = paper_content.get("keywords")
    english = front_matter(paper_content)["english"] or {}
    title = text_of(english.get("title")).strip() or title
    abstract = text_of(english.get("abstract")).strip() or abstract
    authors = authors_text(english.get("authors")) or authors
    keyword_field = english.get("keywords") or keyword_field
    editor = text_of(editor_name).strip() or "Editor-in-Chief"
    conference = guideline.get("venue_type") == "conference"
    venue, readers = ("conference", "audience") if conference else ("journal", "readership")
    if conference and editor == "Editor-in-Chief":
        editor = "Program Chairs"
    if novelty is None:
        novelty = paper_content.get("cover_letter_novelty")
    if corresponding_author is None:
        corresponding_author = _corresponding_author(paper_content, english.get("authors"))
    missing = [
        name
        for name, value in (("title", title), ("abstract", abstract), ("authors", authors))
        if not value
    ]
    if missing:
        warnings.warn(
            f"Cover letter: paper_content has no {', '.join(missing)}; fill them in before "
            "sending the letter.",
            UserWarning,
            stacklevel=2,
        )
    if checklist is None:
        checklist = submission_checklist(paper_content, journal_key, figures=figures)

    warned = (i for i in check_numbers(paper_content)["issues"] if i["severity"] == "warning")
    passages = (issue["places"][0] for issue in warned)
    doubtful = [place["quote"] for place in passages if "abstract" in place["pointer"]]
    findings = key_findings(abstract, doubtful=doubtful)
    findings_paragraph = (
        "The main findings of the study are as follows. " + " ".join(findings) if findings else ""
    )

    keywords = parse_keywords(keyword_field)
    now = datetime.now()
    date_str = f"{now:%B} {now.day}, {now.year}"
    entitled = f' entitled "{title}"' if title else ""
    declaration = paper_content.get("cover_letter_declaration")

    opening = (
        f"We are pleased to submit our manuscript{entitled} for consideration "
        f"for publication in {journal_name}."
    )
    if revision:
        count = len(revision["comments"])
        opening = (
            f"We are pleased to submit the revised version of our manuscript{entitled} to "
            f"{journal_name}. The enclosed response answers the {count} reviewer "
            f"comment{'s' if count != 1 else ''} point by point."
        )

    paragraphs = [
        f"Dear {editor},",
        opening,
        _get_scope_statement(guideline, keywords, venue),
        findings_paragraph,
        text_of(novelty).strip(),
        "We believe this work makes a significant contribution to the field and is "
        f"well-suited for the {readers} of {journal_name}.",
        declaration.strip() if isinstance(declaration, str) else "",
        _get_highlights_note(paper_content, guideline, checklist, venue),
        "We look forward to your favorable consideration.",
        f"Sincerely,\n{authors or 'The Authors'}"
        + (
            f"\n\nCorresponding author:\n{text_of(corresponding_author).strip()}"
            if text_of(corresponding_author).strip()
            else ""
        ),
        f"Date: {date_str}",
    ]
    return "\n\n".join(p for p in paragraphs if p).strip()


def reformat_paper(
    paper_content: dict, from_journal: str, to_journal: str, convert_references: bool = True
) -> dict:
    """Reformat paper_content from one journal's format to another.

    Returns a new paper_content dict (the input is never modified) adjusted for
    the target journal: journal-specific problems are listed in ``_warnings``
    and, when the target journal uses a different reference style family
    (numbered vs author-date), the references are converted (set
    ``convert_references=False`` to keep them); the originals are kept in
    ``_original_references``.
    """
    to_guideline = _load_guideline(to_journal)
    to_key = resolve_journal_key(to_journal)
    to_ms = to_guideline.get("manuscript_structure", {}) or {}
    to_name = to_guideline.get("journal_name", to_key)

    new_content = _front_matter_for(copy.deepcopy(paper_content or {}), to_guideline)
    new_content.pop("_warnings", None)
    warnings = []

    try:
        from_guideline = _load_guideline(from_journal)
        from_key = resolve_journal_key(from_journal)
    except UnknownJournalError:
        from_guideline, from_key = None, from_journal
        warnings.append(
            f"Unknown source journal '{from_journal}'; reference style detected from the list."
        )

    abstract_words = text_of(abstract_for_limit(new_content, to_guideline)[0]).split()
    to_limit = to_ms.get("abstract_word_limit") or 300
    if len(abstract_words) > to_limit:
        warnings.append(
            f"Abstract ({len(abstract_words)} words) exceeds the {to_name} limit "
            f"({to_limit} words). Manual trimming required."
        )
    to_min = to_ms.get("abstract_word_minimum")
    if to_min and 0 < len(abstract_words) < to_min:
        warnings.append(
            f"Abstract ({len(abstract_words)} words) is shorter than the {to_name} "
            f"minimum ({to_min} words)."
        )

    if to_ms.get("highlights_required") or to_ms.get("highlights_recommended"):
        rules = highlight_rules(to_guideline)
        hl = parse_highlights(new_content.get("highlights"))
        rule_text = (
            f"{rules['min']}-{rules['max']} bullet points, max {rules['max_chars']} chars each"
        )
        verb = "requires" if to_ms.get("highlights_required") else "encourages"
        if not hl:
            warnings.append(f"{to_name} {verb} highlights ({rule_text}).")
        else:
            too_long = [i + 1 for i, h in enumerate(hl) if len(h) > rules["max_chars"]]
            if not rules["min"] <= len(hl) <= rules["max"] or too_long:
                warnings.append(
                    f"Highlights do not meet the {to_name} rule ({rule_text}): {len(hl)} given"
                    + (f", too long: {too_long}" if too_long else "")
                    + "."
                )
    if to_ms.get("graphical_abstract_required") and not new_content.get("graphical_abstract"):
        warnings.append(f"{to_name} requires a graphical abstract.")
    if (
        to_ms.get("practical_applications")
        and not text_of(new_content.get("practical_applications")).strip()
    ):
        verb = "requires" if to_ms.get("practical_applications_required", True) else "recommends"
        warnings.append(
            f"{to_name} {verb} a Practical Applications section "
            f"({to_ms['practical_applications']})."
        )
    kw = parse_keywords(new_content.get("keywords"))
    kw_min, kw_max = parse_range(to_ms.get("keywords_count"))
    if kw and ((kw_min and len(kw) < kw_min) or (kw_max and len(kw) > kw_max)):
        warnings.append(f"{len(kw)} keywords given; {to_name} allows {to_ms['keywords_count']}.")
    title_max = to_ms.get("title_max_characters")
    title = text_of(new_content.get("title")).strip()
    if title_max and len(title) > title_max:
        warnings.append(f"Title ({len(title)} chars) exceeds the {to_name} limit ({title_max}).")

    analysis = analyze_sections(new_content, to_guideline)
    missing_sections = analysis["critical_missing"] + analysis["missing"]
    if missing_sections:
        warnings.append(f"{to_name} structure: missing section(s) {missing_sections}.")
    warnings.extend(_mandatory_item_warnings(new_content, to_guideline, to_name))

    to_ref_style = to_guideline.get("references", {}).get("style", "")
    from_ref_style = (from_guideline or {}).get("references", {}).get("style", "")
    refs = normalize_references(new_content.get("references"))
    family = _detected_family(refs) or reference_style_family(from_ref_style)
    converted = False
    if refs:
        to_spec = style_for_journal(
            to_guideline, "parenthetical" if family == "author_date" else None
        )
        converted_content, stats = convert_manuscript(
            new_content, to_spec, family, from_guideline, by_citation=True
        )
        src_family = stats["family"]
        if stats["changed"] and convert_references:
            new_content = converted_content
            new_content["_original_references"] = copy.deepcopy(paper_content.get("references"))
            converted = True
            unparsed = stats["unparsed"]
            message = (
                f"References reformatted from {from_ref_style or src_family or 'the source style'}"
                f" to {to_ref_style} for {to_name}"
                + (
                    "; list sorted alphabetically"
                    if not to_spec.numbered
                    else "; list numbered in order of first citation"
                    if src_family
                    else ""
                )
                + "."
                + (
                    f" {unparsed} reference(s) could not be parsed and were left unchanged."
                    if unparsed
                    else ""
                )
            )
            warnings.append(message)
            if src_family:
                warnings.append(citation_update_note(stats))
            else:
                warnings.append(
                    "The source citation system is unknown; update the in-text citations "
                    "to match the new reference list."
                )
        elif stats["changed"]:
            warnings.append(
                f"{to_name} uses {to_ref_style} references but the list is not in that format; "
                "conversion was skipped."
            )

    if numbers := _match_numerals(new_content, from_guideline or {}, to_guideline):
        warnings.append(f"Numbers in the text now follow {to_name}: {', '.join(numbers)}.")
    if recased := _recase_headings(new_content, to_guideline):
        warnings.append(
            f"{recased} heading(s) in capitals changed to title case for {to_name}; "
            "check names and acronyms."
        )

    new_content["_ref_style"] = to_ref_style
    new_content["_reformatted"] = {
        "from": from_key,
        "to": to_key,
        "date": datetime.now().isoformat(),
        "target_journal": to_name,
        "source_journal": (from_guideline or {}).get("journal_name", from_journal),
        "references_converted": converted,
    }
    if warnings:
        new_content["_warnings"] = warnings

    return new_content


def _match_numerals(paper_content: dict, source: dict, target: dict) -> list[str]:
    """Write "Table 3" and "Section 3.3" the way *target* prints them ("Table III",
    "Section III-C") or back; return one example of each change.

    "Section II" stays unless *source* numbers its sections so: it may be a place in a tunnel.
    """
    styles = numeral_styles(target)
    if not styles.get("section") and not numeral_styles(source).get("section"):
        styles.pop("section", None)
    refs = normalize_references(paper_content.get("references"))
    counts = {"table": len(list_of(paper_content.get("tables")))}
    sections = section_numbers(paper_content.get("sections"))
    examples: dict[str, str] = {}

    def change(text: str) -> str:
        out, position = [], 0
        for _word_end, start, end, kind, number in own_references(text, counts, sections, refs):
            if kind in styles and other_numeral(text, start, end, styles[kind]):
                printed = ieee_number(number) if styles[kind] else number
                examples.setdefault(kind, f"{kind.capitalize()} {printed}")
                out += [text[position:start], printed]
                position = end
        return "".join([*out, text[position:]])

    map_texts(paper_content, change)
    return list(examples.values())


_SMALL_WORDS = frozenset(
    "a an and as at by for from in into of on or the to under using via vs with".split()
)


def _recase_headings(paper_content: dict, guideline: dict) -> int:
    """Change headings in capitals to title case for a venue that prints "Introduction".

    A word that the text writes in capitals only (RC, TPU) stays; one with inner capitals
    (OpenSees) takes the form of the text.  A word that the text lacks is an ordinary word.
    """
    from utils.word_generator import _heading_rules

    if _heading_rules(guideline)["upper"]:
        return 0
    forms: dict[str, set] = {}
    usual = (guideline.get("manuscript_structure") or {}).get("sections")
    text = " ".join(map(text_of, (body_text(paper_content), paper_content.get("abstract"), usual)))
    for word in re.findall(r"[^\W\d_][\w'’]+", text):
        forms.setdefault(word.lower(), set()).add(word)

    def title_case(match: re.Match) -> str:
        word, low = match.group(), match.group().lower()
        written = sorted(form for form in forms.get(low, ()) if form != word)
        if low in _SMALL_WORDS:
            inside = re.search(r"[^\W\d_][^:]*$", match.string[: match.start()])
            return low if inside else low.capitalize()
        unknown = low not in forms and word.removesuffix("S") not in text
        if low in written or (unknown and word not in ROMAN_NUMERALS):
            return low.capitalize() if len(low) > 2 else word
        return written[0] if written else word

    def visit(sections) -> int:
        changed = 0
        for section in sections if isinstance(sections, list) else ():
            if not isinstance(section, dict):
                continue
            heading = text_of(section.get("heading"))
            if heading == heading.upper() and re.search("[A-Z]{4}", heading):
                section["heading"] = re.sub(r"[^\W\d_][^\W\d_'’]*", title_case, heading)
                changed += section["heading"] != heading
            changed += visit(section.get("subsections"))
        return changed

    return visit(paper_content.get("sections"))


def compare_venues(paper_content: dict, from_journal: str, venues: list, figures=None) -> list:
    """What each venue would still need after :func:`reformat_paper`, least work first.

    *venues* are entries of :func:`utils.guidelines.list_journals`.  A row has ``key``,
    ``name``, ``sjr_quartile``, ``language``, ``critical`` (the number of failed critical
    checks) and ``items`` (``{"check", "message"}`` of each).  The order says nothing about
    the scope of a venue.
    """
    rows = []
    for venue in venues:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            moved = reformat_paper(paper_content, from_journal, venue["key"])
            failed = critical_failures(check_paper(moved, venue["key"], figures=figures))
        rows.append(
            {
                "key": venue["key"],
                "name": venue["name"],
                "sjr_quartile": venue.get("sjr_quartile"),
                "language": _load_guideline(venue["key"]).get("language"),
                "critical": len(failed),
                "items": [{"check": c["name"], "message": c["message"]} for c in failed],
            }
        )
    return sorted(rows, key=lambda row: (row["critical"], row["key"]))


def _front_matter_for(paper_content: dict, guideline: dict) -> dict:
    """Make the English title/abstract/keywords the main ones for a non-Korean journal.

    The replaced Korean texts move to ``_korean_front_matter``.
    """
    language = str(guideline.get("language") or "Korean")
    front = front_matter(paper_content)
    if not front["korean"] or "korean" in language.lower():
        return paper_content
    original = {}
    for name in ("title", "authors", "abstract", "keywords"):
        english = (front["english"] or {}).get(name)
        for key in (f"{name}_en", f"{name}_ko"):
            if key in paper_content:
                original[key] = paper_content.pop(key)
        if english:
            original[name] = paper_content.get(name)
            paper_content[name] = english
    for key in ("english", "language"):
        if key in paper_content:
            original[key] = paper_content.pop(key)
    paper_content["_korean_front_matter"] = original
    return paper_content


def _mandatory_item_warnings(paper_content: dict, guideline: dict, journal_name: str) -> list:
    """reformat_paper warnings for the target journal's mandatory items (guideline data)."""
    from utils.quality_checker import (
        _category_text,
        has_ai_declaration,
        korean_parts,
        missing_mandatory_sections,
        resolve_figures,
        table_is_filled,
        word_equivalents,
    )

    req = journal_requirements(guideline)
    out = []
    language = str(guideline.get("language") or "")
    if language and "korean" not in language.lower() and (korean := korean_parts(paper_content)):
        out.append(
            f"The {', '.join(korean)} must be translated: {journal_name} publishes in {language}."
        )
    if absent := missing_mandatory_sections(paper_content, guideline):
        out.append(f"{journal_name} makes these sections mandatory: {', '.join(absent)}.")
    if req["ai_declaration"]["required"] and not has_ai_declaration(paper_content):
        out.append(
            f"{journal_name} requires a generative-AI declaration "
            f"({req['ai_declaration']['where']})."
        )
    if req["ai_declaration"]["text_prohibited"] and (
        str(paper_content.get("text_authorship") or "").strip().lower() != "human"
    ):
        out.append(
            f"{journal_name} does not accept text written by generative AI; the authors must "
            "write the manuscript and set 'text_authorship' to 'human'."
        )
    if req["ai_declaration"]["artwork_forbidden"] and paper_content.get("ai_generated_figures"):
        out.append(
            f"{journal_name} does not permit AI-generated artwork; replace 'ai_generated_figures'."
        )
    if req["competing_interests"] and not has_coi_statement(paper_content):
        out.append(f"{journal_name} requires a '{req['competing_interests']}' statement.")
    nov = req["novelty_statement"]
    if nov["required"] and not text_of(paper_content.get("novelty_statement")).strip():
        limit = f" (< {nov['max_words']} words)" if nov["max_words"] else ""
        out.append(f"{journal_name} requires a novelty statement{limit}.")
    rs = req["research_significance"]
    if rs["required"]:
        words = len(_category_text(paper_content, "research_significance").split())
        if not words:
            out.append(f"{journal_name} requires a Research Significance section.")
        elif rs["max_words"] and words > rs["max_words"]:
            out.append(
                f"Research Significance has {words} words; {journal_name} allows {rs['max_words']}."
            )
    if req["max_word_equivalents"]:
        n_fig = resolve_figures(paper_content)["count"]
        n_tab = sum(1 for t in list_of(paper_content.get("tables")) if table_is_filled(t))
        low, _high, detail = word_equivalents(paper_content, guideline, n_fig, n_tab)
        if low > req["max_word_equivalents"]:
            out.append(
                f"About {low:,} word-equivalents ({detail}); {journal_name} allows "
                f"{req['max_word_equivalents']:,}. Shorten the manuscript."
            )
    return out


def _check(description: str, passed: bool, note: str = "", required: bool = True) -> dict:
    return {"description": description, "passed": bool(passed), "note": note, "required": required}


def _detected_family(refs: list) -> str | None:
    detected = detect_citation_style(refs)
    return {"numbered": "numbered", "author-date": "author_date"}.get(detected)


_ABBREVIATIONS = {
    "e.g.",
    "i.e.",
    "al.",
    "fig.",
    "figs.",
    "eq.",
    "eqs.",
    "ref.",
    "refs.",
    "no.",
    "vs.",
    "approx.",
    "ca.",
    "cf.",
    "resp.",
    "dr.",
    "prof.",
    "st.",
    "vol.",
    "pp.",
    "sec.",
    "tab.",
}
_SENTENCE_START = r"[A-Z0-9\"'(\[" + chr(0xAC00) + "-" + chr(0xD7A3) + r"]"


def _sentences(text: str) -> list[str]:
    """Split text into sentences without breaking decimals ("0.95") or "e.g."."""
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []
    pieces = re.split(rf"(?<=[.!?])\s+(?={_SENTENCE_START})", text)
    sentences: list[str] = []
    for piece in pieces:
        if sentences:
            last_word = sentences[-1].rsplit(" ", 1)[-1]
            if last_word.lower() in _ABBREVIATIONS or re.fullmatch(
                r"(?:[A-Za-z]\.){2,}", last_word
            ):
                sentences[-1] += " " + piece
                continue
        sentences.append(piece)
    return sentences


_STOPWORDS = {
    "and",
    "the",
    "for",
    "with",
    "from",
    "into",
    "using",
    "based",
    "under",
    "over",
    "via",
    "its",
    "their",
    "this",
    "that",
    "of",
    "in",
    "on",
    "to",
    "a",
    "an",
    "by",
    "or",
}


def _stem(word: str) -> str:
    return word[:-1] if len(word) > 4 and word.endswith("s") and not word.endswith("ss") else word


def _get_scope_statement(guideline: dict, keywords, venue: str = "journal") -> str:
    scope = text_of(guideline.get("scope", ""))
    if not scope:
        return f"This work falls within the scope of the {venue}."
    if isinstance(keywords, str) or keywords is None:
        keywords = parse_keywords(keywords)
    scope_words = {_stem(w) for w in re.findall(r"[a-z0-9]+", scope.lower())}
    matching = []
    for kw in keywords:
        words = [w for w in re.findall(r"[a-z0-9]+", kw.lower()) if w not in _STOPWORDS]
        if any(len(w) >= 3 and _stem(w) in scope_words for w in words):
            matching.append(kw.strip())
    if matching:
        return (
            f"This work addresses topics within the {venue}'s scope, specifically in the areas of "
            f"{', '.join(matching[:3])}."
        )
    return f"This work falls within the scope of the {venue}."


def _get_highlights_note(
    paper_content: dict, guideline: dict, checklist: dict | None = None, venue: str = "journal"
) -> str:
    """Compliance sentences for the cover letter, each backed by the checklist.

    Without a *checklist* only verifiable facts are stated (no compliance claim).
    """
    ms = guideline.get("manuscript_structure", {}) or {}
    items = (checklist or {}).get("items", [])

    def ok(prefix: str) -> bool:
        matching = [i for i in items if i["description"].startswith(prefix)]
        return bool(matching) and all(i["passed"] for i in matching)

    notes = []
    if checklist and checklist.get("ready"):
        notes.append(
            f"We confirm that the manuscript complies with the {venue}'s guidelines for authors."
        )
    if parse_highlights(paper_content.get("highlights")) and ok("Highlights"):
        if ms.get("highlights_required"):
            notes.append("Highlights are included as required.")
        elif ms.get("highlights_recommended"):
            notes.append("Highlights are included.")
    if ok("Graphical abstract prepared"):
        notes.append("A graphical abstract is provided.")
    if ok("Generative-AI use declared"):
        notes.append(
            "The use of generative AI and AI-assisted technologies in preparing the manuscript "
            "is disclosed in the manuscript."
        )
    return " ".join(notes) if notes else ""
