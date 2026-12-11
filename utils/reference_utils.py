"""Reference format validation and checking for PaperFactory.

Besides the public checks (:func:`validate_references`, :func:`check_duplicates`,
:func:`detect_citation_style`) this module provides the low-level helpers the
other checkers share, so that every module agrees on what a "year" or a "DOI"
inside a reference string is:

* :func:`normalize_references` -- accept a list, a newline-separated string or
  ``None`` and return clean reference strings;
* :func:`extract_year` -- the publication year, ignoring digits inside DOIs,
  URLs, page ranges, article numbers and standard designations
  (``EN 1993-1-3``);
* :func:`extract_doi` / :func:`has_doi` -- DOI detection (``https://doi.org/``,
  ``doi:`` / ``DOI:`` labels and bare ``10.xxxx/...`` DOIs).
"""

from __future__ import annotations

import datetime
import re
from collections.abc import Iterable

# ── Shared helpers ───────────────────────────────────────────────────────────

#: A DOI: "10." + registrant code + "/" + suffix (no whitespace).  Angle brackets
#: are allowed only in SICI-style suffixes (``...25:12<1395::AID-EQE631>3.0.CO;2-G``).
DOI_PATTERN = r"10\.\d{4,9}/(?:[^\s\"<>]|<[^\s<>\"]*::[^\s<>\"]*>)+"
_DOI_RE = re.compile(DOI_PATTERN)
# A DOI with whatever label/URL precedes it, used to blank DOIs out of a string.
_DOI_SPAN_RE = re.compile(
    r"(?:https?://(?:dx\.)?doi\.org/|\bdoi\s*:?\s*)?" + DOI_PATTERN, re.IGNORECASE
)
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)

# Leading list numbering: "[12]", "12.", "(12)", "12)" -- never a bare year.
_NUMBERING_RE = re.compile(r"^\s*(?:\[\s*\d{1,4}\s*\]|\(\s*\d{1,4}\s*\)|\d{1,4}\s*[.)])\s*")

# A four-digit year 1800-2099 that is not glued to other digits, letters,
# hyphens/dashes (page ranges, "EN 1993-1-3") or slashes.  Hangul may follow
# ("2023년").  An optional disambiguation letter ("2023a") is allowed.
_YEAR_RE = re.compile(
    r"(?:(?<![A-Za-z0-9\-\u2010-\u2015/])|(?<=[\s;:]c))"  # "c2002": NLM copyright year
    r"((?:18|19|20)\d{2})([a-z])?"
    r"(?![A-Za-z0-9\-\u2010-\u2015/]|\.\d)"
)


def normalize_references(references) -> list[str]:
    """Return *references* as a list of non-empty, stripped strings.

    Accepts a list/tuple (``None`` and blank entries are dropped), a single
    newline-separated string, or ``None``.
    """
    if references is None:
        return []
    if isinstance(references, str):
        return [line.strip() for line in references.splitlines() if line.strip()]
    if isinstance(references, dict):
        references = references.values()
    if not isinstance(references, Iterable):
        references = [references]
    return [str(r).strip() for r in references if r is not None and str(r).strip()]


def _indexed_references(references) -> list[tuple[int, str]]:
    """Like :func:`normalize_references` but keep each entry's original index.

    A non-list value (a number, a dict) is treated as a single entry rather
    than iterated (so a dict's keys are never taken for references).
    """
    if references is None:
        return []
    if isinstance(references, str):
        return list(enumerate(normalize_references(references)))
    if not isinstance(references, (list, tuple)):
        text = str(references).strip()
        return [(0, text)] if text else []
    out = []
    for i, ref in enumerate(references):
        if ref is None:
            continue
        text = str(ref).strip()
        if text:
            out.append((i, text))
    return out


def strip_numbering(ref: str) -> str:
    """Remove a leading list number such as ``[1]``, ``1.`` or ``(1)``."""
    return _NUMBERING_RE.sub("", ref or "", count=1).strip()


def extract_doi(ref: str) -> str | None:
    """Return the bare DOI (``10.xxxx/...``) found in *ref*, or ``None``."""
    match = _DOI_RE.search(ref or "")
    if not match:
        return None
    doi = match.group().rstrip(".,;:")
    # Drop closing brackets that belong to the surrounding text, not the DOI.
    for open_c, close_c in (("(", ")"), ("[", "]")):
        while doi.endswith(close_c) and doi.count(close_c) > doi.count(open_c):
            doi = doi[:-1].rstrip(".,;:")
    return doi


def has_doi(ref: str) -> bool:
    """True if *ref* contains a DOI (URL form, ``doi:`` label or bare DOI)."""
    return extract_doi(ref) is not None


def remove_identifiers(ref: str) -> str:
    """Blank out DOIs and URLs so their digits are not mistaken for years."""
    text = _DOI_SPAN_RE.sub(" ", ref or "")
    return _URL_RE.sub(" ", text)


def extract_year(ref: str, current_year: int | None = None) -> int | None:
    """Return the publication year of a reference string, or ``None``.

    Heuristics, in order of preference:

    1. a parenthesised year -- ``(2018)`` -- preferring the one that follows
       a volume/issue (``158 (2018)``) over one inside a title;
    2. a year standing as its own field (followed by ``.``, ``,``, ``;``,
       ``:`` or the end): the first one when it directly follows the author
       block (``Beskos, D. E. 1987.``), otherwise the last one (Elsevier book
       style ``..., CRC Press, Boca Raton, 2018.``);
    3. any other year-like number.

    Digits inside DOIs/URLs, page ranges (``2001-2015``), article numbers and
    standard designations (``EN 1993-1-3``) are ignored, as are years later
    than ``current_year + 1``.
    """
    if not ref:
        return None
    if current_year is None:
        current_year = datetime.date.today().year
    text = remove_identifiers(str(ref))
    text = strip_numbering(text)

    candidates = []
    for m in _YEAR_RE.finditer(text):
        year = int(m.group(1))
        if year > current_year + 1:
            continue
        before = text[: m.start()]
        after = text[m.end() :]
        candidates.append((year, before, after))
    if not candidates:
        return None

    parenthesised = [
        c for c in candidates if c[1].rstrip().endswith("(") and c[2].lstrip().startswith(")")
    ]
    if parenthesised:
        for year, before, _after in parenthesised:
            prefix = before.rstrip()[:-1].rstrip()
            if prefix and (prefix[-1].isdigit() or prefix[-1] == ")"):
                return year
        return parenthesised[0][0]

    standalone = [c for c in candidates if re.match(r"\s*(?:[.,;:]|$)", c[2])]
    if standalone:
        first_year, first_before, first_after = standalone[0]
        if first_after.startswith(".") and first_before.rstrip().endswith("."):
            return first_year  # author-date: "Name, I. 2019. Title ..."
        return standalone[-1][0]

    return candidates[0][0]


# ── Public checks ────────────────────────────────────────────────────────────


_LABEL_RE = re.compile(r"^\s*(?:\[\s*(\d{1,4})\s*\]|\(\s*(\d{1,4})\s*\)|(\d{1,4})\s*[.)])\s*")


def _issue(index, text, ref, severity="error", code="", **extra) -> dict:
    out = {"index": index, "issue": text, "reference": ref, "severity": severity, "code": code}
    out.update(extra)
    return out


def _format_key(text: str) -> str:
    """Comparison form for format checks (dash, quote and space variants are equal)."""
    from utils.rich_text import strip_markup

    text = strip_markup(text)
    text = re.sub(r"[\u2010-\u2015\u2212]", "-", text)
    text = text.replace("\u201c", '"').replace("\u201d", '"').replace("\u2019", "'")
    return re.sub(r"\s+", " ", text).strip().rstrip(".").strip()


def validate_references(references, guideline: dict, check_style: bool = True) -> list[dict]:
    """Validate references against a journal guideline.  Returns a list of issues.

    *references* may be a list or a newline-separated string; ``None`` and
    blank entries are skipped (a non-list value is checked as one entry).
    Each issue is a dict with ``index`` (0-based position in the given list),
    ``issue`` (message), ``reference``, ``severity`` (``"error"`` or
    ``"warning"``) and ``code``; format issues add ``expected`` (the entry
    rendered in the journal's style).

    Checks:

    * ``missing_doi`` -- journal articles without a DOI when the guideline
      requires DOIs (books, standards, reports and theses are exempt);
    * ``missing_year`` / ``too_short`` / ``unparsed``;
    * with ``check_style`` (and a guideline): ``format`` -- the entry differs
      from the journal's own layout (author format, order of elements,
      journal abbreviation, punctuation; Elsevier journals accept any
      consistent style at submission, so this is a warning there),
      ``author_limit`` (more authors than the style lists), ``numbering``
      (missing, duplicated or out-of-sequence list numbers in numbered
      styles; numbers in author-date lists), ``list_order`` (author-date
      lists must be alphabetical) and ``mixed_styles``.
    """
    issues = []
    ref_config = (guideline or {}).get("references", {}) or {}
    doi_required = ref_config.get("doi_required", False)
    entries = _indexed_references(references)

    from utils.reference_model import parse_reference

    parsed = {i: parse_reference(text) for i, text in entries}
    for i, ref_stripped in entries:
        ref = parsed[i]
        needs_doi = ref.type == "article" if ref.parsed else True
        if doi_required and needs_doi and not has_doi(ref_stripped):
            issues.append(_issue(i, "Missing DOI", ref_stripped, code="missing_doi"))
        if extract_year(ref_stripped) is None:
            issues.append(
                _issue(i, "Missing or unrecognized year", ref_stripped, code="missing_year")
            )
        if len(ref_stripped) < 20:
            issues.append(
                _issue(
                    i, "Reference appears incomplete (too short)", ref_stripped, code="too_short"
                )
            )

    if check_style and guideline and entries:
        issues += _style_issues(entries, parsed, guideline)
    issues.sort(key=lambda x: x["index"] if isinstance(x["index"], int) else -1)
    return issues


def _style_issues(entries, parsed, guideline) -> list[dict]:
    from utils.reference_styles import order_references, render, style_for_journal

    numbered_entries = sum(1 for _i, text in entries if _LABEL_RE.match(text))
    # ACI accepts numerical or parenthetical (Harvard) lists: check the one used.
    variant = "parenthetical" if numbered_entries * 2 < len(entries) else None
    spec = style_for_journal(guideline, variant)
    publisher = str(guideline.get("publisher", "")).lower()
    # Elsevier: "References can be in any style or format as long as the style is
    # consistent ... Our journal reference style will be applied at proof stage."
    severity = "warning" if "elsevier" in publisher else "error"
    issues = []
    labels = []
    for position, (i, text) in enumerate(entries, 1):
        ref = parsed[i]
        m = _LABEL_RE.match(text)
        label = int(next(g for g in m.groups() if g)) if m else None
        labels.append((i, label, text))
        if not ref.parsed:
            issues.append(
                _issue(
                    i,
                    "Reference could not be parsed; check that it follows the journal's format",
                    text,
                    severity="warning",
                    code="unparsed",
                )
            )
            continue
        if spec.max_authors and len(ref.authors) > spec.max_authors:
            issues.append(
                _issue(
                    i,
                    f"More than {spec.max_authors} authors: list the first "
                    f"{spec.max_authors} followed by 'et al.'",
                    text,
                    severity=severity,
                    code="author_limit",
                )
            )
        expected = render(ref, spec, position)
        got_body = _format_key(strip_numbering(text))
        exp_body = _format_key(strip_numbering(expected))
        if got_body != exp_body:
            issues.append(
                _issue(
                    i,
                    f"Does not follow the {spec.name} format",
                    text,
                    severity=severity,
                    code="format",
                    expected=expected,
                )
            )
        elif (
            spec.numbered and m and not text.lstrip().startswith(spec.label.format(n=label).strip())
        ):
            issues.append(
                _issue(
                    i,
                    f"List label should be written '{spec.label.format(n=label).strip()}'",
                    text,
                    severity=severity,
                    code="format",
                    expected=expected,
                )
            )

    if spec.numbered:
        seen: dict[int, int] = {}
        for position, (i, label, text) in enumerate(labels, 1):
            if label is None:
                issues.append(
                    _issue(i, f"Missing list number (expected {position})", text, code="numbering")
                )
            elif label in seen:
                issues.append(
                    _issue(
                        i,
                        f"Duplicate list number {label} (also entry {seen[label] + 1})",
                        text,
                        code="numbering",
                    )
                )
            elif label != position:
                issues.append(
                    _issue(
                        i,
                        f"List number {label} out of sequence (expected {position})",
                        text,
                        code="numbering",
                    )
                )
            if label is not None:
                seen.setdefault(label, i)
    else:
        numbered = [(i, text) for i, label, text in labels if label is not None]
        if numbered:
            i, text = numbered[0]
            issues.append(
                _issue(
                    i,
                    f"{spec.name} reference lists are not numbered "
                    f"({len(numbered)} numbered entr{'y' if len(numbered) == 1 else 'ies'})",
                    text,
                    code="numbering",
                )
            )
        refs = [parsed[i] for i, _ in entries]
        order = order_references(refs, spec)
        if order != sorted(order):
            first_bad = next(k for k, idx in enumerate(order) if idx != k)
            i, text = entries[first_bad]
            issues.append(
                _issue(
                    i,
                    "Reference list is not in alphabetical order (first author, then year)",
                    text,
                    code="list_order",
                )
            )

    layouts: dict[str, list[int]] = {}
    for i, _text in entries:
        ref = parsed[i]
        if ref.parsed and ref.type == "article" and ref.layout:
            layouts.setdefault(ref.layout, []).append(i)
    if len(layouts) > 1:
        counts = ", ".join(f"{k}: {len(v)}" for k, v in sorted(layouts.items()))
        minority = min(layouts.values(), key=len)
        i = minority[0]
        issues.append(
            _issue(
                i,
                f"Reference list mixes formats ({counts}); use one consistent style",
                dict(entries)[i],
                severity="warning",
                code="mixed_styles",
            )
        )
    return issues


def _normalize_for_compare(ref: str) -> str:
    """Normalise a reference for duplicate detection (numbering, case, punctuation)."""
    clean = strip_numbering(ref).lower()
    clean = re.sub(r"[\u2010-\u2015]", "-", clean)  # unify dashes
    clean = re.sub(r"[^\w\s]", " ", clean)  # punctuation is not significant
    return re.sub(r"\s+", " ", clean).strip()


def _work_key(ref: str) -> tuple | None:
    """(first author, year, normalised title) of a parsed reference, for fuzzy matching."""
    import unicodedata

    from utils.reference_model import parse_reference

    parsed = parse_reference(ref)
    if not parsed.parsed or not parsed.title or not parsed.year:
        return None
    words = re.findall(r"\w+", unicodedata.normalize("NFKD", parsed.title).casefold())
    if len(words) < 3:
        return None
    first = parsed.first_author or parsed.number
    first = unicodedata.normalize("NFKD", first).encode("ascii", "ignore").decode().casefold()
    return (re.sub(r"[^a-z]", "", first), parsed.year, " ".join(words))


def check_duplicates(references) -> list[dict]:
    """Detect duplicate references. Returns list of duplicate pairs.

    Two entries are duplicates when they are identical after removing list
    numbering, case, punctuation and whitespace differences, when they carry
    the same DOI, or -- for the same paper written in different formats
    (Elsevier vs APA, full vs abbreviated journal name, with or without DOI)
    -- when their first author, year and title agree.  Each result has
    ``index_a`` (first occurrence), ``index_b`` (the duplicate),
    ``reference`` and ``reason``.
    """
    duplicates = []
    seen_text: dict[str, int] = {}
    seen_doi: dict[str, int] = {}
    seen_work: dict[tuple, int] = {}

    for i, ref in _indexed_references(references):
        norm = _normalize_for_compare(ref)
        if not norm:
            continue
        doi = extract_doi(ref)
        doi = doi.lower() if doi else None
        work = _work_key(ref)

        if norm in seen_text:
            first, reason = seen_text[norm], "identical text"
        elif doi and doi in seen_doi:
            first, reason = seen_doi[doi], "same DOI"
        elif work and work in seen_work:
            first, reason = seen_work[work], "same first author, year and title"
        else:
            first = None
        if first is not None:
            duplicates.append({"index_a": first, "index_b": i, "reference": ref, "reason": reason})
        seen_text.setdefault(norm, i)
        if doi:
            seen_doi.setdefault(doi, i)
        if work:
            seen_work.setdefault(work, i)

    return duplicates


_AUTHOR_DATE_MARKER_RE = re.compile(
    r"\(\s*(?:18|19|20)\d{2}[a-z]?\s*\)\s*[.,:]|(?<![\d\-])(?:18|19|20)\d{2}[a-z]?\.(?:\s|$)"
)


def _classify_reference(ref: str) -> str:
    if _NUMBERING_RE.match(ref) and not re.match(r"^\s*(?:18|19|20)\d{2}\.", ref):
        return "numbered"
    head = remove_identifiers(ref)
    if _AUTHOR_DATE_MARKER_RE.search(head):
        return "author-date"
    if re.match(r"^[A-Z][a-z]+.*\d{4}", ref):
        return "author-date"
    return "unknown"


def detect_citation_style(references: list[str]) -> str:
    """Detect whether references use numbered [1] or author-date style.

    Returns ``"numbered"``, ``"author-date"`` or ``"unknown"``.  The decision
    is a majority vote over all references (a string is split into lines).
    """
    refs = normalize_references(references)
    if not refs:
        return "unknown"
    votes = {"numbered": 0, "author-date": 0}
    for ref in refs:
        kind = _classify_reference(ref)
        if kind in votes:
            votes[kind] += 1
    if not any(votes.values()):
        return "unknown"
    if votes["numbered"] == votes["author-date"]:
        # Tie: fall back to the first classifiable entry (old behaviour).
        for ref in refs:
            kind = _classify_reference(ref)
            if kind != "unknown":
                return kind
    return max(votes, key=votes.get)
