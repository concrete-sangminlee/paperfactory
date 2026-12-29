"""Journal guideline registry — the single source of truth for guideline JSON files.

Every module that needs journal formatting rules should go through
:func:`load_guideline` instead of opening ``guidelines/*.json`` directly.  The
registry adds:

* case-insensitive keys, an optional ``.json`` suffix and a small alias table
  (e.g. ``jcsr`` -> ``steel_comp_struct``);
* helpful errors that suggest the closest valid key;
* in-process caching (callers always receive an independent deep copy, so
  mutating the returned dict never corrupts the cache);
* schema validation (:func:`validate_guideline`), also applied (as a
  :class:`GuidelineWarning`) to custom guideline files when they are loaded;
* a custom directory via the ``PAPERFACTORY_GUIDELINES_DIR`` environment
  variable, searched before the bundled ``guidelines/`` folder, so custom
  journals can be added (or a bundled one overridden) without touching the
  repository; an unreadable file raises :class:`GuidelineError` naming it and
  is skipped by :func:`list_journals`.
"""

from __future__ import annotations

import copy
import difflib
import json
import os
import re
import warnings
from functools import lru_cache

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_GUIDELINES_DIR = os.path.join(PROJECT_ROOT, "guidelines")
GUIDELINES_DIR_ENV = "PAPERFACTORY_GUIDELINES_DIR"

GUIDELINES_DIR = DEFAULT_GUIDELINES_DIR

JOURNAL_ALIASES = {
    "jcsr": "steel_comp_struct",
    "engstruct": "eng_structures",
    "cbm": "const_build_mat",
    "ccc": "cem_con_comp",
    "aic": "autom_constr",
    "buildings": "buildings_mdpi",
    "ksce": "ksce_jce",
    "jksce": "ksce_kr",
    "ksce_jcer": "ksce_kr",
    "kci": "jkci",
    "kssc": "jkssc",
    "kjoss": "jkssc",
    "eesk": "jeesk",
    "aik": "jaik",
    "ksmi": "jksmi",
    "coseik": "jcoseik",
    "kibc": "jkibc",
    "kosham": "jkosham",
    "kicem": "kjcem",
    "weik": "jweik",
    "ksre": "ijhe",
    "kta": "jktua",
}

REQUIRED_KEYS = (
    "journal_name",
    "abbreviation",
    "publisher",
    "scope",
    "formatting",
    "manuscript_structure",
    "references",
    "figures_tables",
    "submission_notes",
)

REQUIRED_STRUCTURE_KEYS = ("sections", "abstract_word_limit")

REQUIRED_REFERENCE_KEYS = ("style", "examples")


class UnknownJournalError(FileNotFoundError, ValueError):
    """Raised when a journal key does not match any guideline file.

    Subclasses :class:`FileNotFoundError` for backwards compatibility with code
    that caught the error raised by the old per-module loaders, and
    :class:`ValueError` because an unknown key is, semantically, a bad value.
    """


class GuidelineError(ValueError):
    """Raised when a guideline file exists but cannot be read (bad JSON, not an object)."""


class GuidelineWarning(UserWarning):
    """Issued once per file when a custom guideline does not match the schema."""


def get_guidelines_dirs() -> list[str]:
    """Return the guideline search path: the ``PAPERFACTORY_GUIDELINES_DIR`` override
    first, then the bundled ``guidelines/`` folder.

    A custom folder therefore *adds* journals (or overrides a bundled one with
    the same key) instead of hiding the 16 bundled journals.
    """
    dirs = []
    for directory in (os.environ.get(GUIDELINES_DIR_ENV), DEFAULT_GUIDELINES_DIR):
        if directory and os.path.abspath(directory) not in map(os.path.abspath, dirs):
            dirs.append(directory)
    return dirs


def _available_keys(directory: str) -> list[str]:
    if not os.path.isdir(directory):
        return []
    return sorted(f[:-5] for f in os.listdir(directory) if f.endswith(".json"))


def _guideline_path(key: str) -> str | None:
    """Path of *key*'s file in the first search directory that has it."""
    for directory in get_guidelines_dirs():
        path = os.path.join(directory, f"{key}.json")
        if os.path.isfile(path):
            return path
    return None


def available_journal_keys() -> list[str]:
    """Return the sorted list of canonical journal keys (custom and bundled)."""
    keys = set()
    for directory in get_guidelines_dirs():
        keys.update(_available_keys(directory))
    return sorted(keys)


def resolve_journal_key(journal_key: str) -> str:
    """Normalise *journal_key* to a canonical guideline key.

    Accepts mixed case, surrounding whitespace, a trailing ``.json`` and the
    aliases in :data:`JOURNAL_ALIASES`.

    Raises
    ------
    UnknownJournalError
        If no guideline matches; the message lists close matches.
    """
    if not isinstance(journal_key, str) or not journal_key.strip():
        raise UnknownJournalError(f"Journal key must be a non-empty string, got {journal_key!r}")

    key = journal_key.strip().lower()
    if key.endswith(".json"):
        key = key[:-5]
    key = key.replace("-", "_").replace(" ", "_")
    key = JOURNAL_ALIASES.get(key, key)

    keys = available_journal_keys()
    if key in keys:
        return key
    if not keys:
        raise UnknownJournalError(
            f"No guideline files found in {', '.join(get_guidelines_dirs())}. Run PaperFactory "
            f"from a repository clone (pip install -e .) or set {GUIDELINES_DIR_ENV}."
        )

    close = difflib.get_close_matches(key, keys + list(JOURNAL_ALIASES), n=6, cutoff=0.5)
    suggestions = sorted(close, key=lambda c: _edit_distance(key, c))[:3]
    hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
    raise UnknownJournalError(
        f"Guideline not found for journal '{journal_key}'.{hint} "
        f"Available: {', '.join(keys) or '(none)'}"
    )


def _edit_distance(a: str, b: str) -> int:
    """Optimal string alignment distance: insertions, deletions, substitutions, swaps."""
    prev2, prev = None, list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        row = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            row[j] = min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + (ca != cb))
            if i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                row[j] = min(row[j], prev2[j - 2] + 1)
        prev2, prev = prev, row
    return prev[-1]


@lru_cache(maxsize=64)
def _load_cached(path: str, mtime_ns: int) -> dict:
    try:
        with open(path, encoding="utf-8-sig") as f:
            data = json.load(f)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise GuidelineError(f"Invalid guideline file {path}: {e}") from None
    if not isinstance(data, dict):
        raise GuidelineError(f"Invalid guideline file {path}: expected a JSON object")
    if os.path.dirname(os.path.abspath(path)) != os.path.abspath(DEFAULT_GUIDELINES_DIR):
        issues = validate_guideline(data)
        if issues:
            warnings.warn(
                f"Guideline {path} does not match the schema: {'; '.join(issues)}",
                GuidelineWarning,
                stacklevel=3,
            )
    return data


def load_guideline(journal_key: str) -> dict:
    """Load the guideline for *journal_key* and return an independent copy.

    Raises
    ------
    UnknownJournalError
        If no guideline file matches the key.
    GuidelineError
        If the file is not valid JSON or not a JSON object (the message names it).
    """
    key = resolve_journal_key(journal_key)
    path = _guideline_path(key)
    if path is None:
        raise UnknownJournalError(f"Guideline not found for journal '{journal_key}'")
    data = _load_cached(path, os.stat(path).st_mtime_ns)
    return copy.deepcopy(data)


def list_journals(skipped: list | None = None) -> list[dict]:
    """Return metadata for every available journal, sorted by key.

    An unreadable guideline file is skipped instead of breaking the listing.
    Pass a list as *skipped* to receive ``{"key", "error"}`` entries for them;
    otherwise a :class:`GuidelineWarning` is issued per skipped file.
    """
    journals = []
    for key in available_journal_keys():
        try:
            g = load_guideline(key)
        except (GuidelineError, OSError) as e:
            if skipped is not None:
                skipped.append({"key": key, "error": str(e)})
            else:
                warnings.warn(f"Skipping journal '{key}': {e}", GuidelineWarning, stacklevel=2)
            continue
        ms = g.get("manuscript_structure", {})
        journals.append(
            {
                "key": key,
                "name": g.get("journal_name", key),
                "venue_type": g.get("venue_type", "journal"),
                "abbreviation": g.get("abbreviation", ""),
                "publisher": g.get("publisher", ""),
                "reference_style": g.get("references", {}).get("style", ""),
                "abstract_word_limit": ms.get("abstract_word_limit"),
                "highlights_required": bool(ms.get("highlights_required")),
                "highlights_recommended": bool(ms.get("highlights_recommended")),
                "graphical_abstract_required": bool(ms.get("graphical_abstract_required")),
                "word_limit": ms.get("word_limit"),
                **journal_indexing(g),
            }
        )
    return journals


_NUMBERED_STYLE_RE = re.compile(r"(?<!un)number|numeric|vancouver|\[\s*1\s*\]|superscript", re.I)
_AUTHOR_DATE_STYLE_RE = re.compile(r"author[\s-]*date|harvard|\bapa\b|author[\s,-]*\(?year", re.I)


def reference_style_family(style) -> str | None:
    """Citation family named by a guideline reference style (or format) text.

    Returns ``"numbered"`` (e.g. "Elsevier Vancouver (numbered)", "MDPI Numbered"),
    ``"author_date"`` (e.g. "Elsevier Harvard (author-date)", "APA 7th edition",
    "ASCE Author-Date") or ``None`` when the text names neither family or both
    (ACI accepts numerical *or* parenthetical references).
    """
    text = str(style or "")
    numbered = bool(_NUMBERED_STYLE_RE.search(text))
    author_date = bool(_AUTHOR_DATE_STYLE_RE.search(text))
    if numbered == author_date:
        return None
    return "numbered" if numbered else "author_date"


def validate_guideline(guideline: dict) -> list[str]:
    """Return a list of schema problems for a guideline dict (empty if valid)."""
    issues = []
    if not isinstance(guideline, dict):
        return ["Guideline must be a JSON object"]

    for key in REQUIRED_KEYS:
        if key not in guideline:
            issues.append(f"Missing top-level key: {key}")

    ms = guideline.get("manuscript_structure", {})
    if isinstance(ms, dict):
        for key in REQUIRED_STRUCTURE_KEYS:
            if key not in ms:
                issues.append(f"Missing manuscript_structure.{key}")
        sections = ms.get("sections")
        if sections is not None and (
            not isinstance(sections, list) or not all(isinstance(s, str) for s in sections)
        ):
            issues.append("manuscript_structure.sections must be a list of strings")
        for key in ("mandatory_sections", "mandatory_statements"):
            if key in ms and not (
                isinstance(ms[key], list) and all(isinstance(s, str) and s for s in ms[key])
            ):
                issues.append(f"manuscript_structure.{key} must be a list of strings")
        for key in (
            "abstract_word_limit",
            "abstract_word_recommended_minimum",
            "word_limit",
            "page_limit",
            "min_body_words",
            "char_limit",
            "abstract_char_limit",
            "korean_abstract_max_chars",
        ):
            value = ms.get(key)
            if value is not None and (
                not isinstance(value, int) or isinstance(value, bool) or value <= 0
            ):
                issues.append(f"manuscript_structure.{key} must be a positive integer")
        for key in ("min_figures", "min_tables", "min_references"):
            value = ms.get(key)
            if value is not None and (
                not isinstance(value, int) or isinstance(value, bool) or value < 0
            ):
                issues.append(f"manuscript_structure.{key} must be a non-negative integer")
        if "page_limit_note" in ms and not isinstance(ms["page_limit_note"], str):
            issues.append("manuscript_structure.page_limit_note must be a string")
        for key in (
            "highlights_required",
            "highlights_recommended",
            "korean_abstract_chars_with_spaces",
            "graphical_abstract_required",
            "practical_applications_required",
            "anonymous_review",
            "page_limit_includes_references",
        ):
            if key in ms and not isinstance(ms[key], bool):
                issues.append(f"manuscript_structure.{key} must be true or false")
    else:
        issues.append("manuscript_structure must be an object")

    refs = guideline.get("references", {})
    if isinstance(refs, dict):
        for key in REQUIRED_REFERENCE_KEYS:
            if key not in refs:
                issues.append(f"Missing references.{key}")
        examples = refs.get("examples")
        if examples is not None and (not isinstance(examples, list) or not examples):
            issues.append("references.examples must be a non-empty list")
    else:
        issues.append("references must be an object")

    for key in ("formatting", "figures_tables", "submission_notes"):
        if key in guideline and not isinstance(guideline[key], dict):
            issues.append(f"{key} must be an object")
    if isinstance(guideline.get("formatting"), dict):
        issues.extend(_formatting_issues(guideline["formatting"]))
    if guideline.get("venue_type", "journal") not in VENUE_TYPES:
        issues.append(f"venue_type must be one of {', '.join(VENUE_TYPES)}")
    notes = guideline.get("submission_notes")
    checklist = notes.get("checklist") if isinstance(notes, dict) else None
    if checklist is not None and not (
        isinstance(checklist, dict) and isinstance(checklist.get("name"), str)
    ):
        issues.append("submission_notes.checklist must be an object with a name")
    if isinstance(notes, dict) and "ai_text_prohibited" in notes:
        if not isinstance(notes["ai_text_prohibited"], bool):
            issues.append("submission_notes.ai_text_prohibited must be true or false")
        elif notes["ai_text_prohibited"] and not isinstance(notes.get("ai_text_rule"), str):
            issues.append("submission_notes.ai_text_prohibited needs submission_notes.ai_text_rule")
    options = refs.get("renderer_options") if isinstance(refs, dict) else None
    if options is not None and not (
        isinstance(options, dict)
        and set(options) <= {"doi_format", "month"}
        and isinstance(options.get("doi_format", ""), str)
        and isinstance(options.get("month", False), bool)
    ):
        issues.append("references.renderer_options may set doi_format (text) and month (bool)")

    if "indexing" in guideline:
        issues.extend(_indexing_issues(guideline["indexing"]))

    return issues


WOS_INDEXES = ("SCI", "SCIE", "ESCI", "none")
SJR_QUARTILES = ("Q1", "Q2", "Q3", "Q4")
KCI_LEVELS = ("우수등재", "등재", "등재후보")
KIISE_GRADES = ("S", "A")
VENUE_TYPES = ("journal", "conference")


EXPORT_FORMATS = ("docx", "latex", "pdf")
SUBMISSION_FORMATS = (*EXPORT_FORMATS, "hwp")
ACM_FORMATS = ("sigconf", "sigplan", "acmtog", "acmsmall", "manuscript")
LATEX_CLASSES = ("acmart", "IEEEtran", "llncs", "article")


def _formatting_issues(formatting: dict) -> list[str]:
    """Schema problems of ``formatting.submission_formats`` and ``formatting.latex``."""
    issues = []
    formats = formatting.get("submission_formats")
    if formats is not None:
        if not isinstance(formats, list) or not formats or set(formats) - set(SUBMISSION_FORMATS):
            issues.append(
                f"formatting.submission_formats must list {', '.join(SUBMISSION_FORMATS)}"
            )
    if "latex" not in formatting:
        return issues
    latex = formatting["latex"]
    if not isinstance(latex, dict) or latex.get("class") not in LATEX_CLASSES:
        return [*issues, f"formatting.latex.class must be one of {', '.join(LATEX_CLASSES)}"]
    for key, value in latex.items():
        if key in ("options", "review", "preamble", "package_review"):
            valid = isinstance(value, list) and all(isinstance(v, str) and v for v in value)
        elif key == "text_block_in":
            valid = (
                isinstance(value, list)
                and len(value) == 3
                and all(isinstance(v, (int, float)) and v >= 0 for v in value)
            )
        else:
            valid = key in ("class", "journal", "package", "download") and isinstance(value, str)
        if not valid:
            issues.append(f"formatting.latex.{key} is not valid")
    if latex["class"] == "acmart" and not set(ACM_FORMATS) & set(latex.get("options") or ()):
        issues.append(f"formatting.latex.options needs one of {', '.join(ACM_FORMATS)}")
    if latex["class"] == "article" and not {"package", "text_block_in"} <= latex.keys():
        issues.append("formatting.latex for article needs package and text_block_in")
    if "package" in latex and "download" not in latex:
        issues.append("formatting.latex.package needs formatting.latex.download")
    return issues


def default_format(guideline: dict) -> str:
    """The venue's first accepted format; Word where none is recorded, or for HWP."""
    accepted = (guideline.get("formatting") or {}).get("submission_formats") or ("docx",)
    return accepted[0] if accepted[0] in EXPORT_FORMATS else "docx"


_FORMAT_NAMES = {"docx": "Word", "latex": "LaTeX", "pdf": "PDF", "hwp": "HWP"}


def format_rule(guideline: dict) -> tuple[str, str]:
    """``("Word or PDF", wording)`` of the file types the venue accepts; empty if unrecorded."""
    formatting = guideline.get("formatting") or {}
    accepted = " or ".join(_FORMAT_NAMES[f] for f in formatting.get("submission_formats") or ())
    wording = (
        formatting.get("submission_formats_note")
        or formatting.get("file_format")
        or (guideline.get("submission_notes") or {}).get("file_format")
    )
    return accepted, str(wording or "") if accepted else ""


def format_warning(guideline: dict, formats) -> str:
    """One line, with the venue's wording, when it does not take one of *formats*; else ""."""
    accepted = (guideline.get("formatting") or {}).get("submission_formats") or formats
    refused = [_FORMAT_NAMES[f] for f in dict.fromkeys(formats) if f not in accepted]
    if not refused:
        return ""
    asked, wording = format_rule(guideline)
    return (
        f"{guideline.get('journal_name')} asks for {asked}, not {' or '.join(refused)}: '{wording}'"
    )


def _indexing_issues(ix) -> list[str]:
    """Schema problems of the optional ``indexing`` block."""
    if not isinstance(ix, dict):
        return ["indexing must be an object"]
    issues = []
    if ix.get("wos_index") is not None and ix["wos_index"] not in WOS_INDEXES:
        issues.append(f"indexing.wos_index must be one of {', '.join(WOS_INDEXES)}")
    if ix.get("kci") is not None and not isinstance(ix["kci"], bool):
        issues.append("indexing.kci must be true or false")
    sjr = ix.get("sjr")
    if sjr is not None:
        if not isinstance(sjr, dict):
            return [*issues, "indexing.sjr must be an object"]
        year = sjr.get("year")
        if not isinstance(year, int) or isinstance(year, bool) or not 1999 <= year <= 2100:
            issues.append("indexing.sjr.year must be a year")
        if sjr.get("best_quartile") not in SJR_QUARTILES:
            issues.append("indexing.sjr.best_quartile must be Q1-Q4")
        cats = sjr.get("categories", {})
        if not isinstance(cats, dict) or not all(q in SJR_QUARTILES for q in cats.values()):
            issues.append("indexing.sjr.categories must map category names to Q1-Q4")
        elif cats and sjr.get("best_quartile") != min(cats.values()):
            issues.append("indexing.sjr.best_quartile must be the best category quartile")
    if ix.get("kci_level") is not None and ix["kci_level"] not in KCI_LEVELS:
        issues.append(f"indexing.kci_level must be one of {', '.join(KCI_LEVELS)}")
    if ix.get("kiise_grade") is not None:
        if ix["kiise_grade"] not in KIISE_GRADES:
            issues.append(f"indexing.kiise_grade must be one of {', '.join(KIISE_GRADES)}")
        if not ix.get("kiise_source"):
            issues.append("indexing.kiise_grade needs indexing.kiise_source")
    for key in ("source", "wos_source", "kci_source", "kiise_source", "checked_on", "note"):
        if key in ix and not isinstance(ix[key], str):
            issues.append(f"indexing.{key} must be a string")
    return issues


def journal_indexing(guideline: dict) -> dict:
    """Indexing summary of a guideline: WoS index, KCI, KIISE grade, SJR year and quartile.

    Missing data stays ``None``; nothing is inferred from the journal name.
    """
    ix = guideline.get("indexing") or {}
    sjr = ix.get("sjr") or {}
    return {
        "wos_index": ix.get("wos_index"),
        "kci": ix.get("kci"),
        "kci_level": ix.get("kci_level"),
        "kiise_grade": ix.get("kiise_grade"),
        "sjr_year": sjr.get("year"),
        "sjr_quartile": sjr.get("best_quartile"),
        "sjr_categories": dict(sjr.get("categories") or {}),
    }
