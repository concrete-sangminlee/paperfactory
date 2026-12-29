"""Rewrite references that fail verification from the registered record of the same paper."""

from __future__ import annotations

from utils.citation_rewrite import in_text_citation, numbered_in_text
from utils.reference_model import parse_reference
from utils.reference_styles import render, style_for_journal
from utils.reference_utils import strip_numbering
from utils.reference_verifier import (
    CrossrefUnavailable,
    _author_matches,
    _compare,
    _compare_title,
    _has_hangul,
    _resolve,
    _retraction,
    _same_venue,
    record_reference,
)

__all__ = ["repair_references"]

_KEPT_FIELDS = ("volume", "issue", "language")


def _same_paper(fields: dict, record: dict) -> bool:
    """Do the title and the first author of a parsed reference agree with *record*?"""
    authors, registered = fields.get("authors_list"), record.get("author_details")
    return bool(
        authors
        and registered
        and _author_matches(authors[0], registered[0]) == "match"
        and _compare_title(fields, "", record)[1] == "match"
        and _has_hangul(fields["title"]) == _has_hangul(record["title"])
        and not _retraction(record)
    )


def _record_of(result: dict, fields: dict, *, fetch, cache) -> dict | None:
    """The record a failing reference describes: its own DOI's, else its suggestion's."""
    own, suggestion = result["record"], result["suggestion"]
    if own and _same_paper(fields, own):
        return own if any(_compare(fields, result["reference"], own)[:2]) else None
    if not suggestion or (fields.get("journal") and not _same_venue(fields, suggestion)):
        return None
    try:
        found, _state = _resolve(suggestion["doi"], online=True, fetch=fetch, cache=cache)
    except CrossrefUnavailable:
        return None
    return found if found and _same_paper(fields, found) else None


def repair_references(results: list[dict], journal: str, *, fetch=None, cache=None) -> list[dict]:
    """The references of ``verify_references(...)["results"]`` that one registered paper explains.

    Each is rendered in the style of *journal* from the record of its own DOI, else of its
    suggestion, only when title and first author agree, so a reference never becomes
    another paper; the rest stays for the author to settle.  What the record leaves out
    (ACI registers neither pages nor authors) is kept from the text.

    Returns ``{"index", "before", "after", "record", "cited_as"}`` dicts: ``record`` is the
    new ``reference_records`` entry and ``cited_as`` the ``(old, new)`` in-text citation of
    an author-date journal when it changes.
    """
    spec = style_for_journal(journal)
    repairs = []
    for result in results:
        before = result["reference"]
        old = parse_reference(before)
        record = _record_of(result, old.to_fields(), fetch=fetch, cache=cache)
        if not record:
            continue
        new = record_reference(record, spec)
        for name in _KEPT_FIELDS:
            setattr(new, name, getattr(new, name) or getattr(old, name))
        if new.year == old.year:
            new.year_suffix = old.year_suffix
        if not (new.pages or new.article_number):
            new.pages, new.article_number = old.pages, old.article_number
        if record.get("authors_from"):
            new.authors, new.et_al = old.authors, old.et_al
        after = render(new, spec, result["index"])
        if strip_numbering(before) == before:
            after = strip_numbering(after)
        if after == before:
            continue
        cited = (in_text_citation(old, spec), in_text_citation(new, spec))
        changed = not numbered_in_text(spec) and cited[0] != cited[1]
        repairs.append(
            {
                "index": result["index"],
                "before": before,
                "after": after,
                "record": new.to_dict(),
                "cited_as": cited if changed else None,
            }
        )
    return repairs
