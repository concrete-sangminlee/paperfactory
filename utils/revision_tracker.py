"""Track paper revisions and generate response-to-reviewers documents."""

import difflib
import json
import os
import re
import textwrap
from datetime import datetime


def create_revision(
    original_content: dict,
    reviewer_comments: list,
    output_dir: str = None,
) -> dict:
    """Create a revision tracking record.

    Parameters
    ----------
    original_content : dict
        The original paper_content dict.
    reviewer_comments : list[dict]
        List of reviewer comments, each with keys:
        - reviewer (str): e.g. "Reviewer 1"
        - comment (str): the reviewer's comment
        - section (str, optional): which section the comment refers to
        - type (str): "major" (or "Major revision" etc.); anything else is minor

    Returns
    -------
    dict
        Revision record with tracking info.
    """
    revision = {
        "created_at": datetime.now().isoformat(),
        "original_title": original_content.get("title", ""),
        "status": "in_progress",
        "comments": [],
        "summary": {
            "total": len(reviewer_comments),
            "major": 0,
            "minor": 0,
            "addressed": 0,
        },
    }

    for i, comment in enumerate(reviewer_comments, 1):
        is_major = _normalize_type(comment.get("type")).startswith("major")
        entry = {
            "id": i,
            "reviewer": str(comment.get("reviewer") or "Reviewer").strip() or "Reviewer",
            "comment": str(comment.get("comment") or ""),
            "section": str(comment.get("section") or "General").strip() or "General",
            "type": "major" if is_major else "minor",
            "status": "pending",
            "response": "",
            "changes_made": "",
        }
        revision["comments"].append(entry)
        if entry["type"] == "major":
            revision["summary"]["major"] += 1
        else:
            revision["summary"]["minor"] += 1

    if output_dir:
        n = next_round(output_dir)
        revision["round"] = n
        revision["record_path"] = os.path.join(output_dir, f"revision_r{n}.json")
        save_revision(revision, revision["record_path"])
        save_revision(revision, os.path.join(output_dir, RECORD_NAME))

    return revision


RECORD_NAME = "revision_record.json"


def next_round(output_dir: str) -> int:
    """The next free round number in ``output_dir`` (1 when there is none)."""
    n = 1
    while os.path.exists(os.path.join(output_dir, f"revision_r{n}.json")):
        n += 1
    return n


def save_revision(revision: dict, path: str) -> str:
    """Write a revision record atomically (temp file + rename); return the path."""
    from utils.paper_io import write_json_file

    return write_json_file(path, revision)


def load_revision(path: str) -> dict:
    """Read a revision record written by :func:`save_revision` / ``create_revision``.

    Raises ``ValueError`` if the file is not a revision record.
    """
    with open(path, encoding="utf-8-sig") as f:
        record = json.load(f)
    if not isinstance(record, dict) or not isinstance(record.get("comments"), list):
        raise ValueError(f"{path} is not a revision record")
    _refresh_summary(record)
    return record


def _refresh_summary(revision: dict) -> None:
    comments = revision.get("comments") or []
    summary = revision.setdefault("summary", {})
    summary["total"] = len(comments)
    summary["major"] = sum(1 for c in comments if c.get("type") == "major")
    summary["minor"] = len(comments) - summary["major"]
    summary["addressed"] = sum(1 for c in comments if c.get("status") == "addressed")
    revision["status"] = (
        "complete" if comments and summary["addressed"] == summary["total"] else "in_progress"
    )


def address_comment(
    revision: dict,
    comment_id: int,
    response: str,
    changes_made: str,
    save_to: str = None,
) -> dict:
    """Mark a reviewer comment as addressed.

    With ``save_to`` (or when the record was created with ``output_dir`` and so
    carries ``record_path``), the updated record is written to disk atomically
    right away, so a response is never lost.

    Parameters
    ----------
    revision : dict
        The revision record.
    comment_id : int
        ID of the comment to address.
    response : str
        Response to the reviewer (required).
    changes_made : str
        Description of changes made; blank when the manuscript was not changed.

    Returns
    -------
    dict
        Updated revision record.

    Raises
    ------
    KeyError
        If no comment has ``comment_id`` (an int, or a string of digits).
    ValueError
        If ``response`` is blank.
    """
    if not str(response or "").strip():
        raise ValueError(f"The response to comment {comment_id} is empty")
    if isinstance(comment_id, str) and comment_id.strip().isdigit():
        comment_id = int(comment_id)
    for comment in revision["comments"]:
        if comment["id"] == comment_id:
            comment["status"] = "addressed"
            comment["response"] = response
            comment["changes_made"] = changes_made
            break
    else:
        available = ", ".join(str(c["id"]) for c in revision["comments"]) or "(none)"
        raise KeyError(f"No reviewer comment with id {comment_id!r}. Available: {available}")

    _refresh_summary(revision)
    path = save_to or revision.get("record_path")
    if path:
        save_revision(revision, path)
        folder = os.path.dirname(path)
        latest = os.path.join(folder, RECORD_NAME)
        newest = revision.get("round") == next_round(folder) - 1
        if not save_to and newest and os.path.exists(latest):
            save_revision(revision, latest)

    return revision


def _normalize_type(value) -> str:
    return str(value or "minor").strip().lower()


def _indent(text: str) -> str:
    """Indent every line of a (possibly multi-line) response by two spaces."""
    return textwrap.indent(str(text or ""), "  ", lambda line: True)


def generate_response_letter(revision: dict, strict: bool = False) -> str:
    """Generate a response-to-reviewers letter as formatted text.

    The letter only claims that all comments were addressed when they were;
    otherwise it says how many are still pending (and marks them [PENDING]).
    With ``strict=True`` a record with pending comments raises ``ValueError``.

    Returns
    -------
    str
        Formatted response letter text.
    """
    pending = [c for c in revision["comments"] if c.get("status") != "addressed"]
    if strict and pending:
        ids = ", ".join(f"#{c.get('id')}" for c in pending)
        raise ValueError(f"{len(pending)} comment(s) not addressed yet: {ids}")
    lines = []
    lines.append("RESPONSE TO REVIEWERS")
    lines.append("=" * 60)
    lines.append(f"\nManuscript: {revision.get('original_title', '')}")
    lines.append(f"Date: {datetime.now().strftime('%Y-%m-%d')}")
    total = len(revision["comments"])
    addressed = total - len(pending)
    lines.append(f"Status: {addressed}/{total} comments addressed")
    lines.append("")

    lines.append("Dear Editor and Reviewers,")
    lines.append("")
    if pending:
        ids = ", ".join(f"#{c.get('id')}" for c in pending)
        lines.append(
            "We thank the reviewers for their constructive comments and suggestions. "
            f"This is a DRAFT: {addressed} of {total} comments have been addressed so far; "
            f"comment(s) {ids} are still being addressed and are marked [PENDING] below."
        )
    else:
        lines.append(
            "We thank the reviewers for their constructive comments and suggestions. "
            "We have carefully revised the manuscript to address all the comments. "
            "Below we provide point-by-point responses."
        )
    lines.append("")

    reviewers = {}
    for comment in revision["comments"]:
        r = comment["reviewer"]
        if r not in reviewers:
            reviewers[r] = []
        reviewers[r].append(comment)

    for reviewer, comments in reviewers.items():
        lines.append("-" * 60)
        lines.append(f"\n{reviewer}")
        lines.append("-" * 60)

        for comment in comments:
            lines.append(
                f"\nComment {comment['id']} [{_normalize_type(comment.get('type')).upper()}] "
                f"(Section: {comment.get('section') or 'General'}):"
            )
            lines.append(_indent(f'"{comment["comment"]}"'))
            lines.append("")

            if comment["status"] == "addressed":
                lines.append("  Response:")
                lines.append(_indent(comment["response"]))
                lines.append("\n  Changes made:")
                changes = str(comment["changes_made"] or "").strip()
                lines.append(_indent(changes or "No change to the manuscript."))
            else:
                lines.append("  [PENDING - Not yet addressed]")
            lines.append("")

    lines.append("=" * 60)
    if pending:
        lines.append(
            f"DRAFT - {len(pending)} comment(s) still pending; complete them before submission."
        )
    else:
        lines.append(
            "We believe the revised manuscript addresses all the reviewers' concerns "
            "and is now suitable for publication."
        )
    lines.append("")
    lines.append("Sincerely,")
    lines.append("The Authors")

    return "\n".join(lines)


def track_changes(original_text, revised_text) -> dict:
    """Compare original and revised text to identify changes.

    The comparison is a word-level diff (case-insensitive), so repeated,
    duplicated or re-ordered words are counted correctly.

    Parameters
    ----------
    original_text, revised_text : str or dict
        Plain text, or two ``paper_content`` dicts; with dicts, the sections
        whose text changed are reported in ``sections_changed``.

    Returns
    -------
    dict with keys:
        - added_words (int): words inserted in the revision
        - removed_words (int): words deleted from the original
        - net_change (int): revised word count minus original word count
        - sections_changed (list): headings of changed sections (dict inputs only)
        - similarity (float): 0-1 word-sequence similarity ratio

    With dicts, the word counts cover every field (title, abstract, keywords,
    highlights, tables, references, figure captions and files, declarations ...),
    not only the body, and these keys are added:
        - fields_changed (list): changed non-body fields ("abstract", "tables", ...)
        - tables_changed (list): ``{"table", "change", "cells_changed", "caption_changed"}``
        - references_added / references_removed (list): reference entries
    """
    sections_changed = []
    details = None
    if isinstance(original_text, dict) or isinstance(revised_text, dict):
        old_paper = original_text if isinstance(original_text, dict) else {}
        new_paper = revised_text if isinstance(revised_text, dict) else {}
        orig_sections = _section_texts(old_paper)
        rev_sections = _section_texts(new_paper)
        for heading in list(orig_sections) + [h for h in rev_sections if h not in orig_sections]:
            if orig_sections.get(heading, "").split() != rev_sections.get(heading, "").split():
                sections_changed.append(heading)
        details = _field_changes(old_paper, new_paper)
        original_text = "\n".join([*orig_sections.values(), *_field_texts(old_paper).values()])
        revised_text = "\n".join([*rev_sections.values(), *_field_texts(new_paper).values()])

    orig_words = str(original_text or "").lower().split()
    rev_words = str(revised_text or "").lower().split()

    matcher = difflib.SequenceMatcher(None, orig_words, rev_words, autojunk=False)
    added = removed = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in ("replace", "delete"):
            removed += i2 - i1
        if tag in ("replace", "insert"):
            added += j2 - j1

    result = {
        "added_words": added,
        "removed_words": removed,
        "net_change": len(rev_words) - len(orig_words),
        "sections_changed": sections_changed,
        "similarity": round(matcher.ratio(), 4) if (orig_words or rev_words) else 1.0,
    }
    if details is not None:
        result.update(details)
    return result


_TEXT_FIELDS = (
    ("title", ("title", "title_en", "title_ko")),
    ("authors", ("authors", "affiliations", "authors_en")),
    ("abstract", ("abstract", "abstract_en", "abstract_ko")),
    ("keywords", ("keywords", "keywords_en", "keywords_ko")),
    ("english", ("english",)),
    ("highlights", ("highlights",)),
    ("practical_applications", ("practical_applications",)),
    ("research_significance", ("research_significance",)),
    ("novelty_statement", ("novelty_statement",)),
    ("notation", ("notation", "nomenclature")),
    ("figure_captions", ("figure_captions",)),
    ("figures", ("figures",)),
    ("graphical_abstract", ("graphical_abstract",)),
    ("acknowledgments", ("acknowledgments", "acknowledgements")),
    ("data_availability", ("data_availability",)),
    ("conflict_of_interest", ("conflict_of_interest", "competing_interests")),
    ("ai_declaration", ("ai_declaration",)),
    ("credit_statement", ("credit_statement", "author_contributions")),
    ("funding", ("funding",)),
    ("appendices", ("appendices", "appendix")),
)


def _flatten(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return "\n".join(_flatten(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return "\n".join(_flatten(v) for v in value)
    return str(value)


def _field_texts(paper: dict) -> dict:
    """Text of every non-body field, tables and references (for the word diff)."""
    texts = {}
    for label, keys in _TEXT_FIELDS:
        texts[label] = "\n".join(_flatten(paper.get(k)) for k in keys)
    texts["tables"] = "\n".join(_flatten(t) for t in _list(paper.get("tables")))
    texts["references"] = "\n".join(_flatten(r) for r in _list(paper.get("references")))
    return texts


def _list(value) -> list:
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _table_cells(table) -> list:
    if not isinstance(table, dict):
        return [[_flatten(table)]]
    rows = [list(table.get("headers") or [])] + [list(r or []) for r in table.get("rows") or []]
    return [[_flatten(c) for c in row] for row in rows]


def _field_changes(old: dict, new: dict) -> dict:
    """Which non-body fields, table cells and references differ."""
    old_texts, new_texts = _field_texts(old), _field_texts(new)
    fields_changed = [
        label
        for label, _keys in _TEXT_FIELDS
        if old_texts[label].split() != new_texts[label].split()
    ]

    old_tables, new_tables = _list(old.get("tables")), _list(new.get("tables"))
    tables_changed = []
    for i in range(max(len(old_tables), len(new_tables))):
        a = old_tables[i] if i < len(old_tables) else None
        b = new_tables[i] if i < len(new_tables) else None
        if a is None or b is None:
            tables_changed.append({"table": i + 1, "change": "added" if a is None else "removed"})
            continue
        caption_changed = _flatten(a.get("caption") if isinstance(a, dict) else "") != _flatten(
            b.get("caption") if isinstance(b, dict) else ""
        )
        cells_a, cells_b = _table_cells(a), _table_cells(b)
        n_cells = 0
        for r in range(max(len(cells_a), len(cells_b))):
            ra = cells_a[r] if r < len(cells_a) else []
            rb = cells_b[r] if r < len(cells_b) else []
            for c in range(max(len(ra), len(rb))):
                va = ra[c] if c < len(ra) else None
                vb = rb[c] if c < len(rb) else None
                if va != vb:
                    n_cells += 1
        if n_cells or caption_changed:
            tables_changed.append(
                {
                    "table": i + 1,
                    "change": "modified",
                    "cells_changed": n_cells,
                    "caption_changed": caption_changed,
                }
            )
    if tables_changed:
        fields_changed.append("tables")

    old_refs = [_flatten(r).strip() for r in _list(old.get("references"))]
    new_refs = [_flatten(r).strip() for r in _list(new.get("references"))]
    old_keys = {_ref_key(r): r for r in old_refs}
    new_keys = {_ref_key(r): r for r in new_refs}
    refs_added = [r for k, r in new_keys.items() if k not in old_keys]
    refs_removed = [r for k, r in old_keys.items() if k not in new_keys]
    if refs_added or refs_removed or old_refs != new_refs:
        fields_changed.append("references")

    return {
        "fields_changed": fields_changed,
        "tables_changed": tables_changed,
        "references_added": refs_added,
        "references_removed": refs_removed,
    }


def _ref_key(reference: str) -> str:
    """Reference identity ignoring its list number ("[3] Kim ..." == "[4] Kim ...")."""
    text = re.sub(r"^\s*(?:\[\d+\]|\d+\.)\s*", "", reference)
    return re.sub(r"\W+", " ", text).strip().lower()


def _section_texts(paper_content: dict) -> dict:
    """Map each section heading to its full text (including headings and subsections)."""
    texts = {}
    for i, sec in enumerate(paper_content.get("sections") or [], 1):
        if not isinstance(sec, dict):
            continue
        heading = str(sec.get("heading") or f"Section {i}")
        parts = [_flatten(sec.get("heading")), _flatten(sec.get("content"))]
        stack = list(sec.get("subsections") or [])
        while stack:
            sub = stack.pop(0)
            if isinstance(sub, dict):
                parts += [_flatten(sub.get("heading")), _flatten(sub.get("content"))]
                stack[:0] = list(sub.get("subsections") or [])
        key, n = heading, 2
        while key in texts:
            key, n = f"{heading} ({n})", n + 1
        texts[key] = "\n".join(parts)
    return texts
