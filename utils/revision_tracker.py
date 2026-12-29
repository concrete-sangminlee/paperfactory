"""Track paper revisions and generate response-to-reviewers documents."""

import difflib
import json
import os
import re
import shutil
import textwrap
from collections import Counter
from datetime import datetime
from pathlib import Path

from utils.manuscript_model import strip_caption_label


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


def store_submitted(record_path, paper_content: dict, figures=None) -> str:
    """Keep the submitted paper and its figure files next to a revision record.

    Later versions are compared with this copy, so figures drawn again under the
    same name are noticed.  Returns the path of the stored paper JSON.
    """
    from utils.figure_utils import raster_twin
    from utils.paper_io import write_json_file

    path = submitted_path(record_path)
    stored = []
    for n, figure in enumerate(map(str, figures or []), 1):
        if os.path.isfile(figure):
            folder = path.parent / "figures" / str(n)
            folder.mkdir(parents=True, exist_ok=True)
            for source in {figure, raster_twin(figure)}:
                shutil.copy2(source, folder)
            figure = f"figures/{n}/{os.path.basename(figure)}"
        stored.append(figure)
    return write_json_file(path, {**paper_content, "figures": stored} if stored else paper_content)


def submitted_path(record_path) -> Path:
    """Where :func:`store_submitted` keeps the paper of the record at *record_path*."""
    record = Path(record_path)
    return record.with_name(f"{record.stem}_submitted") / "paper.json"


def by_reviewer(revision: dict) -> list[tuple[str, int, dict]]:
    """``(reviewer, number within that reviewer's comments, comment)``, reviewer by reviewer."""
    groups: dict[str, list] = {}
    for comment in revision["comments"]:
        groups.setdefault(comment["reviewer"], []).append(comment)
    return [(name, n, c) for name, group in groups.items() for n, c in enumerate(group, 1)]


def _letter(revision: dict, quotes: dict | None, pdf_name: str) -> list[tuple[str, str]]:
    """The response letter as ``(kind, text)`` parts, shared by the text and Word forms.

    Kinds: ``title``, ``text``, ``reviewer``, ``comment`` (heading), ``quoted`` (the
    comment), ``label``, ``answer``, ``change`` (``"place\\ttext"``) and ``end``.
    """
    pending = [c for c in revision["comments"] if c.get("status") != "addressed"]
    total = len(revision["comments"])
    thanks = "We thank the reviewers for their constructive comments and suggestions. "
    if pending:
        ids = ", ".join(f"#{c.get('id')}" for c in pending)
        thanks += (
            f"This is a DRAFT: {total - len(pending)} of {total} comments have been addressed so "
            f"far; comment(s) {ids} are still being addressed and are marked [PENDING] below."
        )
    else:
        thanks += (
            "We have carefully revised the manuscript to address all the comments. "
            "Below we provide point-by-point responses."
        )
    located = " ".join(where for found in (quotes or {}).values() for where, _text in found)
    if pdf_name and "(page" in located:
        numbers = "Page and line numbers refer" if ", line" in located else "Page numbers refer"
        thanks += f" {numbers} to the file {pdf_name} of the revised manuscript."
    parts = [
        ("title", "RESPONSE TO REVIEWERS"),
        ("text", f"Manuscript: {revision.get('original_title', '')}"),
        ("text", f"Date: {datetime.now():%Y-%m-%d}"),
        ("text", "Dear Editor and Reviewers,"),
        ("text", thanks),
    ]
    for reviewer, number, comment in by_reviewer(revision):
        if number == 1:
            parts.append(("reviewer", reviewer))
        section = comment.get("section") or "General"
        place = "" if section == "General" else f" (Section: {section})"
        parts += [("comment", f"Comment {number}{place}"), ("quoted", comment["comment"])]
        if comment.get("status") != "addressed":
            parts.append(("answer", f"[PENDING - #{comment['id']} is not yet addressed]"))
            continue
        changes = str(comment["changes_made"] or "").strip()
        parts += [
            ("label", "Response"),
            ("answer", str(comment["response"])),
            ("label", "Changes made"),
            ("answer", changes or "No change to the manuscript."),
        ]
        for where, text in (quotes or {}).get(comment["id"], ()):
            parts.append(("change", f"{where}\t{text}"))
    if pending:
        closing = (
            f"DRAFT - {len(pending)} comment(s) still pending; complete them before submission."
        )
    else:
        closing = (
            "We believe the revised manuscript addresses all the reviewers' concerns "
            "and is now suitable for publication."
        )
    return [*parts, ("end", closing), ("text", "Sincerely,\nThe Authors")]


def generate_response_letter(
    revision: dict, strict: bool = False, quotes: dict = None, pdf_name: str = ""
) -> str:
    """Generate a response-to-reviewers letter as formatted text.

    Comments are numbered within each reviewer.  The letter only claims that all
    comments were addressed when they were; otherwise it says how many are still
    pending (and marks them [PENDING]).  With ``strict=True`` a record with pending
    comments raises ``ValueError``.  *quotes*
    (:func:`utils.revision_changes.letter_quotes`) adds the changed text under each
    response; *pdf_name* is the file its page and line numbers refer to.
    """
    from utils.body_text import plain_text

    pending = [f"#{c.get('id')}" for c in revision["comments"] if c.get("status") != "addressed"]
    if strict and pending:
        raise ValueError(f"{len(pending)} comment(s) not addressed yet: {', '.join(pending)}")
    rule = "-" * 60
    layouts = {
        "title": lambda text: f"{text}\n{'=' * 60}\n",
        "text": lambda text: f"{text}\n",
        "reviewer": lambda text: f"{rule}\n\n{text}\n{rule}\n",
        "comment": lambda text: f"{text}:",
        "quoted": lambda text: _indent(f'"{text}"') + "\n",
        "label": lambda text: f"  {text}:",
        "answer": lambda text: _indent(text) + "\n",
        "change": lambda text: _indent("- " + plain_text(text.replace("\t", ": ", 1))) + "\n",
        "end": lambda text: f"{'=' * 60}\n{text}\n",
    }
    parts = _letter(revision, quotes, pdf_name)
    return "\n".join(layouts[kind](text) for kind, text in parts).rstrip()


def write_response_letter(
    revision: dict, path: str, quotes: dict = None, pdf_name: str = ""
) -> str:
    """Write :func:`generate_response_letter` as a Word file, with real equations and italics."""
    from docx import Document
    from docx.shared import Inches, RGBColor

    from utils.body_text import parse_inline
    from utils.word_generator import _add_inlines, _clean_text, _heading_rules, _setup_styles

    formatting = {"font": "Times New Roman", "font_size": 11, "line_spacing": "single"}
    doc = Document()
    _setup_styles(doc, formatting, _heading_rules({}))
    styles = {"title": "Title", "reviewer": "Heading 1", "comment": "Heading 2"}
    label = ""
    for kind, raw in _letter(revision, quotes, pdf_name):
        text = _clean_text(raw)
        if kind == "label":
            label = f"{text}. "
            continue
        if kind in styles:
            doc.add_paragraph(text.capitalize() if kind == "title" else text, style=styles[kind])
            continue
        if kind == "change":
            label, text = text.split("\t", 1)
            label += ": "
        for line in text.split("\n"):
            paragraph = doc.add_paragraph()
            if label:
                paragraph.add_run(label).bold = True
                label = ""
            _add_inlines(paragraph, parse_inline(line), formatting, italic=kind == "quoted" or None)
            if kind == "change":
                paragraph.paragraph_format.left_indent = Inches(0.3)
                for run in paragraph.runs[1:]:
                    run.font.color.rgb = RGBColor(0x00, 0x3C, 0xB4)
    doc.core_properties.author = ""
    doc.core_properties.title = "Response to reviewers"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    doc.save(path)
    return path


def _indent(text: str) -> str:
    """Indent every line of a (possibly multi-line) response by two spaces."""
    return textwrap.indent(str(text or ""), "  ", lambda line: True)


def align(old: list, new: list, similarity, minimum: float = 0.5) -> list[tuple]:
    """In-order pairs ``(old index | None, new index | None)`` of two lists.

    Equal (hashable) items are paired first; between them the pairs with the highest
    total ``similarity(old item, new item)`` are taken, each at least *minimum*.
    """
    pairs = []
    matcher = difflib.SequenceMatcher(None, old, new, False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            pairs += zip(range(i1, i2), range(j1, j2), strict=True)
            continue
        rows, columns = range(i1, i2), range(j1, j2)
        same = {(i, j): similarity(old[i], new[j]) for i in rows for j in columns}
        best: Counter = Counter()
        for i in reversed(rows):
            for j in reversed(columns):
                paired = same[i, j] + best[i + 1, j + 1] if same[i, j] >= minimum else 0
                best[i, j] = max(best[i + 1, j], best[i, j + 1], paired)
        i, j = i1, j1
        while i < i2 or j < j2:
            both = i < i2 and j < j2
            if both and same[i, j] >= minimum and best[i, j] == same[i, j] + best[i + 1, j + 1]:
                pairs.append((i, j))
                i, j = i + 1, j + 1
            elif i < i2 and (j == j2 or best[i + 1, j] >= best[i, j + 1]):
                pairs.append((i, None))
                i += 1
            else:
                pairs.append((None, j))
                j += 1
    return pairs


def overlap(a: Counter, b: Counter) -> float:
    """Shared part (0-1) of two multisets."""
    total = sum(a.values()) + sum(b.values())
    return 2 * sum((a & b).values()) / total if total else 0.0


def pair_floats(old: list[tuple], new: list[tuple]) -> dict[int, int]:
    """``{new index: old index}`` of the same tables or figures in two versions.

    Items are ``(caption without its label, content)`` with the content as a
    ``Counter`` (table cells, the figure file).  An equal caption decides first, then
    the content and then the words of the caption, in any order of the list.
    """
    scores = []
    for j, (caption, content) in enumerate(new):
        for i, (old_caption, old_content) in enumerate(old):
            score = overlap(old_content, content)
            if caption and caption == old_caption:
                score = 2.0
            elif score < 0.5:
                score = overlap(*(Counter(c.lower().split()) for c in (old_caption, caption))) / 2
            if score > 0.25:
                scores.append((-score, abs(i - j), j, i))
    pairs: dict[int, int] = {}
    for _score, _distance, j, i in sorted(scores):
        if j not in pairs and i not in pairs.values():
            pairs[j] = i
    return pairs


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
        - tables_changed (list): ``{"table", "change"}`` with "added", "removed", "moved" or
          "modified" (then also ``cells_changed`` and ``caption_changed``); ``was`` is the
          earlier number of a table that has another one now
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
    """Header and rows as text, filled up to one width as the exporters print them."""
    if not isinstance(table, dict):
        return [[_flatten(table)]]
    rows = [list(table.get("headers") or [])] + [list(r or []) for r in table.get("rows") or []]
    width = max(1, *map(len, rows))
    return [[_flatten(c) for c in row] + [""] * (width - len(row)) for row in rows]


def _caption(table) -> str:
    return strip_caption_label(
        _flatten(table.get("caption") if isinstance(table, dict) else ""), "table"
    )


def pair_tables(old: list, new: list) -> dict[int, int]:
    """:func:`pair_floats` for the table dicts of two versions."""
    return pair_floats(
        *(
            [(_caption(t), Counter(c for row in _table_cells(t) for c in row if c)) for t in tables]
            for tables in (old, new)
        )
    )


def table_changes(old, new) -> list[dict]:
    """Differences of two versions of a table: ``{"where", "before", "after", "cells"}``.

    Rows are paired by their first cell and columns by their header, so an added row
    or column is one change and does not shift the others.
    """
    (old_head, *old_rows), (head, *rows) = (
        [tuple(row) for row in _table_cells(table)] for table in (old, new)
    )
    if len(old_head) == len(head):
        columns = [(c, c) for c in range(len(head))]
    else:
        columns = align(old_head, head, lambda a, b: 0.0)
    changes = []

    def add(where: str, before: str, after: str, cells: int = 1) -> None:
        if before != after:
            changes.append({"where": where, "before": before, "after": after, "cells": cells})

    for i, j in columns:
        name = head[j] if j is not None else old_head[i]
        if i is None or j is None:
            before, after = ("", name) if i is None else (name, "")
            add(f"column “{name}”", before, after, len(rows) + 1)
        else:
            add("header", old_head[i], name)

    def similarity(a: tuple, b: tuple) -> float:
        return 1.0 if a[:1] == b[:1] else overlap(Counter(a), Counter(b))

    for i, j in align(old_rows, rows, similarity, 0.0):
        if i is None or j is None:
            row = rows[j] if i is None else old_rows[i]
            before, after = ("", " | ".join(row)) if i is None else (" | ".join(row), "")
            add(f"row “{row[0]}”", before, after, len(row))
            continue
        for a, b in columns:
            if a is not None and b is not None:
                name = f"“{head[b]}”" if head[b] else b + 1
                add(f"row “{rows[j][0]}”, column {name}", old_rows[i][a], rows[j][b])
    notes = (_flatten(t.get("notes") if isinstance(t, dict) else "") for t in (old, new))
    add("notes", *notes, cells=0)
    return changes


def _tables_changed(old: list, new: list) -> list[dict]:
    """Tables that were added, removed, moved or modified, by their number in *new*."""
    pairs = pair_tables(old, new)
    order = [pairs[j] for j in sorted(pairs)]
    blocks = difflib.SequenceMatcher(None, sorted(order), order, False).get_matching_blocks()
    in_place = {order[k] for b in blocks for k in range(b.b, b.b + b.size)}
    changed = []
    for j, table in enumerate(new):
        if j not in pairs:
            changed.append({"table": j + 1, "change": "added"})
            continue
        i = pairs[j]
        differences = table_changes(old[i], table)
        cells = sum(c["cells"] for c in differences)
        renamed = _caption(old[i]) != _caption(table)
        entry: dict = {"table": j + 1, "change": "moved"}
        if differences or renamed:
            entry |= {"change": "modified", "cells_changed": cells, "caption_changed": renamed}
        elif i in in_place:
            continue
        if i != j:
            entry["was"] = i + 1
        changed.append(entry)
    removed = (i for i in range(len(old)) if i not in pairs.values())
    return changed + [{"table": i + 1, "change": "removed"} for i in removed]


def _field_changes(old: dict, new: dict) -> dict:
    """Which non-body fields, table cells and references differ."""
    old_texts, new_texts = _field_texts(old), _field_texts(new)
    fields_changed = [
        label
        for label, _keys in _TEXT_FIELDS
        if old_texts[label].split() != new_texts[label].split()
    ]

    tables_changed = _tables_changed(_list(old.get("tables")), _list(new.get("tables")))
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
