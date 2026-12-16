"""Rewrite in-text citations when a reference list changes style or order.

:func:`utils.submission_utils.reformat_paper` re-orders the reference list for
the target journal (alphabetical for author-date journals, order of first
citation for numbered ones).  This module keeps the body text consistent:

* numbered -> numbered: ``[3]`` / ``[1, 4-6]`` are renumbered when the order
  changed;
* numbered -> author-date: ``[3]`` becomes ``(Smith et al., 2020)`` in the
  target's in-text format (Harvard ``(Smith, 2020)``, APA ``(Smith & Lee,
  2020)``, ASCE ``(Smith 2020)``);
* author-date -> numbered: ``(Smith, 2020; Kim and Park, 2021a)`` becomes
  ``[3,5]`` and the year of a narrative ``Smith et al. (2020)`` becomes
  ``Smith et al. [3]``;
* author-date -> author-date: citations are rewritten in the target format
  (with the new ``2020a``/``2020b`` suffixes).

Only citations that resolve to exactly one reference are rewritten; the rest
are counted (``unresolved``) so the caller can warn.  Detection reuses the
regexes of :mod:`utils.citation_check`.
"""

from __future__ import annotations

import copy
import re

from utils import citation_check as cc
from utils.reference_model import Reference

__all__ = ["citation_order", "in_text_citation", "rewrite_citations"]


def in_text_citation(ref: Reference, spec, narrative: bool = False) -> str:
    """Author-date in-text form of *ref* for a style: ``Smith et al., 2020``."""
    names = [a.family or a.literal for a in ref.authors] or [ref.number or ref.publisher or "?"]
    renderer = spec.renderer
    conj = "&" if renderer == "apa" and not narrative else "and"
    if len(names) >= 3 or ref.et_al:
        who = f"{names[0]} et al."
    elif len(names) == 2:
        who = f"{names[0]} {conj} {names[1]}"
    else:
        who = names[0]
    year = (ref.year + ref.year_suffix) if ref.year else "n.d."
    if narrative:
        return f"{who} ({year})"
    sep = " " if renderer in ("asce", "aci_parenthetical") else ", "
    return f"{who}{sep}{year}"


def _compress(numbers: list[int]) -> str:
    """[1, 2, 3, 5] -> '1-3,5' (ranges of three or more are compressed)."""
    nums = sorted(dict.fromkeys(numbers))
    parts, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        if j - i >= 2:
            parts.append(f"{nums[i]}–{nums[j]}")
        else:
            parts.extend(str(n) for n in nums[i : j + 1])
        i = j + 1
    return ",".join(parts)


def _numeric_matches(text: str):
    """``(start, end, numbers)`` of numeric citations (same rules as citation_check)."""
    masked = cc._mask_math(text)
    for m in cc._NUM_CITE_RE.finditer(masked):
        before = masked[: m.start()]
        if cc._INTERVAL_BEFORE_RE.search(before[-40:]) or cc._INDEX_BEFORE_RE.search(before[-2:]):
            continue
        if m.group("body") is None:
            numbers = cc._expand_numeric(f"{m.group('a')}-{m.group('b')}")
        else:
            numbers = cc._expand_numeric(m.group("body"))
            line_start = before.rfind("\n") + 1
            if (
                numbers
                and len(numbers) == 1
                and not before[line_start:].strip()
                and cc._REF_LABEL_AFTER_RE.match(masked, m.end())
            ):
                continue
        if numbers:
            yield m.start(), m.end(), numbers


def _author_date_matches(text: str, old_refs: list[str]):
    """``(start, end, kind, [(lead, names, [old indices...]) ...] or None)``.

    *kind* is ``"paren"`` (the whole parenthetical group) or ``"narrative"``
    (only the ``(2020)`` part).  ``None`` means a citation was found that does
    not resolve to exactly one reference.
    """
    masked = cc._mask_math(text)
    for m in cc._PAREN_RE.finditer(masked):
        items = []
        previous = None
        ok = True
        lead = ""
        for k, item_match in enumerate(re.finditer(r"[^;]+", m.group(1))):
            item = item_match.group()
            im = cc._PAREN_ITEM_RE.fullmatch(item)
            if im:
                names = im.group("names")
                if k == 0:
                    lead = item[: im.start("names")].strip()
                if im.group("corp") is not None:
                    surname = re.split(r"[\s/]+", names.strip())[0]
                    authors, et_al = [surname], False
                else:
                    authors, et_al = cc._split_names(names)
                    if not authors:
                        ok = False
                        break
                    surname = authors[0]
                previous = (surname, names, authors, et_al)
                years = im.group("years")
            else:
                ym = cc._YEARS_ONLY_RE.fullmatch(item)
                if not (ym and previous):
                    ok = False
                    break
                years = ym.group("years")
            surname, names, authors, et_al = previous
            for year in cc._split_years(years):
                cit = cc._citation(surname, year, item, names, authors, et_al)
                items.append(cc.match_author_date(cit, old_refs))
        if not ok or not items:
            continue
        resolved = all(len(x) == 1 for x in items)
        yield m.start(), m.end(), "paren", lead, ([x[0] - 1 for x in items] if resolved else None)

    for m in cc._NARRATIVE_PAREN_RE.finditer(masked):
        line_start = masked.rfind("\n", 0, m.start()) + 1
        window = max(line_start, m.start() - 200)
        before = masked[window : m.start()]
        group = cc._narrative_group(before)
        if group is None:
            continue
        start, names, authors, et_al = group
        if cc._THE_BEFORE_RE.search(before[:start]) or cc._NOT_CITATION_AFTER_RE.match(
            masked, m.end()
        ):
            continue
        matches = [
            cc.match_author_date(cc._citation(authors[0], y, "", names, authors, et_al), old_refs)
            for y in cc._split_years(m.group("years"))
        ]
        resolved = bool(matches) and all(len(x) == 1 for x in matches)
        yield (
            m.start(),
            m.end(),
            "narrative",
            "",
            ([x[0] - 1 for x in matches] if resolved else None),
        )


def citation_order(paper_content: dict, old_refs: list[str], source_family: str) -> list[int]:
    """Old reference indices in order of first citation in the body (uncited last)."""
    text = cc.body_text(paper_content)
    seen: list[int] = []
    if source_family == "numbered":
        for _s, _e, numbers in _numeric_matches(text):
            for n in numbers:
                if 1 <= n <= len(old_refs) and n - 1 not in seen:
                    seen.append(n - 1)
    else:
        hits = sorted(_author_date_matches(text, old_refs), key=lambda h: h[0])
        for _s, _e, _kind, _lead, indices in hits:
            for i in indices or []:
                if i not in seen:
                    seen.append(i)
    return seen + [i for i in range(len(old_refs)) if i not in seen]


def _rewrite_text(text, old_refs, source_family, new_pos, new_refs, spec, stats):
    """Rewrite the citations of one string; *new_pos* maps old index -> new index."""
    if not isinstance(text, str) or not text:
        return text
    edits = []
    if source_family == "numbered":
        for start, end, numbers in _numeric_matches(text):
            if any(not 1 <= n <= len(old_refs) for n in numbers):
                stats["unresolved"] += 1
                continue
            targets = [new_pos[n - 1] for n in numbers]
            if spec.numbered:
                if targets == [n - 1 for n in numbers]:
                    continue
                edits.append((start, end, f"[{_compress([t + 1 for t in targets])}]"))
            else:
                unique = list(dict.fromkeys(targets))
                ref = new_refs[unique[0]]
                group = cc._narrative_group(text[max(0, start - 200) : start])
                if (
                    len(unique) == 1
                    and group
                    and ref.authors
                    and group[2][0].casefold() == (ref.authors[0].family or "").casefold()
                ):
                    edits.append((start, end, f"({(ref.year + ref.year_suffix) or 'n.d.'})"))
                    continue
                cites = [in_text_citation(new_refs[t], spec) for t in unique]
                edits.append((start, end, "(" + "; ".join(cites) + ")"))
    else:
        for start, end, kind, lead, indices in _author_date_matches(text, old_refs):
            if indices is None:
                stats["unresolved"] += 1
                continue
            targets = [new_pos[i] for i in indices]
            if spec.numbered:
                body = f"[{_compress([t + 1 for t in targets])}]"
                if kind == "paren" and lead:
                    body = f"({lead} {body})"
            elif kind == "narrative":
                years = ", ".join(
                    (new_refs[t].year + new_refs[t].year_suffix) or "n.d." for t in targets
                )
                body = f"({years})"
            else:
                cites = [in_text_citation(new_refs[t], spec) for t in dict.fromkeys(targets)]
                body = "(" + (f"{lead} " if lead else "") + "; ".join(cites) + ")"
            if text[start:end] != body:
                edits.append((start, end, body))
    edits.sort()
    kept, last_end = [], -1
    for start, end, repl in edits:
        if start >= last_end:
            kept.append((start, end, repl))
            last_end = end
    for start, end, repl in reversed(kept):
        text = text[:start] + repl + text[end:]
    stats["rewritten"] += len(kept)
    return text


def rewrite_citations(
    paper_content: dict,
    old_refs: list[str],
    source_family: str,
    new_order: list[int],
    new_refs: list[Reference],
    spec,
) -> tuple[dict, dict]:
    """Return ``(new_content, stats)`` with in-text citations rewritten.

    *new_order[k]* is the old index of new reference ``k``; *new_refs* are the
    new (parsed, suffixed) references in that order; *spec* the target
    :class:`~utils.reference_styles.StyleSpec`.  ``stats`` counts
    ``rewritten`` and ``unresolved`` citations.
    """
    content = copy.deepcopy(paper_content)
    new_pos = {old: new for new, old in enumerate(new_order)}
    stats = {"rewritten": 0, "unresolved": 0}

    def fix(value):
        if isinstance(value, str):
            return _rewrite_text(value, old_refs, source_family, new_pos, new_refs, spec, stats)
        if isinstance(value, list):
            return [fix(v) for v in value]
        if isinstance(value, dict):
            return {k: fix(v) for k, v in value.items()}
        return value

    def walk(section):
        if not isinstance(section, dict):
            return
        if "content" in section:
            section["content"] = fix(section["content"])
        for sub in section.get("subsections") or []:
            walk(sub)

    for section in content.get("sections") or []:
        walk(section)
    if isinstance(content.get("figure_captions"), list):
        content["figure_captions"] = fix(content["figure_captions"])
    for table in content.get("tables") or []:
        if isinstance(table, dict):
            for key in ("caption", "rows", "headers"):
                if key in table:
                    table[key] = fix(table[key])
    if isinstance(content.get("data_availability"), str):
        content["data_availability"] = fix(content["data_availability"])
    return content, stats
