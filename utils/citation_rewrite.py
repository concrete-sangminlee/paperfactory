"""Rewrite in-text citations when a reference list changes style or order.

:func:`convert_manuscript` converts the reference list of a manuscript to a
target style and keeps the text consistent with it;
:func:`utils.submission_utils.reformat_paper` and ``paperfactory convert-refs``
both use it:

* numbered -> numbered: ``[3]`` / ``[1, 4-6]`` are renumbered when the order
  changed;
* numbered -> author-date: ``[3]`` becomes ``(Smith et al., 2020)`` in the
  target's in-text format (Harvard ``(Smith, 2020)``, APA ``(Smith & Lee,
  2020)``, ASCE ``(Smith 2020)``, SIGGRAPH ``[Smith 2020]``);
* author-date -> numbered: ``(Smith, 2020; Kim and Park, 2021a)`` becomes
  ``[3,5]`` and the year of a narrative ``Smith et al. (2020)`` becomes
  ``Smith et al. [3]``;
* author-date -> author-date: citations are rewritten in the target format
  (with the new ``2020a``/``2020b`` suffixes).

The in-text form follows the printed list label, not the list order: an
alphabetical list numbered ``[1], [2]`` is cited by number and a BibTeX alpha
list by ``[KL20]``.  Locators (``p. 45``) and lead-ins (``see``) stay with
their citation.  Only citations that resolve to exactly one reference are
rewritten; the rest are kept and counted (``unresolved``) so the caller can
warn.  Detection is shared with :mod:`utils.citation_check`.
"""

from __future__ import annotations

import copy
import os
import re
import warnings
from collections import Counter
from dataclasses import replace
from pathlib import Path

from utils import citation_check as cc
from utils.guidelines import load_guideline
from utils.manuscript_model import (
    _ROMAN_TABLES_RE,
    OTHER_PAPER_RE,
    STANDARD,
    arabic_table_numbers,
    roman,
)
from utils.reference_model import Reference, parse_reference
from utils.reference_styles import (
    _add_year_suffixes,
    _alpha_label,
    order_references,
    render,
    style_for_journal,
)
from utils.reference_utils import detect_citation_style, extract_doi, normalize_references

__all__ = [
    "citation_order",
    "citation_update_note",
    "convert_manuscript",
    "in_text_citation",
    "numbered_in_text",
    "renumber",
    "renumber_mentions",
    "rewrite_citations",
]

_NO_COMMA = frozenset(
    "asce aci_parenthetical springer_basic build_simul jkci oup aaai chicago_author_date "
    "acmtog".split()
)
_TEXT_FIELDS = (
    "abstract",
    "abstract_en",
    "abstract_ko",
    "highlights",
    "practical_applications",
    "research_significance",
    "novelty_statement",
    "notation",
    "figure_captions",
    "data_availability",
    "acknowledgments",
    "acknowledgements",
    "funding",
    "conflict_of_interest",
    "ai_declaration",
)
_YEAR_GROUP_RE = re.compile(r"[(\[][^()\[\]]*?(?<!\d)((?:18|19|20)\d{2})(?!\d)[^()\[\]]*[)\]]")


def numbered_in_text(spec) -> bool:
    """Does the style cite ``[n]`` in the text (JKTUA numbers its list but cites author-date)?"""
    return spec.numbered or ("{n}" in spec.label and spec.renderer != "jkta")


def in_text_citation(ref: Reference, spec, narrative: bool = False) -> str:
    """Author-date in-text form of *ref* for a style: ``Smith et al., 2020``."""
    names = [a.family or a.literal for a in ref.authors] or [ref.number or ref.publisher or "?"]
    renderer = spec.renderer
    conj = "&" if renderer == "jaik" or (renderer == "apa" and not narrative) else "and"
    if len(names) >= 3 or ref.et_al:
        who = f"{names[0]} et al."
    elif len(names) == 2:
        who = f"{names[0]} {conj} {names[1]}"
    else:
        who = names[0]
    year = _year(ref)
    if narrative:
        return f"{who}({year})" if renderer == "jaik" else f"{who} ({year})"
    sep = " " if renderer in _NO_COMMA else ", "
    return f"{who}{sep}{year}"


def _year(ref: Reference) -> str:
    return ref.year + ref.year_suffix if ref.year else "n.d."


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


def citation_order(
    paper_content: dict, old_refs: list[str], source_family: str, source_guideline=None
) -> list[int]:
    """Old reference indices in order of first citation in the body (uncited last)."""
    text = cc.body_text(paper_content)
    seen: list[int] = []
    if _body_family(text, old_refs, source_family, source_guideline) == "numbered":
        index = {n: i for i, n in enumerate(cc._reference_numbers(old_refs))}
        matches = cc.numeric_matches(text, old_refs, cc.own_form_regex(source_guideline))
        cited = [index.get(n) for m in matches for numbers, _tail in m[2] for n in numbers]
    else:
        groups = cc.author_date_matches(text, old_refs)
        cited = [i for g in groups for item in g["items"] for i in _resolve(item, old_refs) or []]
    seen = list(dict.fromkeys(i for i in cited if i is not None))
    return seen + [i for i in range(len(old_refs)) if i not in seen]


def _resolve(item: dict, old_refs: list[str]) -> list[int] | None:
    """Reference indices of an author-date item (``None``: not exactly one per citation)."""
    matches = [cc.match_author_date(cit, old_refs) for cit in item["citations"]]
    return [m[0] - 1 for m in matches] if all(len(m) == 1 for m in matches) else None


def _body_family(text: str, old_refs: list[str], family: str | None, guideline) -> str | None:
    """Citation system of the text: *family*, unless only the other system resolves."""
    valid = set(cc._reference_numbers(old_refs))
    numeric = any(
        n in valid
        for m in cc.numeric_matches(text, old_refs, cc.own_form_regex(guideline))
        for numbers, _tail in m[2]
        for n in numbers
    )
    author_date = any(
        cc.match_author_date(cit, old_refs)
        for g in cc.author_date_matches(text, old_refs)
        for item in g["items"]
        for cit in item["citations"]
    )
    if numeric != author_date:
        return "numbered" if numeric else "author_date"
    return family


def _citation_text(groups: list[dict], new_refs: list[Reference], spec) -> str | None:
    """A parenthetical citation in the target form (``None``: a reference has no usable name).

    Each group has ``targets`` (new indices) and optional ``lead``, ``tail``
    and ``prose`` (see :func:`utils.citation_check.author_date_matches`).
    """
    plain = not any(g.get("tail") for g in groups) and not any(g.get("lead") for g in groups[1:])
    if plain:
        targets = [t for g in groups for t in g["targets"]]
        groups = [{"targets": list(dict.fromkeys(targets)), "lead": groups[0].get("lead")}]
    parts = []
    labelled = numbered_in_text(spec) or spec.renderer == "alpha"
    for group in groups:
        lead = f"{group['lead']} " if group.get("lead") else ""
        tail = group.get("tail") or ""
        if labelled:
            label = _label_text(
                group["targets"], new_refs, spec, "" if group.get("prose") else tail
            )
            if label is None:
                return None
            parts.append(f"{lead}{label}{tail if group.get('prose') else ''}")
            continue
        refs = [new_refs[t] for t in group["targets"]]
        if not all(r.parsed and (r.authors or r.number or r.publisher) for r in refs):
            return None
        joint = ", " if spec.renderer == "oup" else "; "
        parts.append(lead + joint.join(in_text_citation(r, spec) for r in refs) + tail)
    if labelled:
        wrapped = any(g.get("lead") or g.get("prose") for g in groups)
        return f"({'; '.join(parts)})" if wrapped else ", ".join(parts)
    body = (", " if spec.renderer == "oup" else "; ").join(parts)
    return f"[{body}]" if spec.renderer == "acmtog" else f"({body})"


def _label_text(targets: list[int], new_refs: list[Reference], spec, tail: str) -> str | None:
    """``[3,5]``, ``[3, p. 45]`` or ``[KL20, BDS22]`` (``None``: a label is not unique)."""
    if spec.renderer == "alpha":
        if not all(new_refs[t].parsed for t in targets):
            return None
        labels = [_alpha_label(r) for r in new_refs]
        cited = [labels[t] for t in targets]
        if any(labels.count(label) > 1 for label in cited):
            return None
        return f"[{', '.join(cited)}{tail}]"
    numbers = [t + 1 for t in targets]
    return f"[{', '.join(map(str, numbers)) if tail else _compress(numbers)}{tail}]"


def _own_form(before: str, citation: str, spec) -> str | None:
    """*citation* as the superscript the target prints, where it cannot read as an exponent."""
    wrap = {"sage_vancouver": "^{{{}}}", "weik": "^{{({})}}"}.get(spec.renderer)
    if wrap and re.fullmatch(r"\[[\d,\u2013]+\]", citation) and cc._follows_cited_text(before):
        return wrap.format(citation[1:-1])
    return None


def _from_own_form(text: str, start: int, end: int, body: str | None, previous: int) -> tuple:
    """Edit that moves a former superscript before the punctuation it followed (``loads.^{1}``).

    A comma after the citation that ends at *previous* separates the two and stays.
    """
    before = text[:start]
    if body is None:
        return start, end, None
    if previous == start - 1 and before.endswith(","):
        return start, end, f" {body}"
    if before.endswith((".", ",", ";", ":")) and not before.endswith("al."):
        return start - 1, end, f" {body}{before[-1]}"
    return start, end, f" {body}"


def _named_before(before: str, source: str, ref: Reference) -> bool:
    """Does the text before a number already name the author of its reference (*source*)?"""
    found = cc.author_date_matches(f"{before} ({ref.year})", (source,)) if ref.year else []
    return bool(
        found
        and found[-1]["kind"] == "narrative"
        and found[-1]["end"] == len(before) + len(ref.year) + 3
        and _resolve(found[-1]["items"][0], [source])
    )


def _numeric_edits(text, old_refs, new_pos, new_refs, spec, own_form):
    """``(start, end, replacement or None)`` for the numbered citations of *text*."""
    index = {n: i for i, n in enumerate(cc._reference_numbers(old_refs))}
    labelled = numbered_in_text(spec)
    source_labels = cc._alpha_labels(tuple(old_refs))
    covered = []
    end = -1
    for start, following, numeric_groups, own in cc.numeric_matches(text, old_refs, own_form):
        covered.append(start)
        previous, end = end, following
        if any(n not in index for numbers, _tail in numeric_groups for n in numbers):
            yield start, end, None
            continue
        groups = [
            {"targets": [new_pos[index[n]] for n in numbers], "tail": tail}
            for numbers, tail in numeric_groups
        ]
        targets = [t for g in groups for t in g["targets"]]
        if labelled:
            same = not source_labels and targets == [
                n - 1 for numbers, _tail in numeric_groups for n in numbers
            ]
            body = _citation_text(groups, new_refs, spec)
            if own and spec.renderer not in cc._OWN_FORM_RES:
                yield _from_own_form(text, start, end, body, previous)
            elif not same or spec.renderer in cc._OWN_FORM_RES:
                yield start, end, body
            continue
        ref = new_refs[targets[0]]
        if spec.renderer != "alpha" and len(set(targets)) == 1:
            source = old_refs[index[numeric_groups[0][0][0]]]
            if _named_before(text[max(0, start - 200) : start], source, ref):
                opening, closing = "[]" if spec.renderer == "acmtog" else "()"
                body = f"{opening}{_year(ref)}{groups[-1]['tail']}{closing}"
                yield start, end, f" {body}" if own else body
                continue
        body = _citation_text(groups, new_refs, spec)
        yield _from_own_form(text, start, end, body, previous) if own else (start, end, body)
    for m in cc._NUM_LEFTOVER_RE.finditer(cc._mask_math(text)):
        moved = not labelled or any(new != old for old, new in new_pos.items())
        listed = all(int(n) in index for n in m.groups() if n)
        if m.start() not in covered and listed and moved:
            yield m.start(), m.end(), None


def _author_date_edits(text, old_refs, new_pos, new_refs, spec):
    """``(start, end, replacement or None)`` for the author-date citations of *text*."""
    labelled = numbered_in_text(spec) or spec.renderer == "alpha"
    covered = []
    for cited in cc.author_date_matches(text, old_refs):
        start, end = cited["start"], cited["end"]
        covered.append((start, end))
        resolved = [_resolve(item, old_refs) for item in cited["items"]]
        if not cited["complete"] or None in resolved:
            if all(i["prose"] for i in cited["items"]) and not any(
                cc.match_author_date(c, old_refs) for i in cited["items"] for c in i["citations"]
            ):
                continue
            yield start, end, None
            continue
        groups = [
            {**item, "targets": [new_pos[i] for i in indices]}
            for item, indices in zip(cited["items"], resolved, strict=True)
        ]
        if cited["kind"] == "narrative" and not labelled:
            years = ", ".join(_year(new_refs[t]) for t in groups[0]["targets"])
            opening, closing = "[]" if spec.renderer == "acmtog" else "()"
            yield start, end, f"{opening}{years}{groups[0]['tail']}{closing}"
        else:
            yield start, end, _citation_text(groups, new_refs, spec)
    if labelled:
        valid = set(cc._reference_numbers(old_refs))
        for start, end, numeric_groups, _own in cc.numeric_matches(text):
            if all(n in valid for numbers, _tail in numeric_groups for n in numbers):
                yield start, end, None
    yield from _missed_author_date(text, old_refs, covered)


def _missed_author_date(text, old_refs, covered):
    """Parentheses that hold the year of a listed author but were not read as a citation."""
    entries = cc._reference_entries(tuple(old_refs))
    for m in _YEAR_GROUP_RE.finditer(cc._mask_math(text)):
        if any(start < m.end() and m.start() < end for start, end in covered):
            continue
        window = max(text.rfind("\n", 0, m.start()) + 1, m.start() - 40)
        near = cc._fold(re.split(r"(?<!al)[.;)\]]\s", text[window : m.start()])[-1] + m.group())
        for entry in entries:
            names = [cc._word_pattern(key, False) for key in entry.names]
            if str(entry.year) == m.group(1) and any(p and p.search(near) for p in names):
                yield m.start(), m.end(), None
                break


def _rewrite_text(text, old_refs, source_family, new_pos, new_refs, spec, stats, own_form=None):
    """Rewrite the citations of one string; *new_pos* maps old index -> new index."""
    if not isinstance(text, str) or not text:
        return text
    if source_family == "numbered":
        found = _numeric_edits(text, old_refs, new_pos, new_refs, spec, own_form)
    else:
        found = _author_date_edits(text, old_refs, new_pos, new_refs, spec)
    kept, last_end = [], -1
    for start, end, body in sorted(found, key=lambda edit: edit[:2]):
        if body is None or start < last_end:
            stats["unresolved"] += 1
            continue
        before = text[:start].rstrip(" ")
        own = _own_form(before, body, spec)
        if own or (spec.renderer == "jaik" and re.match(r"\(\d", body)):
            start, body = len(before), own or body
        if text[start:end] != body:
            kept.append((start, end, body))
            last_end = end
    for start, end, body in reversed(kept):
        text = text[:start] + body + text[end:]
    stats["rewritten"] += len(kept)
    return text


def rewrite_citations(
    paper_content: dict,
    old_refs: list[str],
    source_family: str,
    new_order: list[int],
    new_refs: list[Reference],
    spec,
    source_guideline: dict | None = None,
) -> tuple[dict, dict]:
    """Return ``(new_content, stats)`` with in-text citations rewritten.

    *new_order[k]* is the old index of new reference ``k``; *new_refs* are the
    new (parsed, suffixed) references in that order; *spec* the target
    :class:`~utils.reference_styles.StyleSpec`.  Every exported text field is
    rewritten; registered claims and the comparisons/limitations lists follow
    their text without being counted.  ``stats`` counts ``rewritten`` and
    ``unresolved`` citations and ``claims`` that no longer match their passage.
    """
    content = copy.deepcopy(paper_content)
    new_pos = {old: new for new, old in enumerate(new_order)}
    stats = Counter(rewritten=0, unresolved=0, claims=0)
    family = _body_family(cc.body_text(content), old_refs, source_family, source_guideline)
    own_form = cc.own_form_regex(source_guideline)

    def fix(text, counts=stats):
        return _rewrite_text(text, old_refs, family, new_pos, new_refs, spec, counts, own_form)

    map_texts(content, fix, lambda text: fix(text, Counter()))
    for claim, new_claim in zip(_claims(paper_content), _claims(content), strict=True):
        matched = _claim_in_passage(paper_content, claim)
        stats["claims"] += matched and not _claim_in_passage(content, new_claim)
    return content, dict(stats)


def _claims(paper: dict) -> list[dict]:
    claims = paper.get("claims")
    claims = claims if isinstance(claims, list) else []
    return [c for c in claims if isinstance(c, dict) and isinstance(c.get("text"), str)]


def map_texts(content: dict, fix, follow=None) -> None:
    """Replace every exported text of *content* by ``fix(text)``, in place.

    ``follow`` (default: ``fix``) is applied to the comparisons, limitations and claims,
    which repeat sentences of the text.
    """
    follow = follow or fix

    def deep(value, change):
        if isinstance(value, str):
            return change(value)
        if isinstance(value, list):
            return [deep(v, change) for v in value]
        if isinstance(value, dict):
            return {k: deep(v, change) for k, v in value.items()}
        return value

    def walk(section):
        if isinstance(section, list):
            return [walk(s) for s in section]
        if not isinstance(section, dict):
            return deep(section, fix)
        if "content" in section:
            section["content"] = deep(section["content"], fix)
        if "subsections" in section:
            section["subsections"] = walk(section["subsections"])
        return section

    if "sections" in content:
        content["sections"] = walk(content["sections"])
    for keys, change in ((_TEXT_FIELDS, fix), (("comparisons", "limitations"), follow)):
        for key in keys:
            if key in content:
                content[key] = deep(content[key], change)
    tables = content.get("tables")
    for table in tables if isinstance(tables, list) else ():
        if isinstance(table, dict):
            for key in ("caption", "rows", "headers", "notes"):
                if key in table:
                    table[key] = deep(table[key], fix)
    for claim in _claims(content):
        claim["text"] = follow(claim["text"])


def _claim_in_passage(paper: dict, claim: dict) -> bool:
    from utils.claim_evidence import claim_passage

    try:
        return bool(claim_passage(paper, claim))
    except (ValueError, KeyError, IndexError):
        return False


def _letters(text: str) -> str:
    return "".join(c for c in cc._fold(text) if c.isalnum())


def _parsed_references(refs: list[str], records) -> list[Reference]:
    """Parse *refs*, taking a stored record where it describes the same work as its string."""
    parsed = [parse_reference(r) for r in refs]
    if not isinstance(records, list) or len(records) != len(refs):
        return parsed
    for i, record in enumerate(records):
        if not isinstance(record, dict) or not all(
            isinstance(record.get(key, ""), str) for key in ("title", "year", "doi")
        ):
            continue
        ref, text = Reference.from_dict(record), refs[i]
        doi = extract_doi(text)
        if doi and ref.doi:
            same = doi.casefold() == ref.doi.casefold()
        else:
            title = _letters(ref.title)
            same = bool(title and ref.year) and title in _letters(text) and ref.year in text
        if same and ref.title:
            parsed[i] = replace(ref, parsed=True, raw=ref.raw or text)
    return parsed


def citation_update_note(stats: dict) -> str:
    """One-line report of the counts returned by :func:`convert_manuscript`."""
    note = f"In-text citations updated: {stats['rewritten']} rewritten"
    if stats["unresolved"]:
        note += (
            f", {stats['unresolved']} could not be matched to exactly one reference"
            " -- check them by hand"
        )
    if stats["claims"]:
        note += f"; {stats['claims']} registered claim(s) no longer match their passage"
    return note + "."


def convert_manuscript(
    paper_content: dict,
    spec,
    source_family: str | None = None,
    source_guideline: dict | None = None,
    by_citation: bool = False,
    markup: bool = False,
) -> tuple[dict, dict]:
    """Return ``(new_content, stats)`` with the reference list and its citations in *spec*.

    *source_family* (``"numbered"`` / ``"author_date"``) is used when the list
    itself does not show its style.  Numbered targets keep the order of the
    list, or follow the first citation with *by_citation*; the other styles
    are sorted.  Year letters are assigned only where the text cites years.
    ``reference_records`` follow the new order.  ``stats`` has ``family``,
    ``changed``, ``unparsed`` and the counts of :func:`rewrite_citations`.
    """
    refs = normalize_references(paper_content.get("references"))
    detected = {"numbered": "numbered", "author-date": "author_date"}
    family = _body_family(
        cc.body_text(paper_content),
        refs,
        detected.get(detect_citation_style(refs)) or source_family,
        source_guideline,
    )
    records = paper_content.get("reference_records")
    parsed = [
        replace(r, year_suffix="") if r.parsed and r.year_suffix else r
        for r in _parsed_references(refs, records)
    ]
    if by_citation and spec.numbered and family:
        order = citation_order(paper_content, refs, family, source_guideline)
    else:
        order = order_references(parsed, spec)
    ordered = [parsed[i] for i in order]
    if not numbered_in_text(spec):
        ordered = _add_year_suffixes(ordered)
    new_refs = [render(r, spec, n, markup=markup) for n, r in enumerate(ordered, 1)]
    stats = {
        "family": family,
        "changed": new_refs != refs,
        "unparsed": sum(not r.parsed for r in parsed),
        "rewritten": 0,
        "unresolved": 0,
        "claims": 0,
    }
    content = copy.deepcopy(paper_content)
    if family:
        content, counts = rewrite_citations(
            content, refs, family, order, ordered, spec, source_guideline
        )
        stats.update(counts)
    if stats["changed"]:
        content["references"] = new_refs
        if isinstance(records, list) and len(records) == len(refs):
            content["reference_records"] = [content["reference_records"][i] for i in order]
    return content, stats


_OTHER_FLOAT_BEFORE_RE = re.compile(rf"(?:{STANDARD}의?|\b[Ss]upplement\w*)\s+$")
_PARTICLE_RE = re.compile(r"[은는이가을를과와](?![가-힣])")
_PARTICLES = ("은는", "이가", "을를", "과와")


def _float_numbers(match: re.Match, new: dict[int, int]) -> str:
    """The numbers of a figure or table reference (``5-7``, ``3(a) and 4``) after *new*.

    Their order stays, because the sentence may go on with "respectively"; a range that
    is no longer one becomes a list.
    """
    nums, tokens = match["nums"], cc.float_tokens(match)
    values: list[int] = []
    for token, ends_range in tokens:
        number = int(token["num"])
        if ends_range and values and 0 < number - values[-1] <= cc.MAX_RANGE:
            values += range(values[-1] + 1, number + 1)
        else:
            values.append(number)
    moved = [new.get(n, n) for n in values]
    if moved == values:
        return nums
    ranges = [k for k, (_token, ends_range) in enumerate(tokens) if ends_range]
    if not ranges or any(t["num"] != t.group() for t, _ends in tokens):
        out, last = "", 0
        for k, (token, _ends) in enumerate(tokens):
            number = int(token["num"])
            before = nums[last : token.start("num")]
            if k in ranges:
                first = tokens[k - 1][0]
                n = int(first["num"])
                if new.get(number, number) - new.get(n, n) != number - n:
                    before = nums[last : first.end()] + " and "
            out += before + str(new.get(number, number))
            last = token.end("num")
        return out + nums[last:]
    k = ranges[0]
    dash = nums[tokens[k - 1][0].end() : tokens[k][0].start()]
    runs: list[list[int]] = []
    for number in moved:
        if runs and number == runs[-1][-1] + 1:
            runs[-1].append(number)
        else:
            runs.append([number])
    parts = []
    for run in runs:
        whole = len(run) > 2 or len(run) == len(moved)
        parts += [f"{run[0]}{dash}{run[-1]}"] if whole else map(str, run)
    glue = ", " if match["kfig"] or match["ktab"] else " and "
    listed = glue.join([", ".join(parts[:-1]), parts[-1]] if len(parts) > 1 else parts)
    return listed + nums[tokens[-1][0].end() :]


def _particle(particle: str, digit: str) -> str:
    """The Korean *particle* in its form after a number that ends in *digit*: 3은, 4는."""
    pair = next(p for p in _PARTICLES if particle in p)
    return pair[digit in "2459"]


def renumber_mentions(text: str, maps: dict, refs=()) -> str:
    """*text* with its "Fig. 3", "Tables 2-4", "Table II" and "그림 5" renumbered.

    *maps* is ``{"fig": {old: new}, "tab": {old: new}}``.  Figures and tables of a cited
    paper (*refs* is the reference list) keep their numbers.
    """
    if not any(p.search(text) for p in (cc._FLOAT_REF_RE, _ROMAN_TABLES_RE)):
        return text
    masked = cc.mask_locators(
        text, cc.numeric_matches(text, refs), cc.author_date_matches(text, refs)
    )
    edits = []
    for pattern in (cc._FLOAT_REF_RE, _ROMAN_TABLES_RE):
        for found in pattern.finditer(masked):
            if OTHER_PAPER_RE.match(masked, found.end()) or _OTHER_FLOAT_BEFORE_RE.search(
                masked[max(0, found.start() - 40) : found.start()]
            ):
                continue
            roman_numbers = pattern is _ROMAN_TABLES_RE
            m = found
            if roman_numbers:
                m = cc._FLOAT_REF_RE.match(arabic_table_numbers(found.group()))
            before = m["nums"]
            after = _float_numbers(m, maps["fig" if m["fig"] or m["kfig"] else "tab"])
            if after == before:
                continue
            label = m.string[m.start() : m.start("nums")]
            if re.search(",| and ", after) and not re.search(",| and ", before):
                label = re.sub(r"(?i)^(fig(?:ure)?|table)(?![a-z])", r"\1s", label)
            if roman_numbers:
                after = re.sub(r"\d+", lambda d: roman(int(d.group())), after)
            particle = after[-1].isdigit() and _PARTICLE_RE.match(text, found.end())
            if particle:
                after += _particle(particle[0], after[-1])
            edits.append((found.start(), found.end() + bool(particle), label + after))
    for start, end, body in sorted(edits, reverse=True):
        text = text[:start] + body + text[end:]
    return text


def _new_numbers(first_cited: list[int], count: int) -> dict[int, int]:
    """``{old: new}`` in the order of first citation; an uncited one stays after its neighbour."""
    order = list(first_cited)
    for n in range(1, count + 1):
        if n not in order:
            order.insert(order.index(n - 1) + 1 if n > 1 else 0, n)
    return {old: new for new, old in enumerate(order, 1)}


_CLAIM_FLOAT_RE = re.compile(r"^/(figure_captions|tables)/(\d+)(?=/|$)")
_FIGURE_FILE_RE = re.compile(r"(fig(?:ure)?[ _.-]*)(\d+)(?![a-z\d])", re.IGNORECASE)


def renumber(paper_content: dict, journal_key, figures=None, figure_dir=None) -> tuple[dict, dict]:
    """Number figures, tables and references in the order in which the text cites them.

    Returns ``(new paper, moved)`` with ``moved`` = ``{"figures": {old: new}, "tables":
    {...}, "references": {...}}`` (only the numbers that changed).  A numbered list sorted
    by name is sorted again; an author-date list is left alone.  *figures* are the figure
    files (default: ``paper_content["figures"]``); with *figure_dir* the files whose name
    holds their old number are copied there under the new one, and ``figures`` names the
    copies relative to the parent of that folder.  Raises ``ValueError`` when the figure
    files and captions do not correspond one to one.
    """
    guideline = load_guideline(journal_key) if isinstance(journal_key, str) else journal_key
    content = copy.deepcopy(paper_content)
    refs = normalize_references(content.get("references"))
    files = list(figures or cc._items(content.get("figures")))
    captions = cc._items(content.get("figure_captions"))
    if files and captions and len(files) != len(captions):
        raise ValueError(
            f"{len(files)} figure files but {len(captions)} captions; give every figure both "
            "before renumbering"
        )
    report = cc.check_citations(content, guideline, files)
    maps, moved = {}, {}
    for kind in ("figures", "tables"):
        new = maps[kind[:3]] = _new_numbers(report[kind]["first_appearance"], report[kind]["count"])
        moved[kind] = {n: new[n] for n in sorted(new) if n != new[n]}
    if moved["figures"] or moved["tables"]:
        _move_floats(content, files, maps, refs)
    if moved["figures"] and figure_dir is not None:
        _copy_renamed_figures(content, files, moved["figures"], Path(figure_dir))
    content, moved["references"] = _renumber_references(content, refs, guideline)
    return content, moved


def _move_floats(content: dict, files: list, maps: dict, refs: list[str]) -> None:
    """Reorder figures, captions and tables of *content* and renumber their mentions."""

    def fix(text: str) -> str:
        return renumber_mentions(text, maps, refs)

    map_texts(content, fix)
    if files and len(cc._items(content.get("figures"))) != len(files):
        content["figures"] = files
    for key, new in (
        ("figures", maps["fig"]),
        ("figure_captions", maps["fig"]),
        ("tables", maps["tab"]),
    ):
        items = cc._items(content.get(key))
        if items:
            content[key] = [items[old - 1] for old in sorted(new, key=new.get)]
    for claim in _claims(content):
        passage = _CLAIM_FLOAT_RE.match(str(claim.get("passage") or ""))
        if passage:
            n = int(passage[2]) + 1
            n = maps[passage[1][:3]].get(n, n)
            claim["passage"] = f"/{passage[1]}/{n - 1}{claim['passage'][passage.end() :]}"


def _renumber_references(content: dict, refs: list[str], guideline) -> tuple[dict, dict]:
    """The paper with its numbered list in order, and ``{old number: new number}``."""
    spec = style_for_journal(guideline)
    if not refs or not numbered_in_text(spec):
        return content, {}
    if _body_family(cc.body_text(content), refs, None, guideline) != "numbered":
        return content, {}
    parsed = [parse_reference(r) for r in refs]
    if spec.numbered:
        order = citation_order(content, refs, "numbered", guideline)
    else:
        order = order_references(parsed, spec)
    if order == sorted(order):
        return content, {}
    old = cc._reference_numbers(refs)
    content, stats = rewrite_citations(
        content, refs, "numbered", order, [parsed[i] for i in order], spec, guideline
    )
    if stats["unresolved"] or stats["claims"]:
        warnings.warn(citation_update_note(stats), stacklevel=3)
    content["references"] = [_relabelled(refs[i], n) for n, i in enumerate(order, 1)]
    records = content.get("reference_records")
    if isinstance(records, list) and len(records) == len(refs):
        content["reference_records"] = [records[i] for i in order]
    return content, {old[i]: n for n, i in enumerate(order, 1) if old[i] != n}


def _relabelled(ref: str, number: int) -> str:
    """*ref* with the number of its ``[3]``, ``(3)`` or ``3.`` label replaced."""
    label = cc._LABEL_RE.match(ref)
    if not label:
        return ref
    return re.sub(r"\d+", str(number), label.group(), count=1) + ref[label.end() :]


def _copy_renamed_figures(content: dict, files: list, moved: dict, folder: Path) -> None:
    """Copy each moved figure whose file name holds its old number to *folder*, renamed.

    All files are read before the first is written: after a second run into the same
    *folder* the new name of one figure is the present name of another.
    """
    from utils.figure_utils import raster_twin

    copies, renamed = {}, {}
    for old, new in moved.items():
        source = str(files[old - 1])
        name = _FIGURE_FILE_RE.match(os.path.basename(source))
        if not name or int(name[2]) != old or not os.path.isfile(source):
            continue
        rest, suffix = os.path.splitext(name.string)
        stem = f"{name[1]}{str(new).zfill(len(name[2]))}{rest[name.end() :]}"
        for path in {source, raster_twin(source)}:
            copies[f"{stem}{Path(path).suffix}"] = Path(path).read_bytes()
        copied = f"{folder.name}/{stem}{suffix}"
        renamed[str(content["figures"][new - 1])] = copied
        content["figures"][new - 1] = copied
    if isinstance(generated := content.get("ai_generated_figures"), list):
        content["ai_generated_figures"] = [renamed.get(str(path), path) for path in generated]
    if copies:
        folder.mkdir(parents=True, exist_ok=True)
    for name, data in copies.items():
        (folder / name).write_bytes(data)
