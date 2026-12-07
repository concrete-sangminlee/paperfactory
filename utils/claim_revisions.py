"""Match registered claims across two recomputed evidence reports."""

import json
import re
from bisect import bisect_left
from collections import Counter, defaultdict

from utils.claim_evidence import same_json_value
from utils.evidence_diff import compare_reports, difference_row

CHANGE_LABELS = {
    "added": "Added",
    "removed": "Removed",
    "moved": "Moved",
    "edited": "Edited",
    "moved_and_edited": "Moved and edited",
}


def _text_groups(claims, numbers, unique_texts):
    groups = defaultdict(list)
    for number in numbers:
        claim = claims[number - 1]
        text = claim["text"]
        if isinstance(text, str) and text in unique_texts:
            key = ("text", text)
        else:
            key = ("passage", json.dumps([text, claim["passage"]], sort_keys=True))
        groups[key].append(number)
    return groups


def _matched_positions(before, after, before_ids, after_ids):
    """Match shared IDs first, then use eligible exact-text matches in both directions."""
    old_by_id = {value: n for n, value in enumerate(before_ids, 1) if value is not None}
    pairs = [old_by_id.get(value) for value in after_ids]
    matched = set(pairs)
    old_free = [n for n in range(1, len(before) + 1) if n not in matched]
    new_free = [n for n, old in enumerate(pairs, 1) if old is None]

    def unique(claims, numbers):
        texts = (claims[n - 1]["text"] for n in numbers)
        counts = Counter(text for text in texts if isinstance(text, str) and text.strip())
        return {text for text, count in counts.items() if count == 1}

    unique_texts = unique(before, old_free) & unique(after, new_free)
    old_groups = _text_groups(before, old_free, unique_texts)
    for key, new_group in _text_groups(after, new_free, unique_texts).items():
        old_group = old_groups.get(key, [])
        if len(old_group) == len(new_group) == 1:
            old, new = old_group[0], new_group[0]
            if before_ids[old - 1] is None or after_ids[new - 1] is None:
                pairs[new - 1] = old
        else:
            # Only untagged occurrences can be paired by order when the text is ambiguous.
            old_untagged = (n for n in old_group if before_ids[n - 1] is None)
            new_untagged = (n for n in new_group if after_ids[n - 1] is None)
            for old, new in zip(old_untagged, new_untagged, strict=False):
                pairs[new - 1] = old
    return pairs


def _stationary_positions(pairs):
    """Reconstruct a longest increasing subsequence of the matched earlier positions."""
    ends = []
    previous = {}
    for number in pairs:
        if number is None:
            continue
        slot = bisect_left(ends, number)
        previous[number] = ends[slot - 1] if slot else None
        if slot == len(ends):
            ends.append(number)
        else:
            ends[slot] = number
    stationary = set()
    number = ends[-1] if ends else None
    while number is not None:
        stationary.add(number)
        number = previous[number]
    return stationary


def _claim_fields(claim):
    return {key: value for key, value in claim.items() if key != "index"}


def compare_claims(
    before: list, after: list, limit: int, *, before_ids=None, after_ids=None
) -> dict:
    """Summarize revisions and retain bounded field details relative to each matched claim."""
    if limit < 0:
        raise ValueError("The number of differences to show must be zero or greater.")
    before_ids = before_ids if before_ids is not None else [None] * len(before)
    after_ids = after_ids if after_ids is not None else [None] * len(after)
    pairs = _matched_positions(before, after, before_ids, after_ids)
    stationary = _stationary_positions(pairs)
    matched = set(pairs)
    counts = dict.fromkeys((*CHANGE_LABELS, "unchanged"), 0)
    changes = []
    field_budget = limit
    for new_number, (old_number, claim) in enumerate(zip(pairs, after, strict=True), 1):
        kind = "added"
        fields = None
        if old_number is not None:
            old_fields, new_fields = _claim_fields(before[old_number - 1]), _claim_fields(claim)
            moved = old_number not in stationary
            if same_json_value(old_fields, new_fields):
                kind = "moved" if moved else "unchanged"
            else:
                kind = "moved_and_edited" if moved else "edited"
                if len(changes) < limit:
                    fields = compare_reports(old_fields, new_fields, field_budget)
                    field_budget -= len(fields["changes"])
        counts[kind] += 1
        if kind != "unchanged" and len(changes) < limit:
            row = {
                "kind": kind,
                "before_claim": old_number,
                "after_claim": new_number,
                "text": claim["text"],
            }
            value = after_ids[new_number - 1] or (
                before_ids[old_number - 1] if old_number else None
            )
            if value is not None:
                row["claim_id"] = value
            if fields is not None:
                row["field_diff"] = fields
            changes.append(row)
    for old_number, claim in enumerate(before, 1):
        if old_number not in matched:
            counts["removed"] += 1
            if len(changes) < limit:
                row = {
                    "kind": "removed",
                    "before_claim": old_number,
                    "after_claim": None,
                    "text": claim["text"],
                }
                if before_ids[old_number - 1] is not None:
                    row["claim_id"] = before_ids[old_number - 1]
                changes.append(row)
    return {
        "total": sum(counts.values()) - counts["unchanged"],
        "counts": counts,
        "changes": changes,
    }


def claim_change_row(change, *, show_id=False):
    text = change["text"]
    return {
        "Change": CHANGE_LABELS[change["kind"]],
        "Earlier claim": str(change["before_claim"] or "—"),
        "Revised claim": str(change["after_claim"] or "—"),
        **({"Claim ID": change.get("claim_id", "—")} if show_id else {}),
        "Claim text": text if isinstance(text, str) and text.strip() else "(no claim text)",
    }


def claim_field_rows(change):
    for field in change.get("field_diff", {}).get("changes", []):
        row = difference_row(field, sides=("before", "after"), full_values=field["path"] == "/text")
        evidence = re.match(r"^/evidence/(\d+)(?:/|$)", field["path"])
        yield {
            "Earlier claim": change["before_claim"],
            "Revised claim": change["after_claim"],
            "Evidence": int(evidence[1]) + 1 if evidence else None,
            "Field": row["Location"],
            "Earlier value": row["Before"],
            "Revised value": row["After"],
        }
