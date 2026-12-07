"""Match registered claims across two recomputed evidence reports."""

import json
import re
from bisect import bisect_left
from collections import Counter, defaultdict, deque

from utils.claim_evidence import same_json_value
from utils.evidence_diff import compare_reports, difference_row

CHANGE_LABELS = {
    "added": "Added",
    "removed": "Removed",
    "moved": "Moved",
    "edited": "Edited",
    "moved_and_edited": "Moved and edited",
}


def _matched_positions(before, after):
    """Return earlier claim numbers in revised order, using None for additions."""

    def text_counts(claims):
        return Counter(
            c["text"] for c in claims if isinstance(c["text"], str) and c["text"].strip()
        )

    old_counts, new_counts = text_counts(before), text_counts(after)

    def key(claim):
        text = claim["text"]
        if isinstance(text, str) and old_counts[text] == new_counts[text] == 1:
            return ("text", text)
        # Keep malformed but JSON-readable fields comparable as well.
        return ("passage", json.dumps([text, claim["passage"]], sort_keys=True))

    positions = defaultdict(deque)
    for number, claim in enumerate(before, 1):
        positions[key(claim)].append(number)
    pairs = []
    for claim in after:
        candidates = positions.get(key(claim))
        pairs.append(candidates.popleft() if candidates else None)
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


def compare_claims(before: list, after: list, limit: int) -> dict:
    """Summarize revisions and retain bounded field details relative to each matched claim."""
    if limit < 0:
        raise ValueError("The number of differences to show must be zero or greater.")
    pairs = _matched_positions(before, after)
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
            if fields is not None:
                row["field_diff"] = fields
            changes.append(row)
    for old_number, claim in enumerate(before, 1):
        if old_number not in matched:
            counts["removed"] += 1
            if len(changes) < limit:
                changes.append(
                    {
                        "kind": "removed",
                        "before_claim": old_number,
                        "after_claim": None,
                        "text": claim["text"],
                    }
                )
    return {
        "total": sum(counts.values()) - counts["unchanged"],
        "counts": counts,
        "changes": changes,
    }


def claim_change_row(change):
    text = change["text"]
    return {
        "Change": CHANGE_LABELS[change["kind"]],
        "Earlier claim": str(change["before_claim"] or "—"),
        "Revised claim": str(change["after_claim"] or "—"),
        "Claim text": text if isinstance(text, str) and text.strip() else "(no claim text)",
    }


def claim_field_rows(change):
    for field in change.get("field_diff", {}).get("changes", []):
        row = difference_row(field, sides=("before", "after"))
        evidence = re.match(r"^/evidence/(\d+)(?:/|$)", field["path"])
        yield {
            "Earlier claim": change["before_claim"],
            "Revised claim": change["after_claim"],
            "Evidence": int(evidence[1]) + 1 if evidence else None,
            "Field": row["Location"],
            "Earlier value": row["Before"],
            "Revised value": row["After"],
        }
