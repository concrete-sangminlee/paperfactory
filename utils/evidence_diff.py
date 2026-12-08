"""Locate field differences between evidence reports."""

import json
import re
from itertools import chain, zip_longest

from utils.claim_evidence import same_json_value
from utils.paper_io import PaperFileError, parse_json_bytes

DEFAULT_MAX_DIFFERENCES = 50
_ABSENT = object()


def _changes(before, after, path):
    if isinstance(before, dict) and isinstance(after, dict):
        removed_keys = (key for key in before if key not in after)
        for key in chain(after, removed_keys):
            token = key.replace("~", "~0").replace("/", "~1")
            yield from _changes(
                before.get(key, _ABSENT), after.get(key, _ABSENT), f"{path}/{token}"
            )
    elif isinstance(before, list) and isinstance(after, list):
        for index, (left, right) in enumerate(zip_longest(before, after, fillvalue=_ABSENT)):
            yield from _changes(left, right, f"{path}/{index}")
    elif not same_json_value(before, after):
        yield path, before, after


def compare_reports(before, after, limit: int, *, sides=("before", "after")) -> dict:
    """Count all changes and retain at most limit rows, omitting absent values."""
    if limit < 0:
        raise ValueError("The number of differences to show must be zero or greater.")
    changes = []
    total = 0
    for total, (path, left, right) in enumerate(_changes(before, after, ""), start=1):
        if total <= limit:
            row = {"path": path}
            if left is not _ABSENT:
                row[sides[0]] = left
            if right is not _ABSENT:
                row[sides[1]] = right
            changes.append(row)
    return {"total": total, "changes": changes}


def compare_saved_report(raw: bytes, report: dict, limit: int) -> dict:
    try:
        saved, _ = parse_json_bytes(raw, "evidence.json")
    except PaperFileError as error:
        return {"total": None, "changes": [], "error": str(error)}

    return compare_reports(saved, report, limit, sides=("saved", "recomputed"))


def _display_value(change, side, full_values):
    if side not in change:
        return "(absent)"
    value = json.dumps(change[side], ensure_ascii=False)
    return value if full_values or len(value) <= 180 else value[:179] + "…"


def difference_row(
    change: dict, *, sides=("saved", "recomputed"), full_values=False
) -> dict[str, str]:
    """Format a report pointer and its two values for the CLI and web table."""
    path = change["path"]
    location = json.dumps(path, ensure_ascii=False)[1:-1] if path else "(report root)"
    match = re.match(r"^/claims/(\d+)(?:/evidence/(\d+))?(?=/|$)", path)
    if match:
        label = f"Claim {int(match[1]) + 1}"
        if match[2] is not None:
            label += f" · Evidence {int(match[2]) + 1}"
        location = f"{label} · {location}"
    return {
        "Location": location,
        **{side.capitalize(): _display_value(change, side, full_values) for side in sides},
    }
