"""Locate differences between a saved evidence report and its recomputed JSON."""

import json
import re
from itertools import chain, zip_longest

from utils.claim_evidence import same_json_value
from utils.paper_io import PaperFileError, parse_json_bytes

DEFAULT_MAX_DIFFERENCES = 50
_ABSENT = object()


def _changes(saved, recomputed, path):
    if isinstance(saved, dict) and isinstance(recomputed, dict):
        removed_keys = (key for key in saved if key not in recomputed)
        for key in chain(recomputed, removed_keys):
            token = key.replace("~", "~0").replace("/", "~1")
            yield from _changes(
                saved.get(key, _ABSENT), recomputed.get(key, _ABSENT), f"{path}/{token}"
            )
    elif isinstance(saved, list) and isinstance(recomputed, list):
        for index, (before, after) in enumerate(zip_longest(saved, recomputed, fillvalue=_ABSENT)):
            yield from _changes(before, after, f"{path}/{index}")
    elif not same_json_value(saved, recomputed):
        change = {"path": path}
        if saved is not _ABSENT:
            change["saved"] = saved
        if recomputed is not _ABSENT:
            change["recomputed"] = recomputed
        yield change


def compare_saved_report(raw: bytes, report: dict, limit: int) -> dict:
    try:
        saved, _ = parse_json_bytes(raw, "evidence.json")
    except PaperFileError as error:
        return {"total": None, "changes": [], "error": str(error)}

    changes = []
    total = 0
    for total, change in enumerate(_changes(saved, report, ""), start=1):
        if total <= limit:
            changes.append(change)
    return {"total": total, "changes": changes}


def _display_value(change, side):
    if side not in change:
        return "(absent)"
    value = json.dumps(change[side], ensure_ascii=False)
    return value if len(value) <= 180 else value[:179] + "…"


def difference_row(change: dict) -> dict[str, str]:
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
        "Saved": _display_value(change, "saved"),
        "Recomputed": _display_value(change, "recomputed"),
    }
