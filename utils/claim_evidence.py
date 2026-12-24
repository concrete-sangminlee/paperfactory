"""Review explicit manuscript claims against cited passages and local result files."""

from __future__ import annotations

import math
import re
from datetime import date, datetime, timezone
from functools import cache
from pathlib import Path
from reprlib import repr as short_repr
from urllib.parse import urlsplit

from utils.paper_io import parse_json_bytes, write_json_file

SOURCE_DECISIONS = {"supports": "Supports the claim", "needs_revision": "Needs revision"}
SOURCE_STATUSES = {"source_review", "source_supported", "source_disputed"}

_LEGACY_FIELDS = {
    "abstract",
    "abstract_en",
    "sections",
    "tables",
    "figure_captions",
    "highlights",
    "title",
    "title_en",
}
_MANUSCRIPT_FIELDS = _LEGACY_FIELDS | {
    "novelty_statement",
    "practical_applications",
    "research_significance",
}
_EXPONENT = r"10\s*\^\s*\{?\s*"
_PRINTED_NUMBER_RE = re.compile(
    r"(?:(?P<below><|≤|\\leq?\b|\b(?:below|less than|fewer than|at most|no more than|"
    r"not (?:more than|exceed(?:ing)?)|under(?=QUANTITY))\b)|"
    r"(?P<above>>|≥|\\geq?\b|\b(?:above|more than|greater than|higher than|at least|no less than|"
    r"not less than|exceed(?:s|ed|ing)?|over(?=QUANTITY))\b))?[\s$~]*(?:the\s+|or equal to\s+)?"
    r"(?<![A-Za-z_\d.,])(?:EXPONENT(?P<power>[-+−]?\d+)|"
    r"(?P<digits>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
    r"(?:(?:[eE]|\s*(?:[×·x]|\\times|\\cdot)\s*EXPONENT)(?P<exponent>[-+−]?\d+))?)".replace(
        "EXPONENT", _EXPONENT
    ).replace("QUANTITY", r"[\s$~]*(?:[\d.]+\s*\\?%|\d+,\d)"),
    re.IGNORECASE,
)
_THOUSANDS_RE = re.compile(r"(?<=\d)(?:\{,\}|\\,|[\u2009\u202f])(?=\d{3}(?!\d))")
_SUPERSCRIPT_RE = re.compile("(?<=10)[⁺⁻]?[⁰¹²³⁴-⁹]+")
_SUPERSCRIPTS = str.maketrans("⁺⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "+-0123456789")
_KOREAN_BOUND_RE = re.compile(
    r"[\s$}\\]*(?:%|[A-Za-z/²³·]{1,8}|[가-힣]{1,2}?)?\s*(?:을|를|보다)?\s*"
    r"(?:(이하|미만|하회(?!하지)|넘지\s*(?:않|못)|(?:초과|상회)하지\s*(?:않|못)"
    r"|(?<=보다 )(?:작|낮|(?:크|높)지\s*않))"
    r"|(이상(?![치적])|초과|상회|하회하지\s*(?:않|못)|넘[는었어으]|(?<=보다 )(?:크|큰|높)))"
)
_SCALED_UNIT_RE = re.compile(
    r"(?<![A-Za-z'’])(?:[kMGmµμn]?(?:N|Pa|Hz|Wh?|J|V|g|m|s)m?|t|tons?|tonnes?|kips?|[kp]si|"
    r"thousand|million|billion)(?![A-Za-z])"
)


_STATED_UNIT_RE = re.compile(rf"[\s$}}]*(?:\\?%|percent\b|(?:{_SCALED_UNIT_RE.pattern}))?")
_OTHER_VALUE_RE = re.compile(
    r"(?:=|\b(?:than|from|against|versus|vs\.?|with|under|at|to|between|and|by|for|"
    r"of only|baseline|previous\w*)|기준|대비|기존|에서|및|과|와)[\s$~(]*$",
    re.IGNORECASE,
)
_BOUND_FOLLOWS_RE = re.compile(
    r"[\s$),(]*(?:(?:which|and)\s+)?(?:(?:is|was|thus|so|well|far|still)\s+)*"
    r"(?:below|less than|under|above|over|more than|greater than|higher than|exceed\w*"
    r"|at (?:most|least)|<|>|≤|≥|\\[lg]eq?\b)|(?:로|으로|이며|,)[^.]*?(?:이하|미만|이상|초과)",
    re.IGNORECASE,
)
_OTHER_USE_RE = re.compile(
    r"[\s$}]*\\?(?:%|percent)?\s*(?:confidence|CI\b|of\b|for\b|in the\b|less\b|more\b|lower\b|"
    r"higher\b|better\b|the baseline|신뢰|유의|에서|대비|보다|의\s)",
    re.IGNORECASE,
)


def _pointer(document, pointer):
    if (
        not isinstance(pointer, str)
        or not pointer.startswith("/")
        or re.search(r"~(?![01])", pointer)
    ):
        raise ValueError("expected a JSON Pointer beginning with '/'")
    for part in pointer[1:].split("/"):
        key = part.replace("~1", "/").replace("~0", "~")
        if isinstance(document, list) and re.fullmatch(r"0|[1-9][0-9]*", key):
            document = document[int(key)]
        elif isinstance(document, dict):
            document = document[key]
        else:
            raise ValueError(f"cannot resolve {key!r}")
    return document


def _text_locations(value, text, pointer=""):
    """Yield the JSON Pointer of each string below ``value`` that contains ``text``."""
    if isinstance(value, str):
        if text in value:
            yield pointer
    elif isinstance(value, (dict, list)):
        for key, item in value.items() if isinstance(value, dict) else enumerate(value):
            token = str(key).replace("~", "~0").replace("/", "~1")
            yield from _text_locations(item, text, f"{pointer}/{token}")


def _require_unmoved(paper, text):
    """Name the new passage when the claim text now occurs in exactly one other place."""
    if isinstance(text, str) and text.strip():
        content = {key: paper[key] for key in paper if key in _MANUSCRIPT_FIELDS}
        locations = list(_text_locations(content, text))
        if len(locations) == 1:
            raise ValueError(f"claim text moved to {locations[0]}; update passage")


def claim_passage(paper, claim, *, legacy_rules=False):
    """Return the cited manuscript passage containing the registered claim text."""
    text = claim.get("text")
    try:
        passage = _pointer(paper, claim.get("passage"))
    except (KeyError, IndexError):
        if not legacy_rules:
            _require_unmoved(paper, text)
        raise
    if not isinstance(text, str) or not text.strip():
        raise ValueError("missing claim text")
    if not isinstance(passage, str) or text not in passage:
        if not legacy_rules:
            _require_unmoved(paper, text)
        raise ValueError("claim text missing from its manuscript passage")
    fields = _LEGACY_FIELDS if legacy_rules else _MANUSCRIPT_FIELDS
    if claim["passage"].split("/")[1] not in fields:
        raise ValueError("passage must identify manuscript content")
    return passage


def _number_contradicts(value, text):
    """Whether ``text`` prints numbers but none agrees with ``value`` at its printed rounding.

    Signs are ignored ("reduced by 22%" for -22), a fraction may be printed as a
    percentage, a value may change its unit prefix (45300 as "45.3 kN"), and a bound
    ("p < .001", "exceeds 90%", "5% 이하") agrees with every value that satisfies it,
    unless the text also states another number for it ("4.1%, below the 5% limit").
    """
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not isinstance(text, str)
    ):
        return False
    value = abs(value)
    text = _THOUSANDS_RE.sub(",", re.sub(r"\s+", " ", text))
    text = _SUPERSCRIPT_RE.sub(lambda m: "^" + m.group().translate(_SUPERSCRIPTS), text)
    printed = list(_PRINTED_NUMBER_RE.finditer(text))
    bounds, stated = [], []
    for match in printed:
        digits = (match["digits"] or "1").replace(",", "")
        exponent = int((match["exponent"] or match["power"] or "0").replace("−", "-"))
        number = float(f"{digits}e{exponent}")
        tolerance = float(f"0.5e{exponent - len(digits.partition('.')[2])}")
        scaled = []
        if _SCALED_UNIT_RE.search(text, match.end()):
            scaled = [value * factor for factor in (1e-9, 1e-6, 1e-3, 1e3, 1e6, 1e9)]
        if any(abs(c - number) <= tolerance + 1e-9 * c for c in (value, 100 * value, *scaled)):
            return False
        bounded = [value, *(c for c in scaled if number / 10 <= c <= 10 * number)]
        ratio = value <= 2 or value <= 20 and number >= 100
        if ratio and re.match(r"[\s$}]*\\?(?:%|percent)", text[match.end() :]):
            bounded.append(100 * value)
        korean = _KOREAN_BOUND_RE.match(text, match.end())
        unit = re.sub(r"[\s$}\\]", "", _STATED_UNIT_RE.match(text, match.end()).group())
        unit = "%" if unit == "percent" else unit
        below = match["below"] or korean and korean[1]
        above = match["above"] or korean and korean[2]
        if below and min(bounded) < number or above and max(bounded) > number:
            bounds.append((number, unit, bool(below)))
        elif not (
            below
            or above
            or _OTHER_VALUE_RE.search(
                text[: match.start("digits") if match["digits"] else match.start()][-40:]
            )
        ):
            if not _OTHER_USE_RE.match(text, match.end()) and _BOUND_FOLLOWS_RE.match(
                text, _STATED_UNIT_RE.match(text, match.end()).end()
            ):
                stated.append((number, unit))
    if not bounds:
        return bool(printed)
    return all(
        any(
            (number < limit if below else number > limit)
            for number, unit in (*stated, *((100 * n, "%") for n, u in stated if not u and n < 1))
            if unit == bound_unit != ""
        )
        for limit, bound_unit, below in bounds
    )


def _review_basis(paper, claim, link, passage):
    return {
        "title": paper.get("title"),
        "claim": claim.get("text"),
        "passage": claim.get("passage"),
        "passage_text": passage,
        "url": link["url"],
        "locator": link["locator"],
        "quote": link.get("quote"),
    }


def _validate_review(record):
    if not isinstance(record, dict) or not isinstance(record.get("basis"), dict):
        raise ValueError("missing source review context")
    if not isinstance(record.get("decision"), str) or record["decision"] not in SOURCE_DECISIONS:
        raise ValueError("choose a source assessment")
    for key in ("reviewer", "note", "reviewed_on"):
        if not isinstance(record.get(key), str) or not record[key].strip():
            raise ValueError(f"missing source review field: {key}")
    if date.fromisoformat(record["reviewed_on"]).isoformat() != record["reviewed_on"]:
        raise ValueError("expected a source review date in YYYY-MM-DD format")


def record_source_review(paper, claim_number, evidence_number, decision, reviewer, note):
    """Attach a reader's assessment to a numbered source in the supplied manuscript."""
    claims = paper.get("claims")
    if not isinstance(claims, list) or not 1 <= claim_number <= len(claims):
        raise ValueError("select a registered claim number")
    claim = claims[claim_number - 1]
    links = claim.get("evidence") if isinstance(claim, dict) else None
    if not isinstance(links, list) or not 1 <= evidence_number <= len(links):
        raise ValueError("select an evidence number in this claim")
    link = links[evidence_number - 1]
    if not isinstance(link, dict) or "url" not in link:
        raise ValueError("select an external source for review")
    _validate_source(link)
    record = {
        "basis": _review_basis(paper, claim, link, claim_passage(paper, claim)),
        "decision": decision,
        "reviewer": reviewer.strip(),
        "note": note.strip(),
        "reviewed_on": datetime.now(timezone.utc).date().isoformat(),
    }
    _validate_review(record)
    link["source_review"] = record


def source_review_note(link):
    """Reader-facing assessment from a checked link."""
    state = link.get("review_state")
    if state == "invalid":
        return "Invalid source review record. Record a new assessment."
    if state not in ("current", "outdated"):
        return ""
    record = link["source_review"]
    prefix = "Reader assessment"
    if state == "outdated":
        prefix = "Previous assessment (recheck the source)"
        if changes := link.get("review_changes"):
            prefix += " · Changed " + ", ".join(key.replace("_", " ") for key in changes)
    return (
        f"{prefix} · {SOURCE_DECISIONS[record['decision']]} · {record['reviewer']} "
        f"({record['reviewed_on']}) · {record['note']}"
    )


def _source_review_status(checked, paper, claim, passage):
    record = checked["source_review"]
    _validate_review(record)
    current = _review_basis(paper, claim, checked, passage)
    changes = [key for key, value in current.items() if record["basis"].get(key) != value]
    if passage is None or changes or record["basis"].keys() != current.keys():
        checked["review_state"] = "outdated"
        checked["review_changes"] = changes
        return "source_review"
    checked["review_state"] = "current"
    return "source_supported" if record["decision"] == "supports" else "source_disputed"


def write_result_claims(
    paper: dict, directory, results: dict, passages: dict, derived=()
) -> list[dict]:
    """Save computed results and link manuscript passages to the selected JSON pointers.

    Pointers in ``derived`` support a number computed from them, so the passage need
    not print their own value.
    """
    artifact = "analysis_results.json"
    claims = [
        {
            "passage": passage,
            "text": _pointer(paper, passage),
            "evidence": [
                {
                    "artifact": artifact,
                    "pointer": pointer,
                    "value": _pointer(results, pointer),
                    **({"derived": True} if pointer in derived else {}),
                }
                for pointer in pointers
            ],
        }
        for passage, pointers in passages.items()
    ]
    write_json_file(Path(directory) / artifact, results)
    return claims


def same_json_value(actual, expected):
    """Compare JSON values recursively, keeping booleans distinct from numbers."""
    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and actual.keys() == expected.keys()
            and all(same_json_value(actual[k], v) for k, v in expected.items())
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(same_json_value(a, b) for a, b in zip(actual, expected, strict=True))
        )
    if isinstance(actual, bool) or isinstance(expected, bool):
        return actual is expected
    return actual == expected


def _validate_source(link):
    if not isinstance(link.get("url"), str):
        raise ValueError("expected a source URL string")
    url = urlsplit(link["url"])
    if url.scheme not in {"https", "http"} or not url.hostname:
        raise ValueError("expected a public source URL")
    if not isinstance(link.get("locator"), str) or not link["locator"].strip():
        raise ValueError("missing page, table or source section")
    if "quote" in link and (not isinstance(link["quote"], str) or not link["quote"].strip()):
        raise ValueError("expected a nonempty source quotation")


def _evidence_link(link, load_artifact):
    if not isinstance(link, dict):
        raise ValueError("expected an evidence object")
    if "url" in link:
        _validate_source(link)
        return "source_review", None

    actual = _pointer(load_artifact(link["artifact"]), link["pointer"])
    expected = link["value"]
    return ("matched" if same_json_value(actual, expected) else "needs_attention"), actual


def claim_artifact_names(paper: dict) -> list[str]:
    """List each named result file once, in claim order."""
    claims = paper.get("claims")
    if not isinstance(claims, list):
        return []
    return list(
        dict.fromkeys(
            link["artifact"]
            for claim in claims
            if isinstance(claim, dict) and isinstance(claim.get("evidence"), list)
            for link in claim["evidence"]
            if isinstance(link, dict)
            and "url" not in link
            and isinstance(link.get("artifact"), str)
        )
    )


def read_claim_artifact(directory: Path, name: str) -> bytes:
    """Read a local result using the manuscript directory as its boundary."""
    root = Path(directory).resolve()
    relative = Path(name)
    path = (root / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(root) or path.suffix.lower() != ".json":
        raise ValueError("expected a JSON artifact inside the manuscript folder")
    return path.read_bytes()


def review_claims(paper: dict, directory: Path) -> dict:
    """Check registered claims against files inside the manuscript directory."""
    return _review_claims(
        paper, lambda name: parse_json_bytes(read_claim_artifact(directory, name), name)[0]
    )


def review_uploaded_claims(paper: dict, uploads: dict[str, bytes], *, legacy_rules=False) -> dict:
    """Resolve each manuscript artifact from its assigned upload.

    ``legacy_rules`` repeats the review of releases up to 1.10.0, which did not
    compare printed numbers, locate moved text or accept the journal-specific fields.
    """

    def load_artifact(name):
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or path.suffix.lower() != ".json":
            raise ValueError("expected a relative JSON artifact path")
        if name not in uploads:
            raise ValueError(f"Upload {name} to check this value")
        return parse_json_bytes(uploads[name], name)[0]

    return _review_claims(paper, load_artifact, legacy_rules)


def _review_claims(paper, load_artifact, legacy_rules=False):
    """A source locator still needs a human reader."""
    claims = paper.get("claims", [])
    if not isinstance(claims, list):
        return {
            "claims": [],
            "review": [],
            "issues": ["paper.claims must be a list"],
            "complete_links": False,
        }
    load_artifact = cache(load_artifact)
    results = []
    for index, claim in enumerate(claims, 1):
        claim = claim if isinstance(claim, dict) else {}
        text = claim.get("text")
        issues = []
        passage = None
        try:
            passage = claim_passage(paper, claim, legacy_rules=legacy_rules)
        except (KeyError, IndexError, ValueError) as error:
            issues.append(f"Passage: {error}")
        evidence = claim.get("evidence")
        links = []
        if not isinstance(evidence, list) or not evidence:
            issues.append("Missing supporting evidence")
        else:
            for link in evidence:
                checked = dict(link) if isinstance(link, dict) else {}
                checked.pop("observed_value", None)
                checked.pop("review_state", None)
                checked.pop("review_changes", None)
                issue_prefix = f"Evidence {len(links) + 1}: "
                status = "needs_attention"
                try:
                    status, observed = _evidence_link(link, load_artifact)
                    if status == "source_review" and "source_review" in link:
                        status = _source_review_status(checked, paper, claim, passage)
                    if status == "source_disputed":
                        issues.append(f"{issue_prefix}reviewer requested revision")
                    elif status == "needs_attention":
                        checked["observed_value"] = observed
                        issues.append(
                            f"{issue_prefix}recorded value differs from the artifact "
                            f"(found {short_repr(observed)})"
                        )
                    elif (
                        status == "matched"
                        and not legacy_rules
                        and link.get("derived") is not True
                        and _number_contradicts(observed, text)
                    ):
                        status = "needs_attention"
                        issues.append(
                            f"{issue_prefix}value {short_repr(observed)} does not appear in the "
                            'claim text; correct the text, or set "derived": true if the text '
                            "states a number computed from it"
                        )
                except (
                    KeyError,
                    IndexError,
                    ValueError,
                    TypeError,
                    OSError,
                    RuntimeError,
                    OverflowError,
                ) as error:
                    issues.append(f"{issue_prefix}{error}")
                    if status == "source_review":
                        checked["review_state"] = "invalid"
                links.append({**checked, "status": status})
        status = "matched"
        if issues:
            status = "needs_attention"
        elif any(link["status"] == "source_review" for link in links):
            status = "source_review"
        elif any(link["status"] == "source_supported" for link in links):
            status = "source_supported"
        results.append(
            {
                "index": index,
                "text": text,
                "passage": claim.get("passage"),
                "status": status,
                "issues": issues,
                "evidence": links,
            }
        )
    return {
        "claims": results,
        "review": [
            r["index"] for r in results if r["status"] in {"needs_attention", "source_review"}
        ],
        "complete_links": bool(results) and all(not r["issues"] for r in results),
    }
