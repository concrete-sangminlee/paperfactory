"""Review explicit manuscript claims against cited passages and local result files."""

from __future__ import annotations

import re
from functools import cache
from pathlib import Path
from reprlib import repr as short_repr
from urllib.parse import urlsplit

from utils.paper_io import parse_json_bytes, read_json_file, write_json_file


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


def write_result_claims(paper: dict, directory, results: dict, passages: dict) -> list[dict]:
    """Save computed results and link manuscript passages to the selected JSON pointers."""
    artifact = "analysis_results.json"
    claims = [
        {
            "passage": passage,
            "text": _pointer(paper, passage),
            "evidence": [
                {"artifact": artifact, "pointer": pointer, "value": _pointer(results, pointer)}
                for pointer in pointers
            ],
        }
        for passage, pointers in passages.items()
    ]
    write_json_file(Path(directory) / artifact, results)
    return claims


def _same_json_value(actual, expected):
    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and actual.keys() == expected.keys()
            and all(_same_json_value(actual[k], v) for k, v in expected.items())
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(_same_json_value(a, b) for a, b in zip(actual, expected, strict=True))
        )
    if isinstance(actual, bool) or isinstance(expected, bool):
        return actual is expected
    return actual == expected


def _evidence_link(link, load_artifact):
    if not isinstance(link, dict):
        raise ValueError("expected an evidence object")
    if "url" in link:
        if not isinstance(link["url"], str):
            raise ValueError("expected a source URL string")
        url = urlsplit(link["url"])
        if url.scheme not in {"https", "http"} or not url.hostname:
            raise ValueError("expected a public source URL")
        if not isinstance(link.get("locator"), str) or not link["locator"].strip():
            raise ValueError("missing page, table or source section")
        if "quote" in link and (not isinstance(link["quote"], str) or not link["quote"].strip()):
            raise ValueError("expected a nonempty source quotation")
        return "source_review", None

    actual = _pointer(load_artifact(link["artifact"]), link["pointer"])
    expected = link["value"]
    return ("matched" if _same_json_value(actual, expected) else "needs_attention"), actual


def review_claims(paper: dict, directory: Path) -> dict:
    """Check registered claims against files inside the manuscript directory."""
    root = Path(directory).resolve()

    def load_artifact(name):
        relative = Path(name)
        path = (root / relative).resolve()
        if (
            relative.is_absolute()
            or not path.is_relative_to(root)
            or path.suffix.lower() != ".json"
        ):
            raise ValueError("expected a JSON artifact inside the manuscript folder")
        return read_json_file(path)[0]

    return _review_claims(paper, load_artifact)


def review_uploaded_claims(paper: dict, uploads: dict[str, bytes]) -> dict:
    """Resolve each manuscript artifact from its assigned upload."""

    def load_artifact(name):
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or path.suffix.lower() != ".json":
            raise ValueError("expected a relative JSON artifact path")
        if name not in uploads:
            raise ValueError(f"Upload {name} to check this value")
        return parse_json_bytes(uploads[name], name)[0]

    return _review_claims(paper, load_artifact)


def _review_claims(paper, load_artifact):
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
        try:
            passage = _pointer(paper, claim.get("passage"))
            if not isinstance(text, str) or not text.strip():
                raise ValueError("missing claim text")
            if not isinstance(passage, str) or text not in passage:
                raise ValueError("claim text missing from its manuscript passage")
            if claim["passage"].split("/")[1] not in {
                "abstract",
                "sections",
                "tables",
                "figure_captions",
                "highlights",
                "title",
            }:
                raise ValueError("passage must identify manuscript content")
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
                issue_prefix = f"Evidence {len(links) + 1}: "
                try:
                    status, observed = _evidence_link(link, load_artifact)
                    if status == "needs_attention":
                        checked["observed_value"] = observed
                        issues.append(
                            f"{issue_prefix}recorded value differs from the artifact "
                            f"(found {short_repr(observed)})"
                        )
                except (
                    KeyError,
                    IndexError,
                    ValueError,
                    TypeError,
                    OSError,
                    RuntimeError,
                ) as error:
                    issues.append(f"{issue_prefix}{error}")
                    status = "needs_attention"
                links.append({**checked, "status": status})
        status = "matched"
        if issues:
            status = "needs_attention"
        elif any(link["status"] == "source_review" for link in links):
            status = "source_review"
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
        "review": [r["index"] for r in results if r["status"] != "matched"],
        "complete_links": bool(results) and all(not r["issues"] for r in results),
    }
