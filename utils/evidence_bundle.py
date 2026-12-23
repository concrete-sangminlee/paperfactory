"""Package a claim review and the inputs needed to repeat it offline."""

import json
import re
import zlib
from functools import cache
from io import BytesIO
from lzma import LZMAError
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import BinaryIO
from unicodedata import normalize
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo

from utils.claim_evidence import (
    claim_artifact_names,
    read_claim_artifact,
    review_uploaded_claims,
)
from utils.claim_ids import read_claim_ids
from utils.claim_revisions import compare_claims
from utils.evidence_diff import DEFAULT_MAX_DIFFERENCES, compare_reports, compare_saved_report
from utils.evidence_html import render_evidence_html
from utils.paper_io import parse_paper_json

DEFAULT_BUNDLE_LIMIT_MIB = 128


def _artifact_member(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if (
        path.is_absolute()
        or ".." in path.parts
        or path.suffix.lower() != ".json"
        or any(
            part.endswith((".", " "))
            or re.search(r'[<>:"\\|?*\x00-\x1f]', part)
            or re.fullmatch(r"(CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])(\..*)?", part, re.I)
            for part in path.parts
        )
    ):
        raise ValueError(f"Evidence ZIP requires a portable relative JSON path: {name!r}")
    return path


def build_evidence_zip(paper: dict, artifacts: dict[str, bytes], report: dict) -> bytes:
    """Archive a reviewed manuscript and its report from the same captured artifact bytes."""
    files = {}
    entries = {}
    for name in claim_artifact_names(paper):
        path = _artifact_member(name)
        if name not in artifacts:
            raise ValueError(f"Supply {name} to include it in the evidence ZIP.")
        for prefix in (*reversed(path.parents), path):
            key = normalize("NFC", str(prefix)).casefold()
            entry = (prefix, prefix == path)
            if entries.setdefault(key, entry) != entry:
                raise ValueError(f"Conflicting artifact paths in evidence ZIP: {name!r}")
        if path in files and files[path] != artifacts[name]:
            raise ValueError(f"Conflicting uploads for the same artifact path: {name!r}")
        files[path] = artifacts[name]

    manuscript = "paper_content.json"
    index = 1
    while manuscript in entries:
        index += 1
        manuscript = f"paper_content_{index}.json"
    command = f"paperfactory check-evidence -p inputs/{manuscript} --strict --json"
    readme = (
        "# Claim evidence review\n\n"
        "Open evidence.html to read the report offline. evidence.json contains the same findings.\n"
        "The inputs folder contains the manuscript with its saved source assessments and the "
        "local JSON files referenced by its claims. External citations link to their sources.\n\n"
        "To recheck the ZIP directly, run `paperfactory verify-bundle FILE.zip --strict` "
        "with the name of your downloaded file.\n\n"
        "Extract the entire ZIP. From the extracted folder, with PaperFactory installed, run\n\n"
        f"```sh\n{command}\n```\n\n"
        "Compare the JSON with evidence.json. A failed strict check returns exit code 1.\n"
    )
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:

        def add(member, content):
            info = ZipInfo(member)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, content, compress_type=ZIP_DEFLATED)

        add("README.md", readme)
        add(
            "manifest.json", json.dumps({"version": 1, "manuscript": f"inputs/{manuscript}"}) + "\n"
        )
        add("evidence.json", json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        add("evidence.html", render_evidence_html(paper.get("title"), report))
        add(f"inputs/{manuscript}", json.dumps(paper, indent=2, ensure_ascii=False) + "\n")
        for path, data in files.items():
            add(f"inputs/{path}", data)
    return buffer.getvalue()


def save_evidence_zip(target: Path, paper: dict, directory: Path) -> dict:
    """Check a disk snapshot, atomically save its ZIP, and return the archived report."""
    artifacts = {name: read_claim_artifact(directory, name) for name in claim_artifact_names(paper)}
    report = review_uploaded_claims(paper, artifacts)
    bundle = build_evidence_zip(paper, artifacts, report)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as staging:
        staged = Path(staging) / "evidence.zip"
        staged.write_bytes(bundle)
        staged.replace(target)
    return report


def _manuscript_member(archive: ZipFile) -> str:
    if "manifest.json" in archive.namelist():
        manifest, _ = parse_paper_json(archive.read("manifest.json"), "manifest.json")
        if type(manifest.get("version")) is not int or manifest["version"] != 1:
            raise ValueError("Unsupported evidence ZIP manifest version.")
        name = manifest.get("manuscript")
    else:
        commands = re.findall(
            r"^paperfactory check-evidence -p (\S+) --strict --json$",
            archive.read("README.md").decode("utf-8").replace("\r\n", "\n"),
            re.MULTILINE,
        )
        name = commands[0] if len(commands) == 1 else None
    if not isinstance(name, str) or not re.fullmatch(
        r"inputs/paper_content(?:_[0-9]+)?\.json", name
    ):
        raise ValueError("Could not identify the manuscript in the evidence ZIP.")
    return name


def verify_evidence_zip(
    source: Path | BinaryIO,
    *,
    max_mib: int = DEFAULT_BUNDLE_LIMIT_MIB,
    max_differences: int = DEFAULT_MAX_DIFFERENCES,
) -> dict:
    """Recheck the enclosed inputs in memory and compare the two archived reports.

    A ZIP whose saved report follows the rules of releases up to 1.10.0 is rechecked with
    those rules, and the result then has ``legacy_rules: True``.
    """
    if max_differences < 0:
        raise ValueError("The number of differences to show must be zero or greater.")
    try:
        with ZipFile(source) as archive:
            members = archive.infolist()
            if len(members) != len(set(archive.namelist())):
                raise ValueError("The evidence ZIP contains duplicate member names.")
            if max_mib < 1:
                raise ValueError("The uncompressed size limit must be at least 1 MiB.")
            if sum(m.file_size for m in members) > max_mib * 1024 * 1024:
                raise ValueError(f"Evidence ZIP exceeds {max_mib} MiB of uncompressed data.")
            manuscript = _manuscript_member(archive)
            paper, _ = parse_paper_json(archive.read(manuscript), manuscript)
            read_member = cache(archive.read)
            artifacts = {
                name: read_member(f"inputs/{_artifact_member(name)}")
                for name in claim_artifact_names(paper)
            }
            report = review_uploaded_claims(paper, artifacts)
            saved = archive.read("evidence.json")
            diff = compare_saved_report(saved, report, max_differences)
            legacy_rules = False
            if diff["total"]:
                earlier = review_uploaded_claims(paper, artifacts, legacy_rules=True)
                if compare_saved_report(saved, earlier, 0)["total"] == 0:
                    legacy_rules = True
                    report, diff = earlier, {"total": 0, "changes": []}
            html = render_evidence_html(paper.get("title"), report).encode("utf-8")
            comparisons = {
                "evidence.json": diff["total"] == 0,
                "evidence.html": archive.read("evidence.html") == html,
            }
    except KeyError as error:
        raise ValueError(f"Missing evidence ZIP member: {error}") from None
    except (BadZipFile, RuntimeError, EOFError, zlib.error, LZMAError) as error:
        raise ValueError(f"Could not read evidence ZIP: {error}") from None
    result = {
        "manuscript": manuscript,
        "reports_match": comparisons,
        "json_diff": diff,
        "report": report,
    }
    if legacy_rules:
        result["legacy_rules"] = True
    raw_claims = paper.get("claims")
    if isinstance(raw_claims, list):
        ids, warnings = read_claim_ids(raw_claims)
        if any(ids):
            result["claim_ids"] = ids
        if warnings:
            result["claim_id_warnings"] = warnings
    return result


def compare_verified_bundles(
    before: dict,
    after: dict,
    *,
    max_differences=DEFAULT_MAX_DIFFERENCES,
    include_report_fields=True,
):
    """Compare fresh claim findings from two verify_evidence_zip results."""
    comparison = {}
    for side, result in (("before", before), ("after", after)):
        report = result["report"]
        comparison[side] = {
            "manuscript": result["manuscript"],
            "claim_count": len(report["claims"]),
            "complete_links": report["complete_links"],
            "reports_match": result["reports_match"],
        }
        if "claim_id_warnings" in result:
            comparison[side]["claim_id_warnings"] = result["claim_id_warnings"]
    comparison["claim_diff"] = compare_claims(
        before["report"]["claims"],
        after["report"]["claims"],
        max_differences,
        before_ids=before.get("claim_ids"),
        after_ids=after.get("claim_ids"),
    )
    comparison["report_diff"] = compare_reports(
        before["report"], after["report"], max_differences if include_report_fields else 0
    )
    return comparison
