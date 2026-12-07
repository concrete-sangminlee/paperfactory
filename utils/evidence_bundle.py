"""Package a claim review and the inputs needed to repeat it offline."""

import json
import re
from io import BytesIO
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from unicodedata import normalize
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from utils.claim_evidence import claim_artifact_names, read_claim_artifact, review_uploaded_claims
from utils.evidence_html import render_evidence_html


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
    # Track directories too: a path that is a file on one link cannot parent another.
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
        "Extract the entire ZIP. From the extracted folder, with PaperFactory installed, run\n\n"
        f"```sh\n{command}\n```\n\n"
        "Compare the JSON with evidence.json. A failed strict check returns exit code 1.\n"
    )
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:

        def add(member, content):
            # Fixed metadata makes a second export of the same inputs byte-identical.
            info = ZipInfo(member)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, content, compress_type=ZIP_DEFLATED)

        add("README.md", readme)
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
