"""Read paper_content JSON robustly, shared by the CLI and the web UI.

JSON written on Windows is often not plain UTF-8: Notepad and PowerShell add
a UTF-8 byte-order mark, PowerShell 5.1 redirection writes UTF-16, and Korean
"ANSI" editors save CP949.  :func:`parse_json_bytes` accepts all of these and
reports the encoding it used, and :func:`load_paper_json` adds the
"must be a JSON object" check every paper command needs.

All problems raise :class:`PaperFileError` (a ``ValueError``) with a message
that can be shown to the user as-is.
"""

from __future__ import annotations

import codecs
import json
import os
import shutil
import uuid

from utils.guidelines import PROJECT_ROOT

FALLBACK_ENCODINGS = ("utf-8-sig", "cp949")


def outputs_root(project_root: str = PROJECT_ROOT) -> str:
    """``outputs/`` of a repository checkout, else of the current folder.

    An installed wheel has no ``pyproject.toml`` beside its packages; writing next
    to them would put the user's runs and manuscripts inside site-packages.
    """
    checkout = os.path.isfile(os.path.join(project_root, "pyproject.toml"))
    return os.path.join(project_root if checkout else os.getcwd(), "outputs")


OUTPUTS_ROOT = outputs_root()
DEFAULT_PAPERS_DIR = os.path.join(OUTPUTS_ROOT, "papers")

_NOT_JSON_SIGNATURES = (
    (b"PK\x03\x04", "a .docx/.zip file"),
    (b"%PDF", "a PDF file"),
    (b"{\\rtf", "an RTF file"),
)


class PaperFileError(ValueError):
    """The input cannot be read as the expected JSON document."""


def decode_json_bytes(data: bytes, source: str = "input") -> tuple[str, str]:
    """Decode *data* to text; return ``(text, encoding)``.

    Accepts UTF-8 with or without BOM, UTF-16 with BOM and CP949.
    """
    for signature, kind in _NOT_JSON_SIGNATURES:
        if data.startswith(signature):
            raise PaperFileError(
                f"{source} is {kind}, not JSON. Save paper_content as a .json file "
                "(e.g. json.dump(paper_content, f, ensure_ascii=False))."
            )
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        try:
            return data.decode("utf-16"), "utf-16"
        except UnicodeDecodeError as e:
            raise PaperFileError(f"{source} is not valid UTF-16 text: {e}") from None
    for encoding in FALLBACK_ENCODINGS:
        try:
            return data.decode(encoding), "utf-8" if encoding == "utf-8-sig" else encoding
        except UnicodeDecodeError:
            continue
    raise PaperFileError(
        f"{source} is not UTF-8, UTF-16 or CP949 text; save the JSON file as UTF-8."
    )


def parse_json_bytes(data: bytes | str, source: str = "input") -> tuple[object, str]:
    """Parse JSON from bytes (any supported encoding) or text; return ``(value, encoding)``.

    For text input the encoding is reported as ``"text"`` and a leading BOM
    character (left by some copy/paste paths) is ignored.
    """
    if isinstance(data, str):
        text, encoding = data.lstrip("﻿"), "text"
    else:
        text, encoding = decode_json_bytes(bytes(data), source)
    try:
        return json.loads(text), encoding
    except json.JSONDecodeError as e:
        raise PaperFileError(f"Invalid JSON in {source}: {e}") from None


def parse_paper_json(data: bytes | str, source: str = "input") -> tuple[dict, str]:
    """Like :func:`parse_json_bytes` but require a JSON object (a paper_content dict)."""
    paper, encoding = parse_json_bytes(data, source)
    if not isinstance(paper, dict):
        raise PaperFileError(f"{source} must contain a JSON object (paper_content dict)")
    return paper, encoding


def read_json_file(path: str | os.PathLike) -> tuple[object, str]:
    """Read and parse a JSON file of any supported encoding; return ``(value, encoding)``.

    Raises ``OSError`` (e.g. ``FileNotFoundError``) for I/O problems and
    :class:`PaperFileError` for undecodable or invalid content.
    """
    with open(path, "rb") as f:
        data = f.read()
    return parse_json_bytes(data, source=os.fspath(path))


def load_paper_json(path: str | os.PathLike) -> tuple[dict, str]:
    """Read a paper_content JSON file; return ``(paper, encoding)``."""
    with open(path, "rb") as f:
        data = f.read()
    return parse_paper_json(data, source=os.fspath(path))


def write_json_file(path: str | os.PathLike, value, default=None) -> str:
    """Write *value* as UTF-8 JSON atomically (temp file + rename); return the path.

    An existing file keeps its permissions and a new one follows the umask.
    *default* is passed to :func:`json.dump`.
    """
    path = os.fspath(path)
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    tmp = os.path.join(directory, f".tmp-{uuid.uuid4().hex}.json")
    try:
        with open(tmp, "x", encoding="utf-8") as f:
            json.dump(value, f, indent=2, ensure_ascii=False, default=default)
            f.write("\n")
        if os.path.exists(path):
            shutil.copymode(path, tmp)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    return path
