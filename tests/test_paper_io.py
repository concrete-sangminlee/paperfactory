"""Tests for utils/paper_io.py — tolerant paper JSON decoding (cli-09 / sec-07)."""

import json

import pytest

from utils.paper_io import (
    PaperFileError,
    load_paper_json,
    parse_json_bytes,
    parse_paper_json,
    read_json_file,
    write_json_file,
)

PAPER = {"title": "풍압 예측 — σ 분포", "references": ["[1] A. Kim, Wind (2024)."]}


@pytest.mark.parametrize(
    "encoding,expected",
    [
        ("utf-8", "utf-8"),
        ("utf-8-sig", "utf-8"),
        ("utf-16", "utf-16"),
        ("utf-16-le", None),  # no BOM: not detectable, must not be mis-read silently
    ],
)
def test_encodings(encoding, expected):
    data = json.dumps(PAPER, ensure_ascii=False).encode(encoding)
    if expected is None:
        with pytest.raises(PaperFileError):
            parse_paper_json(data)
        return
    paper, used = parse_paper_json(data)
    assert paper == PAPER and used == expected


def test_cp949_fallback():
    paper = {"title": "풍압 예측", "abstract": "한국어 초록"}
    data = json.dumps(paper, ensure_ascii=False).encode("cp949")
    assert parse_paper_json(data) == (paper, "cp949")


def test_text_with_bom_character():
    paper, used = parse_paper_json("﻿" + json.dumps(PAPER))
    assert paper == PAPER and used == "text"


@pytest.mark.parametrize(
    "data,message",
    [
        (b"PK\x03\x04rest", ".docx"),
        (b"%PDF-1.7", "PDF"),
        (b"{not json", "Invalid JSON"),
        (b"[1, 2]", "JSON object"),
    ],
)
def test_errors_are_user_facing(data, message):
    with pytest.raises(PaperFileError, match=message):
        parse_paper_json(data, "paper.json")


def test_parse_json_bytes_allows_any_value():
    assert parse_json_bytes(b"[1, 2]") == ([1, 2], "utf-8")


def test_file_round_trip(tmp_path):
    path = write_json_file(tmp_path / "sub" / "p.json", PAPER)
    assert load_paper_json(path) == (PAPER, "utf-8")
    assert read_json_file(path)[0] == PAPER
    assert not [p for p in (tmp_path / "sub").iterdir() if p.name.startswith(".tmp-")]


def test_missing_file_is_an_os_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_paper_json(tmp_path / "missing.json")
