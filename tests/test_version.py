"""The release version is written in four places; keep them identical."""

import os
import re

import cli

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read(name):
    with open(os.path.join(ROOT, name), encoding="utf-8") as f:
        return f.read()


def _pyproject_version():
    match = re.search(r'^version\s*=\s*"([^"]+)"', _read("pyproject.toml"), re.MULTILINE)
    assert match, "pyproject.toml has no static version"
    return match.group(1)


def test_cli_version_matches_pyproject():
    assert cli.__version__ == _pyproject_version()


def test_citation_version_matches_pyproject():
    match = re.search(r"^version:\s*['\"]?([^'\"\s]+)", _read("CITATION.cff"), re.MULTILINE)
    assert match and match.group(1) == _pyproject_version()


def test_changelog_has_a_section_for_the_version():
    assert f"## [{_pyproject_version()}]" in _read("CHANGELOG.md")
