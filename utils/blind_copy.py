"""Author-blinded copy of a manuscript for venues with anonymous review."""

from __future__ import annotations

import copy
import re
import warnings

from utils.manuscript_model import author_block
from utils.quality_checker import authors_text, has_ai_declaration, normalize_heading

ANONYMOUS_AUTHORS = "Anonymous Author(s)"

_IDENTITY_FIELDS = (
    "affiliations",
    "authors_en",
    "acknowledgments",
    "acknowledgements",
    "funding",
    "credit_statement",
    "credit_author_statement",
    "author_contributions",
    "author_bios",
    "biographies",
    "author_biographies",
    "author_agreement",
    "corresponding_author",
    "cover_letter_declaration",
    "cover_letter_novelty",
)
_IDENTITY_HEADING_RE = re.compile(
    r"acknowledg|^funding( (statement|information|sources?))?$|^credit( author| statement|$)"
    r"|author(s['’]?|['’]s)? contributions?|biograph"
    r"|^about the authors?|감사의 ?글|^사사$|저자 ?기여|저자 ?소개|연구비"
)
_UNSCANNED_FIELDS = {
    "claims",
    "references",
    "reference_records",
    "figures",
    "graphical_abstract",
    "ai_generated_figures",
}
_INSTITUTION_RE = re.compile(
    r"(?i:universit|institut|college|laborator|대학교|연구[원소])|^[A-Z]{4,}$"
)
_SELF_IDENTIFYING_RE = re.compile(
    r"\b(?:our|my|the authors['’]) (?:own )?(?:previous|earlier|prior|recent|past|preceding) "
    r"(?:\w+ )?(?:work|works|study|studies|paper|papers|article|research|publications?|results)\b"
    r"|\bwe (?:have )?(?:previously|earlier) \w+"
    r"|\b(?:previously|earlier) \w+ by (?:us|the (?:present )?authors)\b"
    r"|\b(?:at|in|by) our (?:own )?(?:laboratory|lab|university|institute|department|group)\b"
    r"|(?:저자들?의|본 연구[팀실]의) ?(?:선행|이전|기존) ?연구|본 연구[팀실]"
    r"|\b(?:github|gitlab|huggingface|bitbucket)\.(?:com|co|org)/[\w./-]+"
    r"|\borcid\.org/[\dX-]+"
    r"|[\w.+-]+@[\w-]+\.[\w.-]*\w",
    re.I,
)


def _without_identity_sections(sections):
    if not isinstance(sections, (list, tuple)):
        return sections
    kept = []
    for section in sections:
        if isinstance(section, dict):
            if _IDENTITY_HEADING_RE.search(normalize_heading(section.get("heading"))):
                continue
            if "subsections" in section:
                section["subsections"] = _without_identity_sections(section["subsections"])
        kept.append(section)
    return kept


def _identities(paper: dict) -> list[str]:
    """Full author names and institutions; bare surnames also occur in normal citations."""
    english = paper.get("english") if isinstance(paper.get("english"), dict) else {}
    sources = [paper.get("authors"), paper.get("authors_en"), english.get("authors")]
    names = re.split(r"[,;&]|\band\b", "; ".join(authors_text(s) for s in sources))
    found = [n.strip() for n in names if " " in n.strip() or re.search("[가-힣]{2}", n)]
    for source in sources:
        for affiliation in author_block(source, paper.get("affiliations")).affiliations:
            parts = [part.strip() for part in re.split("[,;]", affiliation)]
            found += [part for part in parts if _INSTITUTION_RE.search(part)]
    return list(dict.fromkeys(found))


def _texts(value, where: str):
    if isinstance(value, str):
        yield where, value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _texts(item, f"{where}.{key}")
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            yield from _texts(item, f"{where}[{i}]")


def blind_copy(paper_content: dict) -> dict:
    """Return a copy without authors, affiliations, acknowledgments, funding and CRediT.

    Sections under such headings are dropped as well.  The prose is not rewritten:
    a ``UserWarning`` names each author name, institution, e-mail address,
    repository URL or self-identifying phrase that is still in the text.
    The reference list is not searched, because venues ask authors to keep
    self-citations in the third person.
    """
    blind = copy.deepcopy(paper_content)
    for name in _IDENTITY_FIELDS:
        blind.pop(name, None)
    blind["authors"] = ANONYMOUS_AUTHORS
    if isinstance(blind.get("english"), dict):
        for name in ("authors", *_IDENTITY_FIELDS):
            blind["english"].pop(name, None)
    if "sections" in blind:
        blind["sections"] = _without_identity_sections(blind["sections"])

    if has_ai_declaration(paper_content) and not has_ai_declaration(blind):
        warnings.warn(
            "the generative-AI disclosure was in the removed acknowledgments; "
            "put it in 'ai_declaration' to keep it",
            stacklevel=2,
        )
    identities = [
        re.compile(rf"(?<![A-Za-z]){re.escape(name)}(?![A-Za-z])", re.I)
        for name in _identities(paper_content)
    ]
    for field, value in blind.items():
        if field in _UNSCANNED_FIELDS or field.startswith("_"):
            continue
        for where, text in _texts(value, field):
            matches = [m for pattern in identities for m in pattern.finditer(text)]
            matches += _SELF_IDENTIFYING_RE.finditer(text)
            for found in dict.fromkeys(m.group() for m in matches):
                warnings.warn(f"{where} may identify the authors: '{found}'", stacklevel=2)
    return blind
