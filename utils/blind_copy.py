"""Author-blinded copy of a manuscript for venues with anonymous review."""

from __future__ import annotations

import copy
import os
import re
import shutil
import warnings

from utils.figure_utils import VECTOR_FORMATS, raster_twin
from utils.manuscript_model import author_block
from utils.quality_checker import authors_text, has_ai_declaration, normalize_heading
from utils.reference_model import full_name_authors, parse_authors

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
_AUTHORS_WORD = r"authors?(?:['’]s?)?"
_IDENTITY_TITLE = (
    r"(?:acknowledge?ments?(?: of (?:financial )?support)?"
    r"|(?:(?:disclosure|declaration) of |research )?funding"
    r"(?: statement| information| sources?| support)?"
    r"|(?:financial|grant) support(?: statement)?|contributions? of (?:the )?authors|vitae"
    r"|credit(?: author(?:ship)?)?(?: contributions?)?(?: statement)?"
    rf"|{_AUTHORS_WORD} contributions?(?: statement)?|{_AUTHORS_WORD} (?:information|details)"
    rf"|(?:{_AUTHORS_WORD} )?biograph(?:y|ies)|about the authors?"
    r"|orcid(?: ids?)?|corresponding authors?"
    r"|감사의 ?글|사사|저자(?:별)? ?기여도?|저자 ?(?:소개|정보)|교신 ?저자|연구비(?: ?지원)?)"
)
_IDENTITY_HEADING_RE = re.compile(
    rf"{_IDENTITY_TITLE}(?:(?: and | / |, | ?및 ?| ?\(){_IDENTITY_TITLE}\)?)*"
)
_IDENTITY_WORD_RE = re.compile(
    r"acknowledge?ment|biograph|^credit (?:author|statement)|author(?:s['’]?|['’]s)? contributions?"
    r"|감사의 ?글|저자 ?기여|저자 ?소개|연구비"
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
    r"|\b[\w-]+\.github\.io\b[\w./-]*"
    r"|\borcid\.org/[\dX-]+|\b\d{4}-\d{4}-\d{4}-\d{3}[\dX]\b"
    r"|[\w.+-]+@[\w-]+\.[\w.-]*\w",
    re.I,
)


def _without_identity_sections(sections):
    if not isinstance(sections, (list, tuple)):
        return sections
    kept = []
    for section in sections:
        if isinstance(section, dict):
            heading = normalize_heading(section.get("heading"))
            if _IDENTITY_HEADING_RE.fullmatch(heading):
                warnings.warn(f"removed the section '{section['heading']}'", stacklevel=4)
                continue
            if _IDENTITY_WORD_RE.search(heading):
                warnings.warn(
                    f"kept the section '{section['heading']}'; "
                    "remove it if it identifies the authors",
                    stacklevel=4,
                )
            if "subsections" in section:
                section["subsections"] = _without_identity_sections(section["subsections"])
        kept.append(section)
    return kept


def _author_sources(paper: dict) -> list:
    english = paper.get("english") if isinstance(paper.get("english"), dict) else {}
    return [paper.get("authors"), paper.get("authors_en"), english.get("authors")]


def _plain_names(authors) -> str:
    """Author names without affiliation marks and titles."""
    text = re.sub(r"\^\{[^}]*\}|[¹²³⁰-⁹*†‡§]|(?<=[a-z])\d+\b", "", authors_text(authors))
    text = re.sub(r"\b(?:Dr|Prof|Mr|Mrs|Ms)\.\s+", "", text)
    return re.sub(r"(?<=\w\w)\s+[a-z](?=\s*(?:[,;]|$))", "", text)


def _identities(paper: dict) -> list[str]:
    """Full author names and institutions; bare surnames also occur in normal citations."""
    sources = _author_sources(paper)
    names = re.split(r"[,;&]|\band\b", "; ".join(_plain_names(s) for s in sources))
    found = [n.strip() for n in names if " " in n.strip() or re.search("[가-힣]{2}", n)]
    for source in sources:
        for affiliation in author_block(source, paper.get("affiliations")).affiliations:
            parts = [part.strip() for part in re.split("[,;]", affiliation)]
            found += [part for part in parts if _INSTITUTION_RE.search(part)]
    return list(dict.fromkeys(found))


def _people(paper: dict) -> dict[tuple[str, str], None]:
    """``(given, family)`` of every author whose name can be split."""
    people = {}
    for source in _author_sources(paper):
        for entry in source if isinstance(source, (list, tuple)) else [source]:
            text = _plain_names([entry])
            for name in re.split(r";|\band\b", text):
                if m := re.fullmatch(
                    r"\s*([A-Z][\w'’-]+),\s*([A-Z][\w-]+(?: [A-Z][\w.-]*)?)\s*", name
                ):
                    people[m[2], m[1]] = None
            for name in [text, *re.split(r"[,;&]|\band\b", text)]:
                parsed = full_name_authors(name) or parse_authors(name)
                for author in parsed[0] if parsed else ():
                    if author.given and author.family:
                        people[author.given, author.family] = None
                if parsed and name == text:
                    break
    return people


def _name_parts(given: str) -> list[str]:
    """'SangMin', 'Sang-Min' -> ['sang', 'min']; 'S.M.', 'SM' -> ['s', 'm']."""
    given = re.sub(
        r"\b[^\W\d_]{2,3}\b", lambda m: " ".join(m[0]) if m[0].isupper() else m[0], given
    )
    given = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", given)
    return [part.casefold() for part in re.findall(r"[^\W\d_]+", given)]


def _same_given_name(typed: str, given: str, before_family: bool) -> bool:
    """Whether *typed* is a spelling or an abbreviation of an author's *given* name."""
    if not typed[:1].isupper():
        return False
    parts, known = _name_parts(typed), _name_parts(given)
    if "".join(parts) == "".join(known):
        return True
    if len(parts[0]) > 1:
        return parts[0] == known[0] or (before_family and [part[0] for part in parts] == known)
    letters = iter("".join(known))
    return parts[0] == known[0][0] and all(part in letters for part in parts)


_GIVEN = r"[^\W\d_]+(?!\w)"


def _name_mentions(text: str, people):
    """Author names in other forms: 'S.M. Lee', 'Sang Min Lee', 'Lee, S.M.', 'Lee SM'."""
    for given, family in people:
        surname = re.escape(family).replace("'", "['’]")
        for match in re.finditer(rf"(?<!\w)(?:{surname}|{surname.upper()})(?!\w)", text):
            head = text[max(0, match.start() - 60) : match.start()]
            before = re.search(rf"(?:(?<!\w){_GIVEN}[.\s-]+){{1,4}}$", head)
            words = list(re.finditer(_GIVEN, before.group())) if before else []
            for word in words:
                typed = before.group()[word.start() :]
                if _same_given_name(typed, given, True):
                    yield typed + match.group()
                    break
            after = re.match(rf",?\s+((?:{_GIVEN}[.\s-]*){{1,4}})", text[match.end() :])
            words = list(re.finditer(rf"{_GIVEN}\.?", after.group(1))) if after else []
            for word in reversed(words):
                if _same_given_name(after.group(1)[: word.end()], given, False):
                    yield match.group() + after.group()[: after.start(1) + word.end()]
                    break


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

    Sections under such headings are dropped as well, each with a ``UserWarning``.
    The prose is not rewritten: a ``UserWarning`` names each author name (also as
    initials), institution, e-mail address, ORCID iD, repository URL or
    self-identifying phrase that is still in the text.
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
    people = _people(paper_content)
    for field, value in blind.items():
        if field in _UNSCANNED_FIELDS or field.startswith("_"):
            continue
        for where, text in _texts(value, field):
            matches = [m.group() for pattern in identities for m in pattern.finditer(text)]
            matches += _name_mentions(text, people)
            matches += [m.group() for m in _SELF_IDENTIFYING_RE.finditer(text)]
            for found in dict.fromkeys(matches):
                warnings.warn(f"{where} may identify the authors: '{found}'", stacklevel=2)
    return blind


def _copy_without_metadata(path: str, target: str) -> None:
    """Re-save an image from its pixels; vector and unreadable files are copied as they are."""
    from PIL import Image, ImageOps

    vector = os.path.splitext(path)[1].lower().lstrip(".") in VECTOR_FORMATS
    try:
        if vector:
            raise ValueError("vector file")
        with Image.open(path) as source:
            options = {"dpi": source.info["dpi"]} if source.info.get("dpi") else {}
            if source.format == "JPEG":
                options |= {"quality": 95, "subsampling": 0}
            elif source.format == "TIFF":
                options["compression"] = "tiff_lzw"
            image = ImageOps.exif_transpose(source).copy()
            image.info = {
                k: v for k, v in image.info.items() if k in ("transparency", "icc_profile")
            }
            image.save(target, **options)
    except Exception:
        shutil.copyfile(path, target)
        warnings.warn(
            f"the metadata of {os.path.basename(path)} could not be removed from the review copy; "
            "check that it does not name the authors",
            stacklevel=4,
        )


def review_figures(paper_content: dict, figures, output_dir: str):
    """Figure files to export: neutral copies for a :func:`blind_copy`, else *figures*.

    The copies are ``<output_dir>/blinded_figures/figure_<n>``, without the original
    file name, PNG text and EXIF, which Word and LaTeX exports would otherwise carry.
    """
    if not figures or paper_content.get("authors") != ANONYMOUS_AUTHORS:
        return figures
    folder = os.path.abspath(os.path.join(output_dir, "blinded_figures"))
    os.makedirs(folder, exist_ok=True)
    copies = []
    for n, path in enumerate([figures] if isinstance(figures, (str, os.PathLike)) else figures, 1):
        path = os.path.abspath(path) if path else ""
        if not path or os.path.dirname(path) == folder:
            copies.append(path or None)
            continue
        stem = os.path.join(folder, f"figure_{n}")
        if os.path.isfile(stem + ".png"):
            os.remove(stem + ".png")
        copies.append(stem + os.path.splitext(path)[1].lower())
        for source in {path, raster_twin(path)} if os.path.isfile(path) else ():
            _copy_without_metadata(source, stem + os.path.splitext(source)[1].lower())
    return copies
