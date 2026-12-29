"""The venue's own LaTeX class: page geometry, preamble and front matter.

A conference guideline names its class in ``formatting.latex``::

    {"class": "acmart", "options": ["acmsmall", "screen"],
     "review": ["review", "anonymous"], "journal": "PACMPL"}

``review`` options are added for an author-blinded copy only, ``preamble`` holds extra lines
the call asks for.  A venue whose style file no TeX distribution ships also names ``package``
(with ``package_review`` options), its ``download`` address and ``text_block_in`` (width,
height and column gap in inches): the document loads the style when it lies next to the
``.tex`` and otherwise falls back to that page geometry, so the same file compiles either way.
"""

from __future__ import annotations

from dataclasses import dataclass

from utils.manuscript_model import float_rules

_POINTS = 72.27
_LAYOUTS = {
    "sigconf": (9.0, 241.1, 506.3, 650.0),
    "sigplan": (10.0, 241.1, 506.3, 650.0),
    "acmtog": (9.0, 241.1, 506.3, 650.0),
    "acmsmall": (10.0, 395.8, 395.8, 571.0),
    "manuscript": (9.0, 395.8, 395.8, 571.0),
    "IEEEtran": (10.0, 252.0, 516.0, 694.0),
    "llncs": (10.0, 347.1, 347.1, 549.0),
}
_WORD_DENSITY = {"acmart": 146, "IEEEtran": 137, "llncs": 119, "article": 128}
_TABLE_SIZE = {"IEEEtran": 8.0, "llncs": 9.0}
_WIDE_FIGURE = 1.35
_RUNNING_TITLE = "a running title of at most 75 characters ('short_title')"


@dataclass(frozen=True)
class VenueClass:
    """A resolved ``formatting.latex`` entry; lengths are TeX points."""

    name: str
    size: float
    column: float
    text: float
    height: float
    options: tuple = ()
    journal: str = ""
    preamble: tuple = ()
    package: str = ""
    package_options: tuple = ()
    download: str = ""

    @property
    def two_column(self) -> bool:
        return self.column < self.text

    @property
    def heading_levels(self) -> int:
        """Heading commands of the class: IEEEtran and llncs have no ``\\subparagraph``."""
        return 4 if self.name in ("IEEEtran", "llncs") else 5

    @property
    def numbered_levels(self) -> int:
        """Heading levels the class numbers, so that ``\\ref`` prints the outline number."""
        return 2 if self.name == "llncs" else 3

    @property
    def table_size(self) -> float:
        """The font size the class sets in tables."""
        return _TABLE_SIZE.get(self.name, self.size)

    @property
    def words_per_page(self) -> float:
        """Words on a full page of text, fitted to compiled papers in each class."""
        area = (1 + self.two_column) * self.column * self.height / _POINTS**2
        return _WORD_DENSITY[self.name] * area / self.size

    def figure_width(self, inches: float | None) -> tuple[bool, float]:
        """``(spans both columns, printed width)`` of a figure *inches* wide by itself."""
        natural = inches * _POINTS if inches else self.column
        wide = self.two_column and natural > _WIDE_FIGURE * self.column
        return wide, min(natural, self.text if wide else self.column)


def venue_class(guideline: dict, blind: bool = False) -> VenueClass | None:
    """The class of ``formatting.latex``, or None when the guideline names none."""
    data = (guideline.get("formatting") or {}).get("latex")
    if not data:
        return None
    name, options = data["class"], [*data.get("options", ())]
    if "text_block_in" in data:
        width, height, gap = (inches * _POINTS for inches in data["text_block_in"])
        page = (10.0, (width - gap) / 2 if gap else width, width, height)
    else:
        page = _LAYOUTS[next((o for o in options if o in _LAYOUTS), name)]
    size = next((float(o[:-2]) for o in options if o in ("9pt", "10pt", "11pt")), page[0])
    return VenueClass(
        name,
        size,
        *page[1:],
        options=(*options, *(data.get("review", ()) if blind else ())),
        journal=data.get("journal", ""),
        preamble=tuple(data.get("preamble", ())),
        package=data.get("package", ""),
        package_options=tuple(data.get("package_review", ()) if blind else ()),
        download=data.get("download", ""),
    )


def page_layout(guideline: dict) -> VenueClass | None:
    """The page of :func:`venue_class`, or an ordinary 9/10-pt two-column page.

    None when neither is known, or when the venue prints figures on pages of their own.
    """
    formatting = guideline.get("formatting") or {}
    if not float_rules(guideline)["near_citation"]:
        return None
    if known := venue_class(guideline):
        return known
    size = formatting.get("font_size")
    if size in (9, 10) and str(formatting.get("layout")).startswith("two-column"):
        return VenueClass("article", size, 240.0, 504.0, 648.0)
    return None


def _command(name: str, options, argument: str) -> str:
    chosen = f"[{','.join(options)}]" if options else ""
    return f"\\{name}{chosen}{{{argument}}}"


def preamble(venue: VenueClass, author_year: bool, kotex: bool) -> list[str]:
    """``\\documentclass`` and the packages the class does not load itself."""
    lines = [_command("documentclass", venue.options, venue.name)]
    if venue.name != "acmart":
        lines += [r"\usepackage[T1]{fontenc}", r"\usepackage[utf8]{inputenc}"]
        lines += [r"\usepackage{amsmath}", r"\usepackage{graphicx}", r"\usepackage{booktabs}"]
    if venue.package:
        fallback = _fallback(venue)
        lines += [
            f"\\IfFileExists{{{venue.package}.sty}}",
            f"  {{{_command('usepackage', venue.package_options, venue.package)}}}",
            f"  {{\\typeout{{{style_missing(venue)}}}%",
            *([f"   {fallback}%"] if fallback else []),
            "  }",
        ]
    if venue.name == "article":
        lines.append(r"\usepackage{times}")
    if kotex:
        lines.append(r"\usepackage{kotex}")
    lines += [r"\ifdefined\Bbbk\else\usepackage{amssymb}\fi", r"\usepackage{array}"]
    if not venue.two_column:
        lines.append(r"\usepackage{longtable}")
    if venue.name == "article":
        natbib = "round" if author_year else "numbers,sort&compress"
        lines += [
            f"\\makeatletter\\@ifpackageloaded{{natbib}}{{}}{{\\@ifpackageloaded{{cite}}{{}}"
            f"{{\\usepackage[{natbib}]{{natbib}}}}}}\\makeatother"
        ]
        if not author_year:
            style = r"\setcitestyle{numbers,square,comma,sort&compress}"
            lines.append(f"\\ifdefined\\setcitestyle{style}\\fi")
    elif venue.name != "acmart":
        lines.append(r"\usepackage{cite}")
    elif author_year:
        lines.append(r"\citestyle{acmauthoryear}")
    lines.append(r"\usepackage{xurl}")
    lines.append(
        r"\makeatletter\@ifpackageloaded{hyperref}{}{\usepackage[hidelinks]{hyperref}}\makeatother"
    )
    return [*lines, r"\urlstyle{same}", *venue.preamble]


def style_missing(venue: VenueClass) -> str:
    """The line that names the style file to fetch."""
    return (
        f"{venue.package}.sty is not next to the .tex: the layout is approximate until you "
        f"put it there ({venue.download})"
    )


def _fallback(venue: VenueClass) -> str:
    """Page geometry of an ``article`` venue without its style file."""
    if venue.name != "article":
        return ""
    paper = "a4paper" if "a4paper" in venue.options else "letterpaper"
    gap = f",columnsep={venue.text - 2 * venue.column:.1f}pt" if venue.two_column else ""
    block = f"textwidth={venue.text:.1f}pt,textheight={venue.height:.1f}pt{gap}"
    return f"\\usepackage[{paper},{block},centering]{{geometry}}"


def _short_authors(names: list[str]) -> str:
    surnames = [name.split()[-1] for name in names]
    return f"{surnames[0]} et al." if len(surnames) > 2 else " and ".join(surnames)


def _acm_affiliation(text: str, esc) -> str:
    """Institution, city and country of "Dept., University, City, Country"; acmart stops
    without a country, so a missing one becomes an empty group."""
    parts = [part.strip() for part in text.split(",") if part.strip()]
    country = esc(parts.pop()) if len(parts) > 1 else "{}"
    city = f"\\city{{{esc(parts.pop())}}}" if len(parts) > 1 else ""
    institution = f"\\institution{{{esc(', '.join(parts))}}}"
    return f"\\affiliation{{{institution}{city}\\country{{{country}}}}}"


def _acm_front(venue, front, esc) -> tuple[list[str], list[str]]:
    block, facts = front["authors"], []
    if venue.journal:
        lines = [f"\\acmJournal{{{venue.journal}}}"]
        facts.append(r"\acmVolume, \acmNumber, \acmArticle, \acmYear and \acmMonth")
    elif "nonacm" in venue.options:
        lines = []
    else:
        lines = [
            f"\\acmConference[{esc(front['venue_short'])}]{{{esc(front['venue'])}}}"
            "{Month DD--DD, YYYY}{City, Country}"
        ]
        facts.append(r"the date and place in \acmConference, and \acmYear")
    short = [f"{{{front['short']}}}"] if front["short"] else []
    lines.append(_command("title", short, front["title"]))
    people = block.authors if block.structured else []
    if not people:
        lines.append(f"\\author{{{esc(block.plain)}}}")
        lines += [_acm_affiliation(a, esc) for a in block.affiliations or [""]]
    for author in people:
        lines.append(f"\\author{{{esc(author.name)}}}")
        if author.corresponding:
            lines.append(r"\authornote{Corresponding author.}")
        if author.orcid:
            lines.append(f"\\orcid{{{author.orcid}}}")
        places = [block.affiliations[i - 1] for i in author.affiliations] or [""]
        lines += [_acm_affiliation(place, esc) for place in places]
        if author.email:
            lines.append(f"\\email{{{esc(author.email)}}}")
    if len(block.names) > 2:
        lines.append(f"\\renewcommand{{\\shortauthors}}{{{esc(_short_authors(block.names))}}}")
    if not any(option.startswith("anonymous") for option in venue.options):
        homeless = [a for a in block.affiliations if "," not in a]
        homeless += [f"the affiliation of {a.name}" for a in people if not a.affiliations]
        if homeless or not block.affiliations:
            facts.append(f"\\country for {'; '.join(homeless) or 'every affiliation'}")
    if not front["short"]:
        facts.append(_RUNNING_TITLE)
    if not front["ccs"] and "nonacm" not in venue.options:
        facts.append("the CCS concepts ('ccs_concepts': the block from https://dl.acm.org/ccs)")
    lines += _environment("abstract", front["abstract"]) + front["ccs"]
    if front["keywords"]:
        lines.append(f"\\keywords{{{', '.join(front['keywords'])}}}")
    return [*lines, r"\maketitle"], facts


def _ieee_front(venue, front, esc) -> tuple[list[str], list[str]]:
    block = front["authors"]

    def marks(numbers):
        shown = numbers if len(block.affiliations) > 1 else ()
        return "".join(f"\\IEEEauthorrefmark{{{n}}}" for n in shown)

    names = esc(block.plain)
    if block.structured:
        names = ", ".join(esc(a.name) + marks(a.affiliations) for a in block.authors)
    places = [marks([i]) + esc(a) for i, a in enumerate(block.affiliations, 1)]
    if emails := [esc(a.email) for a in block.authors if a.email]:
        places.append("Email: " + ", ".join(emails))
    lines = [f"\\title{{{front['title']}}}", f"\\author{{\\IEEEauthorblockN{{{names}}}"]
    if places:
        lines.append("\\IEEEauthorblockA{" + "\\\\\n".join(places) + "}")
    lines += ["}", r"\maketitle", *_environment("abstract", front["abstract"])]
    return lines + _environment("IEEEkeywords", ", ".join(front["keywords"])), []


def _lncs_front(venue, front, esc) -> tuple[list[str], list[str]]:
    block, facts = front["authors"], []
    lines = [f"\\title{{{front['title']}}}"]
    if front["short"]:
        lines.append(f"\\titlerunning{{{front['short']}}}")
    else:
        facts.append(_RUNNING_TITLE)
    people = [esc(block.plain)]
    mails: dict[int, list[str]] = {}
    if block.structured:
        people = []
        for author in block.authors:
            inst = f"\\inst{{{','.join(map(str, author.affiliations))}}}"
            orcid = f"\\orcidID{{{author.orcid}}}" if author.orcid else ""
            people.append(esc(author.name) + (inst if author.affiliations else "") + orcid)
            if author.email and author.affiliations:
                mails.setdefault(author.affiliations[0], []).append(esc(author.email))
    lines.append("\\author{" + " \\and\n".join(people) + "}")
    if block.structured and block.names:
        lines.append(f"\\authorrunning{{{esc(_short_authors(block.names))}}}")
    places = [
        esc(place) + (f"\\\\\n\\email{{{', '.join(mails[i])}}}" if i in mails else "")
        for i, place in enumerate(block.affiliations, 1)
    ]
    lines += ["\\institute{" + (" \\and\n".join(places) or "~") + "}", r"\maketitle"]
    keywords = " \\and ".join(front["keywords"])
    abstract = front["abstract"] + (f"\n\\keywords{{{keywords}}}" if keywords else "")
    return lines + _environment("abstract", abstract), facts


def _article_front(venue, front, esc) -> tuple[list[str], list[str]]:
    """One ``\\and``-separated column per author, as the style-file venues print them."""
    block = front["authors"]
    people = [] if block.structured else [esc(block.plain)]
    for author in block.authors if block.structured else ():
        rows = [esc(author.name)]
        for i in author.affiliations:
            rows += [esc(part.strip()) for part in block.affiliations[i - 1].split(",", 1)]
        if author.email:
            rows.append(f"\\texttt{{{esc(author.email)}}}")
        people.append("\\\\\n".join(rows))
    lines = [f"\\title{{{front['title']}}}", "\\author{" + "\n\\and\n".join(people) + "}"]
    return [*lines, r"\maketitle", *_environment("abstract", front["abstract"])], []


def _environment(name: str, body: str) -> list[str]:
    return [f"\\begin{{{name}}}", body, f"\\end{{{name}}}"] if body else []


_FRONTS = {
    "acmart": _acm_front,
    "IEEEtran": _ieee_front,
    "llncs": _lncs_front,
    "article": _article_front,
}


def front_matter_lines(venue: VenueClass, front: dict, esc) -> tuple[list[str], list[str]]:
    """``(lines, facts)``: title to abstract, and what only the authors can fill in.

    *front* holds LaTeX strings (``title``, ``short``, ``abstract``, ``keywords``, ``ccs``),
    the :class:`~utils.manuscript_model.AuthorBlock` and the venue's names; *esc* escapes
    one line of plain text.
    """
    return _FRONTS[venue.name](venue, front, esc)
