"""Journal reference styles: render :class:`~utils.reference_model.Reference` records.

Each journal guideline maps to one renderer (see :func:`style_for_journal`):

* ``elsevier_with_titles`` (autom_constr, cem_con_comp, cem_con_res, const_build_mat, jbe,
  steel_comp_struct, thin_walled, energy_build, build_environ, mech_syst_signal_pr,
  adv_eng_inform, probab_eng_mech) --
  ``[1] R. Volk, J. Stengel, Title, Autom. Constr. 38 (2014) 109–127.``
* ``elsevier_vancouver`` (eng_structures, struct_safety, comput_struct, compos_struct,
  structures, soil_dyn_earthq, compos_part_b, reliab_eng_syst_saf) --
  ``[1] Mangalathu S, Jeon J-S. Title. Eng Struct 2018;160:85–94.``
* ``elsevier_harvard`` (jweia, tunn_undergr_space, j_fluids_struct) --
  ``Davenport, A.G., 1961. Title. Proc. Inst. Civ. Eng. 19, 449–472.``
* ``apa`` (ksce_jce, ijcsm, ijss, sustain_cities_soc, cacaie) --
  ``Lee, J., & Kim, D.-G. (2026). Title. Journal, 30(6), Article 100503.``
* ``asce`` (asce_jse, asce_jbe, asce_jmce, asce_jcem, asce_jcce) --
  ``Beskos, D. E. 1987. "Title." Appl. Mech. Rev., 40 (1), 1-23.``
* ``aci`` / ``aci_parenthetical`` (aci_sj) --
  ``1. Bentz, E. C.; Vecchio, F. J.; and Collins, M. P., “Title,” ACI Structural
  Journal, V. 103, No. 4, July-Aug. 2006, pp. 614-624. doi: 10.14359/16438``
* ``wiley`` (eesd) --
  ``1. Boore DM, Atkinson GM. Title. Earthquake Spectra 2008; 24(1):99-138.``
* ``mdpi`` (buildings_mdpi) -- ``1. Zhou, Y.; Liu, X. Title. Buildings 2024, 14, 1604.``
* ``ksce_kr`` (ksce_kr) -- ``Kim, J.H. (2020). "Title." Journal, KSCE, Vol. 40, No. 1, pp. 1-10.``
* ``jkci`` (jkci) --
  ``Paulay, T., and Synge, A. J. (1982) Title. ACI Structural Journal 79(4), 257-269.``
* ``jkssc`` (jkssc) --
  ``[1] Ga, N.D. (1996) Title, Journal of Korean Society of Steel Construction, KSSC, Vol.11, No.1,
  pp.111-120 (in Korean).``
* ``springer_basic`` / ``springer_basic_numbered`` (bull_earthq_eng / mater_struct) --
  ``Kim S, Lee J-H (2022) Title. Eng Struct 258(4):1291–1318. https://doi.org/...``
* ``build_simul`` (build_simul) --
  ``Kim S, Lee J-H, Park C, et al. (2022). Title. Engineering Structures, 258: 1291–1318.``
* ``emerald_harvard`` (ecam) --
  ``Kim, S. and Lee, J.-H. (2022), “Title”, Journal, Vol. 258 No. 4, pp. 1-10, doi: ...``
* ``wiley_chicago_numbered`` (struct_control_hm) --
  ``[1] S. Kim and J.-H. Lee, “Title,” Journal 258, no. 4 (2022): 1291–1318.``
* ``sage_vancouver`` (struct_health_monit) --
  ``1. Kim S, Lee J-H. Title. Eng Struct 2022; 258(4): 1291–1318.``
* ``chicago_author_date`` (earthq_spectra) --
  ``Kim, S., and J.-H. Lee. 2022. “Title.” Journal 258, no. 4: 1291–1318.``
* ``ieee`` (isscc, vlsi_symp, iedm) --
  ``[5] J. Zhu and P. R. Kinget, “Title,” IEEE JSSC, vol. 51, no. 12, pp. 3137-3151, 2016.``
  (title-less ``[1] S. Datta et al., Science, vol. 378, pp. 733-740, 2022.`` when no title)
* ``cvf`` (cvpr, iccv, neurips) --
  ``[18] Ondřej Chum and Jiří Matas. Title. Journal, 30(8):1472–1482, 2008.``
* ``iclr`` / ``icml`` (iclr / icml) --
  ``Simon Axelrod and Rafael Gomez-Bombarelli. Title. Scientific Data, 9(1):185, 2022.`` /
  ``Downs, J. J. and Vogel, E. F. Title. Computers & Chemical Engineering, 17(3):245–255, 1993.``
* ``lncs`` (eccv) -- ``23. Geiger, A., Lenz, P.: Title. Journal 32(11), 1231–1237 (2013)``
* ``aaai`` (aaai) -- ``Cheng, Z.; Liu, Y.; and Yu, P. S. 2025. Title. Journal, 37(8): 4548–4563.``
* ``acm`` (kdd) --
  ``[8] Shengchao Hu and Dacheng Tao. 2024. Title. Journal 46, 12 (2024), 8580–8599.``

plus the three generic styles of :func:`utils.citation_converter.convert_style`
(``numbered``, ``author_date``, ``apa_generic``).  Every renderer reproduces
its guideline's own ``references.examples`` (see ``tests/test_reference_styles.py``).

Renderers return ``(text, style)`` runs (:mod:`utils.rich_text`); the public
functions return plain strings, or strings with ``*italic*``/``**bold**``
markup when ``markup=True``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from utils.guidelines import UnknownJournalError
from utils.journal_abbrev import abbreviate, expand
from utils.reference_model import (
    Author,
    Reference,
    parse_reference,
)
from utils.reference_utils import normalize_references, strip_numbering
from utils.rich_text import Run, parse_markup, runs_to_markup, strip_markup

__all__ = [
    "STYLES",
    "StyleSpec",
    "details_text",
    "format_reference",
    "format_references",
    "reference_runs",
    "render",
    "style_for_journal",
]

_EN = "–"
_ORDINAL_WORDS = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
}
_ORDINAL_NAMES = {v: k for k, v in _ORDINAL_WORDS.items()}


@dataclass(frozen=True)
class StyleSpec:
    """How one journal formats its reference list."""

    renderer: str
    name: str = ""
    family: str = "numbered"
    label: str = "[{n}] "
    journal_form: str = "asis"
    include_issue: bool = True
    max_authors: int | None = None
    et_al_keep: int | None = None
    bare_article_number: bool = False
    italic_journal: bool = False
    page_dash: str = _EN
    doi_format: str = ""
    month: bool = False

    @property
    def numbered(self) -> bool:
        return self.family == "numbered"


STYLES: dict[str, StyleSpec] = {
    "elsevier_with_titles": StyleSpec(
        "elsevier_with_titles", "Elsevier numbered with titles", journal_form="iso",
        include_issue=False,
    ),
    "elsevier_vancouver": StyleSpec(
        "elsevier_vancouver", "Elsevier Vancouver", journal_form="iso_nodots",
        include_issue=False, max_authors=6,
    ),
    "elsevier_harvard": StyleSpec(
        "elsevier_harvard", "Elsevier Harvard", family="author_date", label="",
        journal_form="iso", include_issue=False,
    ),
    "apa": StyleSpec(
        "apa", "APA 7th edition", family="author_date", label="", journal_form="full",
        italic_journal=True,
    ),
    "asce": StyleSpec(
        "asce", "ASCE author-date", family="author_date", label="", journal_form="iso",
        italic_journal=True, page_dash="-",
    ),
    "ksce_kr": StyleSpec(
        "ksce_kr", "KSCE (J. Korean Soc. Civ. Eng.) author-date", family="author_date",
        label="", journal_form="full", page_dash="-",
    ),
    "ijhe": StyleSpec(
        "ijhe", "KSRE (Int. J. Highw. Eng.) author-date", family="author_date", label="",
        journal_form="full", italic_journal=True, page_dash="-",
    ),
    "jkta": StyleSpec(
        "jkta", "KTA (J. Korean Tunn. Undergr. Sp. Assoc.) numbered alphabetical",
        family="author_date", label="{n}. ", journal_form="full", page_dash="-",
    ),
    "kosham": StyleSpec(
        "kosham", "KOSHAM (J. Korean Soc. Hazard Mitig.) author-date", family="author_date",
        label="", journal_form="full", page_dash="-",
    ),
    "jkci": StyleSpec(
        "jkci", "KCI (J. Korea Concr. Inst.) author-date", family="author_date", label="",
        journal_form="full", italic_journal=True, page_dash="-",
    ),
    "jkssc": StyleSpec(
        "jkssc", "KSSC (J. Korean Soc. Steel Constr.) numbered", journal_form="full",
        page_dash="-",
    ),
    "kjcem": StyleSpec(
        "kjcem", "KICEM (Korean J. Constr. Eng. Manag.) author-date", family="author_date",
        label="", journal_form="full", italic_journal=True, page_dash="-",
    ),
    "weik": StyleSpec(
        "weik", "WEIK (J. Wind Eng. Inst. Korea) numbered", label="{n}. ", journal_form="full",
        page_dash="-",
    ),
    "technopress": StyleSpec(
        "technopress", "Techno-Press (2026) numbered", label="[{n}] ", journal_form="full",
        page_dash="-",
    ),
    "jaik": StyleSpec(
        "jaik", "AIK (J. Archit. Inst. Korea) author-date", family="author_date", label="",
        journal_form="full", italic_journal=True, page_dash="-",
    ),
    "jksmi": StyleSpec(
        "jksmi", "KSMI (J. Korea Inst. Struct. Maint. Insp.) author-date",
        family="author_date", label="", journal_form="full", italic_journal=True,
        page_dash="\u2013",
    ),
    "coseik": StyleSpec(
        "coseik", "COSEIK (J. Comput. Struct. Eng. Inst. Korea) author-date",
        family="author_date", label="", journal_form="iso", italic_journal=True,
        page_dash="~",
    ),
    "nlm": StyleSpec(
        "nlm", "NLM (Citing Medicine) numbered", label="{n}. ", journal_form="iso_nodots",
        page_dash="-",
    ),
    "jkibc": StyleSpec(
        "jkibc", "KIBC (J. Korea Inst. Build. Constr.) NLM numbered, full journal names",
        label="{n}. ", journal_form="full", page_dash="-",
    ),
    "aci": StyleSpec("aci", "ACI numbered", label="{n}. ", journal_form="full", page_dash="-"),
    "aci_parenthetical": StyleSpec(
        "aci_parenthetical", "ACI parenthetical", family="author_date", label="",
        journal_form="full", page_dash="-",
    ),
    "wiley": StyleSpec(
        "wiley", "Wiley numbered", label="{n}. ", italic_journal=True, page_dash="-"
    ),
    "mdpi": StyleSpec(
        "mdpi", "MDPI numbered", label="{n}. ", journal_form="iso", include_issue=False,
        italic_journal=True,
    ),
    "springer_basic": StyleSpec(
        "springer_basic", "Springer Basic author-date", family="author_date", label="",
        journal_form="iso_nodots",
    ),
    "springer_basic_numbered": StyleSpec(
        "springer_basic_numbered", "Springer Basic numbered", label="{n}. ",
        journal_form="iso_nodots",
    ),
    "build_simul": StyleSpec(
        "build_simul", "Building Simulation author-date", family="author_date", label="",
        journal_form="full", max_authors=3,
    ),
    "emerald_harvard": StyleSpec(
        "emerald_harvard", "Emerald Harvard", family="author_date", label="",
        journal_form="full", italic_journal=True, page_dash="-",
    ),
    "wiley_chicago_numbered": StyleSpec(
        "wiley_chicago_numbered", "Wiley Chicago numbered", journal_form="full",
        italic_journal=True, max_authors=6, et_al_keep=3,
    ),
    "sage_vancouver": StyleSpec(
        "sage_vancouver", "SAGE Vancouver", label="{n}. ", journal_form="iso_nodots",
        max_authors=3,
    ),
    "chicago_author_date": StyleSpec(
        "chicago_author_date", "Wiley Chicago author-date", family="author_date", label="",
        journal_form="full", italic_journal=True, max_authors=5, et_al_keep=3,
    ),
    "ieee": StyleSpec(
        "ieee", "IEEE numbered", max_authors=2, et_al_keep=1, page_dash="-",
    ),
    "cvf": StyleSpec(
        "cvf", "CVF / NeurIPS natbib numbered alphabetical", family="author_date",
        label="[{n}] ", journal_form="asis", italic_journal=True,
    ),
    "iclr": StyleSpec(
        "iclr", "ICLR natbib author-year", family="author_date", label="",
        journal_form="asis", italic_journal=True,
    ),
    "icml": StyleSpec(
        "icml", "ICML natbib author-year", family="author_date", label="",
        journal_form="asis", italic_journal=True,
    ),
    "lncs": StyleSpec(
        "lncs", "Springer LNCS numbered alphabetical", family="author_date", label="{n}. ",
        journal_form="asis",
    ),
    "aaai": StyleSpec(
        "aaai", "AAAI author-year", family="author_date", label="", journal_form="asis",
        italic_journal=True,
    ),
    "acm": StyleSpec(
        "acm", "ACM Reference Format numbered alphabetical", family="author_date",
        label="[{n}] ", journal_form="asis", italic_journal=True,
    ),
    "acmtog": StyleSpec(
        "acmtog", "ACM Reference Format author-year (acmtog)", family="author_date",
        label="", journal_form="asis", italic_journal=True,
    ),
    "ieeetran": StyleSpec("ieeetran", "IEEEtran numbered, every author listed"),
    "acl": StyleSpec(
        "acl", "ACL Anthology natbib author-year", family="author_date", label="",
        journal_form="asis", italic_journal=True,
    ),
    "lipics": StyleSpec(
        "lipics", "LIPIcs numbered alphabetical", family="author_date", label="{n} ",
        journal_form="asis", italic_journal=True, doi_format="doi:{doi}.",
    ),
    "alpha": StyleSpec(
        "alpha", "BibTeX alpha / alphaurl", family="author_date", label="[{alpha}] ",
        journal_form="asis", italic_journal=True, doi_format="doi:{doi}.",
    ),
    "vgtc": StyleSpec(
        "vgtc", "IEEE VGTC abbrv-doi numbered alphabetical", family="author_date",
        label="[{n}] ", journal_form="asis", italic_journal=True, doi_format="doi: {doi}",
    ),
    "oup": StyleSpec(
        "oup", "Oxford University Press (Bioinformatics) author-year", family="author_date",
        label="", journal_form="iso_nodots", include_issue=False, max_authors=3,
    ),
    "numbered": StyleSpec("numbered", "Generic numbered", page_dash="-"),
    "author_date": StyleSpec(
        "author_date", "Generic author-date", family="author_date", label="", page_dash="-"
    ),
    "apa_generic": StyleSpec(
        "apa_generic", "Generic APA", family="author_date", label="", italic_journal=True,
        page_dash="-",
    ),
}  # fmt: skip


def _style_from_guideline(guideline: dict, variant: str | None = None) -> StyleSpec:
    from utils.guidelines import reference_style_family

    refs = (guideline or {}).get("references") or {}
    style_text = str(refs.get("style", ""))
    low = style_text.lower()
    rules = str(refs.get("formatting_rules", ""))
    explicit = refs.get("renderer")
    if explicit in STYLES:
        key = explicit
    elif "vancouver" in low and "elsevier" in low:
        key = "elsevier_vancouver"
    elif "harvard" in low and "elsevier" in low:
        key = "elsevier_harvard"
    elif "elsevier" in low:
        key = "elsevier_with_titles"
    elif "apa" in low:
        key = "apa"
    elif "asce" in low:
        key = "asce"
    elif low.startswith("aci") or "aci (" in low:
        key = "aci_parenthetical" if variant == "parenthetical" else "aci"
    elif "wiley" in low:
        key = "wiley"
    elif "mdpi" in low:
        key = "mdpi"
    else:
        family = reference_style_family(style_text) or reference_style_family(refs.get("format"))
        key = "author_date" if family == "author_date" else "numbered"
    spec = STYLES[key]
    changes: dict = {"name": style_text or spec.name}
    m = re.search(r"(?:more than|up to)\s+(\d+)\s+authors", rules, re.IGNORECASE)
    if m:
        changes["max_authors"] = int(m.group(1))
    if key == "apa":
        changes["bare_article_number"] = bool(re.search(r"bare article number", rules, re.I))
    if key == "ieee" and any(_EN in str(e) for e in refs.get("examples") or []):
        changes["page_dash"] = _EN
    if key == "elsevier_with_titles":
        changes["include_issue"] = bool(re.search(r"\(Issue\)", rules))
        changes["italic_journal"] = bool(re.search(r"journal names in italics", rules, re.I))
    options = refs.get("renderer_options") or {}
    if isinstance(options, dict):
        if isinstance(options.get("doi_format"), str):
            changes["doi_format"] = options["doi_format"]
        if isinstance(options.get("month"), bool):
            changes["month"] = options["month"]
    examples = [str(e) for e in refs.get("examples") or []]
    if spec.numbered and examples:
        if all(re.match(r"\d+\.\s", e) for e in examples):
            changes["label"] = "{n}. "
        elif all(re.match(r"\[\d+\]\s", e) for e in examples):
            changes["label"] = "[{n}] "
    return replace(spec, **changes)


def style_for_journal(journal, variant: str | None = None) -> StyleSpec:
    """The :class:`StyleSpec` of a journal key, a guideline dict or a renderer name.

    *variant* ``"parenthetical"`` selects ACI's author-date option.
    """
    if isinstance(journal, StyleSpec):
        return journal
    if isinstance(journal, dict):
        return _style_from_guideline(journal, variant)
    key = str(journal or "").strip()
    if key in STYLES:
        return STYLES[key]
    from utils.guidelines import load_guideline

    return _style_from_guideline(load_guideline(key), variant)


class _Out:
    """Accumulates ``(text, style)`` runs."""

    def __init__(self) -> None:
        self.runs: list[Run] = []

    def add(self, text: str, style: str = "") -> _Out:
        if text:
            if self.runs and self.runs[-1][1] == style:
                self.runs[-1] = (self.runs[-1][0] + text, style)
            else:
                self.runs.append((text, style))
        return self

    @property
    def text(self) -> str:
        return "".join(t for t, _ in self.runs)

    def ends_with(self, chars: str) -> bool:
        return self.text.rstrip().endswith(tuple(chars))

    def end(self, mark: str = ".") -> _Out:
        """Terminate with *mark* unless the text already ends with . ? or !"""
        if self.runs and not self.ends_with(".?!"):
            self.add(mark)
        return self


def _sentence(text: str) -> str:
    text = text.strip()
    return text if text.endswith((".", "?", "!")) else text + "."


def _pages(pages: str, dash: str) -> str:
    return pages.replace("-", dash) if pages else ""


def _minimal_pages(pages: str, dash: str) -> str:
    """'105-112' -> '105–12' (Elsevier Vancouver minimal page ranges)."""
    m = re.fullmatch(r"(\d+)-(\d+)", pages or "")
    if not m:
        return _pages(pages, dash)
    first, last = m.groups()
    if len(first) == len(last):
        i = 0
        while i < len(first) - 1 and first[i] == last[i]:
            i += 1
        last = last[i:]
    return f"{first}{dash}{last}"


def _journal(ref: Reference, form: str) -> str:
    """The journal in the style's form, with "(in press)" while it has no volume or pages."""
    status = ref.note.lower()
    if status in ("in press", "forthcoming", "accepted"):
        name = _journal(replace(ref, note=""), form)
        placed = ref.volume or ref.pages or ref.article_number
        return name if placed else f"{name} ({status})"
    name = ref.container
    if form == "iso":
        return ref.journal_abbrev or abbreviate(name)
    if form == "iso_nodots":
        return abbreviate(ref.journal_abbrev or name, dots=False)
    if form == "full":
        return expand(name) if name else expand(ref.journal_abbrev)
    return name


def _edition_number(edition: str) -> int | None:
    m = re.match(r"(\d+)", edition or "")
    if m:
        return int(m.group(1))
    return _ORDINAL_WORDS.get((edition or "").lower())


def _edition(edition: str, form: str) -> str:
    """'fifth ed.' (word), '5th ed.' (ordinal), '5th edn' (wiley), 'fifth edition' (aci)."""
    n = _edition_number(edition)
    if not edition:
        return ""
    if form == "word":
        return f"{_ORDINAL_NAMES.get(n, edition)} ed." if n else f"{edition} ed."
    if form == "aci":
        return f"{_ORDINAL_NAMES.get(n, edition)} edition" if n else f"{edition} edition"
    suffix = "th"
    if n and n % 100 not in (11, 12, 13):
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    ordinal = f"{n}{suffix}" if n else edition
    return f"{ordinal} edn" if form == "wiley" else f"{ordinal} ed."


def _authors(ref: Reference, spec: StyleSpec) -> tuple[list[Author], bool]:
    authors = list(ref.authors)
    et_al = ref.et_al
    if spec.max_authors and len(authors) > spec.max_authors:
        authors, et_al = authors[: spec.et_al_keep or spec.max_authors], True
    return authors, et_al


def _name(a: Author, fmt: str) -> str:
    if a.literal or not a.family:
        return a.literal or a.family
    suffix = f" {a.suffix}" if a.suffix else ""
    if a.suffix.startswith("("):
        return _name(replace(a, suffix=""), fmt) + suffix
    if fmt == "initials_first":
        return f"{a.initials()} {a.family}{suffix}".strip()
    if fmt == "initials_first_spaced":
        return f"{a.initials(space=True)} {a.family}{suffix}".strip()
    if fmt == "family_compact":
        ini = a.initials()
        return f"{a.family}, {ini}{suffix}" if ini else a.family
    if fmt == "family_spaced":
        ini = a.initials(space=True)
        return f"{a.family}, {ini}{suffix}" if ini else a.family
    if fmt == "vancouver":
        ini = a.initials(dots=False)
        return f"{a.family}{suffix} {ini}".strip()
    if fmt == "full":
        return f"{a.given} {a.family}{suffix}".strip()
    if fmt == "legacy_family":
        given = a.given if re.fullmatch(r"[^\s]*\.", a.given or "") else a.initials()
        return f"{a.family}, {given}{suffix}" if given else a.family
    raise ValueError(fmt)


def _join(names: list[str], sep: str = ", ", last: str | None = None) -> str:
    if last is None or len(names) < 2:
        return sep.join(names)
    return sep.join(names[:-1]) + last + names[-1]


def _place_publisher(ref: Reference, order: str = "place_first") -> str:
    if order == "place_first":
        if ref.place and ref.publisher:
            return f"{ref.place}: {ref.publisher}"
    elif ref.place and ref.publisher:
        return f"{ref.publisher}: {ref.place}"
    return ref.publisher or ref.place


def _designation(ref: Reference) -> str:
    """The report number, or a standard's designation when its authors head the entry.

    A standard without authors is headed by its designation; one that names it in the
    title does not repeat it.
    """
    if ref.type == "standard" and (not ref.authors or ref.number in ref.title):
        return ""
    return ref.number


def _report_number(ref: Reference) -> str:
    """'TN-1' -> 'Report TN-1' for reports (a number that is already labelled is kept)."""
    if ref.type == "report" and not re.match(
        r"(?i)(?:report|rep\.|technical|tech\.|no\.)", ref.number
    ):
        return f"Report {ref.number}"
    return ref.number


def details_text(ref: Reference, with_year: bool = True, edition: str = "word") -> str:
    """Comma-separated details of a non-article reference (Elsevier/generic order).

    ``third ed., CRC Press, Boca Raton, 2018`` / ``in: C.D. Editor (Ed.), Book,
    Publisher, City, 2011, pp. 1-10``.
    """
    parts = []
    if ref.edition:
        parts.append(_edition(ref.edition, edition))
    if ref.editors or (ref.container and ref.type != "article"):
        inner = []
        if ref.editors:
            eds = ", ".join(_name(a, "initials_first") for a in ref.editors)
            inner.append(f"{eds} ({'Eds.' if len(ref.editors) > 1 else 'Ed.'})")
        if ref.container:
            inner.append(ref.container)
        parts.append("in: " + ", ".join(inner))
    if ref.note and ref.type == "thesis":
        parts.append(ref.note)
    if _designation(ref):
        parts.append(_report_number(ref))
    if ref.volume and ref.type != "article":
        parts.append(f"vol. {ref.volume}")
    for value in (ref.publisher, ref.place):
        if value:
            parts.append(value)
    if with_year and ref.year:
        parts.append(ref.year + ref.year_suffix)
    if ref.pages:
        parts.append(f"pp. {ref.pages}")
    if ref.extent:
        parts.append(ref.extent.rstrip("."))
    if ref.extra:
        parts.append(ref.extra)
    if ref.note and ref.type != "thesis":
        parts.append(ref.note)
    return ", ".join(p for p in parts if p)


def _doi(out: _Out, ref: Reference, final_period: bool, prefix: str = " ") -> None:
    link = ref.link
    if link:
        out.add(prefix + link)
        if ref.accessed and not ref.doi:
            out.add(f" (accessed {ref.accessed})")
        if final_period:
            out.add(".")


def _unparsed(ref: Reference) -> list[Run]:
    return parse_markup(strip_numbering(ref.raw))


def _r_elsevier_numbered(ref: Reference, spec: StyleSpec, generic: bool = False) -> list[Run]:
    out = _Out()
    authors, et_al = _authors(ref, spec)
    names = [_name(a, "initials_first") for a in authors]
    head = ", ".join(names)
    if et_al:
        head = (f"{head}, et al." if len(names) > 1 else f"{head} et al.") if head else "et al."
    parts = []
    if ref.type == "standard" and ref.number:
        parts.append(ref.number)
    elif head:
        parts.append(head)
    title = ref.title
    out.add(", ".join(parts))
    if title:
        out.add(", " if out.text else "").add(title)
    year = ref.year + ref.year_suffix
    if ref.type == "article" and ref.container:
        out.add(", ")
        journal = _journal(replace(ref, note=""), spec.journal_form)
        out.add(journal, "i" if spec.italic_journal else "")
        if ref.volume:
            out.add(f" {ref.volume}")
        if ref.issue and (spec.include_issue or generic):
            out.add(f" ({ref.issue})")
        if year:
            out.add(f" ({year})")
        page = _pages(ref.pages, spec.page_dash) or ref.article_number
        if page:
            out.add(f" {page}")
        if ref.extra:
            out.add(f", {ref.extra}")
        if ref.note:
            out.add(f", {ref.note.lower() if ref.note.lower() == 'in press' else ref.note}")
    else:
        headed = ref.type == "standard" and ref.number
        details = details_text(replace(ref, number="") if headed else ref, with_year=True)
        if ref.pages:
            details = details.replace(
                f"pp. {ref.pages}", f"pp. {_pages(ref.pages, spec.page_dash)}"
            )
        if ref.type == "web" and ref.url and not ref.doi:
            if ref.publisher:
                out.add(f", {ref.publisher}")
            out.end().add(f" {ref.url}")
            if year:
                out.add(f", {year}")
            if ref.accessed:
                out.add(f" (accessed {ref.accessed})")
            return out.end().runs
        if details:
            out.add(", " + details)
    out.end()
    _doi(out, ref, final_period=not generic)
    return out.runs


def _r_elsevier_vancouver(ref: Reference, spec: StyleSpec) -> list[Run]:
    out = _Out()
    authors, et_al = _authors(ref, spec)
    names = [_name(a, "vancouver") for a in authors]
    if et_al:
        names.append("et al")
    if ref.type == "standard" and ref.number and not ref.authors:
        names = [ref.number]
    out.add(_sentence(", ".join(names)) if names else "")
    if ref.title:
        out.add(" " if out.text else "").add(_sentence(ref.title))
    year = ref.year + ref.year_suffix
    if ref.type == "article" and ref.container:
        out.add(" " + _journal(ref, spec.journal_form))
        if year:
            out.add(f" {year}")
        vol = ref.volume
        if spec.include_issue and ref.issue:
            vol += f"({ref.issue})"
        page = _minimal_pages(ref.pages, spec.page_dash) if ref.pages else ref.article_number
        if vol:
            out.add(f";{vol}")
            if page:
                out.add(f":{page}")
        elif page:
            out.add(f";{page}")
        out.end()
    else:
        if ref.container and ref.type in ("chapter", "conference"):
            if ref.editors:
                eds = ", ".join(_name(a, "vancouver") for a in ref.editors)
                out.add(f" In: {eds}, {'editors' if len(ref.editors) > 1 else 'editor'}.")
                out.add(f" {_sentence(ref.container)}")
            else:
                label = "In: " if ref.type == "chapter" else ""
                out.add(f" {label}{_sentence(ref.container)}")
        if ref.edition:
            out.add(" " + _edition(ref.edition, "ordinal"))
        if ref.type == "thesis" and ref.note:
            out.runs[-1] = (out.runs[-1][0].rstrip(".") + f" [{ref.note}].", out.runs[-1][1])
        if _designation(ref):
            out.add(f" {_sentence(ref.number)}")
        pub = _place_publisher(ref)
        tail = "; ".join(p for p in (pub, year) if p)
        if tail:
            out.add(f" {tail}")
        if ref.pages:
            out.add(f", p. {_minimal_pages(ref.pages, spec.page_dash)}")
        out.end()
    _doi(out, ref, final_period=True)
    return out.runs


def _year_text(ref: Reference) -> str:
    return (ref.year + ref.year_suffix) if ref.year else "n.d."


def _r_elsevier_harvard(ref: Reference, spec: StyleSpec) -> list[Run]:
    out = _Out()
    authors, et_al = _authors(ref, spec)
    names = [_name(a, "family_compact") for a in authors]
    if et_al:
        names.append("et al.")
    if ref.type == "standard" and not names:
        names = [ref.publisher or ref.number]
    head = ", ".join(n for n in names if n)
    out.add(_sentence(f"{head}, {_year_text(ref)}" if head else _year_text(ref)))
    if ref.title:
        title = ref.title
        if ref.type == "standard" and ref.number and ref.number not in names:
            title = f"{title} ({ref.number})"
        if ref.type in ("book", "report", "thesis", "standard", "web"):
            out.add(" " + title)
            if ref.edition:
                out.add(", " + _edition(ref.edition, "word"))
            out.end()
        elif ref.type in ("chapter", "conference") and ref.container:
            out.add(" " + title)
        else:
            out.add(" " + _sentence(title))
    if ref.type == "article" and ref.container:
        out.add(" " + _journal(ref, spec.journal_form))
        if ref.volume:
            out.add(f" {ref.volume}")
        if ref.issue and spec.include_issue:
            out.add(f" ({ref.issue})")
        page = _pages(ref.pages, spec.page_dash) or ref.article_number
        if page:
            out.add(f", {page}" if ref.volume else f" {page}")
        out.end()
    else:
        bits = []
        if ref.container and ref.type in ("chapter", "conference"):
            inner = ""
            if ref.editors:
                eds = ", ".join(_name(a, "family_compact") for a in ref.editors)
                inner = f"{eds} ({'Eds.' if len(ref.editors) > 1 else 'Ed.'}), "
            out.add(f", in: {inner}{ref.container}")
        if ref.type == "thesis" and ref.note:
            bits.append(ref.note)
        if ref.number and ref.type not in ("standard",):
            bits.append(ref.number)
        pub = ", ".join(p for p in (ref.publisher, ref.place) if p)
        if (
            ref.container
            and ref.type in ("chapter", "conference")
            and (bits or pub or not ref.pages)
        ):
            out.end()
        if bits:
            out.add(" " + _sentence(", ".join(bits)))
        if pub:
            out.add(" " + pub)
        if ref.pages:
            out.add(f", pp. {_pages(ref.pages, spec.page_dash)}")
        if pub or ref.pages:
            out.end()
        if ref.type == "web" and ref.url and not ref.doi:
            out.add(f" {ref.url}")
            if ref.accessed:
                out.add(f" (accessed {ref.accessed})")
            return out.end().runs
    _doi(out, ref, final_period=True)
    return out.runs


def _apa_names(ref: Reference) -> str:
    authors = list(ref.authors)
    names = [_name(a, "family_spaced") for a in authors]
    if len(names) > 20:
        return ", ".join(names[:19]) + ", . . . " + names[-1]
    if ref.et_al:
        return ", ".join(names) + ", et al."
    if len(names) == 2:
        return f"{names[0]}, & {names[1]}"
    return _join(names, ", ", ", & ")


def _r_apa(ref: Reference, spec: StyleSpec, generic: bool = False) -> list[Run]:
    out = _Out()
    if generic:
        names = [_name(a, "family_spaced") for a in ref.authors]
        head = ", ".join(names[:-1]) + ", & " + names[-1] if len(names) > 1 else "".join(names)
        if ref.et_al:
            head = f"{head}, et al." if head else "et al."
    else:
        head = _apa_names(ref)
    if not head and ref.type == "standard":
        head = ref.publisher or ref.number
    if head and not generic:
        head = _sentence(head)
    out.add(head)
    year = f"({_year_text(ref)})."
    out.add(f" {year}" if head else year)
    italic_title = ref.type in ("book", "report", "thesis", "standard", "web") and not generic
    if ref.title:
        if italic_title:
            out.add(" ").add(ref.title, "i")
            extras = []
            if ref.edition:
                extras.append(_edition(ref.edition, "ordinal"))
            if ref.number and ref.type in ("report", "standard"):
                extras.append(_report_number(ref))
            if extras:
                out.add(f" ({', '.join(extras)})")
            if ref.type == "thesis" and ref.note:
                out.add(f" [{', '.join(p for p in (ref.note, ref.publisher) if p)}]")
            out.end()
        else:
            out.add(" " + _sentence(ref.title))
    if ref.type == "article" and ref.container:
        journal = ref.container if generic else _journal(ref, spec.journal_form)
        out.add(" ").add(journal, "i")
        page = _pages(ref.pages, spec.page_dash)
        if ref.volume:
            out.add(", ").add(ref.volume, "i")
            if ref.issue:
                out.add(f"({ref.issue})")
        elif ref.issue:
            out.add(f", ({ref.issue})")
        if page:
            out.add(f", {page}")
        elif ref.article_number:
            bare = generic or spec.bare_article_number
            out.add(f", {ref.article_number}" if bare else f", Article {ref.article_number}")
        out.end()
    elif generic:
        details = details_text(ref, with_year=False)
        if details:
            out.add(" " + _sentence(details))
    else:
        if ref.container and ref.type in ("chapter", "conference"):
            eds = ""
            if ref.editors:
                names = [_name(a, "initials_first_spaced") for a in ref.editors]
                label = "Eds." if len(names) > 1 else "Ed."
                eds = f"{_join(names, ', ', ', & ' if len(names) > 2 else ' & ')} ({label}), "
            out.add(f" In {eds}").add(ref.container, "i")
            vol = f"Vol. {ref.volume}" if ref.volume else ""
            if ref.pages:
                pp = f"pp. {_pages(ref.pages, spec.page_dash)}"
                out.add(f" ({vol}, {pp})" if vol else f" ({pp})")
            elif vol:
                out.add(f" ({vol})")
            out.add(".")
        if ref.publisher and ref.type != "thesis":
            out.add(" " + _sentence(ref.publisher))
    if ref.extra and ref.type == "article":
        out.add(" " + _sentence(ref.extra))
    link = ref.link
    if link:
        out.add(" " + link)
    return out.runs


def _asce_names(ref: Reference) -> str:
    authors = ref.authors
    names = [
        _name(a, "family_spaced" if i == 0 else "initials_first_spaced")
        for i, a in enumerate(authors)
    ]
    if ref.et_al:
        return ", ".join(names) + ", et al." if names else "et al."
    if len(names) == 2:
        return f"{names[0]}, and {names[1]}"
    return _join(names, ", ", ", and ")


def _r_asce(ref: Reference, spec: StyleSpec) -> list[Run]:
    out = _Out()
    head = _asce_names(ref)
    if not head and ref.type == "standard":
        head = ref.publisher or ref.number
    out.add(_sentence(head) if head else "")
    out.add((" " if head else "") + _sentence(_year_text(ref)))
    quoted = ref.type in ("article", "chapter", "conference")
    if ref.title:
        if quoted:
            title = ref.title if ref.title.endswith(("?", "!")) else ref.title + "."
            out.add(f' "{title}"')
        else:
            out.add(" ").add(ref.title, "i")
            out.end()
    if ref.type == "article" and ref.container:
        out.add(" ").add(_journal(ref, spec.journal_form), "i" if spec.italic_journal else "")
        if ref.volume:
            out.add(f", {ref.volume}")
            if ref.issue:
                out.add(f" ({ref.issue})")
        page = _pages(ref.pages, spec.page_dash) or ref.article_number
        if page:
            out.add(f", {page}")
        out.end()
    else:
        if ref.container and ref.type in ("chapter", "conference"):
            prefix = "In "
            if ref.type == "conference" and not re.match(r"(?i)proc", ref.container):
                prefix = "In Proc., "
            out.add(" " + prefix).add(ref.container, "i")
            if ref.editors:
                eds = _join(
                    [_name(a, "initials_first_spaced") for a in ref.editors], ", ", ", and "
                )
                out.add(f", edited by {eds}")
            if ref.pages:
                out.add(f", {_pages(ref.pages, spec.page_dash)}")
            out.add(".")
        if ref.edition:
            out.add(" " + _edition(ref.edition, "ordinal"))
        if ref.type == "thesis" and ref.note:
            out.add(" " + _sentence(ref.note))
        if ref.number and not (ref.type == "standard" and ref.number == head):
            out.add(" " + _sentence(ref.number))
        pub = _place_publisher(ref)
        if pub:
            out.add(" " + _sentence(pub))
    _doi(out, ref, final_period=True)
    return out.runs


def _ksce_kr_names(authors, et_al: bool = False, spaced: bool = False) -> str:
    names = [_name(a, "family_spaced" if spaced else "family_compact") for a in authors]
    if et_al:
        return ", ".join(names) + ", et al." if names else "et al."
    if spaced and len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return _join(names, ", ", ", and ")


def _r_ksce_kr(ref: Reference, spec: StyleSpec) -> list[Run]:
    """KSCE J. Civ. Environ. Eng. Res. (대한토목학회논문집), the official examples::

        Rahuel, J.L., ..., and Yang, G. (1989). "Title." Journal of Hydraulic
        Engineering, ASCE, Vol. 115, No. 11, pp. 1521-1542, https://doi.org/...
        Lewellen, W.S. (1977). "Title." Handbook of turbulence, Edited by Frost, W.,
        Vol. 1, Plenum Press, New York, N.Y., pp. 237-280.
        ASCE. (2016). Title, Standard ASCE/SEI 7-16. Reston, VA: ASCE.

    A Korean-language work ends with "(in Korean)" before its DOI.

    Int. J. Highw. Eng. (한국도로학회논문집, renderer ``ijhe``) spaces the initials,
    joins two authors with "and" and writes books and theses without quotation marks::

        Martilla, J. A. and James, J. C. (1977). "Importance-performance analysis."
        Journal of Marketing, Vol. 41, No. 1, pp. 77-79.
        Nunnally, J. C. (1978). Psychometric theory, 2nd Ed., McGraw-Hill, New York, N.Y.

    J. Korean Soc. Hazard Mitig. (한국방재학회논문집, renderer ``kosham``) writes the
    same list without quotation marks and with a bare article number::

        Castiglia, M., ..., and Koseki, J. (2021). Title. Soil Dynamics and Earthquake
        Engineering, Vol. 148, 106850.
    """
    kosham = spec.renderer == "kosham"
    ijhe = spec.renderer == "ijhe"
    out = _Out()
    head = _ksce_kr_names(ref.authors, ref.et_al, spaced=ijhe)
    if not head and ref.type == "standard":
        head = ref.publisher or ref.number
    out.add(_sentence(head) if head else "")
    out.add((" " if head else "") + f"({_year_text(ref)}).")
    quoted = ref.type in ("article", "chapter", "conference", "thesis")
    if ijhe and ref.type in ("book", "thesis") and ref.title and not ref.number:
        bits = [_edition(ref.edition, "ordinal").replace(" ed.", " Ed.")] if ref.edition else []
        bits += [b for b in (ref.note, ref.number, ref.publisher, ref.place) if b]
        if ref.pages:
            bits.append(f"pp. {_pages(ref.pages, spec.page_dash)}")
        out.add(" ").add(ref.title, "i")
        out.add("".join(", " + b for b in bits))
        if ref.language:
            out.add(f" (in {ref.language})")
        out.end()
        _doi(out, ref, final_period=False)
        return out.runs
    if ref.title:
        if quoted and kosham:
            out.add(" " + _sentence(ref.title))
        elif quoted:
            title = ref.title if ref.title.endswith(("?", "!")) else ref.title + "."
            out.add(f' "{title}"')
        else:
            out.add(" ").add(ref.title, "i")
            if ref.type == "standard" and ref.number and ref.number != head:
                out.add(f", Standard {ref.number}")
            out.end()
    bits: list[str] = []
    if ref.type == "article" and ref.container:
        bits.append(_journal(ref, spec.journal_form))
        if ref.publisher:
            bits.append(ref.publisher)
        if ref.volume:
            bits.append(f"Vol. {ref.volume}")
        if ref.issue:
            bits.append(f"No. {ref.issue}")
        if ref.pages:
            bits.append(f"pp. {_pages(ref.pages, spec.page_dash)}")
        elif ref.article_number:
            bits.append(
                ref.article_number if kosham or ijhe else f"Article No. {ref.article_number}"
            )
        out.add(" ").add(bits[0], "i" if spec.italic_journal else "")
        out.add("".join(", " + b for b in bits[1:]))
    else:
        if ref.container and ref.type in ("chapter", "conference"):
            bits.append(ref.container)
            if ref.editors:
                bits.append(f"Edited by {_ksce_kr_names(ref.editors)}")
        if ref.edition:
            bits.append(_edition(ref.edition, "ordinal"))
        if ref.type == "thesis" and ref.note:
            bits.append(ref.note)
        if ref.number and ref.type != "standard":
            bits.append(ref.number)
        volume = [f"Vol. {ref.volume}"] if ref.volume else []
        if ref.container and ref.type in ("chapter", "conference"):
            where = [b for b in (ref.publisher, ref.place) if b]
            bits += where + volume if ref.type == "conference" else volume + where
        elif kosham and ref.type == "thesis":
            bits += [b for b in (ref.publisher, ref.place) if b]
        else:
            bits += volume
            pub = _place_publisher(ref)
            if pub:
                if bits:
                    out.add(" " + _sentence(", ".join(bits)))
                    bits = []
                bits.append(pub)
        if ref.pages:
            bits.append(f"pp. {_pages(ref.pages, spec.page_dash)}")
        if bits:
            out.add(" " + ", ".join(bits))
    if ref.language:
        out.add(f" (in {ref.language})")
    if ref.type == "web" and ref.accessed:
        out.end()
        out.add(f" Accessed {ref.accessed}.")
    link = ref.link
    if link:
        out.add(f", {link}" if not out.ends_with(".") else f" {link}")
    else:
        out.end()
    return out.runs


def _jkci_names(ref: Reference) -> str:
    names = [_name(a, "family_spaced") for a in ref.authors]
    if ref.et_al:
        return ", ".join(names) + ", et al." if names else "et al."
    return _join(names, ", ", ", and ")


def _r_jkci(ref: Reference, spec: StyleSpec) -> list[Run]:
    """J. Korea Concr. Inst. (한국콘크리트학회 논문집), the official examples::

        Paulay, T., Priestley, M. J. N., and Synge, A. J. (1982) Title. ACI Structural
        Journal 79(4), 257-269.
        Bishop, A. W. (1993) Title. USA, Illinois: Portland Cement Association. No. CM-92.
        Jayapalan, P., and Raj, A. (2013) Title. Ph.D. Thesis. Georgia Institute of
        Technology.

    No period after the year; journal, book, report and proceedings names are italic;
    a Korean-language work ends with "(In Korean)" after the final period.  A DOI, when
    known, follows the entry (the journal's lists print none; kept for verification).
    """
    out = _Out()
    head = _jkci_names(ref)
    if not head and ref.type == "standard":
        head = ref.publisher or ref.number
    out.add(head)
    out.add((" " if head else "") + f"({_year_text(ref)})")
    italic_title = ref.type in ("book", "report", "standard", "web")
    if ref.title:
        out.add(" ").add(ref.title, "i" if italic_title else "")
        if ref.type == "standard" and ref.number and ref.number != head:
            out.add(f" ({ref.number})")
        out.end()
    if ref.type == "article" and ref.container:
        out.add(" ").add(_journal(ref, spec.journal_form), "i" if spec.italic_journal else "")
        if ref.volume:
            out.add(f" {ref.volume}")
            if ref.issue:
                out.add(f"({ref.issue})")
        elif ref.issue:
            out.add(f" ({ref.issue})")
        page = _pages(ref.pages, spec.page_dash) or ref.article_number
        if page:
            out.add(f", {page}")
        out.end()
    else:
        if ref.container and ref.type in ("chapter", "conference"):
            out.add(" In ").add(ref.container, "i")
            if ref.number:
                out.add(f", {ref.number}")
            out.end()
        if ref.edition:
            out.add(" " + _sentence(_edition(ref.edition, "ordinal").replace(" ed.", " edition")))
        if ref.type == "thesis" and ref.note:
            out.add(" " + _sentence(ref.note))
        pub = _place_publisher(ref)
        if pub:
            out.add(" " + _sentence(pub))
        if ref.number and ref.type == "report":
            labelled = re.match(r"(?i)(?:report|rep\.|technical|tech\.|no\.)", ref.number)
            out.add(" " + _sentence(ref.number if labelled else f"No. {ref.number}"))
        if ref.pages:
            out.add(" " + _sentence(_pages(ref.pages, spec.page_dash)))
    if ref.type == "web" and ref.url and not ref.doi:
        out.add(f" {ref.url}")
        if ref.accessed:
            out.add(f". Accessed {ref.accessed}")
    elif ref.link:
        out.add(f" {ref.link}")
    if ref.language:
        out.add(f" (In {ref.language})")
    return out.runs


def _jkssc_names(ref: Reference) -> str:
    names = [_name(a, "family_compact") for a in ref.authors]
    if ref.et_al:
        return f"{', '.join(names)} et al." if names else "et al."
    return _join(names, ", ", ", and ")


def _r_jkssc(ref: Reference, spec: StyleSpec) -> list[Run]:
    """J. Korean Soc. Steel Constr. (한국강구조학회 논문집), the official examples::

        Ga, N.D., Lee, G.J., and Cho, A.R. (1996) Composite Behaviors of Shear Studs,
        Journal of Korean Society of Steel Construction, KSSC, Vol.11, No.1,
        pp.111-120 (in Korean).
        Ga, N.D. (2002) Title, Ph.D. Dissertation, University of Steel Structures,
        Korea (in Korean).

    One comma-separated sentence: authors (all of them), year, title, journal,
    society or publisher, volume, issue, pages, DOI, language.
    """
    out = _Out()
    head = _jkssc_names(ref)
    if not head and ref.type == "standard":
        head = ref.publisher or ref.number
    out.add(head)
    out.add((" " if head else "") + f"({_year_text(ref)})")
    title = ref.title
    if title and ref.edition:
        title = f"{title} ({_edition(ref.edition, 'ordinal').replace(' ed.', ' Ed.')})"
    bits: list[str] = []
    if ref.type == "article" and ref.container:
        bits.append(_journal(ref, spec.journal_form))
        if ref.publisher:
            bits.append(ref.publisher)
    elif ref.type in ("chapter", "conference") and ref.container:
        bits.append(ref.container)
        if ref.editors:
            bits.append(f"Edited by {_jkssc_names(replace(ref, authors=ref.editors, et_al=False))}")
    if ref.type == "thesis":
        bits += [b for b in (ref.note, ref.publisher, ref.place) if b]
    elif ref.type != "article":
        if ref.number and ref.number != head:
            labelled = ref.type != "report" or re.search(r"(?i)\breport\b", ref.number)
            bits.append(ref.number if labelled else _report_number(ref))
        bits += [b for b in (ref.publisher, ref.place) if b and b != head]
    if ref.volume:
        bits.append(f"Vol.{ref.volume}")
    if ref.issue:
        bits.append(f"No.{ref.issue}")
    if ref.pages:
        bits.append(f"pp.{_pages(ref.pages, spec.page_dash)}")
    elif ref.article_number:
        bits.append(ref.article_number)
    if ref.type == "web" and ref.url and not ref.doi:
        bits.append(ref.url)
        if ref.accessed:
            bits.append(f"accessed {ref.accessed}")
    elif ref.link:
        bits.append(ref.link)
    if title:
        out.add(f" {title}")
    if bits:
        out.add(", ").add(bits[0], "i" if spec.italic_journal and ref.type == "article" else "")
        out.add("".join(", " + b for b in bits[1:]))
    if ref.language:
        out.add(f" (in {ref.language})")
    out.end()
    return out.runs


def _r_kjcem(ref: Reference, spec: StyleSpec) -> list[Run]:
    """Korean J. Constr. Eng. Manag. (한국건설관리학회 논문집), the regulation and 2026 papers::

        Fischler, M.A., and Bolles, R.C. (1981). "Title." Communications of the ACM,
        24(6), 381-395. https://dx.doi.org/10.1145/358669.358692
        Beltaos, S. (1974). "Turbulent impinging jets." Ph.D. Dissertation, University
        of Alberta, Edmonton, Alberta, Canada.

    The title in quotation marks, the journal (italic) with an optional society,
    volume(issue), pages or article number, and a dx.doi.org link.
    """
    out = _Out()
    head = _ksce_kr_names(ref.authors, ref.et_al)
    if not head and ref.type in ("standard", "report", "book", "web"):
        head = ref.publisher or ref.number
    if head:
        out.add(head + " ")
    out.add(f"({_year_text(ref)}).")
    if ref.title:
        title = ref.title if ref.title.endswith(("?", "!")) else ref.title + "."
        out.add(f' "{title}"')
    if ref.type == "article" and ref.container:
        out.add(" ").add(_journal(ref, spec.journal_form), "i" if spec.italic_journal else "")
        bits = [ref.publisher] if ref.publisher else []
        loc = ref.volume + (f"({ref.issue})" if ref.issue else "")
        if loc:
            bits.append(loc)
        if ref.pages:
            bits.append(_pages(ref.pages, spec.page_dash))
        elif ref.article_number:
            bits.append(ref.article_number)
        out.add("".join(", " + b for b in bits))
    else:
        bits = []
        if ref.container and ref.type in ("chapter", "conference"):
            bits.append(ref.container)
            if ref.editors:
                eds = _join([_name(a, "initials_first") for a in ref.editors], ", ", " and ")
                bits.append(f"{eds}, ed{'s' if len(ref.editors) > 1 else ''}.")
        if ref.edition:
            bits.append(_edition(ref.edition, "ordinal"))
        if ref.type == "thesis" and ref.note:
            bits.append(ref.note)
        if ref.number and ref.number != head:
            bits.append(ref.number)
        if ref.volume:
            bits.append(f"Vol. {ref.volume}")
        bits += [b for b in (ref.publisher, ref.place) if b and b != head]
        if ref.pages:
            bits.append(_pages(ref.pages, spec.page_dash))
        if ref.type == "web" and ref.url and not ref.doi:
            bits.append(f"<{ref.url}>" + (f" ({ref.accessed})" if ref.accessed else ""))
        if bits:
            out.add(" " + ", ".join(bits))
    if ref.language:
        out.add(f" (in {ref.language})")
    out.end()
    if ref.doi:
        out.add(f" https://dx.doi.org/{ref.doi}")
    return out.runs


def _r_technopress(ref: Reference, spec: StyleSpec) -> list[Run]:
    """Techno-Press journals (Steel Compos. Struct., Struct. Eng. Mech.), 2026 guide::

        [1] Mojtabaei, S.M., Becque, J., Hajirasouliha, I. (2021). Behavior and design of
        cold-formed steel bolted connections subjected to combined actions. Journal of
        Structural Engineering, 147(4), 04021013. https://doi.org/10.1061/...
        [2] EN 1994-1-1 (2004). Eurocode 4 - Design of composite steel and concrete
        structures. European Committee for Standardization, Brussels, Belgium.

    Authors separated by commas without "and", no quotation marks or italics, the full
    journal name, volume(issue), pages or article number, and a DOI ending with a period.
    """
    out = _Out()
    names = [_name(a, "family_compact") for a in ref.authors]
    head = ", ".join(names)
    if ref.et_al:
        head = f"{head}, et al." if head else ""
    if not head and ref.type in ("standard", "report", "book", "web"):
        head = ref.number or ref.publisher
    if head:
        out.add(head + " ")
    out.add(f"({_year_text(ref)}).")
    if ref.title:
        out.add(" " + (ref.title if ref.title.endswith(("?", "!", ".")) else ref.title + "."))
    if ref.type == "article" and ref.container:
        out.add(" " + _journal(ref, spec.journal_form))
        loc = ref.volume + (f"({ref.issue})" if ref.issue else "")
        if loc:
            out.add(f", {loc}")
        if ref.pages:
            out.add(f", {_pages(ref.pages, spec.page_dash)}")
        elif ref.article_number:
            out.add(f", {ref.article_number}")
        out.end()
    else:
        bits = []
        if ref.container and ref.type in ("chapter", "conference"):
            bits.append(ref.container)
        if ref.edition:
            bits.append(_edition(ref.edition, "ordinal").replace(" ed.", " Edition"))
        if ref.type == "thesis" and ref.note:
            bits.append(ref.note)
        if ref.number and ref.number != head:
            bits.append(ref.number)
        if ref.volume:
            bits.append(f"Vol. {ref.volume}")
        bits += [b for b in (ref.publisher, ref.place) if b and b != head]
        if ref.pages:
            bits.append(_pages(ref.pages, spec.page_dash))
        if ref.type == "web" and ref.url and not ref.doi:
            bits.append(ref.url)
        if bits:
            out.add(" " + ", ".join(bits))
            out.end()
    if ref.doi:
        out.add(f" https://doi.org/{ref.doi}.")
    return out.runs


def _r_jkta(ref: Reference, spec: StyleSpec) -> list[Run]:
    """J. Korean Tunn. Undergr. Sp. Assoc. (한국터널지하공간학회 논문집) (rules, 2026 papers)::

        1. Lee, Y.J., Bassett, R.H. (2007), “Influence zones for 2D pile-soil-tunnelling
        interaction based on model test and numerical analysis”, Tunnelling and Underground
        Space Technology, Vol. 22, No. 3, pp. 325-342.
        2. Falcone, G., ... (2025), “Title”, Computers and Geotechnics, Vol. 180,
        Art. 107077. https://doi.org/10.1016/j.compgeo.2025.107077

    An alphabetical list numbered "1.": authors separated by commas without "and", the
    year and a comma, the title in curly quotation marks (books and theses unquoted),
    then the journal, volume, number and pages; a DOI follows the final period.
    """
    out = _Out()
    names = [_name(a, "family_compact") for a in ref.authors]
    head = ", ".join(names)
    if ref.et_al:
        head = f"{head}, et al." if head else ""
    if not head and ref.type in ("standard", "report", "book", "web"):
        head = ref.publisher or ref.number
    bits: list[str] = []
    if ref.title:
        quoted = ref.type in ("article", "chapter", "conference")
        bits.append(f"\u201c{ref.title}\u201d" if quoted else ref.title)
    if ref.type == "article" and ref.container:
        bits.append(_journal(ref, spec.journal_form))
    else:
        if ref.container and ref.type == "chapter":
            bits.append(f"In {ref.container}")
        elif ref.container and ref.type == "conference":
            bits.append(ref.container)
        if ref.edition:
            bits.append(_edition(ref.edition, "ordinal").replace(" ed.", " Edition"))
        bits += [b for b in (ref.note, ref.number) if b and b != head]
        bits += [b for b in (ref.publisher, ref.place) if b and b != head]
    if ref.volume:
        bits.append(f"Vol. {ref.volume}")
    if ref.issue:
        bits.append(f"No. {ref.issue}")
    if ref.pages:
        bits.append(f"pp. {_pages(ref.pages, spec.page_dash)}")
    elif ref.article_number:
        bits.append(f"Art. {ref.article_number}")
    if ref.type == "web" and ref.url and not ref.doi:
        bits.append(ref.url)
    out.add((head + " " if head else "") + f"({_year_text(ref)})")
    out.add("".join(", " + b for b in bits))
    out.end()
    _doi(out, ref, final_period=False)
    return out.runs


def _weik_names(ref: Reference) -> str:
    names = [_name(a, "family_compact") for a in ref.authors]
    if ref.et_al:
        return f"{', '.join(names)}, et al." if names else ""
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return _join(names, ", ", ", and ")


def _r_weik(ref: Reference, spec: StyleSpec) -> list[Run]:
    """J. Wind Eng. Inst. Korea (한국풍공학회지), the template and 2026 papers::

        12. Lee, S. and Ham, H.J., “Evaluation of Typhoon Risk on Sandwich Panel
        Building System”, Journal of the Architectural Institute of Korea, Vol.27,
        No.1, pp.77-84, 2011.
        10. Cope, A.D., “Title”, Ph.D. Dissertation, University of Florida, 2004.
        18. Kottegoda, N.T. and Rosso, R., “Title”, McGraw-Hill, New York, 1997.

    Authors, the title in double quotation marks, then the journal (or publisher)
    details, and the year last; a DOI follows the final period.
    """
    out = _Out()
    head = _weik_names(ref)
    if not head and ref.type in ("standard", "report", "book", "web"):
        head = ref.publisher if ref.type != "standard" else (ref.publisher or ref.number)
    bits: list[str] = [head] if head else []
    if ref.title:
        bits.append(f"\u201c{ref.title}\u201d")
    journal = ""
    if ref.type == "article" and ref.container:
        journal = _journal(ref, spec.journal_form)
    elif ref.type in ("chapter", "conference") and ref.container:
        bits.append(ref.container)
        if ref.editors:
            eds = _weik_names(replace(ref, authors=ref.editors, et_al=False))
            bits.append(f"Edited by {eds}")
    tail: list[str] = []
    if ref.type == "thesis":
        tail += [b for b in (ref.note, ref.publisher, ref.place) if b]
    elif ref.type != "article":
        if ref.edition:
            tail.append(_edition(ref.edition, "ordinal").replace(" ed.", " Edition"))
        if ref.number and ref.number != head:
            tail.append(ref.number)
        tail += [b for b in (ref.publisher, ref.place) if b and b != head]
    if ref.volume:
        tail.append(f"Vol.{ref.volume}")
    if ref.issue:
        tail.append(f"No.{ref.issue}")
    if ref.pages:
        tail.append(f"pp.{_pages(ref.pages, spec.page_dash)}")
    elif ref.article_number:
        tail.append(ref.article_number)
    if ref.type == "web" and ref.url and not ref.doi:
        tail.append(ref.url)
        if ref.accessed:
            tail.append(f"accessed {ref.accessed}")
    year = ref.year + ref.year_suffix
    if year:
        tail.append(year)
    out.add(", ".join(bits))
    if journal:
        out.add(", ").add(journal, "i" if spec.italic_journal else "")
    if tail:
        out.add(", " + ", ".join(tail))
    if ref.language:
        out.add(f" (in {ref.language})")
    out.end()
    _doi(out, ref, final_period=False)
    return out.runs


def _nlm_thesis_label(note: str, doctoral: bool = False) -> str:
    if re.fullmatch(
        r"(?i)(?:ph\.?\s?d\.?|doctoral)\s+(?:dissertation|thesis)|dissertation", note or ""
    ):
        return "doctoral dissertation" if doctoral else "dissertation"
    if re.fullmatch(r"(?i)master'?s\s+thesis|m\.\s?s\.?\s+thesis", note or ""):
        return "master's thesis"
    return note or "dissertation"


_MONTHS = {
    m.lower(): m
    for m in ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
}


def _nlm_month(month: str) -> str:
    """'July-Aug.' -> 'Jul-Aug', 'Mar. 2' -> 'Mar 2' (NLM three-letter months)."""

    def short(m):
        return _MONTHS.get(m.group(1)[:3].lower(), m.group(1))

    return re.sub(r"([A-Za-z]+)\.?", short, month or "").strip()


def _nlm_year(ref: Reference, copyright_mark: bool) -> str:
    year = ref.year + ref.year_suffix
    if not year:
        return ""
    date = " ".join(p for p in (year, _nlm_month(ref.month)) if p)
    return f"c{date}" if copyright_mark else date


def _r_nlm(ref: Reference, spec: StyleSpec) -> list[Run]:
    """NLM / Citing Medicine (J. Earthq. Eng. Soc. Korea, 한국지진공학회 논문집)::

        Ghith A, Ezzeldin M, Tait M, El-Dakhakhni W. Shake table seismic performance
        assessment of auxiliary battery power systems using the FEMA 461 protocol.
        J Struct Eng. 2019 Aug;145(8):04019080.
        Federal Emergency Management Agency. Seismic performance assessment of
        buildings. 2nd ed. Washington (DC): Federal Emergency Management Agency;
        c2018 Dec. 340 p. Report No.: FEMA P-58-1.

    Names without periods (all of them, as published), sentence-case elements
    separated by periods, the date as "Year Mon", full page ranges.  A DOI is
    appended as a doi.org link.
    """
    out = _Out()
    kibc = spec.renderer == "jkibc"
    names = [
        re.sub(r"(?<=[A-Z])-(?=[A-Z]$|[A-Z]\b)", "", _name(a, "vancouver")) for a in ref.authors
    ]
    if ref.et_al:
        names.append("et al")
    head = ", ".join(names)
    if not head and ref.type == "standard" and ref.number:
        head = ref.number
    elif not head and ref.type in ("standard", "report", "book", "web"):
        head = ref.publisher
    if head:
        out.add(_sentence(head))
    title = ref.title
    if title and ref.type == "thesis":
        title = f"{title} [{_nlm_thesis_label(ref.note, kibc)}]"
    elif title and ref.type == "web" and not ref.doi:
        title = f"{title} [Internet]"
    if title:
        out.add(" " if out.text else "").add(_sentence(title))
    if ref.type == "article" and ref.container:
        out.add(" " + _sentence(_journal(ref, spec.journal_form)))
        date = _nlm_year(ref, False)
        loc = ref.volume
        if ref.issue:
            loc += f"({ref.issue})"
        if kibc:
            page = _minimal_pages(ref.pages, spec.page_dash) if ref.pages else ""
        else:
            page = _pages(ref.pages, spec.page_dash) if ref.pages else ""
        page = page or ref.article_number
        if page:
            loc = f"{loc}:{page}" if loc else page
        if date:
            out.add(f" {date}")
        if loc:
            out.add(f";{loc}")
        out.end()
    else:
        if ref.container and ref.type in ("chapter", "conference"):
            if ref.editors:
                eds = ", ".join(_name(a, "vancouver") for a in ref.editors)
                label = "editors" if len(ref.editors) > 1 else "editor"
                out.add(f" In: {eds}, {label}. {_sentence(ref.container)}")
            else:
                out.add(f" In: {_sentence(ref.container)}")
        if ref.edition:
            out.add(" " + _edition(ref.edition, "ordinal"))
        pub = _place_publisher(ref)
        date = _nlm_year(ref, not kibc and ref.type not in ("thesis", "web", "misc"))
        if ref.type == "web" and ref.accessed:
            date = f"{date} [cited {ref.accessed}]".strip()
        tail = "; ".join(p for p in (pub, date) if p)
        if tail:
            out.add(f" {_sentence(tail)}")
        if ref.extent:
            count = re.sub(r"(?<=\d) pp\.?$", " p", ref.extent.strip())
            out.add(f" {_sentence(count)}")
        if ref.pages:
            out.add(f" p. {_pages(ref.pages, spec.page_dash)}.")
        if ref.number and ref.number != head:
            number = ref.number
            if ref.type == "report" and not re.match(
                r"(?i)(?:report|rep\.|technical|no\.)", number
            ):
                number = f"Report No.: {number}"
            out.add(f" {_sentence(number)}")
        if ref.type == "web" and ref.url and not ref.doi:
            out.add(f" Available from: {ref.url}")
            return out.runs
    _doi(out, ref, final_period=False)
    return out.runs


def _jaik_names(ref: Reference) -> str:
    names = [_name(a, "family_spaced") for a in ref.authors]
    if ref.et_al:
        return ", ".join(names) + ", et al." if names else ""
    if len(names) >= 2:
        return ", ".join(names[:-1]) + ", & " + names[-1]
    return names[0] if names else ""


def _r_jaik(ref: Reference, spec: StyleSpec) -> list[Run]:
    """J. Archit. Inst. Korea (대한건축학회논문집), the official template and published lists::

        Chung, M. H., Lee, S. J., & Park, J. C. (2021). Zero-Energy planning with modular
        system in residential buildings, Journal of the Architectural Institute of Korea,
        37(10), 159-164.
        Hwang, J. H. (2013). Title, Thesis, Hanyang University, Korea.
        Amemiya, T. (1985). Advanced Econometrics, Cambridge, Harvard University Press, 135.

    APA names and year, then the title and the other elements separated by commas;
    the journal name in full and in italics (book, thesis and report titles in
    italics).  A DOI is appended as a doi.org link after the final period.
    """
    out = _Out()
    head = _jaik_names(ref)
    if not head and ref.type == "standard":
        head = ref.publisher or ref.number
    if head:
        out.add(head if head.endswith(".") else head + ".")
    out.add((" " if head else "") + f"({_year_text(ref)}).")
    title = ref.title
    if ref.type == "standard" and ref.number and ref.number != head:
        title = f"{ref.number}: {title}" if title else ref.number
    italic_title = ref.type in ("book", "thesis", "report")
    if title:
        out.add(" ").add(title, "i" if italic_title else "")
    bits: list[tuple[str, str]] = []
    if ref.type in ("article", "conference", "chapter") and ref.container:
        bits.append(
            (
                ref.container if ref.type != "article" else _journal(ref, spec.journal_form),
                "i" if ref.type == "article" else "",
            )
        )
        if ref.publisher and ref.type in ("article", "conference"):
            bits.append((ref.publisher, ""))
        if ref.volume:
            bits.append((ref.volume + (f"({ref.issue})" if ref.issue else ""), ""))
        if ref.pages:
            bits.append((_pages(ref.pages, spec.page_dash), ""))
        elif ref.article_number:
            bits.append((ref.article_number, ""))
        if ref.type == "chapter" and ref.publisher:
            bits.append((_place_publisher(ref, "publisher_first"), ""))
    elif ref.type == "thesis":
        bits += [(b, "") for b in (ref.note or "Thesis", ref.publisher, ref.place) if b]
    elif ref.type == "standard":
        pub = ref.publisher if ref.publisher != head else ref.publisher
        if ref.place and pub:
            bits.append((f"{ref.place}: {pub}", ""))
        elif pub:
            bits.append((pub, ""))
    else:
        if ref.edition:
            bits.append((_edition(ref.edition, "ordinal"), ""))
        if ref.number:
            bits.append((ref.number, ""))
        bits += [(b, "") for b in (ref.place, ref.publisher) if b and b != head]
        if ref.pages:
            bits.append((_pages(ref.pages, spec.page_dash), ""))
    if ref.extent:
        bits.append((ref.extent.rstrip("."), ""))
    for text, style in bits:
        out.add(", ").add(text, style)
    if ref.type == "web" and ref.url and not ref.doi:
        out.end()
        out.add(f" Retrieved {ref.accessed} from {ref.url}" if ref.accessed else f" {ref.url}")
        return out.runs
    out.end()
    _doi(out, ref, final_period=False)
    return out.runs


def _jksmi_names(ref: Reference) -> str:
    names = [_name(a, "family_spaced") for a in ref.authors]
    if ref.et_al:
        return ", ".join(names) + ", et al." if names else ""
    if len(names) >= 2:
        return ", ".join(names[:-1]) + ", and " + names[-1]
    return names[0] if names else ""


def _r_jksmi(ref: Reference, spec: StyleSpec) -> list[Run]:
    """J. Korea Inst. Struct. Maint. Insp. (한국구조물진단유지관리공학회 논문집), published lists::

        Barone, G., and Frangopol, D. M. (2014), Title, Structural Safety, Elsevier,
        48, 40–50.
        Ministry of Land, Infrastructure and Transport (MOLIT) (2012), Title, MOLIT,
        Sejong, Korea (in Korean).

    Names with spaced initials and ", and" before the last, a comma after the year,
    then comma-separated elements: the journal in full (italic) with its society or
    publisher, ``volume(issue)`` and pages with an en dash.  A Korean-language work
    ends with "(in Korean)"; a DOI is appended as a doi.org link.
    """
    out = _Out()
    head = _jksmi_names(ref)
    if not head and ref.type == "standard":
        head = ref.publisher or ref.number
    out.add(head)
    out.add((" " if head else "") + f"({_year_text(ref)}),")
    if ref.title:
        out.add(" ").add(ref.title, "i" if ref.type in ("book", "report") else "")
    bits: list[tuple[str, str]] = []
    if ref.type in ("article", "conference", "chapter") and ref.container:
        name = _journal(ref, spec.journal_form) if ref.type == "article" else ref.container
        bits.append((name, "i"))
        if ref.type == "chapter" and ref.editors:
            eds = _jksmi_names(replace(ref, authors=ref.editors, et_al=False))
            bits.append((f"Edited by {eds}", ""))
        published = [b for b in (ref.publisher, ref.place) if b]
        if ref.type != "article":
            bits += [(b, "") for b in published]
        elif ref.publisher:
            bits.append((ref.publisher, ""))
        if ref.volume and (ref.type == "article" or not published):
            bits.append((ref.volume + (f"({ref.issue})" if ref.issue else ""), ""))
    elif ref.type == "thesis":
        bits += [(b, "") for b in (ref.note or "Thesis", ref.publisher, ref.place) if b]
    else:
        if ref.edition:
            bits.append((_edition(ref.edition, "ordinal"), ""))
        if ref.number and ref.number != head:
            bits.append((ref.number, ""))
        bits += [(b, "") for b in (ref.publisher, ref.place) if b and b != head]
    if ref.pages:
        bits.append((_pages(ref.pages, spec.page_dash), ""))
    elif ref.article_number:
        bits.append((ref.article_number, ""))
    if ref.extent:
        bits.append((ref.extent.rstrip("."), ""))
    if ref.type == "web" and ref.url and not ref.doi:
        bits.append((ref.url, ""))
        if ref.accessed:
            bits.append((f"Accessed {ref.accessed}", ""))
    for text, style in bits:
        out.add(", ").add(text, style)
    if ref.language:
        out.add(f" (in {ref.language})")
    out.end()
    _doi(out, ref, final_period=False)
    return out.runs


def _coseik_names(ref: Reference) -> str:
    names = [_name(a, "family_compact") for a in ref.authors]
    if ref.et_al:
        return f"{', '.join(names)} et al." if names else ""
    return ", ".join(names)


def _r_coseik(ref: Reference, spec: StyleSpec) -> list[Run]:
    """J. Comput. Struct. Eng. Inst. Korea (한국전산구조공학회 논문집), published lists::

        Elkady, A., Lignos, D.G. (2015) Title, Earthq. Eng. Struct. Dyn., 44(8),
        pp.1289~1307.
        Go, H., Kim, H.-J. (2025) Title, Eng. Struct., 343, p.121200.
        Connor, J.J. (1976) Analysis of Structural Member System, Ronald Press Company,
        New York, p.342.

    All authors without "and", no comma after the year, then comma-separated elements;
    pages with a tilde ("pp.a~b"), an article number or page count as "p.N".  The
    journal, proceedings and book names are italic (official rules).  A DOI is
    appended as a doi.org link after the final period.
    """
    out = _Out()
    head = _coseik_names(ref)
    if not head and ref.type == "standard":
        head = ref.publisher or ref.number
    out.add(head)
    out.add((" " if head else "") + f"({_year_text(ref)})")
    if ref.title:
        out.add(" ").add(ref.title, "i" if ref.type == "book" else "")
    bits: list[tuple[str, str]] = []
    if ref.type == "chapter" and ref.container:
        bits.append((ref.container, "i"))
        if ref.editors:
            eds = _coseik_names(replace(ref, authors=ref.editors, et_al=False))
            bits.append((f"Edited by {eds}", ""))
        bits += [(b, "") for b in (ref.publisher, ref.place) if b]
    elif ref.type in ("article", "conference") and ref.container:
        name = _journal(ref, spec.journal_form) if ref.type == "article" else ref.container
        bits.append((name, "i" if spec.italic_journal else ""))
        if ref.volume:
            bits.append((ref.volume + (f"({ref.issue})" if ref.issue else ""), ""))
        elif ref.issue:
            bits.append((f"({ref.issue})", ""))
    elif ref.type == "thesis":
        bits += [(b, "") for b in (ref.note, ref.publisher, ref.place) if b]
    else:
        if ref.edition:
            bits.append((_edition(ref.edition, "ordinal"), ""))
        if ref.number and ref.number != head:
            bits.append((ref.number, ""))
        bits += [(b, "") for b in (ref.publisher, ref.place) if b and b != head]
    if ref.pages:
        page = _pages(ref.pages, "~")
        bits.append(((f"pp.{page}" if "~" in page else f"p.{page}"), ""))
    elif ref.article_number:
        bits.append((f"p.{ref.article_number}", ""))
    elif ref.extent:
        count = re.sub(r"(?i)\s*(?:pp?|pages)\.?$", "", ref.extent.strip()).strip()
        bits.append((f"p.{count}" if count.isdigit() else count, ""))
    for text, style in bits:
        out.add(", ").add(text, style)
    if ref.type == "web" and ref.url and not ref.doi:
        out.add(f", {ref.url}")
        if ref.accessed:
            out.add(f" (accessed {ref.accessed})")
    out.end()
    _doi(out, ref, final_period=False)
    return out.runs


def _aci_names(ref: Reference) -> str:
    names = [_name(a, "family_spaced") for a in ref.authors]
    if ref.et_al:
        return "; ".join(names) + ", et al." if names else "et al."
    if len(names) == 2:
        return f"{names[0]}, and {names[1]}"
    return _join(names, "; ", "; and ")


def _r_aci(ref: Reference, spec: StyleSpec, parenthetical: bool = False) -> list[Run]:
    out = _Out()
    head = _aci_names(ref)
    if ref.type == "standard" and ref.number and not ref.authors:
        head = ref.number
    out.add(head)
    year = ref.year + ref.year_suffix
    if parenthetical and year:
        out.add(f", {year}")
    if ref.title:
        out.add(", " if out.text else "").add(f"“{ref.title},”")
    bits = []
    if ref.type == "article" and ref.container:
        bits.append(_journal(ref, spec.journal_form))
        if ref.volume:
            bits.append(f"V. {ref.volume}")
        if ref.issue:
            bits.append(f"No. {ref.issue}")
        month = ref.month
        if re.fullmatch(r"(?:Jan|Feb|Mar|Apr|Aug|Sep|Sept|Oct|Nov|Dec)", month):
            month += "."
        date = month if parenthetical else " ".join(p for p in (month, year) if p)
        if date:
            bits.append(date)
        if ref.pages:
            bits.append(f"pp. {_pages(ref.pages, spec.page_dash)}")
        elif ref.article_number:
            bits.append(f"Article No. {ref.article_number}")
    else:
        if ref.container and ref.type in ("chapter", "conference"):
            bits.append(ref.container)
        if ref.edition:
            bits.append(_edition(ref.edition, "aci"))
        if ref.type == "thesis" and ref.note:
            bits.append(ref.note)
        if _designation(ref):
            bits.append(ref.number)
        bits += [p for p in (ref.publisher, ref.place) if p]
        if year and not parenthetical:
            bits.append(year)
        if ref.pages:
            bits.append(f"pp. {_pages(ref.pages, spec.page_dash)}")
        if ref.extent:
            bits.append(ref.extent.rstrip("."))
    if bits:
        out.add(" " + ", ".join(bits))
    if out.text.endswith(",”"):
        out.runs[-1] = (out.runs[-1][0][:-2] + ".”", out.runs[-1][1])
    else:
        out.end()
    if ref.doi:
        out.add(f" doi: {ref.doi}")
    elif ref.url:
        out.add(f" {ref.url}")
    return out.runs


def _r_wiley(ref: Reference, spec: StyleSpec) -> list[Run]:
    out = _Out()
    authors, et_al = _authors(ref, spec)
    names = [_name(a, "vancouver") for a in authors]
    if et_al:
        names.append("et al")
    if ref.type == "standard" and ref.number and not ref.authors:
        names = [ref.number]
    out.add(_sentence(", ".join(names)) if names else "")
    book = ref.type in ("book", "report", "thesis", "standard")
    if ref.title:
        out.add(" " if out.text else "")
        if book:
            out.add(ref.title, "i")
            if ref.edition:
                out.add(f" ({_edition(ref.edition, 'wiley')})")
            out.end()
        else:
            out.add(_sentence(ref.title))
    year = ref.year + ref.year_suffix
    if ref.type == "article" and ref.container:
        out.add(" ").add(_journal(ref, spec.journal_form), "i" if spec.italic_journal else "")
        if year:
            out.add(f" {year}")
        vol = ref.volume + (f"({ref.issue})" if ref.issue else "")
        page = _pages(ref.pages, spec.page_dash) or ref.article_number
        if vol:
            out.add(f"; {vol}")
            if page:
                out.add(f":{page}")
        elif page:
            out.add(f"; {page}")
        out.end()
    else:
        bits = []
        if ref.container and ref.type in ("chapter", "conference"):
            bits.append(("In " if ref.type == "chapter" or ref.editors else "") + ref.container)
        if _designation(ref):
            bits.append(ref.number)
        if ref.type == "thesis" and ref.note:
            bits.append(ref.note)
        if ref.type in ("chapter", "conference"):
            bits += [p for p in (ref.publisher, ref.place) if p]
        else:
            pub = _place_publisher(ref, "publisher_first")
            if pub:
                bits.append(pub)
        if year:
            bits.append(year)
        text = ", ".join(bits)
        if ref.pages:
            text += f"; {_pages(ref.pages, spec.page_dash)}"
        if text:
            out.add(" " + _sentence(text))
    _doi(out, ref, final_period=False)
    return out.runs


def _r_mdpi(ref: Reference, spec: StyleSpec) -> list[Run]:
    out = _Out()
    authors, et_al = _authors(ref, spec)
    names = [_name(a, "family_compact") for a in authors]
    if et_al:
        names.append("et al.")
    if ref.type == "standard" and ref.number and not ref.authors:
        names = [ref.number]
    out.add(_sentence("; ".join(names)) if names else "")
    year = ref.year + ref.year_suffix
    book = ref.type in ("book", "report", "thesis", "standard")
    if ref.title:
        out.add(" " if out.text else "")
        if book:
            out.add(ref.title, "i")
            if ref.edition:
                out.add(", " + _edition(ref.edition, "ordinal"))
        else:
            out.add(_sentence(ref.title))
    if ref.type == "article" and ref.container:
        out.add(" ").add(_journal(ref, spec.journal_form), "i")
        if year:
            out.add(" ").add(year, "b")
        if ref.volume:
            out.add(", ").add(ref.volume, "i")
            if spec.include_issue and ref.issue:
                out.add(f"({ref.issue})")
        page = _pages(ref.pages, spec.page_dash) or ref.article_number
        if page:
            out.add(f", {page}")
        out.end()
    else:
        if ref.container and ref.type in ("chapter", "conference"):
            out.add(" In ").add(ref.container, "i")
        pub = _place_publisher(ref, "publisher_first")
        if book:
            number = _report_number(ref) if _designation(ref) else ""
            tail = "; ".join(p for p in (pub, number) if p)
            if year:
                tail = f"{tail}, {year}" if tail else year
            out.add(f"; {tail}" if tail else "")
        else:
            tail = ", ".join(p for p in (pub, year) if p)
            if tail:
                out.add(f"; {tail}" if ref.container else f" {tail}")
        if ref.pages:
            out.add(f"; pp. {_pages(ref.pages, spec.page_dash)}")
        out.end()
    _doi(out, ref, final_period=True)
    return out.runs


def _vancouver_names(authors: list[Author]) -> list[str]:
    """'Spencer BF, Jr' (suffix after a comma, as SAGE and Springer print it)."""
    out = []
    for a in authors:
        name = _name(replace(a, suffix=""), "vancouver")
        comma = "" if a.suffix.startswith("(") else ","
        out.append(f"{name}{comma} {a.suffix}" if a.suffix and not a.literal else name)
    return out


def _r_springer(ref: Reference, spec: StyleSpec) -> list[Run]:
    """Springer Nature Basic (Bull. Earthq. Eng.; numbered for Mater. Struct.)::

        Chang Z, Wu H, Li W (2025) Title. Bull Earthq Eng 23:1349–1369.
        https://doi.org/10.1007/s10518-025-02101-4
        Ruan L, Zheng X, Luo Y et al (2025) Title. Mater Struct 58:339. https://doi.org/...
        Clough RW, Penzien J (2003) Dynamics of structures, 3rd edn. Computers and
        Structures Inc, Berkeley

    ISO 4 abbreviations without points, ``Volume(Issue):pages`` without spaces, and a
    DOI link without a final period.  Books end without a period.
    """
    out = _Out()
    authors, et_al = _authors(ref, spec)
    head = ", ".join(_vancouver_names(authors))
    if et_al:
        head = f"{head} et al" if head else "et al"
    if not head and ref.type in ("standard", "report", "book", "web"):
        head = ref.number or ref.publisher
    out.add(f"{head} ({_year_text(ref)})" if head else f"({_year_text(ref)})")
    title = ref.title
    if title and ref.edition:
        title = f"{title}, {_edition(ref.edition, 'wiley')}"
    if title:
        out.add(" " + _sentence(title))
    if ref.type == "article" and ref.container:
        out.add(" " + _journal(ref, spec.journal_form))
        loc = ref.volume + (f"({ref.issue})" if ref.issue else "")
        page = _pages(ref.pages, spec.page_dash) or ref.article_number
        if loc:
            out.add(f" {loc}" + (f":{page}" if page else ""))
        elif page:
            out.add(f" {page}")
        out.end()
    else:
        if ref.container and ref.type in ("chapter", "conference"):
            eds = ""
            if ref.editors:
                eds = ", ".join(_vancouver_names(ref.editors))
                eds += " (eds) " if len(ref.editors) > 1 else " (ed) "
            out.add(f" In: {eds}{_sentence(ref.container)}")
        bits = []
        if ref.type == "thesis" and ref.note:
            bits.append(ref.note)
        if ref.number and ref.number != head:
            bits.append(ref.number)
        bits += [b for b in (ref.publisher, ref.place) if b and b != head]
        if ref.pages:
            bits.append(f"pp {_pages(ref.pages, spec.page_dash)}")
        if bits:
            out.add(" " + ", ".join(bits))
    if ref.link:
        out.add(f" {ref.link}")
    return out.runs


def _r_build_simul(ref: Reference, spec: StyleSpec) -> list[Run]:
    """Building Simulation (Tsinghua University Press)::

        Li G, Liu D, Hu A, et al. (2024). Title. Building Simulation, 17: 1359–1377.
        Mahdavi A, Spasojevic B (2007). Title. In: Proceedings of the 10th IBPSA
        Conference, Beijing, China, pp.1175–1181.

    At most three authors, then ", et al."; the full journal name, ``Volume: pages``
    without the issue.  The journal prints no DOI; a known DOI follows the entry
    (kept for verification).
    """
    out = _Out()
    authors, et_al = _authors(ref, spec)
    head = ", ".join(_vancouver_names(authors))
    if et_al:
        head = f"{head}, et al." if head else "et al."
    if not head and ref.type in ("standard", "report", "book", "web"):
        head = ref.number or ref.publisher
    out.add(f"{head} ({_year_text(ref)})." if head else f"({_year_text(ref)}).")
    if ref.title:
        out.add(" " + _sentence(ref.title))
    bits = []
    if ref.type == "article" and ref.container:
        bits.append(_journal(ref, spec.journal_form))
        page = _pages(ref.pages, spec.page_dash) or ref.article_number
        if ref.volume:
            bits.append(f"{ref.volume}: {page}" if page else ref.volume)
        elif page:
            bits.append(page)
    else:
        if ref.container and ref.type in ("chapter", "conference"):
            bits.append(f"In: {ref.container}")
        if ref.edition:
            bits.append(_edition(ref.edition, "ordinal"))
        if ref.type == "thesis" and ref.note:
            bits.append(ref.note)
        if ref.number and ref.number != head:
            bits.append(ref.number)
        bits += [b for b in (ref.publisher, ref.place) if b and b != head]
        if ref.pages:
            bits.append(f"pp.{_pages(ref.pages, spec.page_dash)}")
    if bits:
        out.add(" " + ", ".join(bits))
    out.end()
    if ref.link:
        out.add(f" {ref.link}")
    return out.runs


def _r_emerald(ref: Reference, spec: StyleSpec) -> list[Run]:
    """Emerald Harvard (Eng. Constr. Archit. Manag.)::

        Jeelani, I., Han, K. and Albert, A. (2020), “Title”, Engineering, Construction
        and Architectural Management, Vol. 27 No. 8, pp. 1853-1876, doi: https://doi.org/...
        Bandura, A. (1986), Title, Prentice-Hall, Englewood Cliffs, NJ.

    All authors, " and " without a comma before the last, a comma after the year, the
    article title in curly quotes, ``Vol. V No. N``, bare article numbers and
    ``doi: https://doi.org/...``.
    """
    out = _Out()
    head = _join([_name(a, "family_compact") for a in ref.authors], ", ", " and ")
    if ref.et_al:
        head = f"{head} et al." if head else "et al."
    if not head and ref.type in ("standard", "report", "book", "web"):
        head = ref.number or ref.publisher
    out.add(f"{head} ({_year_text(ref)})" if head else f"({_year_text(ref)})")
    bits = []
    if ref.title:
        quoted = ref.type in ("article", "chapter", "conference")
        bits.append(f"“{ref.title}”" if quoted else ref.title)
    if ref.type == "article" and ref.container:
        bits.append(_journal(ref, spec.journal_form))
        if ref.volume:
            issue = ""
            if ref.issue:
                issue = (" Nos " if re.search(r"[-/–]", ref.issue) else " No. ") + ref.issue
            bits.append(f"Vol. {ref.volume}{issue}")
        if ref.pages:
            bits.append(f"pp. {_pages(ref.pages, spec.page_dash)}")
        elif ref.article_number:
            bits.append(ref.article_number)
    else:
        if ref.editors:
            eds = _join([_name(a, "family_compact") for a in ref.editors], ", ", " and ")
            bits.append(f"in {eds} ({'Eds' if len(ref.editors) > 1 else 'Ed.'})")
        if ref.container and ref.type in ("chapter", "conference"):
            bits.append(ref.container)
        if ref.edition:
            bits.append(_edition(ref.edition, "ordinal"))
        if ref.type == "thesis" and ref.note:
            bits.append(ref.note)
        if ref.number and ref.number != head:
            bits.append(ref.number)
        bits += [b for b in (ref.publisher, ref.place) if b and b != head]
        if ref.pages:
            bits.append(f"pp. {_pages(ref.pages, spec.page_dash)}")
    if ref.doi:
        bits.append(f"doi: {ref.doi_url}")
    elif ref.url:
        bits.append(f"available at: {ref.url}")
    if bits:
        out.add(", " + ", ".join(bits))
    out.add(".")
    return out.runs


def _chicago_title(title: str, mark: str) -> str:
    return f"“{title}”" if title.endswith(("?", "!")) else f"“{title}{mark}”"


def _r_wiley_chicago_numbered(ref: Reference, spec: StyleSpec) -> list[Run]:
    """Wiley Chicago, numbered (Struct. Control Health Monit.)::

        [1] Y. Bao and H. Li, “Title,” Structural Health Monitoring 20, no. 4 (2021):
        1353–1372, https://doi.org/10.1177/1475921720972416.
        [4] I. Goodfellow, Y. Bengio, and A. Courville, Deep Learning (MIT Press, 2016),
        https://www.deeplearningbook.org.

    Initials first, the full journal name without a comma, ``Volume, no. Issue (Year):
    pages`` and a comma before the DOI.
    """
    out = _Out()
    authors, et_al = _authors(ref, spec)
    names = [_name(a, "initials_first_spaced") for a in authors]
    head = _join(names, ", ", " and " if len(names) == 2 else ", and ")
    if et_al:
        head = f"{', '.join(names)}, et al." if names else "et al."
    if not head and ref.type in ("standard", "report", "book", "web"):
        head = ref.number or ref.publisher
    out.add(head)
    year = ref.year + ref.year_suffix
    if ref.type in ("article", "chapter", "conference"):
        if ref.title:
            out.add((", " if head else "") + _chicago_title(ref.title, ","))
        if ref.type == "article" and ref.container:
            loc = _journal(ref, spec.journal_form)
            if ref.volume:
                loc += f" {ref.volume}"
            if ref.issue:
                loc += f", no. {ref.issue}"
            if year:
                loc += f" ({year})"
            page = _pages(ref.pages, spec.page_dash) or ref.article_number
            out.add(f" {loc}" + (f": {page}" if page else ""))
        elif ref.container:
            out.add(f" in {ref.container}")
            where = ", ".join(p for p in (_place_publisher(ref), year) if p)
            if where and not re.search(rf"\b{year}\b", ref.container):
                out.add(f" ({where})")
            if ref.pages:
                out.add(f", {_pages(ref.pages, spec.page_dash)}")
        elif year:
            out.add(f" ({year})")
    else:
        title = ref.title
        if ref.edition:
            title = f"{title}, {_edition(ref.edition, 'ordinal')}"
        if ref.type == "thesis" and ref.note:
            title = f"{title} ({ref.note}"
            where = ", ".join(p for p in (ref.publisher, year) if p)
            title += f", {where})" if where else ")"
        else:
            where = ", ".join(
                p
                for p in (ref.number if ref.number != head else "", _place_publisher(ref), year)
                if p
            )
            title = f"{title} ({where})" if where else title
        out.add((", " if head else "") + title)
    if ref.link:
        out.add(f", {ref.link}")
    if out.text.endswith(",”"):
        out.runs[-1] = (out.runs[-1][0][:-2] + ".”", out.runs[-1][1])
    else:
        out.end()
    return out.runs


def _r_sage_vancouver(ref: Reference, spec: StyleSpec) -> list[Run]:
    """SAGE Vancouver (Struct. Health Monit.)::

        3. Yeum CM, Dyke SJ, Benes B, et al. Title. J Perform Constr Facil 2019; 33(1):
        04018103.
        5. Forsyth D, Ponce J. Title. 2nd ed. Boston: Pearson, 2012.

    More than three authors become the first three + "et al."; NLM abbreviations
    without points, ``Year; Volume(Issue): pages``.  The journal prints no DOI; a known
    DOI follows the entry (kept for verification).
    """
    out = _Out()
    authors, et_al = _authors(ref, spec)
    names = _vancouver_names(authors)
    if et_al:
        names.append("et al")
    if not names and ref.type in ("standard", "report", "book", "web"):
        names = [ref.number or ref.publisher]
    if names:
        out.add(_sentence(", ".join(names)))
    if ref.title:
        out.add((" " if out.text else "") + _sentence(ref.title))
    year = ref.year + ref.year_suffix
    if ref.type == "article" and ref.container:
        out.add(" " + _journal(ref, spec.journal_form))
        if year:
            out.add(f" {year}")
        loc = ref.volume + (f"({ref.issue})" if ref.issue else "")
        page = _pages(ref.pages, spec.page_dash) or ref.article_number
        if loc:
            out.add(f"; {loc}" + (f": {page}" if page else ""))
        elif page:
            out.add(f"; {page}")
        out.end()
    elif ref.type == "conference" and ref.container:
        bits = [f"In: {ref.container}", year]
        if ref.pages:
            bits.append(f"pp. {_pages(ref.pages, spec.page_dash)}")
        out.add(" " + _sentence(", ".join(b for b in bits if b)))
        where = _place_publisher(ref) or ref.extra
        if where:
            out.add(" " + _sentence(where))
    elif ref.type == "thesis":
        bits = [ref.note, ref.publisher, ref.place, year]
        out.add(" " + _sentence(", ".join(b for b in bits if b)))
    else:
        if ref.container and ref.type == "chapter":
            eds = ""
            if ref.editors:
                eds = ", ".join(_vancouver_names(ref.editors))
                eds += " (eds) " if len(ref.editors) > 1 else " (ed.) "
            out.add(f" In: {eds}{_sentence(ref.container)}")
        if ref.edition:
            out.add(" " + _edition(ref.edition, "ordinal"))
        if ref.number and ref.number not in names:
            out.add(" " + _sentence(ref.number))
        bits = [_place_publisher(ref), year]
        if ref.pages:
            bits.append(f"pp. {_pages(ref.pages, spec.page_dash)}")
        if any(bits):
            out.add(" " + _sentence(", ".join(b for b in bits if b)))
    if ref.link:
        out.add(f" {ref.link}")
    return out.runs


def _r_chicago_author_date(ref: Reference, spec: StyleSpec) -> list[Run]:
    """Wiley Chicago author-date (Earthquake Spectra)::

        Graves, R., and A. Pitarka. 2016. “Title.” Bulletin of the Seismological Society
        of America 106, no. 5: 2136–2153. https://doi.org/10.1785/0120160088.
        ASCE/SEI. 2022. Title. American Society of Civil Engineers.

    The ASCE name list, cut to three + ", et al." above five authors; curly quotes, the
    full journal name without a comma and ``Volume, no. Issue: pages``.
    """
    out = _Out()
    authors, et_al = _authors(ref, spec)
    head = _asce_names(replace(ref, authors=authors, et_al=et_al))
    if not head and ref.type in ("standard", "report", "book", "web"):
        head = ref.publisher or ref.number
    out.add(_sentence(head) if head else "")
    out.add((" " if head else "") + _sentence(_year_text(ref)))
    if ref.type in ("article", "chapter", "conference"):
        if ref.title:
            out.add(" " + _chicago_title(ref.title, "."))
        if ref.type == "article" and ref.container:
            out.add(" " + _journal(ref, spec.journal_form))
            if ref.volume:
                out.add(f" {ref.volume}")
            if ref.issue:
                out.add(f", no. {ref.issue}")
            page = _pages(ref.pages, spec.page_dash) or ref.article_number
            if page:
                out.add(f": {page}" if ref.volume or ref.issue else f" {page}")
        elif ref.container:
            out.add(f" In {ref.container}")
            if ref.editors:
                eds = _join([_name(a, "initials_first_spaced") for a in ref.editors], ", ", " and ")
                out.add(f", edited by {eds}")
            if ref.pages:
                out.add(f", {_pages(ref.pages, spec.page_dash)}")
            pub = _place_publisher(ref)
            if pub:
                out.add(". " + pub)
        out.end()
    else:
        if ref.title:
            out.add(" " + _sentence(ref.title))
        if ref.edition:
            out.add(" " + _edition(ref.edition, "ordinal"))
        if ref.type == "thesis" and ref.note:
            out.add(" " + _sentence(ref.note))
        if ref.number and ref.number != head:
            out.add(" " + _sentence(ref.number))
        pub = _place_publisher(ref)
        if pub and pub != head:
            out.add(" " + _sentence(pub))
    _doi(out, ref, final_period=True)
    return out.runs


def _r_ieee(ref: Reference, spec: StyleSpec) -> list[Run]:
    """IEEE numbered (ISSCC, Symposium on VLSI, IEDM)::

        [5] J. Zhu and P. R. Kinget, “Title,” IEEE JSSC, vol. 51, no. 12, pp. 3137-3151, 2016.
        [1] Z. Zhou et al., IEEE TED, vol. 71, no. 8, pp. 4445–4452, 2024, doi: 10.1109/....

    ``ieeetran`` (NDSS, S&P, ICSE ...) lists every author with ``, and`` before the last
    of three or more.  Spaced initials, the first author + "et al." for three or more
    (``ieee``), the venue as written,
    ``vol., no., pp., year`` and a plain ``doi:`` when one is known (the VLSI template
    requires it).  An entry printed without a title (VLSI, IEDM) stays without one.
    """
    out = _Out()
    authors, et_al = _authors(ref, spec)
    names = [_name(a, "initials_first_spaced") for a in authors]
    serial = spec.renderer == "ieeetran" and len(names) > 2
    head = _join(names, ", ", ", and " if serial else " and ")
    if et_al:
        head = f"{head} et al." if head else "et al."
    if not head and ref.type in ("standard", "report", "book", "web"):
        head = ref.number or ref.publisher
    year = ref.year
    if ref.container and ref.type in ("article", "conference", "chapter"):
        if ref.title:
            mark = "" if ref.title.endswith(("?", "!")) else ","
            out.add(f"{head}, “{ref.title}{mark}” " if head else f"“{ref.title}{mark}” ")
        elif head:
            out.add(f"{head}, ")
        bits = [_journal(ref, spec.journal_form)]
        if ref.volume:
            bits.append(f"vol. {ref.volume}")
        if ref.issue:
            bits.append(f"no. {ref.issue}")
        if ref.pages:
            bits.append(f"pp. {_pages(ref.pages, spec.page_dash)}")
        elif ref.article_number:
            bits.append(f"Art. no. {ref.article_number}")
        bits.append(year)
        out.add(", ".join(b for b in bits if b))
    else:
        details = details_text(ref)
        out.add(", ".join(b for b in (head, ref.title, details) if b))
    if ref.doi:
        out.add(f", doi: {ref.doi}")
    elif ref.url:
        out.add(f", {ref.url}")
    out.add(".")
    return out.runs


def _natbib_names(names: list[str], et_al: bool, sep: str = ", ", last: str = ", and ") -> str:
    if et_al:
        return sep.join(names + ["et al."]) if names else "et al."
    return _join(names, sep, " and " if len(names) == 2 and sep == ", " else last)


def _r_natbib(ref: Reference, spec: StyleSpec) -> list[Run]:
    """natbib lists (CVPR, ICCV, NeurIPS: ``cvf``; ICLR: ``iclr``; ICML: ``icml``)::

        [18] Ondřej Chum and Jiří Matas. Title. Journal, 30(8):1472–1482, 2008.
        Downs, J. J. and Vogel, E. F. Title. Journal, 17(3):245–255, 1993.

    Given names as written (``icml``: surname and initials), ``, and`` before the last of
    three or more authors, the journal in italics, ``Volume(Issue):pages`` and the year
    last.  Proceedings read ``In Booktitle, pages a–b, year`` (``pp.`` for ICLR and ICML).
    The lists print no DOI; a known DOI follows the entry (kept for verification).
    ``acl`` moves the year after the authors (``Name Surname. 2021. Title.``); ``vgtc``
    spaces the initials; ``lipics``, ``alpha`` and ``vgtc`` print the DOI as their
    ``doi_format`` says (``doi:X.`` / ``doi: X``).
    """
    out = _Out()
    fmt = {"icml": "family_spaced", "vgtc": "initials_first_spaced"}.get(spec.renderer, "full")
    names = [_name(a, fmt) for a in ref.authors]
    if spec.renderer == "icml" and len(names) == 2 and not ref.et_al:
        head = " and ".join(names)
    else:
        head = _natbib_names(names, ref.et_al)
    if not head and ref.type in ("standard", "report", "book", "web"):
        head = ref.number or ref.publisher
    if head:
        out.add(_sentence(head) + " ")
    year = ref.year + ref.year_suffix
    if spec.renderer == "acl":
        out.add(f"{year}. " if year else "")
        year = ""
    out.add(_sentence(ref.title))
    page = _pages(ref.pages, spec.page_dash) or ref.article_number
    if ref.type == "article" and ref.container:
        out.add(" ").add(_journal(ref, spec.journal_form), "i")
        loc = ref.volume + (f"({ref.issue})" if ref.issue else "")
        if loc and page:
            loc += f":{page}"
        tail = ", ".join(b for b in (loc or page, year) if b)
        if tail:
            out.add(f", {tail}.")
        else:
            out.end()
    elif ref.container and ref.type in ("conference", "chapter"):
        word = "pages" if spec.renderer == "cvf" else "pp."
        bits = [f"In {ref.container}", f"{word} {page}" if page else ""]
        pub = [b for b in (ref.publisher, ref.place) if b]
        if pub:
            out.add(" " + ", ".join(b for b in bits if b) + ". " + ", ".join(pub + [year]) + ".")
        else:
            out.add(" " + ", ".join(b for b in [*bits, year] if b) + ".")
    else:
        bits = [details_text(ref, with_year=False), year]
        out.add(" " + _sentence(", ".join(b for b in bits if b)))
    _link(out, ref, spec)
    return out.runs


def _link(out: _Out, ref: Reference, spec: StyleSpec) -> None:
    """The DOI as the style prints it (``doi_format``), else the DOI or URL link."""
    if ref.doi and spec.doi_format:
        out.add(" " + spec.doi_format.format(doi=ref.doi))
    elif ref.link:
        out.add(f" {ref.link}")


def _r_lncs(ref: Reference, spec: StyleSpec) -> list[Run]:
    """Springer LNCS (splncs04; ECCV)::

        23. Geiger, A., Lenz, P., Stiller, C., Urtasun, R.: Title. The International
        Journal of Robotics Research **32**(11), 1231–1237 (2013)

    Surname and compact initials separated by commas (no "and"), a colon, the journal
    as written with the volume in bold, ``(Issue), pages (Year)`` and no final period;
    a DOI follows as ``(Year). https://doi.org/...``.
    Proceedings read ``In: Booktitle. pp. a–b. Publisher (Year)``, with a comma before
    the pages when the name ends in a series volume (``LNCS, vol. 9351, pp. a–b``).
    """
    out = _Out()
    names = [_name(a, "family_compact") for a in ref.authors]
    head = ", ".join(names + (["et al."] if ref.et_al else []))
    if not head and ref.type in ("standard", "report", "book", "web"):
        head = ref.number or ref.publisher
    if head:
        out.add(f"{head}: ")
    out.add(_sentence(ref.title))
    year = f"({ref.year}{ref.year_suffix})" if ref.year else ""
    page = _pages(ref.pages, spec.page_dash) or ref.article_number
    if ref.type == "article" and ref.container:
        out.add(" " + _journal(ref, spec.journal_form))
        if ref.volume:
            out.add(" ").add(ref.volume, "b")
        if ref.issue:
            out.add(f"({ref.issue})")
        if page:
            out.add(f", {page}")
        out.add(f" {year}" if year else "")
    else:
        details = details_text(replace(ref, container="", pages="", editors=[]), with_year=False)
        if ref.container and ref.type in ("conference", "chapter"):
            in_series = ref.pages and re.search(r", vol\. \w+$", ref.container)
            bare = not ref.pages and not details
            name = ref.container + "," if in_series else _sentence(ref.container)
            out.add(f" In: {ref.container if bare else name}")
            if ref.pages:
                out.add(f" pp. {page}{'.' if details else ''}")
        if details:
            out.add(f" {details}")
        out.add(f" {year}" if year else "")
    if ref.doi:
        out.add(f". {ref.doi_url}" if out.text else ref.doi_url)
    elif ref.url:
        out.add(f" {ref.url}")
    return out.runs


def _r_aaai(ref: Reference, spec: StyleSpec) -> list[Run]:
    """AAAI author-year (aaai2027.bst)::

        Fan, J.; Ni, Y.; Zhao, D.; Hang, P.; and Sun, J. 2025c. Title. Journal, 26(3):
        3700–3712.

    Surname and spaced initials separated by semicolons, ``; and`` before the last, the
    year (with its a/b/c suffix) after the authors, the journal in italics and
    ``Volume(Issue): pages``.  The list prints no DOI; a known DOI follows the entry.
    """
    out = _Out()
    names = [_name(a, "family_spaced") for a in ref.authors]
    head = _natbib_names(names, ref.et_al, "; ", "; and ")
    if not head and ref.type in ("standard", "report", "book", "web"):
        head = ref.number or ref.publisher
    if head:
        out.add(_sentence(head) + " ")
    out.add(_sentence(_year_text(ref)) + " " + _sentence(ref.title))
    page = _pages(ref.pages, spec.page_dash) or ref.article_number
    if ref.type == "article" and ref.container:
        out.add(" ").add(_journal(ref, spec.journal_form), "i")
        loc = ref.volume + (f"({ref.issue})" if ref.issue else "")
        if loc or page:
            out.add(", " + ": ".join(b for b in (loc, page) if b))
        out.end()
    elif ref.container and ref.type in ("conference", "chapter"):
        out.add(" " + _sentence(", ".join(b for b in (f"In {ref.container}", page) if b)))
        pub = ", ".join(b for b in (ref.publisher, ref.place) if b)
        if pub:
            out.add(" " + _sentence(pub))
    else:
        details = details_text(ref, with_year=False)
        if details:
            out.add(" " + _sentence(details))
    if ref.link:
        out.add(f" {ref.link}")
    return out.runs


def _r_acm(ref: Reference, spec: StyleSpec) -> list[Run]:
    """ACM Reference Format (acmart; KDD)::

        [14] Bryan Lim, Sercan Ö Arık, Nicolas Loeff, and Tomas Pfister. 2021. Title.
        International journal of forecasting 37, 4 (2021), 1748–1764.

    Given names first, the year after the authors and again after ``Volume, Issue``, the
    journal in italics and the DOI link when known.  Proceedings read
    ``In Booktitle. Publisher, Place, pages``.  ``acmtog`` is the same list unnumbered;
    ``month`` keeps ``(Oct. 1979)`` and ``doi_format`` prints ``doi:10...`` (PACMPL).
    """
    out = _Out()
    names = [_name(a, "full") for a in ref.authors]
    head = _natbib_names(names, ref.et_al)
    if not head and ref.type in ("standard", "report", "book", "web"):
        head = ref.number or ref.publisher
    if head:
        out.add(_sentence(head) + " ")
    year = ref.year + ref.year_suffix
    if year:
        out.add(f"{year}. ")
    out.add(_sentence(ref.title))
    page = _pages(ref.pages, spec.page_dash) or ref.article_number
    if ref.type == "article" and ref.container:
        out.add(" ").add(_journal(ref, spec.journal_form), "i")
        loc = ref.volume + (f", {ref.issue}" if ref.issue else "")
        month = f"{ref.month} " if spec.month and ref.month else ""
        loc += f" ({month}{year})" if year else ""
        out.add(" " + ", ".join(b for b in (loc.strip(), page) if b) + ".")
    elif ref.container and ref.type in ("conference", "chapter"):
        out.add(f" In {_sentence(ref.container)}")
        bits = [ref.publisher, ref.place, page]
        if any(bits):
            out.add(" " + _sentence(", ".join(b for b in bits if b)))
    else:
        details = details_text(ref, with_year=False)
        if details:
            out.add(" " + _sentence(details))
    _link(out, ref, spec)
    return out.runs


def _r_author_date_generic(ref: Reference, spec: StyleSpec) -> list[Run]:
    """Legacy author_date: ``Bre, F., Gimenez, J.M. (2018). Title. Journal, 158, 1-2.``"""
    out = _Out()
    names = [_name(a, "legacy_family") for a in ref.authors]
    head = ", ".join(names)
    if ref.et_al:
        head = f"{head}, et al." if head else "et al."
    if ref.type == "standard" and ref.number and not ref.authors:
        head = ref.number
    if ref.year:
        out.add(f"{head} ({ref.year}{ref.year_suffix}).")
    else:
        out.add(_sentence(head))
    out.add(" " + _sentence(ref.title))
    if ref.type == "article" and ref.container:
        j = ref.container
        if ref.volume:
            j += f", {ref.volume}"
            if ref.issue:
                j += f"({ref.issue})"
        elif ref.issue:
            j += f", ({ref.issue})"
        page = ref.pages or ref.article_number
        if page:
            j += f", {page}"
        out.add(" " + _sentence(j))
        if ref.extra:
            out.add(" " + _sentence(ref.extra))
    else:
        details = details_text(ref, with_year=False)
        if details:
            out.add(" " + _sentence(details))
    if ref.link:
        out.add(" " + ref.link)
    return out.runs


def render_runs(ref, style, number: int = 1) -> list[Run]:
    """Render one reference (string or :class:`Reference`) as styled runs, with its label."""
    spec = style_for_journal(style)
    ref = parse_reference(ref)
    label = spec.label.format(n=number, alpha=_alpha_label(ref)) if spec.label else ""
    if not ref.parsed:
        return ([(label, "")] if label else []) + _unparsed(ref)
    renderer = {
        "elsevier_with_titles": lambda r: _r_elsevier_numbered(r, spec),
        "numbered": lambda r: _r_elsevier_numbered(r, spec, generic=True),
        "elsevier_vancouver": lambda r: _r_elsevier_vancouver(r, spec),
        "elsevier_harvard": lambda r: _r_elsevier_harvard(r, spec),
        "apa": lambda r: _r_apa(r, spec),
        "apa_generic": lambda r: _r_apa(r, spec, generic=True),
        "author_date": lambda r: _r_author_date_generic(r, spec),
        "asce": lambda r: _r_asce(r, spec),
        "ksce_kr": lambda r: _r_ksce_kr(r, spec),
        "kosham": lambda r: _r_ksce_kr(r, spec),
        "ijhe": lambda r: _r_ksce_kr(r, spec),
        "jkta": lambda r: _r_jkta(r, spec),
        "jkci": lambda r: _r_jkci(r, spec),
        "jkssc": lambda r: _r_jkssc(r, spec),
        "nlm": lambda r: _r_nlm(r, spec),
        "jkibc": lambda r: _r_nlm(r, spec),
        "weik": lambda r: _r_weik(r, spec),
        "technopress": lambda r: _r_technopress(r, spec),
        "kjcem": lambda r: _r_kjcem(r, spec),
        "jaik": lambda r: _r_jaik(r, spec),
        "coseik": lambda r: _r_coseik(r, spec),
        "jksmi": lambda r: _r_jksmi(r, spec),
        "aci": lambda r: _r_aci(r, spec),
        "aci_parenthetical": lambda r: _r_aci(r, spec, parenthetical=True),
        "wiley": lambda r: _r_wiley(r, spec),
        "mdpi": lambda r: _r_mdpi(r, spec),
        "springer_basic": lambda r: _r_springer(r, spec),
        "springer_basic_numbered": lambda r: _r_springer(r, spec),
        "build_simul": lambda r: _r_build_simul(r, spec),
        "emerald_harvard": lambda r: _r_emerald(r, spec),
        "wiley_chicago_numbered": lambda r: _r_wiley_chicago_numbered(r, spec),
        "sage_vancouver": lambda r: _r_sage_vancouver(r, spec),
        "chicago_author_date": lambda r: _r_chicago_author_date(r, spec),
        "ieee": lambda r: _r_ieee(r, spec),
        "ieeetran": lambda r: _r_ieee(r, spec),
        "acl": lambda r: _r_natbib(r, spec),
        "lipics": lambda r: _r_natbib(r, spec),
        "alpha": lambda r: _r_natbib(r, spec),
        "vgtc": lambda r: _r_natbib(r, spec),
        "acmtog": lambda r: _r_acm(r, spec),
        "oup": lambda r: _r_elsevier_vancouver(r, spec),
        "cvf": lambda r: _r_natbib(r, spec),
        "iclr": lambda r: _r_natbib(r, spec),
        "icml": lambda r: _r_natbib(r, spec),
        "lncs": lambda r: _r_lncs(r, spec),
        "aaai": lambda r: _r_aaai(r, spec),
        "acm": lambda r: _r_acm(r, spec),
    }[spec.renderer]
    runs = renderer(ref)
    return ([(label, "")] if label else []) + runs


def _alpha_label(ref: Reference) -> str:
    """BibTeX alpha label: 'Bom65' (one author), 'BDS22' (two to four), 'GHL+18' (more)."""
    families = [a.family or a.literal for a in ref.authors if a.family or a.literal]
    if not families:
        families = [ref.number or ref.publisher or ref.title]
    if len(families) == 1 and not ref.et_al:
        head = re.sub(r"\W", "", families[0])[:3]
    else:
        head = "".join(f[:1] for f in families[: 3 if len(families) > 4 else 4])
        head += "+" if len(families) > 4 or ref.et_al else ""
    return head + ref.year[-2:] + ref.year_suffix


def render(ref, style, number: int = 1, markup: bool = False) -> str:
    """Render one reference in *style* (a journal key, guideline or renderer name).

    With ``markup=True`` italic/bold parts are wrapped in ``*...*``/``**...**``.
    """
    runs = render_runs(ref, style, number)
    return runs_to_markup(runs) if markup else "".join(t for t, _ in runs)


format_reference = render


def _sort_key(ref: Reference) -> tuple:
    names = tuple(
        (a.family or a.literal).casefold() + " " + a.initials().casefold() for a in ref.authors
    ) or ((ref.number or ref.publisher or ref.title).casefold(),)
    single_two = len(ref.authors) <= 2 and not ref.et_al
    return (
        names[0],
        0 if single_two else 1,
        names if single_two else (),
        ref.year or "9999",
        ref.title.casefold(),
    )


def _disambiguation_key(ref: Reference) -> tuple:
    if len(ref.authors) <= 2 and not ref.et_al:
        names = tuple((a.family or a.literal).casefold() for a in ref.authors)
    else:
        names = ((ref.first_author or "").casefold(), "et al.")
    return names, ref.year


def order_references(refs: list[Reference], spec: StyleSpec) -> list[int]:
    """Indices of *refs* in list order: alphabetical for author-date styles."""
    if spec.numbered:
        return list(range(len(refs)))
    if spec.renderer == "alpha":
        return sorted(range(len(refs)), key=lambda i: (_alpha_label(refs[i]).casefold(), i))
    return sorted(range(len(refs)), key=lambda i: (_sort_key(refs[i]), i))


def format_references(
    references,
    journal_key,
    markup: bool = False,
    sort: bool = True,
    disambiguate: bool = True,
    variant: str | None = None,
    return_order: bool = False,
):
    """Format a reference list in a journal's style.

    *references* may be strings (any supported layout), :class:`Reference`
    objects or a newline-separated string.  Numbered styles keep the given
    order (citation order) and renumber from 1; author-date styles are sorted
    alphabetically by author and year (``sort=False`` keeps the given order)
    and get ``2020a``/``2020b`` suffixes for same-author, same-year entries.
    References that cannot be parsed are kept verbatim (only their label
    changes).  With ``return_order=True`` the result is ``(strings, order)``
    where ``order[k]`` is the input index of output entry ``k``.
    """
    spec = style_for_journal(journal_key, variant)
    if isinstance(references, (list, tuple)):
        items = [r for r in references if isinstance(r, Reference)]
        if len(items) != len(references):
            items = [
                r if isinstance(r, Reference) else parse_reference(r)
                for r in references
                if isinstance(r, Reference) or (r is not None and str(r).strip())
            ]
    else:
        items = [parse_reference(r) for r in normalize_references(references)]
    if disambiguate:
        items = [replace(r, year_suffix="") if r.parsed and r.year_suffix else r for r in items]
    order = order_references(items, spec) if sort else list(range(len(items)))
    ordered = [items[i] for i in order]
    cites_numbers = spec.numbered or ("{n}" in spec.label and spec.renderer != "jkta")
    if disambiguate and not cites_numbers:
        ordered = _add_year_suffixes(ordered)
    out = [render(ref, spec, n, markup=markup) for n, ref in enumerate(ordered, 1)]
    return (out, order) if return_order else out


def _add_year_suffixes(refs: list[Reference]) -> list[Reference]:
    groups: dict = {}
    for i, ref in enumerate(refs):
        if ref.parsed and ref.year:
            groups.setdefault(_disambiguation_key(ref), []).append(i)
    out = list(refs)
    for indices in groups.values():
        if len(indices) < 2:
            continue
        indices = sorted(indices, key=lambda i: refs[i].title.casefold())
        for n, i in enumerate(indices):
            out[i] = replace(refs[i], year_suffix="abcdefghijklmnopqrstuvwxyz"[n % 26])
    return out


def reference_runs(text: str, journal_key=None) -> list[Run]:
    """Styled runs for a reference string as written in ``paper_content``.

    Explicit ``*italic*``/``**bold**`` markup wins.  Otherwise, when the
    journal's style italicises journal names (APA, ASCE, Wiley, MDPI and some
    Elsevier journals), the journal name found by the parser is italicised in
    place -- the text itself is never changed.
    """
    text = "" if text is None else str(text)
    runs = parse_markup(text)
    if len(runs) != 1 or runs[0][1] or journal_key is None:
        return runs
    try:
        spec = style_for_journal(journal_key)
    except (UnknownJournalError, ValueError):
        return runs
    if not spec.italic_journal:
        return runs
    ref = parse_reference(text)
    if not ref.parsed or ref.type != "article" or not ref.container:
        return runs
    plain = text
    start = plain.find(ref.title) + len(ref.title) if ref.title and ref.title in plain else 0
    pos = plain.find(ref.container, start)
    if pos < 0:
        return runs
    end = pos + len(ref.container)
    return [r for r in ((plain[:pos], ""), (plain[pos:end], "i"), (plain[end:], "")) if r[0]]


def plain_text(text: str) -> str:
    """Reference text without markup."""
    return strip_markup(text)
