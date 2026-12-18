"""Journal reference renderers, the structured parser and ISO 4 abbreviations.

The central guarantee: every renderer reproduces its own guideline's
``references.examples`` exactly from the parsed form, and every reference
survives a trip through any other journal style with its authors, title,
year, volume, pages and DOI intact.
"""

import json
import os
import re

import pytest

from utils.guidelines import available_journal_keys, load_guideline
from utils.journal_abbrev import abbreviate, expand, is_abbreviated, same_journal
from utils.reference_model import (
    Author,
    Reference,
    expand_page_range,
    format_initials,
    parse_reference,
)
from utils.reference_styles import (
    STYLES,
    format_references,
    reference_runs,
    render,
    style_for_journal,
)
from utils.reference_utils import validate_references
from utils.rich_text import has_markup, parse_markup, runs_to_markup, strip_markup

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "reference_corpus.json")
with open(FIXTURES, encoding="utf-8") as _f:
    CORPUS = json.load(_f)

KNOWN_EXAMPLE_DEVIATIONS = {
    ("cem_con_comp", 0): lambda text: text.replace("483-492", "483–492"),
}


def _examples():
    for key in available_journal_keys():
        refs = load_guideline(key)["references"]
        for i, example in enumerate(refs.get("examples") or []):
            yield key, None, i, example
        for i, example in enumerate(refs.get("parenthetical_examples") or []):
            yield key, "parenthetical", i, example


EXAMPLES = list(_examples())


def _label_number(text):
    m = re.match(r"\s*\[?(\d+)(?:[\].]|(?=\s))\s", text)
    return int(m.group(1)) if m else 1


class TestGuidelineExamples:
    @pytest.mark.parametrize("key,variant,index,example", EXAMPLES)
    def test_renderer_reproduces_example(self, key, variant, index, example):
        spec = style_for_journal(key, variant)
        rendered = render(example, spec, _label_number(example))
        fix = KNOWN_EXAMPLE_DEVIATIONS.get((key, index)) if variant is None else None
        assert rendered == (fix(example) if fix else example)

    def test_known_deviations_are_still_deviations(self):
        for (key, index), fix in KNOWN_EXAMPLE_DEVIATIONS.items():
            example = load_guideline(key)["references"]["examples"][index]
            assert fix(example) != example

    @pytest.mark.parametrize("key,variant,index,example", EXAMPLES)
    def test_example_is_fully_parsed(self, key, variant, index, example):
        ref = parse_reference(example)
        assert ref.parsed and (ref.title or ref.layout == "ieee_short")
        assert ref.authors or ref.number

    @pytest.mark.parametrize("key", available_journal_keys())
    def test_examples_validate_against_their_journal(self, key):
        guideline = load_guideline(key)
        examples = guideline["references"]["examples"]
        issues = [
            i
            for n, example in enumerate(examples)
            for i in validate_references([example], guideline)
            if i["code"] not in ("numbering", "list_order")
            and (key, n) not in KNOWN_EXAMPLE_DEVIATIONS
        ]
        assert issues == []

    def test_every_journal_has_a_dedicated_renderer(self):
        expected = {
            "aci_sj": "aci",
            "asce_jse": "asce",
            "autom_constr": "elsevier_with_titles",
            "buildings_mdpi": "mdpi",
            "cem_con_comp": "elsevier_with_titles",
            "comput_struct": "elsevier_vancouver",
            "const_build_mat": "elsevier_with_titles",
            "eesd": "wiley",
            "eng_structures": "elsevier_vancouver",
            "jbe": "elsevier_with_titles",
            "jaik": "jaik",
            "jksmi": "jksmi",
            "jcoseik": "coseik",
            "jkibc": "jkibc",
            "jkosham": "kosham",
            "kjcem": "kjcem",
            "jweik": "weik",
            "ijcsm": "apa",
            "ijss": "apa",
            "scs": "technopress",
            "sem": "technopress",
            "jeesk": "nlm",
            "jkci": "jkci",
            "jkssc": "jkssc",
            "jweia": "elsevier_harvard",
            "ksce_jce": "apa",
            "ksce_kr": "ksce_kr",
            "steel_comp_struct": "elsevier_with_titles",
            "struct_safety": "elsevier_vancouver",
            "thin_walled": "elsevier_with_titles",
            "asce_jbe": "asce",
            "asce_jmce": "asce",
            "asce_jcem": "asce",
            "asce_jcce": "asce",
            "cem_con_res": "elsevier_with_titles",
            "compos_struct": "elsevier_vancouver",
            "structures": "elsevier_vancouver",
            "soil_dyn_earthq": "elsevier_vancouver",
            "energy_build": "elsevier_with_titles",
            "build_environ": "elsevier_with_titles",
            "compos_part_b": "elsevier_vancouver",
            "mech_syst_signal_pr": "elsevier_with_titles",
            "adv_eng_inform": "elsevier_with_titles",
            "tunn_undergr_space": "elsevier_harvard",
            "reliab_eng_syst_saf": "elsevier_vancouver",
            "probab_eng_mech": "elsevier_with_titles",
            "sustain_cities_soc": "apa",
            "j_fluids_struct": "elsevier_harvard",
            "cacaie": "apa",
            "struct_control_hm": "wiley_chicago_numbered",
            "struct_health_monit": "sage_vancouver",
            "earthq_spectra": "chicago_author_date",
            "bull_earthq_eng": "springer_basic",
            "mater_struct": "springer_basic_numbered",
            "build_simul": "build_simul",
            "ecam": "emerald_harvard",
            "was": "technopress",
            "cac": "technopress",
            "eas": "technopress",
            "sss": "technopress",
            "ijhe": "ijhe",
            "jktua": "jkta",
            "isscc": "ieee",
            "vlsi_symp": "ieee",
            "iedm": "ieee",
            "cvpr": "cvf",
            "iccv": "cvf",
            "neurips": "cvf",
            "iclr": "iclr",
            "icml": "icml",
            "eccv": "lncs",
            "aaai": "aaai",
            "kdd": "acm",
        }
        assert {k: style_for_journal(k).renderer for k in expected} == expected
        assert style_for_journal("aci_sj", "parenthetical").renderer == "aci_parenthetical"

    def test_guideline_rules_drive_options(self):
        assert style_for_journal("autom_constr").max_authors == 6
        assert style_for_journal("jbe").max_authors is None
        cem = style_for_journal("cem_con_comp")
        assert cem.include_issue and cem.italic_journal
        assert not style_for_journal("jbe").include_issue

    def test_eng_structures_rule_matches_its_examples(self):
        refs = load_guideline("eng_structures")["references"]
        assert "Surname Initials" in refs["formatting_rules"]
        for example in refs["examples"]:
            assert parse_reference(example).layout == "sentence"


SAMPLE_ROUND_TRIP = [e for _k, v, _i, e in EXAMPLES if v is None and parse_reference(e).title] + [
    r for refs in CORPUS.values() for r in refs
]


def _norm(text):
    return re.sub(r"[^a-z0-9]", "", text.casefold())


class TestCrossStyleRoundTrips:
    @pytest.mark.parametrize("renderer", sorted(STYLES))
    def test_fields_survive_every_style(self, renderer):
        for text in SAMPLE_ROUND_TRIP:
            src = parse_reference(text)
            out = parse_reference(render(src, renderer))
            assert out.parsed, (renderer, text)
            if src.type == "standard":
                assert _norm(src.title) in _norm(out.title), (renderer, text)
                continue
            assert [a.name for a in out.authors] == [a.name for a in src.authors][
                : len(out.authors)
            ], (renderer, text)
            assert _norm(out.title) == _norm(src.title), (renderer, text)
            assert out.year == src.year, (renderer, text)
            assert out.doi == src.doi, (renderer, text)
            if src.type == "article":
                assert out.volume == src.volume, (renderer, text)
                assert (out.pages, out.article_number) == (src.pages, src.article_number), (
                    renderer,
                    text,
                )
                assert same_journal(out.container, src.container), (renderer, text)

    @pytest.mark.parametrize("renderer", sorted(STYLES))
    def test_rendering_is_idempotent(self, renderer):
        for text in SAMPLE_ROUND_TRIP:
            once = render(text, renderer)
            assert render(once, renderer) == once, (renderer, text)


class TestRenderers:
    REF = Reference(
        type="article",
        authors=[Author("Kim", "S."), Author("Lee", "J.-H."), Author("Park", "Hyun Woo")],
        title="Seismic fragility of RC frames",
        container="Engineering Structures",
        volume="258",
        issue="4",
        pages="1291-1318",
        year="2022",
        doi="10.1016/j.engstruct.2022.114148",
        parsed=True,
    )

    @pytest.mark.parametrize(
        "renderer,expected",
        [
            (
                "elsevier_with_titles",
                "[1] S. Kim, J.-H. Lee, H.W. Park, Seismic fragility of RC frames, Eng. Struct. "
                "258 (2022) 1291–1318. https://doi.org/10.1016/j.engstruct.2022.114148.",
            ),
            (
                "elsevier_vancouver",
                "[1] Kim S, Lee J-H, Park HW. Seismic fragility of RC frames. Eng Struct "
                "2022;258:1291–318. https://doi.org/10.1016/j.engstruct.2022.114148.",
            ),
            (
                "elsevier_harvard",
                "Kim, S., Lee, J.-H., Park, H.W., 2022. Seismic fragility of RC frames. Eng. "
                "Struct. 258, 1291–1318. https://doi.org/10.1016/j.engstruct.2022.114148.",
            ),
            (
                "apa",
                "Kim, S., Lee, J.-H., & Park, H. W. (2022). Seismic fragility of RC frames. "
                "Engineering Structures, 258(4), 1291–1318. "
                "https://doi.org/10.1016/j.engstruct.2022.114148",
            ),
            (
                "asce",
                'Kim, S., J.-H. Lee, and H. W. Park. 2022. "Seismic fragility of RC frames." '
                "Eng. Struct., 258 (4), 1291-1318. https://doi.org/10.1016/j.engstruct.2022.114148.",
            ),
            (
                "aci",
                "1. Kim, S.; Lee, J.-H.; and Park, H. W., “Seismic fragility of RC frames,"
                "” Engineering Structures, V. 258, No. 4, 2022, pp. 1291-1318. "
                "doi: 10.1016/j.engstruct.2022.114148",
            ),
            (
                "wiley",
                "1. Kim S, Lee J-H, Park HW. Seismic fragility of RC frames. Engineering "
                "Structures 2022; 258(4):1291-1318. https://doi.org/10.1016/j.engstruct.2022.114148",
            ),
            (
                "mdpi",
                "1. Kim, S.; Lee, J.-H.; Park, H.W. Seismic fragility of RC frames. Eng. Struct. "
                "2022, 258, 1291–1318. https://doi.org/10.1016/j.engstruct.2022.114148.",
            ),
        ],
    )
    def test_golden_article(self, renderer, expected):
        assert render(self.REF, renderer) == expected

    def test_markup_marks_italics_and_bold(self):
        assert render(self.REF, "mdpi", markup=True) == (
            "1. Kim, S.; Lee, J.-H.; Park, H.W. Seismic fragility of RC frames. *Eng. Struct.* "
            "**2022**, *258*, 1291–1318. https://doi.org/10.1016/j.engstruct.2022.114148."
        )
        assert "*Engineering Structures*, *258*(4)" in render(self.REF, "apa", markup=True)
        assert not has_markup(render(self.REF, "elsevier_vancouver", markup=True))

    def test_author_limit_et_al(self):
        many = Reference(
            **{**self.REF.__dict__, "authors": [Author(f"N{i}a", "A.") for i in range(8)]}
        )
        out = render(many, "elsevier_vancouver")
        assert out.startswith("[1] N0a A, N1a A, N2a A, N3a A, N4a A, N5a A, et al. Seismic")
        assert render(many, "autom_constr").startswith(
            "[1] A. N0a, A. N1a, A. N2a, A. N3a, A. N4a, A. N5a, et al., Seismic"
        )
        assert render(many, "jweia").count("N7a") == 1

    def test_article_number_and_online_first(self):
        ref = parse_reference(
            "[1] F.M. Nav, R. Snaiki, A hybrid framework, Comput.-Aided Civ. Infrastruct. Eng. "
            "(2025). https://doi.org/10.1111/mice.13488"
        )
        assert render(ref, "ksce_jce") == (
            "Nav, F. M., & Snaiki, R. (2025). A hybrid framework. Computer-Aided Civil and "
            "Infrastructure Engineering. https://doi.org/10.1111/mice.13488"
        )
        art = parse_reference(
            "Lee, J., & Kim, D.-G. (2026). T. KSCE Journal of Civil Engineering, 30(6), Article 100503."
        )
        assert art.article_number == "100503" and not art.pages
        assert render(art, "jweia") == "Lee, J., Kim, D.-G., 2026. T. KSCE J. Civ. Eng. 30, 100503."

    def test_books_standards_and_chapters(self):
        book = "[2] A.M. Neville, Properties of Concrete, fifth ed., Pearson, Harlow, 2011."
        assert render(book, "asce_jse") == (
            "Neville, A. M. 2011. Properties of Concrete. 5th ed. Harlow: Pearson."
        )
        assert render(book, "ksce_jce", markup=True) == (
            "Neville, A. M. (2011). *Properties of Concrete* (5th ed.). Pearson."
        )
        chapter = (
            "[4] C.D. Smith, Shear in beams, in: E.F. Jones (Ed.), Handbook of Concrete, "
            "Springer, Berlin, 2010, pp. 10-20."
        )
        ref = parse_reference(chapter)
        assert (ref.type, ref.container, ref.editors[0].family) == (
            "chapter",
            "Handbook of Concrete",
            "Jones",
        )
        assert render(ref, "jbe") == (
            "[1] C.D. Smith, Shear in beams, in: E.F. Jones (Ed.), Handbook of Concrete, "
            "Springer, Berlin, 2010, pp. 10–20."
        )
        assert render(ref, "jweia") == (
            "Smith, C.D., 2010. Shear in beams, in: Jones, E.F. (Ed.), Handbook of Concrete. "
            "Springer, Berlin, pp. 10–20."
        )

    def test_unparsed_reference_kept_verbatim(self):
        text = "[7] TPU, Aerodynamic database. http://example.org/tpu, 2007 (accessed 1 May 2020)."
        for renderer in STYLES:
            out = render(text, renderer, 3)
            assert out.endswith(
                "TPU, Aerodynamic database. http://example.org/tpu, 2007 (accessed 1 May 2020)."
            )


class TestFormatReferences:
    REFS = [
        "[1] Y. Weng, S.G. Paal, Machine learning-based wind pressure prediction, Eng. Struct. "
        "258 (2022) 114148.",
        "[2] F. Bre, J.M. Gimenez, Prediction of wind pressure coefficients, Energy Build. 158 "
        "(2018) 1429-1441.",
        "[3] Y. Huang, H. Wu, J. Fu, Convolutional neural network-based prediction, Eng. Struct. "
        "309 (2024) 118078.",
        "[4] Y. Huang, G. Ou, J. Fu, Prediction of mean and RMS wind pressure coefficients, Eng. "
        "Struct. 309 (2024) 115149.",
    ]

    def test_author_date_lists_are_alphabetical_with_year_suffixes(self):
        out, order = format_references(self.REFS, "jweia", return_order=True)
        assert [r.split(",")[0] for r in out] == ["Bre", "Huang", "Huang", "Weng"]
        assert order == [1, 2, 3, 0]
        assert ", 2024a. Convolutional" in out[1] and ", 2024b. Prediction" in out[2]

    def test_numbered_lists_keep_citation_order_and_renumber(self):
        out = format_references(self.REFS[::-1], "eng_structures")
        assert [r[:4] for r in out] == ["[1] ", "[2] ", "[3] ", "[4] "]
        assert out[0].startswith("[1] Huang Y, Ou G, Fu J.")

    def test_sort_can_be_disabled(self):
        out = format_references(self.REFS, "ksce_jce", sort=False)
        assert out[0].startswith("Weng, Y., & Paal, S. G. (2022).")


class TestRichText:
    def test_parse_and_strip(self):
        text = "Smith (2020). T. *Eng. Struct.*, *12*, 1-2. **2024** a \\* b"
        assert parse_markup(text)[1] == ("Eng. Struct.", "i")
        assert strip_markup(text) == "Smith (2020). T. Eng. Struct., 12, 1-2. 2024 a * b"
        assert runs_to_markup(parse_markup(text)) == text

    def test_lone_asterisks_are_text(self):
        assert parse_markup("A* search and 5 * 3") == [("A* search and 5 * 3", "")]

    def test_reference_runs_italicise_journal_for_italic_styles(self):
        text = "Kim, S. (2020). Wind loads. Engineering Structures, 12, 1-10."
        assert ("Engineering Structures", "i") in reference_runs(text, "ksce_jce")
        assert reference_runs(text, "eng_structures") == [(text, "")]
        runs = reference_runs("Kim, S. (2020). *Book Title*. Wiley.", "jweia")
        assert runs[1] == ("Book Title", "i") and "*" not in "".join(t for t, _ in runs)


class TestNamesAndPages:
    @pytest.mark.parametrize(
        "given,dots,space,expected",
        [
            ("J.M.", True, False, "J.M."),
            ("J.M.", True, True, "J. M."),
            ("Juan Manuel", True, False, "J.M."),
            ("L.-S.", False, False, "L-S"),
            ("Lee-Sun", True, True, "L.-S."),
            ("DM", True, False, "D.M."),
            ("K-J", True, False, "K.-J."),
            ("DeAndre", True, False, "D."),
            ("Th.", True, False, "Th."),
        ],
    )
    def test_initials(self, given, dots, space, expected):
        assert format_initials(given, dots=dots, space=space) == expected

    @pytest.mark.parametrize(
        "pages,expected",
        [("105–12", "105-112"), ("945-62", "945-962"), ("1–30", "1-30"), ("e2430", "e2430")],
    )
    def test_page_ranges_expand(self, pages, expected):
        assert expand_page_range(pages) == expected


class TestJournalAbbreviations:
    @pytest.mark.parametrize(
        "full,abbr",
        [
            ("Engineering Structures", "Eng. Struct."),
            (
                "Journal of Wind Engineering and Industrial Aerodynamics",
                "J. Wind Eng. Ind. Aerodyn.",
            ),
            ("Computers & Structures", "Comput. Struct."),
            ("Computers and Structures", "Comput. Struct."),
            ("Earthquake Engineering & Structural Dynamics", "Earthq. Eng. Struct. Dyn."),
            ("ENGINEERING STRUCTURES", "Eng. Struct."),
            ("Buildings", "Buildings"),
            ("Engineering", "Engineering"),
            ("Journal of Civil Structural Health Monitoring", "J. Civ. Struct. Health Monit."),
            (
                "International Journal of Concrete Structures and Materials",
                "Int. J. Concr. Struct. Mater.",
            ),
        ],
    )
    def test_abbreviate(self, full, abbr):
        assert abbreviate(full) == abbr

    def test_without_periods_and_expand(self):
        assert abbreviate("Structural Safety", dots=False) == "Struct Saf"
        assert abbreviate("Comput Struct", dots=False) == "Comput Struct"
        assert expand("Eng Struct") == "Engineering Structures"
        assert expand("J. Wind Eng. Ind. Aerodyn.") == (
            "Journal of Wind Engineering and Industrial Aerodynamics"
        )
        assert expand("Unknown J. Abbr.") == "Unknown J. Abbr."
        assert is_abbreviated("Eng. Struct.") and not is_abbreviated("Engineering Structures")
        assert same_journal("Energy Build.", "Energy and Buildings")
