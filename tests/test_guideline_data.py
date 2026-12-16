"""Pin journal-guideline values that were checked against the official author
guides (sources and dates in guidelines/SOURCES.md)."""

import os
import re

import pytest

from utils.guidelines import (
    DEFAULT_GUIDELINES_DIR,
    available_journal_keys,
    load_guideline,
    reference_style_family,
    validate_guideline,
)

ELSEVIER = [
    k for k in available_journal_keys() if "elsevier" in load_guideline(k)["publisher"].lower()
]
AI_SECTION = "Declaration of generative AI and AI-assisted technologies in the manuscript preparation process"

#: DOI -> title of every example reference, as registered at Crossref (checked 2026-12-02).
EXAMPLE_DOIS = {
    "10.4334/JKCI.2026.38.5.583": "Point Cloud-Based Method for Flatness and Levelness Evaluation",
    "10.7781/kjoss.2026.38.5.261": "Fire-Resistance Behavior of Steel Beams under Battery Fire",
    "10.5000/EESK.2026.30.6.241": "Seismic Response Analysis of a Battery Rack",
    "10.4334/JKCI.2024.36.6.553": "Precast Concrete Seismic Hollow Columns",
    "10.11112/JKSMI.2026.30.5.1": "Reinforcement Corrosion Levels in Concrete",
    "10.7734/COSEIK.2026.39.5.283": "Equivalent Single-Degree-of-Freedom Model",
    "10.5345/JKIBC.2018.18.6.577": "Performance Evaluation and Field Application of Synthetic",
    "10.5345/JKIBC.2022.22.4.415": "Human Error in Fatal Construction Accidents",
    "10.9798/KOSHAM.2026.26.5.341": "Resilience-Based Framework for Optimal Bridge Restoration",
    "10.6106/KJCEM.2026.27.5.135": "RGB-D Camera-based Work Area Recognition Technology",
    "10.1016/j.aei.2019.100993": "BIM-based task-level planning for robotic brick assembly",
    "10.1145/358669.358692": "Random sample consensus",
    "10.37109/weik.2025.29.2.17": "Moment-Based Aerodynamic Force Balance Method",
    "10.1016/j.cemconres.2006.05.027": "Failure mechanisms and tensile relaxation of bonded concrete",
    "10.1186/s40069-026-00950-0": "Structured Prompt and Agent AI Framework",
    "10.1016/j.cemconcomp.2020.103602": "shrinkage-induced restrained stresses in UHPC",
    "10.1016/j.jcsr.2020.106505": "Buckling solutions for compression members",
    "10.1007/978-3-642-36868-4": "Optimum Design of Steel Structures",
    "10.1007/s13296-025-01009-8": "Cold-Formed High-Strength Steel",
    "10.1061/(ASCE)ST.1943-541X.0002966": "cold-formed steel bolted connections",
    "10.12989/sem.2013.45.6.803": "structural assessment of steel buildings under explosions",
    "10.1016/0013-7944(85)90052-9": "Fracture characteristics of three metals",
    "10.1179/174328506X109149": "lead/zinc slag for use in cemented mine backfill",
    # ksce_kr: the official example writes "river bed"; Crossref registers "Riverbed".
    "10.1061/(ASCE)0733-9429(1989)115:11(1521)": "evolution for bedload sediment mixtures",
    "10.1680/iicep.1961.11304": "application of statistical concepts to the wind loading of structures",
    "10.1016/j.jweia.2022.105027": "Explainable Machine Learning (XML) to predict external wind",
    "10.1016/j.jweia.2008.02.058": "AIJ guidelines for practical applications of CFD",
    "10.1016/j.engstruct.2018.01.008": "Classification of failure mode and prediction of shear",
    "10.1016/j.engstruct.2022.115178": "stochastic subspace identification method",
    "10.1016/j.strusafe.2008.06.020": "Aleatory or epistemic? Does it matter?",
    "10.1016/j.strusafe.2011.01.002": "AK-MCS: An active learning reliability method",
    "10.1016/S0266-8920(01)00019-4": "small failure probabilities in high dimensions",
    "10.1016/S0045-7949(99)00214-X": "An evaluation of the MITC shell elements",
    "10.1016/j.compstruc.2004.02.004": "MITC isotropic triangular shell finite elements",
    "10.1016/j.compstruc.2022.106761": "physics-informed neural networks and extreme learning",
    "10.1016/j.conbuildmat.2014.04.117": "recycled aggregates from construction and demolition",
    "10.1016/j.conbuildmat.2025.144648": "fiber-reinforced concrete under varied temperature",
    "10.1016/j.conbuildmat.2024.137884": "compressive strength prediction of industrial concrete",
    "10.1016/j.jcsr.2003.11.006": "Experiments on stainless steel hollow sections",
    "10.1016/S0143-974X(00)00014-6": "short concrete filled high strength steel box columns",
    "10.1016/j.jcsr.2004.05.002": "slender concrete filled high strength steel box columns",
    "10.1016/j.tws.2006.03.013": "finite strip method: Derivation",
    "10.1016/j.tws.2006.03.014": "finite strip method: Application and examples",
    "10.1016/j.tws.2024.112873": "cold-formed steel built-up columns using machine learning",
    "10.1016/j.jobe.2025.112295": "building energy consumption prediction: A comprehensive review",
    "10.1016/j.jobe.2021.103406": "residential buildings using deep learning",
    "10.1016/j.jobe.2023.108071": "Automated machine learning-based building energy load",
    "10.1016/j.autcon.2013.10.023": "Building Information Modeling (BIM) for existing buildings",
    "10.1016/j.autcon.2018.11.028": "Autonomous concrete crack detection",
    "10.1016/j.autcon.2023.104950": "crack semantic segmentation using deep learning",
    "10.1007/s12205-023-0027-y": "circular and rectangular reinforced concrete columns",
    "10.1016/j.kscej.2025.100503": "UAM adoption in Seoul",
    "10.3390/buildings14061604": "Retrofitted by Carbon Fiber-Reinforced Polymer",
    "10.14359/16438": "Simplified Modified Compression Field Theory",
    "10.14359/10416": "Modified Compression-Field Theory for Reinforced Concrete",
    "10.14359/10851": "polyvinyl alcohol engineered cementitious composite",
    "10.1193/1.2830434": "spectral periods between 0.01 s and 10.0 s",
    "10.1115/1.3149529": "Boundary element methods in dynamic analysis",
}
_DOI_RE = re.compile(r"10\.\d{4,9}/[^\s]+?(?=\.?(?:\s|$))")


def _fold(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _ms(key):
    return load_guideline(key)["manuscript_structure"]


def _refs(key):
    return load_guideline(key)["references"]


class TestVerifiedValues:
    def test_construction_and_building_materials_abstract_and_keywords(self):
        assert _ms("const_build_mat")["abstract_word_limit"] == 250
        assert _ms("const_build_mat")["keywords_count"] == "1-7"

    @pytest.mark.parametrize(
        "key, keywords",
        [
            ("steel_comp_struct", "1-7"),
            ("struct_safety", "1-7"),
            ("ksce_jce", "up to 7"),
            ("eesd", "up to 7"),
            ("aci_sj", "up to 9"),
            ("buildings_mdpi", "3-10"),
            ("asce_jse", "3-10"),
        ],
    )
    def test_keyword_ranges(self, key, keywords):
        assert _ms(key)["keywords_count"] == keywords

    @pytest.mark.parametrize("key", ["jweia", "thin_walled"])
    def test_graphical_abstract_is_encouraged_not_required(self, key):
        assert _ms(key)["graphical_abstract_required"] is False
        assert "encouraged" in _ms(key)["graphical_abstract_note"].lower()

    @pytest.mark.parametrize("key", ["comput_struct", "cem_con_comp", "jbe"])
    def test_highlights_encouraged(self, key):
        assert _ms(key)["highlights_required"] is False
        assert _ms(key)["highlights_recommended"] is True

    @pytest.mark.parametrize("key", ["jweia", "thin_walled", "steel_comp_struct", "struct_safety"])
    def test_highlights_required(self, key):
        assert _ms(key)["highlights_required"] is True

    def test_jweia_uses_elsevier_harvard(self):
        refs = _refs("jweia")
        assert reference_style_family(refs["style"]) == "author_date"
        assert "harvard" in refs["style"].lower()
        assert refs["list_format"].lower().startswith("alphabetical")

    @pytest.mark.parametrize("key", ["eng_structures", "struct_safety", "comput_struct"])
    def test_vancouver_journals(self, key):
        refs = _refs(key)
        assert "vancouver" in refs["style"].lower()
        assert reference_style_family(refs["style"]) == "numbered"
        # Vancouver: "Surname AB" and "Year;Volume:pages"
        for example in refs["examples"]:
            assert re.search(r"\b(?:19|20)\d{2};\d+:", example), example

    def test_ksce_is_an_english_elsevier_journal_with_apa_references(self):
        g = load_guideline("ksce_jce")
        assert g["publisher"].startswith("Elsevier")
        assert g["language"] == "English"
        assert g["manuscript_structure"]["word_limit"] == 8000
        assert reference_style_family(g["references"]["style"]) == "author_date"
        assert "apa" in g["references"]["style"].lower()
        assert g["references"]["list_format"].lower().startswith("alphabetical")

    def test_aci_accepts_both_reference_systems(self):
        refs = _refs("aci_sj")
        assert reference_style_family(refs["style"]) is None
        ms = _ms("aci_sj")
        assert ms["max_word_equivalents"] == 12000
        assert ms["word_equivalents"]["text_page_double_spaced"] == 297
        assert ms["word_equivalents"]["figure_large"] == 350
        assert "dual units are optional" in load_guideline("aci_sj")["submission_notes"]["units"]
        sections = ms["sections"]
        assert sections.index("Notation") < sections.index("References")

    def test_asce_abstract_and_practical_applications(self):
        ms = _ms("asce_jse")
        assert ms["abstract_word_limit"] == 300
        assert "abstract_word_minimum" not in ms
        assert ms["abstract_word_recommended_minimum"] == 250
        assert ms["practical_applications_required"] is False

    def test_mdpi_numbered_abbreviated_and_back_matter(self):
        refs = _refs("buildings_mdpi")
        assert refs["style"] == "MDPI Numbered"
        assert "abbreviated" in refs["list_format"].lower()
        sections = _ms("buildings_mdpi")["sections"]
        order = [
            "Supplementary Materials",
            "Author Contributions",
            "Funding",
            "Data Availability Statement",
            "Acknowledgments",
            "Conflicts of Interest",
            "References",
        ]
        assert [s for s in sections if s in order] == order

    def test_eesd_length(self):
        assert _ms("eesd")["max_pages_single_spaced"] == 22


class TestDeclarations:
    @pytest.mark.parametrize("key", ELSEVIER)
    def test_elsevier_journals_list_coi_and_ai_declaration(self, key):
        sections = _ms(key)["sections"]
        assert "Declaration of Competing Interest" in sections
        # Elsevier policy: the AI declaration is placed immediately before the references.
        assert sections[sections.index("References") - 1] == AI_SECTION

    def test_eleven_elsevier_journals(self):
        assert len(ELSEVIER) == 11 and "ksce_jce" in ELSEVIER


class TestExampleReferences:
    @pytest.mark.parametrize("key", available_journal_keys())
    def test_every_journal_has_an_example_with_a_doi(self, key):
        assert any(_DOI_RE.search(e) for e in _refs(key)["examples"])

    @pytest.mark.parametrize("key", [k for k in available_journal_keys() if k != "asce_jse"])
    def test_example_dois_match_their_titles(self, key):
        for example in _refs(key)["examples"]:
            match = _DOI_RE.search(example)
            if not match:
                continue
            doi = match.group(0)
            assert doi in EXAMPLE_DOIS, f"{key}: unverified example DOI {doi}"
            assert _fold(EXAMPLE_DOIS[doi]) in _fold(example), f"{key}: {doi} title mismatch"

    @pytest.mark.parametrize(
        "key", ["jweia", "eng_structures", "struct_safety", "const_build_mat", "thin_walled"]
    )
    def test_replaced_examples_all_carry_dois(self, key):
        assert all(_DOI_RE.search(e) for e in _refs(key)["examples"])


class TestStyleFamily:
    @pytest.mark.parametrize(
        "style, family",
        [
            ("Elsevier Harvard (author-date)", "author_date"),
            ("APA 7th edition (author-date)", "author_date"),
            ("ASCE Author-Date", "author_date"),
            ("Elsevier Vancouver (numbered)", "numbered"),
            ("Elsevier Numbered with Titles", "numbered"),
            ("MDPI Numbered", "numbered"),
            ("ACI (numerical Vancouver style or parenthetical Harvard style)", None),
            ("", None),
            (None, None),
        ],
    )
    def test_reference_style_family(self, style, family):
        assert reference_style_family(style) == family


class TestNewFieldValidation:
    def test_word_limit_must_be_positive_int(self):
        g = load_guideline("ksce_jce")
        g["manuscript_structure"]["word_limit"] = "8000"
        assert any("word_limit" in i for i in validate_guideline(g))

    def test_flags_must_be_bool(self):
        g = load_guideline("jbe")
        g["manuscript_structure"]["highlights_recommended"] = "yes"
        assert any("highlights_recommended" in i for i in validate_guideline(g))


def test_sources_file_covers_every_journal():
    path = os.path.join(DEFAULT_GUIDELINES_DIR, "SOURCES.md")
    with open(path, encoding="utf-8") as f:
        text = f.read()
    for key in available_journal_keys():
        assert f"`{key}`" in text, key
    assert "2026-12-02" in text
