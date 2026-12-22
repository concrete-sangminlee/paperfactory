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

EXAMPLE_DOIS = {
    "10.32604/cmc.2024.049048": "road tunnel crack inspection based on",
    "10.1177/1475921720972416": "learning paradigm for structural health monitoring",
    "10.1016/j.autcon.2025.106101": "bridge inspections: current practices and",
    "10.1002/stc.2810": "structural seismic protection system with negative",
    "10.1111/mice.12363": "transfer learning for image",
    "10.1061/(ASCE)ST.1943-541X.0000215": "Conditional Mean Spectrum: Tool for Ground",
    "10.1785/0120160088": "Simulations on Rough Faults Including Effects",
    "10.1007/s10518-025-02101-4": "near-fault ground motions in the February 2023",
    "10.1002/eqe.3157": "response assessment of rocking systems",
    "10.1617/s11527-021-01703-z": "characterization of natural fibre",
    "10.1617/s11527-025-02852-1": "propagation in asphalt mixtures using pixel",
    "10.1080/13556207.2009.10785047": "Impacts of fire on stone",
    "10.1007/s12273-024-1116-7": "heat stress impact on workplace productivity",
    "10.1108/ecam-07-2019-0391": "virtual reality and stereo-panoramic environments",
    "10.1108/ecam-11-2023-1157": "communication between apprentices and supervisors",
    "10.1016/j.ssci.2023.106226": "comprehensive virtual reality-based serious game",
    "10.1016/j.compositesb.2020.108149": "stress-strain model for FRP-confined concrete",
    "10.1016/j.compositesb.2021.109180": "assessment of FRP-concrete bond after",
    "10.1016/j.compositesb.2026.114023": "of reinforced concrete columns retrofitted",
    "10.1016/j.ymssp.2021.108380": "of vibration-based structural health monitoring",
    "10.1016/j.ymssp.2023.110899": "diagnosis framework for bridge health",
    "10.1016/j.ymssp.2021.107879": "Bayesian dynamic linear model for",
    "10.1016/j.aei.2020.101104": "learning-based classification of work-related physical",
    "10.1016/j.aei.2023.101907": "detection for construction vibration signals",
    "10.1016/j.aei.2022.101710": "twin-driven deep reinforcement learning for",
    "10.1016/j.tust.2024.105853": "model for evaluating ground settlement",
    "10.1016/j.tust.2024.106149": "the longitudinal performance of shield",
    "10.1016/j.tust.2022.104452": "learning-based forecasting of soil settlement",
    "10.1016/j.ress.2023.109126": "vector machine in structural reliability",
    "10.1016/j.ress.2022.108899": "physics-informed machine learning for dynamic",
    "10.1016/j.ress.2024.110339": "learning and traditional approaches in",
    "10.1016/j.probengmech.2020.103081": "fragility analysis of structures based",
    "10.1016/j.probengmech.2023.103413": "fragility analysis using stochastic polynomial",
    "10.1016/j.probengmech.2025.103818": "seismic retrofitting design methodology for",
    "10.1016/j.scs.2026.107353": "machine learning-based mediation analysis of",
    "10.1016/j.scs.2024.106057": "of building-scale solar energy potential",
    "10.1016/j.scs.2025.106886": "machine learning method of modern",
    "10.1016/j.jfluidstructs.2021.103348": "of the excitation mechanism and",
    "10.1016/j.jfluidstructs.2021.103282": "study on characteristics of vortex-induced",
    "10.1016/j.jfluidstructs.2021.103444": "vibration control of a streamline",
    "10.1061/jbenf2.beeng-6159": "Life-Cycle Maintenance Policymaking for Network-Level",
    "10.1061/jbenf2.beeng-5871": "Responses and Damage Control of",
    "10.1061/jbenf2.beeng-5763": "of Hydraulic Bridge Failures: Historical",
    "10.1061/jmcee7.mteng-17067": "Performance of Recycled Aggregate Geopolymer",
    "10.1061/jmcee7.mteng-15332": "of Roadway Epoxy Asphalt Binder",
    "10.1061/(asce)mt.1943-5533.0004528": "of Single and Hybrid Fibers",
    "10.1061/jcemd4.coeng-11929": "Technology toward Smart Construction: Review",
    "10.1061/jcemd4.coeng-15109": "Theory Integration in Construction Management:",
    "10.1061/(asce)co.1943-7862.0002419": "BIM to Facilitate Dispute Management",
    "10.1061/jccee5.cpeng-5009": "Cloud–Based Concrete Surface Defect Semantic",
    "10.1061/(asce)cp.1943-5487.0001056": "Path Planning for Safe and",
    "10.1061/jccee5.cpeng-4842": "Digital Twin–Based Health Care Facilities Management",
    "10.1016/j.cemconres.2021.106449": "concrete compressive strength using hybrid",
    "10.1016/j.cemconres.2022.106925": "the rheology of limestone calcined",
    "10.1016/j.cemconres.2023.107231": "Cementitious phase quantification using deep learning",
    "10.1016/j.compstruct.2020.113010": "of shear behavior of steel",
    "10.1016/j.compstruct.2023.116842": "shear behavior of reinforced-concrete beams",
    "10.1016/j.compstruct.2023.116689": "behavior of reinforced concrete beams",
    "10.1016/j.istruc.2024.106726": "maximum entropy-driven support vector classification",
    "10.1016/j.istruc.2023.104968": "learning-based prediction of shear strength",
    "10.1016/j.istruc.2022.08.089": "learning-driven seismic failure mode identification",
    "10.1016/j.soildyn.2023.107761": "learning-based seismic fragility and seismic",
    "10.1016/j.soildyn.2021.107068": "uncertainty for some common seismic",
    "10.1016/j.soildyn.2022.107627": "the foundation component into seismic",
    "10.1016/j.enbuild.2021.111717": "of building power consumption using",
    "10.1016/j.enbuild.2024.113997": "consumption prediction and household feature",
    "10.1016/j.enbuild.2024.114519": "of residential building occupancy using",
    "10.1016/j.buildenv.2024.111799": "personal thermal comfort prediction: A",
    "10.1016/j.buildenv.2024.111197": "HVAC and window control: A",
    "10.1016/j.buildenv.2021.108056": "IoT-based deep learning approach to",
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
    "10.1016/j.jweia.2014.02.010": "monte carlo analysis of total damping and flutter speed",
    "10.1016/0167-6105(96)00024-4": "coupled aeroelastic and aerodynamic response analysis",
    "10.1016/S0167-6105(02)00319-7": "aerodynamic characteristics of a 2-box girder section",
    "10.1111/str.12223": "comprehensive study of concrete creep, shrinkage",
    "10.1016/j.tws.2019.106483": "frp-confined concrete-filled stainless steel tube stub",
    "10.1016/j.jcsr.2005.01.004": "tests and calculations for hollow structural steel",
    "10.1002/eqe.2724": "out-of-plane stability assessment of buckling-restrained",
    "10.1016/j.engstruct.2005.02.015": "probability-based seismic response analysis",
    "10.1111/mice.12652": "measuring the total displacements of structures",
    "10.1061/(ASCE)ST.1943-541X.0000014": "bridge system performance assessment from structural",
    "10.3390/s20247117": "lidar-based bridge displacement estimation",
    "10.1111/j.1744-6570.1975.tb01393.x": "a quantitative approach to content validity",
    "10.7855/IJHE.2011.13.4.177": "point-to-point speed enforcement system",
    "10.1023/A:1010933404324": "random forests",
    "10.1016/j.compgeo.2025.107077": "3d modelling of construction sequences",
    "10.1016/S0886-7798(01)00051-7": "seismic design and analysis of underground structures",
    "10.9711/KTAJ.2024.26.6.611": "predict individual disc cutter wear amount",
    "10.1109/TED.2024.3403084": "Zhou et al., IEEE TED, vol. 71, no. 8",
    "10.1145/17919.806833": "towards a theory of packages",
    "10.1002/wics.1212": "the comprehensive r archive network",
    "10.1145/3761803": "a decade of docker containers",
    "10.1016/j.future.2021.09.006": "via automated pathological input generation",
    "10.1145/96267.96279": "the reliability of unix utilities",
    "10.1145/357073.357079": "simplification by cooperating decision procedures",
    "10.1016/0304-3975(80)90059-6": "convexity and combinations of theories",
    "10.1007/s10817-022-09625-3": "polite combination of algebraic datatypes",
    "10.1017/S0960129522000330": "weakest preconditions in fibrations",
    "10.1145/3208102": "expected runtimes of randomized algorithms",
    "10.1145/3156018": "conditioning in probabilistic programming",
    "10.1016/j.tcs.2022.12.009": "solving regular-expression heavy string constraints",
    "10.1145/3230639": "nonlinear arithmetic and transcendental functions",
    "10.1049/IET-SEN.2018.5137": "localisation: a systematic mapping study",
    "10.1214/20-AOS2008": "carlo: beyond the reversible scenario",
    "10.1017/S0960129518000488": "bayesian inversion via string diagrams",
    "10.1023/A:1004275029985": "bounded fragments of predicate logic",
    "10.1016/J.TCS.2022.04.005": "pure space vs catalytic space",
    "10.1145/359842.359859": "a fast string searching algorithm",
    "10.1112/S0025579300005313": "on the large sieve",
    "10.1137/0212002": "optimal search in planar subdivisions",
    "10.1137/0216045": "the discrete geodesic problem",
    "10.1145/1327452.1327494": "nearest neighbor in high dimensions",
    "10.1109/MM.2017.60": "is generally unnecessary for accelerators",
    "10.1109/JSSC.2016.2616357": "for deep convolutional neural networks",
    "10.1109/MM.2021.3061394": "core gpu: performance and innovation",
    "10.1109/TE.1969.4320436": "fourier transform and its applications",
    "10.1016/j.cpc.2010.05.002": "mixed precision solvers on gpus",
    "10.1145/1498765.1498785": "performance model for multicore architectures",
    "10.1109/TCSS.2020.3042745": "graph-based socioeconomic analysis of steemit",
    "10.1016/j.comcom.2014.07.009": "congestion in data center networks",
    "10.1162/PRES_a_00124": "of embodiment in virtual reality",
    "10.1145/3590767": "ownership illusions in virtual reality",
    "10.1109/TVCG.2018.2793679": "in 360° video-based telepresence systems",
    "10.1109/TVCG.2016.2598647": "authoring data-driven videos with dataclips",
    "10.1109/TVCG.2016.2599030": "a grammar of interactive graphics",
    "10.1002/jcc.25181": "for molecular and condensed-matter systems",
    "10.1103/PhysRevX.8.041015": "electronic spectra in quantum circuits with linear",
    "10.1007/S10623-020-00783-2": "computing short discrete logarithms",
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
        assert sections[sections.index("References") - 1] == AI_SECTION

    def test_twenty_six_elsevier_journals(self):
        assert len(ELSEVIER) == 26 and "ksce_jce" in ELSEVIER and "cacaie" in ELSEVIER


class TestExampleReferences:
    @pytest.mark.parametrize("key", available_journal_keys())
    def test_every_journal_has_an_example_with_a_doi(self, key):
        refs = _refs(key)
        if load_guideline(key).get("venue_type") == "conference":
            assert refs["example_dois"] and len(refs["example_dois"]) <= len(refs["examples"])
        else:
            assert any(_DOI_RE.search(e) for e in refs["examples"])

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
            ("ACM-Reference-Format (acmtog): author-year, unnumbered", "author_date"),
            ("ACL Anthology natbib: author-year, alphabetical", "author_date"),
            ("ACM-Reference-Format (acmart, PACMPL): numeric", "numbered"),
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
