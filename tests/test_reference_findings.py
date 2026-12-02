"""Regression tests for the reference-tooling audit findings (PR 4).

Each class names the finding it covers; every test failed before the fix.
"""

import json
import os
import re

import pytest

from utils.bibtex_import import import_bib_records, parse_bib_string
from utils.citation_check import body_text, check_citations
from utils.citation_converter import convert_style, first_author_family, format_references
from utils.guidelines import load_guideline
from utils.latex_generator import bib_entries, generate_latex
from utils.pdf_generator import _reference_xml
from utils.reference_model import parse_reference
from utils.reference_utils import check_duplicates, extract_doi, validate_references
from utils.submission_utils import reformat_paper, submission_checklist

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "reference_corpus.json")
with open(FIXTURES, encoding="utf-8") as _f:
    CORPUS = json.load(_f)
SAMPLE = CORPUS["sample"]  # examples/sample_paper.json references (with "X. Name et al.")
ALL_REFS = [r for refs in CORPUS.values() for r in refs]


def _first_family(ref):
    return parse_reference(ref).authors[0].family


class TestRef01EtAlAuthors:
    def test_et_al_author_block_is_parsed(self):
        ref = parse_reference(SAMPLE[1])
        assert [a.family for a in ref.authors] == ["Tian"] and ref.et_al
        assert ref.title.startswith("Low-rise gable roof buildings")
        assert ref.container == "J. Wind Eng. Ind. Aerodyn."

    @pytest.mark.parametrize("style", ["numbered", "author_date", "apa", "asce_jse", "jweia"])
    def test_sample_paper_converts_without_corruption(self, style):
        out = convert_style(SAMPLE, style)
        # The old converter produced "J (2020). Tian et al., Low-rise ..." for 10 of 15.
        assert not any(re.match(r"\s*(?:\[\d+\]\s*)?[A-Z](?:, [A-Z]\.)*[ ,(]", r) for r in out)
        families = sorted(first_author_family(r) for r in SAMPLE)
        assert sorted(first_author_family(r) for r in out) == families

    @pytest.mark.parametrize("via", ["author_date", "apa"])
    def test_numbered_round_trip_is_lossless_for_the_corpus(self, via):
        for refs in CORPUS.values():
            back = convert_style(convert_style(refs, via), "numbered")
            assert back == [r.rstrip() for r in refs]

    def test_single_letter_is_never_a_surname(self):
        assert parse_reference("J. Tian et al., Title, J. X 1 (2020) 1-2.").authors[0].family == (
            "Tian"
        )
        assert first_author_family("[2] J. Tian et al., Low-rise, J. Wind 196 (2020) 1.") == "Tian"


class TestDoc03DocumentedExamples:
    def test_claude_md_convert_style_example(self):
        ad = convert_style(SAMPLE, "author_date")
        assert ad[1].startswith("Tian, J., et al. (2020). Low-rise gable roof buildings")
        num = convert_style(ad, "numbered")
        assert num[1] == SAMPLE[1]

    def test_reformat_paper_keeps_every_reference(self):
        paper = {"title": "T", "references": SAMPLE, "sections": []}
        new = reformat_paper(paper, "jweia", "asce_jse")
        assert sorted(_first_family(r) for r in new["references"]) == sorted(
            _first_family(r) for r in SAMPLE
        )
        assert all(parse_reference(r).parsed for r in new["references"])


class TestRef04JournalStyleValidation:
    GUIDE = load_guideline("jweia")
    MIXED = [
        "Davenport, A.G., 1961. The application of statistical concepts to the wind loading of "
        "structures. Proc. Inst. Civ. Eng. 19, 449–472. https://doi.org/10.1680/iicep.1961.11304.",
        "[3] Y. Weng, S.G. Paal, Machine learning-based wind pressure prediction of low-rise "
        "buildings, Eng. Struct. 258 (2022) 114148. https://doi.org/10.1016/j.engstruct.2022.114148",
        "[3] Al-Bayati, A. F. (2023). Shear strength of circular and rectangular reinforced "
        "concrete columns. KSCE Journal of Civil Engineering, 27(5), 2073–2088. "
        "https://doi.org/10.1007/s12205-023-0027-y",
    ]

    def test_mixed_formats_and_numbers_are_reported(self):
        issues = validate_references(self.MIXED, self.GUIDE)
        codes = {i["code"] for i in issues}
        assert {"format", "numbering", "list_order", "mixed_styles"} <= codes
        fmt = next(i for i in issues if i["code"] == "format" and i["index"] == 1)
        assert fmt["severity"] == "warning"  # Elsevier restyles at proof stage
        assert fmt["expected"].startswith("Weng, Y., Paal, S.G., 2022. Machine learning")

    def test_author_limit(self):
        many = (
            "[1] A. Aa, B. Bb, C. Cc, D. Dd, E. Ee, F. Ff, G. Gg, Title of the work, Autom. Constr. "
            "38 (2014) 109–127. https://doi.org/10.1016/j.autcon.2013.10.023."
        )
        issues = validate_references([many], load_guideline("autom_constr"))
        assert any(i["code"] == "author_limit" for i in issues)

    def test_non_elsevier_format_deviation_is_an_error(self):
        elsevier = TestRef04JournalStyleValidation.MIXED[1].replace("[3]", "[1]")
        issue = next(
            i
            for i in validate_references([elsevier], load_guideline("buildings_mdpi"))
            if i["code"] == "format"
        )
        assert issue["severity"] == "error"
        assert issue["expected"].startswith("1. Weng, Y.; Paal, S.G. Machine learning")

    def test_checklist_reports_entry_format(self):
        paper = {"title": "T", "references": [TestRef04JournalStyleValidation.MIXED[1]]}
        item = next(
            i
            for i in submission_checklist(paper, "eesd")["items"]
            if i["description"].startswith("Reference entries follow")
        )
        assert item["passed"] is False and item["required"] is True
        assert "should read: 1. Weng Y, Paal SG." in item["note"]


class TestRef05JournalRenderers:
    def test_asce_layout(self):
        out = convert_style([SAMPLE[2]], "asce_jse")[0]
        assert out == (
            'Weng, Y., and S. G. Paal. 2022. "Machine learning-based wind pressure prediction of '
            'low-rise non-isolated buildings." Eng. Struct., 258, 114148. '
            "https://doi.org/10.1016/j.engstruct.2022.114148."
        )

    def test_year_suffixes_for_same_author_and_year(self):
        refs = CORPUS["demo_seismic_dl"]
        out = format_references(refs, "jweia")
        mangalathu = [r for r in out if r.startswith("Mangalathu, S.")]
        assert any(", 2020." in r or ", 2020a." in r for r in out if r.startswith("Mangalathu"))
        assert len(mangalathu) == 2  # S. Mangalathu 2020 and 2023: different years, no suffix

    def test_reformat_between_numbered_journals_converts(self):
        paper = {"title": "T", "references": SAMPLE[:2]}
        new = reformat_paper(paper, "jbe", "buildings_mdpi")
        assert new["references"][0].startswith("1. Bre, F.; Gimenez, J.M.; Fachinotti, V.D. ")
        assert "Energy Build. 2018, 158, 1429–1441." in new["references"][0]

    def test_ksce_doi_and_full_journal_names(self):
        out = convert_style([SAMPLE[0]], "ksce_jce")[0]
        assert "Energy and Buildings, 158, 1429–1441. https://doi.org/" in out


class TestRef06LatexBib:
    @pytest.mark.parametrize("name", sorted(CORPUS))
    def test_no_misc_for_parseable_references(self, name):
        bib = "\n".join(bib_entries(CORPUS[name]))
        assert bib.count("@misc") == 0
        assert bib.count("doi = {") == sum(1 for r in CORPUS[name] if "doi.org" in r)

    def test_issue_numbered_and_author_date_refs_are_structured(self):
        refs = [
            "[1] V.C. Li, S. Wang, C. Wu, Tensile strain-hardening behavior, ACI Mater. J. 98 (6) "
            "(2001) 483-492. https://doi.org/10.14359/10851.",
            "Davenport, A.G., 1961. The application of statistical concepts. Proc. Inst. Civ. Eng. "
            "19, 449–472.",
        ]
        bib = "\n".join(bib_entries(refs))
        assert bib.count("@article") == 2
        assert "number = {6}" in bib and "pages = {449--472}" in bib

    def test_article_class_bst_prints_dois(self, tmp_path):
        tex, _ = generate_latex(
            {"title": "T", "references": SAMPLE}, "eesd", output_dir=str(tmp_path)
        )
        with open(tex, encoding="utf-8") as f:
            src = f.read()
        assert r"\bibliographystyle{unsrtnat}" in src


BIB = r"""
@article{tse2015,
  title={Wind loads on tall buildings},
  author={Tse, KT and Kwok, Kenny CS and Lee, JH},
  journal={ENGINEERING STRUCTURES},
  volume={101}, pages={1--10}, year={2015},
}
@ARTICLE{Weng2022,
  author = {Weng, Yifan and Paal, Stephanie German},
  title = {Machine learning-based wind pressure prediction},
  journal = {Engineering Structures}, year = {2022}, volume = {258},
  art_number = {114148}, doi = {10.1016/j.engstruct.2022.114148},
}
@article{WOS:000123,
  Author = {Weng, Yifan}, Title = {Machine learning}, Journal = {Engineering Structures},
  Year = {2022}, Volume = {258}, Article-Number = {114148},
}
@incollection{smith2015,
  author = {Smith, John}, title = {Seismic isolation},
  booktitle = {Encyclopedia of Earthquake Engineering},
  editor = {Beer, Michael and Kougioumtzoglou, Ioannis A.},
  publisher = {Springer}, address = {Berlin}, year = {2015}, pages = {1--20},
}
@book{neville2011, author = {Neville, Adam M.}, title = {Properties of Concrete},
  edition = {5}, publisher = {Pearson}, address = {Harlow}, year = {2011}}
@online{tpu, author = {{Tokyo Polytechnic University}},
  title = {Aerodynamic database of low-rise buildings},
  url = {http://www.wind.arch.t-kougei.ac.jp/system/eng/contents/code/tpu},
  year = {2007}, urldate = {2020-05-01}}
@misc{nist, author = {{NIST}}, title = {Aerodynamic database},
  howpublished = {\url{https://www.nist.gov/el/aerodynamic-database}}, year = {2003},
  note = {Accessed: 2020-05-01}}
@article{inpress, author = {Kim, Su}, title = {Accepted paper}, journal = {Structural Safety},
  year = {2026}, note = {In press}}
"""


class TestRef07To09BibtexImport:
    REFS = parse_bib_string(BIB)

    def test_scholar_initials_and_caps_journal(self):
        assert self.REFS[0] == (
            "[1] K.T. Tse, K.C.S. Kwok, J.H. Lee, Wind loads on tall buildings, "
            "Engineering Structures 101 (2015) 1-10."
        )

    def test_scopus_and_wos_article_numbers(self):
        assert "Engineering Structures 258 (2022) 114148. https://doi.org" in self.REFS[1]
        assert (
            self.REFS[2]
            == "[3] Y. Weng, Machine learning, Engineering Structures 258 (2022) 114148."
        )

    def test_editors_edition_urls_and_notes(self):
        assert self.REFS[3] == (
            "[4] J. Smith, Seismic isolation, in: M. Beer, I.A. Kougioumtzoglou (Eds.), "
            "Encyclopedia of Earthquake Engineering, Springer, Berlin, 2015, pp. 1-20."
        )
        assert (
            self.REFS[4]
            == "[5] A.M. Neville, Properties of Concrete, fifth ed., Pearson, Harlow, 2011."
        )
        assert self.REFS[5].endswith("/code/tpu, 2007 (accessed 2020-05-01).")
        assert self.REFS[6] == (
            "[7] NIST, Aerodynamic database. https://www.nist.gov/el/aerodynamic-database, 2003 "
            "(accessed 2020-05-01)."
        )
        assert self.REFS[7] == "[8] S. Kim, Accepted paper, Structural Safety (2026), in press."

    def test_records_keep_types_and_cite_keys_into_latex(self, tmp_path):
        path = tmp_path / "lib.bib"
        path.write_text(BIB, encoding="utf-8")
        records = import_bib_records(str(path))
        assert [r.key for r in records][:4] == ["tse2015", "Weng2022", "WOS:000123", "smith2015"]
        assert [r.type for r in records] == [
            "article",
            "article",
            "article",
            "chapter",
            "book",
            "web",
            "web",
            "article",
        ]
        paper = {
            "title": "T",
            "references": parse_bib_string(BIB),
            "reference_records": [r.to_dict() for r in records],
        }
        _, bib_path = generate_latex(paper, "jbe", output_dir=str(tmp_path))
        with open(bib_path, encoding="utf-8") as f:
            bib = f.read()
        assert "@article{tse2015," in bib and "@incollection{smith2015," in bib
        assert "editor = {Beer, Michael and Kougioumtzoglou, Ioannis A.}" in bib
        assert "@book{neville2011," in bib and "edition = {fifth}" in bib


class TestRef10RichText:
    APA = convert_style([SAMPLE[0]], "apa")[0]

    def test_pdf_renders_markup_as_italics(self):
        xml = _reference_xml(self.APA, "ksce_jce")
        assert "<i>Energy Build.</i>" in xml and "*" not in xml

    def test_word_renders_italic_runs(self, tmp_path):
        from docx import Document

        from utils.word_generator import generate_word

        paper = {"title": "T", "sections": [], "references": [self.APA, SAMPLE[2]]}
        path = generate_word(paper, "ksce_jce", output_dir=str(tmp_path))
        doc = Document(path)
        paras = [p for p in doc.paragraphs if "Bre, F." in p.text or "Weng" in p.text]
        assert paras and all("*" not in p.text for p in paras)
        italic = [r.text for p in paras for r in p.runs if r.italic]
        assert "Energy Build." in italic and "158" in italic
        assert "Eng. Struct." in italic  # journal name italicised without any markup


class TestRef11DoiOnlyForArticles:
    @pytest.mark.parametrize(
        "key", ["asce_jse", "cem_con_comp", "eesd", "aci_sj", "ksce_jce", "buildings_mdpi"]
    )
    def test_books_and_standards_need_no_doi(self, key):
        guideline = load_guideline(key)
        issues = validate_references(guideline["references"]["examples"], guideline)
        assert not [i for i in issues if i["code"] == "missing_doi"]

    def test_articles_still_need_a_doi(self):
        issues = validate_references([SAMPLE[0].split(" https")[0]], load_guideline("jbe"))
        assert [i["code"] for i in issues] == ["missing_doi"]


class TestRef12JournalAbbreviation:
    def test_full_names_are_abbreviated_where_required(self):
        full = (
            "[1] Y. Weng, S.G. Paal, Machine learning, Engineering Structures 258 (2022) 114148. "
            "https://doi.org/10.1016/j.engstruct.2022.114148"
        )
        assert "Eng. Struct. 258 (2022)" in convert_style([full], "jbe")[0]
        assert "Eng Struct 2022;258:114148" in convert_style([full], "eng_structures")[0]
        assert "Eng. Struct. 2022, 258, 114148" in convert_style([full], "buildings_mdpi")[0]
        assert "Engineering Structures, 258" in convert_style([SAMPLE[2]], "ksce_jce")[0]


class TestRef13RoundTripPositions:
    @pytest.mark.parametrize(
        "ref",
        [
            "[1] ACI Committee 318, Building Code Requirements for Structural Concrete, American "
            "Concrete Institute, Farmington Hills, MI, 2019, 624 pp.",
            "[2] S.C. Kang, H.L. Chi, iWalk: Agent navigation, in: Proc. 28th ISARC, Seoul, Korea, "
            "2011, pp. 586-591.",
        ],
    )
    @pytest.mark.parametrize("via", ["author_date", "apa"])
    def test_year_stays_before_pages(self, ref, via):
        back = convert_style(convert_style([ref], via), "numbered")[0]
        assert back.replace("[1]", "[x]").replace("[2]", "[x]") == ref.replace(
            "[1]", "[x]"
        ).replace("[2]", "[x]")

    def test_no_nd_placeholder_in_numbered_output(self):
        apa = "Smith, J. (n.d.). Wind data for low-rise buildings. Tokyo Polytechnic University."
        assert "n.d." not in convert_style([apa], "numbered")[0]
        assert parse_reference(apa).authors[0].family == "Smith"


class TestRef14DoisAndDuplicates:
    def test_sici_doi(self):
        doi = "10.1002/(SICI)1096-9845(199612)25:12<1395::AID-EQE631>3.0.CO;2-G"
        assert extract_doi(f"Earthquake Eng. Struct. Dyn. 25 (1996). {doi}") == doi
        assert extract_doi("<a href='x'>10.1000/xyz</a>") == "10.1000/xyz"

    def test_same_paper_in_two_formats(self):
        dup = check_duplicates([SAMPLE[2], convert_style([SAMPLE[2]], "apa")[0].split(" https")[0]])
        assert dup and dup[0]["reason"] == "same first author, year and title"


class TestChk14ReformatToAsce:
    def test_asce_entries_pass_the_asce_checks(self):
        paper = {"title": "T", "references": SAMPLE, "sections": []}
        new = reformat_paper(paper, "jbe", "asce_jse")
        issues = validate_references(new["references"], load_guideline("asce_jse"))
        assert not [i for i in issues if i["code"] in ("format", "list_order", "numbering")]
        # ...while the APA-like strings that used to be produced are rejected.
        apa_like = convert_style(new["references"], "author_date")
        bad = validate_references(apa_like, load_guideline("asce_jse"))
        assert any(i["code"] == "format" and i["severity"] == "error" for i in bad)


class TestSec14NonListReferences:
    @pytest.mark.parametrize("value", [5, {"a": 1}, 3.5])
    def test_validate_references_accepts_any_value(self, value):
        issues = validate_references(value, load_guideline("jweia"))
        assert all(i["index"] == 0 for i in issues)
        assert not any(i["reference"] == "a" for i in issues)


class TestInTextCitationRewrite:
    @staticmethod
    def _paper(refs, text):
        return {"title": "T", "references": refs, "sections": [{"heading": "I", "content": text}]}

    def test_numbered_to_author_date_rewrites_brackets(self):
        paper = self._paper(SAMPLE[:3], "Wind [1], deep nets [2,3] and [1]-[3].")
        new = reformat_paper(paper, "jbe", "jweia")
        text = body_text(new)
        assert "(Bre et al., 2018)" in text
        assert "(Tian et al., 2020; Weng and Paal, 2022)" in text
        assert check_citations(new, "jweia")["ok"]

    def test_author_date_to_numbered_orders_by_first_citation(self):
        refs = format_references(SAMPLE[:3], "jweia")  # Bre, Tian, Weng
        paper = self._paper(
            refs, "First Weng and Paal (2022), then (Bre et al., 2018; Tian et al., 2020)."
        )
        new = reformat_paper(paper, "jweia", "eng_structures")
        assert [_first_family(r) for r in new["references"]] == ["Weng", "Bre", "Tian"]
        assert body_text(new) == "First Weng and Paal [1], then [2,3]."
        assert check_citations(new, "eng_structures")["ok"]

    def test_numbered_list_out_of_citation_order_is_renumbered(self):
        paper = self._paper(SAMPLE[:3], "See [3] and [1], then [2].")
        new = reformat_paper(paper, "jbe", "thin_walled")
        assert body_text(new) == "See [1] and [2], then [3]."
        assert [_first_family(r) for r in new["references"]] == ["Weng", "Bre", "Tian"]

    def test_reference_records_follow_the_new_order(self):
        records = [{"key": k, "title": "x", "parsed": True} for k in ("a", "b", "c")]
        paper = {**self._paper(SAMPLE[:3], "See [3], [1] and [2]."), "reference_records": records}
        new = reformat_paper(paper, "jbe", "jbe")
        assert [r["key"] for r in new["reference_records"]] == ["c", "a", "b"]


class TestTst09GoldenOutputs:
    @pytest.mark.parametrize(
        "ref,style,expected",
        [
            (
                'Beskos, D. E. 1987. "Boundary element methods." Appl. Mech. Rev., 40 (1), 1-23.',
                "apa",
                "Beskos, D. E. (1987). Boundary element methods. *Appl. Mech. Rev.*, *40*(1), 1-23.",
            ),
            (
                "1. Boore DM, Atkinson GM. Ground-motion equations. Earthquake Spectra 2008; "
                "24(1):99-138.",
                "author_date",
                "Boore, D.M., Atkinson, G.M. (2008). Ground-motion equations. Earthquake Spectra, "
                "24(1), 99-138.",
            ),
            (
                "1. Vecchio, F. J., and Collins, M. P., “The Modified Compression-Field Theory,"
                "” ACI Journal Proceedings, V. 83, No. 2, Mar.-Apr. 1986, pp. 219-231.",
                "numbered",
                "[1] F.J. Vecchio, M.P. Collins, The Modified Compression-Field Theory, ACI Journal "
                "Proceedings 83 (2) (1986) 219-231.",
            ),
            (
                "[1] J. Tian et al., Low-rise roofs, J. Wind Eng. Ind. Aerodyn. 196 (2020) 104026.",
                "apa",
                "Tian, J., et al. (2020). Low-rise roofs. *J. Wind Eng. Ind. Aerodyn.*, *196*, "
                "104026.",
            ),
            (
                "Kim, S., & Lee, J. (n.d.). Seismic damage. Engineering Structures, (4), 1-10.",
                "author_date",
                "Kim, S., Lee, J. Seismic damage. Engineering Structures, (4), 1-10.",
            ),
            (
                "Kim, S., & Lee, J. (2023). Seismic damage. Engineering Structures, (4), 1-10.",
                "apa",
                "Kim, S., & Lee, J. (2023). Seismic damage. *Engineering Structures*, (4), 1-10.",
            ),
        ],
    )
    def test_golden(self, ref, style, expected):
        assert convert_style([ref], style)[0] == expected

    def test_author_date_apa_round_trip(self):
        for ref in ALL_REFS:
            ad = convert_style([ref], "author_date")
            assert convert_style(convert_style(ad, "apa"), "author_date") == ad


class TestCli:
    @staticmethod
    def _run(capsys, *argv):
        import cli

        code = cli.main([str(a) for a in argv])
        out = capsys.readouterr()
        return code, out.out, out.err

    def test_convert_refs_accepts_journal_keys(self, capsys, tmp_path):
        path = tmp_path / "p.json"
        path.write_text(json.dumps({"references": SAMPLE[:3]}), encoding="utf-8")
        code, out, _ = self._run(capsys, "convert-refs", "-p", path, "-s", "asce_jse", "--json")
        refs = json.loads(out)
        assert code == 0
        assert refs[0].startswith("Bre, F., J. M. Gimenez, and V. D. Fachinotti. 2018.")
        code, _, err = self._run(capsys, "convert-refs", "-p", path, "-s", "chicago")
        assert code == 1 and "Unknown style" in err

    def test_validate_refs_strict_ignores_warnings(self, capsys, tmp_path):
        path = tmp_path / "p.json"
        # Elsevier-numbered entries submitted to Eng. Struct. (Vancouver): warnings only.
        path.write_text(json.dumps({"references": SAMPLE[:3]}), encoding="utf-8")
        argv = ("validate-refs", "-p", path, "--strict", "-j")
        code, out, _ = self._run(capsys, *argv, "eng_structures")
        assert code == 0 and "WARN" in out and "expected: [1] Bre F, Gimenez JM" in out
        # ...but numbered entries in an ASCE (author-date) list are errors.
        code, out, _ = self._run(capsys, *argv, "asce_jse")
        assert code == 1 and "ERROR" in out
        code, _, _ = self._run(capsys, *argv, "asce_jse", "--no-style")
        assert code == 0

    def test_import_bib_keeps_records(self, capsys, tmp_path):
        bib = tmp_path / "r.bib"
        bib.write_text(BIB, encoding="utf-8")
        paper = tmp_path / "p.json"
        paper.write_text(json.dumps({"title": "T", "references": []}), encoding="utf-8")
        code, _, _ = self._run(capsys, "import-bib", "-b", bib, "-j", "jweia", "--into", paper)
        data = json.loads(paper.read_text(encoding="utf-8"))
        assert code == 0 and data["references"][0].startswith("Kim, S., 2026. Accepted paper.")
        assert data["reference_records"][0]["key"] == "inpress"
        assert len(data["reference_records"]) == len(data["references"]) == 8


class TestVerifierJournalStyles:
    RECORD = {
        "doi": "10.1016/j.enbuild.2017.11.045",
        "title": "Prediction of wind pressure coefficients",
        "author_details": [
            {"family": "Bre", "given": "Facundo"},
            {"family": "Gimenez", "given": "Juan M."},
        ],
        "year": 2018,
        "journal": "Energy and Buildings",
        "volume": "158",
        "pages": "1429-1441",
        "type": "journal-article",
    }

    def test_format_record_in_journal_styles(self):
        from utils.reference_verifier import format_record

        assert format_record(self.RECORD, style="asce_jse") == (
            'Bre, F., and J. M. Gimenez. 2018. "Prediction of wind pressure coefficients." '
            "Energy Build., 158, 1429-1441. https://doi.org/10.1016/j.enbuild.2017.11.045."
        )
        assert format_record(self.RECORD, style="eng_structures", index=4) == (
            "[4] Bre F, Gimenez JM. Prediction of wind pressure coefficients. Energy Build "
            "2018;158:1429\u201341. https://doi.org/10.1016/j.enbuild.2017.11.045."
        )
        with pytest.raises(ValueError):
            format_record(self.RECORD, style="chicago")
