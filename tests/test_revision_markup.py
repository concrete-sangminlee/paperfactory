"""Marked copies, checked promises, response letters, renumbering and the venue comparison."""

import copy
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import zipfile

import pdfplumber
import pytest
from docx import Document
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls, qn
from lxml import etree

import cli
from utils.citation_check import check_citations
from utils.citation_rewrite import _map_texts, renumber, renumber_mentions
from utils.guidelines import list_journals
from utils.pdf_generator import generate_pdf
from utils.quality_checker import check_paper
from utils.revision_changes import (
    check_promises,
    letter_quotes,
    list_changes,
    stale_cross_references,
    update_cross_references,
)
from utils.revision_tracker import (
    address_comment,
    create_revision,
    generate_response_letter,
    store_submitted,
    submitted_path,
    track_changes,
    write_response_letter,
)
from utils.submission_utils import compare_venues, generate_cover_letter
from utils.tracked_docx import marked_manuscript, track_docx
from utils.word_generator import generate_word

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

_INTRO = """The largest suction governs the *cladding* design (Davenport, 1964).

Roof corners are exposed to conical vortices, as Fig. 1 shows. The scatter is large.

- wind tunnel records
- field records

The peak factor is $g = 3.5$ in most codes."""
_METHOD = """The estimate is

$$C_p = \\bar{C}_p - g \\sigma_p$$

where the terms are listed in Table 1. Fig. 2 shows the model.

1. Split the record.
2. Fit the model."""


@pytest.fixture
def paper(figs):
    """A short manuscript with lists, equations, tables, figures and references."""
    return {
        "title": "Peak suction on low-rise roofs",
        "authors": [{"name": "A. Kim", "affiliations": ["KAIST"], "corresponding": True}],
        "abstract": "Peak suction was estimated. The error was 4.2%.",
        "keywords": "wind; roof; peak",
        "sections": [
            {"heading": "Introduction", "content": _INTRO},
            {
                "heading": "Methods",
                "content": _METHOD,
                "subsections": [
                    {"heading": "Data", "content": "The records are 600 s long (Cook, 2018)."},
                    {"heading": "Models", "content": "Forests are used. Table 2 lists the errors."},
                    {
                        "heading": "Checks",
                        "content": "The folds follow Section 2.1. No leak exists.",
                    },
                ],
            },
            {"heading": "Conclusions", "content": "Fig. 3 shows the residuals. They are small."},
        ],
        "tables": [
            {
                "caption": "Table 1. Inputs.",
                "headers": ["Name", "Unit"],
                "rows": [["Cp", "-"], ["g", "-"]],
            },
            {
                "caption": "Table 2. Errors.",
                "headers": ["Model", "RMSE", "MAE"],
                "rows": [["RF", "0.19", "0.13"], ["GBR", "0.21", "0.14"], ["MLP", "0.25", "0.19"]],
            },
        ],
        "figures": figs[:3],
        "figure_captions": [
            "Fig. 1. Roof vortices.",
            "Fig. 2. Model layout.",
            "Fig. 3. Residuals.",
        ],
        "references": [
            "Cook, N.J., 2018. Independent events in wind speed. J. Wind Eng. Ind. Aerodyn. 174, 458–463.",
            "Davenport, A.G., 1964. Largest value of a random function. Proc. Inst. Civ. Eng. 28, 187–196.",
        ],
    }


def _resolved(path, accept: bool):
    """The document after "Accept all" or "Reject all", by the rules of WordprocessingML."""
    doc = Document(path)
    body = doc.element.body
    keep, drop = ("ins", "del") if accept else ("del", "ins")
    for row in list(body.iter(qn("w:tr"))):
        if row.find(f"{qn('w:trPr')}/{qn(f'w:{drop}')}") is not None:
            row.getparent().remove(row)
    for table in [t for t in body.iter(qn("w:tbl")) if not t.findall(qn("w:tr"))]:
        table.getparent().remove(table)
    marked = [
        p
        for p in body.iter(qn("w:p"))
        if p.find(f"{qn('w:pPr')}/{qn('w:rPr')}/{qn(f'w:{drop}')}") is not None
    ]
    for change in [c for c in body.iter(qn(f"w:{drop}")) if len(c)]:
        change.getparent().remove(change)
    for link in [h for h in body.iter(qn("w:hyperlink")) if not len(h)]:
        link.getparent().remove(link)
    for paragraph in marked:
        assert {c.tag for c in paragraph} <= {qn("w:pPr")}, "content outlives its paragraph mark"
        paragraph.getparent().remove(paragraph)
    for change in list(body.iter(qn(f"w:{keep}"), qn(f"w:{drop}"))):
        for child in list(change):
            change.addprevious(child)
        change.getparent().remove(change)
    for change in list(body.iter(qn("w:pPrChange"))):
        ppr = change.getparent()
        if not accept:
            ppr.addprevious(change.find(qn("w:pPr")))
            ppr = ppr.getparent().remove(ppr)
        else:
            ppr.remove(change)
    for deleted, name in (("delText", "t"), ("delInstrText", "instrText")):
        for text in list(body.iter(qn(f"w:{deleted}"))):
            text.tag = qn(f"w:{name}")
    return doc


def _xml(element) -> bytes:
    return etree.tostring(element, method="c14n", exclusive=True)


def _signature(doc) -> list:
    """Every paragraph with its place, layout and formatted characters, equations and pictures."""
    out = []
    for p in doc.element.body.iter(qn("w:p")):
        path = [a.tag.rsplit("}", 1)[-1] for a in p.iterancestors()]
        cell = [
            len(list(a.itersiblings(a.tag, preceding=True))) for a in p.iterancestors(qn("w:tc"))
        ]
        layout, pieces = [], []
        for prop in p.find(qn("w:pPr")) if p.find(qn("w:pPr")) is not None else ():
            if prop.tag == qn("w:numPr"):
                num = doc.part.numbering_part.element.num_having_numId(prop.numId.val)
                starts = [s.get(qn("w:val")) for s in num.iter(qn("w:startOverride"))]
                layout.append(("list", starts))
            elif prop.tag != qn("w:rPr"):
                layout.append(_xml(prop))
        for run in p.iter(qn("w:r"), qn("m:oMath")):
            rpr = run.find(qn("w:rPr"))
            style = b"" if rpr is None else _xml(rpr)
            if run.tag == qn("m:oMath"):
                pieces.append(_xml(run))
            for blip in run.iter(qn("a:blip")):
                image = doc.part.related_parts[blip.get(qn("r:embed"))]
                pieces.append(hashlib.sha256(image.blob).hexdigest())
            text = "".join(t.text or "" for t in run.iter(qn("w:t"), qn("w:instrText")))
            pieces += [(char, style) for char in text]
        out.append((path, cell, layout, pieces))
    return out


def _assert_marked(old, new, marked):
    assert _signature(_resolved(marked, True)) == _signature(Document(new))
    assert _signature(_resolved(marked, False)) == _signature(Document(old))
    body = Document(marked).element.body
    ids = [e.get(qn("w:id")) for e in body.iter(qn("w:ins"), qn("w:del"), qn("w:pPrChange"))]
    pictures = [e.get("id") for e in body.iter() if e.tag.endswith("}docPr")]
    assert len(set(ids)) == len(ids) and len(set(pictures)) == len(pictures)


_WORDS = "alpha the $x_i^2$ **bold** *it* (Kim, 2020) 3.14 증가 요소 of".split()


def _edited(paper: dict, rng: random.Random) -> dict:
    """*paper* with one to six random edits of words, paragraphs, lists, tables and figures."""
    paper = copy.deepcopy(paper)
    nodes = [n for s in paper["sections"] for n in (s, *s.get("subsections", []))]
    for _ in range(rng.randint(1, 6)):
        node, table = rng.choice(nodes), rng.choice(paper["tables"])
        blocks = node["content"].split("\n\n")
        k = rng.randrange(len(blocks))
        words = blocks[k].split(" ")
        at = rng.randrange(len(words))
        edit = rng.randrange(13)
        if edit == 0:
            words[at:at] = rng.sample(_WORDS, 3)
        elif edit == 1:
            del words[at : at + rng.randint(1, 6)]
        elif edit == 2 and words[at].isalpha():
            words[at] = f"**{words[at]}**"
        blocks[k] = " ".join(words) or "x"
        if edit == 3:
            blocks.pop(k)
        elif edit == 4:
            blocks.insert(k, " ".join(rng.choices(_WORDS, k=9)))
        elif edit == 5:
            blocks.insert(k, f"$$E = m c^2 + {rng.randint(1, 9)}$$")
        elif edit == 6:
            blocks.insert(k, "- one item\n- two items\n  1. sub\n- three")
        elif edit == 7:
            rng.shuffle(blocks)
        elif edit == 8:
            table["rows"].insert(rng.randrange(3), ["new"] * len(table["headers"]))
        elif edit == 9:
            table["rows"] = table["rows"][:1]
        elif edit == 10:
            table["headers"].append("added")
            table["rows"] = [[*row, "1"] for row in table["rows"]]
        elif edit == 11:
            rng.shuffle(paper["figures"])
            table["rows"][0][-1] = "9.99"
        elif edit == 12:
            paper["references"].insert(rng.randrange(3), "New, A., 2025. A paper. J. Test 1, 1–2.")
            paper["tables"].append(copy.deepcopy(table))
        node["content"] = "\n\n".join(blocks)
    return paper


@pytest.mark.parametrize("seed", range(18))
def test_accept_all_gives_the_new_and_reject_all_the_old_manuscript(paper, tmp_path, seed):
    rng = random.Random(seed)
    journal = ("jweia", "cvpr", "aci_sj")[seed % 3]
    before = _edited(paper, rng) if seed % 2 else paper
    after = _edited(before, rng)
    old, new = (
        generate_word(p, journal, p["figures"], output_dir=str(tmp_path / name))
        for name, p in (("old", before), ("new", after))
    )
    marked = str(tmp_path / "marked.docx")
    track_docx(old, new, marked, author="A. Kim")
    _assert_marked(old, new, marked)
    assert not any(track_docx(new, new, marked).values())


def _body_docx(path, *paragraphs: str) -> str:
    doc = Document()
    for xml in paragraphs:
        doc.element.body.insert(
            len(doc.element.body) - 1, parse_xml(f"<w:p {nsdecls('w', 'r')}>{xml}</w:p>")
        )
    doc.save(path)
    return str(path)


def _run(text: str) -> str:
    return f'<w:r><w:t xml:space="preserve">{text}</w:t></w:r>'


def _field(result: str) -> str:
    begin, end = (f'<w:r><w:fldChar w:fldCharType="{t}"/></w:r>' for t in ("begin", "end"))
    return f"{begin}<w:r><w:instrText> REF f1 </w:instrText></w:r>{_run(result)}{end}"


def test_fields_links_and_bookmarks_are_kept_whole(tmp_path):
    mark = '<w:bookmarkStart w:id="7" w:name="f1"/>', '<w:bookmarkEnd w:id="7"/>'
    link = f"<w:hyperlink w:anchor='f1'>{_run('the link')}</w:hyperlink>"
    old = _body_docx(tmp_path / "old.docx", _run("See Fig. ") + _field("1") + _run(" and x."), link)
    new = _body_docx(
        tmp_path / "new.docx",
        mark[0] + _run("See") + mark[1] + _run(" Fig. ") + _field("2") + _run(" and y.") + link,
    )
    marked = str(tmp_path / "marked.docx")
    assert track_docx(old, new, marked) == {"insertions": 1, "deletions": 2, "format_changes": 0}
    _assert_marked(old, new, marked)
    body = Document(marked).element.body
    assert len(list(body.iter(qn("w:bookmarkStart")))) == 1
    assert [t.text for t in body.iter(qn("w:delInstrText"))] == [" REF f1 "]
    (inserted,) = [h for h in body.iter(qn("w:hyperlink"))]
    assert [c.tag for c in inserted] == [qn("w:ins")]


def test_marked_word_copy_names_the_author_and_is_well_formed(paper, tmp_path):
    new = copy.deepcopy(paper)
    new["sections"][0]["content"] = _INTRO.replace("The scatter is large.", "The scatter is small.")
    new["figures"] = [paper["figures"][1], *paper["figures"][1:]]
    result = marked_manuscript(paper, new, "jweia", str(tmp_path))
    assert (result["insertions"], result["deletions"]) == (2, 2)
    with zipfile.ZipFile(result["docx"]) as package:
        xml = package.read("word/document.xml")
    body = etree.fromstring(xml)
    changes = list(body.iter(qn("w:ins"), qn("w:del")))
    assert {c.get(qn("w:author")) for c in changes} == {"A. Kim"}
    assert "".join(t.text for t in body.iter(qn("w:delText"))) == "large"
    assert marked_manuscript(paper, paper, "jweia", str(tmp_path), "X")["insertions"] == 0


def test_latexdiff_output_is_repaired(paper, tmp_path, monkeypatch):
    output = b"\\DIFdelendFL \\bottomrule\n\\DIFaddendFL \\end{figure}\n"
    done = subprocess.CompletedProcess([], 0, output, b"Wide character")
    monkeypatch.setattr("utils.tracked_docx.shutil.which", lambda name: name)
    monkeypatch.setattr("utils.tracked_docx.subprocess.run", lambda *a, **k: done)
    result = marked_manuscript(paper, paper, "asce_jse", str(tmp_path), formats=["latex"])
    with open(result["tex"], encoding="utf-8") as f:
        assert f.read() == ("\\DIFdelendFL \\\\\n\\bottomrule\n\\DIFaddendFL\n\\end{figure}\n")
    stem = os.path.basename(result["tex"]).removesuffix("_marked.tex")
    assert (tmp_path / f"{stem}.bib").exists() and any((tmp_path / f"{stem}_figures").iterdir())


@pytest.mark.skipif(
    not (shutil.which("latexdiff") and shutil.which("pdflatex")), reason="needs latexdiff and TeX"
)
@pytest.mark.parametrize("journal", ["asce_jse", "aci_sj", "jweia"])
def test_marked_latex_compiles(paper, tmp_path, journal):
    new = copy.deepcopy(paper)
    paper["authors"] = "B. Lee"
    new["references"] = [
        *new["references"][1:],
        *(f"New, A., {y}. T. J. X 1, 1." for y in (2023, 2024)),
    ]
    new["sections"][2]["content"] += " The new residuals are smaller."
    new["tables"][0]["rows"].pop()
    new["tables"][1]["rows"].append(["SVR", "0.30", "0.20"])
    new["figure_captions"][2] = "Fig. 3. Residuals of the forest."
    tex = marked_manuscript(paper, new, journal, str(tmp_path), formats=["latex"])["tex"]
    with open(tex, encoding="utf-8") as f:
        assert "The new residuals are smaller." in f.read()
    done = subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", os.path.basename(tex)],
        cwd=tmp_path,
        capture_output=True,
    )
    assert done.returncode == 0, done.stdout[-1500:].decode("utf-8", "replace")


@pytest.fixture
def revised(paper):
    """*paper* after a revision: Section 2.2 is new, so 2.2 and 2.3 are now 2.3 and 2.4."""
    new = copy.deepcopy(paper)
    intro, methods, conclusions = new["sections"]
    intro["content"] = _INTRO.replace("The scatter is large.", "The scatter reaches 12%.")
    methods["subsections"].insert(
        1, {"heading": "Window", "content": "The window was varied from 100 to 300 s."}
    )
    conclusions["content"] = "Fig. 3 shows the residuals (Holmes, 2015). They are small."
    new["tables"][1]["rows"][1][2] = "0.15"
    new["tables"].append(
        {"caption": "Table 3. Windows.", "headers": ["s", "RMSE"], "rows": [["100", "0.3"]]}
    )
    new["references"][1:1] = [
        "Holmes, J.D., 2015. Wind loading of structures, third ed. CRC Press."
    ]
    new["references"].pop()
    return new


def _record(did: str, response: str = "Thank you.", comment: str = "Please explain.") -> dict:
    record = create_revision({"title": "T"}, [{"reviewer": "Reviewer 1", "comment": comment}])
    return address_comment(record, 1, response, did)


def test_changes_are_located(paper, revised):
    found = {(c["kind"], c["type"], c["where"]) for c in list_changes(paper, revised)}
    assert found == {
        ("edited", "text", "Section 1, paragraph 2"),
        ("added", "heading", "Section 2.2"),
        ("added", "text", "Section 2.2, paragraph 1"),
        ("edited", "text", "Section 3, paragraph 1"),
        ("edited", "cell", "Table 2, row “GBR”, column “MAE”"),
        ("added", "table", "Table 3"),
        ("added", "reference", "References"),
        ("removed", "reference", "References"),
    }
    cell = next(c for c in list_changes(paper, revised) if c["type"] == "cell")
    assert (cell["before"], cell["after"]) == ("0.14", "0.15")
    assert list_changes(paper, copy.deepcopy(paper)) == []


def test_renumbered_citations_are_not_changes(paper):
    numbered = copy.deepcopy(paper)
    numbered["references"] = [
        "[1] A. Kim, One, J. Test 1 (2020) 1.",
        "[2] B. Lee, Two, J. Test 2 (2021) 2.",
    ]
    numbered["sections"][0]["content"] = "Loads are high [1, 2]. They vary [2]."
    new = copy.deepcopy(numbered)
    new["references"] = [
        "[1] C. Han, New, J. Test 3 (2022) 3.",
        "[2] A. Kim, One, J. Test 1 (2020) 1.",
    ]
    new["references"].append("[3] B. Lee, Two, J. Test 2 (2021) 2.")
    new["sections"][0]["content"] = "Loads are high [2,3]. They vary [3]."
    assert [c["type"] for c in list_changes(numbered, new)] == ["reference"]


@pytest.mark.parametrize(
    "did",
    [
        "Section 2.2 is new: “The window was varied from 100 to 300 s.”",
        "Table 2: the MAE of GBR was corrected from 0.14 to 0.15.",
        "In Section 1 we now write “The scatter reaches 12%”.",
        "The sentence “The scatter is large” was replaced.",
        "Holmes (2015) is cited in Section 3; Davenport (1964) was removed.",
        "No change; the split is explained in Section 2.4.",
        "See Section 2.1.",
        "The provisions of Section 26.5 of ASCE 7-22 are now followed in Section 2.2.",
        "The former Section 2.2 is now Section 2.3.",
        "The number of tables was changed from 2 to 3 tables.",
        "표 2의 GBR MAE를 0.14에서 0.15로 수정하고 2.2절을 추가하였다.",
        'The terms "GBR" and "RF" are now used in Section 2.2, and "MLP" as well.',
        'The 12" pipe was added in Section 2.2 to the 24" pipe.',
        "We added the reference “Wind loading of structures, third ed.”.",
        "The axis of Fig. 1 was changed from 10 to 20 m/s.",
        "The y-axis label of Fig. 2 now reads “Normalized peak suction (-)”.",
        "The text was moved; Section 1 now states “Roof corners are exposed to conical vortices”.",
        "KDS 41 17 00 9.2절의 규정을 2.2절에 반영하였다.",
        "The limits follow ACI 318-19 (Section 26.5) and Section 9.2 of the code; see Section 2.2.",
        "",
    ],
)
def test_true_promises_are_not_flagged(paper, revised, did):
    assert check_promises(_record(did), paper, revised)["issues"] == []


@pytest.mark.parametrize(
    ("did", "code"),
    [
        ("Section 2.1 was rewritten.", "place_unchanged"),
        ("Section 2.9 was added.", "no_section"),
        ("Table 4 and Fig. 1 were added.", "no_table"),
        ("Fig. 7 was added.", "no_figure"),
        ("Table 2: the MAE was corrected from 0.14 to 0.16.", "value_change"),
        ("Section 1: “A mesh convergence study was made”.", "quote_missing"),
        ("Section 1 now states “Roof corners are exposed to conical vortices”.", "quote_unchanged"),
        ("Davenport (1964) is now cited in Section 1.", "citation_missing"),
    ],
)
def test_broken_promises_are_flagged(paper, revised, did, code):
    (issue,) = check_promises(_record(did), paper, revised)["issues"]
    assert (issue["code"], issue["reviewer"], issue["number"]) == (code, "Reviewer 1", 1)
    if code in ("place_unchanged", "quote_unchanged"):
        assert issue["places"][0]["pointer"].startswith("/sections/")


def test_an_edited_paragraph_answers_for_the_table_it_cites(paper):
    new = copy.deepcopy(paper)
    new["sections"][1]["content"] = _METHOD.replace("in Table 1.", "in Table 1 with their units.")
    record = _record("The discussion of Table 1 was extended.")
    assert check_promises(record, paper, new)["issues"] == []
    assert [i["code"] for i in check_promises(record, paper, paper)["issues"]] == [
        "place_unchanged"
    ]


def test_a_changed_table_note_is_a_change(paper):
    new = copy.deepcopy(paper)
    new["tables"][0]["notes"] = ["The peak factor is explained by Cook."]
    did = "A note was added to Table 1: “The peak factor is explained by Cook.”"
    assert check_promises(_record(did), paper, new)["issues"] == []
    (change,) = list_changes(paper, new)
    assert change["where"] == "Table 1, notes"
    assert [t["table"] for t in track_changes(paper, new)["tables_changed"]] == [1]


def test_clause_numbers_of_a_code_are_not_sections_of_the_paper(paper, revised):
    clauses = (
        "The load follows KDS 41 12 00의 2.3절 and 건축구조기준 2.3절. Section 2.3 of the code, "
        "Section 2.3 (ASCE 7-22), ACI 318-19 [12], Section 2.3 and Section 2.3(b) of ACI 318 apply."
    )
    old, new = (
        {**p, "sections": [*p["sections"], {"heading": "Codes", "content": clauses}]}
        for p in (paper, revised)
    )
    assert stale_cross_references(old, new) == []
    own = "The design follows ACI 318-19. Section 2.3 shows it."
    for p in (old, new):
        p["sections"] = [*p["sections"][:-1], {"heading": "Codes", "content": own}]
    assert len(stale_cross_references(old, new)) == 1


def test_redrawn_figure_is_a_change_only_when_the_files_can_be_compared(paper, tmp_path):
    record = _record("Fig. 2 was redrawn.")
    assert check_promises(record, paper, paper)["issues"] == []
    stored = store_submitted(tmp_path / "rec.json", paper, paper["figures"])
    with open(stored, encoding="utf-8") as f:
        old = json.load(f)
    old["figures"] = [str(tmp_path / "rec_submitted" / name) for name in old["figures"]]
    (issue,) = check_promises(record, old, paper)["issues"]
    assert issue["code"] == "place_unchanged"
    redrawn = {**paper, "figures": [paper["figures"][0], paper["figures"][0], paper["figures"][2]]}
    assert check_promises(record, old, redrawn)["issues"] == []


def test_stale_cross_references_are_found_and_corrected(paper, revised):
    (finding,) = stale_cross_references(
        {**paper, "sections": [*paper["sections"], _APPENDIX]},
        {**revised, "sections": [*revised["sections"], _APPENDIX]},
    )
    assert "Section 2.3 is now Section 2.4" in finding["message"]
    assert finding["places"][0]["pointer"] == "/sections/3/content"
    fixed, _found = update_cross_references(
        {**paper, "sections": [*paper["sections"], _APPENDIX]},
        {**revised, "sections": [*revised["sections"], _APPENDIX]},
    )
    assert fixed["sections"][3]["content"] == (
        "The checks are in Section 2.4. Section 2.3 of ACI 318-19 applies."
    )


_APPENDIX = {
    "heading": "Discussion",
    "content": "The checks are in Section 2.3. Section 2.3 of ACI 318-19 applies.",
}


def test_figure_inserted_without_renumbering_is_stale(paper):
    new = copy.deepcopy(paper)
    new["figure_captions"].insert(1, "Fig. 2. Window length.")
    new["figures"].insert(1, paper["figures"][0])
    stale = stale_cross_references(paper, new)
    assert [f["message"].split(": ")[1].split(",")[0] for f in stale] == [
        "Fig. 2 is now Fig. 3",
        "Fig. 3 is now Fig. 4",
    ]
    assert stale_cross_references(paper, update_cross_references(paper, new)[0]) == []


def test_stale_number_in_a_caption_is_corrected_and_not_a_change(paper):
    old = copy.deepcopy(paper)
    old["figure_captions"][2] = "Fig. 3. Residuals of the model in Fig. 2."
    old["tables"][0]["caption"] = "Table 1. Inputs of Fig. 2."
    new = copy.deepcopy(old)
    new["figure_captions"].insert(1, "Fig. 2. Window length.")
    new["figures"].insert(1, paper["figures"][0])
    assert [c["type"] for c in list_changes(old, new)] == ["figure"]
    fixed, stale = update_cross_references(old, new)
    assert [f["places"][0]["pointer"] for f in stale[-2:]] == [
        "/figure_captions/3",
        "/tables/0/caption",
    ]
    assert fixed["figure_captions"][3].endswith("Residuals of the model in Fig. 3.")
    assert fixed["tables"][0]["caption"] == "Table 1. Inputs of Fig. 3."
    assert [c["type"] for c in list_changes(old, fixed)] == ["figure"]
    assert stale_cross_references(old, fixed) == []


@pytest.mark.parametrize("name", ["sample_paper", "demo_tpu_ml", "demo_seismic_dl", "demo_ksce_kr"])
def test_bundled_examples_have_no_changes_against_themselves(name):
    path = (
        f"examples/{name}.json"
        if name == "sample_paper"
        else f"examples/{name}/paper/paper_content.json"
    )
    with open(os.path.join(os.path.dirname(cli.__file__), path), encoding="utf-8") as f:
        example = json.load(f)
    journal = {"demo_seismic_dl": "eng_structures", "demo_ksce_kr": "ksce_kr"}.get(name, "jweia")
    assert list_changes(example, example) == stale_cross_references(example, example) == []
    same, moved = renumber(example, journal)
    assert same == example and not any(moved.values())


def _two_reviewers() -> dict:
    comments = [
        {
            "reviewer": "Reviewer 1",
            "comment": "Vary the window.",
            "type": "major",
            "section": "Methods",
        },
        {"reviewer": "Reviewer 2", "comment": "Check the table.", "type": "major"},
        {"reviewer": "Reviewer 1", "comment": "Cite Holmes.", "type": "minor"},
    ]
    record = create_revision({"title": "Peak suction"}, comments)
    address_comment(record, 1, "Done.", "Section 2.2 and Table 3 are new.")
    address_comment(record, 2, "Corrected.", "Table 2, MAE of GBR.")
    return address_comment(record, 3, "We now cite Holmes (2015).", "Section 3")


def test_letter_numbers_the_comments_of_each_reviewer(paper, revised):
    letter = generate_response_letter(_two_reviewers())
    first, second = letter.split("\nReviewer 2\n")
    assert "Comment 1 (Section: Methods):" in first and "Comment 2:" in first
    assert "Comment 1:" in second and "Comment 2" not in second
    assert "MAJOR" not in letter and "Status:" not in letter


def test_letter_quotes_the_changes_with_the_page_and_line_of_the_pdf(paper, revised, tmp_path):
    log = []
    pdf = generate_pdf(revised, "jweia", revised["figures"], str(tmp_path), line_log=log)
    record = _two_reviewers()
    quotes = letter_quotes(record, paper, revised, log)
    assert quotes[2] == [("Table 2, row “GBR”, column “MAE”", "0.14 → 0.15")]
    assert [where.split(" (")[0] for where, _text in quotes[1]] == [
        "Section 2.2",
        "Section 2.2, paragraph 1",
        "Table 3",
    ]
    (where, text) = quotes[3][0]
    assert text == "“Fig. 3 shows the residuals (Holmes, 2015).”"
    page, line = map(int, re.search(r"page (\d+), line (\d+)", where).groups())
    with pdfplumber.open(pdf) as document:
        printed = document.pages[page - 1].extract_text()
    assert re.search(rf"^Fig\. 3 shows the residuals .*\n{line}$", printed, re.MULTILINE)

    letter = generate_response_letter(record, quotes=quotes, pdf_name="revised.pdf")
    assert "Page and line numbers refer to the file revised.pdf" in letter
    assert "- Table 2, row “GBR”, column “MAE”: 0.14 → 0.15" in letter
    path = write_response_letter(record, str(tmp_path / "letter.docx"), quotes, "revised.pdf")
    paragraphs = [p.text for p in Document(path).paragraphs]
    assert "Changes made. Section 3" in paragraphs
    assert paragraphs.count("Reviewer 1") == paragraphs.count("Reviewer 2") == 1
    assert any(p.startswith("Table 2, row “GBR”, column “MAE”: 0.14") for p in paragraphs)
    pages_only = letter_quotes(record, paper, revised, log, line_numbers=False)
    assert pages_only[3][0][0] == f"Section 3, paragraph 1 (page {page})"


def test_word_letter_takes_comments_copied_from_a_pdf(tmp_path):
    record = _record("Section 1", "See $x^2$.", "Explain the\x0c scatter\x02.\n\n- roofs")
    path = write_response_letter(record, str(tmp_path / "l.docx"))
    assert "Explain the  scatter." in [p.text for p in Document(path).paragraphs]


def test_equations_in_a_word_letter_are_real(paper, revised, tmp_path):
    new = copy.deepcopy(revised)
    new["sections"][1]["content"] += "\n\nThe error follows from \\eqref{eq:e} as $e = y - x$.\n\n"
    new["sections"][1]["content"] += "$$e = 1 \\label{eq:e}$$"
    record = _record("Section 2, paragraph 5 defines the error.")
    path = write_response_letter(
        record, str(tmp_path / "l.docx"), letter_quotes(record, paper, new)
    )
    doc = Document(path)
    assert any("follows from (2) as" in p.text for p in doc.paragraphs)
    assert len(list(doc.element.body.iter(qn("m:oMath")))) == 1


def test_cover_letter_of_a_revision(paper):
    letter = generate_cover_letter(paper, "jweia", revision=_two_reviewers())
    assert "the revised version of our manuscript" in letter
    assert "answers the 3 reviewer comments point by point" in letter


def test_diff_pairs_tables_by_caption_and_cells(paper):
    first = {"caption": "Table 1. New.", "headers": ["x"], "rows": [["1"]]}
    inserted = {**paper, "tables": [first, *paper["tables"]]}
    assert track_changes(paper, inserted)["tables_changed"] == [{"table": 1, "change": "added"}]
    assert track_changes(inserted, paper)["tables_changed"] == [{"table": 1, "change": "removed"}]
    swapped = {**paper, "tables": paper["tables"][::-1]}
    (moved,) = track_changes(paper, swapped)["tables_changed"]
    assert moved["change"] == "moved" and {moved["table"], moved["was"]} == {1, 2}
    grown = copy.deepcopy(paper)
    grown["tables"][1]["rows"].insert(0, ["SVR", "0.3", "0.2"])
    (entry,) = track_changes(paper, grown)["tables_changed"]
    assert (entry["table"], entry["cells_changed"], entry["caption_changed"]) == (2, 3, False)


def test_diff_reads_tables_without_headers_and_with_short_rows():
    old = {"caption": "Table 1. A.", "rows": [["a", "1"], [], ["b", "2"]]}
    new = {**old, "rows": [["a", "1"], [], ["b", "3"]]}
    (entry,) = track_changes({"tables": [old]}, {"tables": [new]})["tables_changed"]
    assert (entry["change"], entry["cells_changed"]) == ("modified", 1)
    (change,) = list_changes({"tables": [old]}, {"tables": [new]})
    assert (change["where"], change["after"]) == ("Table 1, row “b”, column 2", "3")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Figs. 5-7 show", "Figs. 6-8 show"),
        ("Figs. 8–9 show", "Figs. 9 and 5 show"),
        ("Figs. 8(a)–9(b) show", "Figs. 9(a) and 5(b) show"),
        ("그림 5는 표 2와 같고 그림 9(a)는 그림 7과", "그림 6은 표 3과 같고 그림 5(a)는 그림 8과"),
        ("Table 2 of ASTM C39/C39M", "Table 2 of ASTM C39/C39M"),
        ("KDS 41 12 00의 표 2, Supplementary Fig. 5", "KDS 41 12 00의 표 2, Supplementary Fig. 5"),
        ("as in EN 12390. Figure 5 shows", "as in EN 12390. Figure 6 shows"),
        ("Figs. 4–6 show", "Figs. 4, 6 and 7 show"),
        ("Fig. 4–6 shows", "Figs. 4, 6 and 7 shows"),
        ("Figures 5 and 9 show A and B", "Figures 6 and 5 show A and B"),
        ("Fig. 5(a)–(c) and Fig. 9b", "Fig. 6(a)–(c) and Fig. 5b"),
        ("Fig. 5, 6 specimens", "Fig. 6, 6 specimens"),
        ("Fig. 5 of Kim et al. (2020)", "Fig. 5 of Kim et al. (2020)"),
        ("(Kim, 2020, Fig. 5)", "(Kim, 2020, Fig. 5)"),
        ("Tables 1 and 2, Table 3", "Tables 1 and 3, Table 2"),
        ("Tables I and II, Table III", "Tables I and III, Table II"),
        ("그림 5~7과 표 2", "그림 6~8과 표 3"),
        ("Table 12 and Eq. 5", "Table 12 and Eq. 5"),
    ],
)
def test_mentions_are_renumbered(text, expected):
    maps = {"fig": {5: 6, 6: 7, 7: 8, 8: 9, 9: 5}, "tab": {2: 3, 3: 2}}
    refs = ["Kim, A., Lee, B., Han, C., 2020. Title. J. Test 1, 1–2."]
    assert renumber_mentions(text, maps, refs) == expected


def _inserted_figure(paper) -> dict:
    """*paper* with a new Fig. 4 cited before Fig. 2 and claims on two captions."""
    new = copy.deepcopy(paper)
    new["sections"][0]["content"] += "\n\nFig. 4 compares the codes."
    new["figure_captions"].append("Fig. 4. Codes.")
    new["claims"] = [{"text": "Fig. 4 compares the codes.", "passage": "/figure_captions/3"}]
    return new


def test_renumbered_figures_keep_files_captions_and_claims_together(paper, figs, tmp_path):
    folder = tmp_path / "work"
    folder.mkdir()
    names = ["fig_01_roof.png", "fig_02_model.png", "fig_03_res.png", "fig_04_codes.png"]
    files = [shutil.copy(figs[k], folder / name) for k, name in enumerate(names)]
    new = _inserted_figure({**paper, "figures": files})
    new["ai_generated_figures"] = [files[3]]
    result, moved = renumber(new, "jweia", figure_dir=folder / "new_figures")
    assert moved == {"figures": {2: 3, 3: 4, 4: 2}, "tables": {}, "references": {}}
    copied = [
        f"new_figures/{n}" for n in ("fig_02_codes.png", "fig_03_model.png", "fig_04_res.png")
    ]
    assert result["figures"] == [files[0], *copied]
    assert result["ai_generated_figures"] == copied[:1]
    assert result["figure_captions"][1] == "Fig. 2. Codes."
    assert result["claims"] == [
        {"text": "Fig. 2 compares the codes.", "passage": "/figure_captions/1"}
    ]
    placed = [files[0], *(str(folder / name) for name in copied)]
    assert not check_citations(result, "jweia", placed)["figures"]["out_of_order"]
    assert "figure_order" not in {c["name"] for c in check_paper(result, "jweia", placed)["checks"]}
    with pytest.raises(ValueError, match="3 figure files but 4 captions"):
        renumber({**new, "figures": files[:3]}, "jweia")


def test_a_second_run_into_the_same_folder_keeps_every_picture(paper, figs, tmp_path):
    files = [shutil.copy(figs[k], tmp_path / f"fig_{k + 1}.png") for k in range(3)]
    pictures = dict(
        zip(paper["figure_captions"], (open(f, "rb").read() for f in files), strict=True)
    )
    new = {**paper, "figures": files, "tables": [], "ai_generated_figures": files[1:2]}
    for text in ("Fig. 3, Fig. 1 and Fig. 2.", "Fig. 2, Fig. 3 and Fig. 1."):
        new["sections"] = [{"heading": "Introduction", "content": text}]
        new, _moved = renumber(new, "jweia", new["figures"], figure_dir=tmp_path / "new_figures")
        new["figures"] = [str(tmp_path / f) for f in new["figures"]]
        new["ai_generated_figures"] = [str(tmp_path / f) for f in new["ai_generated_figures"]]
        assert [os.path.basename(f) for f in new["figures"]] == [f"fig_{n}.png" for n in (1, 2, 3)]
        shown = {
            caption[8:]: open(f, "rb").read()
            for caption, f in zip(new["figure_captions"], new["figures"], strict=True)
        }
        assert shown == {caption[8:]: data for caption, data in pictures.items()}
        marked = new["figures"].index(new["ai_generated_figures"][0])
        assert "Model layout" in new["figure_captions"][marked]


@pytest.mark.parametrize("seed", range(5))
def test_renumber_restores_shuffled_figures_and_tables(paper, seed):
    rng = random.Random(seed)
    maps = {
        kind: dict(enumerate(rng.sample(range(1, n + 1), n), 1))
        for kind, n in (("fig", 3), ("tab", 2))
    }
    shuffled = copy.deepcopy(paper)
    _map_texts(shuffled, *[lambda text: renumber_mentions(text, maps)] * 2)
    for key, kind in (("figures", "fig"), ("figure_captions", "fig"), ("tables", "tab")):
        shuffled[key] = [shuffled[key][k - 1] for k in sorted(maps[kind], key=maps[kind].get)]
    assert renumber(shuffled, "jweia")[0] == paper


@pytest.mark.parametrize("journal", ["cem_con_res", "cvpr"])
def test_references_follow_the_citation_or_the_alphabet(paper, journal):
    new = copy.deepcopy(paper)
    new["references"] = [
        "[1] A. Kim, One, J. Test 1 (2020) 1.",
        "[2] D. Yoo, Two, J. Test 2 (2021) 2.",
        "[3] C. Han, New, J. Test 3 (2022) 3.",
    ]
    new["reference_records"] = [{"n": n} for n in (1, 2, 3)]
    new["sections"] = [{"heading": "Introduction", "content": "Kim [1], Han [3] and all [1–3]."}]
    result, moved = renumber(new, journal)
    order = {"cem_con_res": ([1, 3, 2], {3: 2, 2: 3}), "cvpr": ([3, 1, 2], {3: 1, 1: 2, 2: 3})}[
        journal
    ]
    assert [r["n"] for r in result["reference_records"]] == order[0]
    assert moved["references"] == order[1]
    assert [int(r[1]) for r in result["references"]] == [1, 2, 3]
    names = {int(r[1]): r.split()[2].rstrip(",") for r in result["references"]}
    kim, han = re.findall(r"\[(\d)\]", result["sections"][0]["content"])
    assert (names[int(kim)], names[int(han)]) == ("Kim", "Han")
    assert renumber(paper, "jweia")[1]["references"] == {}


def test_venues_are_ordered_by_the_work_that_remains(paper):
    paper = {**paper, "title": "Long " * 15 + "title of a paper on suction"}
    venues = [j for j in list_journals() if j["key"] in ("aci_sj", "eng_structures")]
    rows = compare_venues(paper, "jweia", venues, paper["figures"])
    assert [r["critical"] for r in rows] == sorted(len(r["items"]) for r in rows)
    needs = {
        r["key"]: [i["message"] for i in r["items"] if i["check"] == "title_length"] for r in rows
    }
    assert "journal maximum: 70" in needs["aci_sj"][0] and not needs["eng_structures"]


def _cli(capsys, *argv) -> tuple[int, str, str]:
    code = cli.main([str(a) for a in argv])
    out, err = capsys.readouterr()
    return code, out, err


def test_revision_commands_from_init_to_letter(paper, revised, tmp_path, capsys):
    old, new, record = (tmp_path / name for name in ("v1.json", "v2.json", "rec.json"))
    old.write_text(json.dumps(paper), encoding="utf-8")
    new.write_text(json.dumps(revised), encoding="utf-8")
    comments = tmp_path / "c.json"
    comments.write_text(
        json.dumps([{"reviewer": "R1", "comment": "Check the table."}]), encoding="utf-8"
    )
    versions = ("--record", record, "--new", new)
    record.write_text(json.dumps(_two_reviewers()), encoding="utf-8")
    code, _out, err = _cli(capsys, "revision", "check", *versions)
    assert code == 1 and "--old is required" in err
    record.unlink()

    code, out, _err = _cli(
        capsys, "revision", "init", "-p", old, "-c", comments, "--record", record
    )
    assert code == 0 and submitted_path(record).is_file()
    assert "Submitted paper and 3 figure file(s) kept in" in out and "rec_submitted" in out
    answer = (
        "revision",
        "address",
        "--record",
        record,
        "--id",
        1,
        "--response",
        "Done.",
        "--changes",
    )
    _cli(capsys, *answer, "Section 2.1 was rewritten.")
    code, out, _err = _cli(capsys, "revision", "check", *versions, "--strict", "--json")
    assert code == 1 and json.loads(out)["issues"][0]["code"] == "place_unchanged"
    letter = tmp_path / "out" / "letter.docx"
    code, _out, err = _cli(capsys, "revision", "letter", *versions, "-j", "jweia", "-o", letter)
    assert code == 0 and "R1, comment 1: Section 2.1: the same in both versions" in err
    assert letter.is_file() and list(letter.parent.glob("*_jweia.pdf"))
    assert _cli(capsys, "revision", "letter", *versions, "--strict")[0] == 1
    _cli(capsys, *answer, "Table 2, MAE of GBR.")
    code, out, _err = _cli(capsys, "revision", "check", *versions, "--strict")
    assert code == 0 and "Section 2.2, paragraph 1 (added)" in out

    out_dir = tmp_path / "marked"
    code, out, _err = _cli(
        capsys, "revision", "markup", *versions, "-j", "jweia", "-o", out_dir, "--json"
    )
    assert code == 0 and os.path.isfile(json.loads(out)["docx"])


def test_markup_without_latexdiff_names_the_package(paper, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("utils.tracked_docx.shutil.which", lambda name: None)
    path = tmp_path / "v.json"
    path.write_text(json.dumps({**paper, "figures": []}), encoding="utf-8")
    code, _out, err = _cli(
        capsys,
        "revision",
        "markup",
        "--old",
        path,
        "--new",
        path,
        "-j",
        "jweia",
        "--format",
        "latex",
    )
    assert code == 1 and "latexdiff is not installed" in err
    assert "names no figure files in 'figures'; only the captions are printed" in err


def test_renumber_command(paper, figs, tmp_path, capsys):
    new = _inserted_figure({**paper, "figures": figs[:4]})
    path, out_path = tmp_path / "v2.json", tmp_path / "v3.json"
    path.write_text(json.dumps(new), encoding="utf-8")
    code, out, _err = _cli(capsys, "renumber", "-p", path, "-j", "jweia", "-o", out_path)
    assert code == 0 and "Figures     2 -> 3, 3 -> 4, 4 -> 2" in out
    code, out, _err = _cli(capsys, "check-citations", "-p", out_path, "-j", "jweia")
    assert "numerical order" not in out
    old = tmp_path / "v1.json"
    old.write_text(json.dumps(paper), encoding="utf-8")
    stale = copy.deepcopy(paper)
    stale["figure_captions"].insert(1, "Fig. 2. Window length.")
    stale["figures"] = figs[:4]
    stale["sections"][0]["content"] += "\n\nFig. 2 is new."
    path.write_text(json.dumps(stale), encoding="utf-8")
    code, out, _err = _cli(
        capsys, "renumber", "-p", path, "--old", old, "-j", "jweia", "-o", out_path
    )
    assert code == 0 and "Fig. 2 is now Fig. 3" in out and "already in order" in out
    with open(out_path, encoding="utf-8") as f:
        assert "Fig. 3 shows the model" in json.load(f)["sections"][1]["content"]
    code, out, _err = _cli(
        capsys, "renumber", "-p", path, "--old", old, "-j", "jweia", "-o", out_path, "--json"
    )
    assert code == 0 and len(json.loads(out)["stale_references"]) == 2


def test_venues_command(paper, tmp_path, capsys, monkeypatch):
    kept = ("jweia", "eng_structures", "aci_sj", "jksmi", "cvpr")
    monkeypatch.setattr(
        cli, "list_journals", lambda: [j for j in list_journals() if j["key"] in kept]
    )
    path = tmp_path / "v.json"
    path.write_text(json.dumps(paper), encoding="utf-8")
    base = ("venues", "-p", path, "--from", "jweia")
    code, out, _err = _cli(capsys, *base)
    assert code == 0 and "for the author to judge" in out
    assert re.findall(r"^ +\d+  (\w+)", out, re.MULTILINE).__len__() == 3
    assert "publishes in Korean" in out and "jweia" not in out
    q1 = json.loads(_cli(capsys, *base, "--q1", "--json")[1])
    assert {row["key"] for row in q1} == {"eng_structures", "aci_sj"}
    assert [r["key"] for r in json.loads(_cli(capsys, *base, "--conferences", "--json")[1])] == [
        "cvpr"
    ]
    assert len(json.loads(_cli(capsys, *base, "-n", 1, "--json")[1])) == 1
    assert "(no venue matches)" in _cli(capsys, *base, "--conferences", "--q1")[1]
