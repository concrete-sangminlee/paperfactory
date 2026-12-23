"""Regression tests for the command line, pipeline runs, web UI export and blinded copies."""

import json
import os
import shutil
import stat
import subprocess
import sys
import warnings
import zipfile
from pathlib import Path

import pytest

import cli
from pipeline import PaperPipeline, PipelineStep, find_state, list_runs
from tests._paper_fixtures import passing_paper
from utils.blind_copy import blind_copy
from utils.paper_io import outputs_root, write_json_file
from utils.submission_utils import generate_cover_letter

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples" / "demo_tpu_ml"
DEMO_PAPER = DEMO / "paper" / "paper_content.json"


def run(capsys, *argv):
    code = cli.main([str(a) for a in argv])
    out, err = capsys.readouterr()
    return code, out, err


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    return path


def demo_paper():
    return json.loads(DEMO_PAPER.read_text(encoding="utf-8"))


@pytest.fixture
def runs_dir(tmp_path, monkeypatch):
    path = tmp_path / "runs"
    monkeypatch.setenv("PAPERFACTORY_RUNS_DIR", str(path))
    return path


class TestFigureArguments:
    names = [f"fig_{i}_x.png" for i in range(1, 13)]

    @pytest.fixture
    def folder(self, tmp_path):
        folder = tmp_path / "figs"
        folder.mkdir()
        for name in self.names:
            (folder / name).write_bytes(b"x")
        return folder

    def test_images_follow_their_numbers(self, folder):
        texts = [str(folder / n) for n in self.names]
        by_byte = sorted(texts)
        by_locale = sorted(texts, key=lambda p: p.replace("_", " "))
        for value in ([str(folder)], [str(folder / "*.png")], by_byte, by_locale):
            assert [os.path.basename(p) for p in cli._figure_list(value)] == self.names

    def test_a_chosen_order_is_kept(self, folder):
        chosen = [str(folder / self.names[i]) for i in (2, 0, 1)]
        assert cli._figure_list(chosen) == chosen

    @pytest.mark.parametrize(
        "given",
        [
            ["g/Mesh.png", "g/Setup.png", "g/arch.png", "g/loads.png"],
            ["B/fig_1.png", "a/fig_2.png"],
            ["setup.png", "setup2.png"],
            ["setup2.png", "setup.png"],
            ["fig_2.png", "fig_10.png", "fig_1.png"],
        ],
    )
    def test_only_numbers_move_explicit_paths(self, capsys, given):
        assert cli._figure_list(given, warn_missing=False) == given
        assert capsys.readouterr().err == ""

    def test_number_order_is_announced(self, capsys):
        given = ["fig_1.png", "fig_10.png", "fig_2.png"]
        figures = cli._figure_list(given, warn_missing=False)
        assert figures == ["fig_1.png", "fig_2.png", "fig_10.png"]
        assert "number order: fig_1.png, fig_2.png, fig_10.png" in capsys.readouterr().err

    def test_png_twin_is_not_a_second_figure(self, folder):
        for name in self.names:
            (folder / name).with_suffix(".pdf").write_bytes(b"x")
        for value in ([str(folder)], sorted(str(p) for p in folder.iterdir())):
            figures = cli._figure_list(value)
            assert [os.path.basename(p) for p in figures] == [
                n.replace(".png", ".pdf") for n in self.names
            ]

    def test_comma_in_a_file_name(self, folder, tmp_path):
        path = folder / "fig 1, wind.png"
        path.write_bytes(b"x")
        assert cli._figure_list([str(path)]) == [str(path)]
        assert cli._figure_list(["figs/fig 1, wind.png"], paper_dir=tmp_path) == [str(path)]
        pair = [str(folder / n) for n in self.names[:2]]
        assert cli._figure_list([",".join(pair)]) == pair

    @pytest.mark.parametrize("shape", [lambda p: {"path": p}, str])
    def test_shapes_accepted_by_check_paper(self, capsys, tmp_path, shape):
        figures = [shape(str(p)) for p in sorted((DEMO / "figures").iterdir())]
        paper = write(tmp_path / "p.json", demo_paper() | {"figures": figures})
        assert run(capsys, "check", "-p", paper, "-j", "jweia", "--strict")[0] == 0

    def test_single_string_and_invalid_value(self, capsys, tmp_path):
        figure = str(next((DEMO / "figures").iterdir()))
        paper = write(tmp_path / "p.json", demo_paper() | {"figures": figure})
        assert "not found" not in run(capsys, "check", "-p", paper, "-j", "jweia")[2]
        paper = write(tmp_path / "p.json", demo_paper() | {"figures": 5})
        code, _, err = run(capsys, "check", "-p", paper, "-j", "jweia")
        assert code == 1 and "must be a list of figure file paths" in err


class TestInputFiles:
    def test_empty_bib_leaves_the_manuscript_alone(self, capsys, tmp_path, runs_dir):
        bib = tmp_path / "t.bib"
        bib.write_text("Kim 2020, Title", encoding="utf-8")
        paper = tmp_path / "p.json"
        shutil.copy(DEMO_PAPER, paper)
        code, _, err = run(capsys, "import-bib", "-b", bib, "--into", paper)
        assert code == 1 and "No BibTeX entries" in err
        assert paper.read_bytes() == DEMO_PAPER.read_bytes()
        run_id = PaperPipeline("t", "jweia").state.run_id
        assert run(capsys, "step", "complete", "-r", run_id, "--references", bib)[0] == 1

    @pytest.mark.parametrize("encoding", ["cp949", "utf-16", "utf-8-sig"])
    def test_response_file_encodings(self, capsys, tmp_path, encoding):
        comments = write(tmp_path / "c.json", [{"reviewer": "R1", "comment": "c"}])
        record, answer = tmp_path / "r.json", tmp_path / "a.txt"
        answer.write_bytes("수정했습니다\n".encode(encoding))
        run(capsys, "revision", "init", "-p", DEMO_PAPER, "-c", comments, "--record", record)
        code, _, err = run(
            capsys, "revision", "address", "--record", record, "--id", 1,
            "--response-file", answer, "--changes", "x",
        )  # fmt: skip
        assert code == 0, err
        saved = json.loads(record.read_text(encoding="utf-8"))
        assert saved["comments"][0]["response"] == "수정했습니다"

    @pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
    def test_json_permissions(self, tmp_path, runs_dir):
        old_umask = os.umask(0o027)
        try:
            path = tmp_path / "p.json"
            write_json_file(path, {})
            assert stat.S_IMODE(path.stat().st_mode) == 0o640
            path.chmod(0o664)
            write_json_file(path, {})
            assert stat.S_IMODE(path.stat().st_mode) == 0o664
            state = Path(PaperPipeline("t", "jweia").state.state_path)
            assert stat.S_IMODE(state.stat().st_mode) == 0o640
        finally:
            os.umask(old_umask)


class TestRuns:
    @staticmethod
    def finished(paper):
        p = PaperPipeline("t", "jweia")
        p.complete_step(references=["a"])
        p.complete_step(research_design={"a": 1})
        p.complete_step(figure_paths=["f"])
        p.complete_step(analysis_results={"a": 1})
        p.complete_step(paper_content=paper)
        return p

    def test_run_gives_the_same_answer_from_any_folder(
        self, capsys, tmp_path, runs_dir, monkeypatch
    ):
        monkeypatch.chdir(DEMO)
        run_id = PaperPipeline("t", "jweia").state.run_id
        obj = write(tmp_path / "o.json", {"a": 1})
        paper = "paper/paper_content.json"
        for option in (
            ("--references", paper), ("--design", obj), ("--figures", "figures"),
            ("--analysis", obj), ("--paper", paper),
        ):  # fmt: skip
            assert run(capsys, "step", "complete", "-r", run_id, *option)[0] == 0
        monkeypatch.chdir(tmp_path)
        assert run(capsys, "check", "-r", run_id, "--strict")[0] == 0
        assert run(capsys, "check-evidence", "-r", run_id, "--strict")[0] == 0

    @pytest.mark.parametrize(
        "name", ["missing.json", "../outside.json", "pipeline_state.json", "../work/r.json"]
    )
    def test_unusable_artifacts_only_warn(self, capsys, tmp_path, runs_dir, name):
        work = tmp_path / "work"
        work.mkdir()
        write(work / "pipeline_state.json", {})
        write(work / "r.json", {})
        claim = {"text": "t", "evidence": [{"artifact": name, "pointer": "/a", "value": 1}]}
        paper = write(work / "p.json", {"title": "T", "claims": [claim]})
        p = self.finished({"a": 1})
        p.revert_to("paper_writing")
        code, _, err = run(capsys, "step", "save", "-r", p.state.run_id, "--paper", paper)
        assert code == 0 and "was not copied" in err
        assert PaperPipeline.resume(p.state.state_path).state.paper_content["title"] == "T"
        assert [d.name for d in runs_dir.iterdir()] == [p.state.run_id]

    def test_a_different_claim_file_is_kept(self, capsys, tmp_path, runs_dir):
        p = self.finished({"a": 1})
        p.revert_to("paper_writing")
        folder = Path(p.state.output_dir)
        claim = {"text": "t", "evidence": [{"artifact": "r.json", "pointer": "/a", "value": 1}]}
        messages = []
        for value in ({"big": 1}, {"big": 1}, {"x": 1}):
            write(tmp_path / "r.json", value)
            paper = write(tmp_path / "p.json", {"title": "T", "claims": [claim]})
            messages.append(run(capsys, "step", "save", "-r", p.state.run_id, "--paper", paper)[2])
        (kept,) = folder.glob("r.replaced_*.json")
        assert messages[:2] == ["", ""] and str(kept) in messages[2]
        assert json.loads(kept.read_text(encoding="utf-8")) == {"big": 1}
        assert json.loads((folder / "r.json").read_text(encoding="utf-8")) == {"x": 1}

    def test_revert_keeps_a_copy_each_time(self, capsys, runs_dir):
        run_id = self.finished({"title": "KEEP"}).state.run_id
        code, _, err = run(capsys, "step", "save", "-r", run_id, "--paper", DEMO_PAPER)
        assert code == 1 and "paperfactory step revert" in err and "revert_to" not in err
        copies = []
        for step in ("result_analysis", "code_execution"):
            out = run(capsys, "step", "revert", "-r", run_id, "--to", step)[1]
            copies.append(out.split("discarded outputs: ")[1].splitlines()[0])
        assert len(set(copies)) == 2
        kept = json.loads(Path(copies[0]).read_text(encoding="utf-8"))
        assert kept["paper_content"] == {"title": "KEEP"}

    def test_unsaved_run_reverts_without_a_copy(self, runs_dir):
        p = PaperPipeline("t", "jweia", persist=False)
        p.state.current_step = PipelineStep.RESEARCH_DESIGN
        assert p.revert_to("literature_review") is None

    def test_damaged_run_is_named(self, runs_dir):
        PaperPipeline("Older", "jweia")
        damaged = Path(PaperPipeline("Newer", "jweia").state.state_path)
        damaged.write_text('{"broken', encoding="utf-8")
        result = subprocess.run(
            [sys.executable, ROOT / "cli.py", "status"], capture_output=True, encoding="utf-8"
        )
        assert result.returncode == 0 and "Older" in result.stdout
        assert result.stderr.startswith(f"Warning: Skipping unreadable pipeline run {damaged}")
        assert len(result.stderr.splitlines()) == 1

    def test_runs_beside_the_code_are_pointed_out(self, capsys, tmp_path, runs_dir, monkeypatch):
        monkeypatch.setattr(cli, "PROJECT_ROOT", str(tmp_path))
        commands = (("runs",), ("status",), ("status", "-r", "run_x"))
        assert not any("Earlier runs" in run(capsys, *argv)[2] for argv in commands)
        folder = tmp_path / "outputs" / "papers"
        write_json_file(folder / "run_x" / "pipeline_state.json", {})
        for argv in commands:
            assert f"PAPERFACTORY_RUNS_DIR={folder}" in run(capsys, *argv)[2]
        monkeypatch.setenv("PAPERFACTORY_RUNS_DIR", str(folder))
        assert "Earlier runs" not in run(capsys, "runs")[2]

    def test_default_run_is_the_first_listed(self, runs_dir):
        PaperPipeline("old", "jweia")
        newest = PaperPipeline("new", "jweia")
        newest.add_note("n")
        os.rename(runs_dir / newest.state.run_id, runs_dir / "wind_paper")
        assert (
            find_state()
            == list_runs()[0]["path"]
            == str(runs_dir / "wind_paper" / "pipeline_state.json")
        )


class TestInstallation:
    def test_outputs_root(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        assert outputs_root(str(ROOT)) == str(ROOT / "outputs")
        assert outputs_root(str(tmp_path / "site-packages")) == str(tmp_path / "outputs")

    def test_installed_copy_writes_to_the_current_folder(self, tmp_path):
        site, work = tmp_path / "site", tmp_path / "work"
        site.mkdir()
        work.mkdir()
        shutil.copy(ROOT / "cli.py", site)
        for package in ("utils", "pipeline", "guidelines"):
            shutil.copytree(
                ROOT / package, site / package, ignore=shutil.ignore_patterns("__pycache__")
            )
        env = {k: v for k, v in os.environ.items() if not k.startswith("PAPERFACTORY_")}
        paper = write(work / "p.json", {"title": "T", "authors": "A B", "sections": []})
        for argv in (["new", "-t", "x", "-j", "jweia"], ["export", "-p", paper, "-j", "jweia"]):
            subprocess.run(
                [sys.executable, site / "cli.py", *argv],
                cwd=work, env=env, check=True, capture_output=True,
            )  # fmt: skip
        assert not (site / "outputs").exists()
        written = {p.suffix or "run" for p in (work / "outputs" / "papers").iterdir()}
        assert written == {"run", ".docx"}

    def test_light_commands_do_not_load_the_numeric_stack(self):
        code = (
            "import sys, cli; cli.main(['journals']); heavy = {'scipy', 'pandas', 'matplotlib'};"
            "assert not heavy & set(sys.modules); from utils import *;"
            "import utils; assert generate_word and utils.word_generator;"
            "assert abbreviate_journal('Engineering Structures') == 'Eng. Struct.'"
        )
        subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True, capture_output=True)

    def test_unknown_public_name(self):
        with pytest.raises(ImportError):
            from utils import no_such_name  # noqa: F401

    def test_one_ruff_version(self):
        texts = [
            (ROOT / name).read_text(encoding="utf-8")
            for name in ("requirements-dev.txt", "pyproject.toml", ".pre-commit-config.yaml")
        ]
        pin = next(line for line in texts[0].splitlines() if line.startswith("ruff=="))
        assert f'"{pin}"' in texts[1]
        assert f"rev: v{pin.removeprefix('ruff==')}" in texts[2]
        workflow = (ROOT / ".github/workflows/tests.yml").read_text(encoding="utf-8")
        assert "ruff==0" not in workflow


class TestFinalize:
    def test_blocked_run_marks_earlier_files(self, capsys, tmp_path):
        out = tmp_path / "out"
        good = ("-j", "jweia", "-f", DEMO / "figures", "-o", out)
        assert run(capsys, "finalize", "-p", DEMO_PAPER, *good)[0] == 0
        bad = write(tmp_path / "bad.json", demo_paper() | {"abstract": "[FILL ABSTRACT]"})
        for _ in range(2):
            code, text, _ = run(capsys, "finalize", "-p", bad, *good)
            assert code == 1
            for place in (text, (out / "submission_report.md").read_text(encoding="utf-8")):
                assert "Out of date" in place and "cover_letter.txt" in place
        assert "Out of date" not in run(capsys, "finalize", "-p", DEMO_PAPER, *good)[1]

    @pytest.mark.parametrize("move", [False, True])
    def test_earlier_files_are_those_beside_the_report(self, tmp_path, move):
        first, second = tmp_path / "first", tmp_path / "second"
        (first / "review").mkdir(parents=True)
        names = ("a.docx", "a.pdf", "review/a.pdf")
        for name in names:
            (first / name).write_bytes(b"x")
        outputs = {name: str(first / name) for name in names}
        write(first / "submission_report.json", {"outputs": outputs})
        (shutil.move if move else shutil.copytree)(first, second)
        (second / "a.docx").unlink()
        assert cli._earlier_outputs(str(second / "submission_report.json")) == [
            str(second / "a.pdf"),
            str(second / "review" / "a.pdf"),
        ]

    def test_default_folder_is_per_paper(self, capsys, tmp_path, monkeypatch):
        monkeypatch.setattr(cli, "DEFAULT_PAPERS_DIR", str(tmp_path))
        for journal in ("jweia", "thin_walled"):
            run(capsys, "finalize", "-p", DEMO_PAPER, "-j", journal, "--no-export")
        assert len(list(tmp_path.glob("*/submission_report.md"))) == 2


AUTHORS = [
    {
        "name": "Jane Q. Doe",
        "affiliations": ["Dept. of CS, Example University, Seoul"],
        "email": "jane@example.edu",
        "orcid": "0000-0002-1825-0097",
        "corresponding": True,
    },
    {"name": "J.H. Kim", "affiliations": ["KAIST"]},
]
IDENTIFIED = {
    "title": "T",
    "title_en": "T",
    "authors": AUTHORS,
    "affiliations": ["KAIST"],
    "authors_en": "Jane Q. Doe, J.H. Kim",
    "english": {"title": "T", "authors": "Jane Q. Doe"},
    "abstract": "a",
    "acknowledgments": "Thanks Bob",
    "funding": "Grant 42",
    "credit_statement": "Jane Q. Doe: Writing",
    "ai_declaration": "We used a tool.",
    "sections": [
        {
            "heading": "1. Introduction",
            "content": "Clean text (Kim et al., 2020).",
            "subsections": [{"heading": "Funding", "content": "Grant 42"}],
        },
        {"heading": "Funding mechanisms for bridges", "content": "x"},
        {"heading": "ACKNOWLEDGEMENTS", "content": "Thanks Bob"},
        {"heading": "Author Contributions", "content": "Jane"},
    ],
    "references": ["J.H. Kim, Title, 2020."],
}


class TestBlindCopy:
    def test_removes_identity_and_keeps_the_rest(self):
        before = json.dumps(IDENTIFIED)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            blind = blind_copy(IDENTIFIED)
        assert [str(w.message) for w in caught] == [
            "removed the section 'Funding'",
            "removed the section 'ACKNOWLEDGEMENTS'",
            "removed the section 'Author Contributions'",
        ]
        assert json.dumps(IDENTIFIED) == before
        assert blind["ai_declaration"] and blind["references"] == IDENTIFIED["references"]
        assert [s["heading"] for s in blind["sections"]] == [
            "1. Introduction",
            "Funding mechanisms for bridges",
        ]
        text = json.dumps({k: v for k, v in blind.items() if k != "references"})
        for secret in ("Doe", "KAIST", "Bob", "Grant 42", "example.edu", "J.H. Kim"):
            assert secret not in text

    @pytest.mark.parametrize(
        ("sentence", "found"),
        [
            ("Tests by J.H. Kim were used.", "J.H. Kim"),
            ("Specimens were cast at Example University.", "Example University"),
            ("KAIST supplied the data.", "KAIST"),
            ("This extends our previous work [3].", "our previous work"),
            ("As we previously showed [3], it holds.", "we previously showed"),
            ("Code: https://github.com/jdoe/repo.", "github.com/jdoe/repo"),
            ("Contact lab@example.edu for data.", "lab@example.edu"),
            ("본 연구팀의 실험을 사용하였다.", "본 연구팀"),
        ],
    )
    def test_reports_what_is_left_in_the_text(self, sentence, found):
        paper = IDENTIFIED | {"sections": [{"heading": "Methods", "content": sentence}]}
        with pytest.warns(UserWarning, match="may identify the authors") as caught:
            blind = blind_copy(paper)
        assert blind["sections"][0]["content"] == sentence
        assert any(found in str(w.message) and "sections[0]" in str(w.message) for w in caught)

    @pytest.mark.parametrize(
        ("heading", "removed", "warned"),
        [
            ("Acknowledgments and Disclosure of Funding", True, True),
            ("감사의 글 (Acknowledgements)", True, True),
            ("7. CRediT authorship contribution statement", True, True),
            ("Funding/Acknowledgment", True, True),
            ("연구비 지원", True, True),
            ("Authors’ information", True, True),
            ("Author details", True, True),
            ("ORCID", True, True),
            ("Corresponding author", True, True),
            ("Financial support", True, True),
            ("Selective Acknowledgment Design", False, True),
            ("Credit Statement Fraud", False, True),
            ("Biographical Data Extraction", False, True),
            ("연구비 배분 모형", False, True),
            ("Author Contributions Mining", False, True),
            ("Credit risk", False, False),
            ("Funding mechanisms for bridges", False, False),
        ],
    )
    def test_only_whole_identity_headings_are_removed(self, heading, removed, warned):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            blind = blind_copy({"sections": [{"heading": heading, "content": "x"}]})
        assert (not blind["sections"], bool(caught)) == (removed, warned)
        assert all(heading in str(w.message) for w in caught)

    @pytest.mark.parametrize(
        ("authors", "text", "found"),
        [
            ("Hong, G., O'Hara, J.", "G. Hong; J. O’Hara; Hong, G. did", 3),
            ([{"name": "Gildong Hong"}], "G. Hong; G.D. Hong; Hong, G. did; HONG, G.", 4),
            ([{"name": "SangMin Lee"}], "S.M. Lee; Lee SM; Sang Min Lee; Sang-min Lee", 4),
            ("Lee, S.M., Kim, J.H.", "S.M. Lee tested; SangMin Lee", 2),
            ("Jane Q. Doe, 홍길동", "Jane Doe; J. Doe; 홍길동이", 3),
            ("G. Hong", "0000-0002-1825-0097; https://hong-lab.github.io/x", 2),
            ("SangMin Lee", "Kim and Lee (2020); Lee et al.; H.J. Lee; Lee, Seismic; S. Kim", 0),
            ("S. Lee, A. An", "Lee, Seismic; Lee, Kim (2020); an A value; An Analysis", 0),
        ],
    )
    def test_other_forms_of_author_names(self, authors, text, found):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            blind_copy({"authors": authors, "sections": [{"heading": "M", "content": text}]})
        assert len(caught) == found, [str(w.message) for w in caught]

    def test_figures_carry_no_names(self, capsys, tmp_path):
        image = pytest.importorskip("PIL.Image")
        from PIL.PngImagePlugin import PngInfo

        note = PngInfo()
        note.add_text("Author", "Gildong Hong")
        exif = image.Exif()
        exif[315] = "Gildong Hong"
        picture = image.new("RGB", (60, 40), "red")
        picture.save(tmp_path / "gildong_1.png", pnginfo=note, dpi=(300, 300))
        picture.save(tmp_path / "gildong_2.jpg", exif=exif, comment="Gildong Hong")
        picture.save(tmp_path / "gildong_3.pdf", author="Gildong Hong")
        picture.save(tmp_path / "gildong_3.png", pnginfo=note)
        figures = sorted(str(p) for p in tmp_path.glob("gildong_*") if p.name != "gildong_3.png")
        text = "Figs. 1-3."
        paper = {
            "title": "T",
            "authors": "Gildong Hong",
            "sections": [{"heading": "M", "content": text}],
        }
        with pytest.warns(UserWarning, match="metadata of gildong_3.pdf"):
            code, out, _ = run(
                capsys, "export", "-p", write(tmp_path / "p.json", paper), "-j", "cvpr", "--json",
                "-o", tmp_path / "out", "--blind", "--format", "docx", "pdf", "latex", "-f", *figures,
            )  # fmt: skip
        files = json.loads(out)
        assert code == 0 and "gildong" not in Path(files["review_tex"]).read_text("utf-8")
        review = [p for p in (tmp_path / "out" / "review").rglob("*") if p.is_file()]
        assert not [p for p in review if "gildong" in p.name.lower()]
        images = [p for p in review if p.suffix in (".png", ".jpg")]
        assert len(images) == 5 and not [p for p in images if b"Gildong" in p.read_bytes()]
        with zipfile.ZipFile(files["review_docx"]) as docx:
            media = [name for name in docx.namelist() if "media/" in name]
            assert len(media) == 3
            for name in docx.namelist():
                assert b"gildong" not in docx.read(name).lower()

    def test_lost_ai_disclosure_is_reported(self):
        paper = {"title": "T", "acknowledgments": "Generative AI (a chatbot) was used for editing."}
        with pytest.warns(UserWarning, match="generative-AI disclosure"):
            blind_copy(paper)

    def test_export_writes_both_files(self, capsys, tmp_path):
        docx = pytest.importorskip("docx")
        pdfplumber = pytest.importorskip("pdfplumber")
        paper = write(tmp_path / "p.json", IDENTIFIED)
        argv = ("export", "-p", paper, "-j", "cvpr", "-o", tmp_path / "out")
        assert "add --blind" in run(capsys, *argv)[2]
        code, out, err = run(capsys, *argv, "--json", "--blind", "--format", "docx", "pdf", "latex")
        files = json.loads(out)
        assert code == 0 and "add --blind" not in err
        named, blind = (docx.Document(files[k]) for k in ("docx", "review_docx"))
        assert "Jane Q. Doe" in named.core_properties.author
        properties = (blind.core_properties.author, blind.core_properties.last_modified_by)
        with pdfplumber.open(files["review_pdf"]) as pdf:
            pdf_text = "\n".join(p.extract_text() for p in pdf.pages) + str(pdf.metadata)
        body = "\n".join(p.text for p in blind.paragraphs) + str(properties)
        latex = Path(files["review_tex"]).read_text(encoding="utf-8")
        for text in (body, pdf_text, latex):
            assert "Anonymous Author" in text
            assert not [s for s in ("Doe", "KAIST", "Bob", "Grant 42") if s in text]

    def test_finalize_for_a_conference(self, capsys, tmp_path, monkeypatch):
        figures = [str(p) for p in sorted((DEMO / "figures").iterdir())]
        paper = passing_paper("cvpr") | {"authors": AUTHORS, "figures": figures}
        paper["sections"][0]["content"] += " This extends our previous work."
        monkeypatch.setattr("utils.quality_checker.critical_failures", lambda quality: [])
        checklist = {
            "items": [], "checks_passed": True, "ready": False, "reference_verification": "not_run",
        }  # fmt: skip
        monkeypatch.setattr(
            "utils.submission_utils.submission_checklist", lambda *a, **k: checklist
        )
        out = tmp_path / "out"
        code, _, err = run(
            capsys, "finalize", "-p", write(tmp_path / "p.json", paper), "-j", "cvpr",
            "-o", out, "--blind",
        )  # fmt: skip
        assert code == 0 and "our previous work" in err
        assert not (out / "cover_letter.txt").exists()
        assert list((out / "review").glob("*.docx"))
        report = (out / "submission_report.md").read_text(encoding="utf-8")
        assert "](review/" in report and "our previous work" in report


def test_library_warnings_read_like_cli_warnings():
    result = subprocess.run(
        [sys.executable, ROOT / "cli.py", "sources", "-t", "콘크리트 압축강도 예측"],
        capture_output=True, encoding="utf-8",
    )  # fmt: skip
    assert result.stderr.splitlines() == [
        "Warning: The data-source catalogue uses English keywords; translate the topic to English."
    ]
    before = warnings.formatwarning
    cli.main(["journals", "--json"])
    assert warnings.formatwarning is before


class TestCoverLetter:
    def test_signature_and_novelty_come_from_the_manuscript(self):
        paper = demo_paper() | {
            "authors": [AUTHORS[0] | {"affiliations": [1]}, AUTHORS[1]],
            "affiliations": ["Example University"],
            "cover_letter_novelty": "First study of X.",
        }
        letter = generate_cover_letter(paper, "jweia")
        assert "\n\nFirst study of X.\n\n" in letter
        block = "Corresponding author:\nJane Q. Doe\nExample University\nE-mail: jane@example.edu"
        assert block in letter
        letter = generate_cover_letter(paper, "jweia", novelty="N", corresponding_author="C")
        assert "First study" not in letter and "jane@" not in letter

    def test_single_and_bilingual_authors(self):
        paper = demo_paper() | {"authors": [AUTHORS[0]]}
        assert "author:\nJane Q. Doe\n" in generate_cover_letter(paper, "jweia")
        korean = {
            "title": "제목", "abstract": "초록", "language": "ko", "title_en": "Title",
            "abstract_en": "Abstract.", "authors_en": "Gildong Hong and Chulsoo Kim",
            "authors": [{"name": "홍길동"}, {"name": "김철수", "corresponding": True}],
        }  # fmt: skip
        assert "Corresponding author:\nChulsoo Kim" in generate_cover_letter(korean, "ksce_kr")

    def test_conference_wording(self):
        letter = generate_cover_letter(demo_paper(), "miccai")
        assert letter.startswith("Dear Program Chairs,")
        assert "conference" in letter and "journal" not in letter
        named = generate_cover_letter(demo_paper(), "miccai", editor_name="Dr. Lee")
        assert named.startswith("Dear Dr. Lee,")


class TestWebUI:
    @pytest.fixture
    def at(self):
        pytest.importorskip("streamlit")
        from streamlit.testing.v1 import AppTest

        return AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()

    @staticmethod
    def downloads(at):
        evidence = (
            "Download HTML report",
            "Download evidence report",
            "Download evidence ZIP",
            "Download reviewed manuscript",
            "Download manuscript with claim IDs",
        )
        protos = [e.proto for e in at.get("download_button")]
        return [p for p in protos if p.label not in evidence]

    def start_revision(self, at, comments):
        at.text_area(key="shared_text").set_value(json.dumps(demo_paper()))
        at.text_area(key="rev_comments").set_value(json.dumps(comments)).run()
        at.button(key="rev_create").click().run()

    def test_new_record_keeps_answers_with_their_comments(self, at):
        first, other = ({"reviewer": r, "comment": f"by {r}"} for r in ("R1", "R9"))
        self.start_revision(at, [first])
        at.text_area(key="rev_resp_1").set_value("ANSWER A").run()
        self.start_revision(at, [other, first])
        assert at.text_area(key="rev_resp_1").value == ""
        assert at.text_area(key="rev_resp_2").value == "ANSWER A"
        self.start_revision(at, [other])
        assert at.text_area(key="rev_resp_1").value == ""

    def test_downloads_do_not_rerun_and_the_record_reopens(self, at):
        self.start_revision(at, [{"reviewer": "R1", "comment": "c"}])
        at.text_area(key="rev_resp_1").set_value("saved answer").run()
        at.button(key="rev_letter").click().run()
        assert len(self.downloads(at)) == 2
        assert all(d.ignore_rerun for d in self.downloads(at))
        record = at.session_state["revision"]

        at.text_area(key="rev_resp_1").set_value("typed over").run()
        upload = ("revision_record.json", json.dumps(record).encode(), "application/json")
        at.file_uploader(key="rev_record_file").set_value(upload).run()
        assert at.text_area(key="rev_resp_1").value == "typed over"
        at.button(key="rev_open").click().run()
        assert at.text_area(key="rev_resp_1").value == "saved answer"
        bad = ("x.json", b'{"comments": [{"id": 1}]}', "application/json")
        at.file_uploader(key="rev_record_file").set_value(bad).run()
        at.button(key="rev_open").click().run()
        assert not at.exception and any("not a revision record" in e.value for e in at.error)
        assert at.text_area(key="rev_resp_1").value == "saved answer"

    def test_export_uses_the_checked_figures_and_shows_warnings(self, at, monkeypatch):
        import utils.word_generator as word

        used = []
        original = word.generate_word

        def spy(paper, journal, figures=None, **kwargs):
            used.append(figures)
            return original(paper, journal, figures, **kwargs)

        monkeypatch.setattr(word, "generate_word", spy)
        figures = [str(p) for p in sorted((DEMO / "figures").iterdir())]
        paper = demo_paper() | {"figures": [*figures, "gone.png"], "highlights": ["[FILL]"]}
        at.text_area(key="shared_text").set_value(json.dumps(paper)).run()
        at.button(key="export_run").click().run()
        shown = "\n".join(w.value for w in at.warning)
        assert used == [figures] and not at.exception
        for text in ("placeholders", "gone.png", "dpi is below"):
            assert text in shown
        assert self.downloads(at)[0].ignore_rerun
