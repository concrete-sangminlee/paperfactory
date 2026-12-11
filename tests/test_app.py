"""Smoke tests for the Streamlit web UI (app.py) using Streamlit's AppTest harness."""

import io
import json
import os
import zipfile

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP = os.path.join(ROOT, "app.py")
with open(os.path.join(ROOT, "examples", "sample_paper.json"), encoding="utf-8") as _f:
    SAMPLE_JSON = _f.read()


@pytest.fixture
def at():
    app = AppTest.from_file(APP, default_timeout=60)
    app.run()
    assert not app.exception, app.exception
    return app


def _by_key(elements, key):
    return next(e for e in elements if e.key == key)


def _markdown(app):
    return "\n".join(m.value for m in app.markdown)


def test_initial_render(at):
    assert at.title[0].value.startswith("📝 PaperFactory")
    assert len(at.tabs) >= 7
    # every journal selectbox lists all 20 bundled guidelines
    assert len(_by_key(at.selectbox, "qc_journal").options) == 20


def test_quality_check_runs(at):
    _by_key(at.text_area, "qc_text").input(SAMPLE_JSON)
    _by_key(at.button, "qc_run").click()
    at.run()
    assert not at.exception, at.exception
    assert any(m.label == "Quality Score" for m in at.metric)
    assert any("[PaperFactory rule](" in c.value for c in at.caption)


def test_quality_check_invalid_json(at):
    _by_key(at.text_area, "qc_text").input("{broken")
    _by_key(at.button, "qc_run").click()
    at.run()
    assert not at.exception
    assert any("Invalid JSON" in e.value for e in at.error)


def test_quality_check_without_input_warns(at):
    _by_key(at.button, "qc_run").click()
    at.run()
    assert not at.exception
    assert any("Provide paper_content" in w.value for w in at.warning)


def test_ai_review_runs(at):
    _by_key(at.text_area, "review_text").input(SAMPLE_JSON)
    _by_key(at.button, "review_run").click()
    at.run()
    assert not at.exception, at.exception
    assert any(m.label == "Decision" for m in at.metric)


def test_submission_checklist_runs(at):
    _by_key(at.text_area, "sub_text").input(SAMPLE_JSON)
    _by_key(at.button, "sub_run").click()
    at.run()
    assert not at.exception, at.exception
    assert any(m.label == "Ready to Submit" and "NO" in m.value for m in at.metric)
    assert any("Reference verification: not run" in c.value for c in at.caption)
    assert any("audit record" in c.value for c in at.caption)


def test_cover_letter_runs(at):
    _by_key(at.text_area, "cl_text").input(SAMPLE_JSON)
    _by_key(at.button, "cl_run").click()
    at.run()
    assert not at.exception, at.exception
    letter = _by_key(at.text_area, "cl_out").value
    assert json.loads(SAMPLE_JSON)["title"] in letter


def test_export_word(at):
    _by_key(at.text_area, "export_text").input(SAMPLE_JSON)
    _by_key(at.button, "export_run").click()
    at.run()
    assert not at.exception, at.exception
    assert any("Generated" in s.value for s in at.success)


def test_topic_suggests_sources(at):
    at.text_area[0].input("wind pressure prediction on low-rise buildings")
    at.run()
    assert not at.exception
    assert "TPU" in _markdown(at)


# ── Hardening regressions (cli-07, cli-09, cli-11, cli-12, sec-04, sec-06, sec-07) ──

PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00"
    b"\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\x9cc\xf8\x0f\x00\x00\x01\x01\x00\x05\x18\xd8N\x00"
    b"\x00\x00\x00IEND\xaeB`\x82"
)


def _click(app, key):
    _by_key(app.button, key).click()
    app.run()
    assert not app.exception, app.exception


def test_nile_evidence_example(at):
    _by_key(at.checkbox, "evidence_example").check().run()
    assert not at.exception
    assert {m.label: m.value for m in at.metric} == {
        "Matched": "3",
        "Review source": "0",
        "Needs attention": "0",
        "Supported by reviewer": "1",
    }
    assert sum("OpenAI Codex (AI source review)" in t.value for t in at.text) == 2
    assert any(c.value == "results.json#/closer_years" for c in at.code)
    assert any("DESCRLONG" in t.value for t in at.text)
    assert any("apparent changepoint" in t.value for t in at.text)
    assert len(at.get("link_button")) == 2
    assert any(b.label == "Download HTML report" for b in at.get("download_button"))
    assert any(b.label == "Download evidence report" for b in at.get("download_button"))
    assert any(b.label == "Download evidence ZIP" for b in at.get("download_button"))
    _by_key(at.checkbox, "nile_reviews").uncheck().run()
    assert not at.exception
    assert any(m.label == "Review source" and m.value == "1" for m in at.metric)
    assert not any("OpenAI Codex (AI source review)" in t.value for t in at.text)


def test_recheck_uploaded_zip_uses_recomputed_claims(at, tmp_path):
    from pathlib import Path

    from utils.evidence_bundle import save_evidence_zip

    results = Path(ROOT) / "examples/measured_nile/results"
    paper = json.loads((results / "reviewed_paper.json").read_bytes())
    bundle = tmp_path / "review.zip"
    save_evidence_zip(bundle, paper, results)
    key = "verify_evidence_zip"
    _by_key(at.file_uploader, key).set_value(
        ("review.zip", bundle.read_bytes(), "application/zip")
    ).run()
    assert not at.exception
    assert any("reports match" in msg.value for msg in at.success)
    assert any(m.label == "Matched" and m.value == "3" for m in at.metric)

    altered = io.BytesIO()
    with zipfile.ZipFile(bundle) as src, zipfile.ZipFile(altered, "w") as dst:
        for name in src.namelist():
            data = src.read(name)
            if name == "evidence.json":
                saved = json.loads(data)
                saved["claims"][0]["evidence"][0]["value"] = 99
                data = json.dumps(saved)
            dst.writestr(name, data)
    _by_key(at.file_uploader, key).set_value(
        ("review.zip", altered.getvalue(), "application/zip")
    ).run()
    assert any("evidence.json" in msg.value for msg in at.warning)
    assert any("JSON differences (1 of 1)" in item.value for item in at.caption)
    rows = next(item.value for item in at.dataframe if "Recomputed" in item.value.columns)
    assert rows.to_dict("records") == [
        {
            "Location": "Claim 1 · Evidence 1 · /claims/0/evidence/0/value",
            "Saved": "99",
            "Recomputed": json.dumps(paper["claims"][0]["evidence"][0]["value"]),
        }
    ]
    assert any(m.label == "Matched" and m.value == "3" for m in at.metric)
    _by_key(at.file_uploader, key).set_value(("review.zip", b"invalid", "application/zip")).run()
    assert any("Could not read evidence ZIP" in msg.value for msg in at.error)
    _by_key(at.file_uploader, key).set_value(None).run()
    assert _by_key(at.checkbox, "evidence_example")
    assert not at.exception


def test_compare_uploaded_revisions_replaces_and_clears_earlier_zip(at, tmp_path):
    from pathlib import Path

    from utils.evidence_bundle import save_evidence_zip

    results = Path(ROOT) / "examples/measured_nile/results"
    for filename, key in (
        ("reviewed_paper.json", "verify_evidence_zip"),
        ("paper_content.json", "earlier_evidence_zip"),
    ):
        archive = tmp_path / (filename + ".zip")
        save_evidence_zip(archive, json.loads((results / filename).read_bytes()), results)
        _by_key(at.file_uploader, key).set_value(
            (archive.name, archive.read_bytes(), "application/zip")
        ).run()
    rows = next(item.value for item in at.dataframe if "After" in item.value.columns)
    assert len(rows) == 8
    summary = next(item.value for item in at.dataframe if "Change" in item.value.columns)
    assert summary[["Change", "Earlier claim", "Revised claim"]].values.tolist() == [
        ["Edited", "3", "3"]
    ]
    aligned = next(item.value for item in at.dataframe if "Field" in item.value.columns)
    assert len(aligned) == 7 and "/evidence/2/status" in aligned["Field"].tolist()
    assert any(b.label == "Download comparison JSON" for b in at.get("download_button"))
    assert {
        "Location": "Claim 3 · Evidence 3 · /claims/2/evidence/2/status",
        "Before": '"source_review"',
        "After": '"source_supported"',
    } in rows.to_dict("records")
    same = (tmp_path / "reviewed_paper.json.zip").read_bytes()
    _by_key(at.file_uploader, key).set_value(("same.zip", same, "application/zip")).run()
    assert any("identical recomputed" in item.value for item in at.info)
    assert not any("After" in item.value.columns for item in at.dataframe)
    assert not any("Change" in item.value.columns for item in at.dataframe)
    _by_key(at.file_uploader, key).set_value(("bad.zip", b"invalid", "application/zip")).run()
    assert any("Earlier ZIP" in item.value for item in at.error)
    assert not any(b.label == "Download comparison JSON" for b in at.get("download_button"))
    assert not any("identical recomputed" in item.value for item in at.info)
    _by_key(at.file_uploader, key).set_value(None).run()
    assert not at.error and not at.exception
    assert any(m.label == "Matched" and m.value == "3" for m in at.metric)


def test_web_assigns_claim_ids_once_and_preserves_them_on_rerun(at):
    paper = {
        "abstract": "A. B.",
        "claims": [
            {"text": "A.", "passage": "/abstract", "claim_id": "first"},
            {"text": "B.", "passage": "/abstract"},
        ],
    }
    _by_key(at.text_area, "qc_text").input(json.dumps(paper)).run()
    next(b for b in at.button if b.label == "Assign missing claim IDs").click().run()
    ids = [c["claim_id"] for c in at.session_state["_review_draft"]["claims"]]
    assert ids[0] == "first" and ids[1] and ids[1] != ids[0]
    at.run()
    assert [c["claim_id"] for c in at.session_state["_review_draft"]["claims"]] == ids
    assert any(b.label == "Download manuscript with claim IDs" for b in at.get("download_button"))
    assert not any(b.label == "Assign missing claim IDs" for b in at.button)
    assert not at.exception


def test_source_review_can_be_saved_and_reopened_in_web(at):
    _by_key(at.checkbox, "evidence_example").check().run()
    _by_key(at.checkbox, "nile_reviews").uncheck().run()
    _by_key(at.checkbox, "edit_source_review").check().run()
    next(x for x in at.text_input if x.label == "Reviewer name").input("Test reader")
    next(x for x in at.selectbox if x.label == "Assessment").set_value("supports")
    next(x for x in at.text_area if x.label == "Reason for this assessment").input(
        "Read the source passage."
    )
    next(x for x in at.button if x.label == "Save assessment").click().run()
    assert not at.exception
    assert any("Test reader" in t.value and "Read the source passage." in t.value for t in at.text)
    assert any(b.label == "Download reviewed manuscript" for b in at.get("download_button"))
    saved = json.loads(json.dumps(at.session_state["_review_draft"]))
    record = saved["claims"][2]["evidence"][2]["source_review"]
    assert record["decision"] == "supports" and record["reviewed_on"]
    saved["claims"][2]["evidence"][2]["quote"] += " Revised."
    _by_key(at.checkbox, "evidence_example").uncheck().run()
    _by_key(at.text_area, "qc_text").input(json.dumps(saved)).run()
    assert not at.exception
    assert any("Previous assessment (recheck the source)" in t.value for t in at.text)


def test_evidence_uses_current_upload_for_each_relative_path(at):
    def zip_button():
        return next(b for b in at.get("download_button") if b.label == "Download evidence ZIP")

    paths = ["first/scores.json", "second/scores.json"]
    links = [{"artifact": path, "pointer": "/score", "value": i} for i, path in enumerate(paths)]
    paper = {
        "abstract": "Observed.",
        "claims": [{"text": "Observed.", "passage": "/abstract", "evidence": links}],
    }
    _by_key(at.sidebar.text_area, "shared_text").input(json.dumps(paper)).run()
    assert any("Upload first/scores.json" in t.value for t in at.text)
    assert zip_button().disabled
    for i, path in enumerate(paths):
        _by_key(at.file_uploader, f"claim_artifact_{path}").set_value(
            ("scores.json", json.dumps({"score": i}).encode("utf-16"), "application/json")
        )
    at.run()
    assert not at.exception
    assert any(m.label == "Matched" and m.value == "1" for m in at.metric)
    assert not zip_button().disabled

    upload_key = "claim_artifact_second/scores.json"
    _by_key(at.file_uploader, upload_key).set_value(
        ("scores.json", b'{"score":2}', "application/json")
    ).run()
    assert any(m.label == "Needs attention" and m.value == "1" for m in at.metric)
    assert any("found 2" in t.value for t in at.text)
    assert not zip_button().disabled
    _by_key(at.file_uploader, upload_key).set_value(
        ("scores.json", b"invalid", "application/json")
    ).run()
    assert any("Invalid JSON in second/scores.json" in t.value for t in at.text)
    _by_key(at.file_uploader, upload_key).set_value(None).run()
    assert any("Upload second/scores.json" in t.value for t in at.text)
    assert zip_button().disabled
    assert not at.exception


def test_evidence_handles_empty_and_malformed_claims(at):
    field = _by_key(at.text_area, "qc_text")
    field.input('{"claims": []}').run()
    assert any("no registered claims" in m.value for m in at.info)
    _by_key(at.text_area, "qc_text").input('{"claims": true}').run()
    assert any("claims must be a list" in m.value for m in at.error)
    _by_key(at.text_area, "qc_text").input('{"claims": [{"passage": 5}]}').run()
    assert not at.exception
    assert any(m.label == "Needs attention" and m.value == "1" for m in at.metric)


def test_new_tabs_and_controls(at):
    labels = [t.label for t in at.tabs]
    for label in ("References", "Analytics", "Revision", "Export"):
        assert label in labels
    keys = {b.key for b in at.button}
    assert {"refs_validate", "refs_cite", "refs_verify_online", "refs_verify_cache"} <= keys
    assert {"an_run", "rev_create"} <= keys
    assert any("LaTeX" in o for o in _by_key(at.radio, "export_fmt").options)
    assert _by_key(at.file_uploader, "fig_upload").accept_multiple_files


@pytest.mark.parametrize("encoding", ["utf-8-sig", "cp949", "utf-16"])
def test_upload_bom_cp949_utf16(at, encoding):
    paper = json.loads(SAMPLE_JSON)
    paper["title"] = "풍압 예측 " + paper["title"]
    data = json.dumps(paper, ensure_ascii=False).encode(encoding)
    _by_key(at.file_uploader, "qc_file").set_value(("paper.json", data, "application/json"))
    at.run()
    _click(at, "qc_run")
    assert not at.error, [e.value for e in at.error]
    assert any(m.label == "Quality Score" for m in at.metric)


def test_pasted_bom_text_is_accepted(at):
    _by_key(at.text_area, "qc_text").input("﻿" + SAMPLE_JSON)
    _click(at, "qc_run")
    assert not at.error and any(m.label == "Quality Score" for m in at.metric)


def test_docx_upload_is_a_clean_error(at):
    _by_key(at.file_uploader, "qc_file").set_value(
        ("paper.json", b"PK\x03\x04garbage", "application/json")
    )
    at.run()
    assert not at.exception
    assert any("not JSON" in e.value for e in at.error)


def test_shared_sidebar_paper_is_used(at):
    _by_key(at.sidebar.text_area, "shared_text").input(SAMPLE_JSON)
    at.run()
    _click(at, "qc_run")
    assert any(m.label == "Quality Score" for m in at.metric)
    assert not any("Provide paper_content" in w.value for w in at.warning)


def test_uploaded_figures_reach_checks_and_export(at, monkeypatch):
    figures = [(f"fig_{i}.png", PNG, "image/png") for i in range(2)]
    _by_key(at.file_uploader, "fig_upload").set_value(figures)
    at.run()
    _by_key(at.text_area, "qc_text").input(SAMPLE_JSON)
    _click(at, "qc_run")
    assert "Figures: 2 (min: 6)" in _markdown(at)

    import utils.word_generator as wg

    seen = {}
    real = wg.generate_word

    def spy(paper, journal, figures=None, output_dir=None):
        seen["figures"] = figures
        return real(paper, journal, figures, output_dir=output_dir)

    monkeypatch.setattr(wg, "generate_word", spy)
    _by_key(at.text_area, "export_text").input(SAMPLE_JSON)
    _click(at, "export_run")
    assert [os.path.basename(p) for p in seen["figures"]] == ["fig_0.png", "fig_1.png"]
    assert any("Generated" in s.value for s in at.success)


def test_replaced_figure_is_embedded_in_word(at, monkeypatch):
    from PIL import Image

    from utils import word_generator

    def png(color):
        image = io.BytesIO()
        Image.new("RGB", (8, 8), color).save(image, format="PNG", compress_level=0)
        return image.getvalue()

    original, replacement = png("red"), png("blue")
    assert len(original) == len(replacement) and original != replacement
    uploader = _by_key(at.file_uploader, "fig_upload")
    uploader.set_value([("plot.png", original, "image/png")])
    at.run()
    _by_key(at.file_uploader, "fig_upload").set_value([("plot.png", replacement, "image/png")])
    _by_key(at.text_area, "export_text").input(SAMPLE_JSON)
    generate = word_generator.generate_word
    embedded = []

    def inspect_export(*args, **kwargs):
        path = generate(*args, **kwargs)
        with zipfile.ZipFile(path) as doc:
            embedded.extend(doc.read(n) for n in doc.namelist() if n.startswith("word/media/"))
        return path

    monkeypatch.setattr(word_generator, "generate_word", inspect_export)
    _click(at, "export_run")
    assert replacement in embedded and original not in embedded


def test_latex_export(at):
    _by_key(at.text_area, "export_text").input(SAMPLE_JSON)
    _by_key(at.radio, "export_fmt").set_value("LaTeX (.zip: .tex + .bib + figures)")
    _click(at, "export_run")
    assert any(s.value.startswith("Generated") and ".zip" in s.value for s in at.success)


def test_references_validate_and_citations(at):
    _by_key(at.text_area, "refs_text").input(SAMPLE_JSON)
    _click(at, "refs_validate")
    assert any(m.label == "References" for m in at.metric)
    _click(at, "refs_cite")
    assert any(m.label == "Citation check" for m in at.metric)


def test_reference_verification_online_and_cached(at, monkeypatch):
    import utils.reference_verifier as rv

    calls = []

    def fake_fetch(url):
        calls.append(url)
        return 404, None

    monkeypatch.setattr(rv, "_default_fetch", fake_fetch)
    _by_key(at.text_area, "refs_text").input(SAMPLE_JSON)
    _click(at, "refs_verify_cache")
    assert not calls and any("Offline mode" in c.value for c in at.caption)
    _click(at, "refs_verify_online")
    assert calls  # only the explicit online button goes to the network
    assert any(m.label == "Verified" for m in at.metric)


def test_analytics_uses_journal_abstract_limit(at):
    _by_key(at.text_area, "an_text").input(SAMPLE_JSON)
    _by_key(at.selectbox, "an_journal").set_value("aci_sj")
    _click(at, "an_run")
    metrics = {m.label: m.value for m in at.metric}
    assert "Total words" in metrics and metrics["Abstract words"].endswith("/150")


def test_revision_workflow(at):
    comments = [
        {"reviewer": "Reviewer 1", "comment": "Add refs.", "type": "major"},
        {"reviewer": "Reviewer 2", "comment": "Fix typo.", "type": "minor"},
    ]
    _by_key(at.text_area, "rev_text").input(SAMPLE_JSON)
    _by_key(at.text_area, "rev_comments").input(json.dumps(comments))
    _click(at, "rev_create")
    _by_key(at.text_area, "rev_resp_1").input("We added five references.")
    at.run()
    _click(at, "rev_letter")
    letter = _by_key(at.text_area, "rev_out").value
    assert "We added five references." in letter and "PENDING" in letter
    assert any("not answered" in w.value for w in at.warning)


def test_corrupt_run_does_not_blank_the_ui(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPERFACTORY_RUNS_DIR", str(tmp_path))
    bad = tmp_path / "run_bad"
    bad.mkdir()
    (bad / "pipeline_state.json").write_text(
        json.dumps({"topic": "t", "journal_key": "jweia", "steps_completed": None}),
        encoding="utf-8",
    )
    (tmp_path / "run_worse").mkdir()
    (tmp_path / "run_worse" / "pipeline_state.json").write_text(
        json.dumps({"topic": "t", "journal_key": "jweia", "steps_completed": 5}), encoding="utf-8"
    )
    app = AppTest.from_file(APP, default_timeout=60)
    app.run()
    assert not app.exception, app.exception
    assert any("Skipped unreadable run" in w.value for w in app.warning)
    assert "qc_run" in {b.key for b in app.button}


def test_broken_custom_guideline_does_not_blank_the_ui(tmp_path, monkeypatch):
    (tmp_path / "broken.json").write_text('{"journal_name": ', encoding="utf-8")
    monkeypatch.setenv("PAPERFACTORY_GUIDELINES_DIR", str(tmp_path))
    app = AppTest.from_file(APP, default_timeout=60)
    app.run()
    assert not app.exception, app.exception
    assert any("broken" in w.value for w in app.warning)
    assert len(_by_key(app.selectbox, "qc_journal").options) == 20


def test_streamlit_config_limits_uploads_and_telemetry():
    # Parsed by hand: tomllib only exists on Python 3.11+.
    with open(os.path.join(ROOT, ".streamlit", "config.toml"), encoding="utf-8") as f:
        settings = {}
        section = ""
        for line in f:
            line = line.split("#", 1)[0].strip()
            if line.startswith("["):
                section = line.strip("[]")
            elif "=" in line:
                name, value = (part.strip() for part in line.split("=", 1))
                settings[f"{section}.{name}"] = value
    assert 1 <= int(settings["server.maxUploadSize"]) <= 50
    assert settings["browser.gatherUsageStats"] == "false"
