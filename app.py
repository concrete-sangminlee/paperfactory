"""PaperFactory Web UI — Streamlit-based interface.

Run with: streamlit run app.py
"""

import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import warnings
import zipfile
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import streamlit as st
except ImportError:
    print("Streamlit not installed. Run: pip install streamlit")
    print("Then: streamlit run app.py")
    sys.exit(1)

from cli import _export_blockers  # noqa: E402
from pipeline.orchestrator import STEP_DESCRIPTIONS, WORK_STEPS, list_runs  # noqa: E402
from utils.ai_reviewer import review_paper  # noqa: E402
from utils.claim_evidence import (  # noqa: E402
    SOURCE_DECISIONS,
    SOURCE_STATUSES,
    claim_artifact_names,
    claim_passage,
    read_claim_artifact,
    record_source_review,
    review_uploaded_claims,
    source_review_note,
)
from utils.claim_ids import assign_claim_ids, read_claim_ids  # noqa: E402
from utils.claim_revisions import claim_change_row, claim_field_rows  # noqa: E402
from utils.data_sources import general_repositories, list_sources, suggest_sources  # noqa: E402
from utils.evidence_bundle import (  # noqa: E402
    build_evidence_zip,
    compare_verified_bundles,
    verify_evidence_zip,
)
from utils.evidence_diff import difference_row  # noqa: E402
from utils.evidence_html import (  # noqa: E402
    STATUS_LABELS,
    claim_status_labels,
    render_evidence_html,
)
from utils.guidelines import list_journals, load_guideline  # noqa: E402
from utils.paper_io import (  # noqa: E402
    PaperFileError,
    load_paper_json,
    parse_json_bytes,
    parse_paper_json,
)
from utils.quality_checker import abstract_for_limit, check_paper, resolve_figures  # noqa: E402
from utils.revision_tracker import _refresh_summary  # noqa: E402
from utils.rule_sources import source_note  # noqa: E402
from utils.submission_utils import generate_cover_letter, submission_checklist  # noqa: E402

st.set_page_config(page_title="PaperFactory", page_icon="📝", layout="wide")

_SKIPPED_JOURNALS = []
JOURNALS = list_journals(skipped=_SKIPPED_JOURNALS)
JOURNAL_KEYS = [j["key"] for j in JOURNALS]
JOURNAL_LABELS = {j["key"]: f"{j['key']} — {j['name']}" for j in JOURNALS}
FIGURE_TYPES = ["png", "jpg", "jpeg", "tif", "tiff", "eps", "pdf", "svg"]
DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def journal_select(label: str, key: str) -> str:
    """Selectbox over every available journal guideline."""
    default = JOURNAL_KEYS.index("jweia") if "jweia" in JOURNAL_KEYS else 0
    return st.selectbox(label, JOURNAL_KEYS, index=default, key=key, format_func=JOURNAL_LABELS.get)


def _parse_paper(raw, source: str, container=st):
    """Parse paper JSON (bytes in UTF-8/BOM/UTF-16/CP949, or text); show errors, never raise."""
    try:
        paper, encoding = parse_paper_json(raw, source)
    except PaperFileError as e:
        container.error(str(e))
        return None
    if encoding not in ("utf-8", "text"):
        container.info(f"{source} was decoded as {encoding.upper()}; saving it as UTF-8 is safer.")
    return paper


def paper_input(key: str, height: int = 250):
    """Paper JSON from this tab's upload / text area, else the shared sidebar paper.

    Returns a dict or None.
    """
    uploaded = st.file_uploader("Upload paper_content JSON", type=["json"], key=f"{key}_file")
    text = st.text_area(
        "…or paste paper_content JSON",
        height=height,
        key=f"{key}_text",
        placeholder='{"title": "...", "abstract": "...", "sections": [...]}',
    )
    if uploaded is not None:
        return _parse_paper(uploaded.getvalue(), uploaded.name)
    if text and text.strip():
        return _parse_paper(text, "pasted JSON")
    if SHARED_PAPER is not None:
        st.caption("Using the paper loaded in the sidebar.")
        return SHARED_PAPER
    return None


def _figure_dir() -> str:
    """Per-session folder for uploaded figures (removed with the session)."""
    holder = st.session_state.get("_figure_tmp")
    if holder is None:
        holder = tempfile.TemporaryDirectory(prefix="paperfactory-figs-")
        st.session_state["_figure_tmp"] = holder
    return holder.name


def figure_inputs() -> list:
    """Figures from the sidebar: uploaded files plus paths on this server."""
    uploads = st.file_uploader(
        "Upload figures", type=FIGURE_TYPES, accept_multiple_files=True, key="fig_upload"
    )
    paths_text = st.text_area(
        "…or figure paths on this server (one per line)",
        key="fig_paths",
        height=80,
        placeholder="outputs/figures/fig_1_model_comparison.png",
    )
    figures = []
    for item in uploads or []:
        name = os.path.basename(item.name) or "figure.png"
        path = Path(_figure_dir(), name)
        data = item.getvalue()
        if not path.is_file() or path.read_bytes() != data:
            path.write_bytes(data)
        figures.append(str(path))
    missing = []
    for line in (paths_text or "").replace(",", "\n").splitlines():
        path = line.strip()
        if not path:
            continue
        (figures if os.path.isfile(path) else missing).append(path)
    if missing:
        st.warning(f"Figure file(s) not found: {', '.join(missing)}")
    return figures


def _show_archive_status(label, result):
    for warning in result.get("claim_id_warnings", []):
        st.warning(f"{label} ZIP: {warning}")
    stale = [name for name, matches in result["reports_match"].items() if not matches]
    if stale:
        st.warning(
            f"{label} ZIP: saved reports differ from the recomputed results: {', '.join(stale)}"
        )
    else:
        st.success(f"{label} ZIP: the saved JSON and HTML reports match the recomputed results.")


def _show_revision_comparison(after):
    earlier = st.file_uploader(
        "Compare with an earlier evidence ZIP",
        type=["zip"],
        key="earlier_evidence_zip",
        help="Keep the same claim ID to track rewritten text. Claims without a shared ID "
        "can be matched by exact wording.",
    )
    if earlier is None:
        return
    try:
        before = verify_evidence_zip(earlier, max_differences=0)
    except (OSError, ValueError) as error:
        st.error(f"Earlier ZIP: {error}")
        return
    _show_archive_status("Earlier", before)
    comparison = compare_verified_bundles(before, after)
    diff = comparison["report_diff"]
    if not diff["total"] and not comparison["claim_diff"]["total"]:
        st.info("The two revisions have identical recomputed claim reports.")
    else:
        _show_claim_changes(comparison)
    st.download_button(
        "Download comparison JSON",
        json.dumps(comparison, indent=2, ensure_ascii=False),
        file_name="evidence-comparison.json",
        mime="application/json",
        help="Includes full values for the listed fields and counts for all differences.",
    )


def _show_claim_changes(comparison):
    diff = comparison["report_diff"]
    claims = comparison["claim_diff"]
    st.caption(
        f"Claim changes ({len(claims['changes'])} of {claims['total']})"
        f" · {claims['counts']['unchanged']} unchanged"
    )
    if claims["changes"]:
        show_id = any("claim_id" in change for change in claims["changes"])
        st.dataframe(
            [claim_change_row(change, show_id=show_id) for change in claims["changes"]],
            column_config={"Claim text": st.column_config.TextColumn(width="large")},
            hide_index=True,
        )
        fields = [field for change in claims["changes"] for field in claim_field_rows(change)]
        field_total = sum(c.get("field_diff", {}).get("total", 0) for c in claims["changes"])
        if fields:
            st.caption(f"Changed fields in the listed claims ({len(fields)} of {field_total})")
            st.dataframe(fields, hide_index=True)
        for change in claims["changes"]:
            for field in change.get("field_diff", {}).get("changes", []):
                if field["path"] == "/text":
                    old, new = change["before_claim"], change["after_claim"]
                    with st.expander(f"Read revised wording · Claim {old} → {new}"):
                        st.caption(f"Earlier claim {old}")
                        st.text(field["before"])
                        st.caption(f"Revised claim {new}")
                        st.text(field["after"])
    with st.expander("Position-by-position report differences"):
        st.caption(
            f"Revision differences ({len(diff['changes'])} of {diff['total']}) · Before → After"
        )
        if diff["changes"]:
            st.dataframe(
                [difference_row(change, sides=("before", "after")) for change in diff["changes"]],
                hide_index=True,
            )


def show_claim_evidence(paper):
    st.subheader("Claim evidence")
    archive = st.file_uploader("Recheck an evidence ZIP", type=["zip"], key="verify_evidence_zip")
    if archive is not None:
        try:
            result = verify_evidence_zip(archive)
        except (ValueError, OSError) as error:
            st.error(f"Current ZIP: {error}")
            return
        _show_archive_status("Current", result)
        diff = result["json_diff"]
        if "error" in diff:
            st.text(diff["error"])
        elif diff["total"]:
            st.caption(f"JSON differences ({len(diff['changes'])} of {diff['total']})")
            st.dataframe([difference_row(change) for change in diff["changes"]], hide_index=True)
        _show_revision_comparison(result)
        _show_claim_results(result["report"])
        return
    example = st.checkbox("Use the Nile flow example", key="evidence_example")
    if example:
        directory = Path(__file__).resolve().parent / "examples" / "measured_nile" / "results"
        reviewed = st.checkbox("Include saved AI source reviews", value=True, key="nile_reviews")
        filename = "reviewed_paper.json" if reviewed else "paper_content.json"
        try:
            paper, _ = load_paper_json(directory / filename)
        except (OSError, PaperFileError) as error:
            st.error(f"Could not open the Nile flow example: {error}")
            return
        st.text(paper["title"])
    elif paper is None:
        st.caption("Provide a manuscript above or select the example to inspect its claims.")
        return
    document_key = hashlib.sha256(json.dumps(paper, sort_keys=True).encode()).hexdigest()
    if st.session_state.get("_review_document_key") != document_key:
        st.session_state["_review_document_key"] = document_key
        st.session_state["_review_draft"] = deepcopy(paper)
    paper = st.session_state["_review_draft"]
    if isinstance(paper.get("claims"), list) and paper["claims"]:
        paper = _claim_id_editor(paper, document_key)
    artifacts = {}
    for name in claim_artifact_names(paper):
        if example:
            try:
                artifacts[name] = read_claim_artifact(directory, name)
            except (OSError, ValueError, RuntimeError) as error:
                st.warning(f"Could not read example result {name}: {error}")
        else:
            upload = st.file_uploader(
                f"Result file for {name}", type=["json"], key=f"claim_artifact_{name}"
            )
            if upload is not None:
                artifacts[name] = upload.getvalue()
    report = review_uploaded_claims(paper, artifacts)

    _show_claim_results(report)
    _source_review_editor(paper, report, document_key)
    html_download, json_download, zip_download = st.columns(3)
    html_download.download_button(
        "Download HTML report",
        render_evidence_html(paper.get("title"), report).encode("utf-8"),
        file_name="evidence.html",
        mime="text/html",
    )
    json_download.download_button(
        "Download evidence report",
        json.dumps(report, indent=2, ensure_ascii=False),
        file_name="evidence.json",
        mime="application/json",
    )
    try:
        bundle = build_evidence_zip(paper, artifacts, report)
    except ValueError as error:
        bundle = None
        zip_download.caption(str(error))
    zip_download.download_button(
        "Download evidence ZIP",
        bundle or b"",
        file_name="evidence.zip",
        mime="application/zip",
        disabled=bundle is None,
    )


def _claim_id_editor(paper, document_key):
    with st.expander("Track rewritten claims"):
        st.caption(
            "Assign IDs before editing. Save the evidence ZIP and download the manuscript "
            "here, then make revisions in that copy."
        )
        ids, warnings = read_claim_ids(paper["claims"])
        for warning in warnings:
            st.warning(warning)
        if warnings:
            return paper
        if not all(ids) and st.button("Assign missing claim IDs", key=f"assign_ids_{document_key}"):
            try:
                paper = assign_claim_ids(paper)
            except ValueError as error:
                st.error(str(error))
                return paper
            st.session_state["_review_draft"] = paper
            st.rerun()
        if all(ids):
            st.download_button(
                "Download manuscript with claim IDs",
                json.dumps(paper, indent=2, ensure_ascii=False),
                file_name="tracked_paper.json",
                mime="application/json",
            )
    return paper


def _source_review_editor(paper, report, document_key):
    sources = {
        (claim["index"], i): link
        for claim in report["claims"]
        for i, link in enumerate(claim["evidence"], 1)
        if link["status"] in SOURCE_STATUSES
    }
    if not sources:
        return
    if any("source_review" in link for link in sources.values()):
        st.download_button(
            "Download reviewed manuscript",
            json.dumps(paper, ensure_ascii=False, indent=2),
            file_name="reviewed_paper.json",
            mime="application/json",
            help="Keep this copy with the manuscript's result files to resume the review.",
        )
    if not st.checkbox("Record a source review", key="edit_source_review"):
        return
    claim_no, evidence_no = st.selectbox(
        "Source to review",
        list(sources),
        format_func=lambda pair: (
            f"Claim {pair[0]} · Evidence {pair[1]} · {sources[pair]['locator']}"
        ),
        key=f"review_target_{document_key}",
    )
    link = sources[claim_no, evidence_no]
    claim = paper["claims"][claim_no - 1]
    try:
        passage = claim_passage(paper, claim)
    except (KeyError, IndexError, ValueError) as e:
        st.warning(f"Update the manuscript passage before recording an assessment: {e}")
        return
    st.text(claim["text"])
    if passage != claim["text"]:
        st.caption("Full manuscript passage")
        st.text(passage)
    st.link_button("Read selected source", link["url"])
    st.text(link["locator"])
    if link.get("quote"):
        st.text(link["quote"])
    prefix = f"source_review_{document_key}_{claim_no}_{evidence_no}"
    with st.form(prefix):
        reviewer = st.text_input("Reviewer name", key=f"{prefix}_name")
        decision = st.selectbox(
            "Assessment",
            list(SOURCE_DECISIONS),
            index=None,
            format_func=SOURCE_DECISIONS.get,
            key=f"{prefix}_decision",
        )
        note = st.text_area("Reason for this assessment", key=f"{prefix}_note")
        if st.form_submit_button("Save assessment"):
            try:
                record_source_review(paper, claim_no, evidence_no, decision, reviewer, note)
            except (KeyError, IndexError, ValueError) as e:
                st.error(str(e))
            else:
                st.rerun()


def _show_claim_results(report):
    if not report["claims"]:
        if report.get("issues"):
            st.error("\n".join(report["issues"]))
        else:
            st.info("This manuscript has no registered claims.")
        return
    labels = claim_status_labels(report)
    for col, (status, label) in zip(st.columns(len(labels)), labels.items(), strict=True):
        col.metric(label, sum(claim["status"] == status for claim in report["claims"]))
    for claim in report["claims"]:
        with st.expander(
            f"Claim {claim['index']} · {STATUS_LABELS[claim['status']]}",
            expanded=bool(claim["issues"]),
        ):
            st.text(claim["text"] or "Missing claim text")
            passage = claim["passage"]
            st.code(
                passage if isinstance(passage, str) and passage else "Missing manuscript passage",
                language=None,
            )
            for i, link in enumerate(claim["evidence"], 1):
                if link["status"] in SOURCE_STATUSES:
                    st.link_button(f"Open source {claim['index']}.{i}", link["url"])
                    st.text(link["locator"])
                    if link.get("quote"):
                        st.text(link["quote"])
                    if assessment := source_review_note(link):
                        st.text(assessment)
                elif "artifact" in link:
                    st.caption(f"Result {i} · {STATUS_LABELS[link['status']]}")
                    st.code(f"{link['artifact']}#{link.get('pointer', '')}", language=None)
                    for field, label in (
                        ("value", "Recorded value"),
                        ("observed_value", "Value in result file"),
                    ):
                        if field in link:
                            st.text(f"{label} · " + json.dumps(link[field], ensure_ascii=False))
            for issue in claim["issues"]:
                st.text(issue)


with st.sidebar:
    st.header("Shared inputs")
    st.caption("Used by every tab whose own paper input is empty.")
    _shared_upload = st.file_uploader("Paper JSON", type=["json"], key="shared_file")
    _shared_text = st.text_area("…or paste paper JSON", key="shared_text", height=120)
    if _shared_upload is not None:
        SHARED_PAPER = _parse_paper(_shared_upload.getvalue(), _shared_upload.name)
    elif _shared_text and _shared_text.strip():
        SHARED_PAPER = _parse_paper(_shared_text, "shared paper JSON")
    else:
        SHARED_PAPER = None
    st.subheader("Figures")
    FIGURES = figure_inputs()
    st.caption(
        f"{len(FIGURES)} figure file(s) will be used for checks and export."
        if FIGURES
        else "No figure files: checks count the paper's figure captions instead."
    )


st.title("📝 PaperFactory")
st.markdown("**AI Research Paper Agent for Civil Engineering**")
for _item in _SKIPPED_JOURNALS:
    st.warning(f"Journal '{_item['key']}' skipped: {_item['error']}")

tabs = st.tabs(
    [
        "Pipeline",
        "Quality Check",
        "AI Review",
        "References",
        "Analytics",
        "Data Sources",
        "Submission",
        "Export",
        "Revision",
        "Journals",
    ]
)

with tabs[0]:
    st.header("Paper Generation Pipeline")
    st.markdown(
        "Open Claude Code in this repository and give it a **topic** and **target journal**; "
        "it runs the five steps below with your approval after each one."
    )
    for i, step in enumerate(WORK_STEPS, 1):
        st.markdown(f"{i}. **{step.value.replace('_', ' ').title()}** — {STEP_DESCRIPTIONS[step]}")

    topic = st.text_area(
        "Research Topic",
        placeholder="e.g., ML-based wind pressure prediction on low-rise buildings",
        key="topic",
    )
    if topic.strip():
        sources = suggest_sources(topic)
        if sources:
            st.subheader("Recommended Data Sources")
            for s in sources[:3]:
                st.markdown(f"- **[{s['name']}]({s['url']})** — {s['description'][:100]}...")
        else:
            repos = ", ".join(f"[{r['name']}]({r['url']})" for r in general_repositories())
            st.info(f"No curated data source matches this topic. Search {repos} first.")

    st.subheader("Saved Runs")
    skipped_runs = []
    try:
        runs = list_runs(skipped=skipped_runs)
    except OSError as e:
        runs = []
        st.warning(f"Could not list pipeline runs: {e}")
    for item in skipped_runs:
        st.warning(f"Skipped unreadable run {item['path']}: {item['error']}")
    if runs:
        for r in runs:
            st.markdown(
                f"- `{r['run_id']}` · **{r['topic']}** · {r['journal_key']} · "
                f"{r['current_step']} ({r['progress']:.0%})"
            )
            st.progress(r["progress"])
        st.caption(
            "Advance or revert a run with `paperfactory step complete|revert -r RUN_ID`; "
            "check a run's manuscript with `paperfactory check -r RUN_ID`."
        )
    else:
        st.caption("No saved runs yet. Create one with `paperfactory new`.")

with tabs[1]:
    st.header("Paper Quality Check")
    paper = paper_input("qc", height=300)
    qc_journal = journal_select("Journal for quality check", key="qc_journal")

    if st.button("Run Quality Check", key="qc_run"):
        if paper is None:
            st.warning("Provide paper_content JSON first.")
        else:
            result = check_paper(paper, qc_journal, figures=FIGURES or None)
            col1, col2 = st.columns(2)
            col1.metric("Quality Score", f"{result['score']}/100")
            col2.metric("Status", "PASS ✅" if result["passed"] else "FAIL ❌")
            for check in result["checks"]:
                icon = "✅" if check["passed"] else "❌"
                st.markdown(f"{icon} **[{check['severity'].upper()}]** {check['message']}")
                if source := source_note(check.get("rule_source"), markdown=True):
                    st.caption(source)

    show_claim_evidence(paper)

with tabs[2]:
    st.header("AI Reviewer Simulation")
    st.markdown("Pre-submission peer review simulation.")
    paper = paper_input("review", height=300)
    review_journal = journal_select("Journal", key="review_journal")

    if st.button("Run AI Review", key="review_run"):
        if paper is None:
            st.warning("Provide paper_content JSON first.")
        else:
            result = review_paper(paper, review_journal, figures=FIGURES or None)
            st.metric("Decision", result["decision"])
            col1, col2 = st.columns(2)
            col1.metric("Major Issues", result["major_issues"])
            col2.metric("Minor Issues", result["minor_issues"])
            for c in result["comments"]:
                severity_color = "🔴" if c["severity"] == "major" else "🟡"
                st.markdown(f"{severity_color} **[{c['section']}]** {c['comment']}")

with tabs[3]:
    st.header("References & Citations")
    paper = paper_input("refs", height=200)
    refs_journal = journal_select("Journal", key="refs_journal")
    refs = []
    if paper is not None:
        raw_refs = paper.get("references") or []
        if isinstance(raw_refs, str):
            raw_refs = raw_refs.splitlines()
        elif not isinstance(raw_refs, (list, tuple)):
            st.error("'references' must be a list of strings.")
            raw_refs = []
        refs = [str(r) for r in raw_refs if str(r).strip()]
    col1, col2 = st.columns(2)
    run_validate = col1.button("Validate format & duplicates", key="refs_validate")
    run_citations = col2.button("Check in-text citations", key="refs_cite")
    st.markdown(
        "**Crossref verification** looks every reference up online (DOI exists, title, first "
        "author and year match). It needs network access and takes about a second per reference."
    )
    col3, col4 = st.columns(2)
    run_online = col3.button("Verify on Crossref (online)", key="refs_verify_online")
    run_cached = col4.button("Verify from cache only (offline)", key="refs_verify_cache")

    if (run_validate or run_citations or run_online or run_cached) and paper is None:
        st.warning("Provide paper_content JSON first.")
    elif run_validate:
        from utils.reference_utils import check_duplicates, validate_references

        issues = validate_references(refs, load_guideline(refs_journal))
        duplicates = check_duplicates(refs)
        st.metric("References", len(refs))
        for issue in issues:
            idx = issue.get("index")
            label = idx + 1 if isinstance(idx, int) else "?"
            st.markdown(f"❌ **[{label}]** {issue.get('issue', issue)}")
        for dup in duplicates:
            st.markdown(f"❌ duplicate: [{dup['index_a'] + 1}] and [{dup['index_b'] + 1}]")
        if not issues and not duplicates:
            st.success("No format issues or duplicates found.")
    elif run_citations:
        from utils.citation_check import check_citations

        result = check_citations(paper, refs_journal, figures=FIGURES or None)
        st.metric("Citation check", "PASS ✅" if result["ok"] else "FAIL ❌")
        st.caption(f"In-text citation system: {result['system']}")
        for issue in result["issues"]:
            icon = "❌" if issue["severity"] == "critical" else "⚠️"
            st.markdown(f"{icon} **[{issue['severity'].upper()}]** {issue['message']}")
        if not result["issues"]:
            st.success("Citations, figures and tables are consistent.")
    elif run_online or run_cached:
        from utils.reference_verifier import verify_references

        if not refs:
            st.warning("The paper has no references to verify.")
        else:
            with st.spinner("Checking references on Crossref…"):
                report = verify_references(refs, online=bool(run_online))
            st.metric("Verified", "ALL ✅" if report["ok"] else "NOT ALL ❌")
            st.dataframe(
                [
                    {
                        "#": r["index"],
                        "Status": r["status"],
                        "Issues": "; ".join(r.get("issues") or []),
                        "Reference": r["reference"][:120],
                    }
                    for r in report["results"]
                ],
                hide_index=True,
            )
            if not report["online"]:
                st.caption("Offline mode: only cached Crossref records were used.")

with tabs[4]:
    st.header("Analytics & Abstract")
    paper = paper_input("an", height=200)
    an_journal = journal_select("Journal (abstract word limit)", key="an_journal")
    if st.button("Analyze", key="an_run"):
        if paper is None:
            st.warning("Provide paper_content JSON first.")
        else:
            from utils.abstract_generator import improve_abstract
            from utils.paper_analytics import analyze_paper

            result = analyze_paper(paper)
            col1, col2, col3 = st.columns(3)
            col1.metric("Total words", result["word_stats"]["total_words"])
            col2.metric("Flesch-Kincaid grade", result["readability"]["flesch_kincaid_grade"])
            col3.metric("Vocabulary (TTR)", result["vocabulary"]["type_token_ratio"])
            balance = result["section_balance"]
            st.dataframe(
                [
                    {
                        "Section": sec,
                        "Words": words,
                        "Share": f"{balance['section_proportions'].get(sec, 0):.0%}",
                    }
                    for sec, words in balance["section_words"].items()
                ],
                hide_index=True,
            )
            limit = (load_guideline(an_journal).get("manuscript_structure") or {}).get(
                "abstract_word_limit"
            ) or 250
            st.subheader("Abstract")
            abstract = abstract_for_limit(paper, load_guideline(an_journal))[0]
            if not abstract:
                st.info("The paper has no abstract yet.")
            else:
                feedback = improve_abstract(abstract, paper, max_words=limit)
                col1, col2 = st.columns(2)
                col1.metric("Abstract score", f"{feedback['score']}/100")
                col2.metric("Abstract words", f"{feedback['word_count']}/{limit}")
                for s in feedback["suggestions"]:
                    st.markdown(f"- {s}")
                if feedback.get("improved"):
                    st.text_area("Suggested abstract", feedback["improved"], key="an_improved")

with tabs[5]:
    st.header("Research Data Sources")
    all_sources = list_sources()
    fields = sorted({f for s in all_sources for f in s.get("fields", [])})
    field_filter = st.selectbox("Filter by field", ["All", *fields])
    sources = all_sources if field_filter == "All" else list_sources(field_filter)

    for s in sources:
        with st.expander(f"📊 {s['name']} ({s['access']})"):
            st.markdown(f"**Organization:** {s.get('organization', 'N/A')}")
            st.markdown(f"**URL:** [{s['url']}]({s['url']})")
            st.markdown(f"**Description:** {s['description']}")
            st.markdown(f"**Data types:** {', '.join(s.get('data_types', []))}")
            st.markdown(f"**Format:** {s.get('format', 'N/A')}")
            st.markdown(f"**License:** {s.get('license', 'N/A')}")
            if s.get("citation_doi"):
                doi = s["citation_doi"]
                st.markdown(f"**Cite:** [doi:{doi}](https://doi.org/{doi})")

with tabs[6]:
    st.header("Submission Preparation")
    sub_tab1, sub_tab2 = st.tabs(["Checklist", "Cover Letter"])

    with sub_tab1:
        paper = paper_input("sub", height=200)
        sub_journal = journal_select("Journal", key="sub_journal")
        verify_refs = st.checkbox("Verify references online with Crossref", key="sub_verify_refs")
        if st.button("Check Readiness", key="sub_run"):
            if paper is None:
                st.warning("Provide paper_content JSON first.")
            else:
                result = submission_checklist(
                    paper, sub_journal, figures=FIGURES or None, verify_references=verify_refs
                )
                st.caption(
                    f"Checklist: {'PASS' if result['checks_passed'] else 'FAIL'} · "
                    f"Reference verification: {result['reference_verification'].replace('_', ' ')}"
                )
                st.metric("Ready to Submit", "YES ✅" if result["ready"] else "NO ❌")
                for item in result["items"]:
                    icon = "✅" if item["passed"] else "❌"
                    note = f" — {item['note']}" if item.get("note") else ""
                    st.markdown(f"{icon} {item['description']}{note}")
                    if source := source_note(item.get("rule_source"), markdown=True):
                        st.caption(source)

    with sub_tab2:
        paper = paper_input("cl", height=200)
        cl_journal = journal_select("Journal", key="cl_journal")
        editor = st.text_input("Editor Name", "Editor-in-Chief")
        if st.button("Generate Cover Letter", key="cl_run"):
            if paper is None:
                st.warning("Provide paper_content JSON first.")
            else:
                letter = generate_cover_letter(paper, cl_journal, editor)
                st.text_area("Cover Letter", letter, height=400, key="cl_out")
                st.download_button(
                    "Download cover letter",
                    letter,
                    file_name="cover_letter.txt",
                    on_click="ignore",
                )


def _latex_zip(paper: dict, journal: str, figures: list, tmp: str) -> tuple[str, bytes]:
    """Generate .tex/.bib with the figures next to them and return (zip name, zip bytes)."""
    from utils.latex_generator import generate_latex

    local = []
    for path in figures:
        target = os.path.join(tmp, os.path.basename(path))
        if not os.path.exists(target):
            shutil.copyfile(path, target)
        local.append(target)
    tex, _ = generate_latex(paper, journal, local or None, output_dir=tmp)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(os.listdir(tmp)):
            zf.write(os.path.join(tmp, name), arcname=name)
    return os.path.splitext(os.path.basename(tex))[0] + ".zip", buffer.getvalue()


with tabs[7]:
    st.header("Export Manuscript")
    paper = paper_input("export", height=200)
    export_journal = journal_select("Journal", key="export_journal")
    fmt = st.radio(
        "Format",
        ["Word (.docx)", "PDF (.pdf)", "LaTeX (.zip: .tex + .bib + figures)"],
        horizontal=True,
        key="export_fmt",
    )
    st.caption(
        f"{len(FIGURES)} figure file(s) from the sidebar will be included."
        if FIGURES
        else "Add figure files in the sidebar to embed them in the manuscript."
    )
    if st.button("Generate", key="export_run"):
        if paper is None:
            st.warning("Provide paper_content JSON first.")
        else:
            for problem in _export_blockers(paper, FIGURES or None):
                st.warning(problem)
            figures = resolve_figures(paper, FIGURES)["existing"]
            try:
                with (
                    tempfile.TemporaryDirectory() as tmp,
                    warnings.catch_warnings(record=True) as caught,
                ):
                    warnings.simplefilter("always")
                    if fmt.startswith("Word"):
                        from utils.word_generator import generate_word

                        path = generate_word(paper, export_journal, figures or None, output_dir=tmp)
                        name, mime = os.path.basename(path), DOCX_MIME
                    elif fmt.startswith("PDF"):
                        from utils.pdf_generator import generate_pdf

                        path = generate_pdf(paper, export_journal, figures or None, output_dir=tmp)
                        name, mime = os.path.basename(path), "application/pdf"
                    else:
                        name, data = _latex_zip(paper, export_journal, figures, tmp)
                        mime, path = "application/zip", None
                    if path:
                        with open(path, "rb") as f:
                            data = f.read()
                for message in dict.fromkeys(
                    str(w.message) for w in caught if issubclass(w.category, UserWarning)
                ):
                    st.warning(message)
                st.success(f"Generated {name}")
                st.download_button(
                    "Download",
                    data,
                    file_name=name,
                    mime=mime,
                    key="export_download",
                    on_click="ignore",
                )
            except (KeyError, TypeError, ValueError, OSError) as e:
                st.error(f"Export failed: {type(e).__name__}: {e}")


def _open_revision(record: dict) -> None:
    """Show *record*; its answers replace what the answer boxes held for another record."""
    for key in [k for k in st.session_state if str(k).startswith(("rev_resp_", "rev_chg_"))]:
        del st.session_state[key]
    for c in record["comments"]:
        st.session_state[f"rev_resp_{c['id']}"] = c["response"]
        st.session_state[f"rev_chg_{c['id']}"] = c["changes_made"]
    st.session_state["revision"] = record


def _keep_answers(record: dict) -> None:
    """Copy the answers typed so far to the comments of *record* with the same text."""
    typed = {
        (c["reviewer"], c["comment"]): (
            st.session_state.get(f"rev_resp_{c['id']}", ""),
            st.session_state.get(f"rev_chg_{c['id']}", ""),
        )
        for c in st.session_state.get("revision", {}).get("comments", [])
    }
    for c in record["comments"]:
        c["response"], c["changes_made"] = typed.get((c["reviewer"], c["comment"]), ("", ""))


def _parse_revision_record(raw: bytes, source: str) -> dict:
    """A saved revision record, or :class:`PaperFileError` when the file is not one."""
    record, _ = parse_json_bytes(raw, source)
    comments = record.get("comments") if isinstance(record, dict) else None
    fields = ("reviewer", "comment", "section", "type", "response", "changes_made")
    if not isinstance(comments, list) or not all(
        isinstance(c, dict)
        and isinstance(c.get("id"), int)
        and all(isinstance(c.get(name), str) for name in fields)
        for c in comments
    ):
        raise PaperFileError(f"{source} is not a revision record (revision_record.json)")
    _refresh_summary(record)
    return record


with tabs[8]:
    st.header("Response to Reviewers")
    st.markdown(
        "After a *major/minor revision* decision: load the paper and the reviewer comments, "
        "answer each comment, then download the point-by-point response letter."
    )
    paper = paper_input("rev", height=150)
    comments_text = st.text_area(
        "Reviewer comments (JSON list)",
        key="rev_comments",
        height=150,
        placeholder='[{"reviewer": "Reviewer 1", "comment": "...", "section": "Methods", '
        '"type": "major"}]',
    )
    if st.button("Create revision record", key="rev_create"):
        from utils.revision_tracker import create_revision

        try:
            comments, _ = parse_json_bytes(comments_text or "", "reviewer comments")
        except PaperFileError as e:
            st.error(str(e))
            comments = None
        if isinstance(comments, dict):
            comments = comments.get("comments")
        if paper is None:
            st.warning("Provide paper_content JSON first.")
        elif comments is not None and (
            not isinstance(comments, list) or not all(isinstance(c, dict) for c in comments)
        ):
            st.error("Reviewer comments must be a JSON list of objects with a 'comment' key.")
        elif comments is not None:
            record = create_revision(paper, comments)
            _keep_answers(record)
            _open_revision(record)

    saved_record = st.file_uploader(
        "Resume a revision record (revision_record.json)", type=["json"], key="rev_record_file"
    )
    if st.button("Open record", key="rev_open", disabled=saved_record is None):
        try:
            _open_revision(_parse_revision_record(saved_record.getvalue(), saved_record.name))
        except PaperFileError as e:
            st.error(str(e))

    revision = st.session_state.get("revision")
    if revision:
        summary = revision["summary"]
        st.caption(
            f"{summary['total']} comments ({summary['major']} major, {summary['minor']} minor)"
        )
        for c in revision["comments"]:
            with st.expander(f"#{c['id']} {c['reviewer']} [{c['type']}] — {c['section']}"):
                st.markdown(c["comment"])
                st.text_area("Response", key=f"rev_resp_{c['id']}")
                st.text_area("Changes made", key=f"rev_chg_{c['id']}")
        if st.button("Generate response letter", key="rev_letter"):
            from utils.revision_tracker import address_comment, generate_response_letter

            for c in revision["comments"]:
                response = st.session_state.get(f"rev_resp_{c['id']}", "").strip()
                changes = st.session_state.get(f"rev_chg_{c['id']}", "").strip()
                if response:
                    address_comment(revision, c["id"], response, changes)
                else:
                    c.update(status="pending", response="", changes_made="")
            _refresh_summary(revision)
            letter = generate_response_letter(revision)
            pending = revision["summary"]["total"] - revision["summary"]["addressed"]
            if pending:
                st.warning(f"{pending} comment(s) are not answered yet.")
            st.text_area("Response letter", letter, height=400, key="rev_out")
            st.download_button(
                "Download response letter",
                letter,
                file_name="response_to_reviewers.txt",
                on_click="ignore",
            )
            st.download_button(
                "Download revision record (JSON)",
                json.dumps(revision, indent=2, ensure_ascii=False),
                file_name="revision_record.json",
                key="rev_record_download",
                on_click="ignore",
            )

with tabs[9]:
    st.header("Supported Journals")
    st.dataframe(
        [
            {
                "Key": j["key"],
                "Journal": j["name"],
                "Publisher": j["publisher"],
                "Reference style": j["reference_style"],
                "Abstract limit": j["abstract_word_limit"],
                "Highlights": "required"
                if j["highlights_required"]
                else ("encouraged" if j.get("highlights_recommended") else ""),
                "Graphical abstract": "required" if j["graphical_abstract_required"] else "",
            }
            for j in JOURNALS
        ],
        hide_index=True,
    )
