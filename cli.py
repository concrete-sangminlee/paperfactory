#!/usr/bin/env python3
"""PaperFactory CLI — command-line interface for the paper generation toolkit.

Examples::

    paperfactory new --topic "..." --journal jweia
    paperfactory step complete --run-id RUN_ID --references refs.json --note "approved"
    paperfactory status [--run-id RUN_ID]
    paperfactory runs
    paperfactory check --paper paper.json --journal jweia [--strict] [--json]
    paperfactory check --run-id RUN_ID              # paper, figures and journal of a run
    paperfactory export --paper paper.json --journal jweia --format docx latex pdf
    paperfactory finalize --run-id RUN_ID --online      # Step 5 gate, exports, report
    paperfactory revision init --paper paper.json --comments comments.json
    paperfactory journals [--q1] [--index SCI+SCIE] [--kiise S] [--json]

Every command exits with status 0 on success, 1 on a user/input error and,
with ``--strict``, 1 when a quality gate fails — so the CLI is safe to use in
scripts and CI.  Output is always UTF-8, also when piped on Windows code pages.
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import re
import sys
import traceback
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pipeline.orchestrator import (  # noqa: E402
    STATE_FILENAME,
    STEP_OUTPUTS,
    WORK_STEPS,
    PaperPipeline,
    StepGateError,
    find_state,
    get_runs_dir,
    list_runs,
)
from utils.guidelines import (  # noqa: E402
    EXPORT_FORMATS,
    PROJECT_ROOT,
    GuidelineError,
    UnknownJournalError,
    default_format,
    format_warning,
    list_journals,
    load_guideline,
    resolve_journal_key,
)
from utils.paper_io import (  # noqa: E402
    DEFAULT_PAPERS_DIR,
    PaperFileError,
    decode_json_bytes,
    load_paper_json,
    read_json_file,
    write_json_file,
)
from utils.rule_sources import rule_source, source_note  # noqa: E402

__version__ = "1.10.0"

EXIT_OK = 0
EXIT_ERROR = 1

FIGURE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".eps", ".pdf", ".svg")


class CLIError(Exception):
    """A user-facing error: printed to stderr without a traceback."""


def _configure_stdio() -> None:
    """Make stdout/stderr UTF-8 so Korean/Greek text never crashes a cp949/cp1252 pipe."""
    for stream in (sys.stdout, sys.stderr):
        encoding = (getattr(stream, "encoding", None) or "").lower().replace("-", "")
        if encoding in ("utf8", "utf_8") or not isinstance(stream, io.TextIOWrapper):
            continue
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError, io.UnsupportedOperation):
            pass


def _warn(message: str) -> None:
    print(f"Warning: {message}", file=sys.stderr)


def _print_json(data) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False, default=str))


def _journal(key: str) -> str:
    try:
        return resolve_journal_key(key)
    except UnknownJournalError as e:
        raise CLIError(str(e)) from None


def _read_json(path: str, what: str = "JSON file"):
    """Read any JSON value from *path* (UTF-8/BOM/UTF-16/CP949), raising CLIError."""
    if not os.path.isfile(path):
        raise CLIError(f"File not found: {path}")
    try:
        value, encoding = read_json_file(path)
    except PaperFileError as e:
        raise CLIError(str(e)) from None
    if encoding not in ("utf-8", "text"):
        _warn(f"{path} was decoded as {encoding.upper()}; save it as UTF-8 to avoid surprises")
    return value


def _load_paper(path: str) -> dict:
    """Load paper_content from a JSON file, raising CLIError on any problem."""
    if not os.path.isfile(path):
        raise CLIError(f"File not found: {path}")
    try:
        paper, encoding = load_paper_json(path)
    except PaperFileError as e:
        raise CLIError(str(e)) from None
    if encoding not in ("utf-8", "text"):
        _warn(f"{path} was decoded as {encoding.upper()}; save it as UTF-8 to avoid surprises")
    return paper


def _read_text(path: str) -> str:
    """Read a text file in any encoding accepted for JSON, raising CLIError."""
    if not os.path.isfile(path):
        raise CLIError(f"File not found: {path}")
    with open(path, "rb") as f:
        data = f.read()
    try:
        return decode_json_bytes(data, path)[0]
    except PaperFileError as e:
        raise CLIError(str(e)) from None


def _write_text(path: str, text: str) -> None:
    try:
        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
    except OSError as e:
        raise CLIError(f"Cannot write {path}: {e.strerror or e}") from None


def _write_json(path: str, value) -> None:
    try:
        write_json_file(path, value)
    except OSError as e:
        raise CLIError(f"Cannot write {path}: {e.strerror or e}") from None


def _natural_key(path: str) -> str:
    """Sort key that puts ``fig_2`` before ``fig_10`` and ``Re_0.25`` before ``Re_0.5``."""
    return re.sub(r"(?<!(?<!\d)0\.)(?<!\d)\d+", lambda m: m[0].zfill(12), path)


def _figure_list(value, warn_missing: bool = True, paper_dir: Path | None = None) -> list | None:
    """Figure paths from ``--figures``: space- and/or comma-separated paths, shell
    globs (``"outputs/figures/*.png"``) and folders (expanded to the image files
    inside them).

    Folders and globs are read in figure-number order, and so are paths that arrive
    in text order (``fig_1 fig_10 fig_2``), as a shell expands an unquoted glob: only
    their numbers move them, with a warning.  Any other order given is kept.
    The PNG that ``save_figure`` writes beside a vector figure is not a second figure.
    With *paper_dir* the paths come from ``paper_content['figures']``: they are
    looked up beside the paper too, and commas belong to the file name.
    """
    if not value:
        return None
    if paper_dir is None:
        value = given = [str(v) for v in value]
        if value in (sorted(value), sorted(value, key=lambda p: p.replace("_", " "))):
            value = sorted(value, key=_natural_key)
        if value != given:
            _warn(f"figures put in number order: {', '.join(map(os.path.basename, value))}")
        value = [p for v in value for p in ([v] if os.path.exists(v) else v.split(","))]
    figures = []
    for item in (v.strip() for v in value):
        if not item:
            continue
        if paper_dir is not None and not os.path.isabs(item) and not os.path.exists(item):
            sibling = paper_dir / item
            if sibling.exists():
                item = str(sibling)
        if any(ch in item for ch in "*?[") and not os.path.exists(item):
            matches = sorted(glob.glob(item), key=lambda p: _natural_key(p.lower()))
            if not matches and paper_dir is not None:
                matches = sorted(
                    glob.glob(str(paper_dir / item)), key=lambda p: _natural_key(p.lower())
                )
            if not matches:
                figures.append(item)
            figures += [m for m in matches if m.lower().endswith(FIGURE_EXTENSIONS)]
            continue
        if os.path.isdir(item):
            figures += sorted(
                (
                    os.path.join(item, f)
                    for f in os.listdir(item)
                    if f.lower().endswith(FIGURE_EXTENSIONS)
                ),
                key=lambda p: _natural_key(p.lower()),
            )
        else:
            figures.append(item)
    if len(figures) > 1:
        from utils.figure_utils import raster_twin

        twins = {twin for p in figures if (twin := raster_twin(p)) != p}
        figures = [p for p in figures if p not in twins]
    missing = [p for p in figures if not os.path.exists(p)]
    if missing and warn_missing:
        _warn(f"figure file(s) not found: {', '.join(missing)}")
    return figures


def _references(paper: dict) -> list:
    refs = paper.get("references")
    if refs is None:
        return []
    if isinstance(refs, str):
        return [r for r in refs.splitlines() if r.strip()]
    if isinstance(refs, (list, tuple)):
        return list(refs)
    raise CLIError(f"'references' must be a list of strings, got {type(refs).__name__}")


def _earlier_runs_hint() -> str:
    """Where releases that kept runs beside the installed code left them, if they did."""
    folder = os.path.join(PROJECT_ROOT, "outputs", "papers")
    if os.path.realpath(folder) == os.path.realpath(get_runs_dir()):
        return ""
    if not any(Path(folder).glob(f"*/{STATE_FILENAME}")):
        return ""
    return f"Earlier runs are in {folder}; set PAPERFACTORY_RUNS_DIR={folder} or move them."


def _resume(run_id: str | None) -> PaperPipeline:
    state_path = find_state(run_id)
    if not state_path:
        problem = "No pipeline found. Use 'paperfactory new' to create one."
        if run_id:
            problem = f"Pipeline not found: {run_id} (runs folder: {get_runs_dir()})"
        raise CLIError(f"{problem} {_earlier_runs_hint()}".rstrip())
    try:
        return PaperPipeline.resume(state_path)
    except (ValueError, TypeError, AttributeError, KeyError) as e:
        detail = str(e) if state_path in str(e) else f"{state_path}: {e}"
        raise CLIError(f"Corrupt pipeline state: {detail}") from None


def _paper_and_pipeline(args):
    pipeline = None
    if getattr(args, "run_id", None):
        pipeline = _resume(args.run_id)
        paper = pipeline.state.paper_content
        if not paper:
            raise CLIError(
                f"Run {pipeline.state.run_id} has no paper_content yet. Store it with "
                f"'paperfactory step save -r {pipeline.state.run_id} --paper paper.json' "
                "or pass --paper."
            )
    else:
        paper = _load_paper(args.paper)
    return paper, pipeline


def _paper_directory(args, pipeline) -> Path:
    return (
        Path(pipeline.state.output_dir).resolve() if pipeline else Path(args.paper).resolve().parent
    )


def _paper_context(args, journal_required: bool = True):
    """Resolve ``(paper, journal, figures, pipeline)`` from ``-p`` or ``-r``.

    With ``--run-id`` the run's stored ``paper_content`` is used, its journal is
    the default for ``--journal`` and its ``figure_paths`` the default for
    ``--figures``.
    """
    paper, pipeline = _paper_and_pipeline(args)
    journal = None
    if getattr(args, "journal", None):
        journal = _journal(args.journal)
    elif pipeline is not None:
        journal = pipeline.state.journal_key
    elif journal_required:
        raise CLIError("--journal/-j is required (or use --run-id to take the run's journal)")
    figures = _figure_list(getattr(args, "figures", None))
    if figures is None and pipeline is not None and pipeline.state.figure_paths:
        figures = [str(p) for p in pipeline.state.figure_paths]
    if figures is None and isinstance(paper, dict) and paper.get("figures"):
        from utils.quality_checker import _figure_path, list_of

        if not isinstance(paper["figures"], (str, dict, list, tuple)):
            raise CLIError("paper_content['figures'] must be a list of figure file paths")
        figures = _figure_list(
            [path for f in list_of(paper["figures"]) if (path := _figure_path(f))],
            paper_dir=_paper_directory(args, pipeline),
        )
    return paper, journal, figures, pipeline


def cmd_new(args) -> int:
    """Start a new paper generation pipeline (saved immediately)."""
    try:
        pipeline = PaperPipeline(args.topic, args.journal)
    except ValueError as e:
        raise CLIError(str(e)) from None
    run_id = pipeline.state.run_id
    if args.json:
        _print_json(pipeline.state.to_dict() | {"state_path": pipeline.state.state_path})
        return EXIT_OK
    print(pipeline.show_status())
    print(f"\nPipeline created: {run_id}")
    print(f"State saved to: {pipeline.state.state_path}")
    print(
        "\nNext: run Step 1 (Literature Review) in Claude Code, then record it with\n"
        f"  paperfactory step complete -r {run_id} --references refs.json --note '...'"
    )
    return EXIT_OK


def _gate_lines(pipeline: PaperPipeline) -> list[str]:
    if pipeline.is_complete:
        return []
    return pipeline.check_step()


def cmd_status(args) -> int:
    """Show pipeline status."""
    pipeline = _resume(args.run_id)
    gate = _gate_lines(pipeline)
    if args.json:
        _print_json(
            pipeline.state.to_dict() | {"progress": pipeline.progress, "gate_warnings": gate}
        )
        return EXIT_OK
    print(pipeline.show_status())
    if gate:
        print(f"\nQuality gate for {pipeline.state.current_step.value}:")
        for warning in gate:
            print(f"  - {warning}")
    return EXIT_OK


def cmd_resume(args) -> int:
    """Resume a pipeline (default: the most recent run)."""
    pipeline = _resume(args.run_id)
    print(pipeline.show_status())
    if pipeline.is_complete:
        print("\nPipeline is complete.")
    else:
        print(f"\nTo continue, open Claude Code and work on: {pipeline.current_step_description}")
        print(f"Record the step with: paperfactory step complete -r {pipeline.state.run_id} ...")
    return EXIT_OK


def cmd_runs(args) -> int:
    """List saved pipeline runs (unreadable runs are skipped with a warning)."""
    skipped = []
    runs = list_runs(skipped=skipped)
    for item in skipped:
        _warn(f"skipped unreadable run {item['path']}: {item['error']}")
    if not runs and (hint := _earlier_runs_hint()):
        _warn(hint)
    if args.json:
        _print_json(runs)
        return EXIT_OK
    if not runs:
        print("No pipeline runs found.")
        return EXIT_OK
    for r in runs:
        print(
            f"  {r['run_id']:<24} {r['progress']:>4.0%}  {r['current_step']:<18} "
            f"{r['journal_key']:<16} {r['topic'][:60]}"
        )
    return EXIT_OK


def _load_references_file(path: str) -> list:
    """References from JSON (list or {"references": [...]}), .bib, or text (one per line)."""
    if path.lower().endswith(".bib"):
        from utils.bibtex_import import import_bib

        if not os.path.isfile(path):
            raise CLIError(f"File not found: {path}")
        references = import_bib(path)
        if not references:
            raise CLIError(f"No BibTeX entries found in {path}")
        return references
    if path.lower().endswith(".json"):
        value = _read_json(path)
        if isinstance(value, dict):
            value = value.get("references")
        if not isinstance(value, list):
            raise CLIError(f"{path} must hold a JSON list of references or a 'references' list")
        return value
    return [line.strip() for line in _read_text(path).splitlines() if line.strip()]


def _references_context(args) -> tuple[dict, str | None]:
    """``(paper, journal)`` where a bare reference list also counts as a paper.

    That is a text, ``.bib`` or JSON list with ``-p``, or with ``-r`` the Step 1 references
    of a run whose manuscript has none yet.
    """
    journal = _journal(args.journal) if args.journal else None
    if args.run_id:
        state = _resume(args.run_id).state
        if not (state.paper_content or state.references):
            raise CLIError(f"Run {state.run_id} has no paper_content and no references yet")
        paper = {"references": state.references, **(state.paper_content or {})}
        return paper, journal or state.journal_key
    if args.paper.lower().endswith((".txt", ".bib")):
        return {"references": _load_references_file(args.paper)}, journal
    paper = _read_json(args.paper)
    if isinstance(paper, list):
        paper = {"references": paper}
    if not isinstance(paper, dict):
        raise CLIError(f"{args.paper} must contain a JSON object (paper_content) or a list")
    return paper, journal


def _json_object(path: str, what: str) -> dict:
    value = _read_json(path)
    if not isinstance(value, dict):
        raise CLIError(f"{path} must contain a JSON object ({what})")
    return value


def _step_outputs(args) -> dict:
    """Collect step outputs from the ``step complete/save`` options."""
    outputs = {}
    if args.outputs:
        outputs.update(_json_object(args.outputs, 'step outputs, e.g. {"references": [...]}'))
    if args.references:
        outputs["references"] = _load_references_file(args.references)
    if args.design:
        outputs["research_design"] = _json_object(args.design, "research_design")
    if args.code_outputs:
        outputs["code_outputs"] = _json_object(args.code_outputs, "code_outputs")
    if args.figures:
        outputs["figure_paths"] = _figure_list(args.figures, warn_missing=False)
    if args.analysis:
        outputs["analysis_results"] = _json_object(args.analysis, "analysis_results")
    if args.paper:
        outputs["paper_content"] = _load_paper(args.paper)
    if isinstance(outputs.get("figure_paths"), list):
        outputs["figure_paths"] = [
            os.path.abspath(p) if isinstance(p, str) and os.path.exists(p) else p
            for p in outputs["figure_paths"]
        ]
    return outputs


def _copy_claim_artifacts(args, pipeline: PaperPipeline, outputs: dict) -> None:
    """Copy the result files that the saved paper's claims name into the run folder.

    A different file already there is renamed, not overwritten.
    """
    from utils.claim_evidence import claim_artifact_names, read_claim_artifact

    if "paper_content" not in outputs:
        return
    source = Path(args.paper or args.outputs).resolve().parent
    run_dir = Path(pipeline.state.output_dir).resolve()
    for name in claim_artifact_names(outputs["paper_content"]):
        try:
            target = (run_dir / name).resolve()
            if not target.is_relative_to(run_dir) or target.name.lower() == STATE_FILENAME:
                raise ValueError("the path is not usable inside the run folder")
            data = read_claim_artifact(source, name)
            if target.is_file():
                if target.read_bytes() == data:
                    continue
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                kept = target.with_name(f"{target.stem}.replaced_{stamp}{target.suffix}")
                os.replace(target, kept)
                _warn(f"claim evidence {name} replaces a different file, kept as {kept}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        except (OSError, ValueError) as e:
            detail = e.strerror if isinstance(e, OSError) and e.strerror else e
            _warn(f"claim evidence {name} was not copied into the run: {detail}")


def _refuse_completed(pipeline: PaperPipeline) -> None:
    if pipeline.is_complete:
        raise CLIError(
            f"Run {pipeline.state.run_id} is already complete. To store a revised manuscript, "
            f"go back first: paperfactory step revert -r {pipeline.state.run_id} "
            "--to paper_writing"
        )


def cmd_step_complete(args) -> int:
    """Store the current step's outputs, mark it complete and advance."""
    pipeline = _resume(args.run_id)
    _refuse_completed(pipeline)
    step = pipeline.state.current_step.value
    outputs = _step_outputs(args)
    try:
        gate = pipeline.complete_step(note=args.note, strict=args.strict, **outputs)
    except StepGateError as e:
        lines = "\n".join(f"  - {w}" for w in e.warnings)
        raise CLIError(f"Step '{step}' was NOT completed (--strict):\n{lines}") from None
    except (ValueError, TypeError, RuntimeError) as e:
        raise CLIError(str(e)) from None
    _copy_claim_artifacts(args, pipeline, outputs)
    if args.json:
        _print_json(
            {
                "run_id": pipeline.state.run_id,
                "completed": step,
                "current_step": pipeline.state.current_step.value,
                "progress": pipeline.progress,
                "gate_warnings": gate,
                "state_path": pipeline.state.state_path,
            }
        )
        return EXIT_OK
    print(f"Completed: {step} ({pipeline.state.run_id})")
    for warning in gate:
        _warn(f"quality gate: {warning}")
    nxt = pipeline.state.current_step.value
    print(f"Current step: {nxt}  ({pipeline.progress:.0%} done)")
    return EXIT_OK


def cmd_step_save(args) -> int:
    """Store outputs for the current step without completing it."""
    pipeline = _resume(args.run_id)
    outputs = _step_outputs(args)
    if not outputs and not args.note:
        raise CLIError("Nothing to save: pass outputs (e.g. --references, --paper) or --note")
    _refuse_completed(pipeline)
    try:
        if outputs:
            pipeline.update_outputs(**outputs)
        if args.note:
            pipeline.add_note(args.note)
    except (ValueError, TypeError, RuntimeError) as e:
        raise CLIError(str(e)) from None
    _copy_claim_artifacts(args, pipeline, outputs)
    saved = ", ".join(sorted(outputs)) or "note"
    print(f"Saved {saved} for step {pipeline.state.current_step.value} ({pipeline.state.run_id})")
    return EXIT_OK


def cmd_step_revert(args) -> int:
    """Return to an earlier step, discarding its outputs and those of later steps."""
    pipeline = _resume(args.run_id)
    try:
        backup = pipeline.revert_to(args.to, note=args.note)
    except ValueError as e:
        raise CLIError(str(e)) from None
    print(f"Reverted {pipeline.state.run_id} to: {pipeline.state.current_step.value}")
    if backup:
        print(f"Previous state, with the discarded outputs: {backup}")
    print(f"Progress: {pipeline.progress:.0%}")
    return EXIT_OK


def cmd_step_note(args) -> int:
    """Attach a note to a step without changing the step."""
    pipeline = _resume(args.run_id)
    try:
        pipeline.add_note(args.text, step=args.step)
    except ValueError as e:
        raise CLIError(str(e)) from None
    step = args.step or pipeline.state.current_step.value
    print(f"Note saved for {step} ({pipeline.state.run_id})")
    return EXIT_OK


def _measure_pages(paper: dict, journal: str, figures, style_dir) -> dict | None:
    """Page counts in the venue's class; None without a page limit, a class or pdflatex."""
    from utils.latex_build import have_pdflatex, measure_pages
    from utils.latex_classes import venue_class

    guideline = load_guideline(journal)
    limit = (guideline.get("manuscript_structure") or {}).get("page_limit")
    if not limit or not venue_class(guideline) or not have_pdflatex():
        return None
    compiled = measure_pages(paper, journal, figures, style_dir=str(style_dir))
    _warn_tex_errors(compiled)
    return compiled


def _warn_tex_errors(compiled: dict) -> None:
    if compiled["errors"]:
        _warn("pdflatex reported: " + "; ".join(compiled["errors"][:3]))


def cmd_check(args) -> int:
    """Run quality check on a paper."""
    from utils.quality_checker import check_paper

    paper, journal, figures, pipeline = _paper_context(args)
    compiled = None
    if args.compile:
        compiled = _measure_pages(paper, journal, figures, _paper_directory(args, pipeline))
        if compiled is None:
            _warn(
                f"nothing was compiled: this needs pdflatex, and a page limit and a LaTeX class "
                f"in the guideline of {journal}"
            )
    result = check_paper(
        paper, journal, figures=figures, verify_references=args.verify_refs, compiled=compiled
    )
    if args.json:
        _print_json(result)
    else:
        print(result["summary"])
    return EXIT_ERROR if args.strict and not result["passed"] else EXIT_OK


def cmd_review(args) -> int:
    """Run AI reviewer simulation."""
    from utils.ai_reviewer import review_paper

    paper, journal, figures, _ = _paper_context(args)
    result = review_paper(paper, journal, figures=figures)
    if args.json:
        _print_json(result)
    else:
        print(result["summary"])
    major = not str(result.get("decision", "")).lower().startswith(("accept", "minor"))
    return EXIT_ERROR if args.strict and major else EXIT_OK


def _claim_report(args, paper, pipeline):
    from utils.claim_evidence import review_claims

    return review_claims(paper, _paper_directory(args, pipeline))


def cmd_check_evidence(args) -> int:
    """Check manuscript passages, artifact values and source locators."""
    paper, pipeline = _paper_and_pipeline(args)
    if args.bundle:
        from utils.evidence_bundle import save_evidence_zip

        target = Path(args.bundle)
        if target.suffix.lower() != ".zip" or (
            args.paper and target.resolve() == Path(args.paper).resolve()
        ):
            raise CLIError("Choose an output .zip file separate from the manuscript.")
        try:
            report = save_evidence_zip(target, paper, _paper_directory(args, pipeline))
        except (ValueError, RuntimeError) as error:
            raise CLIError(str(error)) from None
    else:
        report = _claim_report(args, paper, pipeline)
    if args.html:
        from utils.evidence_html import render_evidence_html

        print(render_evidence_html(paper.get("title"), report), end="")
    elif args.json:
        _print_json(report)
    else:
        _print_claim_report(report)
    return EXIT_ERROR if args.strict and not report["complete_links"] else EXIT_OK


def cmd_check_numbers(args) -> int:
    """Check the printed numbers against each other and, optionally, against result files."""
    from utils.number_check import check_numbers

    if args.output and not args.results:
        raise CLIError("-o writes the claims proposed from result files; add --results FILE")
    paper, pipeline = _paper_and_pipeline(args)
    report = check_numbers(paper)
    if args.results:
        from utils.claim_evidence import suggest_claims

        directory = _paper_directory(args, pipeline)
        paths = []
        for name in args.results:
            beside = (directory / name).resolve()
            paths.append(beside if beside.is_file() else Path(name).resolve())
        for path in paths:
            if not path.is_file() or not path.is_relative_to(directory):
                raise CLIError(f"{path}: expected a result file in the folder {directory}")
        if args.output and Path(args.output).resolve() in [
            *paths,
            Path(args.paper or "").resolve(),
        ]:
            raise CLIError("Choose an output file separate from the manuscript and the results.")
        files = {path.relative_to(directory).as_posix(): path.read_bytes() for path in paths}
        try:
            report["sources"] = suggest_claims(paper, files)
        except ValueError as error:
            raise CLIError(str(error)) from None
        if args.output:
            write_json_file(args.output, report["sources"]["claims"])
    warned = [i for i in report["issues"] if i["severity"] == "warning"]
    if args.json:
        _print_json(report)
    else:
        for issue in report["issues"]:
            first, *others = issue["places"]
            print(f"  [{issue['severity'].upper()}] {first['where']}: {issue['message']}")
            print(f'    "{first["quote"]}"')
            for place in others:
                print(f"    {place['where']}: {place['quote']}")
        print(
            f"{sum(report['checked'].values())} checks: {len(warned)} warning(s), "
            f"{len(report['issues']) - len(warned)} note(s)"
        )
        if sources := report.get("sources"):
            print(
                f"Numbers with a saved source: {sources['traced']} of {sources['total']} "
                f"({sources['ambiguous']} match several values, {sources['untraced']} match none)"
            )
            print(
                f"{len(sources['claims'])} claims proposed"
                + (f" in {args.output}" if args.output else "")
                + "; read each one before adding it to paper_content['claims']"
            )
    return EXIT_ERROR if args.strict and warned else EXIT_OK


def cmd_verify_bundle(args) -> int:
    """Recompute archived claims and compare the saved JSON and HTML reports."""
    from utils.evidence_bundle import verify_evidence_zip
    from utils.evidence_diff import difference_row

    try:
        result = verify_evidence_zip(
            Path(args.archive), max_mib=args.max_mib, max_differences=args.max_differences
        )
    except ValueError as error:
        raise CLIError(str(error)) from None
    if args.json:
        _print_json(result)
    else:
        for name, matches in result["reports_match"].items():
            print(f"{name}: {'matches' if matches else 'differs from the recomputed report'}")
        for warning in result.get("claim_id_warnings", []):
            print(f"Claim ID warning: {warning}")
        diff = result["json_diff"]
        if "error" in diff:
            print(diff["error"])
        elif diff["total"]:
            print(
                f"JSON differences ({len(diff['changes'])} of {diff['total']}) · Saved → Recomputed"
            )
            for change in diff["changes"]:
                row = difference_row(change)
                print(f"  {row['Location']}  {row['Saved']} → {row['Recomputed']}")
        _print_claim_report(result["report"])
    if not all(result["reports_match"].values()) or (
        args.strict and not result["report"]["complete_links"]
    ):
        return EXIT_ERROR
    return EXIT_OK


def cmd_compare_bundles(args) -> int:
    """Compare two recomputed claim reports and check the saved reports on each side."""
    from utils.evidence_bundle import compare_verified_bundles, verify_evidence_zip
    from utils.evidence_diff import difference_row

    verified = []
    for side, path in (("Before", args.before), ("After", args.after)):
        try:
            verified.append(
                verify_evidence_zip(Path(path), max_mib=args.max_mib, max_differences=0)
            )
        except (OSError, ValueError) as error:
            raise CLIError(f"{side} ZIP ({path}): {error}") from None
    try:
        result = compare_verified_bundles(
            *verified,
            max_differences=args.max_differences,
            include_report_fields=not args.claims_only,
        )
    except ValueError as error:
        raise CLIError(str(error)) from None
    diff = result["report_diff"]
    if args.json:
        _print_json(result)
    else:
        for side in ("before", "after"):
            summary = result[side]
            print(f"{side.capitalize()} ZIP: {summary['claim_count']} registered claims")
            for name, matches in summary["reports_match"].items():
                print(f"  {name}: {'matches' if matches else 'differs from the recomputed report'}")
            for warning in summary.get("claim_id_warnings", []):
                print(f"  Claim ID warning: {warning}")
        _print_claim_changes(result["claim_diff"])
        if args.claims_only:
            print(f"Report fields changed by position: {diff['total']}")
        else:
            print(
                f"Revision differences ({len(diff['changes'])} of {diff['total']})"
                " · Before → After (by position)"
            )
            for change in diff["changes"]:
                row = difference_row(change, sides=("before", "after"))
                print(f"  {row['Location']}  {row['Before']} → {row['After']}")
    intact = all(all(item["reports_match"].values()) for item in verified)
    changed = diff["total"] or result["claim_diff"]["total"]
    return EXIT_ERROR if not intact or (args.fail_on_change and changed) else EXIT_OK


def _print_claim_changes(claims):
    from utils.claim_revisions import claim_change_row, claim_field_rows

    print(
        f"Claim changes ({len(claims['changes'])} of {claims['total']})"
        f" · {claims['counts']['unchanged']} unchanged"
    )
    for change in claims["changes"]:
        row = claim_change_row(change)
        identity = f" · ID {change['claim_id']}" if "claim_id" in change else ""
        print(
            f"  {row['Change']} · Claim {row['Earlier claim']} → {row['Revised claim']}"
            f"{identity} · {' '.join(row['Claim text'].split())}"
        )
        for field in claim_field_rows(change):
            evidence = f"Evidence {field['Evidence']} · " if field["Evidence"] else ""
            print(
                f"    {evidence}{field['Field']}  "
                f"{field['Earlier value']} → {field['Revised value']}"
            )
        fields = change.get("field_diff")
        if fields and len(fields["changes"]) < fields["total"]:
            print(f"    Showing {len(fields['changes'])} of {fields['total']} changed fields")


def _print_claim_report(report):
    if not report["claims"]:
        print("; ".join(report.get("issues", [])) or "No registered claims.")
    for claim in report["claims"]:
        print(f"  Claim {claim['index']} [{claim['status']}] {claim['text']} ({claim['passage']})")
        for number, link in enumerate(claim["evidence"], 1):
            print(f"    Evidence {number} · {_evidence_location(link)}")
        for issue in claim["issues"]:
            print(f"    {issue}")


def _evidence_location(link):
    if "url" in link:
        from utils.claim_evidence import source_review_note

        location = f"{link['url']} — {link.get('locator', '')}"
        if link.get("quote"):
            location += f" · “{link['quote']}”"
        if assessment := source_review_note(link):
            location += f" · {assessment}"
        return location
    return f"{link.get('artifact', '')}#{link.get('pointer', '')} = {link.get('value')}"


def cmd_assign_claim_ids(args) -> int:
    """Emit a manuscript with persistent IDs for its registered claims."""
    from utils.claim_ids import assign_claim_ids

    paper, _ = _paper_and_pipeline(args)
    try:
        tracked = assign_claim_ids(paper)
    except ValueError as error:
        raise CLIError(str(error)) from None
    _print_json(tracked)
    return EXIT_OK


def cmd_record_source_review(args) -> int:
    """Emit a manuscript with the reader's assessment attached to the selected source."""
    from utils.claim_evidence import record_source_review

    paper, _ = _paper_and_pipeline(args)
    try:
        record_source_review(
            paper, args.claim, args.evidence, args.decision, args.reviewer, args.note
        )
    except (KeyError, IndexError, ValueError) as e:
        raise CLIError(str(e)) from None
    _print_json(paper)
    return EXIT_OK


def cmd_checklist(args) -> int:
    """Run the journal-specific submission checklist."""
    from utils.submission_utils import submission_checklist

    paper, journal, figures, _ = _paper_context(args)
    result = submission_checklist(paper, journal, figures=figures, verify_references=args.online)
    if args.json:
        _print_json(result)
    else:
        for item in result["items"]:
            mark = "PASS" if item["passed"] else "FAIL"
            note = f" — {item['note']}" if item.get("note") else ""
            source = source_note(item.get("rule_source"))
            print(f"  [{mark}] {item['description']}{note}" + (f" — {source}" if source else ""))
        print(f"\nReference verification: {result['reference_verification'].replace('_', ' ')}")
        print(f"Ready to submit: {'YES' if result['ready'] else 'NO'}")
    return EXIT_ERROR if args.strict and not result["ready"] else EXIT_OK


def cmd_cover_letter(args) -> int:
    """Generate a cover letter."""
    from utils.submission_utils import generate_cover_letter

    paper, journal, _, _ = _paper_context(args)
    record = _load_record(args.record) if args.record else None
    letter = generate_cover_letter(paper, journal, editor_name=args.editor, revision=record)
    if args.output:
        _write_text(args.output, letter)
    if args.json:
        _print_json({"letter": letter, "path": args.output})
        return EXIT_OK
    print(letter)
    if args.output:
        print(f"\nSaved to: {args.output}")
    return EXIT_OK


def _export_blockers(paper: dict, figures) -> list[str]:
    """Problems that would put template text or missing images into an export."""
    from utils.quality_checker import find_placeholders, resolve_figures

    problems = []
    placeholders = find_placeholders(paper)
    if placeholders:
        problems.append(
            "unfilled template placeholders / empty tables in: "
            + ", ".join(placeholders[:8])
            + (" ..." if len(placeholders) > 8 else "")
        )
    fig = resolve_figures(paper, figures)
    if fig["source"] == "captions" and paper.get("figure_captions"):
        problems.append(
            "no figure files given (-f, the run's figure_paths or paper_content['figures']); "
            "the export will contain no images"
        )
    if fig["missing"]:
        problems.append(f"figure file(s) not found: {', '.join(fig['missing'][:6])}")
    if fig["invalid"]:
        problems.append(f"unusable figure file(s): {', '.join(fig['invalid'][:6])}")
    if fig["repeated"]:
        problems.append(f"figure file(s) listed more than once: {', '.join(fig['repeated'][:6])}")
    return problems


def _export(paper: dict, journal: str, figures, formats, output_dir) -> dict:
    outputs = {}
    for fmt in dict.fromkeys(formats):
        try:
            if fmt == "docx":
                from utils.word_generator import generate_word

                outputs["docx"] = generate_word(paper, journal, figures, output_dir=output_dir)
            elif fmt == "latex":
                from utils.latex_generator import generate_latex

                tex, bib = generate_latex(paper, journal, figures, output_dir=output_dir)
                outputs["tex"], outputs["bib"] = tex, bib
            elif fmt == "pdf":
                from utils.pdf_generator import generate_pdf

                outputs["pdf"] = generate_pdf(paper, journal, figures, output_dir=output_dir)
        except (KeyError, TypeError, ValueError, OSError) as e:
            raise CLIError(f"{fmt} export failed: {type(e).__name__}: {e}") from None
    return outputs


def _export_blind(paper: dict, journal: str, figures, formats, output_dir) -> tuple[dict, list]:
    """Write the review copy to ``<output_dir>/review``; return its files and warnings."""
    from utils.blind_copy import blind_copy

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        blind = blind_copy(paper)
    review_dir = os.path.join(output_dir, "review")
    outputs = _export(blind, journal, figures, formats, review_dir)
    return {f"review_{kind}": path for kind, path in outputs.items()}, [
        str(w.message) for w in caught
    ]


def _formats(args, journal: str) -> list[str]:
    """The formats asked for, with a warning for one the venue does not take, or its first."""
    guideline = load_guideline(journal)
    if warning := format_warning(guideline, args.format or ()):
        _warn(warning)
    return args.format or [default_format(guideline)]


def _compile_exports(outputs: dict) -> dict:
    """Compile each exported .tex, add its PDF to *outputs* and return the page counts."""
    from utils.latex_build import compile_latex, have_pdflatex

    if not have_pdflatex():
        _warn("pdflatex is not installed; nothing was compiled")
        return {}
    counts = {}
    for kind in [k for k in outputs if k.endswith("tex")]:
        tex = outputs[kind]
        compiled = compile_latex(tex, pdf_path=os.path.splitext(tex)[0] + "_compiled.pdf")
        _warn_tex_errors(compiled)
        if compiled["pdf"]:
            outputs[f"{kind}_pdf"] = compiled["pdf"]
        counts[kind] = {k: compiled[k] for k in ("pages", "body_pages", "errors", "approximate")}
    return counts


def _warn_blind(journal: str, blind: bool, leaks: list) -> None:
    for leak in leaks:
        _warn(f"review copy: {leak}")
    manuscript = load_guideline(journal).get("manuscript_structure") or {}
    if not blind and manuscript.get("anonymous_review"):
        _warn(f"{journal} reviews anonymously and this file names the authors; add --blind")


def cmd_export(args) -> int:
    """Export a paper to Word, LaTeX and/or PDF."""
    paper, journal, figures, pipeline = _paper_context(args)
    output_dir = args.output_dir or (pipeline.state.output_dir if pipeline else DEFAULT_PAPERS_DIR)
    problems = _export_blockers(paper, figures)
    if problems and args.strict:
        lines = "\n".join(f"  - {p}" for p in problems)
        raise CLIError(f"Export refused (--strict):\n{lines}")
    for problem in problems:
        _warn(problem)
    formats = _formats(args, journal)
    if args.compile and "latex" not in formats:
        raise CLIError("--compile needs --format latex")
    outputs = _export(paper, journal, figures, formats, output_dir)
    leaks = []
    if args.blind:
        review, leaks = _export_blind(paper, journal, figures, formats, output_dir)
        outputs |= review
    _warn_blind(journal, args.blind, leaks)
    counts = _compile_exports(outputs) if args.compile else {}
    if args.json:
        _print_json(outputs | ({"compiled": counts} if counts else {}))
    else:
        for kind, path in outputs.items():
            print(f"  {kind:<5} {path}")
        for kind, count in counts.items():
            print(
                f"  {kind}: {count['pages']} pages, {count['body_pages']} before the references"
                + (" (approximate layout)" if count["approximate"] else "")
            )
    return EXIT_OK


def cmd_finalize(args) -> int:
    """Step 5 post-generation in one gated command (see CLAUDE.md Step 5).

    Runs check_paper (+ Crossref with --online), the citation check, the
    submission checklist and the simulated review.  When nothing blocks, it
    exports the manuscript and writes the cover letter.  It always writes
    submission_report.json/.md and exits 1 on any blocking issue.
    """
    from utils.ai_reviewer import review_paper
    from utils.citation_check import check_citations
    from utils.figure_utils import FigureSpecWarning
    from utils.quality_checker import check_paper, critical_failures, resolve_figures
    from utils.submission_utils import generate_cover_letter, submission_checklist

    paper, journal, figures, pipeline = _paper_context(args)
    output_dir = args.output_dir or (pipeline.state.output_dir if pipeline else None)
    if not output_dir:
        from utils.word_generator import _output_stem

        output_dir = os.path.join(DEFAULT_PAPERS_DIR, _output_stem(paper, journal))
    output_dir = os.path.abspath(output_dir)

    formats = _formats(args, journal)
    compiled = _measure_pages(paper, journal, figures, output_dir) if "latex" in formats else None
    quality = check_paper(
        paper, journal, figures=figures, verify_references=args.online, compiled=compiled
    )
    citations = check_citations(paper, journal, figures=figures)
    checklist = submission_checklist(paper, journal, figures=figures, quality=quality)
    review = review_paper(paper, journal, figures=figures, quality=quality)

    failed = critical_failures(quality)
    blocking = []

    def block(message, source):
        blocking.append({"message": message, "rule_source": source})

    for check in failed:
        block(f"check_paper [{check['name']}]: {check['message']}", check.get("rule_source"))
    failed_names = {c["name"] for c in failed}
    for item in checklist["items"]:
        if item.get("required", True) and not item["passed"]:
            if item.get("check") not in failed_names:
                note = f" ({item['note']})" if item.get("note") else ""
                block(f"checklist: {item['description']}{note}", item.get("rule_source"))
    if resolve_figures(paper, figures)["source"] != "files":
        block(
            "figures: no figure files given (-f, the run's figure_paths or "
            "paper_content['figures']); the manuscript would be exported without images",
            rule_source({}, "figure_files", True),
        )
    if args.strict_review and review["major_issues"]:
        block(
            f"review: {review['decision']} ({review['major_issues']} major issue(s))",
            rule_source({}, "strict_review", True),
        )

    if args.complete_step and not args.online:
        block(
            "--complete-step requires --online to verify references",
            rule_source({}, "complete_step", True),
        )

    evidence = None
    if "claims" in paper or args.strict_evidence:
        evidence = _claim_report(args, paper, pipeline)
        if args.strict_evidence and not evidence["complete_links"]:
            rejected = [str(c["index"]) for c in evidence["claims"] if c["issues"]]
            reason = (
                "check claim(s) " + ", ".join(rejected)
                if rejected
                else ", ".join(evidence.get("issues", [])) or "no claims registered"
            )
            block(
                f"--strict-evidence: {reason}",
                {"kind": "Claim evidence in this report", "url": "#claim-evidence"},
            )

    report_json = os.path.join(output_dir, "submission_report.json")
    report_md = os.path.join(output_dir, "submission_report.md")
    earlier = _earlier_outputs(report_json)
    outputs, leaks = {}, []
    if not blocking and not args.no_export:
        warnings.simplefilter("ignore", FigureSpecWarning)
        outputs = _export(paper, journal, figures, formats, output_dir)
        if args.blind:
            review_files, leaks = _export_blind(paper, journal, figures, formats, output_dir)
            outputs |= review_files
        _warn_blind(journal, args.blind, leaks)
        if load_guideline(journal).get("venue_type") != "conference":
            letter = generate_cover_letter(
                paper, journal, editor_name=args.editor, checklist=checklist, figures=figures
            )
            outputs["cover_letter"] = os.path.join(output_dir, "cover_letter.txt")
            _write_text(outputs["cover_letter"], letter)
    earlier = [path for path in earlier if path not in outputs.values()]

    checks_passed = not blocking
    ready = checks_passed and checklist["ready"]
    report = {
        "checks_passed": checks_passed,
        "reference_verification": checklist["reference_verification"],
        "ready": ready,
        "journal": quality.get("journal"),
        "journal_key": journal,
        "online_reference_check": bool(args.online),
        "blocking": [item["message"] for item in blocking],
        "blocking_details": blocking,
        "quality": quality,
        "citations": citations,
        "checklist": checklist,
        "review": review,
        "outputs": outputs,
        "earlier_outputs": earlier,
        "review_copy_warnings": leaks,
    }
    if evidence is not None:
        report["claim_evidence"] = evidence
        base = _paper_directory(args, pipeline)
        try:
            report["claim_evidence"]["artifact_directory"] = os.path.relpath(base, output_dir)
        except ValueError:
            report["claim_evidence"]["artifact_directory"] = str(base)
    _write_json(report_json, report)
    _write_text(report_md, _finalize_markdown(report, output_dir))
    report["report"] = {"json": report_json, "markdown": report_md}

    completed = None
    if ready and args.complete_step and pipeline is not None:
        from pipeline.orchestrator import PipelineStep

        if pipeline.state.current_step == PipelineStep.PAPER_WRITING:
            pipeline.complete_step(
                paper_content=paper, note=f"finalize: ready for {quality.get('journal')}"
            )
            completed = PipelineStep.PAPER_WRITING.value
    report["completed_step"] = completed

    if args.json:
        _print_json(report)
    else:
        print(quality["summary"])
        print(f"\nChecklist: {'PASS' if checklist['checks_passed'] else 'FAIL'}")
        print(f"Reference verification: {report['reference_verification'].replace('_', ' ')}")
        print(f"Review: {review['decision']}")
        if blocking:
            print("\nBLOCKING (fix before submission):")
            for item in blocking:
                print(f"  - {_blocking_text(item)}")
        for kind, path in outputs.items():
            print(f"  {kind:<12} {path}")
        if earlier:
            print(f"\n{EARLIER_OUTPUTS}:")
            for path in earlier:
                print(f"  {path}")
        if completed:
            print(f"Pipeline step completed: {completed}")
        print(f"\nReport: {report_md}")
        print(f"Ready to submit: {'YES' if ready else 'NO'}")
    return EXIT_OK if checks_passed else EXIT_ERROR


EARLIER_OUTPUTS = "Out of date (written by an earlier finalize, not by this one)"


def _earlier_outputs(report_json: str) -> list[str]:
    """Files listed by the report about to be replaced that still exist beside it.

    The report holds absolute paths, so they are looked up in its present folder:
    the folder may be a copy, or may have been moved.
    """
    folder = Path(report_json).parent
    try:
        report = read_json_file(report_json)[0]
        paths = [*report["outputs"].values(), *report.get("earlier_outputs", [])]
        places = [
            [folder / "review" / p.name] * (p.parent.name == "review") + [folder / p.name]
            for p in map(Path, paths)
        ]
        found = [next((str(p) for p in options if p.is_file()), None) for options in places]
        return [path for path in dict.fromkeys(found) if path]
    except (OSError, PaperFileError, AttributeError, KeyError, TypeError):
        return []


def _blocking_text(item, *, markdown=False):
    source = source_note(item.get("rule_source"), markdown=markdown)
    return item["message"] + (f" — {source}" if source else "")


def _finalize_markdown(report: dict, output_dir: str) -> str:
    from urllib.parse import quote

    quality, checklist, review = report["quality"], report["checklist"], report["review"]
    crossref = report["reference_verification"].replace("_", " ")
    lines = [
        f"# Submission report: {report.get('journal')}",
        "",
        f"**Ready to submit: {'YES' if report['ready'] else 'NO'}**",
        "",
        f"Quality score: {quality['score']}/100 ({'PASS' if quality['passed'] else 'FAIL'}); "
        f"review: {review['decision']}; Crossref verification: {crossref}",
        "",
    ]
    if report["blocking"]:
        lines += ["## Blocking issues", ""]
        lines.extend(
            "- " + _blocking_text(item, markdown=True) for item in report["blocking_details"]
        )
        lines.append("")
    lines += [
        "## Quality checks",
        "",
        "| Check | Severity | Result | Message | Source |",
        "|---|---|---|---|---|",
    ]
    for c in quality["checks"]:
        message = " ".join(str(c["message"]).replace("|", "/").split())
        result = "pass" if c["passed"] else "FAIL"
        source = source_note(c.get("rule_source"), markdown=True)
        lines.append(f"| {c['name']} | {c['severity']} | {result} | {message} | {source} |")
    lines += ["", "## Submission checklist", ""]
    for item in checklist["items"]:
        mark = "x" if item["passed"] else " "
        kind = "" if item.get("required", True) else " (advisory)"
        note = f": {item['note']}" if item.get("note") else ""
        source = source_note(item.get("rule_source"), markdown=True)
        lines.append(
            f"- [{mark}] {item['description']}{kind}{note}" + (f" — {source}" if source else "")
        )
    lines += ["", "## Simulated review", "", f"Decision: {review['decision']}", ""]
    lines += [f"- [{c['severity']}] ({c['section']}) {c['comment']}" for c in review["comments"]]
    if "claim_evidence" in report:
        evidence = report["claim_evidence"]
        lines += [
            "",
            "## Claim evidence",
            "",
            "Artifact paths are relative to the manuscript folder.",
            "",
        ]
        lines.extend(evidence.get("issues", []))
        if not evidence["claims"] and not evidence.get("issues"):
            lines.append("No claims registered.")
        for claim in evidence["claims"]:
            lines.append(f"- **{claim['status']}** · {claim['text']} (`{claim['passage']}`)")
            for link in claim["evidence"]:
                location = _evidence_location(link)
                if link["status"] == "matched":
                    target = Path(evidence["artifact_directory"], link["artifact"]).as_posix()
                    location += f" · [Open result]({quote(target, safe='/:')})"
                lines.append("  - " + location)
            lines.extend(f"  - {issue}" for issue in claim["issues"])

    def link(path):
        name = os.path.relpath(path, output_dir).replace(os.sep, "/")
        return f"[{name}]({quote(name)})"

    if report["outputs"]:
        lines += ["", "## Files", ""]
        lines += [f"- {kind} · {link(path)}" for kind, path in report["outputs"].items()]
    if report["review_copy_warnings"]:
        lines += ["", "## Review copy: check by hand", ""]
        lines += [f"- {leak}" for leak in report["review_copy_warnings"]]
    if report["earlier_outputs"]:
        lines += ["", f"## {EARLIER_OUTPUTS}", ""]
        lines += [f"- {link(path)}" for path in report["earlier_outputs"]]
    return "\n".join(lines) + "\n"


def cmd_reformat(args) -> int:
    """Reformat a paper for a different journal (e.g. after rejection)."""
    from utils.submission_utils import reformat_paper

    paper, journal, _, _ = _paper_context(args, journal_required=False)
    source = _journal(args.from_journal) if args.from_journal else journal
    if not source:
        raise CLIError("--from is required (or use --run-id to take the run's journal)")
    new_paper = reformat_paper(paper, source, _journal(args.to_journal))
    if args.output:
        _write_json(args.output, new_paper)
        print(f"Reformatted paper saved to: {args.output}")
    else:
        print(json.dumps(new_paper, indent=2, ensure_ascii=False))
    for warning in new_paper.get("_warnings", []):
        _warn(warning)
    return EXIT_OK


def cmd_venues(args) -> int:
    """List what each venue would still need, after a rejection."""
    from utils.manuscript_model import is_korean_paper
    from utils.submission_utils import compare_venues

    paper, journal, figures, _ = _paper_context(args, journal_required=False)
    source = _journal(args.from_journal) if args.from_journal else journal
    if not source:
        raise CLIError("--from is required (or use --run-id to take the run's journal)")
    venues = [
        j
        for j in _indexed_journals(list_journals(), args)
        if j["key"] != source and (j["venue_type"] == "conference") == args.conferences
    ]
    rows = compare_venues(paper, source, venues, figures)[: args.limit]
    if args.json:
        _print_json(rows)
        return EXIT_OK
    language = "Korean" if is_korean_paper(paper) else "English"
    for row in rows:
        tags = [f"SJR {row['sjr_quartile']}"] if row["sjr_quartile"] else []
        if language not in str(row["language"] or language):
            tags.append(f"publishes in {row['language']}")
        tag = f"  [{', '.join(tags)}]" if tags else ""
        print(f"  {row['critical']:>2}  {row['key']:<20} {row['name']}{tag}")
        for item in row["items"]:
            print(f"        - {item['message']}")
    if not rows:
        print("  (no venue matches)")
    print(
        "\nThe number counts the critical checks that fail after 'reformat'. Whether the topic "
        "is in the scope of a venue is for the author to judge."
    )
    return EXIT_OK


def cmd_renumber(args) -> int:
    """Number figures, tables and references in the order of their first citation."""
    from utils.citation_rewrite import renumber

    paper, journal, figures, pipeline = _paper_context(args)
    stale = []
    if args.old:
        from utils.revision_changes import update_cross_references

        paper, stale = update_cross_references(_load_paper(args.old), paper)
    output = Path(args.output)
    try:
        paper, moved = renumber(
            paper, journal, figures, figure_dir=output.with_name(f"{output.stem}_figures")
        )
    except ValueError as e:
        raise CLIError(str(e)) from None
    _write_json(args.output, paper)
    if args.json:
        _print_json(moved | ({"stale_references": stale} if args.old else {}))
        return EXIT_OK
    for finding in stale:
        print(f"  {finding['message']}" + ("; corrected" if finding["after"] else ""))
    for kind, numbers in moved.items():
        listed = ", ".join(f"{old} -> {new}" for old, new in numbers.items())
        print(f"{kind.capitalize():<11} {listed or 'already in order'}")
    if moved["figures"]:
        print("Numbers printed inside the images and in the response letter are not changed.")
        if pipeline is not None:
            _warn(f"the run keeps its Step 3 figure list; check and export {args.output} with -p")
    print(f"Renumbered paper saved to: {args.output}")
    return EXIT_OK


def cmd_validate_refs(args) -> int:
    """Validate references against a journal's reference rules."""
    from utils.reference_utils import check_duplicates, validate_references

    paper, journal = _references_context(args)
    if not journal:
        raise CLIError("--journal/-j is required (or use --run-id to take the run's journal)")
    refs = _references(paper)
    issues = validate_references(refs, load_guideline(journal), check_style=not args.no_style)
    duplicates = check_duplicates(refs)
    errors = [i for i in issues if i.get("severity", "error") == "error"]
    if args.json:
        _print_json(
            {
                "count": len(refs),
                "errors": len(errors),
                "warnings": len(issues) - len(errors),
                "issues": issues,
                "duplicates": duplicates,
            }
        )
    else:
        print(f"References: {len(refs)}")
        for issue in issues:
            idx = issue.get("index")
            label = idx + 1 if isinstance(idx, int) else "?"
            level = "WARN " if issue.get("severity") == "warning" else "ERROR"
            print(f"  {level} [{label}] {issue.get('issue', issue)}")
            if issue.get("expected"):
                print(f"          expected: {issue['expected']}")
        for dup in duplicates:
            print(
                f"  ERROR duplicate: [{dup['index_a'] + 1}] and [{dup['index_b'] + 1}]"
                f" ({dup.get('reason', '')})"
            )
        if not issues and not duplicates:
            print("  No issues found.")
    has_problems = bool(errors or duplicates)
    return EXIT_ERROR if args.strict and has_problems else EXIT_OK


_STATUS_MARK = {
    "verified": "OK  ",
    "mismatch": "MISM",
    "not_found": "404 ",
    "no_doi": "NODOI",
    "error": "ERR ",
    "skipped": "SKIP",
}


def cmd_verify_refs(args) -> int:
    """Check every reference against Crossref (DOI exists, title/author/year match)."""
    from utils.quality_checker import manually_verified
    from utils.reference_verifier import CrossrefCache, verify_references

    paper, journal = _references_context(args)
    if args.fix and not (args.output and journal and not args.offline):
        raise CLIError("--fix needs --output/-o, --journal/-j (or -r) and a connection")
    if args.output and not args.fix:
        raise CLIError("--output/-o saves the paper that --fix corrects; add --fix")
    refs = _references(paper)
    if not refs:
        raise CLIError("The paper has no references to verify.")
    cache = CrossrefCache(args.cache_dir)
    report = verify_references(
        refs,
        online=not args.offline,
        cache_dir=cache,
        search_missing=not args.no_search,
    )
    if args.fix:
        report["repairs"] = _write_repairs(args.output, paper, refs, report, journal, cache)
    unverified = [r for r in report["results"] if r["status"] != "verified"]
    confirmed = manually_verified(paper, refs, unverified)
    if args.json:
        _print_json({**report, "manually_verified": [r["index"] for r in confirmed]})
    else:
        for r in report["results"]:
            mark = _STATUS_MARK.get(r["status"], r["status"])
            print(f"  [{r['index']}] {mark} {r['reference'][:90]}")
            for issue in r.get("issues") or []:
                print(f"         - {issue}")
            sug = r.get("suggestion")
            if sug:
                print(f"         suggestion: {sug.get('title')} https://doi.org/{sug.get('doi')}")
        counts = ", ".join(f"{k}: {v}" for k, v in sorted(report["counts"].items()))
        print(f"\nReferences: {len(report['results'])} ({counts})")
        if confirmed:
            listed = ", ".join(f"[{r['index']}]" for r in confirmed)
            print(f"Confirmed by hand (manually_verified_references): {listed}")
        openalex = [r for r in report["results"] if (r.get("record") or {}).get("authors_from")]
        if openalex:
            listed = ", ".join(f"[{r['index']}]" for r in openalex)
            print(f"Authors compared with OpenAlex, because Crossref lists none: {listed}")
        if args.fix:
            _print_repairs(report, args.output)
        if not report["online"]:
            print("Offline mode: only cached Crossref records were used.")
    return EXIT_ERROR if args.strict and len(confirmed) < len(unverified) else EXIT_OK


def _write_repairs(output, paper, refs, report, journal, cache) -> list[dict]:
    """Save *paper* with the references that one registered paper explains; return them."""
    from utils.reference_repair import repair_references

    repairs = repair_references(report["results"], journal, cache=cache)
    fixed = {**paper, "references": list(refs)}
    records = paper.get("reference_records")
    if isinstance(records, list) and len(records) == len(refs):
        fixed["reference_records"] = list(records)
    for repair in repairs:
        fixed["references"][repair["index"] - 1] = repair["after"]
        if "reference_records" in fixed:
            fixed["reference_records"][repair["index"] - 1] = repair["record"]
    _write_json(output, fixed)
    return repairs


def _print_repairs(report: dict, output: str) -> None:
    repairs = report["repairs"]
    print(f"\nRewritten from the registered record of the same paper: {len(repairs)}")
    for repair in repairs:
        print(f"  [{repair['index']}] - {repair['before']}\n      + {repair['after']}")
        if repair["cited_as"]:
            old, new = repair["cited_as"]
            print(f"      in the text: change ({old}) to ({new}), and re-sort the list")
    done = {repair["index"] for repair in repairs}
    left = [r["index"] for r in report["results"] if r["issues"] and r["index"] not in done]
    if left:
        print(f"Left for you to settle: {', '.join(f'[{index}]' for index in left)}")
    print(f"Saved to: {output}. Compare each change with the paper, then verify it again.")


def cmd_find_refs(args) -> int:
    """Find papers on a topic, or papers that a reference list leaves out."""
    from utils.literature_search import MAX_RESULTS, find_references, missing_references
    from utils.reference_verifier import CrossrefUnavailable, InvalidDOI, normalize_doi

    if not 1 <= args.limit <= MAX_RESULTS:
        raise CLIError(f"--limit/-n must be from 1 to {MAX_RESULTS}")
    journal = _journal(args.journal) if args.journal else None
    listed = args.doi
    try:
        if args.doi:
            listed = [f"https://doi.org/{normalize_doi(doi)}" for doi in args.doi]
        elif args.paper or args.run_id:
            paper, journal = _references_context(args)
            listed = _references(paper)
            if not listed:
                raise CLIError("The paper has no references to start from")
        if not journal:
            raise CLIError("--journal/-j is required (or use --run-id to take the run's journal)")
        if (args.topic is None) == (listed is None):
            raise CLIError(
                "Give a topic or a list to extend (--paper, --run-id or --doi), not both"
            )
        if args.topic is None:
            search, source = missing_references, listed
        elif not args.topic.strip():
            raise CLIError("The topic is empty")
        else:
            search, source = find_references, args.topic
            if re.search(r"[\uac00-\ud7a3]", args.topic):
                _warn("most papers are indexed in English; an English topic finds far more")
        result = search(source, journal, limit=args.limit)
    except (CrossrefUnavailable, InvalidDOI) as e:
        raise CLIError(str(e)) from None
    if not result["found"]:
        raise CLIError("No confirmed paper found. Reword the topic, or give a longer list of DOIs.")
    if args.output:
        saved = {key: result[key] for key in ("references", "reference_records", "found")}
        _write_json(args.output, saved)
    if args.json:
        _print_json(result)
        return EXIT_OK
    for row in result["found"]:
        facts = [f"cited {row['cited_by']} times"]
        if listed:
            facts.append(f"by {row['links']} of the listed papers")
        if row["authors_from"] != "Crossref":
            facts.append(f"authors from {row['authors_from']}")
        if row["open_access"]:
            facts.append(f"open access: {row['open_access']}")
        print(f"  {row['reference']}\n      {', '.join(facts)}")
    left_out = "; ".join(f"{n} {reason}" for reason, n in result["left_out"].items())
    print(f"\n{len(result['found'])} papers, each confirmed on Crossref.")
    if left_out:
        print(f"Left out: {left_out}")
    print("Read each paper before you cite it: this is a ranking by relevance, not by quality.")
    if args.output:
        print(f"Saved to: {args.output}")
    return EXIT_OK


def cmd_check_citations(args) -> int:
    """Check in-text citations against the reference list and figure/table numbering."""
    from utils.citation_check import check_citations

    paper, journal, figures, _ = _paper_context(args)
    result = check_citations(paper, journal, figures=figures)
    if args.json:
        _print_json(result)
    else:
        print(f"In-text citation system: {result['system']}", end="")
        if result.get("expected_system"):
            print(f" (journal expects: {result['expected_system']})")
        else:
            print()
        for issue in result["issues"]:
            print(f"  [{issue['severity'].upper()}] {issue['message']}")
        if not result["issues"]:
            print("  No issues found.")
    return EXIT_ERROR if args.strict and not result["ok"] else EXIT_OK


def cmd_ref_from_doi(args) -> int:
    """Format a reference from its DOI using Crossref metadata (no hand-typing)."""
    from utils.reference_verifier import CrossrefUnavailable, reference_from_doi

    key = _journal(args.journal) if args.journal else None
    style = args.style or key or "numbered"
    exit_code = EXIT_OK
    for i, doi in enumerate(args.doi, start=args.index):
        try:
            print(reference_from_doi(doi, style=style, index=i))
        except CrossrefUnavailable as e:
            raise CLIError(f"Crossref unavailable: {e}") from None
        except LookupError as e:
            print(f"Error: {e}", file=sys.stderr)
            exit_code = EXIT_ERROR
    return exit_code


def cmd_analytics(args) -> int:
    """Analyze paper readability and statistics."""
    from utils.paper_analytics import analyze_paper

    paper, journal, _, _ = _paper_context(args, journal_required=False)
    result = analyze_paper(paper, journal)
    if args.json:
        _print_json(result)
        return EXIT_OK
    print(result["summary"])
    if args.verbose:
        print("\nSection balance:")
        for sec, words in result["section_balance"]["section_words"].items():
            pct = result["section_balance"]["section_proportions"].get(sec, 0)
            print(f"  {sec:<30} {words:>5} words ({pct:.0%})")
        print("\nTop content words:")
        for w in result["vocabulary"]["top_words"][:10]:
            print(f"  {w['word']:<20} {w['count']}")
    return EXIT_OK


DEFAULT_ABSTRACT_WORDS = 250


def _abstract_limit(args, journal: str | None) -> tuple[int, str]:
    """``(max_words, source)``: explicit -m, else the journal's limit, else 250."""
    if args.max_words:
        return args.max_words, "--max-words"
    if journal:
        limit = (load_guideline(journal).get("manuscript_structure") or {}).get(
            "abstract_word_limit"
        )
        if isinstance(limit, int) and limit > 0:
            return limit, f"{journal} limit"
    return DEFAULT_ABSTRACT_WORDS, "default"


def cmd_abstract(args) -> int:
    """Generate or improve abstract (word limit from -j/--journal unless -m is given)."""
    from utils.abstract_generator import AbstractWarning, generate_abstract, improve_abstract

    paper, journal, _, _ = _paper_context(args, journal_required=False)
    max_words, limit_source = _abstract_limit(args, journal)
    if args.generate:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", AbstractWarning)
            abstract = generate_abstract(paper, max_words=max_words, journal_key=journal)
        if not abstract:
            raise CLIError(
                "Could not generate an abstract: no Introduction/Methods/Results/Conclusions "
                "section with usable sentences (English or Korean headings) was found."
            )
        if args.output:
            _write_json(args.output, {**paper, "abstract": abstract})
        if args.json:
            _print_json(
                {
                    "abstract": abstract,
                    "word_count": len(abstract.split()),
                    "max_words": max_words,
                    "path": args.output,
                }
            )
            return EXIT_OK
        print(f"Generated abstract (max {max_words} words, {limit_source}):")
        print(abstract)
        if args.output:
            print(f"\nPaper with the new abstract saved to: {args.output}")
        return EXIT_OK
    from utils.quality_checker import abstract_for_limit

    existing = abstract_for_limit(paper, load_guideline(journal) if journal else None)[0]
    if not existing:
        raise CLIError("No abstract found. Use --generate to create one.")
    result = improve_abstract(existing, paper, max_words=max_words, journal_key=journal)
    if args.json:
        _print_json(result | {"max_words": max_words})
        return EXIT_OK
    print(f"Abstract score: {result['score']}/100")
    print(f"Word count: {result['word_count']} (limit: {max_words}, {limit_source})")
    if result["suggestions"]:
        print("\nSuggestions:")
        for s in result["suggestions"]:
            print(f"  - {s}")
    return EXIT_OK


def cmd_import_bib(args) -> int:
    """Import references from BibTeX file."""
    from utils.bibtex_import import import_bib

    if not os.path.isfile(args.bib):
        raise CLIError(f"File not found: {args.bib}")
    from utils.bibtex_import import import_bib_records

    records = import_bib_records(args.bib)
    if not records:
        raise CLIError(f"No BibTeX entries found in {args.bib}")
    if args.journal:
        from utils.citation_converter import format_references

        refs, order = format_references(records, args.journal, return_order=True)
        records = [records[i] for i in order]
    else:
        refs = import_bib(args.bib)
    record_dicts = [r.to_dict() for r in records]
    if args.output:
        _write_json(args.output, {"references": refs, "reference_records": record_dicts})
    if args.into:
        paper = _load_paper(args.into)
        paper["references"] = refs
        paper["reference_records"] = record_dicts
        _write_json(args.into, paper)
    if args.json:
        _print_json(refs)
        return EXIT_OK
    print(f"Imported {len(refs)} references:")
    for ref in refs:
        print(f"  {ref}")
    if args.output:
        print(f"\nSaved to: {args.output}")
    if args.into:
        print(f"References written into: {args.into}")
    return EXIT_OK


def _superscripts_left(paper: dict) -> bool:
    """Does the text hold superscripts that read as citations of the list (``loads.^{1,2}``)?"""
    from utils import citation_check as cc

    text, total = cc.body_text(paper), len(_references(paper))
    return any(
        text[start] == "^" and all(n <= total for numbers, _tail in groups for n in numbers)
        for start, _end, groups, _own in cc.numeric_matches(text, own_form=cc._JWEIK_CITE_RE)
    )


def cmd_convert_refs(args) -> int:
    """Convert reference citation style."""
    from utils.citation_converter import convert_style, journal_spec, sentence_case_titles
    from utils.citation_rewrite import citation_update_note, convert_manuscript

    paper, journal = _references_context(args)
    if args.sentence_case:
        paper, changes = sentence_case_titles(paper)
        for old, new in changes:
            print(f"  - {old}\n  + {new}", file=sys.stderr)
        note = "names of places and people may need their capitals back"
        print(f"{len(changes)} title(s) put in sentence case; {note}.", file=sys.stderr)
    try:
        converted = convert_style(_references(paper), args.style, markup=args.markup or None)
        spec = journal_spec(args.style)
    except ValueError as exc:
        raise CLIError(str(exc)) from exc
    if args.output:
        new_paper = {**paper, "references": converted}
        if spec is not None:
            source = load_guideline(journal) if journal else None
            new_paper, stats = convert_manuscript(
                paper, spec, source_guideline=source, markup=bool(args.markup)
            )
            converted = new_paper["references"]
            print(citation_update_note(stats), file=sys.stderr)
            if stats["changed"] and not journal and _superscripts_left(paper):
                print(
                    "Warning: superscript numbers were left as written; if they are "
                    "citations, name the paper's journal with --journal/-j.",
                    file=sys.stderr,
                )
        _write_json(args.output, new_paper)
    if args.json:
        _print_json(converted)
        return EXIT_OK
    for ref in converted:
        print(ref)
    if args.output:
        print(f"\nPaper with converted references saved to: {args.output}", file=sys.stderr)
    return EXIT_OK


def cmd_templates(args) -> int:
    """List or generate from paper templates."""
    from utils.template_system import generate_skeleton, list_templates

    if args.generate:
        keys = {t["key"] for t in list_templates()}
        if args.generate not in keys:
            raise CLIError(
                f"Unknown template '{args.generate}'. Available: {', '.join(sorted(keys))}"
            )
        journal = _journal(args.journal) if args.journal else ""
        skeleton = generate_skeleton(args.generate, topic=args.topic or "", journal_key=journal)
        if args.output:
            _write_json(args.output, skeleton)
            print(f"Skeleton saved to: {args.output}")
        else:
            print(json.dumps(skeleton, indent=2, ensure_ascii=False))
    elif args.json:
        _print_json(list_templates())
    else:
        print("Available templates:")
        for t in list_templates():
            print(f"  {t['key']:<20} {t['name']}")
            print(f"  {'':20} {t['description']}")
    return EXIT_OK


def _load_record(path: str) -> dict:
    record = _read_json(path)
    if not isinstance(record, dict) or not isinstance(record.get("comments"), list):
        raise CLIError(f"{path} is not a revision record (create one with 'revision init')")
    return record


def _load_comments(path: str) -> list:
    value = _read_json(path)
    if isinstance(value, dict):
        value = value.get("comments", value.get("reviewer_comments"))
    if not isinstance(value, list) or not all(isinstance(c, dict) for c in value):
        raise CLIError(
            f"{path} must hold a JSON list of comments like "
            '[{"reviewer": "Reviewer 1", "comment": "...", "section": "...", "type": "major"}]'
        )
    missing = [i for i, c in enumerate(value, 1) if not str(c.get("comment") or "").strip()]
    if missing:
        raise CLIError(f"Comment(s) without text in {path}: #{', #'.join(map(str, missing))}")
    return value


def _text_option(text: str | None, path: str | None, name: str) -> str:
    if path:
        return _read_text(path).strip()
    if text is None:
        raise CLIError(f"--{name} or --{name}-file is required")
    return text


def cmd_revision_init(args) -> int:
    """Create a revision record from reviewer comments."""
    from utils.revision_tracker import create_revision, store_submitted

    paper, _, figures, _ = _paper_context(args, journal_required=False)
    if os.path.exists(args.record) and not args.force:
        raise CLIError(f"{args.record} already exists (use --force to overwrite it)")
    record = create_revision(paper, _load_comments(args.comments))
    stored = store_submitted(args.record, paper, figures)
    _write_json(args.record, record)
    s = record["summary"]
    print(f"Revision record: {args.record} ({s['total']} comments: {s['major']} major, ", end="")
    print(f"{s['minor']} minor)")
    files = sum(map(os.path.isfile, figures or []))
    print(f"Submitted paper and {files} figure file(s) kept in: {os.path.dirname(stored)}")
    print("Next: paperfactory revision address --record ... --id N --response ... --changes ...")
    return EXIT_OK


def cmd_revision_status(args) -> int:
    """Show which reviewer comments are still pending."""
    record = _load_record(args.record)
    if args.json:
        _print_json(record)
        return EXIT_OK
    s = record.get("summary", {})
    print(f"Manuscript: {record.get('original_title', '')}")
    print(f"Addressed: {s.get('addressed', 0)}/{s.get('total', len(record['comments']))}")
    for c in record["comments"]:
        mark = "done" if c.get("status") == "addressed" else "TODO"
        text = str(c.get("comment", "")).replace("\n", " ")
        print(f"  [{mark}] #{c.get('id')} {c.get('reviewer')} ({c.get('type')}): {text[:80]}")
    return EXIT_OK


def cmd_revision_address(args) -> int:
    """Record the response to one reviewer comment."""
    from utils.revision_tracker import address_comment

    record = _load_record(args.record)
    response = _text_option(args.response, args.response_file, "response")
    changes = _text_option(args.changes, args.changes_file, "changes")
    try:
        address_comment(record, args.id, response, changes)
    except (KeyError, ValueError) as e:
        raise CLIError(str(e.args[0] if e.args else e)) from None
    _write_json(args.record, record)
    s = record["summary"]
    print(f"Comment #{args.id} addressed ({s['addressed']}/{s['total']}).")
    return EXIT_OK


def _both_versions(args) -> list[dict]:
    """The submitted and the revised paper, each with figure paths found beside its file."""
    from utils.revision_tracker import submitted_path

    old = args.old or str(submitted_path(args.record))
    if not args.old and not os.path.isfile(old):
        raise CLIError(
            f"--old is required: 'revision init' has kept no submitted paper next to {args.record}"
        )
    versions = []
    for path in (old, args.new):
        source = argparse.Namespace(paper=path)
        paper, _, figures, _ = _paper_context(source, journal_required=False)
        versions.append({**paper, "figures": figures} if figures else paper)
        if getattr(args, "journal", None) and paper.get("figure_captions") and not figures:
            _warn(f"{path} names no figure files in 'figures'; only the captions are printed")
    return versions


def cmd_revision_letter(args) -> int:
    """Write the point-by-point response-to-reviewers letter."""
    from utils.revision_tracker import generate_response_letter, write_response_letter

    record = _load_record(args.record)
    quotes, pdf, issues = None, "", []
    if args.new:
        from utils.figure_utils import FigureSpecWarning
        from utils.pdf_generator import generate_pdf
        from utils.revision_changes import check_promises, letter_quotes

        old, new = _both_versions(args)
        issues = check_promises(record, old, new)["issues"]
        lines, line_numbers = [], False
        if args.journal and args.output:
            journal = _journal(args.journal)
            line_numbers = bool(load_guideline(journal)["formatting"].get("line_numbers"))
            folder = os.path.dirname(os.path.abspath(args.output))
            warnings.simplefilter("ignore", FigureSpecWarning)
            pdf = generate_pdf(new, journal, new.get("figures"), folder, line_log=lines)
        quotes = letter_quotes(record, old, new, lines, line_numbers)
    if args.output and args.output.lower().endswith(".docx"):
        write_response_letter(record, args.output, quotes, os.path.basename(pdf))
    else:
        letter = generate_response_letter(record, quotes=quotes, pdf_name=os.path.basename(pdf))
        if args.output:
            _write_text(args.output, letter)
        else:
            print(letter)
    if args.output:
        print(f"Response letter saved to: {args.output}")
    if pdf:
        print(f"Revised manuscript with the pages and lines it refers to: {pdf}")
    for issue in issues:
        _warn(f"{issue['reviewer']}, comment {issue['number']}: {issue['message']}")
    pending = [c.get("id") for c in record["comments"] if c.get("status") != "addressed"]
    if pending:
        _warn(f"{len(pending)} comment(s) not addressed yet: #{', #'.join(map(str, pending))}")
    return EXIT_ERROR if args.strict and (pending or issues) else EXIT_OK


def cmd_revision_check(args) -> int:
    """Compare what the responses promise with the changes between both versions."""
    from utils.revision_changes import check_promises, stale_cross_references

    record = _load_record(args.record)
    old, new = _both_versions(args)
    result = check_promises(record, old, new)
    result["stale_references"] = stale_cross_references(old, new)
    result["ok"] = not (result["issues"] or result["stale_references"])
    if args.json:
        _print_json(result)
    else:
        for issue in result["issues"]:
            print(f"  [WARNING] {issue['reviewer']}, comment {issue['number']}: {issue['message']}")
        for finding in result["stale_references"]:
            print(f"  [WARNING] {finding['message']}")
        if result["ok"]:
            print("  Every place, quotation, citation and value named in the responses was found.")
        if result["unnamed"]:
            places = Counter(
                f"{c['where'].split(', row')[0]} ({c['kind']})" for c in result["unnamed"]
            )
            print("Changes that no response names (information):")
            for place, count in places.items():
                print(f"  - {place}" + (f" x{count}" if count > 1 else ""))
    return EXIT_ERROR if args.strict and not result["ok"] else EXIT_OK


def cmd_revision_markup(args) -> int:
    """Export the revised paper with its differences from the submitted one marked."""
    from utils.tracked_docx import marked_manuscript

    journal = _journal(args.journal)
    old, new = _both_versions(args)
    try:
        result = marked_manuscript(old, new, journal, args.output_dir, args.author, args.format)
    except (FileNotFoundError, RuntimeError) as e:
        raise CLIError(str(e)) from None
    if (load_guideline(journal).get("manuscript_structure") or {}).get("anonymous_review"):
        _warn(f"{journal} reviews anonymously and the marked copy names the authors")
    if args.json:
        _print_json(result)
        return EXIT_OK
    if "docx" in result:
        print(
            f"  docx  {result['docx']} ({result['insertions']} insertions, "
            f"{result['deletions']} deletions, {result['format_changes']} format changes)"
        )
    if "tex" in result:
        print(f"  tex   {result['tex']}")
    return EXIT_OK


def cmd_revision_diff(args) -> int:
    """Compare the original and revised paper_content (word-level)."""
    from utils.revision_tracker import track_changes

    result = track_changes(_load_paper(args.old), _load_paper(args.new))
    if args.json:
        _print_json(result)
        return EXIT_OK
    print(f"Added words:   {result['added_words']}")
    print(f"Removed words: {result['removed_words']}")
    print(f"Net change:    {result['net_change']:+d}")
    print(f"Similarity:    {result['similarity']:.1%}")
    if result["sections_changed"]:
        print("Sections changed: " + "; ".join(result["sections_changed"]))
    if result.get("fields_changed"):
        print("Other fields changed: " + "; ".join(result["fields_changed"]))
    for t in result.get("tables_changed", []):
        detail = f" {t.get('cells_changed', 0)} cell(s)" if t["change"] == "modified" else ""
        detail += f" (was Table {t['was']})" if "was" in t else ""
        print(f"  Table {t['table']}: {t['change']}{detail}")
    if result.get("references_added") or result.get("references_removed"):
        print(
            f"References: +{len(result.get('references_added', []))} "
            f"-{len(result.get('references_removed', []))}"
        )
    return EXIT_OK


def cmd_sources(args) -> int:
    """Search the data-source catalogue by topic, or list it by field."""
    from utils.data_sources import (
        general_repositories,
        list_fields,
        list_sources,
        suggest_sources,
    )

    if args.list_fields:
        fields = list_fields()
        if args.json:
            _print_json(fields)
        else:
            for f in fields:
                print(f"{f['field']:<30} {f['count']:>3}  {f['description']}")
        return EXIT_OK
    try:
        if args.topic:
            sources = suggest_sources(args.topic, field=args.field, limit=args.limit)
        elif args.field or args.all:
            sources = list_sources(args.field)
            if args.limit is not None:
                sources = sources[: args.limit]
        else:
            raise CLIError("Give --topic and/or --field (or --all, --list-fields)")
    except ValueError as e:
        raise CLIError(str(e)) from e
    if args.json:
        _print_json(sources)
        return EXIT_OK
    if not sources:
        print("No matching data sources found in the catalogue. Search these repositories:")
        for r in general_repositories():
            print(f"  - {r['name']}: {r['url']} ({r['note']})")
        return EXIT_OK
    for s in sources:
        score = f" (relevance: {s['relevance_score']})" if "relevance_score" in s else ""
        print(f"\n[{s.get('key', '?')}] {s['name']}{score}")
        print(f"  URL: {s['url']}")
        note = f" ({s['access_note']})" if s.get("access_note") else ""
        print(f"  Access: {s['access']}{note} | License: {s.get('license', '?')}")
        print(f"  Fields: {', '.join(s.get('fields', []))}")
        if s.get("citation_doi"):
            print(f"  Cite: https://doi.org/{s['citation_doi']}")
        desc = s["description"]
        print(f"  {desc[:120]}{'...' if len(desc) > 120 else ''}")
    return EXIT_OK


def _indexed_journals(journals: list, args) -> list:
    """The *journals* that --q1 and --index keep."""
    if args.q1:
        journals = [j for j in journals if j.get("sjr_quartile") == "Q1"]
    if args.index == "KCI":
        return [j for j in journals if j.get("kci")]
    if args.index:
        wanted = ("SCI", "SCIE") if args.index == "SCI+SCIE" else (args.index,)
        return [j for j in journals if j.get("wos_index") in wanted]
    return journals


def _add_index_options(p) -> None:
    p.add_argument(
        "--q1",
        action="store_true",
        help="Only journals whose best SJR quartile (latest recorded year) is Q1",
    )
    p.add_argument(
        "--index",
        choices=["SCI", "SCIE", "SCI+SCIE", "ESCI", "KCI"],
        help="Only journals in this index (SCI+SCIE: either Web of Science citation index)",
    )


def cmd_journals(args) -> int:
    """List supported journals."""
    skipped = []
    journals = list_journals(skipped=skipped)
    for item in skipped:
        _warn(f"skipped journal '{item['key']}': {item['error']}")
    journals = _indexed_journals(journals, args)
    kiise = getattr(args, "kiise", None)
    if kiise:
        journals = [j for j in journals if j.get("kiise_grade") == kiise]
    if args.json:
        _print_json(journals)
        return EXIT_OK
    for j in journals:
        kci = " ".join(t for t in ("KCI", j.get("kci_level")) if t) if j.get("kci") else None
        tags = [t for t in (j.get("wos_index"), kci) if t]
        if j.get("venue_type") == "conference":
            tags.insert(0, "conference")
        if j.get("kiise_grade"):
            tags.append(f"KIISE {j['kiise_grade']}")
        if j.get("sjr_quartile"):
            tags.append(f"SJR {j['sjr_year']} {j['sjr_quartile']}")
        tag = f"  [{', '.join(tags)}]" if tags else ""
        print(f"  {j['key']:<20} {j['name']} ({j['publisher']}){tag}")
    if not journals:
        print("  (no journal matches)")
    return EXIT_OK


def _add_step_output_options(p) -> None:
    g = p.add_argument_group("step outputs (only those of the current step are accepted)")
    g.add_argument("--outputs", help='JSON object of outputs, e.g. {"references": [...]}')
    g.add_argument(
        "--references", help="Step 1: references (.json list, paper JSON, .bib or text file)"
    )
    g.add_argument("--design", help="Step 2: research_design JSON object")
    g.add_argument("--code-outputs", help="Step 3: code_outputs JSON object")
    g.add_argument(
        "--figures",
        "-f",
        nargs="+",
        help="Step 3: figure_paths (files, comma lists, globs or a folder)",
    )
    g.add_argument("--analysis", help="Step 4: analysis_results JSON object")
    g.add_argument("--paper", "-p", help="Step 5: paper_content JSON file")
    p.add_argument("--note", "-n", help="Note for this step (e.g. the user's approval)")


def _add_figures_option(p) -> None:
    p.add_argument(
        "--figures",
        "-f",
        nargs="+",
        help="Figure files: paths, comma lists, globs (quoted) or a folder "
        "(default with -r: the run's figure_paths, else paper_content['figures'])",
    )


def _add_blind_option(p) -> None:
    p.add_argument(
        "--blind",
        action="store_true",
        help="Also write a copy for anonymous review to the 'review' subfolder: no authors, "
        "affiliations, acknowledgments, funding or CRediT; names left in the text are reported",
    )


def build_parser() -> argparse.ArgumentParser:
    from utils.evidence_bundle import DEFAULT_BUNDLE_LIMIT_MIB
    from utils.evidence_diff import DEFAULT_MAX_DIFFERENCES

    parser = argparse.ArgumentParser(
        prog="paperfactory",
        description="PaperFactory — AI Research Paper Agent for Civil Engineering",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--debug", action="store_true", help="Show tracebacks for unexpected errors"
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    def add(name, func, help_text, paper=False, journal=False, json_flag=False, parent=sub):
        p = parent.add_parser(name, help=help_text, description=help_text)
        if paper:
            src = p.add_mutually_exclusive_group(required=True)
            src.add_argument("--paper", "-p", help="paper_content JSON file")
            src.add_argument(
                "--run-id",
                "-r",
                help="Use the paper_content, figures and journal stored in this pipeline run",
            )
        if journal:
            p.add_argument(
                "--journal", "-j", help="Journal key (see 'journals'; default with -r: the run's)"
            )
        if json_flag:
            p.add_argument("--json", action="store_true", help="Machine-readable JSON output")
        p.set_defaults(func=func)
        return p

    verify = add(
        "verify-bundle",
        cmd_verify_bundle,
        "Recheck a PaperFactory evidence ZIP offline",
        json_flag=True,
    )
    verify.add_argument("archive", metavar="FILE.zip", help="Evidence ZIP to recheck")
    verify.add_argument(
        "--strict",
        action="store_true",
        help="Also require the recomputed claims to pass check-evidence --strict",
    )
    compare = add(
        "compare-bundles",
        cmd_compare_bundles,
        "Compare registered claims and their evidence across two revisions",
        json_flag=True,
    )
    compare.add_argument("before", metavar="BEFORE.zip", help="Earlier evidence ZIP")
    compare.add_argument("after", metavar="AFTER.zip", help="Revised evidence ZIP")
    compare.add_argument(
        "--claims-only",
        action="store_true",
        help="Show changed claims and their fields, with a count for positional differences",
    )
    compare.add_argument(
        "--fail-on-change", action="store_true", help="Exit 1 for revision differences"
    )
    for command in (verify, compare):
        command.add_argument(
            "--max-differences",
            type=int,
            default=DEFAULT_MAX_DIFFERENCES,
            metavar="N",
            help="Maximum number of JSON field differences to return (default: %(default)s)",
        )
        command.add_argument(
            "--max-mib",
            type=int,
            default=DEFAULT_BUNDLE_LIMIT_MIB,
            help="Maximum uncompressed size per ZIP in MiB (default: %(default)s)",
        )

    p = add("check-evidence", cmd_check_evidence, "Review claim evidence", paper=True)
    evidence_format = p.add_mutually_exclusive_group()
    evidence_format.add_argument("--json", action="store_true", help="Machine-readable JSON output")
    evidence_format.add_argument(
        "--html", action="store_true", help="Standalone HTML report on stdout"
    )
    p.add_argument("--bundle", metavar="FILE.zip", help="Save a recheckable evidence ZIP")
    p.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 for missing claims, broken evidence or a reviewer-requested revision",
    )
    p = add(
        "check-numbers",
        cmd_check_numbers,
        "Check that abstract, text, table and test numbers agree",
        paper=True,
        json_flag=True,
    )
    p.add_argument(
        "--results",
        nargs="+",
        metavar="FILE",
        help="JSON or CSV result files in the manuscript folder: count the numbers with a saved "
        "source and propose claims for them",
    )
    p.add_argument("--output", "-o", metavar="claims.json", help="Write the proposed claims")
    p.add_argument("--strict", action="store_true", help="Exit 1 if there are warnings")
    add(
        "assign-claim-ids",
        cmd_assign_claim_ids,
        "Write a manuscript with persistent claim IDs to stdout",
        paper=True,
    )
    p = add(
        "record-source-review",
        cmd_record_source_review,
        "Write a reviewed manuscript to stdout",
        paper=True,
    )
    p.add_argument("--claim", type=int, required=True, help="Claim number (starting at 1)")
    p.add_argument(
        "--evidence",
        type=int,
        required=True,
        help="Evidence number within the claim (starting at 1)",
    )
    p.add_argument("--decision", choices=["supports", "needs_revision"], required=True)
    p.add_argument("--reviewer", required=True)
    p.add_argument(
        "--note",
        required=True,
        help="Explain how the cited passage supports or conflicts with the claim",
    )

    p = add("new", cmd_new, "Start a new paper pipeline (saved immediately)", json_flag=True)
    p.add_argument("--topic", "-t", required=True, help="Research topic")
    p.add_argument("--journal", "-j", required=True, help="Target journal key")

    p = add("status", cmd_status, "Show pipeline status and quality gate", json_flag=True)
    p.add_argument("--run-id", "-r", help="Specific run ID (default: most recent)")

    p = add("resume", cmd_resume, "Show where to continue a pipeline")
    p.add_argument("--run-id", "-r", help="Run ID (default: most recent)")

    add("runs", cmd_runs, "List saved pipeline runs", json_flag=True)

    step = sub.add_parser(
        "step",
        help="Complete, save, revert or annotate a pipeline step",
        description="Record pipeline progress. Output keywords per step: "
        + "; ".join(f"{k}: {', '.join(v)}" for k, v in STEP_OUTPUTS.items()),
    )
    step_sub = step.add_subparsers(dest="step_command", metavar="<action>", required=True)

    p = add(
        "complete",
        cmd_step_complete,
        "Store the current step's outputs, mark it complete and advance",
        json_flag=True,
        parent=step_sub,
    )
    p.add_argument("--run-id", "-r", required=True, help="Run ID (see 'runs')")
    _add_step_output_options(p)
    p.add_argument(
        "--strict", action="store_true", help="Refuse to complete if the quality gate fails"
    )

    p = add(
        "save",
        cmd_step_save,
        "Store outputs of the current step without completing it",
        parent=step_sub,
    )
    p.add_argument("--run-id", "-r", required=True, help="Run ID (see 'runs')")
    _add_step_output_options(p)

    p = add(
        "revert",
        cmd_step_revert,
        "Return to an earlier step (its outputs and later ones are discarded)",
        parent=step_sub,
    )
    p.add_argument("--run-id", "-r", required=True, help="Run ID (see 'runs')")
    p.add_argument("--to", required=True, choices=[s.value for s in WORK_STEPS])
    p.add_argument("--note", "-n", help="Why the step is redone")

    p = add("note", cmd_step_note, "Attach a note to a step", parent=step_sub)
    p.add_argument("--run-id", "-r", required=True, help="Run ID (see 'runs')")
    p.add_argument("text", help="Note text")
    p.add_argument(
        "--step", choices=[s.value for s in WORK_STEPS], help="Step (default: current step)"
    )

    p = add("check", cmd_check, "Quality check a paper", paper=True, journal=True, json_flag=True)
    _add_figures_option(p)
    p.add_argument("--strict", action="store_true", help="Exit 1 if any critical check fails")
    p.add_argument(
        "--verify-refs", action="store_true", help="Also verify every reference on Crossref"
    )
    p.add_argument(
        "--compile",
        action="store_true",
        help="Check the page limit on the pages pdflatex sets in the venue's class",
    )

    p = add(
        "review", cmd_review, "AI reviewer simulation", paper=True, journal=True, json_flag=True
    )
    _add_figures_option(p)
    p.add_argument(
        "--strict", action="store_true", help="Exit 1 unless the decision is accept/minor"
    )

    p = add(
        "checklist",
        cmd_checklist,
        "Submission readiness checklist",
        paper=True,
        journal=True,
        json_flag=True,
    )
    _add_figures_option(p)
    p.add_argument("--online", action="store_true", help="Verify references for submission")
    p.add_argument(
        "--strict", action="store_true", help="Require all submission checks and --online"
    )

    p = add(
        "cover-letter",
        cmd_cover_letter,
        "Generate cover letter",
        paper=True,
        journal=True,
        json_flag=True,
    )
    p.add_argument("--editor", "-e", default="Editor-in-Chief", help="Editor name")
    p.add_argument("--output", "-o", help="Output file path")
    p.add_argument("--record", help="Revision record JSON: write the letter of a revised version")

    p = add(
        "export",
        cmd_export,
        "Export to Word / LaTeX / PDF",
        paper=True,
        journal=True,
        json_flag=True,
    )
    p.add_argument(
        "--format",
        nargs="+",
        choices=EXPORT_FORMATS,
        help="Output format(s) (default: the first one the venue accepts, else docx)",
    )
    p.add_argument(
        "--compile",
        action="store_true",
        help="With --format latex: also compile the .tex with pdflatex and count its pages",
    )
    _add_figures_option(p)
    p.add_argument(
        "--output-dir",
        "-o",
        help="Output directory (default: the run folder with -r, else outputs/papers)",
    )
    _add_blind_option(p)
    p.add_argument(
        "--strict",
        action="store_true",
        help="Refuse to export when template placeholders remain or figure files are missing",
    )

    p = add(
        "finalize",
        cmd_finalize,
        "Step 5 gate: check (+Crossref), citations, checklist, review, export, cover letter",
        paper=True,
        journal=True,
        json_flag=True,
    )
    _add_figures_option(p)
    p.add_argument("--online", action="store_true", help="Also verify references on Crossref")
    p.add_argument(
        "--format",
        nargs="+",
        choices=EXPORT_FORMATS,
        help="Export format(s) when every gate passes (default: the first one the venue accepts, "
        "else docx)",
    )
    p.add_argument(
        "--output-dir",
        "-o",
        help="Folder for the exports, cover_letter.txt and submission_report.json/.md "
        "(default: the run folder with -r, else outputs/papers/<title>_<journal>)",
    )
    _add_blind_option(p)
    p.add_argument("--editor", "-e", default="Editor-in-Chief", help="Editor name (cover letter)")
    p.add_argument(
        "--no-export", action="store_true", help="Run the gates and write the report only"
    )
    p.add_argument(
        "--strict-review",
        action="store_true",
        help="Also block on major comments of the simulated review",
    )
    p.add_argument(
        "--strict-evidence",
        action="store_true",
        help="Require registered claims with complete evidence links before export",
    )
    p.add_argument(
        "--complete-step",
        action="store_true",
        help="With -r: mark Step 5 complete when everything passes (after the user's approval)",
    )

    p = add("reformat", cmd_reformat, "Reformat a paper for another journal", paper=True)
    p.add_argument("--from", dest="from_journal", help="Current journal key (default with -r)")
    p.add_argument("--to", dest="to_journal", required=True, help="Target journal key")
    p.add_argument("--output", "-o", help="Write reformatted paper JSON here")

    p = add(
        "venues",
        cmd_venues,
        "After a rejection: what each journal would still need, least work first",
        paper=True,
        json_flag=True,
    )
    p.add_argument("--from", dest="from_journal", help="Current journal key (default with -r)")
    _add_index_options(p)
    p.add_argument("--conferences", action="store_true", help="Compare the conferences instead")
    p.add_argument("--limit", "-n", type=int, help="Show the first N venues")
    _add_figures_option(p)

    p = add(
        "renumber",
        cmd_renumber,
        "Number figures, tables and references in the order of first citation",
        paper=True,
        journal=True,
        json_flag=True,
    )
    p.add_argument(
        "--output",
        "-o",
        required=True,
        help="Write the renumbered paper JSON here; renamed figure copies go to <name>_figures",
    )
    p.add_argument(
        "--old",
        help="Submitted paper JSON: first correct unchanged sentences that cite a section, "
        "figure or table by its former number",
    )
    _add_figures_option(p)

    p = add(
        "validate-refs",
        cmd_validate_refs,
        "Validate references against journal rules",
        paper=True,
        journal=True,
        json_flag=True,
    )
    p.add_argument(
        "--strict", action="store_true", help="Exit 1 on any error or duplicate (not on warnings)"
    )
    p.add_argument(
        "--no-style",
        action="store_true",
        help="Skip the journal-format checks (author format, order of elements, list order)",
    )

    p = add(
        "verify-refs",
        cmd_verify_refs,
        "Verify references exist on Crossref (DOI, title, author, year)",
        paper=True,
        journal=True,
        json_flag=True,
    )
    p.add_argument("--strict", action="store_true", help="Exit 1 unless every ref is verified")
    p.add_argument(
        "--fix",
        action="store_true",
        help="Rewrite failing references whose title and first author name one registered paper, "
        "in the format of --journal, and save the paper to --output",
    )
    p.add_argument("--output", "-o", help="With --fix: write the corrected paper JSON here")
    p.add_argument("--offline", action="store_true", help="Use cached Crossref records only")
    p.add_argument("--no-search", action="store_true", help="Don't search DOIs for refs without")
    p.add_argument("--cache-dir", help="Crossref cache directory (default ~/.cache/paperfactory)")

    p = add(
        "check-citations",
        cmd_check_citations,
        "Check in-text citations and figure/table references",
        paper=True,
        journal=True,
        json_flag=True,
    )
    _add_figures_option(p)
    p.add_argument("--strict", action="store_true", help="Exit 1 on any critical issue")

    p = add(
        "find-refs",
        cmd_find_refs,
        "Find papers on a topic, or papers a reference list leaves out (OpenAlex + Crossref). "
        "Sends the topic, or the DOIs of the list, to OpenAlex and Crossref",
        json_flag=True,
    )
    p.add_argument("topic", nargs="?", help="Research topic in English")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--paper", "-p", help="Paper JSON, .bib or text list to extend")
    source.add_argument("--run-id", "-r", help="Extend the references of this run")
    source.add_argument("--doi", nargs="+", help="DOIs of known papers to start from")
    p.add_argument("--journal", "-j", help="Reference format (default with -r: the run's)")
    p.add_argument("--limit", "-n", type=int, default=25, help="Papers, 1-50 (default 25)")
    p.add_argument(
        "--output", "-o", help="JSON for 'step save --references', 'verify-refs -p' and the like"
    )

    p = add("ref-from-doi", cmd_ref_from_doi, "Format reference(s) from DOI(s) via Crossref")
    p.add_argument("doi", nargs="+", help="One or more DOIs")
    p.add_argument("--journal", "-j", help="Use the journal's reference system")
    p.add_argument("--style", "-s", choices=["numbered", "author_date", "apa"])
    p.add_argument("--index", "-n", type=int, default=1, help="Number of the first reference")

    p = add(
        "analytics",
        cmd_analytics,
        "Paper readability, statistics and reference profile",
        paper=True,
        journal=True,
        json_flag=True,
    )
    p.add_argument("--verbose", "-v", action="store_true", help="Show detailed breakdown")

    p = add(
        "abstract",
        cmd_abstract,
        "Generate or improve abstract (journal word limit with -j)",
        paper=True,
        journal=True,
        json_flag=True,
    )
    p.add_argument("--generate", "-g", action="store_true", help="Generate new abstract")
    p.add_argument(
        "--max-words",
        "-m",
        type=int,
        help=f"Max words (default: the journal's limit with -j, else {DEFAULT_ABSTRACT_WORDS})",
    )
    p.add_argument(
        "--output", "-o", help="With --generate: write the paper JSON with the new abstract here"
    )

    p = add("import-bib", cmd_import_bib, "Import BibTeX references", json_flag=True)
    p.add_argument("--bib", "-b", required=True, help="Path to .bib file")
    p.add_argument("--output", "-o", help='Save as JSON ({"references": [...]})')
    p.add_argument("--into", help="Write the references into this paper JSON (in place)")
    p.add_argument(
        "--journal", "-j", help="Format the references in this journal's style (and list order)"
    )

    p = add(
        "convert-refs",
        cmd_convert_refs,
        "Convert citation style",
        paper=True,
        json_flag=True,
    )
    p.add_argument(
        "--style",
        "-s",
        required=True,
        help="numbered, author_date or apa (generic, order kept), or a journal key "
        "(asce_jse, jweia, ...) for that journal's exact format and list order",
    )
    p.add_argument(
        "--journal", "-j", help="Journal the paper is written for (finds superscript citations)"
    )
    p.add_argument(
        "--markup", action="store_true", help="Mark italic/bold parts with *...*/**...**"
    )
    p.add_argument(
        "--sentence-case",
        action="store_true",
        help="Put titles in Title Case or ALL CAPS into sentence case (changes are listed)",
    )
    p.add_argument("--output", "-o", help="Write the paper JSON with converted references here")

    p = add("templates", cmd_templates, "List or generate from templates", json_flag=True)
    p.add_argument("--generate", "-g", help="Template key to generate from")
    p.add_argument("--topic", "-t", help="Research topic for skeleton")
    p.add_argument("--journal", "-j", help="Target journal key")
    p.add_argument("--output", "-o", help="Output JSON path")

    rev = sub.add_parser(
        "revision",
        help="Response-to-reviewers workflow (init, status, address, check, letter, markup, diff)",
        description="Track reviewer comments and write the response letter.",
    )
    rev_sub = rev.add_subparsers(dest="revision_command", metavar="<action>", required=True)
    record_help = "Revision record JSON (default: revision_record.json)"

    p = add(
        "init",
        cmd_revision_init,
        "Create a revision record from reviewer comments",
        paper=True,
        parent=rev_sub,
    )
    p.add_argument(
        "--comments", "-c", required=True, help="JSON list of {reviewer, comment, section, type}"
    )
    p.add_argument("--record", default="revision_record.json", help=record_help)
    p.add_argument("--force", action="store_true", help="Overwrite an existing record")

    p = add("status", cmd_revision_status, "Show pending comments", json_flag=True, parent=rev_sub)
    p.add_argument("--record", default="revision_record.json", help=record_help)

    p = add("address", cmd_revision_address, "Respond to one comment", parent=rev_sub)
    p.add_argument("--record", default="revision_record.json", help=record_help)
    p.add_argument("--id", required=True, type=int, help="Comment id (see 'revision status')")
    p.add_argument("--response", help="Response to the reviewer")
    p.add_argument("--response-file", help="Read the response from a text file")
    p.add_argument("--changes", help="Changes made to the manuscript")
    p.add_argument("--changes-file", help="Read the changes from a text file")

    def add_versions(p, new_required=True):
        p.add_argument("--record", default="revision_record.json", help=record_help)
        p.add_argument(
            "--old", help="Submitted paper JSON (default: the copy 'revision init' kept)"
        )
        p.add_argument("--new", required=new_required, help="Revised paper JSON")

    p = add("letter", cmd_revision_letter, "Write the response letter", parent=rev_sub)
    add_versions(p, new_required=False)
    p.add_argument(
        "--journal", "-j", help="With --new and -o: also write the PDF and cite its pages and lines"
    )
    p.add_argument("--output", "-o", help="Output file (.docx: Word, otherwise text)")
    p.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 if a comment is pending or, with --new, a promise is not kept",
    )

    p = add(
        "check",
        cmd_revision_check,
        "Check that the revised paper holds what the responses promise",
        json_flag=True,
        parent=rev_sub,
    )
    add_versions(p)
    p.add_argument("--strict", action="store_true", help="Exit 1 on any finding")

    p = add(
        "markup",
        cmd_revision_markup,
        "Export the revised paper with tracked changes (Word) or latexdiff",
        json_flag=True,
        parent=rev_sub,
    )
    add_versions(p)
    p.add_argument("--journal", "-j", required=True, help="Journal key (see 'journals')")
    p.add_argument("--author", help="Name on the changes (default: the corresponding author)")
    p.add_argument(
        "--format",
        nargs="+",
        choices=["docx", "latex"],
        default=["docx"],
        help="Output format(s) (default: docx; latex needs latexdiff)",
    )
    p.add_argument("--output-dir", "-o", help="Output directory (default: outputs/papers)")

    p = add(
        "diff",
        cmd_revision_diff,
        "Compare original and revised paper",
        json_flag=True,
        parent=rev_sub,
    )
    p.add_argument("--old", required=True, help="Original paper_content JSON")
    p.add_argument("--new", required=True, help="Revised paper_content JSON")

    p = add(
        "sources", cmd_sources, "Search or list the public data-source catalogue", json_flag=True
    )
    p.add_argument("--topic", "-t", help="Research topic in English (ranked by keyword relevance)")
    p.add_argument(
        "--field",
        help="Field, e.g. structural_engineering, construction_automation, building_materials, "
        "structural_reliability, building_engineering, wind_engineering (see --list-fields)",
    )
    p.add_argument("--all", action="store_true", help="List the whole catalogue")
    p.add_argument("--limit", "-n", type=int, help="Show at most N sources")
    p.add_argument(
        "--list-fields", action="store_true", help="List the valid field names with counts"
    )

    p = add("journals", cmd_journals, "List supported journals", json_flag=True)
    _add_index_options(p)
    p.add_argument(
        "--kiise",
        choices=["S", "A"],
        help="Only venues of this grade in the KIISE list of excellent SW conferences",
    )

    return parser


def main(argv: list | None = None) -> int:
    _configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return EXIT_OK
    default_format = warnings.formatwarning
    warnings.formatwarning = lambda message, *_args, **_kwargs: f"Warning: {message}\n"
    try:
        return args.func(args)
    except CLIError as e:
        print(f"Error: {e}", file=sys.stderr)
        return EXIT_ERROR
    except (OSError, UnicodeError, GuidelineError, PaperFileError) as e:
        if args.debug:
            traceback.print_exc()
        if isinstance(e, OSError) and e.strerror and e.filename:
            detail = f"{e.strerror}: {e.filename}"
        else:
            detail = f"{type(e).__name__}: {e}" if isinstance(e, UnicodeError) else str(e)
        print(f"Error: {detail}", file=sys.stderr)
        return EXIT_ERROR
    finally:
        warnings.formatwarning = default_format


if __name__ == "__main__":
    sys.exit(main())
