"""Pipeline orchestrator for PaperFactory.

Manages the 5-step paper generation pipeline with state persistence,
allowing pause/resume, step-by-step execution and stepping back to an
earlier step (e.g. returning from Result Analysis to Code Execution when
results contradict the hypothesis).

A run lives in ``<runs dir>/<run_id>/pipeline_state.json``; the run's id *is*
the name of that folder, so a runs folder can be moved, synced or mounted
elsewhere and resumed from there.
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import json
import os
import tempfile
import warnings
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum

from utils.guidelines import PROJECT_ROOT, resolve_journal_key

RUNS_DIR_ENV = "PAPERFACTORY_RUNS_DIR"
DEFAULT_RUNS_DIR = os.path.join(PROJECT_ROOT, "outputs", "papers")
STATE_FILENAME = "pipeline_state.json"


def get_runs_dir() -> str:
    """Return the absolute directory that holds pipeline runs (env override or default)."""
    return os.path.abspath(os.environ.get(RUNS_DIR_ENV) or DEFAULT_RUNS_DIR)


class PipelineStep(str, Enum):
    LITERATURE_REVIEW = "literature_review"
    RESEARCH_DESIGN = "research_design"
    CODE_EXECUTION = "code_execution"
    RESULT_ANALYSIS = "result_analysis"
    PAPER_WRITING = "paper_writing"
    COMPLETE = "complete"


STEP_ORDER = [
    PipelineStep.LITERATURE_REVIEW,
    PipelineStep.RESEARCH_DESIGN,
    PipelineStep.CODE_EXECUTION,
    PipelineStep.RESULT_ANALYSIS,
    PipelineStep.PAPER_WRITING,
    PipelineStep.COMPLETE,
]

#: The five working steps (everything except the terminal COMPLETE marker).
WORK_STEPS = STEP_ORDER[:-1]

STEP_DESCRIPTIONS = {
    PipelineStep.LITERATURE_REVIEW: "Search and collect 15+ real papers with DOIs",
    PipelineStep.RESEARCH_DESIGN: "Design hypothesis, methodology, figure/table plans",
    PipelineStep.CODE_EXECUTION: "Write and execute Python research code, generate figures",
    PipelineStep.RESULT_ANALYSIS: "Statistical analysis, comparison with prior work",
    PipelineStep.PAPER_WRITING: "Assemble manuscript, validate references, export",
}

# State fields populated by each step; cleared when the pipeline is reverted past it.
_STEP_FIELDS = {
    PipelineStep.LITERATURE_REVIEW: {"references": list},
    PipelineStep.RESEARCH_DESIGN: {"research_design": dict},
    PipelineStep.CODE_EXECUTION: {"code_outputs": dict, "figure_paths": list},
    PipelineStep.RESULT_ANALYSIS: {"analysis_results": dict},
    PipelineStep.PAPER_WRITING: {"paper_content": dict},
}

#: Output keyword names accepted by ``complete_step()`` / ``update_outputs()`` per step.
STEP_OUTPUTS = {step.value: tuple(fields) for step, fields in _STEP_FIELDS.items()}

_LIST_FIELDS = ("references", "figure_paths", "steps_completed")
_DICT_FIELDS = (
    "research_design",
    "code_outputs",
    "analysis_results",
    "paper_content",
    "step_notes",
)
_STR_FIELDS = ("created_at", "updated_at", "run_id", "output_dir")


class StepGateError(ValueError):
    """Raised by ``complete_step(strict=True)`` when the step's quality gate fails.

    ``warnings`` holds the individual gate messages.  Nothing is changed or saved.
    """

    def __init__(self, step: str, gate_warnings: list[str]):
        self.step = step
        self.warnings = list(gate_warnings)
        detail = "; ".join(self.warnings)
        super().__init__(f"Step '{step}' does not meet its quality gate: {detail}")


def _new_run_id(runs_dir: str) -> str:
    base = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_id, n = base, 2
    while os.path.exists(os.path.join(runs_dir, run_id)):
        run_id = f"{base}_{n}"
        n += 1
    return run_id


def _reserve_run_dir(runs_dir: str) -> tuple[str, str]:
    """Create a fresh run folder atomically and return ``(run_id, path)``.

    ``os.mkdir`` fails if the folder already exists, so two pipelines created in
    the same second (even in different processes) never share a folder.
    """
    os.makedirs(runs_dir, exist_ok=True)
    base = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_id, n = base, 2
    while True:
        path = os.path.join(runs_dir, run_id)
        try:
            os.mkdir(path)
        except FileExistsError:
            run_id = f"{base}_{n}"
            n += 1
            continue
        return run_id, path


def _coerce_state_data(data: dict, path: str) -> dict:
    """Validate the field types of a loaded state dict (``None`` -> default)."""
    for name in ("topic", "journal_key"):
        value = data.get(name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Invalid pipeline state {path}: '{name}' must be a non-empty string")
    for name in _LIST_FIELDS:
        value = data.get(name)
        if value is None:
            data[name] = []
        elif isinstance(value, (list, tuple)):
            data[name] = list(value)
        else:
            raise ValueError(
                f"Invalid pipeline state {path}: '{name}' must be a list, "
                f"got {type(value).__name__}"
            )
    for name in _DICT_FIELDS:
        value = data.get(name)
        if value is None:
            data[name] = {}
        elif not isinstance(value, dict):
            raise ValueError(
                f"Invalid pipeline state {path}: '{name}' must be an object, "
                f"got {type(value).__name__}"
            )
    for name in _STR_FIELDS:
        value = data.get(name)
        if value is None:
            data[name] = ""
        elif not isinstance(value, str):
            raise ValueError(f"Invalid pipeline state {path}: '{name}' must be a string")
    if not all(isinstance(s, str) for s in data["steps_completed"]):
        raise ValueError(f"Invalid pipeline state {path}: 'steps_completed' must list step names")
    data["step_notes"] = {str(k): str(v) for k, v in data["step_notes"].items() if v is not None}
    step = data.get("current_step")
    try:
        data["current_step"] = PipelineStep(step if step is not None else "literature_review")
    except ValueError:
        valid = ", ".join(s.value for s in STEP_ORDER)
        raise ValueError(
            f"Invalid pipeline state {path}: unknown current_step {step!r} (valid: {valid})"
        ) from None
    return data


@dataclass
class PipelineState:
    """Persistent state for a paper generation pipeline run."""

    topic: str
    journal_key: str
    current_step: PipelineStep = PipelineStep.LITERATURE_REVIEW
    created_at: str = ""
    updated_at: str = ""
    run_id: str = ""
    output_dir: str = ""

    # Step outputs
    references: list = field(default_factory=list)
    research_design: dict = field(default_factory=dict)
    code_outputs: dict = field(default_factory=dict)
    analysis_results: dict = field(default_factory=dict)
    paper_content: dict = field(default_factory=dict)
    figure_paths: list = field(default_factory=list)

    # Step status
    steps_completed: list = field(default_factory=list)
    step_notes: dict = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.current_step, PipelineStep):
            self.current_step = PipelineStep(self.current_step)
        now = datetime.now().isoformat()
        if not self.created_at:
            self.created_at = now
        if not self.updated_at:
            self.updated_at = self.created_at
        if not self.run_id:
            self.run_id = _new_run_id(get_runs_dir())
        if not self.output_dir:
            self.output_dir = os.path.join(get_runs_dir(), self.run_id)

    @property
    def state_path(self) -> str:
        return os.path.join(self.output_dir, STATE_FILENAME)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["current_step"] = self.current_step.value
        return data

    def save(self, path: str = None) -> str:
        """Save state to JSON atomically (write to a temp file, then rename)."""
        if path is None:
            path = self.state_path
        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=directory, prefix=".state-", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self.to_dict(), f, indent=2, ensure_ascii=False, default=str)
            os.replace(tmp, path)
        except BaseException:
            if os.path.exists(tmp):
                os.remove(tmp)
            raise
        return path

    @classmethod
    def load(cls, path: str) -> PipelineState:
        """Load state from JSON, ignoring unknown keys from newer/older versions.

        The state is re-based on the folder it was loaded from: ``output_dir`` is
        that folder (the stored path is informational only, so a moved or
        re-mounted runs folder keeps working) and, for a ``pipeline_state.json``
        file, ``run_id`` is the folder name.

        Raises
        ------
        ValueError
            If the file is not valid JSON, not a pipeline state, or a field has
            the wrong type (``json.JSONDecodeError`` and ``UnicodeDecodeError``
            are ``ValueError`` subclasses).
        """
        with open(path, encoding="utf-8-sig") as f:
            data = json.load(f)
        if not isinstance(data, dict) or "topic" not in data or "journal_key" not in data:
            raise ValueError(f"Not a valid pipeline state file: {path}")
        known = {f.name for f in dataclasses.fields(cls)}
        data = _coerce_state_data({k: v for k, v in data.items() if k in known}, path)
        folder = os.path.dirname(os.path.abspath(path))
        data["output_dir"] = folder
        if os.path.basename(path) == STATE_FILENAME or not data["run_id"]:
            data["run_id"] = os.path.basename(folder)
        return cls(**data)


class PaperPipeline:
    """Orchestrates the 5-step paper generation pipeline.

    Usage
    -----
    pipeline = PaperPipeline("ML wind pressure prediction", "jweia")  # saved immediately
    run_id = pipeline.state.run_id                       # keep it to resume this run later
    pipeline.complete_step(references=[...], note="...")  # store outputs and advance
    pipeline = PaperPipeline.resume(run_id=run_id)        # e.g. in a later session
    pipeline.revert_to(PipelineStep.CODE_EXECUTION)       # step back when results need rework

    Output keywords per step (see :data:`STEP_OUTPUTS`)::

        literature_review  references=[...]
        research_design    research_design={...}
        code_execution     code_outputs={...}, figure_paths=[...]
        result_analysis    analysis_results={...}
        paper_writing      paper_content={...}
    """

    def __init__(
        self,
        topic: str = None,
        journal_key: str = None,
        state: PipelineState = None,
        persist: bool = True,
    ):
        """Create a new run from *topic* and *journal_key*, or wrap an existing *state*.

        A new run is saved right away (its folder is reserved atomically), so
        :func:`find_state` / :meth:`resume` find it even before the first step
        is completed.  Pass ``persist=False`` for a throw-away, in-memory run.
        """
        if state:
            self.state = state
        elif topic and journal_key:
            if not str(topic).strip():
                raise ValueError("Topic must not be empty")
            journal = resolve_journal_key(journal_key)
            if persist:
                run_id, output_dir = _reserve_run_dir(get_runs_dir())
                self.state = PipelineState(
                    topic=str(topic).strip(),
                    journal_key=journal,
                    run_id=run_id,
                    output_dir=output_dir,
                )
                self.state.save()
            else:
                self.state = PipelineState(topic=str(topic).strip(), journal_key=journal)
        else:
            raise ValueError("Provide either (topic, journal_key) or state")

    @classmethod
    def resume(
        cls, state_path: str = None, *, run_id: str = None, runs_dir: str = None
    ) -> PaperPipeline:
        """Resume a saved run.

        *state_path* may be a ``pipeline_state.json`` file or a run folder.  Without
        it, the run named *run_id* is looked up in the runs folder, or, when
        *run_id* is omitted too, the most recently saved run.

        Raises
        ------
        FileNotFoundError
            If no matching run exists (instead of a ``TypeError`` on ``None``).
        ValueError
            If the state file is corrupt.
        """
        if state_path is None:
            state_path = find_state(run_id, runs_dir)
            if state_path is None:
                where = runs_dir or get_runs_dir()
                if run_id:
                    raise FileNotFoundError(f"Pipeline run '{run_id}' not found in {where}")
                raise FileNotFoundError(
                    f"No saved pipeline run in {where}. Create one with "
                    "PaperPipeline(topic, journal_key) or 'paperfactory new'."
                )
        elif os.path.isdir(state_path):
            state_path = os.path.join(state_path, STATE_FILENAME)
        state = PipelineState.load(state_path)
        return cls(state=state)

    def show_status(self) -> str:
        """Return a formatted status string."""
        lines = [
            f"Pipeline: {self.state.run_id}",
            f"Topic: {self.state.topic}",
            f"Journal: {self.state.journal_key}",
            f"Current Step: {self.state.current_step.value}",
            f"Progress: {self.progress:.0%}",
            "",
            "Steps:",
        ]
        for step in WORK_STEPS:
            status = (
                "done"
                if step.value in self.state.steps_completed
                else (">>> CURRENT" if step == self.state.current_step else "pending")
            )
            desc = STEP_DESCRIPTIONS.get(step, "")
            lines.append(f"  [{status:>12}] {step.value}: {desc}")
            note = self.state.step_notes.get(step.value)
            if note:
                lines.append(f"  {'':>14} note: {note}")

        stored = self.outputs_summary()
        if stored:
            lines += ["", "Stored outputs: " + ", ".join(f"{k}={v}" for k, v in stored.items())]
        return "\n".join(lines)

    def outputs_summary(self) -> dict:
        """Return ``{field: size}`` for every non-empty step output (for status displays)."""
        summary = {}
        for fields in _STEP_FIELDS.values():
            for name in fields:
                value = getattr(self.state, name)
                if value:
                    summary[name] = len(value)
        return summary

    # ── Step outputs and gates ───────────────────────────────────────────────

    def _validated_outputs(self, step: PipelineStep, outputs: dict) -> dict:
        """Check *outputs* against the fields *step* may set; return coerced values."""
        allowed = _STEP_FIELDS[step]
        unknown = [name for name in outputs if name not in allowed]
        if unknown:
            hints = []
            for name in unknown:
                owner = next((s.value for s, f in _STEP_FIELDS.items() if name in f), None)
                if owner:
                    hints.append(f"'{name}' belongs to step '{owner}' (use revert_to() to redo it)")
            raise ValueError(
                f"Unknown output(s) for step '{step.value}': {', '.join(sorted(unknown))}. "
                f"Allowed: {', '.join(allowed)}, note" + (f". {'; '.join(hints)}" if hints else "")
            )
        values = {}
        for name, value in outputs.items():
            kind = allowed[name]
            if kind is list and isinstance(value, tuple):
                value = list(value)
            if not isinstance(value, kind):
                raise TypeError(
                    f"Output '{name}' must be a {kind.__name__}, got {type(value).__name__}"
                )
            if name == "figure_paths":
                value = [os.fspath(p) if isinstance(p, os.PathLike) else p for p in value]
            values[name] = value
        return values

    def update_outputs(self, **outputs) -> None:
        """Store outputs of the current step *without* completing it, and save.

        Useful for long steps (e.g. saving the reference list during Step 1 so an
        interrupted session loses nothing).  Fields not passed are kept.
        """
        step = self.state.current_step
        if step == PipelineStep.COMPLETE:
            raise RuntimeError("Pipeline is already complete; use revert_to() to redo a step")
        for name, value in self._validated_outputs(step, outputs).items():
            setattr(self.state, name, value)
        self.state.updated_at = datetime.now().isoformat()
        self.state.save()

    def check_step(self, step=None, outputs: dict = None) -> list[str]:
        """Return the quality-gate warnings for *step* (default: the current step).

        The gates mirror the CLAUDE.md quality criteria: Step 1 at least 15
        references, >= 50 % from the last 5 years; Step 2 a novelty statement and
        at least 6 figure / 3 table plans; Step 3 at least 6 existing figure files;
        Step 4 at least 3 comparisons and 3 limitations; Step 5 the critical
        :func:`utils.quality_checker.check_paper` checks.  *outputs* overrides
        stored values (used to check before storing).
        """
        step = PipelineStep(step) if step is not None else self.state.current_step
        if step == PipelineStep.COMPLETE:
            return []
        values = {name: getattr(self.state, name) for name in _STEP_FIELDS[step]}
        values.update(outputs or {})
        gate = _GATES[step]
        return gate(self, values)

    def complete_step(self, note: str = None, strict: bool = False, **outputs) -> list[str]:
        """Mark the current step as complete, store its outputs and advance.

        Only the fields passed are written; outputs stored earlier (e.g. with
        :meth:`update_outputs`) are kept.  The accepted keywords are listed in
        :data:`STEP_OUTPUTS`.

        Returns
        -------
        list[str]
            Quality-gate warnings for the completed step (empty when it passes).

        Raises
        ------
        RuntimeError
            If the pipeline is already complete.
        ValueError
            If an output keyword does not belong to the current step (the message
            lists the allowed keys), or, with ``strict=True``, if the step's quality
            gate fails (:class:`StepGateError`; nothing is changed or saved).
        TypeError
            If an output has the wrong type (e.g. ``references`` not a list).
        """
        step = self.state.current_step
        if step == PipelineStep.COMPLETE:
            raise RuntimeError("Pipeline is already complete; use revert_to() to redo a step")

        values = self._validated_outputs(step, outputs)
        gate_warnings = self.check_step(step, values)
        if strict and gate_warnings:
            raise StepGateError(step.value, gate_warnings)

        for name, value in values.items():
            setattr(self.state, name, value)
        if step.value not in self.state.steps_completed:
            self.state.steps_completed.append(step.value)
        self.state.updated_at = datetime.now().isoformat()
        if note:
            self.state.step_notes[step.value] = str(note)

        self.advance()
        self.state.save()
        return gate_warnings

    def add_note(self, note: str, step=None, save: bool = True) -> None:
        """Attach *note* to *step* (default: the current step) without advancing."""
        step = PipelineStep(step) if step is not None else self.state.current_step
        if step == PipelineStep.COMPLETE:
            raise ValueError("Notes belong to a working step, not COMPLETE")
        self.state.step_notes[step.value] = str(note)
        self.state.updated_at = datetime.now().isoformat()
        if save:
            self.state.save()

    def advance(self):
        """Move to the next step in the pipeline."""
        current_idx = STEP_ORDER.index(self.state.current_step)
        if current_idx < len(STEP_ORDER) - 1:
            self.state.current_step = STEP_ORDER[current_idx + 1]

    def revert_to(self, step, note: str = None, save: bool = True):
        """Return to an earlier *step*, discarding its outputs and those of later steps.

        Useful when, for example, Step 4 analysis shows the Step 3 code must change.
        """
        step = PipelineStep(step)
        if step == PipelineStep.COMPLETE:
            raise ValueError("Cannot revert to COMPLETE")
        target_idx = STEP_ORDER.index(step)
        if target_idx > STEP_ORDER.index(self.state.current_step):
            raise ValueError(
                f"Cannot revert forward from {self.state.current_step.value} to {step.value}"
            )
        for later in WORK_STEPS[target_idx:]:
            if later.value in self.state.steps_completed:
                self.state.steps_completed.remove(later.value)
            self.state.step_notes.pop(later.value, None)
            for name, factory in _STEP_FIELDS[later].items():
                setattr(self.state, name, factory())
        self.state.current_step = step
        self.state.updated_at = datetime.now().isoformat()
        if note:
            self.state.step_notes[step.value] = note
        if save:
            self.state.save()

    @property
    def is_complete(self) -> bool:
        return self.state.current_step == PipelineStep.COMPLETE

    @property
    def progress(self) -> float:
        """Return progress as a fraction (0.0 to 1.0)."""
        done = {s.value for s in WORK_STEPS} & set(self.state.steps_completed)
        return len(done) / len(WORK_STEPS)

    @property
    def current_step_description(self) -> str:
        return STEP_DESCRIPTIONS.get(self.state.current_step, "Complete")


# ── Quality gates (warnings; complete_step(strict=True) turns them into errors) ──


def _items(value, *keys) -> list:
    """First list found under one of *keys* in a dict (``[]`` if none)."""
    if not isinstance(value, dict):
        return []
    for key in keys:
        item = value.get(key)
        if isinstance(item, (list, tuple)):
            return list(item)
    return []


def _gate_literature(pipeline: PaperPipeline, values: dict) -> list[str]:
    from utils.quality_checker import MIN_RECENT_RATIO, MIN_REFERENCES, RECENT_YEARS
    from utils.reference_utils import extract_year

    refs = values["references"]
    issues = []
    if len(refs) < MIN_REFERENCES:
        issues.append(f"{len(refs)} references (Step 1 needs at least {MIN_REFERENCES})")
    if refs:
        year = _dt.date.today().year
        years = [extract_year(r if isinstance(r, str) else json.dumps(r), year) for r in refs]
        recent = sum(1 for y in years if y is not None and y >= year - RECENT_YEARS)
        if recent / len(refs) < MIN_RECENT_RATIO:
            issues.append(
                f"{recent}/{len(refs)} references from the last {RECENT_YEARS} years "
                f"(needs at least {MIN_RECENT_RATIO:.0%})"
            )
    return issues


def _gate_design(pipeline: PaperPipeline, values: dict) -> list[str]:
    from utils.quality_checker import MIN_FIGURES, MIN_TABLES

    design = values["research_design"]
    if not design:
        return ["No research_design recorded"]
    issues = []
    if not (design.get("novelty") or design.get("novelty_statement")):
        issues.append("research_design has no 'novelty' statement")
    n_fig = len(_items(design, "figures", "figure_plan"))
    if n_fig < MIN_FIGURES:
        issues.append(f"{n_fig} planned figures in research_design['figures'] (min {MIN_FIGURES})")
    n_tab = len(_items(design, "tables", "table_plan"))
    if n_tab < MIN_TABLES:
        issues.append(f"{n_tab} planned tables in research_design['tables'] (min {MIN_TABLES})")
    return issues


def _figure_exists(path) -> bool:
    path = str(path)
    return os.path.exists(path) or os.path.exists(os.path.join(PROJECT_ROOT, path))


def _gate_code(pipeline: PaperPipeline, values: dict) -> list[str]:
    from utils.quality_checker import MIN_FIGURES

    figures = values["figure_paths"]
    issues = []
    if len(figures) < MIN_FIGURES:
        issues.append(f"{len(figures)} figure_paths (Step 3 needs at least {MIN_FIGURES})")
    missing = [str(p) for p in figures if not _figure_exists(p)]
    if missing:
        issues.append(f"figure file(s) not found: {', '.join(missing)}")
    return issues


def _gate_analysis(pipeline: PaperPipeline, values: dict) -> list[str]:
    from utils.quality_checker import MIN_COMPARISONS, MIN_LIMITATIONS

    analysis = values["analysis_results"]
    if not analysis:
        return ["No analysis_results recorded"]
    issues = []
    n_cmp = len(_items(analysis, "comparisons"))
    if n_cmp < MIN_COMPARISONS:
        issues.append(
            f"{n_cmp} comparisons with prior work in analysis_results['comparisons'] "
            f"(min {MIN_COMPARISONS})"
        )
    n_lim = len(_items(analysis, "limitations"))
    if n_lim < MIN_LIMITATIONS:
        issues.append(
            f"{n_lim} limitations in analysis_results['limitations'] (min {MIN_LIMITATIONS})"
        )
    return issues


def _gate_paper(pipeline: PaperPipeline, values: dict) -> list[str]:
    from utils.quality_checker import check_paper

    paper = values["paper_content"]
    if not paper:
        return ["No paper_content recorded"]
    figures = [str(p) for p in pipeline.state.figure_paths] or None
    try:
        result = check_paper(paper, pipeline.state.journal_key, figures=figures)
    except (KeyError, TypeError, ValueError, OSError) as e:
        return [f"check_paper failed: {type(e).__name__}: {e}"]
    return [
        f"check_paper: {c['message']}"
        for c in result["checks"]
        if c.get("severity") == "critical" and not c.get("passed")
    ]


_GATES = {
    PipelineStep.LITERATURE_REVIEW: _gate_literature,
    PipelineStep.RESEARCH_DESIGN: _gate_design,
    PipelineStep.CODE_EXECUTION: _gate_code,
    PipelineStep.RESULT_ANALYSIS: _gate_analysis,
    PipelineStep.PAPER_WRITING: _gate_paper,
}


# ── Run discovery ────────────────────────────────────────────────────────────


def find_state(run_id: str = None, runs_dir: str = None) -> str | None:
    """Return the state file for *run_id*, or the most recent run when omitted."""
    runs_dir = runs_dir or get_runs_dir()
    if run_id:
        path = os.path.join(runs_dir, run_id, STATE_FILENAME)
        return path if os.path.exists(path) else None
    if not os.path.isdir(runs_dir):
        return None
    candidates = []
    for name in os.listdir(runs_dir):
        path = os.path.join(runs_dir, name, STATE_FILENAME)
        if name.startswith("run_") and os.path.exists(path):
            try:
                candidates.append((os.path.getmtime(path), name, path))
            except OSError:  # removed while scanning
                continue
    if not candidates:
        return None
    return max(candidates)[2]


#: Errors that make a single run unreadable (corrupt JSON, wrong types, I/O).
_RUN_ERRORS = (ValueError, TypeError, AttributeError, KeyError, OSError)


def list_runs(runs_dir: str = None, skipped: list | None = None) -> list[dict]:
    """Return a summary of every saved run, newest first.

    A run whose state file cannot be read is skipped instead of aborting the
    listing.  Pass a list as *skipped* to receive ``{"path", "error"}`` entries
    for them; otherwise a :class:`RuntimeWarning` is issued per skipped run.
    """
    runs_dir = runs_dir or get_runs_dir()
    runs = []
    if not os.path.isdir(runs_dir):
        return runs
    for name in os.listdir(runs_dir):
        path = os.path.join(runs_dir, name, STATE_FILENAME)
        if not os.path.exists(path):
            continue
        try:
            p = PaperPipeline.resume(path)
            mtime = os.path.getmtime(path)
        except _RUN_ERRORS as e:
            error = f"{type(e).__name__}: {e}"
            if skipped is not None:
                skipped.append({"path": path, "error": error})
            else:
                warnings.warn(
                    f"Skipping unreadable pipeline run {path}: {error}",
                    RuntimeWarning,
                    stacklevel=2,
                )
            continue
        runs.append(
            {
                "run_id": p.state.run_id,
                "topic": p.state.topic,
                "journal_key": p.state.journal_key,
                "current_step": p.state.current_step.value,
                "progress": p.progress,
                "updated_at": p.state.updated_at,
                "path": path,
                "_mtime": mtime,
            }
        )
    # Timestamps can tie (coarse clocks on Windows); break ties the same way find_state does.
    runs.sort(key=lambda r: (r["updated_at"], r["_mtime"], r["run_id"]), reverse=True)
    for r in runs:
        del r["_mtime"]
    return runs
