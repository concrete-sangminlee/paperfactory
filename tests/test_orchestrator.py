import datetime
import json
import os
import shutil

import pytest

from pipeline.orchestrator import (
    RUNS_DIR_ENV,
    WORK_STEPS,
    PaperPipeline,
    PipelineState,
    PipelineStep,
    StepGateError,
    find_state,
    get_runs_dir,
    list_runs,
)


class TestPipelineState:
    def test_creates_with_defaults(self):
        state = PipelineState(topic="Test topic", journal_key="jweia")
        assert state.current_step == PipelineStep.LITERATURE_REVIEW
        assert state.run_id.startswith("run_")
        assert state.created_at != ""

    def test_save_and_load(self, tmp_path):
        state = PipelineState(topic="Test", journal_key="jweia")
        state.references = ["ref1", "ref2"]
        path = state.save(str(tmp_path / "state.json"))
        assert os.path.exists(path)

        loaded = PipelineState.load(path)
        assert loaded.topic == "Test"
        assert loaded.journal_key == "jweia"
        assert len(loaded.references) == 2


class TestPaperPipeline:
    def test_create_pipeline(self):
        p = PaperPipeline("Wind pressure ML", "jweia")
        assert p.state.current_step == PipelineStep.LITERATURE_REVIEW
        assert p.progress == 0.0
        assert not p.is_complete

    def test_show_status(self):
        p = PaperPipeline("Test", "jweia")
        status = p.show_status()
        assert "Test" in status
        assert "jweia" in status
        assert "CURRENT" in status

    def test_complete_step(self, tmp_path):
        p = PaperPipeline("Test", "jweia")
        p.state.output_dir = str(tmp_path)
        p.complete_step(references=["ref1", "ref2"])
        assert p.state.current_step == PipelineStep.RESEARCH_DESIGN
        assert len(p.state.references) == 2
        assert p.progress == 0.2

    def test_full_pipeline(self, tmp_path):
        p = PaperPipeline("Test", "jweia")
        p.state.output_dir = str(tmp_path)

        p.complete_step(references=["ref1"])
        assert p.state.current_step == PipelineStep.RESEARCH_DESIGN

        p.complete_step(research_design={"title": "T"})
        assert p.state.current_step == PipelineStep.CODE_EXECUTION

        p.complete_step(code_outputs={"data": "ok"}, figure_paths=["fig1.png"])
        assert p.state.current_step == PipelineStep.RESULT_ANALYSIS

        p.complete_step(analysis_results={"r2": 0.99})
        assert p.state.current_step == PipelineStep.PAPER_WRITING

        p.complete_step(paper_content={"title": "Final"})
        assert p.is_complete
        assert p.progress == 1.0

    def test_resume(self, tmp_path):
        p = PaperPipeline("Test", "jweia")
        p.state.output_dir = str(tmp_path)
        p.complete_step(references=["ref1"])
        state_path = os.path.join(str(tmp_path), "pipeline_state.json")

        p2 = PaperPipeline.resume(state_path)
        assert p2.state.current_step == PipelineStep.RESEARCH_DESIGN
        assert p2.state.topic == "Test"

    def test_step_notes(self, tmp_path):
        p = PaperPipeline("Test", "jweia")
        p.state.output_dir = str(tmp_path)
        p.complete_step(references=["ref1"], note="Found 15 papers")
        assert "literature_review" in p.state.step_notes

    def test_requires_topic_or_state(self):
        with pytest.raises(ValueError):
            PaperPipeline()


class TestPipelineRobustness:
    @pytest.fixture(autouse=True)
    def _runs_dir(self, tmp_path, monkeypatch):
        from pipeline.orchestrator import RUNS_DIR_ENV

        monkeypatch.setenv(RUNS_DIR_ENV, str(tmp_path))
        self.runs_dir = tmp_path

    def test_default_output_dir_uses_runs_dir(self):
        p = PaperPipeline("Topic", "jweia")
        assert p.state.output_dir == os.path.join(str(self.runs_dir), p.state.run_id)

    def test_journal_key_is_validated_and_normalised(self):
        assert PaperPipeline("Topic", "JWEIA").state.journal_key == "jweia"
        assert PaperPipeline("Topic", "jcsr").state.journal_key == "steel_comp_struct"
        with pytest.raises(ValueError):
            PaperPipeline("Topic", "not_a_journal")

    def test_blank_topic_rejected(self):
        with pytest.raises(ValueError):
            PaperPipeline("   ", "jweia")

    def test_run_ids_do_not_collide(self):
        a = PaperPipeline("A", "jweia")
        a.state.save()
        b = PaperPipeline("B", "jweia")
        assert a.state.run_id != b.state.run_id

    def test_complete_after_finish_raises_and_progress_capped(self):
        p = PaperPipeline("Topic", "jweia")
        for _ in range(5):
            p.complete_step()
        assert p.is_complete and p.progress == 1.0
        with pytest.raises(RuntimeError):
            p.complete_step()
        assert p.progress == 1.0

    def test_revert_clears_later_outputs(self):
        p = PaperPipeline("Topic", "jweia")
        p.complete_step(references=["r"])
        p.complete_step(research_design={"t": 1})
        p.complete_step(code_outputs={"x": 1}, figure_paths=["f.png"], note="v1")
        p.complete_step(analysis_results={"r2": 0.1})
        p.revert_to(PipelineStep.CODE_EXECUTION, note="R2 too low, retune model")
        assert p.state.current_step == PipelineStep.CODE_EXECUTION
        assert p.state.steps_completed == ["literature_review", "research_design"]
        assert p.state.code_outputs == {} and p.state.figure_paths == []
        assert p.state.analysis_results == {}
        assert p.state.references == ["r"]
        assert p.state.step_notes["code_execution"] == "R2 too low, retune model"
        assert p.progress == pytest.approx(0.4)
        resumed = PaperPipeline.resume(p.state.state_path)
        assert resumed.state.current_step == PipelineStep.CODE_EXECUTION

    def test_revert_forward_rejected(self):
        p = PaperPipeline("Topic", "jweia")
        with pytest.raises(ValueError):
            p.revert_to(PipelineStep.PAPER_WRITING)
        with pytest.raises(ValueError):
            p.revert_to(PipelineStep.COMPLETE)

    def test_load_ignores_unknown_fields(self, tmp_path):
        p = PaperPipeline("Topic", "jweia")
        path = p.state.save()
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        data["field_from_future_version"] = 1
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        assert PipelineState.load(path).topic == "Topic"

    def test_load_rejects_non_state_json(self, tmp_path):
        path = tmp_path / "x.json"
        path.write_text('{"title": "a paper"}', encoding="utf-8")
        with pytest.raises(ValueError):
            PipelineState.load(str(path))

    def test_save_is_atomic_and_unicode(self):
        p = PaperPipeline("풍압 예측 연구", "ksce_jce")
        path = p.state.save()
        assert not [f for f in os.listdir(os.path.dirname(path)) if f.startswith(".state-")]
        assert PipelineState.load(path).topic == "풍압 예측 연구"

    def test_find_state_and_list_runs(self):
        from pipeline.orchestrator import find_state, list_runs

        assert find_state() is None
        a = PaperPipeline("A", "jweia")
        a.state.save()
        b = PaperPipeline("B", "eesd")
        b.complete_step(references=["r"])
        os.utime(a.state.state_path, (0, 0))
        assert find_state() == b.state.state_path
        assert find_state(a.state.run_id) == a.state.state_path
        assert find_state("run_missing") is None
        runs = list_runs()
        assert [r["topic"] for r in runs] == ["B", "A"]
        assert runs[0]["progress"] == pytest.approx(0.2)

    def test_list_runs_breaks_timestamp_ties_like_find_state(self, monkeypatch):
        from pipeline import orchestrator
        from pipeline.orchestrator import find_state, list_runs

        class FrozenClock(orchestrator.datetime):
            @classmethod
            def now(cls, tz=None):
                return orchestrator.datetime(2026, 1, 1, 12, 0, 0)

        monkeypatch.setattr(orchestrator, "datetime", FrozenClock)
        a = PaperPipeline("A", "jweia")
        a.state.save()
        b = PaperPipeline("B", "jweia")
        b.state.save()
        os.utime(a.state.state_path, (0, 0))
        assert a.state.updated_at == b.state.updated_at
        assert [r["topic"] for r in list_runs()] == ["B", "A"]
        assert find_state() == b.state.state_path
        assert "_mtime" not in list_runs()[0]

    def test_status_shows_progress_and_notes(self):
        p = PaperPipeline("Topic", "jweia")
        p.complete_step(references=["r"], note="Found 18 papers")
        status = p.show_status()
        assert "Progress: 20%" in status
        assert "Found 18 papers" in status


def _recent_refs(n):
    year = datetime.date.today().year - 1
    return [
        f"[{i}] A. Author, Title {i}, J. Wind Eng. {i} ({year}) 1-10. https://doi.org/10.1/x{i}"
        for i in range(1, n + 1)
    ]


class TestPersistenceAndResume:
    """cli-01 / doc-09: a new run is saved at once, so resume(find_state()) finds *it*."""

    @pytest.fixture(autouse=True)
    def _runs_dir(self, tmp_path, monkeypatch):
        monkeypatch.setenv(RUNS_DIR_ENV, str(tmp_path / "runs"))
        self.runs_dir = tmp_path / "runs"

    def test_constructor_persists_state(self):
        p = PaperPipeline("ML wind pressure prediction", "jweia")
        assert os.path.exists(p.state.state_path)
        assert find_state() == p.state.state_path
        assert PaperPipeline.resume(find_state()).state.topic == "ML wind pressure prediction"

    def test_resume_latest_is_the_new_run_not_an_older_one(self):
        old = PaperPipeline("Old seismic topic", "eesd")
        old.complete_step(references=["r"])
        os.utime(old.state.state_path, (0, 0))
        new = PaperPipeline("New wind topic", "jweia")
        resumed = PaperPipeline.resume(find_state())
        assert resumed.state.run_id == new.state.run_id
        resumed.complete_step(references=_recent_refs(15))
        assert PaperPipeline.resume(run_id=old.state.run_id).state.references == ["r"]

    def test_resume_without_any_run_is_a_clear_error(self):
        assert find_state() is None
        with pytest.raises(FileNotFoundError, match="No saved pipeline run"):
            PaperPipeline.resume(find_state())
        with pytest.raises(FileNotFoundError, match="run_missing"):
            PaperPipeline.resume(run_id="run_missing")

    def test_resume_by_run_id_or_folder(self):
        p = PaperPipeline("Topic", "jweia")
        assert PaperPipeline.resume(run_id=p.state.run_id).state.topic == "Topic"
        assert PaperPipeline.resume(p.state.output_dir).state.topic == "Topic"

    def test_persist_false_writes_nothing(self):
        p = PaperPipeline("Scratch", "jweia", persist=False)
        assert not os.path.exists(p.state.state_path)
        assert find_state() is None

    def test_same_second_runs_get_distinct_folders(self, monkeypatch):
        from pipeline import orchestrator

        class FrozenClock(orchestrator.datetime):
            @classmethod
            def now(cls, tz=None):
                return orchestrator.datetime(2026, 1, 1, 12, 0, 0)

        monkeypatch.setattr(orchestrator, "datetime", FrozenClock)
        a = PaperPipeline("t1", "jweia")
        b = PaperPipeline("t2", "jweia")
        assert a.state.run_id != b.state.run_id
        assert PipelineState.load(a.state.state_path).topic == "t1"
        assert PipelineState.load(b.state.state_path).topic == "t2"

    def test_runs_dir_is_absolute(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv(RUNS_DIR_ENV, "rel_runs")
        assert get_runs_dir() == os.path.join(str(tmp_path), "rel_runs")
        p = PaperPipeline("Topic", "jweia")
        assert os.path.isabs(p.state.output_dir)


class TestRebaseOnLoad:
    """cli-03 / sec-03: a resumed run saves where it was loaded from."""

    def test_moved_runs_folder_saves_in_new_location(self, tmp_path, monkeypatch):
        monkeypatch.setenv(RUNS_DIR_ENV, str(tmp_path / "A"))
        p = PaperPipeline("Move me", "jweia")
        run_id = p.state.run_id
        shutil.move(str(tmp_path / "A"), str(tmp_path / "B"))
        monkeypatch.setenv(RUNS_DIR_ENV, str(tmp_path / "B"))

        resumed = PaperPipeline.resume(find_state())
        resumed.complete_step(references=["r"])
        assert resumed.state.output_dir == str(tmp_path / "B" / run_id)
        assert not (tmp_path / "A").exists()
        reloaded = PaperPipeline.resume(run_id=run_id)
        assert reloaded.state.current_step == PipelineStep.RESEARCH_DESIGN
        assert reloaded.state.references == ["r"]

    def test_renamed_run_folder_takes_folder_name_as_run_id(self, tmp_path, monkeypatch):
        monkeypatch.setenv(RUNS_DIR_ENV, str(tmp_path))
        p = PaperPipeline("Topic", "jweia")
        os.rename(p.state.output_dir, str(tmp_path / "run_renamed"))
        resumed = PaperPipeline.resume(run_id="run_renamed")
        assert resumed.state.run_id == "run_renamed"
        assert resumed.state.output_dir == str(tmp_path / "run_renamed")

    def test_state_without_run_id_uses_folder(self, tmp_path):
        run_dir = tmp_path / "run_handmade"
        run_dir.mkdir()
        (run_dir / "pipeline_state.json").write_text(
            json.dumps({"topic": "T", "journal_key": "jweia"}), encoding="utf-8"
        )
        state = PipelineState.load(str(run_dir / "pipeline_state.json"))
        assert state.run_id == "run_handmade" and state.output_dir == str(run_dir)

    def test_bom_state_file_loads(self, tmp_path):
        path = tmp_path / "pipeline_state.json"
        path.write_text(json.dumps({"topic": "풍압", "journal_key": "jweia"}), encoding="utf-8-sig")
        assert PipelineState.load(str(path)).topic == "풍압"


class TestCompleteStepOutputs:
    """cli-02 / pipe-06: outputs are validated and never silently wiped or dropped."""

    def test_outputs_not_passed_are_kept(self):
        p = PaperPipeline("Topic", "jweia")
        p.update_outputs(references=_recent_refs(18))
        assert PaperPipeline.resume(run_id=p.state.run_id).state.references == _recent_refs(18)
        p.complete_step(note="User approved 18 papers")
        assert len(p.state.references) == 18
        assert p.state.step_notes["literature_review"] == "User approved 18 papers"

    def test_partial_update_keeps_sibling_field(self):
        p = PaperPipeline("Topic", "jweia")
        for kwargs in ({"references": ["r"]}, {"research_design": {"t": 1}}):
            p.complete_step(**kwargs)
        p.update_outputs(figure_paths=["f1.png"])
        p.complete_step(code_outputs={"r2": 0.9})
        assert p.state.figure_paths == ["f1.png"] and p.state.code_outputs == {"r2": 0.9}

    def test_unknown_keyword_rejected_and_nothing_changes(self):
        p = PaperPipeline("Topic", "jweia")
        with pytest.raises(ValueError, match="Allowed: references, note"):
            p.complete_step(refs=["a"])
        assert p.state.current_step == PipelineStep.LITERATURE_REVIEW
        assert p.state.steps_completed == []

    def test_other_steps_field_rejected_with_hint(self):
        p = PaperPipeline("Topic", "jweia")
        with pytest.raises(ValueError, match="belongs to step 'code_execution'"):
            p.complete_step(figure_paths=["f.png"])
        p.complete_step(references=["r"])
        with pytest.raises(ValueError, match="research_design"):
            p.complete_step(design={"t": 1})

    def test_wrong_type_rejected(self):
        p = PaperPipeline("Topic", "jweia")
        with pytest.raises(TypeError, match="references"):
            p.complete_step(references="ref1\nref2")

    def test_full_round_trip_preserves_every_field(self):
        payloads = [
            ({"references": _recent_refs(15)}, "18 papers"),
            ({"research_design": {"title": "T", "novelty": "N", "figures": ["a"]}}, "design ok"),
            ({"code_outputs": {"stdout": "R2=0.93"}, "figure_paths": ["f1.png", "f2.png"]}, "v1"),
            ({"analysis_results": {"comparisons": [1, 2, 3], "limitations": ["a"]}}, "stats"),
            ({"paper_content": {"title": "Final", "sections": []}}, "manuscript"),
        ]
        p = PaperPipeline("Topic", "jweia")
        for outputs, note in payloads:
            p.complete_step(note=note, **outputs)
        assert p.is_complete
        r = PaperPipeline.resume(p.state.state_path)
        for (outputs, note), step in zip(payloads, WORK_STEPS, strict=True):
            for name, value in outputs.items():
                assert getattr(r.state, name) == value, name
            assert r.state.step_notes[step.value] == note
        assert r.state.steps_completed == [s.value for s in WORK_STEPS]
        assert r.is_complete and r.progress == 1.0

    def test_revert_clears_later_notes_and_allows_current_step(self):
        p = PaperPipeline("Topic", "jweia")
        p.complete_step(references=["r"], note="n1")
        p.complete_step(research_design={"t": 1}, note="n2")
        p.revert_to(PipelineStep.RESEARCH_DESIGN)  # reverting to the current step is allowed
        assert p.state.current_step == PipelineStep.RESEARCH_DESIGN
        p.revert_to(PipelineStep.LITERATURE_REVIEW)
        assert p.state.step_notes == {} and p.state.references == []
        assert PaperPipeline.resume(run_id=p.state.run_id).state.steps_completed == []

    def test_add_note(self):
        p = PaperPipeline("Topic", "jweia")
        p.add_note("searching Scopus")
        assert PaperPipeline.resume(run_id=p.state.run_id).state.step_notes == {
            "literature_review": "searching Scopus"
        }

    def test_status_lists_stored_outputs(self):
        p = PaperPipeline("Topic", "jweia")
        p.update_outputs(references=["a", "b"])
        assert "Stored outputs: references=2" in p.show_status()


class TestStepGates:
    def test_gate_warnings_are_returned(self):
        p = PaperPipeline("Topic", "jweia")
        gate = p.complete_step(references=["ref1"])
        assert any("at least 15" in w for w in gate)
        assert p.state.current_step == PipelineStep.RESEARCH_DESIGN

    def test_strict_gate_raises_and_changes_nothing(self):
        p = PaperPipeline("Topic", "jweia")
        with pytest.raises(StepGateError) as exc:
            p.complete_step(references=["ref1"], strict=True)
        assert isinstance(exc.value, ValueError) and exc.value.warnings
        assert p.state.references == [] and p.state.steps_completed == []

    def test_passing_literature_gate(self):
        p = PaperPipeline("Topic", "jweia")
        assert p.complete_step(references=_recent_refs(15), strict=True) == []

    def test_design_and_analysis_gates(self):
        p = PaperPipeline("Topic", "jweia")
        p.complete_step(references=_recent_refs(15))
        good_design = {"novelty": "first", "figures": list("abcdef"), "tables": list("abc")}
        assert p.check_step(outputs={"research_design": {}}) == ["No research_design recorded"]
        assert p.complete_step(research_design=good_design, strict=True) == []
        p.complete_step(figure_paths=[], code_outputs={})
        assert p.check_step() == ["No analysis_results recorded"]
        partial = p.check_step(outputs={"analysis_results": {"comparisons": [1]}})
        assert any("1 comparisons" in w for w in partial)
        assert any("0 limitations" in w for w in partial)
        analysis = {"comparisons": [1, 2, 3], "limitations": [1, 2, 3]}
        assert p.complete_step(analysis_results=analysis, strict=True) == []

    def test_code_gate_reports_missing_figure_files(self, tmp_path):
        p = PaperPipeline("Topic", "jweia")
        p.complete_step(references=["r"])
        p.complete_step(research_design={"t": 1})
        figs = []
        for i in range(6):
            f = tmp_path / f"fig_{i}.png"
            f.write_bytes(b"png")
            figs.append(str(f))
        assert p.check_step(outputs={"figure_paths": figs}) == []
        gate = p.check_step(outputs={"figure_paths": [*figs[:5], "missing.png"]})
        assert gate == ["figure file(s) not found: missing.png"]

    def test_paper_gate_runs_check_paper(self):
        p = PaperPipeline("Topic", "jweia")
        for kwargs in (
            {"references": ["r"]},
            {"research_design": {"t": 1}},
            {"figure_paths": []},
            {"analysis_results": {"x": 1}},
        ):
            p.complete_step(**kwargs)
        gate = p.check_step(outputs={"paper_content": {"title": "Short"}})
        assert any(w.startswith("check_paper:") and "Body" in w for w in gate)


class TestCorruptState:
    """cli-07 / sec-04: wrong field types are coerced or rejected with ValueError."""

    def _write(self, tmp_path, **fields):
        run = tmp_path / "run_bad"
        run.mkdir(exist_ok=True)
        data = {"topic": "t", "journal_key": "jweia", **fields}
        (run / "pipeline_state.json").write_text(json.dumps(data), encoding="utf-8")
        return str(run / "pipeline_state.json")

    def test_null_fields_get_defaults(self, tmp_path):
        state = PipelineState.load(self._write(tmp_path, steps_completed=None, step_notes=None))
        assert state.steps_completed == [] and state.step_notes == {}

    @pytest.mark.parametrize(
        "fields",
        [
            {"steps_completed": 5},
            {"step_notes": []},
            {"references": "r"},
            {"current_step": "step_9"},
            {"topic": None},
            {"steps_completed": [1]},
        ],
    )
    def test_wrong_types_raise_value_error(self, tmp_path, fields):
        with pytest.raises(ValueError):
            PipelineState.load(self._write(tmp_path, **fields))

    def test_list_runs_skips_corrupt_runs(self, tmp_path, monkeypatch):
        monkeypatch.setenv(RUNS_DIR_ENV, str(tmp_path))
        good = PaperPipeline("Good", "jweia")
        self._write(tmp_path, steps_completed=5)
        (tmp_path / "run_notjson").mkdir()
        (tmp_path / "run_notjson" / "pipeline_state.json").write_bytes(b"\xff\xfe{")
        skipped = []
        runs = list_runs(skipped=skipped)
        assert [r["run_id"] for r in runs] == [good.state.run_id]
        assert sorted(os.path.basename(os.path.dirname(s["path"])) for s in skipped) == [
            "run_bad",
            "run_notjson",
        ]
        with pytest.warns(RuntimeWarning, match="Skipping unreadable pipeline run"):
            assert len(list_runs()) == 1

    def test_find_state_ignores_non_run_folders(self, tmp_path, monkeypatch):
        monkeypatch.setenv(RUNS_DIR_ENV, str(tmp_path))
        p = PaperPipeline("Topic", "jweia")
        os.utime(p.state.state_path, (0, 0))
        other = tmp_path / "notes"
        other.mkdir()
        (other / "pipeline_state.json").write_text("{}", encoding="utf-8")
        assert find_state() == p.state.state_path
