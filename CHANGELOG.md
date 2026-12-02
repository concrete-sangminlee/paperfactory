# Changelog

## [Unreleased]

### Added
- **Reference verification** (`utils/reference_verifier.py`, `paperfactory verify-refs`): every reference is looked up on Crossref; a missing DOI, a DOI that does not exist, or a title / first-author / year that does not match the registered record is reported. Results are cached; offline mode uses the cache only. `paperfactory ref-from-doi` formats references from Crossref metadata so they are never hand-typed.
- **Citation consistency check** (`utils/citation_check.py`, `paperfactory check-citations`): in-text citations (`[1]`, `[2-5]`, `Smith et al. (2020)`) are matched against the reference list (dangling citations, uncited references, order of first appearance, citation system vs the journal), and `Fig.`/`Table` references against the figures and tables. Wired into `check_paper` (`citations` critical, `citation_format` warning).
- `check_paper(..., verify_references=True)` / `paperfactory check --verify-refs` add an online Crossref gate.
- Word, PDF and LaTeX exports render the generative-AI declaration (`ai_declaration`), the CRediT / author-contribution statement (`credit_statement`, `author_contributions`) and `funding`, titled and placed as the journal lists them; when a journal does not list one, CRediT and funding go before the acknowledgements and the AI declaration immediately before the references (Elsevier policy). Previously the checker counted these fields as present while every generator dropped them.
- `guidelines/SOURCES.md` records, per journal, where each guideline value comes from (guide for authors, Crossref, CSL), the date it was checked and the open questions.
- New guideline fields: `manuscript_structure.word_limit` (checked as a `body_word_limit` warning), `highlights_recommended` and `practical_applications_required` (advisory checklist items), `abstract_word_recommended_minimum`; `utils.guidelines.reference_style_family()`.

### Fixed
- `validate-refs` printed 0-based reference indices; they now match the `[n]` labels.
- **Journal guidelines corrected against the official guides** (see `guidelines/SOURCES.md`):
  - JWEIA references are Elsevier Harvard (author-date, alphabetical), not numbered; the checklist, `reformat_paper`, `check-citations`, `ref-from-doi` and the LaTeX export (`elsarticle` `authoryear` + `elsarticle-harv`) now follow that.
  - KSCE J. Civ. Eng. is published by Elsevier (from 2025) in English, with APA author-date references in alphabetical order, a competing-interests and a generative-AI declaration, at most 7 keywords and about 8,000 words; LaTeX export uses `elsarticle`.
  - Engineering Structures, Structural Safety and Computers & Structures use Elsevier Vancouver references.
  - Construction and Building Materials: abstract limit 250 words (was 200), 1-7 keywords (was 4-6). JCSR and Structural Safety: 1-7 keywords (was 4-8). EESD: up to 7 keywords (no minimum; was 4-7) and the 22-page guidance.
  - Graphical abstract is encouraged, not required, for JWEIA and Thin-Walled Structures; highlights are encouraged, not required, for Computers & Structures, Cement and Concrete Composites and JBE.
  - ACI: SI units mandatory with dual units optional (was "dual units required"), the word-equivalent table (297 per page, 350/150 per figure, 550/200 per table), numerical or parenthetical references, Notation before References.
  - ASCE: the unsourced 150-word abstract minimum is removed (the ASCE template's 250-300 words is advisory); Practical Applications is optional; 3-10 author keywords; figure formats BMP/EPS/PDF/PS/TIFF.
  - MDPI Buildings: numbered references with abbreviated journal names (was "full names"), back matter in the MDPI order (Supplementary Materials ... Acknowledgments, Conflicts of Interest), no "alphabetical keywords" rule, 600 dpi PNG/JPEG/TIFF figures.
  - Every Elsevier guideline lists the competing-interest and generative-AI declarations (the latter immediately before the references).
  - Example references that were invented or pointed at other papers (8 journals) are replaced by real papers looked up on Crossref, each with its DOI and formatted in the journal style.
- CLAUDE.md and README no longer claim Korean-body papers for KSCE J. Civ. Eng. (an English-only journal).
- Tests that encoded the old data were updated (JWEIA numbered reference list, EESD 4-7 keywords, ASCE 150-word abstract minimum and required Practical Applications, KSCE numbered/`unsrt`, ACI numbered expectation and Notation order, Word back-matter order).

## [1.1.0] - 2026-11-25

Repository-wide hardening pass: every module was reviewed, each bug was reproduced
before being fixed, and each fix has a regression test (test suite: 245 → 1,000+ tests,
run on Python 3.10–3.13 × Ubuntu/macOS plus Windows).

### Fixed — application and packaging
- **Web UI crashed** on the Quality Check, AI Review and Submission tabs (`json` was never imported in `app.py`).
- **`pip install .` failed**: `pyproject.toml` named a non-existent build backend; `cli.py` was not shipped, so the `paperfactory` console script could not import.
- **CLI** returned exit code 0 on errors and printed tracebacks for unknown journals or bad JSON; `review` ignored `--figures`.
- **Pipeline**: `complete_step()` after completion pushed progress above 100%; runs started in the same second overwrote each other; unknown journal keys were accepted; state paths depended on the working directory.

### Fixed — document generators (Word / LaTeX / PDF)
- Guideline rules that were ignored: heading numbering, line spacing, line/page numbers, justification, paper size, back-matter order and spelling, figure/table placement.
- LaTeX: three Elsevier journals and the `jcsr` alias got the plain `article` class; references were never cited, so BibTeX printed nothing; tables, highlights and acknowledgments were dropped; `&`, `%`, `<`, `>`, Greek letters and Korean text broke compilation; one `.bib` was shared between journals.
- PDF: the guideline was never loaded; Greek/math symbols and Hangul were mangled; wide tables overflowed the page; figures lost their aspect ratio.
- Crashes on `None` values, list-valued keywords/authors, ragged tables and missing figures; captions dropped or double-numbered.
- The competing-interest declaration required by seven journals is now rendered.

### Fixed — quality, submission and reference tools
- `check_paper` only checked for Introduction/Conclusion; it now maps the journal's required sections (with synonyms, numbering and Korean headings) and reports front/back matter separately.
- Year detection picked digits out of ASCE DOIs and page ranges (2025 references counted as 0% recent).
- Cover letters falsely claimed a graphical abstract was provided and garbled decimals; `reformat_paper` mutated its input and never converted the reference style.
- `ai_reviewer` flagged "Materials and Methods" as a missing methodology and returned "Major revision" for papers with only minor issues.
- Citation conversion lost authors/titles for ASCE references and double-numbered fall-backs; BibTeX import dropped `@string` macros, single-line and parenthesised entries, accents and "Jr." names.

### Fixed — analysis helpers
- `research_advisor` tested normality on pooled data, so normal groups with different means got Mann-Whitney (and a flaky CI test); now per-group with Welch / repeated-measures options.
- `abstract_generator` cut abstracts at decimal points or mid-sentence; `paper_analytics` counted Korean text as 0 words and split sentences on "e.g." and "0.95"; `table_utils` printed `\u00b1` instead of "±"; `data_sources` matched "wind" inside "window"; `save_figure` leaked figures; `equation_utils` treated `\$` as an equation delimiter.

### Fixed — demos
- **TPU wind demo had target leakage**: the target (record minimum Cp) was predicted from features of the same record, including `min_cp` itself (feature importance 1.0, R² = 0.9999). It now predicts the peak over the unobserved 87.5% of a record from the first 12.5%, with direction-grouped CV, training-free baselines and leakage controls (permuted targets R² ≈ −0.02; RF R² = 0.938).
- Both demo manuscripts stated results that contradicted their own computed output (e.g. "RF achieved the highest accuracy" while reporting a higher DNN accuracy; "stratified" CV that was plain KFold; "consistent accuracy across wind directions" with a 50× RMSE range). Every comparative claim is now derived from the computed results, with confidence intervals and significance tests.
- An in-text citation with no reference-list entry was removed and an uncited reference is now cited; demo outputs (figures, Word/PDF, quality reports) are regenerated.

### Added
- `utils/guidelines.py`: single cached guideline registry with case-insensitive keys, aliases (`jcsr`, `cbm`, …), "Did you mean …?" errors, schema validation and a `PAPERFACTORY_GUIDELINES_DIR` override.
- Pipeline `revert_to()` (e.g. Step 4 → Step 3), atomic state saves, `find_state()` / `list_runs()`, `PAPERFACTORY_RUNS_DIR`.
- CLI: 18 commands (new: `runs`, `checklist`, `export`, `reformat`, `validate-refs`), `--json`, `--strict`, `--version`.
- Web UI: JSON upload, Export (Word/PDF download) and Journals tabs.
- CI: ruff lint/format gate, coverage, CLI smoke test, sdist/wheel and Docker builds, and a TeX Live job that compiles the LaTeX export for all 15 journals plus a Korean paper.
- Docker image runs as a non-root user with a health check; `requirements-dev.txt`; pre-commit on ruff 0.16.9 with a pre-push test hook.

### Changed
- Unknown journal keys now raise `UnknownJournalError` (a `FileNotFoundError`/`ValueError` subclass) in every module instead of being silently accepted.
- `save_figure()` closes the figure by default (`close=False` keeps it open).
- The LaTeX `.bib` file is named per journal (`<stem>_<journal>.bib`).
- Submission checklist items carry a `required` flag; new required items (duplicate references, reference style, ASCE practical applications, keyword range, title length) can turn `ready` to `False` for papers that passed before.

## [1.0.0] - 2026-03-28

### Added
- **12 utility modules**: word_generator, latex_generator, pdf_generator, figure_utils, table_utils, reference_utils, quality_checker, submission_utils, ai_reviewer, research_advisor, revision_tracker, data_sources, citation_converter, template_system
- **15 journal guidelines**: ASCE JSE, ACI SJ, JWEIA, JBE, Engineering Structures, EESD, Thin-Walled, CCC, C&S, Automation in Construction, Structural Safety, Construction & Building Materials, KSCE JCE, Buildings (MDPI), Journal of Constructional Steel Research (key `steel_comp_struct`)
- **Pipeline orchestrator**: 5-step pipeline with state persistence and resume
- **CLI tool**: 8 commands (new, status, resume, check, review, cover-letter, sources, journals)
- **Web UI**: Streamlit app with 5 tabs
- **PaperBanana integration**: Nano Banana Pro for methodology diagrams
- **2 complete demos**: TPU wind pressure (JWEIA), Seismic damage (Eng. Structures)
- **4 paper templates**: ML comparison, experimental, numerical, review
- **CI/CD**: GitHub Actions with cross-platform testing
- **Docker support**: Dockerfile for containerized deployment
- **163+ tests** with full integration test suite

### Infrastructure
- pyproject.toml for pip installation
- Pre-commit hooks with ruff
- CONTRIBUTING.md guide
- Example paper JSON for CLI testing

## [0.1.0] - 2026-03-23

### Added
- Initial prototype with Streamlit UI
- First paper generation (wind pressure topic)
- Basic word_generator and figure_utils
- 5 journal guidelines (ASCE, ACI, JWEIA, JBE, Engineering Structures)
