# Contributing to PaperFactory

For a reproducible bug, include the CLI command or web steps and the relevant part of the report. For a journal correction, link the publisher's instructions and name the section that changed. [Issue forms](https://github.com/concrete-sangminlee/paperfactory/issues/new/choose)

## Getting Started

```bash
git clone https://github.com/concrete-sangminlee/paperfactory.git paperfactory
cd paperfactory
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev,ui]"         # editable install: keeps guidelines/ importable
pre-commit install                 # ruff on commit
pre-commit install --hook-type pre-push   # fast test run before push
```

## Development

### Running Tests

```bash
pytest                              # full suite
pytest --cov                        # with coverage report
pytest tests/test_cli.py -k export  # a subset
```

Tests never write into `outputs/`: `tests/conftest.py` redirects pipeline runs to a
temporary directory (`PAPERFACTORY_RUNS_DIR`) and forces the headless `Agg`
matplotlib backend. Write file outputs to pytest's `tmp_path`. It also removes every
other `PAPERFACTORY_*` variable from your shell (for example a custom
`PAPERFACTORY_GUIDELINES_DIR`), so the suite always sees the 40 bundled journals;
only the opt-in switches `PAPERFACTORY_ONLINE_TESTS` and `PAPERFACTORY_REQUIRE_TEX`
are kept.

Tests should check what a feature promises, not only that it runs: assert exit codes
for `--strict` on a passing *and* a failing paper, derive journal limits from
`load_guideline()` and test them at `limit` and `limit + 1`, and use real files
(`_paper_fixtures.figure_files`, `passing_paper`). `tests/test_gate_mutants.py` plants
mutants in the quality gates (a lowered minimum, inverted severities, a check that
always passes) and requires the gate tests to fail on each; add a mutant there when
you add a critical gate. CI fails when total coverage drops below 93%.

### Code Style

We use [ruff](https://docs.astral.sh/ruff/) (pinned to the version in
`pyproject.toml` / `.pre-commit-config.yaml`) for linting and formatting:

```bash
ruff check .
ruff format .
```

CI fails on any lint error or unformatted file.

Code carries no `#` comments: say why in names and docstrings. Tool directives
(`# noqa`, `# type:`, `# pragma`, `# fmt:`) and shebangs are the only exceptions.
Changes follow the ponytail rules vendored in `.claude/skills/ponytail/SKILL.md`
(MIT, from DietrichGebert/ponytail): reuse existing helpers and the standard
library, add no unrequested options or wrappers, and make the smallest complete
change. Claude Code users can run `/ponytail-audit` and `/ponytail-review`.

### Continuous Integration

`.github/workflows/tests.yml` runs on every pull request:

| Job | What it checks |
|-----|----------------|
| Lint | `ruff check`, `ruff format --check`, JSON validity of guidelines/examples |
| Test | pytest + coverage on Ubuntu/macOS × Python 3.10–3.13, Windows × 3.12; CLI smoke test |
| LaTeX | Compile exports for the bundled journals with TeX Live |
| Build | Build the sdist, wheel and Docker image, then run the installed CLI outside the checkout |

When a GitHub release is published for a version tag, the release workflow builds the
Nile, wind and seismic evidence ZIPs from that tag. It runs `verify-bundle --strict` on
each archive and compares the recomputed report with the original before attaching the files. To retry for an
existing release, run `gh workflow run release-evidence.yml --ref TAG`. A retry checks any
existing asset against the newly built bytes before uploading missing files.

## Adding a Journal

1. Copy an existing file in `guidelines/` (e.g. `jweia.json`) to `guidelines/<key>.json`.
2. Fill every top-level section: `journal_name`, `abbreviation`, `publisher`, `scope`,
   `formatting`, `manuscript_structure` (incl. `sections`, `abstract_word_limit`),
   `references` (incl. `style`, `examples`), `figures_tables`, `submission_notes`.
3. Add the journal to the tables in `CLAUDE.md` and `docs/guide.md`. Update the supported count in the English and Korean READMEs.
4. Run `pytest tests/test_guidelines.py` — it validates the schema of every guideline
   and checks the journal is documented.

Load guidelines only through `utils.guidelines.load_guideline()`; it resolves aliases,
caches files and raises a helpful `UnknownJournalError` for typos. Custom journals can
also live outside the repository via the `PAPERFACTORY_GUIDELINES_DIR` environment variable.

## Contributing Guidelines

1. **Fork** the repository
2. **Create** a feature branch: `git checkout -b feat/my-feature`
3. **Write tests** for new functionality (bug fixes need a regression test)
4. **Run** `ruff check . && ruff format --check . && pytest`
5. **Commit** with a clear message and add an entry to `CHANGELOG.md`
6. **Push** and open a Pull Request

## What to Contribute

- **New journal guidelines** — see *Adding a Journal* above
- **New paper templates** — Add templates in `utils/template_system.py`
- **Bug fixes** — Check the Issues tab
- **Data source connectors** — Add to `utils/data_sources.py`
- **Test coverage** — More edge case tests

## Code of Conduct

Be respectful and constructive. We follow the [Contributor Covenant](https://www.contributor-covenant.org/).
