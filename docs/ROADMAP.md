# PaperFactory Roadmap

Status as of 2026-12-08. The goal is a tool a civil or structural engineering
researcher can rely on for a real submission: every reference real and checked,
every number traceable to code that ran or to a cited source, every rule that a
journal's official Guide for Authors makes mandatory enforced before export, and
files the editorial office accepts without reformatting.

## Done

| PR | Scope |
|----|-------|
| #1 (v1.1.0) | Bug fixes across all modules, guideline registry, CLI and web UI, CI matrix with a TeX Live job |
| #2 | Crossref reference verification (`verify-refs`, `ref-from-doi`) and citation ↔ reference-list checks |
| #3 | Pipeline persistence and step gates, `paperfactory step ...`, run-scoped commands, web UI hardening |
| #4 | Guideline data corrected against the official guides (`guidelines/SOURCES.md`); all declarations rendered |
| #5 | Demos rebuilt: physics-based seismic data, all demo references Crossref-verified |
| #6 | Structured reference model, per-journal renderers, ISO 4 abbreviations, citation rewriting |
| #7 | One severity model for all gates, journal-mandatory items, `paperfactory finalize` |
| #8–#14 (v1.2.0–v1.7.0) | Rule sources next to every verdict, measured Nile reproduction, claim ↔ evidence links (`check-evidence`, `finalize --strict-evidence`), evidence ZIPs with offline recheck and revision comparison, persistent claim IDs, wheels that ship the guidelines, release automation |
| #15 | Journal-ready Word/PDF/LaTeX: equations, body markup, title page with affiliations, Korean fonts and bilingual front matter, guideline layout, float placement, self-contained LaTeX |
| #16 | Build and CI hardening: SPDX license metadata, SHA-pinned actions with Dependabot, job timeouts, `.dockerignore`, one version everywhere |
| #22 | Step 4 statistics (`utils/stats_utils.py`): corrected resampled and 5×2cv t-tests for fold scores, McNemar, Wilcoxon/Friedman, bootstrap CIs, effect sizes, Holm/BH; the advisor recommends only these |
| #23 | Writing helpers: result-first abstracts within the journal limit (English and Korean), grayscale-safe palette, journal-style table figures, full-field revision diffs, journal-aware skeletons, Korean reviewer heuristics, graphical-abstract composer |
| #24 | 31 curated public datasets across all five supported fields, phrase-ranked suggestions |
| #25 | Tests of promised behaviour: CLI semantics, limit boundaries, gate mutants, Word layout per journal, end-to-end CLI run, 93% coverage floor; three bugs fixed |
| #26 | Documentation in sync with the code (real PaperBanana parameters, code-only data figures, install names, project tree), seismic demo on the corrected t-test, CI action and ruff updates |

## Next

1. **Release v1.8.0**: version bump (`pyproject.toml`, `cli.py`, `CITATION.cff`),
   CHANGELOG section, tag; the release workflow rebuilds and rechecks the evidence ZIPs.
2. **Korean-language journals** (for example the KSCE 대한토목학회논문집) once a
   guideline can be verified against the official author instructions; the
   generators already produce bilingual front matter.
3. **Measured data in the demos**: the wind and seismic demos use synthetic data;
   versions on TPU records and NGA-West2 motions would show the pipeline on real inputs.

Out of scope: judging whether a cited source supports a claim (left to the
author; `check-evidence` records the assessment). Korean-language journals wait
for a verified guideline (open question in `guidelines/SOURCES.md`).
