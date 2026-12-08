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

## Remaining, in merge order

Each item is one pull request, merged only with all CI jobs green.

1. **Build and CI hardening** (audit sec-05, sec-08, sec-10, sec-12).
   SPDX license metadata, actions pinned to commit SHAs with Dependabot, job
   timeouts, `.dockerignore` parity with `.gitignore`, one version everywhere.
2. **Statistics that hold up in review** (ana-01, ana-03, ana-08, ana-09, ana-15, pipe-08).
   Cross-validation fold scores must not go into a plain paired t-test (its
   type-I error reaches 0.4–0.6 with repeated k-fold). `utils/stats_utils.py`:
   corrected resampled t-test, 5×2cv test, McNemar, bootstrap CIs, effect
   sizes, Holm/BH adjustment; the advisor recommends only these.
3. **Writing helpers** (ana-05, ana-10, ana-11, ana-12, ana-13, ana-14, pipe-11, pipe-12).
   Abstracts that keep the results and respect the journal limit (English and
   Korean), a grayscale-safe palette, journal-style table figures, a revision
   tracker that sees every field, skeletons that follow the journal's sections,
   reviewer heuristics for Korean text, a graphical-abstract route.
4. **Data sources for all five supported fields** (ana-07, doc-12).
   Link-checked public datasets for materials, reliability, building
   performance and construction automation, in addition to wind and earthquake.
5. **Documentation** (doc-02, doc-05, doc-11, doc-13–15, pipe-13).
   PaperBanana parameters, a single rule for AI-generated figures, correct pip
   names for the allowed packages, guide and contributor docs in sync.
6. **Tests that catch regressions** (tst-03, tst-04, tst-06–08, tst-10–13).
   CLI flag semantics, Word layout per journal, limit boundaries, alias
   targets, environment isolation, an end-to-end run (`new` → `step complete`
   ×4 → `finalize`) with real figure files.
7. **Release v1.8.0** once 1–6 are merged.

Out of scope for now: Korean-language journals (no verified guideline; see the
open question in `guidelines/SOURCES.md`), and judging whether a cited source
supports a claim (left to the author; `check-evidence` records the assessment).
