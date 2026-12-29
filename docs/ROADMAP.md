# PaperFactory Roadmap

Status as of 2026-12-29. The goal is a tool a civil or structural engineering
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
| #27 | Release 1.8.0 |
| #28 | Korean-language journal 대한토목학회논문집 (`ksce_kr`): guideline checked against the official instructions and 2026 issues, `ksce_kr` reference renderer, English-abstract and eojeol gates, English-only parts warning |
| #29 | Korean demo manuscript (`examples/demo_ksce_kr`, passes `finalize --online`); letter-spaced Korean headings, issue-year citations from Crossref, English cover letter for Korean papers |
| #30 | Release 1.9.0, repository polish (roadmap order, journal counts, link check) |
| #31 | Korean-language journals 한국콘크리트학회 논문집 (`jkci`) and 한국강구조학회 논문집 (`jkssc`): guidelines checked against the official rules and 2026 papers, `jkci` and `jkssc` reference renderers |
| #32 | Korean-language journals 한국지진공학회 논문집 (`jeesk`) and 대한건축학회논문집 (`jaik`): guidelines checked against the official rules and 2026 papers, `nlm` and `jaik` reference renderers, Crossref month and affiliation handling |
| #33 | CI: macOS tests on one Python version (Linux keeps 3.10-3.13) |
| #34 | Korean-language journals 한국구조물진단유지관리공학회 논문집 (`jksmi`) and 한국전산구조공학회 논문집 (`jcoseik`): guidelines checked against the official rules and 2026 papers, `jksmi` and `coseik` reference renderers, `ref-from-doi` for KISTI-registered DOIs |
| #35 | Korean-language journals 한국건축시공학회지 (`jkibc`) and 한국방재학회논문집 (`jkosham`): guidelines checked against the official rules and 2026 papers, `jkibc` (NLM with full journal names) and `kosham` reference renderers, Korean standard numbers (KS F 2527) in NLM lists |
| #36 | Korean-language journals 한국건설관리학회 논문집 (`kjcem`) and 한국풍공학회지 (`jweik`): guidelines checked against the official rules and 2026 papers, `kjcem` (author-date with dx.doi.org links) and `weik` (numbered, year last) reference renderers, Korean affiliations dropped from Crossref author lists |
| #37 | SCIE journals of Korean societies: *International Journal of Concrete Structures and Materials* (`ijcsm`) and *International Journal of Steel Structures* (`ijss`), checked against the Springer Nature guidelines and 2025-2026 papers; APA proceedings with a volume |
| #38 | Techno-Press SCIE journals *Steel and Composite Structures* (`scs`) and *Structural Engineering and Mechanics* (`sem`): 2026 numbered style (`technopress` renderer); DOIs without metadata explained by `verify-refs` |
| #39–#44 | SJR Q1 SCIE journals (26 added: ASCE, Elsevier, Springer, Wiley, SAGE, Emerald and others) with their own reference renderers, indexing metadata (`journals --q1`), ponytail audit and comment-free code |
| #45 | Techno-Press *Wind and Structures*, *Computers and Concrete*, *Earthquakes and Structures* and *Smart Structures and Systems*; Korean-language 한국도로학회논문집 (`ijhe`) and 한국터널지하공간학회 논문집 (`jktua`) |
| #46, #48 | 76 conferences: ISSCC, the VLSI Symposium, IEDM and all 73 KIISE S-grade venues (`journals --kiise S`), with per-venue minimums, anonymity and AI-text rules |
| #49 | Release 1.10.0: measured concrete-strength example, template-based page estimates for conferences |
| #51 | Whole-toolkit audit: reproduced findings fixed in references, citations, quality gates, evidence, exporters, LaTeX, CLI and web UI; blinded review copies; reviewed twice by independent checkers |
| #52 | Open items of the audit: each venue's own heading and table numbering (I. / A. / 1), TABLE I), conference figures in the body, ACI books without quotation marks, stricter bounds in claims |
| #53 | New capabilities, first part: venue LaTeX classes with compiled page counts, number checks across abstract, text, tables and tests, literature search and reference repair, tracked changes and checked responses for revisions, venue comparison after a rejection |

## Next

1. **GitHub releases v1.8.0 (`3004128`), v1.9.0 (`af61026`) and v1.10.0 (`2555ad3`)**: a
   maintainer creates the tags and releases (`gh release create`); the release workflow
   then rebuilds the evidence ZIPs.
2. **Conference data to confirm**: the ICML 2027 author instructions and style files, SODA
   font, margins and AI policy (siam.org returns HTTP 403), the KIISE grade of the USENIX
   ATC successor, and the venues with no confirmed 2027 call when last checked on 2026-12-22 (among
   them ICCV, NeurIPS, CCS, SOSP, MICRO, PACT, RTSS, ICDM, CIKM, EMNLP, ISMAR). The open
   questions are listed per venue in `guidelines/SOURCES.md`.
3. **Measured data for the wind and seismic demos**: they stay on synthetic data. The TPU
   aerodynamic database serves its records through an interactive page under "all rights
   reserved" terms, and NGA-West2 requires a registered account, so neither can be
   downloaded by a reproducible script or redistributed here. `examples/measured_nile` and
   `examples/measured_concrete` cover openly licensed measured data.

Out of scope: judging whether a cited source supports a claim (left to the
author; `check-evidence` records the assessment).
