# Changelog

## [Unreleased]

New: official LaTeX classes with compiled page counts, number checks, literature search and reference repair, and tools for revised versions. Also an audit of the whole toolkit with reproduced, independently checked findings; each group has regression tests in `tests/test_upgrade_*.py`.

### Venue LaTeX classes and page limits

- Added: LaTeX is written in the venue's own class for 61 conferences: `acmart` (35), `IEEEtran` (11), `llncs` (5) and ten venues with a style file. Front matter, starred floats and split long tables follow the class; `--blind` switches on the class's review options.
- Added: optional paper fields `short_title` (running title) and `ccs_concepts` (the block copied from https://dl.acm.org/ccs, kept verbatim). One warning lists what only the authors know, such as the conference date and place, the volume and article number, or a missing country.
- Added: ACL, EMNLP, NAACL, CVPR, NeurIPS, ICLR, FAST, NSDI, OSDI, USENIX Security and ECCV load the official style file when it lies next to the `.tex`; otherwise the export prints its name and address and uses an approximate layout.
- Added: "Fig. 3", "Tables 1 and 2" and "Section 3.2" in the text are live `\ref`s in LaTeX. References to other papers, to standards ("Section 5.2 of ACI 318") and to cuts through a member ("Section 1-1") stay text.
- Added: `check --compile` and `export --format latex --compile` count the pages pdflatex sets; `finalize` does so when LaTeX is among the formats. pdflatex runs without shell escape, in a temporary folder and with a time limit.
- Fixed: the page estimate uses the class and the printed size of figures and tables. It passed papers that were 2 to 4 pages too long. Limits that include the references (ICDM, INFOCOM, ISMB, IEDM, VLSI) now count them.
- Fixed: conferences with 9-pt text are no longer exported at 12 pt.
- Changed: `export` and `finalize` without `--format` use the first format the venue accepts (LaTeX for NeurIPS, USENIX Security, POPL, CRYPTO and EUROCRYPT; Word elsewhere). A format the venue does not take prints one line with its rule.
- Fixed: `reformat` writes "Table III" and "Section III-C" for venues with Roman numerals, and back; "Section II" becomes "Section 2" only when the paper comes from a venue that numbers its sections that way. `check-citations` reports numbers in the other form and names the passage.
- Fixed: `reformat` turns headings in capitals into title case for venues that print "Introduction".

### Numbers

- Added: `paperfactory check-numbers` and the quality check `number_consistency` (warning), for English and Korean text. Numbers of the abstract, highlights and conclusions are traced to the body and tables; results text is compared with the table row it names; p-values, percentage changes, share sums, intervals, MAE/RMSE/MSE/R², F1, standard deviations, totals and ANOVA tables are recomputed; a value printed with two unit prefixes is reported. Every finding names its passage.
- Added: `check-numbers --results FILE... -o claims.json` counts the numbers with a saved source and proposes claims for `paper_content["claims"]`.
- Changed: `check-evidence` requires evidence for every result number in a claim sentence (whole numbers under 100 without a unit are not checked), also when the evidence value is an object or a list, and reports swapped values and a changed unit. Links with `"derived": true` and source URLs are exempt. Evidence ZIPs from releases up to 1.10.0 still verify under their own rules.
- Changed: the cover letter does not quote abstract sentences that carry a number warning.
- Fixed: `examples/sample_paper.json` states 12.5% and 87.5% in the text as well as in the abstract.

### Finding and repairing references

- Added: `find-refs "<topic>" -j <journal>` finds papers through OpenAlex, confirms each DOI at Crossref, leaves out retracted, unregistered and duplicate works and writes them in the journal's format. With `-p`, `-r` or `--doi` it names papers that several entries of a reference list cite but the list leaves out.
- Added: `verify-refs --fix -j <journal> -o FILE` rewrites a failing reference from the registered record when title and first author name the same paper, prints before and after and names in-text citations that must change. Only the file named with `-o` is written.
- Added: `convert-refs --sentence-case` puts titles in Title Case or ALL CAPS into sentence case and lists every change.
- Added: `analytics` shows the reference profile: recent papers, share of the most cited and of the target journal (`-j`), and the authors' own papers, next to values measured on 96 published papers. They are no journal rules.
- Added: `verify-refs` names the published version of a cited preprint and suggests the right DOI when a title carries the DOI of another paper.
- Fixed: a reference with invented authors to an ACI paper no longer passes. Crossref lists no authors for most ACI papers, so their author lists are read from OpenAlex. `ref-from-doi` prints them and says which authors and pages need a check. Committee papers keep the committee as author.
- Fixed: `verify-refs` asks Crossref for up to 50 DOIs at once, so long lists no longer fail on rate limits.
- Fixed: a paper retracted after its first check is found: stored records are renewed after 30 days, and older ones are used only with `--offline`.
- Fixed: arXiv, Zenodo and other DataCite DOIs are read from DataCite when doi.org serves no metadata.
- Fixed: `verify-refs`, `validate-refs` and `convert-refs` accept a text, .bib or JSON list and the references of a run without a manuscript.
- Fixed: titles that contain quotation marks, also with the corrected paper in brackets (`Erratum to “...” [Eng. Struct. 95 (2007) 9-27]`), articles without page numbers and volumes equal to the year are read and converted correctly.
- Fixed: about 200 more words are abbreviated as in the ISSN word list (Eng. Fail. Anal., Struct. Multidiscip. Optim., Comput. Geotech.), and lower-case journal names are capitalised.
- Fixed: old BibTeX font switches (`{\em Bulletin}`) no longer leave letters behind.
- Fixed: citations of committees and standards (ACI Committee 522, BS EN 1008, KS F 2405, ASCE 7) find their entry in the reference list, and a product name with a year (MacBook Air (2022)) is prose in a paper that cites by number.

### Revision and resubmission

- Added: `paperfactory revision markup` writes the revised paper as a Word file with real tracked changes against the submitted one (words, equations, pictures, tables, paragraph format), or with `--format latex` through latexdiff when it is installed.
- Added: `paperfactory revision check` compares the responses with both versions and names quotations, sections, figures, tables, citations and corrected values that the revised paper does not have, plus unchanged sentences whose section, figure or table number has moved. It also lists changes no response mentions.
- Added: `paperfactory renumber` numbers figures, tables and references in the order of first citation, together with files, captions, claims and every mention, and adapts the Korean particle after a number.
- Added: `paperfactory venues` lists, after a rejection, what each journal or conference would still need, least work first.
- Added: `revision letter` writes Word when `-o` ends in .docx, quotes the changed text under each response (`--new`) and cites page and line of the PDF it writes beside the letter (`-j`).
- Added: `revision init` keeps the submitted paper and its figure files next to the record, and `cover-letter --record` writes the letter of a revised version.
- Changed: the response letter numbers comments within each reviewer and no longer prints [MAJOR]/[MINOR] or the status line.
- Fixed: `revision diff` pairs tables by caption and cells, so one inserted table no longer marks every later table as modified, and reports changed table notes.
- Fixed: citation renumbering and conversion also update table notes.

### References

- Fixed: `verify-refs` and `finalize --online` no longer accept retracted or withdrawn papers or retraction notices (Crossref `updated-by`/`update-to` and the title prefix); an expression of concern is a warning.
- Fixed: the Crossref bibliographic search (suggestions for references without a DOI) works again; Crossref rejects `journal-issue` in `select` with HTTP 400.
- Added: `verify-refs` warns when the journal differs from the registered one and when registered co-authors are missing from a reference without et al.
- Fixed: `ref-from-doi` heads edited books with their editors, standards and reports without authors with the publisher and splits DataCite names; a doi.org metadata timeout is no longer cached.
- Fixed: DOIs that contain `<...>` (AMS, old Wiley) are kept whole.
- Fixed: corporate authors (ACI Committee 318, Architectural Institute of Japan, ministries, fib) are parsed in every layout.
- Fixed: the designation of a standard (EN 1992-1-1) is printed at all 138 venues; 87 dropped it when the entry also had an author.
- Fixed: arXiv references and BibTeX `eprint` entries keep their identifier and get the arXiv DOI.
- Fixed: name suffixes (Jr., III), hyphenated given names (I-C., I-Cheng) and names such as O'Brien are parsed.
- Fixed: FEMA, NIST GCR, ATC, PEER and NUREG report numbers and dated European standards (EN 1998-1:2004) are recognised.
- Added: Google Scholar MLA and Chicago strings and Scopus exports are parsed.
- Fixed: ISO 4 abbreviations for common journals (J. Mach. Learn. Res., Nat. Commun., Expert Syst. Appl., Sci. Rep. and others).
- Fixed: BibTeX titles keep inline math as text (P-Δ, 2nd, `m^{2}`) and escaped dollar signs.
- Fixed: 'in press' status is kept, and chapters keep all editors and their book when converted from ASCE or ACI.
- Fixed: `verify-refs` accepts correct ISO 4 abbreviations of the registered journal name.
- Fixed: LNCS entries without a period after the book title (`In: CVPR, pp. 1–9`), ACM article pages (`27:1–27:27`) and `Smith Jr., R.B.` are parsed. ACI book entries without quotation marks around the title are parsed when the publisher is recognised; others are kept as written.
- Fixed: `John Wiley & Sons, Inc., New York` no longer puts "Inc" into the place, and ACI entries keep "PhD thesis".
- Fixed: a Korean article with a DOI (`pp. 11-20, https://doi.org/... (in Korean).`) is read as an article, not a book, and `.bib` entries keep `(in Korean)`.

### Citations and reformatting

- Fixed: citations with a locator ([1, p. 45], (Kim and Lee, 2020, p. 45)) are recognised by the citation check, and reformat renumbers or converts them with the locator kept.
- Fixed: reformat to alphabetical numbered venues (CVPR, NeurIPS, KDD, ECCV and others) cites [n] in the text instead of (Author, Year).
- Fixed: reformat writes the target's own in-text form: no comma for Springer Basic, Building Simulation, JKCI, ISMB, AAAI and Earthquake Spectra, '&' for JAIK, brackets for SIGGRAPH, [KL20] labels for FOCS/STOC, superscripts for Structural Health Monitoring and JWEIK.
- Fixed: convert-refs -o with a journal key renumbers the citations, reference_records and registered claims together with the list.
- Fixed: the citation check accepts [Kim and Lee 2020], [KL20], (A et al. 2025, B et al. 2025), organisation names, compound surnames, initials, Jr./Sr. and text after the year.
- Added: warnings for a number that follows another entry's author (author_number_mismatch) and for dangling or uncited numbers in the superscript and (1,2) forms of Structural Health Monitoring and JWEIK (own_form_mismatch).
- Fixed: reformat uses matching reference_records, rewrites citations in every exported text field, claims, comparisons and limitations, prints plain years in numbered lists, and lists only the current target's warnings.
- Added: `convert-refs --journal` names the journal the manuscript is written for, so superscript and (1,2) citations are converted too.
- Added: brackets that may be citations but are ambiguous (`[see 8]`, `[see, e.g., 2]`, `range [1, 2]`) are counted for a manual check.
- Changed: practical_applications and research_significance are included in the citation check; alphabetical numbered lists no longer get the 'renumber the list' warning.

### Quality gates

- Fixed: unfilled declaration templates ([NAME OF TOOL / SERVICE], [REASON]), [REF], [?] and 'Fig. ??' now fail the placeholders gate; prose about TODO comments or a TBD abbreviation no longer does.
- Added: `table_numerals` warning when the text cites "Table 1" at a venue that prints "TABLE I", or the reverse.
- Fixed: AI, data-availability and competing-interest sections under each venue's own title, and Korean statements in 감사의 글 or under Korean headings, are recognised.
- Fixed: Korean headings such as 'Ⅰ. 서 론', '5. 결 론 및 제언', '들어가며' and '맺는말' are recognised.
- Changed: at conferences, Introduction and Conclusion are required only where the venue's guideline lists them; an unsectioned ISSCC draft can pass.
- Added: critical checks for sections a venue makes mandatory (ACL, EMNLP and NAACL Limitations; CCS and USENIX Security Open Science; CoNEXT ethics statement) and for ISSCC's character limits.
- Added: critical checks for the English title, English keyword count and Korean-abstract limit of Korean-language journals.
- Added: a manuscript written in Korean fails at an English-language venue; reformat_paper moves the English title, abstract and keywords to the front and says what must be translated.
- Fixed: the figure gate counts only distinct, readable image files and no longer accepts files that exist only in the project folder, which the exporters could not open.
- Added: manually_verified_references lets authors confirm a standard, book, report, thesis, web page or proceedings paper without a DOI; the report names each one. Journal articles without a DOI still fail.
- Added: figure format and resolution problems are listed once in the submission report as an advisory item.
- Fixed: comparisons citing a single author, Kim(2013), accented or Korean names, and (1,2) in JWEIK are counted.
- Added: `figure_order` check: critical when numbered files are in text order (`fig_1`, `fig_10`, `fig_2`), a warning for another order; and a `raw_latex` warning for LaTeX that would be printed literally or a reference to an undefined label.

- Fixed: leftover TODO, TBD or XXX in English or Korean prose fails the placeholders gate; text about TODO/FIXME comments, quoted prompt slots, [CITE]/[REF] tokens and a TBD acronym the paper defines do not.
- Changed: a Korean abstract over its character limit only when spaces are counted is a warning, except for JWEIK (`korean_abstract_chars_with_spaces`).
- Changed: a mandatory section needs text and may stand in an appendix; truncated images are not counted as figures.

### Evidence, statistics and helpers

- check-evidence marks a claim as needs_attention when it prints numbers but none matches the linked numeric result at the printed rounding; set "derived": true on a link whose value the text does not print itself.
- Bounds ("exceeds 90%", "5% 이하", "90%를 초과"), unit prefixes (45300 as 45.3 kN, 27e9 as 27 GPa), LaTeX thousands separators and powers of ten match the linked value.
- A bound no longer hides a number printed right before it: "4.1%, below the 5% limit" contradicts a value of 3.2.
- Evidence ZIPs of earlier releases still verify: they are rechecked with their own rules, and the JSON result then has legacy_rules: true.
- check-evidence names the new passage when a claim's text has moved, and accepts claims in Practical Applications, Research Significance and the novelty statement.
- format_apa prints the difference with its CI and the effect size with its own CI; bootstrap results other than a mean are labelled 'estimate'.
- Constant differences are reported as 'zero variance: test undefined' instead of t = 1.5e16.
- paired_5x2cv_ttest rejects a (2, 5) array instead of pairing the wrong folds.
- revision address rejects a blank response, 'Major revision' counts as major, and a response without manuscript changes says so in the letter.
- revision diff counts renamed sections and subsections.
- The abstract generator keeps results introduced by 'According to Fig. 4,' or 'In Table 2,', drops sentences with \\ref or \\eqref, and removes asterisk markup.
- Skeletons for the 13 Korean-language journals have Korean section headings and placeholders for the English title, authors, abstract and keywords.
- recommend_statistical_tests no longer adds a one-sample effect size to a correlation and rejects paired 2-D data without groups.
- A Korean topic without a match in the data-source catalogue gives a warning that the keywords are English.
- Added: skeletons contain the sections a venue makes mandatory.

### Word, PDF and shared layout

- Fixed: matrices, cases, braces, stacked scripts, \top, \lVert and starred operators export as real equations in Word and PDF; math that cannot be converted is named in a warning.
- Fixed: math inside ^{...} or _{...} no longer crashes an export or prints another formula's symbol.
- Fixed: equation, align, gather, multline and eqnarray environments in body text become numbered equations with working \label/\eqref.
- Fixed: headings the author already numbered ("1 Introduction", "I. INTRODUCTION") are not numbered twice, and headings that start with a quantity keep it.
- Fixed: `\nonumber`, `\notag` and row spacing (`\\[6pt]`) in display math no longer disturb the text or the equation numbers.
- Fixed: table rows given as dicts follow the header names.
- Added: tables[].notes is printed under the table in Word, PDF and LaTeX.
- Fixed: nested lists keep their levels in Word, PDF and LaTeX.
- Fixed: Word tables repeat the header row, keep rows whole and stay with their caption; PDF headings stay with the text that follows.
- Fixed: PDF falls back per character to a font that has the glyph and names characters that none has.
- Fixed: numbers added by number_equations() are not printed twice, and display math in captions and cells is typeset inline.
- Fixed: create_table_figure() renders math, scripts, italic and bold.
- Changed: jaik, jkibc, ksce_kr and neurips tables have no vertical rules in Word; every conference except AAAI, ISSCC and the VLSI Symposium numbers its headings in its own form ("1 Introduction", "1. Introduction", or "I. / A. / 1)" at IEEE venues), and JWEIK has "I." chapters; the Techno-Press journals and jktua place figures and tables after the paragraph that cites them, and so do conferences without a placement rule (they were put after the references).
- Fixed: IEEE venues number tables with Roman numerals (`TABLE I`); a caption typed "TABLE II" and references such as "Tables I and II" are understood.
- Fixed: LaTeX floats placed near their first citation keep their numbers when they are cited out of order; "Table V in [1]" is not taken for a table of the paper.

### LaTeX

- LaTeX: tables longer than about one page (and long notation lists) continue over pages with the header repeated instead of losing rows at the bottom of the page.
- LaTeX: tables too wide for the page are scaled down instead of printing columns over each other.
- LaTeX: title pages of article- and ASCE-class venues list each affiliation once with superscript markers and wrap the author line; papers with ten or more affiliation notes no longer fail with "Counter too large".
- LaTeX: article-class venues print the reference list exactly as written in the paper, in the journal's format, including "(in Korean)" and alpha labels (FOCS, STOC). The .bib file is still written.
- LaTeX: citations that match the reference list become \cite/\citep commands when the printed text stays the same; all other citations stay as text.
- LaTeX: more symbols, units, fractions and accented letters compile under pdfLaTeX, amssymb is loaded for ASCE journals, and one warning lists any character pdfLaTeX cannot set.
- LaTeX: URLs are clickable and can break across lines, and long file paths can break after a slash or underscore.

### CLI, web UI and pipeline

- Added: `export --blind` and `finalize --blind` also write a copy for anonymous review to a `review` subfolder, without authors, affiliations, acknowledgments, funding or author contributions, and warn about removed sections and about names or self-identifying phrases left in the text. Figures are copied to `review/blinded_figures/` without their original names or image metadata; metadata in PDF, EPS and SVG files is only warned about.
- Added: the web UI can reopen a downloaded `revision_record.json`.
- Added: optional `cover_letter_novelty` text field; the cover letter signature is filled from the authors marked `corresponding`.
- Changed: `finalize` without `-r` or `-o` writes to `outputs/papers/<title>_<journal>/`, so two papers no longer overwrite each other's report, and it lists files left by an earlier run as out of date.
- Changed: `finalize` writes no cover letter for conferences; `cover-letter` addresses the program chairs there.
- Changed: an installed wheel stores runs, CLI exports and saved figures under `outputs/` in the current folder instead of site-packages. A repository checkout is unchanged.
- Changed: names in `utils` load on first use, so light commands such as `paperfactory --version` start in about 0.1 s instead of 1.7 s.
- Changed: the web UI needs Streamlit 1.43 or later.
- Fixed: figures from a folder or glob follow their numbers (`fig_2` before `fig_10`), so captions match with ten or more figures. Paths given one by one keep their order, except a list in text order, which is put in number order with a warning.
- Fixed: the PNG that `save_figure` writes beside a vector figure is no longer counted as a second figure.
- Fixed: `import-bib` and `step complete --references` refuse a .bib file without entries instead of emptying the reference list.
- Fixed: a new revision record in the web UI keeps answers only for unchanged comments.
- Fixed: the web UI export uses the figures that Quality Check used, shows all warnings, and downloads no longer clear the page.
- Fixed: saved runs give the same check result from any folder, and `check-evidence -r` finds the result files.
- Fixed: `step revert` saves the discarded outputs to `pipeline_state.before_revert_<time>.json`.
- Fixed: figure names with commas, and every form of `paper_content['figures']` that `check_paper()` accepts, work in the CLI.
- Fixed: `--response-file` and `--changes-file` accept CP949 and UTF-16.
- Fixed: `status` without `-r` opens the run that `runs` lists first, also when its folder was renamed.
- Fixed: `step --paper` keeps a different result file already in the run as `<name>.replaced_<time>.json`.
- Changed: commands warn about unreadable runs, point to runs left beside an earlier installed version, and print library warnings as `Warning: ...`.
- Fixed: JSON files keep their permissions when rewritten.
- Fixed: the Docker image includes a Korean font, and CI uses the pinned ruff version.
- Changed: `verify-refs --strict` accepts references confirmed in `manually_verified_references`; `export --strict` also stops for unreadable or repeated image files.

### Guidelines

- ICML follows the 2027 cycle: a generative-AI declaration is now a critical requirement (`AI Disclosure Statement`), with the new submission quotas, the USD 20 fee and the 2027 dates. Page limits and template are still the 2026 values because icml.cc could not be read.
- SODA: no page limit, single-column SIAM style and final-version rules from the SODA 2027 camera-ready page; double-blind review from a search excerpt of the SIAM page. RTSS and EMNLP list their 2027 dates.

## [1.10.0] - 2026-12-22

- New example [`examples/measured_concrete`](examples/measured_concrete/README.md) on measured data: the 1,030 specimens of the UCI Concrete Compressive Strength dataset (CC BY 4.0). A random forest's RMSE is 4.83 MPa with random folds and 6.04 MPa when each of the 428 mixtures stays in one fold.
- Fixed: the `page_limit` warning for conference papers assumed 550 words per page and half a page per figure or table, so a paper of the venue's own minimum length was reported as too long at most venues (SC: 18 pages against a limit of 10). The estimate now follows the template (1,000 words per two-column page, 500 per single-column page, 0.15 page per float, fitted to the sampled accepted papers) and leaves references out.
- Fixed: `reference_style_family()` read "unnumbered" as numbered, which gave SIGGRAPH and SIGGRAPH Asia a false reference-style warning, and missed "author-year" and "numeric", so ACL, EMNLP, NAACL, ISMB and ICFP had no citation-style check.
- Fixed: the evidence ZIP links in the README pointed at a release that does not exist yet; they now follow the latest release.
- The remaining 65 KIISE S-grade conferences, checked on 2026-12-18 (sources, sampled papers and open questions in `guidelines/SOURCES.md`), so all 73 S-grade venues are bundled (138 venues: 62 journals, 76 conferences): `acl`, `emnlp`, `naacl`, `ismb`, `miccai`, `icfp`, `oopsla`, `popl`, `pldi`, `cav`, `lics`, `focs`, `stoc`, `soda`, `socg`, `podc`, `crypto`, `eurocrypt`, `ccs`, `ndss`, `sp`, `usenix_security`, `ase`, `fse`, `icse`, `issta`, `osdi`, `nsdi`, `fast`, `usenix_atc` (ACM SIGOPS ATC 2026 call; USENIX ATC ended in 2025), `sosp`, `eurosys`, `sigmetrics`, `asplos`, `hpca`, `isca`, `micro`, `pact`, `dac`, `sc`, `ppopp`, `rtas`, `rtss`, `conext`, `infocom`, `mobicom`, `mobisys`, `sigcomm`, `icde`, `sigmod`, `pods`, `vldb`, `icdm`, `cikm`, `sigir`, `wsdm`, `www`, `chi`, `uist`, `siggraph`, `siggraph_asia`, `ieee_vr`, `ismar`, `ieee_vis` and `ubicomp`.
- New reference renderers reproducing the stored examples: `ieeetran` (every author, `, and` before the last), `acl` (ACL Anthology, year after the authors), `lipics` (bare number label, `doi:X.`), `alpha` (`[BDS22]` labels, sorted by label), `acmtog` (unnumbered ACM), `vgtc` (IEEE VGTC abbrv-doi, `doi: X`) and `oup` (Bioinformatics author-year, three authors then et al.). `references.renderer_options` (`doi_format`, `month`) prints PACMPL's `(Oct. 1979)` and `doi:10...` with `acm`; `lncs` now puts a period before the DOI (`(2023). https://doi.org/...`). The parser keeps the month of ACM tails, reads journal names with a colon in natbib tails and strips bare-number and alpha labels.
- `validate_references()` and the Word exporter recognise bare-number (`1 Kim ...`, LIPIcs) and alphanumeric (`[KL22]`, `alpha`) list labels; Word adds no `[n]` label in an `alpha` list.
- Venues that do not accept text written by generative AI (`ismb`, `osdi`, `nsdi`, `fast`, `usenix_atc`) set `submission_notes.ai_text_prohibited` with the rule in `ai_text_rule`; the new critical check `ai_text_policy` (and its checklist item and reformat warning) fails until `paper_content["text_authorship"]` is `"human"`.
- Conference venues, checked on 2026-12-18 (sources, sampled papers and open questions in `guidelines/SOURCES.md`): ISSCC (`isscc`), the Symposium on VLSI Technology and Circuits (`vlsi_symp`) and IEDM (`iedm`), and the KIISE S-grade software conferences CVPR (`cvpr`), ICCV (`iccv`), ECCV (`eccv`), NeurIPS (`neurips`), ICML (`icml`), ICLR (`iclr`), AAAI (`aaai`) and KDD (`kdd`). Guidelines take `venue_type` (`"journal"` by default or `"conference"`), `manuscript_structure.page_limit`/`page_limit_note`, `min_figures`, `min_tables`, `min_references`, `anonymous_review`, `submission_notes.checklist` and `indexing.kiise_grade` (`"S"`/`"A"`, with `kiise_source`).
- The critical minimum gates read the venue: `min_figures()`, `min_tables()` and `min_references()` join `min_body_words()` in `utils/quality_checker.py` and are used by `check_paper`, the submission checklist and the pipeline step gates (journals keep 6,000 words, 6 figures, 3 tables and 15 references). `page_limit` adds a `page_limit` warning (rough single-spaced estimate), `anonymous_review` a checklist reminder to remove author names, affiliations, acknowledgments and funding from the review copy, and a mandatory venue checklist (NeurIPS Paper Checklist, AAAI Reproducibility Checklist) a checklist item.
- Reference renderers `ieee` (ISSCC/VLSI/IEDM, title-less entries when no title is given), `cvf` (CVPR, ICCV, NeurIPS), `iclr`, `icml`, `lncs` (ECCV), `aaai` and `acm` (KDD) reproduce the stored examples. The parser reads full given names (`Ondřej Chum and Jiří Matas.`), natbib tails (`Journal, 30(8):1472–1482, 2008.`), ACM tails (`Journal 46, 12 (2024), 8580–8599.`), LNCS entries (`Surname, I.: Title. Journal 32(11), 1231–1237 (2013)`) and title-less IEEE entries (`S. Datta et al., Science, vol. 378, pp. 733-740, 2022.`).
- `paperfactory journals` shows the venue type and KIISE grade, and `--kiise S` lists the KIISE S-grade conferences; `list_journals()` reports `venue_type` and `kiise_grade`.
- New journals, checked on 2026-12-18 (sources and open questions in `guidelines/SOURCES.md`): Techno-Press SCIE *Wind and Structures* (`was`), *Computers and Concrete* (`cac`), *Earthquakes and Structures* (`eas`) and *Smart Structures and Systems* (`sss`) on the 2026 Techno-Press guide and the `technopress` renderer (SJR 2025: Q2, Q2, Q3, Q2), and two Korean-language KCI journals with the bilingual gates: 한국도로학회논문집 (*International Journal of Highway Engineering*, key `ijhe`, alias `ksre`) and 한국터널지하공간학회 논문집 (*Journal of Korean Tunnelling and Underground Space Association*, key `jktua`, alias `kta`).
- Reference renderers `ijhe` (`Martilla, J. A. and James, J. C. (1977). "Importance-performance analysis." *Journal of Marketing*, Vol. 41, No. 1, pp. 77-79.`) and `jkta` (`5. Lee, Y.J., Bassett, R.H. (2007), “Title”, Journal, Vol. 22, No. 3, pp. 325-342.`). Author-date lists can carry serial labels: they are sorted alphabetically, numbered in that order, and Word keeps the labels. A book tail written `Publisher, Place (Country)` is read with the place last.
- Eight more SCIE, SJR 2025 Q1 journals, checked on 2026-12-16, each with its own reference renderer reproducing the stored examples: *Computer-Aided Civil and Infrastructure Engineering* (`cacaie`, Elsevier from 2026, APA 7 with bare article numbers), *Bulletin of Earthquake Engineering* (`bull_earthq_eng`, `springer_basic`), *Materials and Structures* (`mater_struct`, `springer_basic_numbered`), *Building Simulation* (`build_simul`), *Engineering, Construction and Architectural Management* (`ecam`, `emerald_harvard`), *Structural Control and Health Monitoring* (`struct_control_hm`, `wiley_chicago_numbered`), *Structural Health Monitoring* (`struct_health_monit`, `sage_vancouver`) and *Earthquake Spectra* (`earthq_spectra`, `chicago_author_date`). Title capitalisation is kept as given. The parser reads Chicago `Journal 27, no. 8 (2020): 1–10`, Emerald `Vol. 27 No. 8`, journal names containing a comma, `(Place: Publisher, Year)` groups, `In:` containers and `pp` without a point in more layouts, and "edn" editions; a web page with a publisher is read as a book.
- Eight more SCIE, SJR 2025 Q1 Elsevier journals, checked on 2026-12-16: *Composites Part B* (`compos_part_b`) and *Reliability Engineering & System Safety* (`reliab_eng_syst_saf`, 200-word abstract) in Vancouver; *Mechanical Systems and Signal Processing* (`mech_syst_signal_pr`), *Advanced Engineering Informatics* (`adv_eng_inform`) and *Probabilistic Engineering Mechanics* (`probab_eng_mech`) numbered with titles; *Tunnelling and Underground Space Technology* (`tunn_undergr_space`) and *Journal of Fluids and Structures* (`j_fluids_struct`) in Elsevier Harvard; *Sustainable Cities and Society* (`sustain_cities_soc`) in APA 7. The journal abbreviation table gains "Tunn. Undergr. Space Technol.", and journal names with a colon (*Composites Part B: Engineering*) are parsed as journals in every layout instead of as "Place: Publisher" books.
- New journals, all SCIE and SJR 2025 Q1, checked on 2026-12-16 (sources and open questions in `guidelines/SOURCES.md`): ASCE *Journal of Bridge Engineering* (`asce_jbe`), *Journal of Materials in Civil Engineering* (`asce_jmce`), *Journal of Construction Engineering and Management* (`asce_jcem`) and *Journal of Computing in Civil Engineering* (`asce_jcce`) in ASCE author-date style with ASCE's AI disclosure; Elsevier *Cement and Concrete Research* (`cem_con_res`), *Energy and Buildings* (`energy_build`) and *Building and Environment* (`build_environ`) numbered with titles, and *Composite Structures* (`compos_struct`), *Structures* (`structures`) and *Soil Dynamics and Earthquake Engineering* (`soil_dyn_earthq`) in Vancouver. Energy and Buildings requires a graphical abstract and Composite Structures bans AI artwork; both are critical gates.
- Code has no `#` comments any more (tool directives and shebangs excepted), and the ponytail skills (`ponytail`, `ponytail-audit`, `ponytail-review`, MIT) are vendored under `.claude/skills/`; CLAUDE.md and CONTRIBUTING.md state both rules.
- Fixed (ponytail audit): an older revision round no longer overwrites `revision_record.json`; `revision diff` sees English front matter (`title_en`, `abstract_en`, `english`) and sections at any depth; Korean comparison and limitation sentences are counted by the gates; analytics, abstract generation and `abstract`/reformat checks accept paragraph lists and bilingual abstracts; one-sided CIs print as infinity; paired designs with missing values are rejected; `format_p_value(0.049999)` no longer prints 0.0500; LaTeX math escapes `%`; "Jr." suffixes are kept and stale `2020a` letters cleared; narrative and nested citations convert between numbered and author-date; vector figures get a 300-dpi PNG twin that Word, PDF and graphical abstracts embed; the Step 3 gate rejects folders; dead helpers removed.
- Journal indexing: guidelines record the Web of Science index (all 19 English journals are SCIE), the KCI level of the eleven Korean-language journals (대한토목학회논문집 and 대한건축학회논문집 우수등재, the rest 등재) and the SJR 2025 quartile per Scopus category (from the SCImago journal pages, 2026-12-16) in an optional `indexing` block with source links; `list_journals()` reports `wos_index`, `kci`, `kci_level`, `sjr_year`, `sjr_quartile` and `sjr_categories`, and `paperfactory journals --q1 [--index SCI+SCIE|ESCI|KCI]` lists the matching journals. Fifteen of the bundled journals are SJR Q1.
- New journals: *Steel and Composite Structures* (key `scs`) and *Structural Engineering and Mechanics* (key `sem`), SCIE journals of Techno-Press, checked on 2026-12-16 against the 2026 Techno-Press guide, template and 2025-2026 papers.
- Reference renderer `technopress` (2026 guide): `[1] Mojtabaei, S.M., Becque, J., Hajirasouliha, I. (2021). Title. Journal of Structural Engineering, 147(4), 04021013. https://doi.org/....`
- `verify-refs` explains DOIs that resolve without metadata (Techno-Press after 2017) instead of calling them registered outside Crossref.
- New journals: *International Journal of Concrete Structures and Materials* (Korea Concrete Institute, Springer Nature, key `ijcsm`) and *International Journal of Steel Structures* (Korean Society of Steel Construction, Springer Nature, key `ijss`), the first SCIE journals of Korean societies, checked on 2026-12-16 against the official submission guidelines and 2025-2026 papers. Both use APA 7; Springer Nature's ban on AI-generated images is gated.
- APA proceedings and edited books keep their volume: `In Proceedings of ICML (Vol. 119, pp. 1426–1436). PMLR.` and `In W. Frost (Ed.), Handbook of turbulence (Vol. 1, pp. 237–280).` are read and written with the volume and the publisher.
- New journals: 한국건설관리학회 논문집 (*Korean Journal of Construction Engineering and Management*, key `kjcem`, alias `kicem`) and 한국풍공학회지 (*Journal of the Wind Engineering Institute of Korea*, key `jweik`, alias `weik`), checked on 2026-12-16 against the official rules and 2026 papers (differences in `guidelines/SOURCES.md`).
- Reference renderers `kjcem` (`Fischler, M.A., and Bolles, R.C. (1981). "Title." *Communications of the ACM*, 24(6), 381-395. https://dx.doi.org/...`) and `weik` (`1. Lee, S. and Ham, H.J., “Title”, Journal, Vol.27, No.1, pp.77-84, 2011.`). The parser reads a society between the journal and `vol(issue), pages` (`Journal, ASCE, 118(6), 820-833`).
- "Did you mean" ranks a swapped pair of letters (`jweai` → `jweia`) before two substitutions.
- Crossref author lists drop Korean affiliations deposited as authors (`㈜…연구소 사장, 공학박사`), which made every 10.37109 (WEIK) DOI a title/author mismatch.
- New journals: 한국건축시공학회지 (*Journal of the Korea Institute of Building Construction*, key `jkibc`, alias `kibc`) and 한국방재학회논문집 (*Journal of the Korean Society of Hazard Mitigation*, key `jkosham`, alias `kosham`), checked on 2026-12-16 against the official rules and 2026 papers. JKIBC requires a generative-AI disclosure before the references.
- Reference renderers `jkibc` (NLM with full journal names, abbreviated page ranges and `[doctoral dissertation]`: `3. Kim TH, An SJ. Title. Journal of the Korea Institute of Building Construction. 2018 Dec;18(6):577-84.`) and `kosham` (`Atkinson, G.M., and Boore, D.M. (2006). Title. Journal, Vol. 96, No. 6, pp. 2181-2205.`). NLM lists drop hyphens from initials (`Lee JH`), read a standard number as the head (`KS F 2527. Title. Place: Publisher; 2024.`), and the parser recognises Korean standards with a division letter (`KS F 2527`); COSEIK books read `2nd ed.`.
- New journals: 한국구조물진단유지관리공학회 논문집 (*Journal of the Korea Institute for Structural Maintenance and Inspection*, key `jksmi`, alias `ksmi`) and 한국전산구조공학회 논문집 (*Journal of the Computational Structural Engineering Institute of Korea*, key `jcoseik`, alias `coseik`), checked on 2026-12-16 against the official rules and 2026 papers (differences in `guidelines/SOURCES.md`).
- Reference renderers `jksmi` (`Barone, G., and Frangopol, D. M. (2014), Title, Structural Safety, Elsevier, 48, 40–50.`) and `coseik` (`Elkady, A., Lignos, D.G. (2015) Title, Earthq. Eng. Struct. Dyn., 44(8), pp.1289~1307.`); the parser reads both layouts and "(in Korean, with English abstract)".
- `ref-from-doi` falls back to the metadata doi.org serves when Crossref does not know a DOI (KISTI-registered Korean journals such as JKSMI, JAIK and KSCE); a lower-case KISTI container title is replaced by the journal's name. NLM page counts are written "630 p.".
- New journals: 한국지진공학회 논문집 (*Journal of the Earthquake Engineering Society of Korea*, key `jeesk`, alias `eesk`) and 대한건축학회논문집 (*Journal of the Architectural Institute of Korea*, key `jaik`, alias `aik`), checked on 2026-12-11 against the official rules and 2026 papers (differences in `guidelines/SOURCES.md`).
- Reference renderers `nlm` (NLM/Vancouver: `1. Kim HH, Park JH. Title. J Earthq Eng Soc Korea. 2026 Nov;30(6):241-252.`) and `jaik` (`Kim, H. G., & Kim, J. P. (2024). Title, *Journal*, 36(6), 553-560.`) reproduce the journals' examples; the parser reads both layouts, including books, reports, theses and standards.
- Crossref records keep the publication month (used by `nlm`), and a nameless affiliation deposited as the first author is dropped. Years written `c2018` are recognised.
- New journals: 한국콘크리트학회 논문집 (*Journal of the Korea Concrete Institute*, key `jkci`, alias `kci`) and 한국강구조학회 논문집 (*Journal of Korean Society of Steel Construction*, key `jkssc`, aliases `kssc`, `kjoss`), two more Korean-language journals with English abstracts, captions and references. Both guidelines were checked on 2026-12-10 against the official rules and 2026 papers; where they disagree (JKSSC's "less than 100 words" abstract, JKCI's line-based abstract limit, DOIs missing from published lists) is recorded in `guidelines/SOURCES.md`.
- Reference renderers `jkci` (`Paulay, T., and Synge, A. J. (1982) Title. ACI Structural Journal 79(4), 257-269. (In Korean)`) and `jkssc` (`[1] Ga, N.D. (1996) Title, Journal, KSSC, Vol.11, No.1, pp.111-120 (in Korean).`) reproduce the journals' official examples. The parser reads both layouts, including theses, reports, standards and proceedings.
- Fixed: reports and theses did not survive a second rendering in several styles: APA "(Report CM-92)" and "[Ph.D. thesis, University]" stayed in the title, MDPI lost the report label, ACI typed a proceedings with a society as a journal article, and "Proceedings. Society; 2011" (Vancouver) was read as a journal. A journal entry with its publisher ("Journal, Elsevier, Vol. 379") was read as a book.

## [1.9.0] - 2026-12-09

- New journal: 대한토목학회논문집 (*KSCE Journal of Civil and Environmental Engineering Research*, key `ksce_kr`, aliases `jksce`, `ksce_jcer`), the Korean-language journal of the KSCE. The guideline was checked on 2026-12-08 against the official instructions and three 2026 papers; conflicts between them are recorded in `guidelines/SOURCES.md`.
- Guideline-driven gates for Korean-language journals: `abstract_language: "en"` applies the abstract limit to the English abstract (`abstract_en`), `min_body_words` replaces the 6,000-word minimum (2,500 eojeol for `ksce_kr`), and `english_elements` warns about Hangul in the English abstract, references or captions. The submission checklist mirrors these.
- Reference renderer `ksce_kr` reproducing the journal's examples ("Journal, KSCE, Vol. 40, No. 1, pp. 1-10"). The parser keeps an "(in Korean)" tag (`Reference.language`), reads a society after the journal name, "Edited by" chapters and "Title, Standard ASCE/SEI 7-16" reports.
- Fixed: book chapters with editors did not survive a second rendering in the ASCE, Elsevier Harvard, Elsevier Vancouver and Wiley styles (the editors or the "In" were lost, or the editor names were split); a place such as "New York, N.Y.: Plenum Press; 1977" was read as a journal.
- New example [`examples/demo_ksce_kr`](examples/demo_ksce_kr/README.md): the seismic benchmark written as a Korean paper for 대한토목학회논문집 (Korean body of about 2,600 eojeol, English abstract, tables, captions and 22 Crossref-verified references in the journal's style). `finalize --online` passes with "Ready to submit: YES".
- Fixed: letter-spaced Korean headings as KSCE papers print them (`1. 서 론`, `4. 결 론`, `결 론 및 제 언`) were not recognised as Introduction and Conclusions, so a correct Korean manuscript failed the critical section check.
- Fixed: `ref-from-doi` and `reference_from_doi()` gave the online-first year (Crossref `issued`) instead of the year of the printed issue, e.g. Vamvatsikos and Cornell (2002) came out as 2001. The issue year is now used; the other dates still match during verification. Unicode hyphens (U+2010/U+2011) in Crossref titles are written as "-".
- Fixed: the cover letter for a Korean manuscript quoted the Korean title and found no result sentences; it now uses the English title, abstract, keywords and author names.
- Docs: the roadmap lists PRs in order and explains why the demos stay on synthetic data (TPU records are "all rights reserved" behind an interactive page; NGA-West2 needs an account); the guide counts 16 bundled guidelines; every relative link in the Markdown files resolves.

## [1.8.0] - 2026-12-08

- Build and CI hardening: SPDX license metadata (`License-Expression: MIT`, setuptools 77+), GitHub Actions pinned to commit SHAs with Dependabot updates, job timeouts, checkout without persisted credentials, and a `.dockerignore` that excludes the same secrets and local artifacts as `.gitignore`. A test keeps the version in `pyproject.toml`, `cli.py`, `CITATION.cff` and this changelog identical.
- Write equations in LaTeX. Word gets editable numbered equations (OMML) with `\label`/`\eqref` references, PDF renders them with mathtext, and LaTeX uses `equation` environments. Lists, *italic*, **bold**, `^{}` and `_{}` markup now render in every format instead of leaking as raw characters.
- Give authors as records with affiliations, e-mail, ORCID and a corresponding author. Word and PDF print a title page with superscript affiliations; LaTeX uses `elsarticle` `\author`/`\affiliation`/`\cortext` or `\thanks`.
- PDF follows the guideline font size, line spacing, line numbers and heading styles, and embeds a Korean TrueType font. Korean manuscripts get bilingual front matter (`title_en`, `abstract_en`, `keywords_en`) and Korean section labels.
- Sections of any depth, Word Heading styles and document properties, journal caption styles, float placement (MDPI near first citation, ASCE/ACI one per page, ACI caption list), booktabs tables, and a self-contained LaTeX bundle with copied figures.
- `save_figure(..., journal_key=)` and `get_figsize(..., journal_key=)` follow the journal artwork rules; exporters warn when a figure file does not meet them (`check_figure_file`).
- Output names get a short title hash when the title is truncated or written in a non-Latin script, so two manuscripts never overwrite each other. The demo PDFs were regenerated under the new names.
- Add `utils/stats_utils.py` for Step 4 statistics (numpy/scipy only, JSON-serialisable results): the corrected resampled t-test for k-fold and repeated k-fold scores (Nadeau and Bengio, 2003), the 5x2cv paired t and combined F tests (Dietterich, 1998), McNemar, Wilcoxon and Friedman with Holm-adjusted post-hoc tests, Welch and repeated-measures ANOVA, percentile/BCa/cluster bootstrap CIs with a fixed seed, matching effect sizes, Holm/Benjamini-Hochberg adjustment, `compare_groups()` and `format_apa()`. A seeded simulation test shows the type-I error: 60.5% for a plain paired t-test on 10x10-fold scores, 5.0% for the corrected test.
- `recommend_statistical_tests()` takes `design=`, `cv_folds=`, `n_repeats=` and `y=`. Cross-validation fold scores now get the corrected test (pairwise with Holm for 3+ models) instead of a paired t-test or RM-ANOVA, and other paired recommendations warn about fold scores. Snippets reference only scipy and `stats_utils` (no statsmodels or scikit-posthocs), and the effect size matches the chosen test.
- Normality is reported per group instead of on the pooled data. Groups with n < 8 are labelled not testable. Correlation is recommended only when `y` is given. Missing group labels (None/NaN, including categorical columns) are dropped with a note instead of raising `TypeError`, and 2-D data with groups gets per-variable tests with Holm correction.
- `recommend_figure_type()` raises `ValueError` for an unknown `data_type` or `comparison` and accepts spellings such as `"time series"`. It adds `comparison="prediction"` (parity, residual and Q-Q plots), and its error-bar snippet now draws a 95% CI instead of the SD.
- Generated abstracts keep a quantitative result sentence, use per-part word budgets (purpose/methods/results/conclusions 25/25/35/15%), drop in-text citations and Fig./Table references, and honour the journal limit (`generate_abstract(..., journal_key=)`, `improve_abstract(..., journal_key=)`). Korean headings, cue words and eojeol counts work; `paperfactory abstract -g` exits 1 instead of printing an empty abstract.
- The default figure palette is now distinguishable in grayscale (first four colours >= 50/255 apart in luminance). New `get_styles()` pairs colours with dash patterns and markers, and `luminance()` reports a colour's grey level.
- `create_table_figure()` renders journal-style tables: horizontal rules only, no shading, serif font, caption above, measured column widths and wrapped cells (no overflow on long tables). `format_mean_std()` no longer prints a non-zero std as 0; new `format_number(..., sig_figs=)`, `format_p_value()` and `layout_table()`.
- `track_changes()` compares every field (title, abstract, keywords, highlights, tables cell by cell, references, figures, declarations) and reports `fields_changed`, `tables_changed`, `references_added`/`references_removed`. Response letters with pending comments are marked as drafts and never claim that all comments were addressed (`strict=True` refuses them). Revision records are written atomically per round (`revision_r{n}.json`, never overwritten); `address_comment()` saves them; new `save_revision()`/`load_revision()`.
- `generate_skeleton(journal_key=...)` follows the journal's section list and required items (ACI Research Significance, ASCE Practical Applications, EESD novelty statement, highlights, CRediT/Author Contributions, Funding, declarations). The review template plans six figures.
- The AI reviewer understands Korean manuscripts (gap, validation, table/figure, comparison, limitation and novelty cues), so Korean papers no longer get false major comments.
- New `utils.graphical_abstract.make_graphical_abstract()` composes a graphical abstract from result figures and a text panel with matplotlib, meeting the journal's minimum pixel size (JBE 1328 x 531 px).
- Find public datasets for all five supported fields. `utils/data_sources.py` is now a curated catalogue of 31 sources (was 7, wind and earthquake only), adding RC column test databases, bridge inventories, crack and construction-site image sets, concrete mix data, embodied-carbon EPDs, reliability benchmarks, hazard tools, building energy and thermal comfort datasets. Each entry records its access level, the provider's license, the DOI the provider asks you to cite and the date it was checked.
- `suggest_sources()` ranks by keyword phrases, so unrelated topics such as "lateral earth pressure" or "green roof" no longer get wind-tunnel databases. It accepts `field=` and `limit=`. New `list_fields()`, `resolve_field()` and `general_repositories()`; `list_sources()` accepts field aliases and raises `ValueError` for an unknown field instead of returning an empty list.
- `paperfactory sources` adds `--all`, `--list-fields` and `--limit`, shows license and citation DOI, and lists general repositories when nothing matches. Set `PAPERFACTORY_ONLINE_TESTS=1` to check every catalogue URL and DOI live.
- CLAUDE.md documents the real PaperBanana MCP parameters (`generate_diagram(source_context, caption, ...)`, `evaluate_diagram(generated_path, reference_path, context, caption)`) and limits PaperBanana to conceptual diagrams: data figures are always drawn from code with `figure_utils`. Allowed packages give the installable names (`torch`, `PyWavelets`). Step 1 loads guidelines through `load_guideline()`.
- The seismic demo compares fold accuracies with the corrected resampled t-test (Nadeau and Bengio, 2003) instead of a plain paired t-test, and has its own README. Its reference list (33 entries) passes `verify-refs --strict`.
- PDF export closes figure files after reading their size; the test suite runs clean with `-W error::ResourceWarning`.
- CI uses actions/checkout v7, setup-python v7, upload-artifact v7 and download-artifact v8 (SHA-pinned, verified against the upstream tags) and ruff 0.17.6 (also in pre-commit). Dependabot groups minor and patch updates into one PR per ecosystem; the project tree in the guide lists every module.
- Fix: the EESD novelty statement must have *less than* 100 words, as the guideline says; exactly 100 words now fails the critical `novelty_statement` check (`journal_requirements()` reports `exclusive: True` for "less than N words" notes).
- Fix: a plain author string with a top-level `affiliations` list or newline-separated string now reaches every exporter: LaTeX dropped the affiliations, a string was split into single characters, and Word/PDF printed affiliation markers (a, b / 1, 2) that no author carried.
- Tests: CLI flag semantics (`--strict` exit codes on passing and failing papers, `--json` shapes, `-r RUN_ID`, `-f` forms, `convert-refs`/`reformat` targets, rejected step outputs), Word layout per journal for all 15 guidelines (page size, margins, font, spacing, headings, page/line numbers, table rules, references, declarations, figures, affiliations), journal limits at their boundaries, hard-coded alias targets, `list_journals`/`validate_guideline` branches, an end-to-end run of the real CLI from `new` to `finalize`, and "mutant must be killed" checks for the critical gates.
- Tests are isolated from the developer's `PAPERFACTORY_*` settings (a custom guidelines folder no longer breaks the suite); CI fails below 93% coverage.

## [1.7.0] - 2026-12-07

- Follow rewritten claims across revisions using an optional persistent `claim_id`. Assign missing IDs with `paperfactory assign-claim-ids` or **Quality Check → Track rewritten claims**, then save the tracked manuscript and its baseline evidence ZIP before editing.
- Compare edited wording and source assessments alongside the earlier and revised claim numbers. The Nile example includes four persistent IDs. Existing evidence ZIPs continue to verify offline.

## [1.6.0] - 2026-12-07

- Track claim additions, removals, moves and edits across evidence ZIPs. The CLI and web app match registered claim text and show both claim numbers with the fields edited in that claim.
- Use `compare-bundles --claims-only` for a concise review or read `claim_diff` in JSON. The positional report comparison remains available for checking the entire report, including the review queue.

## [1.5.0] - 2026-12-07

- Compare two manuscript revisions offline with `paperfactory compare-bundles before.zip after.zip` or upload both evidence ZIPs in **Quality Check**. Each archive is verified independently before comparing the recomputed claim reports in registration order.
- Read full before-and-after values with `--json`, limit the displayed changes with `--max-differences`, or use `--fail-on-change` in an automated check.

## [1.4.0] - 2026-12-07

- Locate field differences in a rechecked evidence ZIP. The CLI and web app show the claim and evidence numbers, the JSON Pointer, and the saved and recomputed values.
- Read exact differences from `verify-bundle --json` or limit the number of rows with `--max-differences N`. An unreadable saved JSON report includes its parse error alongside the fresh claim results.

## [1.3.0] - 2026-12-07

- Recheck a downloaded evidence ZIP directly with `paperfactory verify-bundle FILE.zip` or upload it under **Quality Check**. Both recompute claims offline and show which saved reports agree.
- New ZIPs identify the manuscript in a versioned manifest. The reader also accepts the original v1.2.0 archives, including manuscripts renamed to avoid result-file collisions.
- The release workflow uses the same CLI command to verify its downloadable archives.

## [1.2.0] - 2026-12-07

### Manuscript evidence and reproducibility

- Trace registered claims to manuscript passages, JSON result values and external source locations. The CLI and web UI show differences and retain the reviewer, decision and reasoning for source assessments. Changing the passage or citation reopens the assessment.
- Export a standalone HTML report or an evidence ZIP containing the current manuscript, result files and the command to recheck it offline.
- Reproduce two forecasts from 100 measured annual Nile flows. The example includes all 20 held-out observations, both forecasts and their errors. The two synthetic engineering manuscripts also include the result files behind their selected highlights.
- Inspect the source and audit date for quality rules across 15 journal profiles. Online reference checks distinguish Crossref availability from a bibliographic mismatch. Cover letters include declarations supplied by the author.

### Changed (quality gates)
- **One severity model** for `check_paper`, `submission_checklist` and `review_paper` (documented in `utils/quality_checker.py` and CLAUDE.md Step 5). A failed *critical* check makes `passed` False, the checklist never `ready` (each failure appears as a required item; `ready` also requires `check_paper` to pass) and the reviewer never returns "Accept"/"Minor revision" (critical failures are major comments, warnings minor). Checklist items now carry `check` (the mirrored check name) and are `required` exactly when that check is critical; the result adds `quality` (passed, score, critical failures). `check_paper` adds `critical_failures`; every check reports its score `penalty`.
- **Score**: `100 − Σ weight × (0.5 + 0.5 × shortfall)` over failed checks with fixed weights (critical 20, warning 5, info 1) and partial credit by distance from the limit, banded so FAIL ≤ 59 < 60 ≤ PASS. Previously a FAIL with a body at 2.6 % of the minimum scored 88-90 and the cost of a warning depended on how many checks a journal had.
- **Journal-mandatory items from the guideline data are critical**: required highlights (count *and* character limit), keywords range when the journal lists Keywords, title length, graphical abstract when required, data availability where the guideline requires it, competing-interest declaration (sections / `submission_notes`), generative-AI declaration (`ai_declaration` / `ai_disclosure` / section), AI-generated artwork where forbidden (JBE; `ai_generated_figures`), EESD novelty statement (< 100 words), ACI Research Significance (≤ 100 words) and the ACI 12,000 word-equivalent cap (lower-bound estimate from `word_equivalents`; an upper-bound overrun is a warning). New warnings: ASCE title rule, EESD page estimate, ACI "AI for language improvement only", journals without AI rules but no declaration.
- **Figures**: only existing files count toward the 6-figure minimum (from `figures=` or the new `paper_content["figures"]`); missing files and figure files without captions are critical; caption-only counting is reported as a `figure_files` warning. `[PLAN]` captions are never counted.
- **Template placeholders**: new critical `placeholders` check (`[FILL ...]`, `[PLAN] ...`, `[OUTLINE]`, `[TODO]`, bare `TODO`/`TBD`/`XXX`, "lorem ipsum", tables without a filled row); empty tables no longer count toward the 3-table minimum, which is now critical (it was required in the checklist but a warning in `check_paper`). Skeletons add `[FILL]` AI / COI / novelty declarations.
- **References**: duplicates no longer count toward the 15-reference minimum (and are critical, as they were in the checklist); recency uses unique references. Reference-list style family and DOI coverage are warnings in `check_paper` and advisory in the checklist (Elsevier accepts any consistent style at first submission), so a numbered list for a Harvard journal no longer blocks `ready`. The entry-format item ("Reference entries follow the journal format", `validate_references`) is now the `reference_format` check of `check_paper` (critical outside Elsevier, a warning for Elsevier journals), which the checklist mirrors, so `check --strict` and `ready` agree.
- **Step 4 criteria in the manuscript**: `prior_comparisons` (sentences with a citation and a comparison cue outside the Introduction) and `limitations` (a Limitations section's items or limitation sentences), ≥ 3 each, as warnings; `paper_content["comparisons"]` / `["limitations"]` lists take precedence. The reviewer makes zero comparisons / limitations a major comment.
- **Reviewer**: reads every section and subsection of a category (methods split over several sections, Results and Discussion together); the validation rule depends on the study type (`study_type=` or detected: ML needs cross-validation/test set, numerical models need validation against tests/benchmarks, experimental papers none, review articles need no Methods/Results); thresholds without a journal match `check_paper` (15 refs, 50 % recent, 6 figures, 3 tables, 6,000 words). New optional `review_paper(..., study_type=None, quality=None)`.
- **Cover letter**: key findings are abstract sentences with result cues, never limitations or caveats; "complies with the guidelines", highlights, graphical abstract and AI-declaration sentences only when the checklist confirms them; no `entitled ""` for a missing title (a `UserWarning` names missing title/abstract/authors). New optional `novelty=`, `corresponding_author=`, `checklist=`, `figures=`; `submission_checklist(..., quality=None)` reuses a `check_paper` result.

### Added (quality gates)
- **`paperfactory finalize`** (`-p paper.json -j J` or `-r RUN_ID`, `-f`, `--online`, `--format`, `-o`, `--no-export`, `--strict-review`, `--complete-step`): runs `check_paper` (+ Crossref), the citation check, the checklist and the review; exports and writes `cover_letter.txt` only when nothing blocks; always writes `submission_report.json`/`.md`; exit 1 on any blocking issue (including caption-only figures).
- `--figures` accepts several paths, comma lists, quoted globs and folders; `paper_content["figures"]` is used when neither `-f` nor a run's `figure_paths` is given. `export` warns about placeholders and missing figure files and refuses them with `--strict`.
- `utils.quality_checker`: `journal_requirements()`, `resolve_figures()`, `find_placeholders()`, `count_prior_comparisons()`, `count_limitations()`, `critical_failures()`, `graphical_abstract_status()`, `compute_score()`; `utils.submission_utils.key_findings()`; `utils.ai_reviewer.detect_study_type()`.

### Fixed (quality gates)
- Conflict-of-interest item passed on any acknowledgment text; it now needs a COI field, heading or acknowledgment text that declares competing interests.
- A graphical abstract was accepted (and claimed in the cover letter) for any truthy value; it must be an existing image file (JBE: at least 531 × 1328 px).
- TPU demo (JWEIA) lacked the mandatory generative-AI declaration; added and the docx/pdf re-exported. Both demos pass every gate (100/100).

### Added
- **Reference verification** (`utils/reference_verifier.py`, `paperfactory verify-refs`): every reference is looked up on Crossref; a missing DOI, a DOI that does not exist, or a title / first-author / year that does not match the registered record is reported. Results are cached; offline mode uses the cache only. `paperfactory ref-from-doi` formats references from Crossref metadata so they are never hand-typed.
- **Citation consistency check** (`utils/citation_check.py`, `paperfactory check-citations`): in-text citations (`[1]`, `[2-5]`, `Smith et al. (2020)`) are matched against the reference list (dangling citations, uncited references, order of first appearance, citation system vs the journal), and `Fig.`/`Table` references against the figures and tables. Wired into `check_paper` (`citations` critical, `citation_format` warning).
- `check_paper(..., verify_references=True)` / `paperfactory check --verify-refs` add an online Crossref gate.
- **Pipeline step control from the shell**: `paperfactory step complete|save|revert|note -r RUN_ID` (outputs from `--references`, `--design`, `--code-outputs`, `--figures FILES|FOLDER`, `--analysis`, `--paper` or `--outputs JSON`; `--strict` enforces the step's quality gate). Paper commands (`check`, `review`, `checklist`, `export`, `check-citations`, `verify-refs`, `validate-refs`, `analytics`, `abstract`, `convert-refs`, `cover-letter`, `reformat`, `revision init`) accept `-r RUN_ID` instead of `-p` to use the run's `paper_content`, `figure_paths` and journal; `export -r` writes into the run folder. `status` shows the current step's quality gate.
- **Step quality gates**: `complete_step()` returns warnings based on the CLAUDE.md criteria (≥ 15 references / 50 % recent; novelty + ≥ 6 figure / 3 table plans; ≥ 6 existing figure files; ≥ 3 comparisons / 3 limitations; critical `check_paper()` checks); `strict=True` raises `StepGateError` without changing anything. New `PaperPipeline.update_outputs()` (save mid-step), `add_note()`, `check_step()`, `STEP_OUTPUTS`, `PaperPipeline(..., persist=False)` and `PaperPipeline.resume(run_id=...)` / run-folder paths.
- **Response-to-reviewers workflow**: `paperfactory revision init|status|address|letter|diff` (wrapping `utils/revision_tracker.py`), a Web UI Revision tab, and an "After Submission: Revision" section in CLAUDE.md.
- `utils/paper_io.py`: shared paper JSON reader for the CLI and the web UI (UTF-8 with/without BOM, UTF-16, CP949 fallback; `.docx`/`.pdf` get a clear message).
- Web UI: sidebar with a shared paper JSON and figure uploads/server paths (used by Quality Check, AI Review, checklist, citation check and Export); new References (format, citations, Crossref verification behind an explicit *online* button plus a cache-only button), Analytics (readability, section balance, abstract vs the journal's limit) and Revision tabs; LaTeX export as a `.zip` with `.tex`, `.bib` and figures.
- `.streamlit/config.toml`: 25 MB upload limit per file, usage statistics off. README documents publishing the Docker port on `127.0.0.1` only.
- CLI: `--debug` (tracebacks for unexpected errors), `review --strict` (exit 1 unless accept/minor), `--json` for `new`, `cover-letter`, `abstract`, `import-bib`, `convert-refs` and `templates`, `convert-refs -o`, `import-bib --into paper.json`, `abstract -o` (write the generated abstract back), `sources --field`.
- Word, PDF and LaTeX exports render the generative-AI declaration (`ai_declaration`), the CRediT / author-contribution statement (`credit_statement`, `author_contributions`) and `funding`, titled and placed as the journal lists them; when a journal does not list one, CRediT and funding go before the acknowledgements and the AI declaration immediately before the references (Elsevier policy). Previously the checker counted these fields as present while every generator dropped them.
- `guidelines/SOURCES.md` records, per journal, where each guideline value comes from (guide for authors, Crossref, CSL), the date it was checked and the open questions.
- New guideline fields: `manuscript_structure.word_limit` (checked as a `body_word_limit` warning), `highlights_recommended` and `practical_applications_required` (advisory checklist items), `abstract_word_recommended_minimum`; `utils.guidelines.reference_style_family()`.

- **Journal-exact reference formatting** (`utils/reference_model.py`, `utils/reference_styles.py`): one structured `Reference` model (authors with family/given, title, container, volume, issue, pages / article number, year, DOI, type article/book/chapter/conference/standard/report/thesis/web, publisher, place, edition, editors, URL, notes) and one parser for every layout the guidelines use, with a renderer per journal style (Elsevier with titles, Elsevier Vancouver, Elsevier Harvard, APA, ASCE, ACI numbered/parenthetical, Wiley, MDPI). Each renderer reproduces its guideline's `references.examples` exactly (`tests/test_reference_styles.py`). New `format_references(refs, journal_key)`; `convert_style()` also accepts journal keys.
- `utils/journal_abbrev.py`: offline ISO 4 journal abbreviations (curated table of civil-engineering journals + LTWA word rules), used where the guideline asks for abbreviated or full names.
- `utils/rich_text.py`: `*italic*`/`**bold**` markup for references; Word and PDF render it (and italicise journal names when the journal style does), LaTeX converts it to `\textit`/`\textbf`.
- `utils/citation_rewrite.py`: `reformat_paper()` rewrites in-text citations for the new list (`[n]` <-> `(Author, Year)`, renumbering in order of first citation).
- `import_bib_records()` / `paperfactory import-bib -j JOURNAL`: BibTeX entries are kept as structured records with their cite keys (`paper_content["reference_records"]`), which the LaTeX export writes back with their original keys and entry types.
- `validate_references()` checks entries against the journal's own format (author format, order of elements, journal abbreviation, author limit, numbering, alphabetical order, mixed styles), with `severity`, `code` and the `expected` entry; the checklist gains "Reference entries follow the journal format" (required outside Elsevier). `validate-refs --no-style`; `convert-refs --markup`; `reference_from_doi()` / `format_record()` accept a journal key and `ref-from-doi -j` uses that journal's exact format.

### Fixed
- **Seismic demo rebuilt** (`examples/demo_seismic_dl`). It cited 19 DOIs that were wrong or did not exist, quoted invented accuracies for prior studies, described nonlinear analyses, fibre models, NGA-West2 records and IDA that were never run (the data were random noise shifted by the label), stated wrong class counts and had dangling or uncited references. It now generates a physics-based synthetic dataset with NumPy/SciPy: 4,000 nonlinear shear-building models (3-12 stories, bilinear story springs) under stochastic ground motions (modulated, Kanai-Tajimi filtered white noise with a high-pass filter). Peak inter-story drift comes from explicit Newmark integration, which is checked against implicit Newmark for elastic models. Damage states use assumed drift thresholds, and the inputs are intensity measures and building attributes only, never the drift. The Methodology describes exactly what the code does, and every number in the text is computed. The 32 references are formatted from Crossref (Elsevier Vancouver), all `verify-refs` verified and cited `[n]` in order of first appearance. The comparison with prior work quotes only numbers from the cited abstracts and explains why they are not comparable.
- **TPU demo references** (`examples/demo_tpu_ml`). The list is now Elsevier Harvard (alphabetical, all authors, Crossref metadata), as JWEIA requires, instead of numbered. Full author lists, issue and pages were missing; they are added, and the first author of the 2025 CACAIE paper is corrected to Mohajeri Nav. Chen, Kopp and Surry (2003) is now credited as early ANN work instead of saying that Bre et al. (2018) "pioneered" it. Shelley et al. (2023) is described as quantifying NIST/TPU inter-database uncertainty, not "validating" TPU data. Claims that the titles and abstracts do not support (e.g. that Weng and German Paal found ML "significantly outperformed" empirical methods) are removed. Figures and tables are numbered in order of first citation, and a PDF is exported too.
- **`examples/sample_paper.json`** still contained the retracted leakage-era claims (R² 0.999/0.9999, "RF outperforms GB" against its own table, "data obtained from the TPU database", "consistent accuracy across directions"), paraphrased reference titles and no in-text citations. It is now a short, internally consistent summary of the corrected TPU demo (synthetic data, its actual metrics), with Crossref-verified Harvard references that are all cited.
- `check-citations` did not recognise compound surnames without a particle ("Mohajeri Nav et al. (2025)", "Weng and German Paal (2022)") and reported them as dangling citations; a capitalised word directly before the surname is now tried as part of it when the plain reading matches no reference.
- `verify-refs` / `convert-refs` misread Elsevier Harvard references ("J. Wind Eng. Ind. Aerodyn. 226, 105027.", the layout of the JWEIA guideline's own examples). The volume was taken as part of the journal name and the article number as the volume, so correct references were reported as `mismatch`.
- LaTeX export for ASCE (`ascelike`) failed in BibTeX with "Illegal, another \bibstyle command" with ascelike v2.3 (TeX Live 2023), which, like v3, sets `\bibliographystyle{ascelike}` itself. The generator no longer adds a second one.
- README: the demo descriptions no longer advertise unverified content ("22 refs ... no hard-coded findings"); both demos write `paper/paper_content.json` for `verify-refs` / `check-citations`.
- `validate-refs` printed 0-based reference indices; they now match the `[n]` labels.
- **`convert_style()` / `reformat_paper()` corrupted references written "X. Name et al., ..."** (10 of the 15 sample-paper references became "J (2020). Tian et al., ..."). The author block is now parsed with its "et al.", single letters are never taken for surnames, and anything the parser is unsure of is passed through unchanged.
- **`reformat_paper()` produced generic, APA-like lists** that matched none of the target journals (ASCE, ACI, Wiley, MDPI, KSCE, Harvard, Vancouver) and left references unchanged between numbered journals, while the checklist reported them as compliant. It now renders the target journal's layout (journal-name abbreviation, `2020a`/`2020b`, alphabetical or citation order) and updates the in-text citations.
- The LaTeX export used a second, weaker parser: issue-numbered, author-date and book references became note-only `@misc` entries and the `article`-class journals (ACI, EESD, MDPI) dropped every DOI (`unsrt`). The `.bib` now comes from the structured model and those journals use `unsrtnat` (DOIs and URLs printed). The `.tex` no longer sets `\bibliographystyle` for ASCE, which `ascelike` already does (v2.3 as well as v3): BibTeX stopped with "Illegal, another \bibstyle command".
- BibTeX import: Google Scholar initials (`Tse, KT` -> K.T. Tse), Scopus/WoS article numbers, ALL-CAPS journal names, editors of chapters, numeric editions, `urldate`/"Accessed" notes, `howpublished` URLs (now last) and "in press" notes.
- APA Markdown asterisks were printed literally in Word and PDF, and journal names were never italic.
- "Missing DOI" was reported for books and standards (43 of 45 guideline examples); it now applies to journal articles only.
- Round trips numbered -> author-date/APA -> numbered moved the year after the pages and could insert "(n.d.)" into the author field.
- SICI DOIs (`...25:12<1395::AID-EQE631>3.0.CO;2-G`) were truncated at "<"; `check_duplicates()` now also finds the same paper written in different formats (same first author, year and title).
- `validate_references()` iterated a dict's keys or crashed on a non-list `references` value.
- **Pipeline runs were not saved on creation**, so the documented `PaperPipeline(...)` → `PaperPipeline.resume(find_state())` flow crashed with a `TypeError` when no run existed, or silently resumed (and wrote step outputs into) an *older, unrelated* run. New runs are now saved immediately in an atomically reserved folder (two runs created in the same second no longer share a folder), and `resume()` raises a clear `FileNotFoundError` when nothing matches.
- **`complete_step()` wiped outputs stored earlier** (e.g. approving Step 1 without re-passing `references` emptied the list) and **silently dropped misnamed keywords** (`refs=`, `figures=`). Only the fields passed are written now; unknown or other-step keywords raise `ValueError` listing the allowed ones; wrong types raise `TypeError`.
- **Resumed runs saved to the stale `output_dir` stored in the JSON**: after the runs folder was moved, re-mounted or used from another working directory, progress went to the old (re-created) path. A loaded state is re-based on the folder it was read from (its `run_id` is the folder name), and `get_runs_dir()` is absolute.
- One malformed `pipeline_state.json` (e.g. `"steps_completed": null` or `5`) crashed `paperfactory runs`/`status` and blanked every tab of the web UI. Field types are validated on load (`null` → default, wrong type → `ValueError`); `list_runs()`, `runs` and the UI skip such runs with a warning.
- The CLI crashed with `UnicodeEncodeError` when its output was piped on Windows code pages (cp949/cp1252: em dashes, Korean topics, Greek letters); stdout/stderr are now UTF-8 with `errors="replace"`.
- Paper JSON saved with a UTF-8 BOM (Notepad, PowerShell) was rejected and CP949 files crashed the CLI and the web upload; `.docx` input, `"references": null`, unwritable output/runs folders and other I/O errors printed tracebacks. All now load or give a one-line `Error: ...` with exit code 1.
- One unreadable custom guideline file crashed `paperfactory journals`, `check -j` and the web UI; it is now skipped with a warning (`GuidelineError` names the file).
- `paperfactory abstract` ignored the journal's abstract word limit (always 250); `-j` now applies it (`-m` still overrides).
- A cover-letter test hard-coded the year 2026 and would have failed from 2027-01-01; reference fixtures used fixed years that would stop counting as "recent" after 2029.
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

### Changed
- Reference strings produced by `reformat_paper()` and `convert_style(..., journal_key)` follow the target journal exactly, so they differ from earlier releases (e.g. Elsevier with-titles page ranges use an en dash and the DOI ends with a period). `convert_style()` with `"numbered"`, `"author_date"` or `"apa"` keeps its earlier output, except that non-article details are now structured (an ASCE book "Chichester, UK: Wiley" becomes "Wiley, Chichester, UK" in numbered form) and the year precedes the pages.
- `validate-refs --strict` fails on errors and duplicates only; format deviations that Elsevier fixes at proof stage are warnings.
- `PaperPipeline(topic, journal_key)` writes its state file immediately (use `persist=False` for an in-memory run).
- `complete_step()` raises on keywords that do not belong to the current step (previously ignored) and returns the list of quality-gate warnings (previously `None`).
- `PipelineState.load()` ignores the stored `output_dir` and, for `pipeline_state.json` files, takes `run_id` from the folder name.
- `PAPERFACTORY_GUIDELINES_DIR` is searched *before* the bundled `guidelines/` folder instead of replacing it, so custom journals are added to the 15 bundled ones (a custom file with a bundled key overrides it). Custom guidelines are schema-checked on load (`GuidelineWarning`).
- CLI: `resume` defaults to the most recent run (`-r` optional); `-j/--journal` is optional on paper commands when `-r` supplies the run's journal (missing `-j` without `-r` is now `Error: ...`, exit 1, instead of an argparse usage error, exit 2); `reformat --from` defaults to the run's journal; `sources --topic` is optional with `--field`; `new` suggests `step complete` instead of "open Claude Code".
- Web UI: 10 tabs instead of 7; every check/export uses the sidebar figures when given.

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
