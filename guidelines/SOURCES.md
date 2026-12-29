# Guideline sources

Where each value in `guidelines/*.json` comes from, checked **2026-12-02**. Change a
value only with a source, and record it here. If something can't be verified, leave
the data as it is and list it under *Open questions*.

Each bundled journal stores its guide URL, audit date and applicable open questions in
`rule_sources`. Rules with excerpt evidence or a CSL mapping identify those sources in
the CLI, web checklist and final report. On 2026-12-03 the dependent CSL files for
JWEIA and Engineering Structures were checked again and mapped to Elsevier Harvard and
Elsevier Vancouver respectively. The journal-guide audit date remains 2026-12-02.

On 2026-12-23 rules already recorded in free-text notes were copied, without a new
check, into the fields that the exporters read: `figures_tables.table_rules` ("no
vertical rules") for `jaik`, `jkibc`, `ksce_kr` and `neurips`, and
`manuscript_structure.heading_format` (numbered sections) for `acl`, `emnlp`, `naacl`,
`cvpr` and `ismb`.

On 2026-12-24 `heading_format` and the Roman table numbers (`TABLE {roman}`) were read from the
sample papers recorded per conference below (one to three published PDFs each, 130 in total,
`pdftotext`): "I. INTRODUCTION / A. / 1)" and "TABLE I" at `ase`, `hpca`, `icde`, `icdm`, `icse`,
`infocom`, `micro`, `ndss`, `rtas` and `rtss` (the HPCA 2027 template and IEEEtran.cls give the
same form) and "I. / A." in both open IEDM papers; "1. Introduction" at `icml`, `soda` and `sp`,
and in cvpr.sty for `cvpr` and `iccv`; "1 Introduction" at the others (`eurocrypt` and `ismb`
follow the LNCS class and the earlier note). `aaai` (samples differ), `isscc` and `vlsi_symp`
stay unnumbered. In the same PDFs figures and tables stand in the body before the reference
list. No conference states this as a rule; where `placement` is empty, PaperFactory now puts
each float after the paragraph that cites it. `jweik` chapters "I." come from its section below.

## How the checks were made

- **Official author guides.** ScienceDirect (Elsevier), ascelibrary.org (ASCE) and
  onlinelibrary.wiley.com (Wiley) return HTTP 403 to automated fetches. For these
  guides, the official text was read through search-engine excerpts of the guide
  page itself, quoted below with its URL. Three sources were read in full:
  - the ACI Author Guidelines PDF (dated 2025-06-10);
  - the ASCE Word template (`asce-word-template-1767904920563.docx`, modified
    2026-01-07, from the ASCE Author Center);
  - the MDPI *Buildings* instructions page.
- **Publisher-deposited references (Crossref).** We sampled the reference strings
  that publishers deposited for 100 articles per journal published since
  2025-06-01, from `https://api.crossref.org/works?filter=issn:<ISSN>,from-pub-date:2025-06-01&select=DOI,reference`.
  For each journal we counted the author layout at the start of each `unstructured`
  string:
  - `Surname AB,` is Vancouver;
  - `A.B. Surname,` is Elsevier "numbered with titles";
  - `Surname, A.B., Year.` or `Surname, A. B. (Year).` is Harvard or APA.

  These strings come only from references that the publisher did not match to a
  DOI, so they are partly the authors' own text. They are evidence of a journal's
  style, not proof of it.
- **CSL style repository.** `https://raw.githubusercontent.com/citation-style-language/styles/master/`
  maps each journal to a parent style: `dependent/<journal>.csl` gives
  `independent-parent`, and the parent's `<layout>` gives the exact layout.
- **Example references.** Every example was looked up on Crossref by DOI (title,
  authors, volume, pages and year). ACI papers were looked up on concrete.org,
  because Crossref has no authors or pages for them. The
  examples were then typeset by hand in each journal's style.
  `tests/test_guideline_data.py` pins each example's DOI to its registered title.

## Policies shared by all Elsevier journals

These apply to `autom_constr`, `cem_con_comp`, `comput_struct`, `const_build_mat`,
`eng_structures`, `jbe`, `jweia`, `ksce_jce`, `steel_comp_struct`, `struct_safety` and
`thin_walled`.

| Item | Source | What it says |
|---|---|---|
| Generative-AI declaration | https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals | Disclose AI use "in a separate AI declaration statement", as a "separate declaration section at the end of your manuscript, immediately before the references". Recommended title: "Declaration of generative AI and AI-assisted technologies in the manuscript preparation process". Template: "During the preparation of this work, the author(s) used [NAME OF TOOL / SERVICE] in order to [REASON]." Basic grammar, spelling and punctuation checks need no declaration. |
| Competing interests | https://www.elsevier.com/declaration-of-competing-interests | The corresponding author discloses competing interests for all authors, using the declaration tool. The KSCE guide adds: "A competing interests statement is provided, even if the authors have no competing interests to declare." |
| CRediT | https://www.elsevier.com/researcher/author/policies-and-guidelines/credit-author-statement | CRediT statements "should be provided during the submission process" and "will appear above the acknowledgment section of the published paper". |
| Reference style at submission | Excerpts of the ScienceDirect guides (Eng. Struct., JWEIA, KSCE) | "References can be in any style or format as long as the style is consistent ... Our journal reference style will be applied to your article after acceptance, at proof stage." |

What changed in the data:

- Every Elsevier guideline now lists "Declaration of Competing Interest" and the
  AI declaration, which is placed immediately before "References". The old label
  was "Declaration of Generative AI".
- "CRediT Author Statement" is listed before the Acknowledgements.
- "Data Availability Statement" is listed where `submission_notes.data_availability`
  already said the statement is required or expected.

## `jweia` — Journal of Wind Engineering and Industrial Aerodynamics (ISSN 0167-6105)

- **Reference style: numbered → Elsevier Harvard (author-date), alphabetical list.**
  - CSL: `dependent/journal-of-wind-engineering-and-industrial-aerodynamics.csl` →
    `elsevier-harvard`, `citation-format="author-date"`.
  - Crossref: 43 of 49 deposited strings use the Harvard layout and 1 is
    initials-first. Example: 10.1016/j.jweia.2025.106127 →
    "Hansen, D., Manzo, B., Regier, J., 2022. Normalizing flows …".
  - The EndNote output style for the journal is listed as "Author-Year".
  - The layout follows `elsevier-harvard.csl`: "Surname, A.B., Year. Title. J. Abbr.
    Vol, pages." There is no issue number, and the list is sorted by author and then
    year.
- **Graphical abstract: required → encouraged.** The ScienceDirect guide
  (https://www.sciencedirect.com/journal/journal-of-wind-engineering-and-industrial-aerodynamics/publish/guide-for-authors)
  says authors "are encouraged to provide a graphical abstract at submission". The
  "required" wording appears only on third-party sites (Editage).
- **Highlights: still required.** Same guide: "You are required to provide article
  highlights at submission", 3 to 5 bullets, at most 85 characters each.
- **Examples.** The old examples included a made-up DOI-less entry, "… 234 (2024)
  105632", which is a different paper. They now use three real papers:
  - Davenport 1961, 10.1680/iicep.1961.11304;
  - Meddage et al. 2022, 10.1016/j.jweia.2022.105027;
  - Tominaga et al. 2008, 10.1016/j.jweia.2008.02.058.
- **Open questions:**
  - Whether the data statement is "expected" or "required" (the old value is kept).
  - Whether CRediT is required for this journal (the Elsevier-wide wording is
    "should be provided").

## `eng_structures` — Engineering Structures (ISSN 0141-0296)

- **Reference style: "Elsevier Numbered" → "Elsevier Vancouver (numbered)".**
  - CSL: `dependent/engineering-structures.csl` → `elsevier-vancouver`, numeric.
  - The old file contradicted itself: its rule said "surname then initials (no
    periods)" while its examples were initials-first.
  - The layout follows `elsevier-vancouver.csl`: "Surname AB. Title. J Abbr
    Year;Vol:pages", with minimal page ranges, and "et al." after 6 authors.
  - Numbered citations are confirmed by the guide excerpts. They also show that
    formatting is free at submission.
- **Examples.** The old example "Eng. Struct. 289 (2024) 116234" is Gallardo et
  al. (2023), not the cited paper. It is replaced by:
  - Mangalathu & Jeon 2018, 10.1016/j.engstruct.2018.01.008;
  - Liu, Bao & Li 2023, 10.1016/j.engstruct.2022.115178;
  - Der Kiureghian & Ditlevsen 2009, 10.1016/j.strusafe.2008.06.020.
- **Open questions:**
  - Two Crossref samples were inconclusive for this journal: 39 Vancouver vs 28
    initials-first, then 32 vs 40. The Vancouver choice rests on the CSL mapping
    and on the old rule text. The guide's own "Reference style" section was not
    visible in the excerpts.

## `struct_safety` — Structural Safety (ISSN 0167-4730)

- **Keywords: 4-8 → 1-7.** The ScienceDirect guide
  (https://www.sciencedirect.com/journal/structural-safety/publish/guide-for-authors)
  says "You are required to provide 1 to 7 keywords for indexing purposes".
- **Highlights: still required.** Same guide: "You are required to provide article
  highlights at submission".
- **Reference style: "Elsevier Numbered with Titles" → "Elsevier Vancouver (numbered)".**
  - CSL: `dependent/structural-safety.csl` → `elsevier-vancouver`.
  - Crossref: 151 Vancouver-layout strings against 28 initials-first. Example:
    10.1016/j.strusafe.2026.102709 → "Bishop CM. Mixture density networks …".
- **Examples.** These are now Vancouver-formatted with DOIs:
  - Der Kiureghian & Ditlevsen 2009, 10.1016/j.strusafe.2008.06.020;
  - Echard et al. 2011, 10.1016/j.strusafe.2011.01.002;
  - Au & Beck 2001, 10.1016/S0266-8920(01)00019-4.
- **Open questions:** none beyond those shared by the Elsevier journals.

## `comput_struct` — Computers & Structures (ISSN 0045-7949)

- **Highlights: required → encouraged.** A search excerpt of the guide says
  "authors are encouraged to provide article highlights at submission". The
  checklist item for highlights is now advisory.
- **Reference style: → "Elsevier Vancouver (numbered)".**
  - CSL: `dependent/computers-and-structures.csl` → `elsevier-vancouver`.
  - Crossref: 94 Vancouver strings against 23 initials-first (40 are author-date).
    Example: 10.1016/j.compstruc.2026.108208 → "Latif I, Surana M, Banerjee A. …".
- **Examples.** The old examples were three books without DOIs. They are now:
  - Bathe et al. 2000, 10.1016/S0045-7949(99)00214-X;
  - Lee & Bathe 2004, 10.1016/j.compstruc.2004.02.004;
  - Yan et al. 2022, 10.1016/j.compstruc.2022.106761.
- **Open questions:** none beyond those shared by the Elsevier journals.

## `const_build_mat` — Construction and Building Materials (ISSN 0950-0618)

- **Abstract: 200 → 250 words, and keywords: 4-6 → 1-7.** The ScienceDirect guide
  (https://www.sciencedirect.com/journal/construction-and-building-materials/publish/guide-for-authors)
  asks for an abstract that "must not exceed 250 words" and "1 to 7 keywords".
- **Graphical abstract and data.** The same guide says authors "are encouraged to
  provide a graphical abstract", so it stays optional. It also says authors "are
  required to state the availability of any data at submission", so the Data
  Availability Statement is listed.
- **Reference style.** "Elsevier Numbered with Titles" is kept.
  - CSL: `dependent/construction-and-building-materials.csl` → `elsevier-with-titles`.
  - Crossref: 58 initials-first strings against 5 Vancouver.
- **Examples.** The old "Tayeh et al." review does not exist; its volume and page
  belong to Amini et al. The new examples are:
  - Silva et al. 2014, 10.1016/j.conbuildmat.2014.04.117;
  - Javid et al. 2025, 10.1016/j.conbuildmat.2025.144648;
  - Akber 2024, 10.1016/j.conbuildmat.2024.137884.
- **Open questions:**
  - Highlights are still marked required. Only third-party pages were found for
    this point; the guide excerpt did not say.

## `steel_comp_struct` — Journal of Constructional Steel Research (ISSN 0143-974X)

- **Keywords: 4-8 → 1-7.** The guide
  (https://www.elsevier.com/journals/journal-of-constructional-steel-research/0143-974X/guide-for-authors)
  says "required to provide 1 to 7 keywords".
- **Highlights.** Still required at submission: 3 to 5 bullets, at most 85
  characters each.
- **Reference style.** "Elsevier Numbered with Titles" is kept.
  - CSL: `dependent/journal-of-constructional-steel-research.csl` →
    `elsevier-with-titles`.
  - Crossref: 5 initials-first strings and 0 Vancouver, so the sample is small.
- **Examples.** They now carry DOIs:
  - Gardner & Nethercot 2004, 10.1016/j.jcsr.2003.11.006;
  - Uy 2001, 10.1016/S0143-974X(00)00014-6;
  - Mursi & Uy 2004, 10.1016/j.jcsr.2004.05.002.

  The Trahair et al. book was dropped because no DOI could be checked for it.
- **Open questions:**
  - The 250-word abstract limit is confirmed only by a third-party template.
    The value is kept.

## `thin_walled` — Thin-Walled Structures (ISSN 0263-8231)

- **Graphical abstract: required → encouraged.** The guide
  (https://www.sciencedirect.com/journal/thin-walled-structures/publish/guide-for-authors)
  says "authors are encouraged to provide a graphical abstract at submission".
- **Highlights and keywords.** Highlights are still required. Keywords stay at
  1 to 7.
- **Reference style.** It is now "Elsevier Numbered with Titles".
  - CSL: `dependent/thin-walled-structures.csl` → `elsevier-with-titles`.
  - Crossref: 42 initials-first strings against 3 Vancouver.
- **Examples.** The old example 108592 is Ferreira et al. The real Abambres et al.
  paper appeared in MDPI *Computers*. The new examples are:
  - Ádány & Schafer 2006 (two papers), 10.1016/j.tws.2006.03.013 and
    10.1016/j.tws.2006.03.014;
  - Aloko et al. 2025, 10.1016/j.tws.2024.112873.

## `jbe` — Journal of Building Engineering (ISSN 2352-7102)

- **Highlights: required → encouraged.** A search excerpt of the guide
  (https://www.sciencedirect.com/journal/journal-of-building-engineering/publish/guide-for-authors)
  says highlights are "optional but encouraged". The graphical abstract is
  "encouraged".
- **Reference style.** It is now "Elsevier Numbered with Titles".
  - CSL: `dependent/journal-of-building-engineering.csl` → `elsevier-with-titles`.
  - Crossref: 26 initials-first strings against 3 Vancouver.
- **Examples.** The old "78 (2024) 107456" is a different paper (vol 77, Ma et
  al.). The new examples are:
  - Ji et al. 2025, 10.1016/j.jobe.2025.112295;
  - Olu-Ajayi et al. 2022, 10.1016/j.jobe.2021.103406;
  - Zhang et al. 2023, 10.1016/j.jobe.2023.108071.
- **Open questions:**
  - A second search excerpt only said the guide "sets out a highlights section".
    It did not say "required". The audit and the more specific excerpt both say
    "encouraged".

## `autom_constr` — Automation in Construction (ISSN 0926-5805)

- **Reference style.** It is now "Elsevier Numbered with Titles".
  - CSL: `dependent/automation-in-construction.csl` → `elsevier-with-titles`.
  - Crossref: 42 initials-first strings against 2 Vancouver.
- **Examples.** The old "108 (2019) 102964" is Shakor et al. (vol 110). The
  "iWalk" ISARC paper could not be verified. The new examples are:
  - Volk et al. 2014, 10.1016/j.autcon.2013.10.023;
  - Dung & Anh 2019, 10.1016/j.autcon.2018.11.028;
  - Chen et al. 2023, 10.1016/j.autcon.2023.104950.
- **Open questions:**
  - The 150-word abstract limit and the required highlights were not re-checked.
    The audit found both correct.

## `cem_con_comp` — Cement and Concrete Composites (ISSN 0958-9465)

- **Highlights: required → encouraged.** The guide
  (https://www.elsevier.com/journals/cement-and-concrete-composites/0958-9465/guide-for-authors)
  says highlights are optional and encouraged. The abstract limit stays at 250
  words and keywords at 1 to 7.
- **Reference style.** "Elsevier Numbered with Titles" is kept.
  - CSL: `dependent/cement-and-concrete-composites.csl` → `elsevier-with-titles`.
  - Crossref: 30 initials-first strings against 2 Vancouver.
- **Examples.** The first example (Li, Wang & Wu 2001) now carries its DOI,
  10.14359/10851.
- **Open questions:**
  - The examples show an issue number, "98 (6) (2001)". `elsevier-with-titles.csl`
    prints no issue number. Kept as is.
  - Neville's *Properties of Concrete* and the ASTM C1609 example have no DOI and
    were not re-checked.

## `ksce_jce` — KSCE Journal of Civil Engineering (ISSN 1226-7988 / 1976-3808)

- **Publisher: Springer → Elsevier (from 2025), English language.**
  - DOAJ API (`https://doaj.org/api/search/journals/issn:1976-3808`, last updated
    2026-09-17) gives: publisher Elsevier, society KSCE, language EN, OA since 2025,
    APC up to USD 1800, CC BY or CC BY-NC-ND, single anonymous peer review.
  - Crossref: articles published since 2025 have `10.1016/j.kscej.*` DOIs and the
    publisher "Elsevier BV".
  - Springer announcement (link.springer.com/journal/12205/updates/27032890, via a
    search excerpt): "publishing with Elsevier starting from Year 2025".
- **Length.** A new field, `word_limit: 8000`, was added. The ScienceDirect guide
  (https://www.sciencedirect.com/journal/ksce-journal-of-civil-engineering/publish/guide-for-authors),
  read through search excerpts, says:
  - research papers may not exceed eight printed pages (about 8,000 words);
  - technical notes and discussions may not exceed four printed pages (about 4,000
    words);
  - extra pages may not exceed 50% of these limits.
- **Sections.** The guide's order is "area of specialization, title, author names,
  abstract and keywords, body, acknowledgments, nomenclature, ORCID, references,
  appendices". Added to the list:
  - a competing interests statement, "provided, even if the authors have no
    competing interests to declare";
  - "Declaration of generative AI in scientific writing", which authors "must
    declare … upon submission".
- **Keywords: 4-6 → up to 7.** The guide asks for at most seven keywords, in
  American spelling, avoiding general and plural terms and multiple concepts.
- **References: "Springer Numbered" → APA (author-date), alphabetical.** The old
  file contradicted itself: the style was numbered, but the examples were
  author-year.
  - The guide's example is "Van der Geer, J., Hanraads, J. J., & Lupton, R. (2010)".
  - The guide says references "should be arranged first alphabetically and then
    further sorted chronologically if necessary".
  - CSL: `ksce-journal-of-civil-engineering.csl`, author-date, from the Springer era.
  - Crossref: 102 of 136 strings are author-(year).
- **Membership.** The guide says "at least one-half of the Korean authors should be
  either a full or a life member of the KSCE".
- **Examples.** The old example DOI 10.1007/s12205-023-1234-5 returned 404 at
  Crossref. The new examples are:
  - Al-Bayati 2023, 10.1007/s12205-023-0027-y;
  - Lee & Kim 2026, 10.1016/j.kscej.2025.100503;
  - Mangalathu & Jeon 2018, 10.1016/j.engstruct.2018.01.008.
- **Open questions:**
  - Abstract word limit. No excerpt gave a number; 250 is kept.
  - Data availability policy under Elsevier. The Springer-era "encouraged" is kept,
    and no section is listed.
  - The exact reference template beyond the first example (issue numbers, article
    numbers, journal-name form). APA 7 conventions are assumed.
  - Submission-system URL. The Springer-era `editorialmanager.com/ksce` is kept.
  - Figure widths (84 and 174 mm), fonts, margins and the graphical abstract and
    highlights flags were not re-checked.
  - CRediT.

## `buildings_mdpi` — Buildings (MDPI, ISSN 2075-5309)

Source: https://www.mdpi.com/journal/buildings/instructions, read in full.

- **Abstract.** "a total of about 200 words maximum", a single paragraph. The value
  is unchanged.
- **Keywords.** "three to ten" after the abstract. The invented "listed
  alphabetically" rule was removed.
- **Back matter.** The guide lists "Supplementary Materials, Author Contributions,
  Funding, Data Availability Statement, Acknowledgments, Conflicts of Interest,
  References". Supplementary Materials and Acknowledgments were added to the
  sections.
- **References: "MDPI Author-Date Numbered" → "MDPI Numbered".**
  - Citations are numbered in order of appearance, as [1], [1–3] or [1,3], and are
    placed before punctuation.
  - The list follows "Author 1, A.B.; Author 2, C.D. Title of the article.
    *Abbreviated Journal Name* **Year**, *Volume*, page range". Journal names are
    abbreviated, not given in full as the old file said.
  - CSL: `dependent/buildings.csl` → `multidisciplinary-digital-publishing-institute`.
- **Generative AI.** Describe its use in the Methods section and acknowledge it in
  the Acknowledgments, using the MDPI template sentence. This is recorded in
  `submission_notes.ai_disclosure`.
- **Figures.** "preferably no less than 600 dpi in PNG, JPEG or TIFF formats".
- **Examples.** The old "Buildings 2024, 14, 1523" is Liu et al. (cutter life), and
  the old "Automation in Construction 2023, 145, 104632" is Pantoja-Rosero et al.
  The new examples are:
  - Zhou et al. 2024, 10.3390/buildings14061604;
  - Volk et al. 2014, 10.1016/j.autcon.2013.10.023;
  - Mangalathu & Jeon 2018, 10.1016/j.engstruct.2018.01.008.
- **Open questions:**
  - Institutional Review Board and Informed Consent statements. They belong to the
    guide's Research Ethics section and are not listed.

## `asce_jse` — ASCE Journal of Structural Engineering

- **Abstract.** The Author Center (https://ascelibrary.org/author-center/preparing-manuscript,
  via a search excerpt) says the abstract "should not exceed 300 words". The ASCE
  Word template (`asce-word-template-1767904920563.docx`) asks for a "single
  paragraph (250-300 words long)". As a result:
  - `abstract_word_minimum: 150` was removed. It had no source and was a required
    checklist gate.
  - `abstract_word_recommended_minimum: 250` was added as an advisory item.
- **Practical Applications.** The template heading reads "PRACTICAL APPLICATIONS
  (Optional)", 150 to 200 words. The Author Center describes it as optional;
  another Author Center page says to include it "whenever possible". So
  `practical_applications_required` is now false, and the item is advisory.
- **Author keywords.** "AUTHOR KEYWORDS (OPTIONAL) … 3 to 10 keywords".
- **Length.** The 30-page limit is confirmed: "the maximum length for technical
  papers and case studies is 30 double-spaced manuscript pages including
  references, figures, tables, and captions".
- **Data Availability Statement.** Required "before the Acknowledgments or before
  the References if no Acknowledgments section is present".
- **Figure files.** "BMP, EPS, PDF, PS, or TIF/TIFF". Color in print costs an
  $800 flat fee.
- **References.** "Author-date method … (Smith 2004)", and the list is not
  numbered. The style is unchanged.
- **Open questions:**
  - The AI-use policy, and whether a conflict-of-interest statement is needed.
    Neither appears in the template.
  - The 45-page review limit and the 7-page technical note limit were not
    re-checked.
  - The examples were not flagged by the audit. Beskos 1987 (10.1115/1.3149529)
    was verified.

## `aci_sj` — ACI Structural Journal

Source: ACI Author Guidelines PDF, https://www.concrete.org/Portals/0/Files/PDF/Author-Guidelines.pdf
(PDF dated 2025-06-10), read in full.

- **Units.** The old text said "dual units required". The guide says "SI units are
  mandatory, while the use of dual units is optional".
- **Length.** The limit is "a strict 12,000-word maximum or 12,000-word-equivalent
  maximum". The old note said 300 word-equivalents per figure or table, which ACI
  applies only to Discussions. It is replaced by the guide's table, now in the new
  `word_equivalents` field:
  - text page: 297;
  - large or small table: 550 or 200;
  - large or small figure: 350 or 150;
  - wide display equation: 50.
- **References.** The guide says "The list of references can be submitted in
  numerical (Vancouver style) or parenthetical (Harvard style) format". The style
  therefore names both systems, and no system is enforced.
- **Sections.** The guide's order is:
  - Title, Authors' Names, Biographical Sketch, Abstract, Keywords;
  - the body;
  - Acknowledgments, Notation, References, Appendixes, List of Tables, List of
    Figures.

  The old list put Notation after References. The guide also says "Please do not
  number your headings".
- **Other rules from the guide:**
  - page size A4 with 20 mm margins, or Letter with 1 in. margins;
  - figures are reduced to 85 mm, large figures to at most 150 mm;
  - print is black and white;
  - tables are made in Word, with text no smaller than 8 pt;
  - LaTeX files cannot be opened;
  - submission is through ScholarOne at mc.manuscriptcentral.com/aci;
  - Discussions have a limit of 1,800 word-equivalents.
- **Examples.** The old "DiAmato & Jenner" is ACI's own fictional sample. The new
  examples are real ACI papers, confirmed on concrete.org:
  - Bentz, Vecchio & Collins 2006, 10.14359/16438 (V. 103, No. 4, pp. 614-624);
  - Vecchio & Collins 1986, 10.14359/10416 (V. 83, No. 2, pp. 219-231);
  - Mangalathu & Jeon 2018.

  A parenthetical (Harvard) sample was added as `parenthetical_examples`.
- **Open questions:**
  - Superscript in-text numbers (`in_text_note`). The guide does not state them.
  - Figure resolution (1200 dpi line art), TIFF/EPS-only formats and "JPEG
    discouraged". None of these is in the guide.
  - `ai_disclosure`. Not in the guide.

## `eesd` — Earthquake Engineering & Structural Dynamics (Wiley)

- **Keywords: 4-7 → up to 7.** The Wiley author guidelines
  (https://onlinelibrary.wiley.com/page/journal/10969845/homepage/forauthors.html,
  through an old cached search excerpt) list "up to seven keywords" in the
  submission checklist but "up to six keywords" elsewhere. Neither gives a minimum,
  so the unsourced minimum of 4 was removed and the maximum of 7 was kept.
- **Length.** The new field `max_pages_single_spaced: 22` comes from the same page:
  papers "should not normally exceed 22 pages of single-spaced text, including
  figures and tables".
- **References.** "References should be numbered consecutively in order of
  appearance".
- **Example.** The Boore & Atkinson 2008 title was corrected to "… 5%-damped PSA at
  spectral periods between 0.01 s and 10.0 s" (10.1193/1.2830434), and the DOI was
  added.
- **Open questions:**
  - Keywords: 6 or 7.
  - Reference house style. Crossref strings for 2025+ articles look like
    "G. Tsampras “Title” …", which is neither "[1]" nor Vancouver. EndNote calls the
    style AMA (10th edition) with superscript numbers, but that is a third-party
    file. Superscript vs "[1]" was left unchanged.
  - The conflict-of-interest statement and the AI policy.
  - The cached guideline page is several years old.

## `ksce_kr` — KSCE Journal of Civil and Environmental Engineering Research (대한토목학회논문집, ISSN 1015-6348 / 2799-9629)

Added 2026-12-08. `ksce_jce` is published in English (DOAJ: language EN), so it does
not cover Korean-body papers; this is the society's Korean-language journal.

- **Official pages, read 2026-12-08.**
  - Instructions: https://kscejournal.or.kr/jksce/InstructionAuthors ("applied
    beginning with the February 2022 issue"). About: https://kscejournal.or.kr/jksce/AboutJournal
    (ISSN 1015-6348 print / 2799-9629 online; publisher KSCE; language Korean, English;
    bi-monthly; open access). Submission: https://journal.ksce.or.kr/.
  - Quotes: "Manuscripts should be submitted in good scientific Korean and English";
    "title page, abstract and keywords, main text (introduction, methods, results, and
    discussion), conflict of interest, acknowledgments, references, tables, figure
    legends, and figures"; "Maximum length: 2,500 words of text (not including the
    abstract, tables, figures, and references)"; "one concise paragraph of less than
    200 words in a structured format including purpose, methods, results, and
    conclusion"; "Up to 5 keywords"; "a running title of fewer than 50 characters";
    "ORCID of all authors should be described"; conflicts of interest "must be
    stated"; "double spaced … with 3.0 cm margins"; SI units; tables with "heading
    above", footnotes "a), b), c)", "Vertical rules and horizontal rules between
    entries should be omitted"; figures "EPS, TIFF, PSD, JPEG, and PPT format over 600
    dots per inch (dpi) or 3 million pixels"; double-blind peer review.
  - Author's checklist (docx on the same page): abstract up to 250 words, 11-pt font,
    references limited to 20 (not enforced: PaperFactory's minimum is 15), page charge
    100,000 KRW and 40,000 KRW per page beyond 8 printed pages, tables, figures and
    references in English since 2013, English abstract for every paper.
- **Published practice** (2026 Vol. 46 No. 6, three articles read in the journal's XML
  viewer): Korean title then English title; authors "최동호 (Choi, Dong-Ho)"; English
  ABSTRACT and Keywords, then 핵심용어; headings "1. 서 론", "2.1", "3.1.1"; English
  captions "Fig. 1." / "Table 1."; author-date citations "Galik et al.(2024)",
  "(Kim et al., 2024)"; an alphabetical English reference list with "(in Korean)"
  after Korean works. Body lengths were roughly 2,500-5,000 eojeol and the English
  abstracts about 200-230 words.
- **References.** The renderer `ksce_kr` reproduces the official type examples
  (journal article, book chapter, report/standard; straight quotes in place of the
  page's typographic quotes). The conference example ("New York, N.Y. Vol. 1") lacks a
  comma and the dissertation example spaces its initials ("Kim, S. N."), so neither is
  stored as an example; both forms render consistently with the others. DOIs use the
  prefix 10.12652, registered at KISTI rather than Crossref; `verify-refs` resolves
  them through doi.org (CSL-JSON), and Hangul author names are reported as a warning
  rather than a mismatch.
- **Gates.**
  - `abstract_word_limit: 250` with `abstract_language: "en"`: the limit is checked on
    the English abstract (`abstract_en`) of a Korean manuscript; a missing English
    abstract fails the critical check.
  - `min_body_words: 2500` replaces the 6,000-word English minimum, counted in eojeol.
  - `english_elements`: a warning lists Hangul in the English abstract, references or
    captions.
  - The stated 2,500-word maximum is not enforced (published papers exceed it).
- **Open questions:**
  - Numbered vs author-date references: the text asks for "Arabic numerals in
    brackets, numbered in the order cited", but the examples and published papers are
    author-date and alphabetical. The guideline follows the published practice.
  - The 2026 issues shorten journal entries to "Journal, 34(1), 34-53"; the official
    "Vol. 115, No. 11, pp. 1521-1542" form is kept.
  - Abstract limit: 200 on the instructions page vs 250 in the checklist.
  - No generative-AI policy was found; PaperFactory's own policy requires a
    disclosure.
  - Column widths are not stated; PaperFactory's 84/174 mm defaults are used.

## `jkci` — Journal of the Korea Concrete Institute (한국콘크리트학회 논문집, ISSN 1229-5515 / 2234-2842)

Added 2026-12-10. Korean- or English-language papers; the guideline covers the
Korean-language paper.

- **Official pages, read 2026-12-10.**
  - Instructions for authors: https://www.jkci.or.kr/jkci/InstructionAuthors (revised
    June 2023). Korean rules (국문논문집 규정 및 지침, 2024.6):
    https://www.kci.or.kr/download/국문논문집규정_및_지침.pdf, the Word template
    (견본) and the author's checklist; fees: https://www.kci.or.kr/pages_publication/kci_journals.vm.
  - Quotes: "The order of the sections in a manuscript shall be Title, Author(s),
    Affiliation, Address, Abstract in English, Body of Main Text, Acknowledgements,
    References, and Abstract in Korean"; "Maximum 5 Keywords can be provided … In case of
    Korean article, they shall be written both in Korean and English"; "Figure(s) and
    Table(s) shall be constructed in English"; "References shall be arranged by the
    authors' name in alphabetical order"; citations "(Wang and Roush 2000) or Jones et
    al.(2007)"; "All references shall be constructed in English; and a Korean reference
    is marked with (In Korean) after the period"; names of proceedings, books, reports
    and journals "must be in italic". The type examples (journal, book, report,
    proceedings, thesis) are quoted from this page.
  - Korean rules and checklist: English abstract within 15 lines and Korean 요약 within
    12 lines; 8 printed pages in principle, at most 12; fee 120,000 KRW up to 8 pages
    plus 20,000 KRW per page; English title within 10 words; A4, margins 20/25/15 mm,
    two columns 7.5 mm apart; "Fig. 1" / "Table 1" captions without a period, tables
    captioned above and figures below; figures 300 dpi or more with 8-10.5 pt text;
    conflicts of interest and funding in 감사의 글; three reviewers, with names,
    affiliations and acknowledgements removed from the review file.
- **Published practice** (2026 Vol. 38 No. 5: 10.4334/JKCI.2026.38.5.583, .593, .621):
  Korean title, English title, English Abstract (about 200-220 words), 요약, Keywords,
  핵심용어; headings "1. 서 론", "2.1"; citations "(Garbacz et al. 2006)", "(PCA 2001;
  …)"; alphabetical English list with "(In Korean)" after Korean works and no DOIs;
  standards written "Title (ACI 117-10) Farmington Hills, MI: ...". DOIs (prefix
  10.4334) are registered at Crossref.
- **References.** The renderer `jkci` reproduces the official journal, report and thesis
  examples and the template's Korean example ("… 28(1), 75-84. (In Korean)"). The
  official book example has a typo ("3rd editon") and is not stored; books render as
  "Title. 3rd edition. Place: Publisher. pages.". A DOI is appended so that
  `verify-refs` can check the entry.
- **Gates.** `abstract_word_limit: 250` on the English abstract (`abstract_language:
  "en"`), `min_body_words: 2500` (eojeol), keywords up to 5, `english_elements`, and a
  competing-interest statement (written in 감사의 글).
- **Open questions:** the abstract limit is in printed lines, not words (250 is
  PaperFactory's estimate); "(In Korean)" is applied inconsistently in published lists;
  published lists omit DOIs; published standards omit the period after the number; no
  generative-AI or data availability policy was found.

## `jkssc` — Journal of Korean Society of Steel Construction (한국강구조학회 논문집, pISSN 1226-363X / eISSN 2287-4054)

Added 2026-12-10. Korean-language papers with English abstract, key words, captions and
references.

- **Official pages, read 2026-12-10.**
  - Manuscript and Submission Regulations (revised 2019-09-18):
    https://ksscjournal.or.kr/_common/do.php?a=html&b=41. Review Regulations (b=42),
    Research and Publication Ethics (b=43), the submission checklist
    (https://ksscjournal.or.kr/file/KSSC_Checklist.pdf) and the HWP template.
  - Quotes: article structure "(1) The Korean title … (5) Abstract (6) Key words (7)
    Introduction (8) Main Subject (9) Conclusions (10) Acknowledgement (11) References
    (12) Appendices (13) Korean abstract (14) Korean key words"; "The Korean title should
    be less than 30 letters, and the English title should be less than 15 words"; "written
    in one paragraph using less than 100 words"; "A minimum of 5 keywords and a maximum
    of 10 keywords"; figure and table "contents and captions should be written in
    English"; "citations are indicated with a superscript number"; "The references should
    be written in English. The references should be numbered in the order cited";
    "If there are multiple authors, write down all of them"; Korean abstract "in one
    paragraph using less than 300 letters after Appendices"; "maximum of 12 pages … extra
    fee of 20,000 won per each extra page" beyond 8; publishing fee 100,000 won. The
    journal, proceedings, thesis and report examples are quoted from this page.
  - Template: page 210 x 280 mm, margins 20 mm left/right, 16 mm top, 12 mm bottom.
- **Published practice** (10.7781/kjoss.2026.38.5.261 and 10.7781/kjoss.2025.37.6.339):
  English abstracts of about 140-200 words; "Keywords" and "키워드"; headings "1. 서 론";
  "감사의 글"; "참고문헌(References)" numbered "[1]"; in-text "[1], [2], [3]"; captions
  "Fig. 1." and "Table 1."; journal entries such as "Journal of Hazardous Materials,
  Elsevier, Vol.379, 120730." with en-dash page ranges and no DOIs. DOIs (prefix
  10.7781) are registered at Crossref.
- **References.** The renderer `jkssc` reproduces the official journal, proceedings and
  thesis examples and a 2026 journal entry with an article number. The book example
  ("(2nd Ed.), Chapter 2: Theoretical Background, …") is not stored; books render with
  the edition after the title. A DOI is appended before the language note.
- **Gates.** `abstract_word_limit: 99` ("less than 100 words") on the English abstract,
  `min_body_words: 2500` (eojeol), keywords 5-10, `english_elements`. No
  competing-interest statement is required in the manuscript.
- **Open questions:** published English abstracts exceed 100 words; the examples use
  hyphens and published lists en dashes in page ranges; the Korean abstract belongs
  after the References (PaperFactory prints it in the front matter); no resolution is
  stated for figures; no generative-AI or data availability policy was found.

## `jeesk` — Journal of the Earthquake Engineering Society of Korea (한국지진공학회 논문집, pISSN 1226-525X / eISSN 2234-1099)

Added 2026-12-11. Korean- or English-language papers; Korean papers carry an English
abstract, key words, captions and references.

- **Official pages, read 2026-12-11.**
  - 투고규정 (revised 2015-12-04): https://submission.eesk-j.or.kr/society/ruledoc/?on=79.
    "Introductions for Authors" and "Editorial Policies":
    http://www.eesk-j.or.kr/sub/sub2_1.html and http://www.eesk-j.or.kr/sub/sub2_2.html
    (no https). The HWP template was not parsed.
  - Quotes: "사용언어는 국문 또는 영문으로 작성한다"; order "국문 제목, 저자명, 국문
    저자소속, 영문 제목, 저자 영문명, 영문 저자소속, 영문 요약, 영문 주요어, 본문, 감사의 글,
    기호정리, 참고문헌, 부록"; English abstract "길이는 200단어 이내" (English page: "an
    abstract of 150-200 words, and (5) 3-6 key words"); "영문 주요어를 3개 이상 6개 이하";
    citations "[1], 두 개는 [1, 2], 연속된 3개 이상은 [2-5]", "Hong and Lee[1]", "Hong et
    al.[1]"; references "본문내용에 인용된 순서에 따라", "영문으로 작성한다. 국문논문의
    참고문헌도 영문으로", "NLM(National Library of Medicine) 방식을 따른다", months as
    three letters, journal names abbreviated, "무형식(No italic, No bold, No underline)";
    "인쇄지면으로 10쪽 이내 … 매1쪽 당 30,000원 … 총14쪽을 초과할 수 없다"; "게재료는 …
    편당 100,000원". The official reference examples are medical NLM samples (one is
    stored: Meneton et al. 2005).
- **Published practice** (10.5000/EESK.2026.30.6.231 and .241, PDF of .241 read): Korean
  body, headings "1. 서 론", "2.1", "6. 결 론", "감사의 글"; English abstract only (about
  176 and 234 words); "Key Words" (5); captions "Fig. 1." and "Table 1."; citations
  "[1]", "[4, 5]", "Lee et al.[12]"; list headed "REFERENCES", numbered "1.", in citation
  order, in NLM form ("Ghith A, Ezzeldin M, Tait M, El-Dakhakhni W. Title. J Struct Eng.
  2019 Aug;145(8):04019080."), books and reports "Place: Publisher; c2018 Dec. 340 p.
  Report No.: FEMA P-58-1.", standards "… Sejong (Korea): Ministry of Land, Infrastructure
  and Transport; c2022 Oct 11. KDS 41 12 00:2022."; no DOIs and no "(in Korean)" in the
  lists. Crossref records (prefix 10.5000) list an affiliation as a nameless first
  author; `verify-refs` and `ref-from-doi` drop it.
- **References.** The renderer `nlm` reproduces the official example and three published
  entries; the DOI example is rendered from the Crossref record of
  10.5000/EESK.2026.30.6.241 (title in sentence case as in the lists). `ref-from-doi -j
  jeesk` takes the month from Crossref. A DOI is appended as a doi.org link.
- **Gates.** `abstract_word_limit: 200` on the English abstract, `min_body_words: 2500`
  (eojeol), keywords 3-6, `english_elements`. No competing-interest statement is required
  in the manuscript (an agreement is filed after acceptance).
- **Open questions:** a published abstract exceeds 200 words; rule 13-7 writes "Jang, YS,
  Ellingwood, BR" with commas while the lists write "Eem SH, Choi IK"; the journal's own
  papers are cited as "EESK J. Earthquake Eng." in the lists (the renderer writes the NLM
  abbreviation "J Earthq Eng Soc Korea"); the English pages contradict the Korean rules on
  list order ("alphabetical"), reviewers (two or three) and licence (CC BY or CC BY-NC); no
  figure resolution, page size or font size is stated; no generative-AI or data
  availability policy was found.

## `jaik` — Journal of the Architectural Institute of Korea (대한건축학회논문집, pISSN 2733-6239 / eISSN 2733-6247)

Added 2026-12-11. Korean-language papers with English abstract, keywords, captions and
references.

- **Official pages, read 2026-12-11.**
  - Instructions: https://journal.cricit.kr/jaik/InstructionAuthors; journal information
    (/JournalInformation, /AimsAndScope, /BusinessModel); the AIK submission page
    https://www.aik.or.kr/pages_submission/ko_journal.vm with the 논문작성지침 (rev.
    2021-12-28, aik_journal_guideline_20211228a.pdf), the English Manuscript Editing
    Guidelines (journal.cricit.kr/download/aik/Manuscript_Editing_Guidelines_20220104.pdf),
    the 규정 (rev. 2026-09-11, aik_journal_rule_20261019.pdf), the ethics regulation and
    the HWP template (aik_journal_sample_20260915.hwp).
  - Quotes: "사용어는 국어를 원칙으로 한다. 다만 요약, 표, 그림, 참고문헌은 영어(로마자)로
    표기"; "요약(최소 150단어, 최대 350단어)" (English text: "A minimum of 100 words and a
    maximum of 300 words"); "키워드(최소 3개, 최대 8개)"; headings "장 : 1. / 절 : 1.1 /
    항 : (1)"; citations "Kim(2013)은..., Kim & Lee(2013)는..., Kim, Lee, & Park(2013)",
    "(Kim, 2013)", "Kim et al.(2013)", "(Kim, 2009; Lee & Park, 2010)", "Kim(2009a)";
    "참고문헌은 본문 뒤에 영문으로 일괄 기재", "제1 저자명의 알파벳 순"; captions "Figure 1.
    Experiment of slab" below and "Table 5. …" above; "최소 6쪽, 최대 12쪽" (규정: "8쪽을
    기준으로 12쪽 이하 … 2쪽마다 50,000원"). Template: 휴먼명조 / Times New Roman 9 pt,
    "논문전체 행간격 150%", two columns 84 mm wide with a 10 mm gap. The template's
    reference examples (Amemiya 1985, Boehm 1982, Chung et al. 2021, Lerman 1975 …) use a
    comma after the title.
- **Published practice** (10.5659/JAIK.2026.42.6.323 and .315, reference lists on
  KoreaScience; full texts need a login): abstracts of 164 and 193 words, five keywords;
  alphabetical, unnumbered lists such as "Kim, H. G., Yang, K. H., Kim, Y. H., & Kim, J.
  P. (2024). Title, Journal of the Korea Concrete Institute, 36(6), 553-560.
  https://doi.org/10.4334/JKCI.2024.36.6.553" and "Hwang, J. H. (2013). Title, Thesis,
  Hanyang University, Korea."; DOIs written as "doi:…", "https://doi.org/…" or omitted.
  JAIK DOIs (prefix 10.5659) are registered with KISTI, not Crossref; `verify-refs`
  checks them at doi.org.
- **References.** The renderer `jaik` reproduces two template examples (Boehm 1982,
  Lerman 1975) and three published entries (a conference paper, a thesis and a 2024
  article with its DOI). The guideline's own examples put a period after the title and
  are not stored.
- **Gates.** `abstract_word_limit: 300` (the stricter of 300 and 350) on the English
  abstract, `min_body_words: 2500` (eojeol), keywords 3-8, captions "Figure 1.",
  `english_elements`. No competing-interest statement is required in the manuscript.
- **Open questions:** the Korean and English guidelines give different abstract ranges
  (150-350 and 100-300 words) and page ranges (6-12 and 8-12); the guideline puts a
  period after the title, the template and published lists a comma; the template numbers
  its examples while published lists do not; DOI forms vary; licence (CC BY 4.0 or CC
  BY-NC 3.0) and fee statements conflict; no generative-AI or data availability policy
  and no figure resolution were found.

## `jksmi` — Journal of the Korea Institute for Structural Maintenance and Inspection (한국구조물진단유지관리공학회 논문집, pISSN 2234-6937 / eISSN 2287-6979)

Added 2026-12-16. Korean- or English-language papers; Korean papers carry English and
Korean abstracts and keywords, English captions and English references.

- **Official pages, read 2026-12-16.**
  - 투고안내: https://www.ksmi.or.kr/pages/submission_info.vm, linking 「국문논문집 작성 및
    투고지침」 (enacted 2015-07-17, revised 2025-11-11):
    https://www.ksmi.or.kr/download/submission_rule_20260119.pdf, the review rules
    (…_20260119a.pdf) and the HWP sample (paper_sample_2024.hwp, text extracted).
    Journal information: https://www.ksmi.or.kr/pages/ko_journal_info.vm. The submission
    system (http://submission.ksmi.or.kr, no https) did not answer.
  - Quotes: "사용문자는 한글 또는 영어를 원칙으로"; order (제3조) "제목(국문 및 영문),
    저자명(국문 및 영문), 요지 및 키워드(국문 및 영문), 본문(서론, 본론, 결론), 감사의 글,
    참고문헌, 기호 색인 및 부록"; abstracts "국문 50~150단어, 영문 100∼300단어"; "핵심용어
    (Keyword)는 3단어 이상 10단어 이내 … 국문 및 영문 용어의 뜻과 나열순서가 일치";
    figures "표제 및 내용은 영문으로 … 그림 하단 중앙 … Fig. 1"; tables "표 상단 좌측";
    "이해충돌이 있을 때에도 해당 내용을 감사의 글에 밝혀야 한다"; "편집본 기준 총 8쪽
    이내" (20,000 KRW per page beyond 8, at most 12); "한글로 작성된 논문을 인용할 경우
    마침표 뒤에 (in Korean)를 붙인다"; at most five authors; three reviewers, review PDF
    without author information.
- **Published practice** (10.11112/jksmi.2026.30.5.100, PDF read): Korean body; English
  "Abstract:" (225 words) and "Keywords:" (5) on the first page, "요 지 :" and "핵심용어 :"
  on the last page; headings "1. 서 론", "2.1", "4. 결 론", "감사의 글" (funding),
  "References"; captions "Fig. 2 Title", "Table 2 Title"; citations "(Ha and Park,
  2010)", "(Jeong et al., 2018)"; the list is alphabetical but numbered "1.", in the
  comma form "Barone, G., and Frangopol, D. M. (2014), Title, Structural Safety,
  Elsevier, 48, 40–50." with "(in Korean, with English abstract)" after Korean works; no
  DOIs and no competing-interest, data or AI statements.
- **DOIs.** Recent 10.11112 DOIs are registered with KISTI, not Crossref (Crossref
  returns 404). `verify-refs` and `ref-from-doi` read their metadata from doi.org (CSL
  JSON); the lower-case container title "Journal of the Korea institute for structural
  maintenance and inspection" is replaced by the journal's name.
- **References.** The renderer `jksmi` reproduces four published entries (the Korean one
  shortened to the official "(in Korean)") and a DOI example rendered from the doi.org
  record of 10.11112/JKSMI.2026.30.5.1. The parser also reads "(in Korean, with English
  abstract)" and corporate authors such as "Ministry of Land, Infrastructure and
  Transport (MOLIT) (2012)".
- **Gates.** `abstract_word_limit: 300` on the English abstract, `min_body_words: 2500`
  (eojeol), keywords 3-10, `english_elements`. No separate competing-interest statement.
- **Open questions:** the rules PDF writes references with periods and no publisher
  ("(1982) Title. ACI Structural Journal, 79(4), 257-269") while the HWP sample and
  published lists use commas and the publisher; published lists are numbered although
  cited by author and year (the renderer writes no numbers); the Korean abstract of the
  2026 paper exceeds 150 words; equations are cited "eq. (1)" in the rules and "식 (1)"
  in practice; no page size, figure resolution, data-availability or generative-AI
  policy is stated.

## `jcoseik` — Journal of the Computational Structural Engineering Institute of Korea (한국전산구조공학회 논문집, pISSN 1229-3059 / eISSN 2287-2302)

Added 2026-12-16. Korean- or English-language papers; Korean papers carry an English
abstract and keywords after the title and a Korean abstract (요지) after the references.

- **Official pages, read 2026-12-16.**
  - Instructions for Authors (English; the Korean URL serves the same text):
    https://www.jcoseik.or.kr/journal-information/instructions-for-authors/, with images
    of the heading, equation and reference examples. Open Access Policy and Editorial
    Policies under https://www.jcoseik.or.kr/journal-information/. Submission system
    https://submission.jcoseik.or.kr. No Korean-language rules or template were found.
  - Quotes: "written either in Korean or in English"; order "title, author, affiliation,
    abstract in English, keywords, introduction, main body, conclusion, acknowledgement,
    nomenclature, references, abstract in Korean and appendix"; "The length of English
    abstract must not exceed 200 words while that of Korean abstract must not exceed 400
    characters"; "Three to seven keywords"; "normally no more than eight pages", "no
    paper can exceed sixteen pages"; "one side of A4-size pages … double spaced";
    equations numbered consecutively, (5a), (5b); figure titles "in the center of the
    bottom", table titles "in the center of the top", "written in English and only the
    first letter must be capitalized"; citations "'Hong et al ., 2012'"; "References
    must be written in English", alphabetical; journal template "Name of author
    (Publication year), Title, Name of journal (italic font for journal), Volume(issue),
    Page cited."; example "Muspratt, M.A. (1972) Elastic Design of Slabs for Uniformly
    Distributed Loads, Computers & Structures, 2(6), pp.893~895."; three or more
    reviewers; CC BY-NC 4.0.
- **Published practice** (10.7734/COSEIK.2026.39.5.283, PDF read; 2025 papers
  38.2.85 and 38.4.279, web pages read): Korean body; English abstract (174 words) and
  "Keywords :" (4-6); "요 지" (395 characters with spaces) and "핵심용어 :" after the
  references; headings "1. 서 론", "2.2.1", "5. 결 론", "감사의 글", "References";
  captions "Fig. 1 Title", "Table 1 Title"; citations "(Go and Kim, 2025)",
  "OpenSees(McKenna et al., 2010)"; an unnumbered alphabetical list in the form
  "Elkady, A., Lignos, D.G. (2015) Title, Earthq. Eng. Struct. Dyn., 44(8),
  pp.1289~1307." (no "and", no comma after the year, ISO-abbreviated journals, tilde
  pages, "p.121200" for an article number, "p.630" for a page count); no "(in Korean)";
  no DOIs in the PDF; no competing-interest, data or AI statements.
- **DOIs.** 10.7734 DOIs are registered at Crossref (suffix stored in lower case; some
  2025 records carry zero-padded pages such as "085-090").
- **References.** The renderer `coseik` reproduces the official book example, four
  published entries and the Crossref record of 10.7734/COSEIK.2026.39.5.283. The
  published conference entry "Veletsos, A.S., Newmark, N.M. (1960) …, Proc. 2nd World
  Conf. Earthq. Eng., 2, pp.895~912." is read but not stored as an example, because the
  abbreviated proceedings name ending in "Eng." does not survive every other style.
- **Gates.** `abstract_word_limit: 200` on the English abstract, `min_body_words: 2500`
  (eojeol), keywords 3-7, `english_elements`.
- **Open questions:** the template's comma after the year versus the examples and
  practice; the official example spells out "Computers & Structures" while published
  lists abbreviate; whether spaces count in the 400-character Korean abstract; the
  colour-figure fee is given as both 100,000 and 150,000 KRW; no font, figure
  resolution, conflict-of-interest, data-availability or generative-AI policy is stated.

## `jkibc` — Journal of the Korea Institute of Building Construction (한국건축시공학회지, pISSN 1598-2033 / eISSN 2233-5706)

Added 2026-12-16. Korean- or English-language papers; Korean papers carry an English
abstract and keywords after the title and a Korean abstract (요약) after the conclusions,
with English captions and English references.

- **Official pages, read 2026-12-16.**
  - Guide for Authors (the iframe of https://www.jkibc.org, menu "Guide for Authors"):
    https://www.jkibc.org/UPFILE/CONTENTS_HTML/J2015014/include_4.html; About:
    …/include_1.html; Ethics Regulations with the generative-AI rules: …/include_5.html;
    the English Word template linked from the Guide. kibc.or.kr did not answer.
  - Quotes: "Manuscripts must be written in either Korean or English" (HWP for Korean,
    MS Word for English); order "Korean Title; English Title; … English Abstract; English
    Keywords; Introduction; Body of main text; Conclusion(s); Korean Abstract; Keywords;
    Funding(s), Acknowledgement(s), ORCID(s), References"; "The English abstract should
    be one paragraph between 150 and 200 words in length"; "When written in Korean, the
    abstract should not exceed 300 characters"; "3 to 5 keywords or short phrases";
    "5 to 12 one-column formatted pages"; "If there is no funding, please include the
    heading and write 'Not applicable'"; figures "Both the title and content of a figure
    must be written in English", "Figure 1. Sequence of operations …", tables "Table 1.
    Status of slab formwork system application"; "Any citation should be numbered to its
    right. (i.e., according to the conventional study [2]...)", "[3,4,6]", "[3-5]";
    "numbered consecutively in the order in which they are first mentioned"; "the names
    of all authors should be written"; "its full name should be written, not an
    abbreviation"; NLM-based examples, e.g. "3. Kim TH, An SJ, Lee YD, Nam KY. A study on
    the performance evaluation and field application of synthetic resin formwork. Journal
    of the Korea Institute of Building Construction. 2018 Dec;18(6):577-84.
    https://doi.org/10.5345/JKIBC.2018.18.6.577"; "All references should be written in
    English". Generative AI (Ethics Regulations, Art. 7): "Authors shall disclose the use
    of Generative AI …" with the tool, purpose, scope and impact, "under the heading 'AI
    Disclosure' or 'Use of Generative AI' before the References section"; AI cannot be an
    author (Art. 4); AI images must be identified and AI must not generate or manipulate
    experimental results, field photographs or measurements (Art. 9).
- **Published practice** (Vol. 26 No. 5, October 2026, all ten papers; 10.5345/
  JKIBC.2026.26.5.495 and .591 read in full): Korean body; English "ABSTRACT" (140-262
  words, four of ten above 200) and "Keywords :" (3-6); "요약" (248-474 characters) and
  "키워드 :" after the conclusions, then "Funding" ("Not applicable"), "ORCID" and
  "References"; captions "Figure 1. Title" below and "Table 1. Title" above; citations
  "…상황이다[1]."; numbered NLM lists with full journal names, abbreviated page ranges
  ("415-23"), all authors, translated titles of Korean works without "(in Korean)", and
  doi.org links; no AI disclosure, competing-interest or data statement.
- **DOIs.** 10.5345 DOIs are registered with KISTI, not Crossref (Crossref returns 404;
  doi.org/ra gives "KISTI"). `verify-refs` and `ref-from-doi` read their metadata from
  doi.org (CSL JSON), as for `ksce_kr` and `jksmi`.
- **References.** The renderer `jkibc` (the NLM renderer with full journal names,
  abbreviated page ranges, '[doctoral dissertation]' and years without NLM's 'c')
  reproduces the Guide's example and six entries of 10.5345/JKIBC.2026.26.5.495 and
  .591 verbatim (a Korean article without DOI, a JKIBC article with DOI, an international
  article, a standard "KS F 2527. Aggregates for concrete. Eumseong (Korea): …; 2024.
  137 p.", a doctoral dissertation and a book).
- **Gates.** `abstract_word_limit: 200` on the English abstract, `min_body_words: 2500`
  (eojeol), keywords 3-5, `english_elements`, and the generative-AI disclosure (section
  'Use of Generative AI' before the references). No competing-interest statement.
- **Open questions:** the written 200-word and 300-character abstract limits are
  exceeded by several 2026 papers; the AI regulation's effective date is not stated and
  no 2026 paper prints a disclosure; Funding and ORCID sections are printed in every paper
  but not gated; no font, page size or figure resolution is written (the Word template
  uses 1.5-line spacing; PaperFactory exports A4 at 300 dpi).

## `jkosham` — Journal of the Korean Society of Hazard Mitigation (한국방재학회논문집, pISSN 1738-2424 / eISSN 2287-6723)

Added 2026-12-16. Korean- or English-language papers; Korean papers carry English and
Korean abstracts and keywords on the first page, English captions and English references.

- **Official pages, read 2026-12-16.**
  - Instructions for Authors: https://www.j-kosham.or.kr/authors/authors.php (Korean:
    `?lang=ko`; the same text as https://www.j-kosham.or.kr/file/Instructions_for_Authors_eng.pdf,
    printed in Vol. 25 No. 3, June 2025); 「한국방재학회 논문투고규정」 (revised 2025-06-26)
    and 「한국방재학회 논문투고 세부지침」 (2012, revised 2018-09-14), both downloaded from
    https://submission.kosham.or.kr; the author's checklist
    https://www.j-kosham.or.kr/authors/checklist.php; About
    https://www.j-kosham.or.kr/about/about.php. The HWP sample was not read.
  - Quotes (세부지침): order "① 전문분야 ② 제목(국문 및 영문) ③ 저자명⋅소속기관⋅직위 기재(국문
    및 영문) ④ 요지(국문 및 영문) ⑤ 핵심용어(국문 및 영문) ⑥ 서론 ⑦ 본론 ⑧ 결론 ⑨ 감사의 글
    ⑩ 참고문헌(Reference)(영문) ⑪ 부록"; "900자 이내의 국문요약과 300단어 이내의 영문요약 …
    영문요지, 국문요지의 순서"; "핵심용어(Keywords)를 3~5개 제시하며, 국문과 영문 용어의 뜻과
    나열순서가 서로 일치"; captions "Fig. 1. Local Buckling", "Table 1. Displacement at a
    Support", "번호와 제목, 내용은 모두 영문으로 기재"; citations "Zoch(1934)", "(McCarthy,
    1938 ; Clark, 1945 ; Nash, 1959a)", "Holly et al."; "참고문헌의 순서는 알파벳 순";
    "본문에서 인용되지 않은 문헌은 참고문헌에 포함하지 않으며"; example "Kim, J.H., and Mays,
    L.W. (1994). Optimal rehabilitation model for water-distribution systems. J. Water Res.
    Plng. and Mgmt., ASCE, Vol. 120, No. 5, pp. 674-692." Instructions: "16 pages or more:
    No publication permitted", at most six authors in principle. Checklist: "three to five
    keywords, separated by semicolons", four authors and then "et al.".
- **Published practice** (10.9798/KOSHAM.2026.26.5.341 and .331, PDFs read): Korean body;
  "Abstract" (101 and 195 words) with "Key words :" separated by commas, then "요 지" and
  "핵심용어 :"; captions "Fig. 1. Pohang Road Network", "Table 4. Residual Capacity …";
  citations "(Atkinson and Boore, 2006)", "(Kim et al., 2019; Yoon et al., 2020)"; an
  unnumbered alphabetical list with full journal names, six authors before "et al.", bare
  article numbers ("Vol. 148, 106850.") and no DOIs; "(in Korean)" after pages in one paper
  and only on reports in the other; funding in "감사의 글"; no competing-interest, data or AI
  statements.
- **DOIs.** 10.9798 DOIs are registered with Crossref (doi.org/ra gives "Crossref").
- **References.** The renderer `kosham` (the `ksce_kr` renderer without quotation marks
  and with bare article numbers) reproduces five published entries and two official examples
  (Beltaos thesis, Chaudhry book) verbatim, plus a constructed entry for
  10.9798/KOSHAM.2026.26.5.341 from its Crossref record (with its DOI, which printed lists omit). The rules' chapter example
  ("In W. Frost (Ed.), Handbook of turbulence (Vol. 1, pp. 237-280).") and the published
  report entries are not stored because they do not convert to the other styles.
- **Gates.** `abstract_word_limit: 300` on the English abstract, `min_body_words: 2500`
  (eojeol), keywords 3-5, `english_elements`. No competing-interest statement.
- **Open questions:** the abstract limits come only from the 2018 세부지침; keyword
  separators and the author limit differ between the checklist and published lists;
  "(in Korean)" is used inconsistently; the rules abbreviate journal names while papers
  write them in full; no font, page size, figure resolution, data-availability or
  generative-AI policy is written.

## `kjcem` — Korean Journal of Construction Engineering and Management (한국건설관리학회 논문집, pISSN 2005-6095 / eISSN 2465-9703)

Added 2026-12-16. Korean- or English-language papers; Korean papers carry an English
abstract and keywords after the title and a Korean abstract (요약) and keywords at the end,
with English captions and English references.

- **Official pages, read 2026-12-16.**
  - Submission page: https://www.kicem.or.kr/pages_publications/submission_info.vm, with
    「논문집 규정 및 부속규정」 (2026-01-28; 부속규정1 논문원고 작성규정 revised 2025-01-02):
    https://www.kicem.or.kr/download/submission_file01_20260128.pdf; Instructions for
    Authors and Author's Checklist (English, 2026-01-28): …/submission_file03_20260128.pdf;
    English rules and sample (…/submission_file06_20250530.zip) and the Korean HWP sample
    (…/submission_file04_20250530.hwp). The journal site www.kjcem.org did not answer.
  - Quotes: "국문, 영문 논문접수 가능합니다"; "그림 및 사진, 표의 제목, 설명(캡션) 및 내용,
    참고문헌은 모두 영문으로 작성합니다"; order (부속규정1 1.2) "… ⑦ Abstract(영문) ⑧
    Keywords(영문) ⑨ 본문(서론, 본론, 결론) ⑩ ORCID(영문) ⑪ 감사의 글(필요한 경우) ⑫
    References(영문) ⑬ 기호, 부록(필요한 경우) ⑭ 요약(국문) ⑮ 키워드(국문)"; abstract
    "단어수 제한: (영문) 150자 이상, 250자 이내 [필수사항]" (English rules), "10줄 이내(250단어
    이내)" (sample), "A concise and factual abstract of 150 to 175 words is required"
    (Instructions); keywords "3~5개 핵심 영어 단어 사용" (English rules), "Up to ten
    keywords" (Instructions); "논문 원고분량은 8쪽을 기본으로 한다. 부득이 한 경우 12쪽까지";
    "limited to 10,000 words or word equivalents"; citations "출전은 (저자명, 연도)의 형태 …
    (Choi et al., 2001; Kim, 2005; Yang & Lee, 2010)" (부속규정1 5.2) against "Every
    reference must be cited in the text using number(s) in square brackets"
    (Instructions); "참고문헌은 가능한 한 모두 영문으로 번역하여 작성하며, 알파벳 순으로
    정리한다"; format "저자명 (출판년도). "논문제목." 정기간행물명, 발행기관명, 권수(호수),
    인용한 쪽. DOI넘버"; captions "Fig. 3. System architecture" below, "Table 5. Critical
    success factors" above; ORCID of all authors "[필수사항]"; conflicts of interest and
    financial support disclosed; English proofreading with "Grammarly 또는 chatGPT".
- **Published practice** (Vol. 27 No. 5, September 2026; 10.6106/KJCEM.2026.27.5.135,
  .014 and .101 read): English abstracts of 152-241 words, 3-4 keywords; author-year
  citations "(SMG, 2013)", "Kim and Peavy (2022)", "Chen et al. (2024)"; alphabetical
  lists without the society, with "https://dx.doi.org/" links and no "(in Korean)"; ORCID
  section; captions "Fig. 1. Fireproofing spray work process", "Table 1. Experimental
  setup"; figures cited "<Fig. 6>"; no competing-interest, data or AI section.
- **DOIs.** 10.6106 DOIs from 2018 on are registered with KISTI, not Crossref (Crossref
  returns 404 and holds only works up to 2017); `verify-refs` and `ref-from-doi` read
  them from doi.org.
- **References.** The renderer `kjcem` reproduces the five stored entries verbatim: two
  articles with dx.doi.org links (Ding 2020, Fischler 1981), a thesis (Beltaos 1974), the
  regulation's article pattern with the society ("KICEM", Hong 2005) and an entry for
  10.6106/KJCEM.2026.27.5.135 built from its own metadata. A KAIS entry ("Academia-Industrial
  cooperation Society", lower case) and a proceedings entry were not stored because they
  do not convert to the other styles.
- **Gates.** `abstract_word_limit: 250` on the English abstract, `min_body_words: 2500`
  (eojeol), keywords 3-5, `word_limit: 10000`, `english_elements`. No competing-interest
  statement is gated.
- **Open questions:** the 2026 Instructions (numbered citations, 150-175-word abstract,
  up to ten keywords, equation numbers in square brackets) disagree with the regulation
  and every 2026 paper (author-year, 250 words, 3-5 keywords, (1) at the right);
  PaperFactory follows the regulation. Published lists vary in the DOI host, the society
  and "&"; no generative-AI disclosure rule exists.

## `jweik` — Journal of the Wind Engineering Institute of Korea (한국풍공학회지, pISSN 1226-7872 / eISSN 2713-9514)

Added 2026-12-16. Korean- or English-language papers; English and Korean abstracts and
keywords precede the body; English captions and English references.

- **Official pages, read 2026-12-16** (the site answers only browser-like requests):
  - 논문투고규정 (revised 2025-04-18): https://www.weik.or.kr/html/sub3_01.html; review
    rules …/sub3_02.html; guide and template page …/sub3_03.html with the template
    https://www.weik.or.kr/down/sample.hwp (text extracted). The 편집지침 the rules refer
    to is not online.
  - Quotes: "원고는 국문 또는 영문으로 작성할 수 있다"; "한글 2007이상 또는 MS-Word를
    사용하여 A4용지로 작성"; order "① 논문제목(국문 및 영문) ② 저자명(국문 및 영문) ③
    요약(영문 및 국문) ④ 본문 ⑤ 감사의 글(필요한 경우) ⑥ 참고문헌 ⑦ 기호(필요한 경우) ⑧
    부록(필요한 경우)"; "영문요약은 300단어(word) 이내로써 1문단(paragraph)로 작성한다";
    "국문요약은 빈칸 포함하여 600자 이내"; "키워드 … (10개이내)"; "논문길이는 8페이지를
    기본으로 하며, 최대 12면을 초과 할 수 없습니다"; citations "해당 본문내용의 오른쪽
    상단에 괄호( )를 하고 그 속에 참고문헌 번호를 나열순으로", list "본문에서 인용된 순서에
    따라"; journal format "저자명, “제목”, 학술지명, 권, 호, 인용한 쪽, 발행년월."; "참고문헌
    맨끝은 period “.”로 맺음"; "표, 그림 및 사진의 제목 및 내용은 영문으로 표기한다 … 첫
    글자만을 대문자로"; "Table 1 Format of table", "Fig. 1 Format of figure"; table titles
    above, figure titles below; membership of all authors.
- **Published practice** (10.37109/weik.2026.30.3.55, Korean body, and
  10.37109/weik.2025.29.2.17, English body; PDFs read): running head "한국풍공학회논문집";
  English abstracts of 167-247 words, Korean abstracts of 554-801 characters, 4-7
  keywords; chapters "I. 서 론"; citations "(1,2)", "(3-5)", "Ellingwood et al.(15)";
  numbered lists "Lee, S. and Ham, H.J., “Title”, Journal of the Architectural Institute of
  Korea, Vol.27, No.1, pp.77-84, 2011." with full journal names, English titles of Korean
  works and no DOIs or language tags; captions "Fig. 1 Example of exterior cladding
  damage …", "Table 3 …"; funding in 감사의 글; no competing-interest, data or AI statement.
- **DOIs.** 10.37109 DOIs are registered with Crossref (doi.org/ra gives "Crossref"), but
  each record lists the first author's affiliation ("㈜한양풍동실험연구소 사장, 공학박사") as
  a nameless first author. `verify-refs` drops such Korean affiliation entries when
  personal names follow.
- **References.** The renderer `weik` reproduces the seven stored entries verbatim: six
  taken from the two papers' lists (articles, a dissertation and a book with "1st
  Edition"; small punctuation slips normalised) and an entry for
  10.37109/weik.2025.29.2.17 built from its metadata with its DOI after the final period.
  A report entry (NIST Technical Note) is not stored because the parser reads its number
  as the publisher.
- **Gates.** `abstract_word_limit: 300` on the English abstract, `min_body_words: 2500`
  (eojeol), keywords up to ten, `english_elements`.
- **Open questions:** the 편집지침 is not online; reference spacing varies ("Vol. 18" in
  the template, "Vol.20" in 2026) and some 2025 papers use ASCE-like entries; Korean
  abstracts exceed 600 characters; no line spacing, figure resolution, competing-interest,
  data or AI policy is written; the 2025 English paper runs 15 pages against the 12-page
  limit.

## `ijcsm` — International Journal of Concrete Structures and Materials (SCIE; Korea Concrete Institute, Springer Nature; pISSN 1976-0485 / eISSN 2234-1315)

Added 2026-12-16. English-language open-access journal published under the auspices of the
Korea Concrete Institute; DOIs 10.1186/s40069-*, article numbers ("Int J Concr Struct Mater
20, 76 (2026)").

- **Official pages, read 2026-12-16** (the former ijcsm.springeropen.com pages redirect to
  Springer Nature Link): submission guidelines
  https://link.springer.com/journal/40069/submission-guidelines, research-article page
  https://link.springer.com/journal/40069/submission-guidelines/research, ethics
  https://link.springer.com/journal/40069/ethics-and-disclosures and the Springer Nature AI
  policy https://www.springernature.com/gp/policies/editorial-policies/ai-manuscript-preparation.
  - Quotes: abstract "250 words maximum… do not cite references in the abstract"; "9
    keywords maximum"; "There is no limit on the manuscript length for research articles
    and review articles"; title "Maximum 50 characters, including spaces between words";
    body "Introduction / Literature review/Research background/Research significance /
    Experimental investigation or procedure/Analytical investigation or procedure /
    Comparison of predictions and experimental results/Discussion of results / Summary and
    conclusions (… Use letter (1), (2), (3) …)"; "All manuscripts must contain the following
    sections under the heading 'Declarations': Availability of data and materials, Competing
    interests, Funding, Authors' contributions, Acknowledgements, Authors' information… write
    'Not applicable'"; "The authors declare that they have no competing interests";
    "Examples of the American Psychological Association (APA) reference style are shown
    below"; "Figure 1. Title of figure or photograph (below the figure)", "Table 1. Title of
    table (above the table)", "Figure titles (max 15 words)"; "width of 85 mm for half page
    width figure / width of 170 mm for full page width figure… approximately 300 dpi";
    "double-spaced… 12-point font size and Times New Roman… Include line and page
    numbering"; headings "1. Heading / 1.1 Subheading", "aligned center"; SI units
    encouraged; AI images "not derived from independently verifiable data… is not
    permitted".
- **Published practice** (Vol. 20, 2026: 10.1186/s40069-026-00960-y, -00950-0 and
  -00940-2): author-date citations "(Beushausen & Alexander, 2006)", "(Chen et al., 2019)",
  "Yoo et al. (2014b)"; alphabetical APA 7 lists with full journal names, "Article 103602"
  and https://doi.org/ links; captions printed "Fig. 1 …" and "Table 1 …"; titles of 96+
  characters; one paper prints highlights and a graphical abstract; end matter "Data
  availability", "Funding", "Contributions", "Competing interests".
- **References.** The guideline uses the `apa` renderer. Stored entries (verbatim): two
  articles (Beushausen 2006, Zhu 2020) and a report (Graybeal 2006) from
  10.1186/s40069-026-00960-y, and 10.1186/s40069-026-00950-0 rendered from its Crossref
  metadata.
- **Gates.** `abstract_word_limit: 250`, keywords up to 9, data availability and competing
  interests required (Declarations), AI artwork forbidden, AI use disclosed (Springer
  Nature). Body minimum 6,000 words (PaperFactory default).
- **Open questions:** the 50-character title limit contradicts the guide's own example and
  every 2026 title, so it is not gated; the guide's APA examples use "doi:" and MEDLINE
  abbreviations while print uses full names and https://doi.org/; the guide's caption form
  "Figure 1." differs from print "Fig. 1"; no section is named for an AI-use statement.

## `ijss` — International Journal of Steel Structures (SCIE; Korean Society of Steel Construction, Springer Nature; pISSN 1598-2351 / eISSN 2093-6311)

Added 2026-12-16. English-language official journal of the Korean Society of Steel
Construction, six issues a year; DOIs 10.1007/s13296-*.

- **Official pages, read 2026-12-16:** submission guidelines
  https://link.springer.com/journal/13296/submission-guidelines and aims and scope
  https://link.springer.com/journal/13296/aims-and-scope (read through a summarising
  fetcher, so quotes are short).
  - Quotes: "Please provide an abstract of 150 to 250 words"; "Please provide 4 to 6
    keywords"; "The length of the manuscript is strongly recommended to be less than 10,000
    words or word-equivalents"; "Please provide the length of the manuscript at the bottom
    of the title page"; "Cite references in the text by name and year in parentheses";
    "Reference list entries should be alphabetized by the last names of the first author";
    "If available, please always include DOIs as full DOI links"; declarations "placed in a
    'Declarations' section before the reference list" under "Statements and Declarations";
    "Figure captions begin with the term Fig. in bold type, followed by the figure number";
    line art 1200 dpi, combination 600 dpi, halftones 300 dpi; widths 84 and 174 mm;
    "Use a normal, plain font (e.g., 10-point Times Roman)"; "decimal system of headings
    with no more than three levels"; "Large Language Models (LLMs), such as ChatGPT, do not
    currently satisfy our authorship criteria… Use of an LLM should be properly documented
    in the Methods section".
- **Published practice** (10.1007/s13296-026-01119-x, -026-01131-1, -025-01009-8, reference
  texts from the Crossref deposits): APA 7 lists ("Article 106505", https://doi.org/ links,
  2005a/2005b), citations "(Keeler et al., 2017)", "(Ban & Shi, 2018)"; captions "Fig. 1 …",
  "Table 1 …"; headings "2.1 Eurocode (EN 1993-1-3)"; 3-7 keywords; no data availability
  statement printed.
- **References.** The guideline uses the `apa` renderer. Stored entries (verbatim): Alenezi
  2021 (article number) and Farkas 2013 (book with DOI), and 10.1007/s13296-025-01009-8
  rendered from its Crossref metadata. A conference entry with "(Vol. 119, pp. ...)" taught
  the APA parser to keep the volume of proceedings and edited books; it and the standard
  (CEN 2005) and a "2005b" entry are not stored because they do not convert to every other
  style.
- **Gates.** Abstract 150-250 words, keywords 4-6, 10,000 word-equivalents (warning),
  competing interests required, data availability encouraged, AI artwork forbidden, AI use
  documented. Body minimum 6,000 words (PaperFactory default).
- **Open questions:** whether a data availability statement is mandatory (published papers
  have none); line spacing and margins are not stated; published papers carry 3-7
  keywords.

## `scs` and `sem` — Steel and Composite Structures and Structural Engineering and Mechanics (SCIE; Techno-Press, Daejeon)

Added 2026-12-16. Two English-language SCIE journals of Techno-Press: *Steel and Composite
Structures* (pISSN 1229-9367 / eISSN 1598-6233, DOIs 10.12989/scs.*) and *Structural
Engineering and Mechanics* (pISSN 1225-4568 / eISSN 1598-6217, DOIs 10.12989/sem.*). Both
follow one set of site-wide instructions; no difference between them was found.

### `scs`

Steel and Composite Structures uses the shared Techno-Press record below. Its stored
references are the 2026 entries listed under References.

### `sem`

Structural Engineering and Mechanics uses the shared Techno-Press record below. Its stored
references are the 2026 entries and the template's code entry listed under References.

- **Official pages, read 2026-12-16:** Guide to Authors ("Last updated: 26.01.01")
  https://www.techno-press.com/documents/guide-to-authors, Authors' Guide
  https://www.techno-press.com/documents/authors-guide and the 2026 Word template
  (TP_Template(2026).docx).
  - Quotes: "published in the category of regular technical papers only"; first page "(1)
    a title … (Arial, 16pt), (2) all the name(s) and affiliations(s) … (3) an abstract of
    100~250 words …, (4) 5-10 keywords following the abstract"; abstract "approximately 250
    words (about 15 lines). Do not have References, Equations, Figures, or Tables in the
    abstract"; keywords "In alphabetical order and in lower case, each keyword should be
    separated by a semicolon (;)"; length "within the range of 12-24 journal pages";
    citations "A numeric citation style (e.g., [1], [2, 3], [5-8], Kim et al. [2]) … listed
    in the order of appearance. 'et al.' should be in regular (non-italic) font"; list "APA
    style … listed in the order of appearance, use the Word numbering feature … no bold, non
    italic, DOIs should be activated (hyperlinked) and end with a period"; captions "the
    full word 'Figure' followed by the figure number and a period (e.g., Figure 1.)";
    Conclusions "as a coherent narrative in paragraph form, rather than as a list of bullet
    points"; template example "ACI 318 (2011). Building code requirements for structural
    concrete and commentary. American Concrete Institute, Farmington Hills, MI, USA."
- **Published practice** (reference lists read on KoreaScience because the publisher's PDFs
  are paywalled): 2026 papers (10.12989/scs.2026.60.1.091, scs.2026.60.1.041,
  sem.2026.99.1.107) follow the new style with commas between authors and full journal
  names, but vary (no comma after the surname in scs.2026.58.1.053, DOIs without the final
  period); 2025 papers (sem.2025.96.1.035, scs.2025.55.4.307) still used the old author-year
  style: alphabetical, "and", quoted titles and abbreviated journal names.
- **DOIs.** 10.12989 is a Crossref prefix, but Crossref holds no metadata for Techno-Press
  DOIs deposited after May 2017 and doi.org serves none either, so `verify-refs` reports
  recent SCS and SEM DOIs as errors to check by hand (the message now says so). From SCS
  vol. 61 and SEM vol. 100 (about October 2026) DOIs end with an article sequence number
  (10.12989/scs.2026.61.1.01) instead of the first page.
- **References.** The new renderer `technopress` reproduces the stored entries verbatim:
  SCS Mojtabaei 2021 (article number; final period after the DOI added as the guide asks),
  Hirt 2013 (book) and Xiao 2012 (dissertation); SEM Olmati 2013, Johnson 1985 and the
  template's ACI 318 entry. The list label "[n]" is PaperFactory's choice for the Word
  numbering. EN 1994-1-1 and ANSI/AISC 360-16 entries were not stored because they do not
  convert to every other style.
- **Gates.** Abstract 100-250 words, keywords 5-10. No competing-interest, data-availability
  or AI declaration is gated because the instructions ask for none. Body minimum 6,000
  words (PaperFactory default).
- **Open questions:** the printed caption form and in-text citations of 2026 papers could
  not be read; no generative-AI, competing-interest or data policy, APC amount or figure
  resolution is stated; the guide (Equation 3.0, .jpg only, captions before tables) and
  the Authors' Guide (equation editor, JPG/PNG, bottom captions) disagree in places.

## `asce_jbe` — ASCE Journal of Bridge Engineering

Checked 2026-12-16. ascelibrary.org pages return 403 to direct fetches, so the
journal-page quotes below are from search-result excerpts of those pages.

- **Scope.** https://ascelibrary.org/page/jbenf2/editorialboard (search excerpt):
  "publishes papers about all aspects of the art and science of bridge
  engineering ... research that advances the practice and profession of bridge
  engineering", covering "issues, projects, materials, design, fabrication,
  construction, inspection, evaluation, safety, performance, management,
  retrofitting, rehabilitation, repair, and demolition".
- **Data Papers.** JBE publishes Data Papers, e.g. "A Benchmark Data Set for
  Vision-Based Traffic Load Monitoring in a Cable-Stayed Bridge"
  (10.1061/JBENF2.BEENG-6336), 10.1061/JBENF2.BEENG-7318, 10.1061/JBENF2.BEENG-8162.
  ASCE Journals Overview (https://ascelibrary.org/author-center/journals-overview):
  a data paper "must include a link to the complete data set archived at a
  publicly accessible repository", 30 pages.
- **Indexing.** Peeref (https://www.peeref.com/journals/4238/journal-of-bridge-engineering):
  "Science Citation Index Expanded (SCIE)" Indexed. SCImago
  (https://www.scimagojr.com/journalsearch.php?q=16521&tip=sid&clean=0, search
  excerpt): "SJR 2025: 1.087", best quartile Q1, Building and Construction Q1 (2025);
  Civil and Structural Engineering 1.087 Q1 in SCImago's Northern America category
  ranking excerpt. scijournal.org/j-bridge-eng: "SJR Score 1.087", "SJR and H-Index
  data comes from SCImago".
- **Shared ASCE author guide.** Abstract (300 words max, template asks 250-300),
  optional Practical Applications (150-200 words, "include ... whenever possible"),
  optional author keywords (3-10), Data Availability Statement before the
  Acknowledgments, figure formats, author-date references, and the 30-page limit
  (technical papers and case studies, "including references, figures, tables,
  and captions") are copied from `asce_jse`; all ASCE journals use the same Author
  Center (https://ascelibrary.org/author-center/preparing-manuscript). No
  journal-specific override was found for any of these.
- **AI policy (new, not in `asce_jse`).** https://ascelibrary.org/author-center/ai-policy
  (search excerpt): AI software "cannot be listed as an author"; "Authors are
  required to disclose whether AI tools were used in the creation and preparation
  of their manuscripts. ASCE reserves the right to ask for and receive detailed
  information on how LLMs and AI were used." Recorded as `submission_notes.ai_policy`,
  which makes the `ai_declaration` gate critical.
- **Conflicts of interest.** https://ascelibrary.org/author-center/journals-policies-ethics
  (search excerpt): authors should disclose potential conflicts of interest,
  "including their appearance". No manuscript section is prescribed, so it is
  written into `ethical_requirements` without triggering the competing-interests gate.
- **SDGs.** The journal pages ask authors "to categorize their research using at
  least one of the Sustainable Development Goals" (search excerpt).
- **Reference examples.** Three papers from this journal, rendered by
  `python cli.py ref-from-doi <DOI> -j asce_jbe` (Crossref, `asce` renderer):
  - `Lei, X., Y. Dong, and D. M. Frangopol. 2023. "Sustainable Life-Cycle Maintenance Policymaking for Network-Level Deteriorating Bridges with a Convolutional Autoencoder–Structured Reinforcement Learning Agent." J. Bridge Eng., 28 (9), 04023063. https://doi.org/10.1061/jbenf2.beeng-6159.`
  - `Li, J., and L. Xu. 2023. "Seismic Responses and Damage Control of Long-Span Continuous Rigid-Frame Bridges Considering the Longitudinal Pounding Effect under Strong Ground Motions." J. Bridge Eng., 28 (2), 04022140. https://doi.org/10.1061/jbenf2.beeng-5871.`
  - `Xiong, W., C. S. Cai, R. Zhang, H. Shi, and C. Xu. 2023. "Review of Hydraulic Bridge Failures: Historical Statistic Analysis, Failure Modes, and Prediction Methods." J. Bridge Eng., 28 (4), 03123001. https://doi.org/10.1061/jbenf2.beeng-5763.`
- **Open questions:**
  - `competing_interests`: ASCE asks authors to disclose potential conflicts of interest but no manuscript section or wording was found.
  - `ai_disclosure_location`: The AI Policy requires disclosure of AI use but does not say where; `ai_policy` therefore makes the ai_declaration gate critical with a generic location.
  - `page_limits`: The 30/45/7-page limits are the shared ASCE limits (Author Center); no journal-specific limit was found, and the 45-page review and 7-page technical note limits were not re-checked on a fetched page.
  - `manuscript_types`: The journal page (ascelibrary.org) is Cloudflare-blocked; paper types are the shared ASCE types plus those seen in this journal's content listings.
  - `practical_applications`: No journal-specific rule seen; the shared Author Center says to include it whenever possible (optional).
  - `data_paper`: JBE publishes Data Papers (e.g., 10.1061/JBENF2.BEENG-6336, BEENG-7318, BEENG-8162), but no JBE-specific data-paper guidance was seen; the 30-page limit and repository link come from the general ASCE Journals Overview.
  - `reference_examples`: Rendered by the project's asce renderer from Crossref. Published ASCE reference lists put article titles in sentence case and DOIs in upper case; the renderer keeps Crossref's title case and lower-case DOI. Not edited by hand.

## `asce_jmce` — ASCE Journal of Materials in Civil Engineering

Checked 2026-12-16. ascelibrary.org pages return 403 to direct fetches, so the
journal-page quotes below are from search-result excerpts of those pages.

- **Scope.** https://ascelibrary.org/page/jmcee7/editorialboard (search excerpt):
  "development, processing, evaluation, applications, and performance of
  construction materials in civil engineering", in four sections: Section A
  cements and concretes ("processing-microstructure-performance relationships of
  cementitious binders and concretes"), Section B bituminous/flexible pavements,
  Section C geo-materials ("soils located in and around civil infrastructure
  systems"), Section D hybrid, masonry/metals/timber ("fiber-reinforced polymers,
  steel, wood and timber, masonry and historic materials, and non-destructive
  testing"). Section A editors: "Papers dealing with pure chemistry are not of
  primary interest ..." and discourage reports of "just the results from a large
  set of experiments without delving into the fundamental aspects of materials
  science or mechanics" (Status Report: Section A, 10.1061/(ASCE)MT.1943-5533.0003835).
  Recorded as `submission_notes.journal_sections`.
- **Indexing.** Peeref (https://www.peeref.com/journals/4770): "Science Citation
  Index Expanded (SCIE)" Indexed. SCImago
  (https://www.scimagojr.com/journalsearch.php?q=16299&tip=sid&clean=0, search
  excerpt): "SJR 2025: 0.878", best quartile Q1, "#44 of 261 in Building and
  Construction (Q1, 2025)". scijournal.org/j-mater-civil-eng: 0.878 (2025) vs
  0.861 (2024), SCImago data.
- **Shared ASCE author guide.** Abstract (300 words max, template asks 250-300),
  optional Practical Applications (150-200 words, "include ... whenever possible"),
  optional author keywords (3-10), Data Availability Statement before the
  Acknowledgments, figure formats, author-date references, and the 30-page limit
  (technical papers and case studies, "including references, figures, tables,
  and captions") are copied from `asce_jse`; all ASCE journals use the same Author
  Center (https://ascelibrary.org/author-center/preparing-manuscript). No
  journal-specific override was found for any of these.
- **AI policy (new, not in `asce_jse`).** https://ascelibrary.org/author-center/ai-policy
  (search excerpt): AI software "cannot be listed as an author"; "Authors are
  required to disclose whether AI tools were used in the creation and preparation
  of their manuscripts. ASCE reserves the right to ask for and receive detailed
  information on how LLMs and AI were used." Recorded as `submission_notes.ai_policy`,
  which makes the `ai_declaration` gate critical.
- **Conflicts of interest.** https://ascelibrary.org/author-center/journals-policies-ethics
  (search excerpt): authors should disclose potential conflicts of interest,
  "including their appearance". No manuscript section is prescribed, so it is
  written into `ethical_requirements` without triggering the competing-interests gate.
- **SDGs.** The journal pages ask authors "to categorize their research using at
  least one of the Sustainable Development Goals" (search excerpt).
- **Reference examples.** Three papers from this journal, rendered by
  `python cli.py ref-from-doi <DOI> -j asce_jmce` (Crossref, `asce` renderer):
  - `Gopalakrishna, B., and D. Pasla. 2024. "Durability Performance of Recycled Aggregate Geopolymer Concrete Incorporating Fly Ash and Ground Granulated Blast Furnace Slag." J. Mater. Civ. Eng., 36 (4), 04024037. https://doi.org/10.1061/jmcee7.mteng-17067.`
  - `Liu, M., J. Hu, J. Sun, Y. Li, and S. Luo. 2023. "Characterization of Roadway Epoxy Asphalt Binder with Different Epoxy Contents." J. Mater. Civ. Eng., 35 (6), 04023144. https://doi.org/10.1061/jmcee7.mteng-15332.`
  - `Zamani, A. A., M. Ahmadi, A. Dalvand, and F. Aslani. 2023. "Effect of Single and Hybrid Fibers on Mechanical Properties of High-Strength Self-Compacting Concrete Incorporating 100% Waste Aggregate." J. Mater. Civ. Eng., 35 (1), 04022365. https://doi.org/10.1061/(asce)mt.1943-5533.0004528.`
- **Open questions:**
  - `competing_interests`: ASCE asks authors to disclose potential conflicts of interest but no manuscript section or wording was found.
  - `ai_disclosure_location`: The AI Policy requires disclosure of AI use but does not say where; `ai_policy` therefore makes the ai_declaration gate critical with a generic location.
  - `page_limits`: The 30/45/7-page limits are the shared ASCE limits (Author Center); no journal-specific limit was found, and the 45-page review and 7-page technical note limits were not re-checked on a fetched page.
  - `manuscript_types`: The journal page (ascelibrary.org) is Cloudflare-blocked; paper types are the shared ASCE types plus those seen in this journal's content listings.
  - `practical_applications`: No journal-specific rule seen; the shared Author Center says to include it whenever possible (optional).
  - `sjr_categories`: 2025 quartiles for Civil and Structural Engineering and Mechanics of Materials were not visible in the SCImago excerpts.
  - `data_paper`: Whether JMCE accepts Data Papers was not confirmed.
  - `reference_examples`: Rendered by the project's asce renderer from Crossref. Published ASCE reference lists put article titles in sentence case and DOIs in upper case; the renderer keeps Crossref's title case and lower-case DOI. Not edited by hand.

## `asce_jcem` — ASCE Journal of Construction Engineering and Management

Checked 2026-12-16. ascelibrary.org pages return 403 to direct fetches, so the
journal-page quotes below are from search-result excerpts of those pages.

- **Scope.** https://ascelibrary.org/page/jcemd4/editorialboard (search excerpt):
  "advance the science of construction engineering, harmonize construction
  practices with design theories, and further education and research in
  construction engineering and management. Topics include, but are not limited to
  ... construction material handling, equipment, production planning,
  specifications, scheduling, estimating, cost control, quality control, labor
  productivity, inspection, contract administration, construction management,
  computer applications, and environmental concerns."
- **Data availability.** JCEM ran an early Data Availability Policy (editorial
  10.1061/(ASCE)CO.1943-7862.0001263); the current shared Author Center rule
  (mandatory statement) supersedes it.
- **Indexing.** Peeref (https://www.peeref.com/journals/4378/journal-of-construction-engineering-and-management):
  "Science Citation Index Expanded (SCIE)" Indexed. SCImago
  (https://www.scimagojr.com/journalsearch.php?q=16273&tip=sid, search excerpt):
  SJR 2025 1.108, best quartile Q1, "#54 of 445" Civil and Structural Engineering
  (Q1, 2025). scijournal.org/j-constr-eng-m-asce: 1.108 (2025) vs 1.113 (2024).
- **Shared ASCE author guide.** Abstract (300 words max, template asks 250-300),
  optional Practical Applications (150-200 words, "include ... whenever possible"),
  optional author keywords (3-10), Data Availability Statement before the
  Acknowledgments, figure formats, author-date references, and the 30-page limit
  (technical papers and case studies, "including references, figures, tables,
  and captions") are copied from `asce_jse`; all ASCE journals use the same Author
  Center (https://ascelibrary.org/author-center/preparing-manuscript). No
  journal-specific override was found for any of these.
- **AI policy (new, not in `asce_jse`).** https://ascelibrary.org/author-center/ai-policy
  (search excerpt): AI software "cannot be listed as an author"; "Authors are
  required to disclose whether AI tools were used in the creation and preparation
  of their manuscripts. ASCE reserves the right to ask for and receive detailed
  information on how LLMs and AI were used." Recorded as `submission_notes.ai_policy`,
  which makes the `ai_declaration` gate critical.
- **Conflicts of interest.** https://ascelibrary.org/author-center/journals-policies-ethics
  (search excerpt): authors should disclose potential conflicts of interest,
  "including their appearance". No manuscript section is prescribed, so it is
  written into `ethical_requirements` without triggering the competing-interests gate.
- **SDGs.** The journal pages ask authors "to categorize their research using at
  least one of the Sustainable Development Goals" (search excerpt).
- **Reference examples.** Three papers from this journal, rendered by
  `python cli.py ref-from-doi <DOI> -j asce_jcem` (Crossref, `asce` renderer):
  - `Liu, H., S. Han, and Z. Zhu. 2023. "Blockchain Technology toward Smart Construction: Review and Future Directions." J. Constr. Eng. Manag., 149 (3), 03123002. https://doi.org/10.1061/jcemd4.coeng-11929.`
  - `Shehadeh, A., and O. Alshboul. 2025. "Game Theory Integration in Construction Management: A Comprehensive Approach to Cost, Risk, and Coordination under Uncertainty." J. Constr. Eng. Manag., 151 (5), 04025039. https://doi.org/10.1061/jcemd4.coeng-15109.`
  - `Wang, J., S. Zhang, P. Fenn, X. Luo, Y. Liu, and L. Zhao. 2023. "Adopting BIM to Facilitate Dispute Management in the Construction Industry: A Conceptual Framework Development." J. Constr. Eng. Manag., 149 (1), 03122010. https://doi.org/10.1061/(asce)co.1943-7862.0002419.`
- **Open questions:**
  - `competing_interests`: ASCE asks authors to disclose potential conflicts of interest but no manuscript section or wording was found.
  - `ai_disclosure_location`: The AI Policy requires disclosure of AI use but does not say where; `ai_policy` therefore makes the ai_declaration gate critical with a generic location.
  - `page_limits`: The 30/45/7-page limits are the shared ASCE limits (Author Center); no journal-specific limit was found, and the 45-page review and 7-page technical note limits were not re-checked on a fetched page.
  - `manuscript_types`: The journal page (ascelibrary.org) is Cloudflare-blocked; paper types are the shared ASCE types plus those seen in this journal's content listings.
  - `practical_applications`: No journal-specific rule seen; the shared Author Center says to include it whenever possible (optional).
  - `sjr_categories`: Building and Construction, Industrial Relations and Strategy and Management quartiles (all Q1 on journalindexes.com) were not seen on SCImago.
  - `human_subjects`: No JCEM rule on ethics/IRB approval for survey or interview studies was found.
  - `data_paper`: Whether JCEM accepts Data Papers was not confirmed.
  - `reference_examples`: Rendered by the project's asce renderer from Crossref. Published ASCE reference lists put article titles in sentence case and DOIs in upper case (e.g. https://doi.org/10.1061/JBENF2.BEENG-5763); the renderer keeps Crossref's title case and lower-case DOI. ASCE abbreviates JCEM as 'J. Constr. Eng. Manage.', the renderer gives 'J. Constr. Eng. Manag.'. Not edited by hand.

## `asce_jcce` — ASCE Journal of Computing in Civil Engineering

Checked 2026-12-16. ascelibrary.org pages return 403 to direct fetches, so the
journal-page quotes below are from search-result excerpts of those pages.

- **Scope.** https://ascelibrary.org/page/jccee5/editorialboard (search excerpt):
  a resource for "researchers, practitioners, and students" on "advances and
  innovative ideas in computing as applicable to the civil engineering
  profession"; emerging areas "big data analytics, artificial intelligence,
  building information modeling, sensors and sensing systems, automation,
  robotics", across structures, materials, water resources, geotechnical,
  construction, transportation and infrastructure systems; editors also invite
  work on climate change impacts and sustainable development.
- **Data Papers (journal-specific).** Editor's Note "Introducing Data Papers: A New
  Article Type in the Journal of Computing in Civil Engineering"
  (10.1061/JCCEE5.CPENG-7616, Vol. 40, Issue 3, May 2026; search excerpt):
  "Manuscripts for data papers must not exceed 30 pages"; "The data set must be
  deposited in a trusted, publicly accessible, and persistent repository that
  assigns a digital object identifier (DOI)", openly available without
  restrictions; sections on data set description, methodology, validation and
  quality control, usage notes. Recorded as `submission_notes.data_paper`.
- **Indexing.** Peeref (https://www.peeref.com/journals/4376/journal-of-computing-in-civil-engineering):
  "Science Citation Index Expanded (SCIE)" Indexed. SCImago
  (https://www.scimagojr.com/journalsearch.php?q=18643&tip=sid, search excerpt):
  "SJR 2025: 1.095, best quartile Q1", "Civil and Structural Engineering | 2025 |
  Q1". scijournal.org/j-comput-civil-eng: 1.095 (2025) vs 1.244 (2024).
- **Shared ASCE author guide.** Abstract (300 words max, template asks 250-300),
  optional Practical Applications (150-200 words, "include ... whenever possible"),
  optional author keywords (3-10), Data Availability Statement before the
  Acknowledgments, figure formats, author-date references, and the 30-page limit
  (technical papers and case studies, "including references, figures, tables,
  and captions") are copied from `asce_jse`; all ASCE journals use the same Author
  Center (https://ascelibrary.org/author-center/preparing-manuscript). No
  journal-specific override was found for any of these.
- **AI policy (new, not in `asce_jse`).** https://ascelibrary.org/author-center/ai-policy
  (search excerpt): AI software "cannot be listed as an author"; "Authors are
  required to disclose whether AI tools were used in the creation and preparation
  of their manuscripts. ASCE reserves the right to ask for and receive detailed
  information on how LLMs and AI were used." Recorded as `submission_notes.ai_policy`,
  which makes the `ai_declaration` gate critical.
- **Conflicts of interest.** https://ascelibrary.org/author-center/journals-policies-ethics
  (search excerpt): authors should disclose potential conflicts of interest,
  "including their appearance". No manuscript section is prescribed, so it is
  written into `ethical_requirements` without triggering the competing-interests gate.
- **SDGs.** The journal pages ask authors "to categorize their research using at
  least one of the Sustainable Development Goals" (search excerpt).
- **Reference examples.** Three papers from this journal, rendered by
  `python cli.py ref-from-doi <DOI> -j asce_jcce` (Crossref, `asce` renderer):
  - `Bolourian, N., M. Nasrollahi, F. Bahreini, and A. Hammad. 2023. "Point Cloud–Based Concrete Surface Defect Semantic Segmentation." J. Comput. Civ. Eng., 37 (2), 04022056. https://doi.org/10.1061/jccee5.cpeng-5009.`
  - `Cai, J., A. Du, X. Liang, and S. Li. 2023. "Prediction-Based Path Planning for Safe and Efficient Human–Robot Collaboration in Construction via Deep Reinforcement Learning." J. Comput. Civ. Eng., 37 (1), 04022046. https://doi.org/10.1061/(asce)cp.1943-5487.0001056.`
  - `Madubuike, O. C., and C. J. Anumba. 2023. "Digital Twin–Based Health Care Facilities Management." J. Comput. Civ. Eng., 37 (2), 04022057. https://doi.org/10.1061/jccee5.cpeng-4842.`
- **Open questions:**
  - `competing_interests`: ASCE asks authors to disclose potential conflicts of interest but no manuscript section or wording was found.
  - `ai_disclosure_location`: The AI Policy requires disclosure of AI use but does not say where; `ai_policy` therefore makes the ai_declaration gate critical with a generic location.
  - `page_limits`: The 30/45/7-page limits are the shared ASCE limits (Author Center); no journal-specific limit was found, and the 45-page review and 7-page technical note limits were not re-checked on a fetched page.
  - `manuscript_types`: The journal page (ascelibrary.org) is Cloudflare-blocked; paper types are the shared ASCE types plus those seen in this journal's content listings.
  - `practical_applications`: No journal-specific rule seen; the shared Author Center says to include it whenever possible (optional).
  - `sjr_categories`: Computer Science Applications 2025 quartile not seen on SCImago (a secondary source says Q1).
  - `reference_examples`: Rendered by the project's asce renderer from Crossref. Published ASCE reference lists put article titles in sentence case and DOIs in upper case; the renderer keeps Crossref's title case and lower-case DOI. Not edited by hand.

## `cem_con_res` — Cement and Concrete Research (ISSN 0008-8846)

New guideline, checked 2026-12-16. The ScienceDirect guide returns HTTP 403 to automated
fetches, so it was read through search-engine excerpts of
https://www.sciencedirect.com/journal/cement-and-concrete-research/publish/guide-for-authors
and https://www.elsevier.com/journals/cement-and-concrete-research/0008-8846/guide-for-authors.
The Elsevier-wide policies (AI declaration, competing interests, CRediT) are those in
"Policies shared by all Elsevier journals".

- **Scope.** Elsevier journal page (https://shop.elsevier.com/journals/cement-and-concrete-research/0008-8846):
  "The aim of Cement and Concrete Research is to publish the best research on the materials
  science and engineering of cement, cement composites, mortars, concrete and other allied
  materials that incorporate cement or other mineral binders."
- **Abstract: 250 words.** "You are required to provide a concise and factual abstract
  that does not exceed 250 words."
- **Keywords: 1 to 7.** "You are required to provide 1 to 7 keywords for indexing
  purposes. Keywords should be written in English. Avoid keywords consisting of multiple
  words (using "and" or "of")." (An Author Information Pack from 2011 asked for up to five
  from a list; that is superseded.)
- **Highlights: encouraged.** "You are encouraged to provide article highlights at
  submission." 3 to 5 bullets, "each a maximum of 85 characters, including spaces", in a
  separate file with "highlights" in the file name.
- **Graphical abstract.** No section was visible in the guide excerpts (the table of
  contents shows Highlights but no Graphical abstract). Recorded as not required.
- **Article types and length.** "Research Papers, Reviews, Communications (maximum 6
  manuscript pages), and Discussions (maximum 4 manuscript pages, including tables and
  figures)". Word files in single-column layout; tables as editable text; SI units.
- **Reference style: Elsevier Numbered with Titles.**
  - Guide: "Indicate references by ... a number within square brackets"; "Number
    references in the order they appear"; journal names abbreviated per LTWA.
  - CSL: `dependent/cement-and-concrete-research.csl` → `elsevier-with-titles`, numeric.
    The parent prints no issue number and no italics.
  - Crossref (100 articles since 2025-06-01): 51 initials-first strings, 0 Vancouver, 3
    Harvard-like. Example in final form: 10.1016/j.cemconres.2025.107867 → "I.H. Shah,
    S.A. Miller, D. Jiang, R.J. Myers, Cement substitution with secondary materials ...".
- **Examples** (rendered by `ref-from-doi -j cem_con_res`, Crossref metadata):
  - Asteris et al. 2021, 10.1016/j.cemconres.2021.106449;
  - Canbek et al. 2022, 10.1016/j.cemconres.2022.106925;
  - Sheiati et al. 2023, 10.1016/j.cemconres.2023.107231.
  Differences from print: titles keep Crossref's capitalisation ("... through Machine
  Learning"); the journal prints titles in sentence case.
- **Indexing.** SJR 2025 6.233, Q1 (SCImago Building and Construction table as served by a
  search engine, rank 1 of 261, "Metrics based on Scopus® data as of March 2026"; same value
  on https://www.scijournal.org/cement-concrete-res). Category quartiles and "Web of Science
  (SCIE)" from https://journalsearches.com/journal.php?title=cement+and+concrete+research:
  Building and Construction Q1, Materials Science (miscellaneous) Q1 (no year stated).
- **Open questions:**
  - Whether a graphical abstract is accepted.
  - The journal's research-data option and data-statement wording.
  - Artwork rules (resolution, widths) follow Elsevier's general artwork guide, not this
    journal's guide.
  - Category quartiles are from an aggregator without a year; re-check on scimagojr.com.

## `compos_struct` — Composite Structures (ISSN 0263-8223)

New guideline, checked 2026-12-16, from search-engine excerpts of
https://www.sciencedirect.com/journal/composite-structures/publish/guide-for-authors
(HTTP 403 to automated fetches). Elsevier-wide policies as in "Policies shared by all
Elsevier journals".

- **Scope.** https://shop.elsevier.com/journals/composite-structures/0263-8223: "The
  journal publishes papers which contribute to knowledge in the use of composite materials
  in engineering structures."
- **Abstract: 250 words.** "a concise and factual abstract which does not exceed 250
  words"; purpose, principal results, major conclusions.
- **Keywords: 1 to 7.** "1 to 7 keywords for indexing purposes", English, avoid
  multi-word keywords with "and"/"of".
- **Highlights: encouraged.** "You are encouraged to provide article highlights at
  submission"; 3 to 5 bullets, max 85 characters each including spaces.
- **Graphical abstract.** Not described in the excerpts. The guide says "the use of
  generative AI or AI-assisted tools in the production of artwork such as for graphical
  abstracts is not permitted" → `figures_tables.ai_artwork_note` (critical `ai_artwork`
  gate, as for JBE).
- **Article types.** Research papers, review articles, case studies, technical notes,
  book reviews, reports of conferences and meetings, letters to the Editor. No length
  limits seen.
- **Reference style: Elsevier Vancouver (numbered).**
  - Guide: "Indicate references by adding a number within square brackets in the text.
    Number references in the order they appear in your article. Abbreviate journal names
    according to the List of Title Word Abbreviations (LTWA)." Web references need the
    full URL and the last-accessed date.
  - CSL: `dependent/composite-structures.csl` → `elsevier-vancouver`, numeric.
  - Crossref (100 articles since 2025-06-01): 85 Vancouver-like strings, 43 initials-first,
    21 Harvard-like. Example: 10.1016/j.compstruct.2025.119835 → "Hoai L, Trai VK, Tran VK,
    Nguyen Thi Thu H. Static and dynamic response of ...".
- **Examples** (rendered by `ref-from-doi -j compos_struct`):
  - Hosseini, Nematzadeh & Chastre 2021, 10.1016/j.compstruct.2020.113010;
  - Ji, Yeon & Hong 2023, 10.1016/j.compstruct.2023.116842;
  - Chou et al. 2023, 10.1016/j.compstruct.2023.116689.
  No differences from the Vancouver layout were found.
- **Indexing.** SJR 2025 1.660, Q1 (SCImago ranking table excerpt "1.660 Q1", Scopus data
  as of March 2026; scijournal.org "2025 ... vs 1.761 in 2024"). Categories and SCIE from
  https://journalsearches.com/journal.php?title=composite+structures: Ceramics and
  Composites Q1, Civil and Structural Engineering Q1.
- **Open questions:**
  - Graphical abstract status (optional/encouraged) not seen.
  - The guide's own reference-format section; Vancouver rests on CSL + Crossref counts.
  - Research-data option; artwork resolution and widths are Elsevier defaults.
  - Category quartiles without a year.

## `structures` — Structures (ISSN 2352-0124)

New guideline, checked 2026-12-16, from search-engine excerpts of
https://www.sciencedirect.com/journal/structures/publish/guide-for-authors and
https://www.elsevier.com/journals/structures/2352-0124/guide-for-authors (HTTP 403 to
automated fetches). Journal of the Institution of Structural Engineers. Elsevier-wide
policies as in "Policies shared by all Elsevier journals".

- **Scope.** https://shop.elsevier.com/journals/structures/2352-0124: "Structures aims to
  publish internationally-leading research across the full breadth of structural
  engineering." Excludes roads, railways, tunnels, dams and non-built-environment objects.
- **Abstract: no limit seen; 250 kept as a placeholder.** "A concise and factual abstract
  is required ... The abstract should state briefly the purpose of the research, the
  principal results and major conclusions." Two searches found no word count.
- **Keywords: up to 10.** "Immediately after the abstract, provide a maximum of 10
  keywords, using American spelling and avoiding general and plural terms and multiple
  concepts."
- **Highlights: optional, encouraged.** 3 to 5 bullets, max 85 characters, separate file.
- **Graphical abstract: optional, encouraged.** Elsevier page: minimum 531 x 1328 pixels
  (h x w); ScienceDirect page: readable at 5 x 13 cm at 96 dpi; TIFF, EPS, PDF or MS Office.
- **Article types and length.** "Original research papers (preferably no more than 30
  double line spaced manuscript pages including tables and figures), review articles (no
  more than 50 ...), short communications (no more than 10 ...)".
- **Reference style: Elsevier Vancouver (numbered).**
  - Guide: "Indicate references by number(s) in square brackets in line with the text ...
    Number the references (numbers in square brackets) in the list in the order in which
    they appear in the text." Any consistent style at submission.
  - CSL: `dependent/structures.csl` → `elsevier-vancouver`, numeric.
  - Crossref (100 articles since 2025-06-01) was inconclusive: 27 Vancouver-like, 20
    initials-first, 16 Harvard-like, 210 other. Example: 10.1016/j.istruc.2026.112301 →
    "Park R. State of the art report: ductility evaluation from laboratory ...".
- **Examples** (rendered by `ref-from-doi -j structures`):
  - Zhou, Du & Luo 2024, 10.1016/j.istruc.2024.106726;
  - Wang et al. 2023, 10.1016/j.istruc.2023.104968;
  - Xiong et al. 2022, 10.1016/j.istruc.2022.08.089 (pages 1429–42).
  Todorov & Muntasir Billah 2022 (10.1016/j.istruc.2022.05.067) was replaced: Crossref
  stores the second author as family "Muntasir Billah", which renders "Muntasir Billah AHM".
- **Indexing.** SJR 2025 1.108 from the TU Dresden research portal ("Scopus rating (2025):
  CiteScore 7.1 SJR 1.108", search excerpt); SCImago's 2024 table shows 1.085 Q1. Categories
  and SCIE from https://journalsearches.com/journal.php?title=structures: Architecture,
  Building and Construction, Civil and Structural Engineering, Safety, Risk, Reliability
  and Quality — all Q1.
- **Open questions:**
  - Abstract word limit (250 is the Elsevier default, not confirmed).
  - Reference style rests on the CSL mapping only.
  - Research-data option; artwork rules are Elsevier defaults.
  - The 2025 SJR is second-hand (university portal); quartiles without a year.

## `soil_dyn_earthq` — Soil Dynamics and Earthquake Engineering (ISSN 0267-7261)

New guideline, checked 2026-12-16, from search-engine excerpts of
https://www.sciencedirect.com/journal/soil-dynamics-and-earthquake-engineering/publish/guide-for-authors
and https://www.elsevier.com/journals/soil-dynamics-and-earthquake-engineering/02677261/guide-for-authors
(HTTP 403 to automated fetches). Elsevier-wide policies as in "Policies shared by all
Elsevier journals".

- **Scope.** https://shop.elsevier.com/journals/soil-dynamics-and-earthquake-engineering/0267-7261:
  "The journal aims to encourage and enhance the role of mechanics and other disciplines"
  in earthquake and geotechnical earthquake engineering; "Emphasis is placed on new
  concepts and techniques".
- **Abstract: 250 words.** Concise and factual, not exceeding 250 words. "Abstracts must be
  able to stand alone ... Avoid references. If any are essential to include, ensure that
  you cite the author(s) and year(s)."
- **Keywords: 1 to 7**, English, no multi-word "and"/"of" keywords.
- **Highlights: required.** "You are required to provide article highlights at
  submission." 3 to 5 bullets, max 85 characters each.
- **Graphical abstract: optional, encouraged.** TIFF, EPS, PDF or MS Office.
- **Article types.** "Technical Notes: These are very short papers with a length of only
  four journal pages including everything." Discussions are emailed to the Editor within
  three months of online publication. Special-issue article type for special issues.
- **AI in figures.** The guide allows AI tools for explanatory diagrams, and for data plots
  when derived from the data by reproducible methods → recorded as `ai_tools_note` (no
  `ai_artwork_note` ban).
- **Reference style: Elsevier Vancouver (numbered).**
  - Guide: references "by number(s) in square brackets in line with the text", numbered by
    first appearance; "Please note the shortened form for last page number. e.g., 51-9, and
    that for more than 6 authors the first 6 should be listed followed by 'et al.'" — this
    is the Vancouver page and author rule.
  - CSL: `dependent/soil-dynamics-and-earthquake-engineering.csl` → `elsevier-vancouver`.
  - Crossref (100 articles since 2025-06-01): 17 Vancouver-like strings, 1 initials-first.
- **Examples** (rendered by `ref-from-doi -j soil_dyn_earthq`):
  - Kazemi, Asgarkhani & Jankowski 2023, 10.1016/j.soildyn.2023.107761;
  - Iervolino 2022, 10.1016/j.soildyn.2021.107068 (online 2021, volume 152 is 2022);
  - Stefanidou & Kappos 2023, 10.1016/j.soildyn.2022.107627.
- **Indexing.** SJR 2025 1.258 (https://www.scijournal.org/soil-dyn-earthq-eng, "2025 · vs
  1.324 in 2024", "SJR and H-Index data comes from SCImago"). Categories and SCIE from
  https://journalsearches.com/journal.php?title=soil+dynamics+and+earthquake+engineering:
  Civil and Structural Engineering Q1, Geotechnical Engineering and Engineering Geology Q1,
  Soil Science Q1.
- **Open questions:**
  - Research-data option; artwork resolution and widths are Elsevier defaults.
  - SJR value only from an aggregator citing SCImago; quartiles without a year.

## `energy_build` — Energy and Buildings (ISSN 0378-7788)

New guideline, checked 2026-12-16, from search-engine excerpts of
https://www.sciencedirect.com/journal/energy-and-buildings/publish/guide-for-authors
(HTTP 403 to automated fetches). Elsevier-wide policies as in "Policies shared by all
Elsevier journals".

- **Scope.** https://shop.elsevier.com/journals/energy-and-buildings/0378-7788: "Energy and
  Buildings is an international journal publishing articles with explicit links to energy
  use in buildings." Simulation studies need validation against experimental or
  well-recognised data.
- **Abstract: 250 words**, stand-alone, no references.
- **Keywords: 1 to 7**, English, no multi-word "and"/"of" keywords.
- **Highlights: required.** "You are required to provide article highlights at
  submission"; 3 to 5 bullets, max 85 characters each including spaces.
- **Graphical abstract: required.** "You are required to provide a graphical abstract at
  submission"; "the image is at least 1328 pixels wide, with the longest side horizontal,
  and is readable at a width of 13 cm"; TIFF, EPS, PDF or MS Office. → critical gate.
- **Article types and length.** Original papers "preferably no more than 20 double line
  spaced manuscript pages including tables and illustrations"; reviews and short
  communications about 10 pages (as the excerpt shows).
- **Data.** Research data "Option C": deposit and link the data, or state why it cannot be
  shared; data availability is stated at submission.
- **Reference style: Elsevier Numbered with Titles.**
  - Guide: no strict formatting at submission; "a number within square brackets"; order of
    first appearance; LTWA abbreviations.
  - CSL: `dependent/energy-and-buildings.csl` → `elsevier-with-titles`, numeric.
  - Crossref (100 articles since 2025-06-01): 214 initials-first, 13 Vancouver-like, 20
    Harvard-like. Example: 10.1016/j.enbuild.2026.117220 → "Y. Komatsu, Some theoretical
    studies on making a life table of buildings, J. Archit. Plann. Environ. Eng. (Trans.
    AIJ) 439 (1992) 91–99. https://doi.org/10.3130/aijax.439.0_91."
- **Examples** (rendered by `ref-from-doi -j energy_build`):
  - Ahn & Kim 2022, 10.1016/j.enbuild.2021.111717;
  - Cui, Lee, Koo & Hong 2024, 10.1016/j.enbuild.2024.113997;
  - Bouyakhsaine, Brakez & Draou 2024, 10.1016/j.enbuild.2024.114519.
  Differences from print: Crossref title capitalisation is kept ("Machine learning ...
  survey Data"). 10.1016/j.enbuild.2025.115308 was dropped because its author record
  renders as "L. (Leon) Wang".
- **Indexing.** SJR 2025 1.622, Q1 (SCImago ranking table excerpt; scijournal.org "1.622 ...
  1.631 in 2024"). Categories and SCIE from
  https://journalsearches.com/journal.php?title=energy+and+buildings: Building and
  Construction, Civil and Structural Engineering, Electrical and Electronic Engineering,
  Mechanical Engineering — all Q1.
- **Open questions:**
  - Minimum graphical-abstract height (only the 1328 px width was seen).
  - Page limits for reviews vs short communications (excerpt grouped them).
  - Artwork resolution and widths are Elsevier defaults; quartiles without a year.

## `build_environ` — Building and Environment (ISSN 0360-1323)

New guideline, checked 2026-12-16, from search-engine excerpts of
https://www.sciencedirect.com/journal/building-and-environment/publish/guide-for-authors
and https://www.elsevier.com/journals/building-and-environment/0360-1323/guide-for-authors
(HTTP 403 to automated fetches). Elsevier-wide policies as in "Policies shared by all
Elsevier journals".

- **Scope.** https://shop.elsevier.com/journals/building-and-environment/0360-1323: the
  journal "publishes original research papers, comprehensive review articles, editorials,
  and short communications" on building science, urban physics and human interaction with
  the built environment.
- **Abstract: 250 words.** "You are required to provide a concise and factual abstract
  that does not exceed 250 words."
- **Keywords: 1 to 7.** "You are required to provide 1 to 7 keywords for indexing
  purposes."
- **Highlights: required** at submission; 3 to 5 bullets, max 85 characters each.
- **Graphical abstract: optional, encouraged.**
- **Length.** Research papers "under 10,000 words including tables and figures, but
  excluding references" → `word_limit` 10000 (warning gate; the body count excludes tables
  and figures, so it is lenient). "Comprehensive review papers (maximum length should not
  exceed 12,000 words, not including references)"; "Ten Questions" reviews by invitation;
  Letters 350–1,000 words, at most 10 references; Comments and Opinion 800–2,500 words with
  an abstract of up to 100 words and no Conclusion.
- **Cover letter.** The excerpt says the letter should explain the paper's significance and
  that papers stating fewer than three major contributions risk rejection at technical
  screening (garbled excerpt; see open questions).
- **Reference style: Elsevier Numbered with Titles.**
  - Guide: "Indicate references by adding a number within square brackets in the text";
    order of appearance; LTWA; any consistent style at submission.
  - CSL: `dependent/building-and-environment.csl` → `elsevier-with-titles`, numeric.
  - Crossref (100 articles since 2025-06-01): 90 initials-first, 4 Vancouver-like, 3
    Harvard-like. Example: 10.1016/j.buildenv.2025.114086 → "Q. Yang, H. Peng, Q. Li, Study
    on urban heatwave characteristics ..., Urban Clim. 55 (2024) 101957. https://doi.org/...".
- **Examples** (rendered by `ref-from-doi -j build_environ`):
  - Haghirad, Heidari & Hosseini 2024, 10.1016/j.buildenv.2024.111799;
  - Liu & Gou 2024, 10.1016/j.buildenv.2024.111197;
  - Brik et al. 2021, 10.1016/j.buildenv.2021.108056.
  No differences from the deposited layout were found.
- **Indexing.** SJR 2025 1.906, Q1 (SCImago subject tables as served by a search engine,
  "Metrics based on Scopus® data as of March 2026"; scijournal.org 1.906 vs 1.858 in 2024).
  Categories and SCIE from https://journalsearches.com/journal.php?title=building+and+environment:
  Building and Construction, Civil and Structural Engineering, Environmental Engineering,
  Geography, Planning and Development — all Q1.
- **Open questions:**
  - Exact article-type names and the 10,000/12,000-word limits (excerpt partly garbled).
  - The "three major contributions" screening rule.
  - Research-data option; artwork rules are Elsevier defaults; quartiles without a year.

## `compos_part_b` — Composites Part B: Engineering (ISSN 1359-8368)

New guideline, checked 2026-12-16, from search-engine excerpts of
https://www.sciencedirect.com/journal/composites-part-b-engineering/publish/guide-for-authors
and https://www.elsevier.com/journals/composites-part-b-engineering/1359-8368/guide-for-authors
(HTTP 403 to automated fetches; the elsevier.com URL redirects to ScienceDirect).
Elsevier-wide policies as in "Policies shared by all Elsevier journals".

- **Scope.** https://shop.elsevier.com/journals/composites-part-b-engineering/1359-8368
  (fetched): the journal "publishes impactful research of high quality on composite
  materials, supported by fundamental mechanics and materials science and engineering
  approaches", "with a focus on Engineering embracing high performance applications";
  "A key consideration is that composite engineering pathways must be addressed".
  "Contributions that are overwhelmingly focused on stand-alone chemistry and/or materials
  science" are out of scope. Civil-engineering relevance is through FRP reinforcement,
  strengthening, confinement and fibre-reinforced cementitious composites.
- **Abstract: 250 words.** "You are required to provide a concise and factual abstract
  which does not exceed 250 words." Review proposals need a structured abstract of 250–300
  words (proposal stage only).
- **Keywords: 1 to 7.** "You are required to provide 1 to 7 keywords for indexing
  purposes", English, avoid multi-word keywords with "and"/"of". (A third-party page,
  casrai.org, says 4–6; the publisher's figure is used.)
- **Highlights: encouraged.** 3 to 5 bullets, "each a maximum of 85 characters, including
  spaces", in a separate file with "highlights" in the file name.
- **Graphical abstract.** Not seen in the excerpts; recorded as not required. (The sister
  journal Composites Science and Technology makes it mandatory; not transferred.)
- **AI in figures.** The guide's "Generative AI and figures, images and other artwork"
  section refers to Elsevier's GenAI policy: AI tools must not create or manipulate primary
  research images; generated images are disclosed in each caption. Elsevier's policy page
  (https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals,
  fetched, "Policy updated December 2026") allows AI support for explanatory images and
  data-derived visualizations, and says "General-purpose generative AI image tools should
  not be used to create graphical abstracts". Recorded as `figures_tables.ai_tools_note`;
  no `ai_artwork_note` ban (unlike `compos_struct`, whose guide text still bans AI artwork).
- **Article types.** Journal page: "Fundamental and applied research papers are welcomed as
  well as proposals for review articles"; a review proposal must be discussed and approved
  by an Editor-in-Chief before the full manuscript is submitted. No length limits seen.
- **Reference style: Elsevier Vancouver (numbered).**
  - CSL: `dependent/composites-part-b.csl` (not `composites-part-b-engineering.csl`) →
    `elsevier-vancouver`, numeric.
  - Crossref (100 articles since 2025-06-01; few unmatched strings deposited): 16
    Vancouver-like, 1 initials-first, 0 Harvard-like, 12 other. Example:
    10.1016/j.compositesb.2025.112409 → "Dung DV, Song ND, Palar PS, Zuhal LR. On The Choice
    of Activation Functions ...".
- **Examples** (rendered by `ref-from-doi -j compos_part_b`):
  - Lin & Teng 2020, 10.1016/j.compositesb.2020.108149;
  - Lee, Kim, Bakis & Boothby 2021, 10.1016/j.compositesb.2021.109180;
  - Teoh et al. 2026, 10.1016/j.compositesb.2026.114023.
  The renderer abbreviates the journal "Compos Part B Eng" (ISO 4 without periods).
- **Indexing.** SJR 2025 2.592, Q1 (SCImago ranking table excerpt "2.592 Q1", Scopus data as
  of March 2026; scijournal.org "2025 SJR 2.592", data from SCImago). Category quartiles from
  https://journalsearches.com/journal.php?title=composites%20part%20b:%20engineering (Scopus
  record): Ceramics and Composites, Industrial and Manufacturing Engineering, Mechanical
  Engineering, Mechanics of Materials — all Q1. SCIE from
  https://journalsearches.com/journal.php?title=composites%20part%20b-engineering (Web of
  Science record: Engineering, Multidisciplinary; Materials Science, Composites).
- **Open questions:**
  - Graphical abstract status.
  - The guide's own reference section; Vancouver rests on CSL + a small Crossref sample.
  - Short communications and length limits.
  - Research-data option; artwork resolution and widths are Elsevier defaults.
  - Category quartiles without a year.

## `mech_syst_signal_pr` — Mechanical Systems and Signal Processing (ISSN 0888-3270)

New guideline, checked 2026-12-16, from search-engine excerpts of
https://www.sciencedirect.com/journal/mechanical-systems-and-signal-processing/publish/guide-for-authors
and https://www.elsevier.com/journals/mechanical-systems-and-signal-processing/0888-3270/guide-for-authors
(HTTP 403 to automated fetches), and the 2017 Author Information Pack (PDF mirror,
https://dl.icdst.org/pdfs/files1/4007decba871fd7007837b337f3c2b17.pdf, "AUTHOR INFORMATION
PACK 22 Feb 2017", read in full; used only where the current excerpts are silent).
Elsevier-wide policies as in "Policies shared by all Elsevier journals".

- **Scope.** https://shop.elsevier.com/journals/mechanical-systems-and-signal-processing/0888-3270
  (fetched): "an interdisciplinary journal in Mechanical, Aerospace, and Civil Engineering",
  "reporting scientific advancements of the highest quality arising from novel concepts and
  techniques in signal and information processing and related topics in engineering
  dynamics and dynamical systems"; "MSSP papers are expected to make a demonstrable original
  contribution to engineering knowledge". 14 subject areas (A–N); "Prospective authors must
  select the single best fitting subject area during manuscript submission." The guide
  strongly encourages experimental verification and demonstration; the 2017 signal-processing
  guideline recommends showing a method's benefit on at least one other data set.
- **Abstract: 250 words.** Current guide: concise and factual, "does not exceed 250 words".
  (The 2017 pack gave no number.)
- **Keywords: 1 to 7.** Current guide: "1 to 7 keywords for indexing purposes", English, no
  multi-word "and"/"of" keywords. (2017 pack: maximum 6 — superseded.)
- **Highlights: required.** "You are required to provide article highlights at submission";
  3 to 5 bullets, max 85 characters each including spaces, separate editable file. (2017
  pack: "Highlights are mandatory for this journal.")
- **Graphical abstract: optional, encouraged.** Current excerpt: authors are encouraged to
  provide one; TIFF, EPS, PDF or MS Office. Size 531 x 1328 px (h x w), readable at 5 x 13 cm
  at 96 dpi from the 2017 pack.
- **AI in figures.** Not seen in the MSSP excerpts; Elsevier's policy page
  (https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals,
  "Policy updated December 2026") recorded as `ai_tools_note`; no ban.
- **Article types.** Not seen in the current guide. 2017 pack: "Original research papers,
  state-of-the-art reviews, short communications, letters for quick publication (maximum
  length two pages), letters to the editor, news items, 'work in progress' (maximum length
  two pages), calendar inserts". Third-party guides (manusights.com) mention invitation-only
  reviews and tutorials. Recorded: Research Paper, Review Article, Short Communication.
- **Reference style: Elsevier Numbered with Titles.**
  - 2017 pack: "Indicate references by number(s) in square brackets in line with the text";
    list numbered in order of appearance; example "[1] J. van der Geer, J.A.J. Hanraads, R.A.
    Lupton, The art of writing a scientific article, J. Sci. Commun. 163 (2010) 51–59." (no
    issue number).
  - CSL: `dependent/mechanical-systems-and-signal-processing.csl` → `elsevier-with-titles`,
    numeric (no issue, no italics).
  - Crossref (100 articles since 2025-06-01): 160 initials-first, 18 Vancouver-like, 12
    Harvard-like, 78 other; of initials-first strings with a volume, 15 without and 6 with an
    issue number. Example: 10.1016/j.ymssp.2025.112894 → "P. Vincent, H. Larochelle, Y.
    Bengio, P.-A. Manzagol, Extracting and composing robust features ...".
- **Examples** (rendered by `ref-from-doi -j mech_syst_signal_pr`):
  - Maes et al. 2022, 10.1016/j.ymssp.2021.108380 (online 2021, volume 165 is 2022);
  - Lan, Li & Lin 2024, 10.1016/j.ymssp.2023.110899;
  - Zhang et al. 2021, 10.1016/j.ymssp.2021.107879.
- **Indexing.** SJR 2025 2.342, Q1 (SCImago Mechanical Engineering table excerpt, rank 20,
  Scopus data as of March 2026; scijournal.org "2025 ... 2.342, vs 2.636 in 2024"). Categories
  and SCIE from https://journalsearches.com/journal.php?title=mechanical%20systems%20and%20signal%20processing:
  Aerospace Engineering, Civil and Structural Engineering, Computer Science Applications,
  Control and Systems Engineering, Mechanical Engineering, Signal Processing — all Q1.
- **Open questions:**
  - Current article-type list and length limits.
  - Graphical-abstract size (from the 2017 pack).
  - Research-data option; artwork resolution and widths are Elsevier defaults.
  - Category quartiles without a year.

## `adv_eng_inform` — Advanced Engineering Informatics (ISSN 1474-0346)

New guideline, checked 2026-12-16, from search-engine excerpts of
https://www.sciencedirect.com/journal/advanced-engineering-informatics/publish/guide-for-authors
(HTTP 403 to automated fetches). Elsevier-wide policies as in "Policies shared by all
Elsevier journals".

- **Scope.** https://shop.elsevier.com/journals/advanced-engineering-informatics/1474-0346
  (fetched): "The science of supporting knowledge-intensive activities" is "a new philosophy
  and body of knowledge called Engineering Informatics"; the journal "solicits research papers
  with particular emphases both on 'knowledge' and 'engineering applications'". "Papers
  missing explicit representation and use of knowledge, such as those describing soft
  computing techniques, do not normally qualify for publication in the Journal." This
  matters for PaperFactory ML papers: a pure model comparison is likely out of scope.
- **Abstract: 250 words.** "a concise and factual abstract that does not exceed 250 words".
- **Keywords: 1 to 7**, English, no multi-word "and"/"of" keywords, only firmly established
  abbreviations.
- **Highlights: encouraged.** 3 to 5 bullets, max 85 characters each including spaces,
  separate editable file with "highlights" in the file name.
- **Graphical abstract: optional, encouraged.** Min 531 x 1328 px (h x w), readable at
  5 x 13 cm at 96 dpi; TIFF, EPS, PDF or MS Office.
- **AI in figures.** The guide has a "Generative AI and figures, images and other artwork"
  section (seen in its table of contents, text not seen). Elsevier's policy page
  (https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals,
  "Policy updated December 2026") recorded as `ai_tools_note`; no ban.
- **Article types.** Journal page: original research papers, "high quality review articles
  that summarise, compare, and evaluate methodologies and representations", and "summaries
  and comparisons of full-scale applications". No length limits seen.
- **Reference style: Elsevier Numbered with Titles.**
  - CSL: `dependent/advanced-engineering-informatics.csl` → `elsevier-with-titles`, numeric.
  - Crossref (100 articles since 2025-06-01): 388 initials-first, 91 Harvard-like, 63
    Vancouver-like, 158 other; of initials-first strings with a volume, 10 without and 3 with
    an issue number. Example: 10.1016/j.aei.2025.103367 → "S. Johari, K.N. Jha, Impact of work
    motivation on construction labor productivity, J. Manag. Eng. 36 (5) (2020) 04020052 ...".
- **Examples** (rendered by `ref-from-doi -j adv_eng_inform`):
  - Yang, Ahn & Kim 2020, 10.1016/j.aei.2020.101104;
  - Meng & Zhu 2023, 10.1016/j.aei.2023.101907;
  - Lee et al. 2022, 10.1016/j.aei.2022.101710.
- **Indexing.** SJR 2025 2.021 (scijournal.org "2025 ... 2.021", "vs 1.993 in 2024", SJR data
  from SCImago; same value on journalsearches.com); the SCImago page itself was not seen.
  Categories and SCIE from https://journalsearches.com/journal.php?title=advanced%20engineering%20informatics:
  Artificial Intelligence Q1, Information Systems Q1 (no year; only computer-science
  categories listed there).
- **Open questions:**
  - Article-type section and length limits of the guide.
  - Text of the guide's generative-AI artwork section.
  - Reference style rests on CSL + Crossref counts; the guide's reference section was not seen.
  - Research-data option; artwork resolution and widths are Elsevier defaults.
  - SJR value only from aggregators; quartiles without a year.

## `tunn_undergr_space` — Tunnelling and Underground Space Technology (ISSN 0886-7798)

New guideline, checked 2026-12-16, from search-engine excerpts of
https://www.sciencedirect.com/journal/tunnelling-and-underground-space-technology/publish/guide-for-authors
and https://www.elsevier.com/journals/tunnelling-and-underground-space-technology/0886-7798/guide-for-authors
(HTTP 403 to automated fetches). Full title "Tunnelling and Underground Space Technology
incorporating Trenchless Technology Research". Elsevier-wide policies as in "Policies shared
by all Elsevier journals".

- **Scope.** https://shop.elsevier.com/journals/tunnelling-and-underground-space-technology/0886-7798
  (fetched): "publishes authoritative articles encompassing original research and case
  studies on the development of tunnelling technology, the use of underground space,
  underground construction, and trenchless technology"; geo-investigation, geomechanics
  analysis, design and modelling, construction and monitoring, maintenance and rehabilitation
  of tunnels and large underground and earth-sheltered structures; planning and operation of
  underground space; pipe jacking, microtunnelling and other trenchless technologies.
- **Abstract: 250 words.** "a concise and factual abstract which does not exceed 250 words".
- **Keywords: 1 to 6**, English, no multi-word "and"/"of" keywords, only firmly established
  abbreviations.
- **Highlights: required.** Required at submission; 3 to 5 bullets, max 85 characters each
  including spaces, separate editable file with "highlights" in the file name.
- **Graphical abstract: optional, encouraged.** TIFF, EPS, PDF or MS Office; pixel size not
  seen.
- **AI in figures.** Not seen in the excerpts; Elsevier's policy page
  (https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals,
  "Policy updated December 2026") recorded as `ai_tools_note`; no ban.
- **Article types.** Not listed in the excerpts; recorded from the description (original
  research, case studies) plus reviews. No length limits seen.
- **Reference style: Elsevier Harvard (author-date).**
  - Guide excerpts: any consistent style at submission, journal style applied at proof;
    in-text citations by author and year — two authors both names and the year, three or
    more the first author "et al." and the year. One excerpt of the elsevier.com page shows a
    numbered example ("[4] G.R. Mettam ..."), which appears to be generic template text.
  - CSL: `dependent/tunnelling-and-underground-space-technology-incorporating-trenchless-technology-research.csl`
    → `elsevier-harvard`, author-date. EndNote and Paperpile list it as author-year
    ("(Kurtz and Franz, 2003)").
  - Crossref (100 articles since 2025-06-01): 369 Harvard-like, 20 Vancouver-like, 7
    initials-first, 253 other. Example: 10.1016/j.tust.2025.106804 → "Wu, B.R., C.J. Lee, 2003.
    Ground movements and collapse mechanisms induced by tunneling in clayey soil ...".
- **Examples** (rendered by `ref-from-doi -j tunn_undergr_space`, listed alphabetically):
  - Chen, Shen, Zhou & Zeng 2024, 10.1016/j.tust.2024.105853;
  - Hua, Zhang & Huang 2025, 10.1016/j.tust.2024.106149 (online 2024, volume 155 is 2025);
  - Ye, Jin & Chen 2022, 10.1016/j.tust.2022.104452.
  The LTWA word table gave "Tunnelling Underground Space Technol."; the journal now has an
  explicit ISO 4 entry in `utils/journal_abbrev.py` ("Tunn. Undergr. Space Technol."), and
  the examples were rendered with it.
- **Indexing.** SJR 2025 2.041, Q1 (SCImago table excerpt "Tunnelling and Underground Space
  Technology | journal | 2.041 Q1"; scijournal.org "2025 | 2.041", "2024 | 2.269"). Categories
  and SCIE from https://journalsearches.com/journal.php?title=tunnelling%20and%20underground%20space%20technology:
  Building and Construction Q1, Geotechnical Engineering and Engineering Geology Q1.
- **Open questions:**
  - Article types and length limits.
  - Graphical-abstract size.
  - Research-data option; artwork resolution and widths are Elsevier defaults.
  - Category quartiles without a year.

## `reliab_eng_syst_saf` — Reliability Engineering & System Safety (ISSN 0951-8320)

New guideline, checked 2026-12-16. The ScienceDirect guide returns HTTP 403 to automated
fetches, so it was read through search-engine excerpts of
https://www.sciencedirect.com/journal/reliability-engineering-and-system-safety/publish/guide-for-authors
(and a Studocu copy of it). The Elsevier-wide policies (AI declaration, competing
interests, CRediT) are those in "Policies shared by all Elsevier journals".

- **Scope.** https://shop.elsevier.com/journals/reliability-engineering-and-system-safety/0951-8320:
  "an international journal devoted to the development and application of methods for the
  enhancement of the safety and reliability of complex technological systems, like nuclear
  power plants, chemical plants ..."; "normally publishes only articles that involve the
  analysis of substantive problems"; "does not normally publish articles that involve fuzzy
  sets and related non-probabilistic methods".
- **Abstract: 200 words.** "a concise and factual abstract that does not exceed 200
  words"; purpose, procedures, main findings, what is new; stand-alone, no references.
  The 2021 Author Information Pack said "about 100-200 words"; the 200 cap is kept.
- **Keywords: 1 to 7**, English, no multi-word "and"/"of" keywords. (The 2021 pack said at
  most 6; superseded.)
- **Highlights: required.** "You are required to provide article highlights at
  submission"; 3 to 5 bullets, max 85 characters each including spaces.
- **Graphical abstract: encouraged**, not required; separate file, permission for
  third-party material. Size rules not seen.
- **Generative AI in images.** AI-created images are disclosed in each caption and in the
  AI declaration; AI use in graphical abstracts "must align with Elsevier's GenAI Policies
  for Journals". No outright artwork ban, so no `ai_artwork_note` (the `ai_artwork` gate
  stays off); the rule is in `submission_notes.ai_declaration`.
- **Article types.** Original papers, review articles, case studies, short communications,
  conference reports, book reviews, letters to the Editors (journal page also names
  industrial case studies and safety recommendations). No length limit seen.
- **Reference style: Elsevier Vancouver (numbered).**
  - Guide: citations "as numbers in square brackets", in order of appearance.
  - CSL: `dependent/reliability-engineering-and-system-safety.csl` → `elsevier-vancouver`,
    numeric.
  - Crossref (100 articles since 2025-06-01; most references deposited structured): 54
    Vancouver-like strings, 17 initials-first, 11 APA-like, 5 Harvard-like. Example:
    10.1016/j.ress.2025.111404 → "Winterstein SR, Ude TC, Cornell CA, Bjerager P, Haver S.
    Environmental parameters for extreme response ...".
- **Examples** (rendered by `ref-from-doi -j reliab_eng_syst_saf`, Crossref metadata):
  - Roy & Chakraborty 2023, 10.1016/j.ress.2023.109126;
  - Subramanian & Mahadevan 2023, 10.1016/j.ress.2022.108899;
  - Qin & Kaewunruen 2024, 10.1016/j.ress.2024.110339.
  No differences from the Vancouver layout were found.
- **Indexing.** SJR 2025 2.838, Q1 (search excerpt of
  https://www.scimagojr.com/journalsearch.php?q=13853&tip=sid: "#2 of 281 in Safety, Risk,
  Reliability and Quality (Q1, 2025)"). Categories (Applied Mathematics, Industrial and
  Manufacturing Engineering, Safety, Risk, Reliability and Quality — all Q1) and "Collections
  SCIE" from https://journalindexes.com/reliability-engineering-and-system-safety-09518320/;
  journalsearches.com lists Web of Science without naming the collection.
- **Open questions:**
  - The 200-word cap rests on search excerpts and a Studocu copy of the guide.
  - Reference-list layout: the guide excerpt shows only numbering; Vancouver rests on CSL +
    Crossref.
  - Graphical-abstract size; length limits (a third-party 13,000-word figure was not
    adopted); research-data option; artwork resolution and widths are Elsevier defaults.

## `probab_eng_mech` — Probabilistic Engineering Mechanics (ISSN 0266-8920)

New guideline, checked 2026-12-16, from search-engine excerpts of
https://www.sciencedirect.com/journal/probabilistic-engineering-mechanics/publish/guide-for-authors
and https://www.elsevier.com/journals/probabilistic-engineering-mechanics/0266-8920/guide-for-authors
(HTTP 403 to automated fetches). Elsevier-wide policies as in "Policies shared by all
Elsevier journals".

- **Scope.** https://shop.elsevier.com/journals/probabilistic-engineering-mechanics/0266-8920:
  "a forum for scholarly work dealing primarily with probabilistic and statistical
  approaches" to solid/structural and fluid mechanics problems; "a healthy balance between
  general solution techniques and problem-specific results". Occasional tutorial-style papers.
- **Abstract: 250 words**; purpose, procedures, main findings; avoid references, or cite them
  in full. (Also on scraiber.com and SciSpace.)
- **Keywords: 1 to 7**, English, no multi-word "and"/"of" keywords.
- **Highlights: encouraged.** 3 to 5 bullets, max 85 characters each including spaces,
  separate "highlights" file.
- **Graphical abstract.** No section was visible in the excerpts. Recorded as not required.
- **Generative AI in images.** "Use of AI tools to create or manipulate primary research
  images is not permitted"; AI-made (explanatory) images are disclosed in each caption and
  in the AI declaration. Kept in `submission_notes.ai_declaration`, not as an
  `ai_artwork_note`, because PaperBanana diagrams are explanatory and data figures are drawn
  with `figure_utils`.
- **Article types.** Research papers, reviews, tutorial-style papers (journal page). No
  length limit seen.
- **Reference style: Elsevier Numbered with Titles.**
  - Guide: "a number in square brackets", numbered in order of first appearance.
  - CSL: `dependent/probabilistic-engineering-mechanics.csl` → `elsevier-with-titles`,
    numeric (no issue number, no italics).
  - Crossref (100 articles since 2025-06-01; almost all references deposited structured): 24
    initials-first strings, 9 APA-like, 1 Harvard-like, 0 Vancouver. Example:
    10.1016/j.probengmech.2025.103816 → "H. Zhou, S. Zhang, J. Peng, S. Zhang, J. Li, H. Xiong,
    W. Zhang, Informer: Beyond efficient transformer ...".
- **Examples** (rendered by `ref-from-doi -j probab_eng_mech`):
  - Ghosh & Chakraborty 2020, 10.1016/j.probengmech.2020.103081;
  - Zhu, Broccardo & Sudret 2023, 10.1016/j.probengmech.2023.103413;
  - Sberna, Deb, Di Trapani & Conte 2025, 10.1016/j.probengmech.2025.103818.
- **Indexing.** SJR 2025 0.892, Q1 in all seven categories (Aerospace Engineering, Civil and
  Structural Engineering, Condensed Matter Physics, Mechanical Engineering, Nuclear Energy and
  Engineering, Ocean Engineering, Statistical and Nonlinear Physics), from a search excerpt of
  https://www.scimagojr.com/journalsearch.php?q=21643&tip=sid; same values and "Web of Science
  (SCIE)" on https://journalsearches.com/journal.php?title=probabilistic+engineering+mechanics.
  Note: SJR 0.892 is low for a Q1 label but is Q1 in every listed category per SCImago.
- **Open questions:**
  - Whether a graphical abstract is accepted.
  - Full article-type list; length limits.
  - Research-data option; artwork resolution and widths are Elsevier defaults.

## `sustain_cities_soc` — Sustainable Cities and Society (ISSN 2210-6707)

New guideline, checked 2026-12-16, from search-engine excerpts of
https://www.sciencedirect.com/journal/sustainable-cities-and-society/publish/guide-for-authors
(HTTP 403 to automated fetches). Elsevier-wide policies as in "Policies shared by all
Elsevier journals". **This Elsevier journal uses APA, not an Elsevier reference style**:
`references.style` is "APA 7th edition (author-date)" (renderer `apa`, as for `ksce_jce`);
the word "Elsevier" must not appear in it, or the renderer would switch to
`elsevier_with_titles`.

- **Scope.** https://shop.elsevier.com/journals/sustainable-cities-and-society/2210-6707:
  "an international journal focusing on fundamental and applied research aimed at designing,
  understanding, and promoting environmentally sustainable and socially resilient cities";
  review articles considered.
- **Abstract: 250 words**, "concise and factual"; "Avoid references. If any are essential to
  include, ensure that you cite the author(s) and year(s)."
- **Keywords: 1 to 7**, English, no multi-word "and"/"of" keywords.
- **Highlights: encouraged** ("optional but encouraged"); 3 to 5 bullets, max 85 characters.
- **Graphical abstract.** Not seen in the excerpts. The sister journal SCS: Advances
  (ISSN 3051-052X) bans generative-AI graphical abstracts; that rule was not seen for SCS.
- **Generative AI in images.** "Use of AI tools to create or manipulate primary research
  images is not permitted"; AI tools may support explanatory images (flow charts, conceptual
  diagrams, schematics) with disclosure in each caption and in the AI declaration. Kept in
  `submission_notes.ai_declaration`; no `ai_artwork_note`.
- **Article types and length.** Short communications "less than 2,500 words", typically up to
  15 references. Other limits (10,000 / 12,000 words on third-party sites) not confirmed.
- **Reference style: APA (author-date).**
  - Guide: in-text citations "should follow the referencing style used by the American
    Psychological Association"; list "sorted alphabetically and then chronologically".
    SciSpace and a metadata site claim a numbered style; they contradict the guide.
  - CSL: `dependent/sustainable-cities-and-society.csl` → `apa`, author-date.
  - Crossref (100 articles since 2025-06-01): 63 APA-like strings, 27 Harvard-like, 12
    initials-first, 6 Vancouver-like; most of the 210 "other" strings are organisation-author
    entries in APA layout ("Arcadis (2024). ..."). Example: 10.1016/j.scs.2026.107755 →
    "Ashoori, M., & Weisz, J. (2019). In AI we trust? ...".
- **Examples** (rendered by `ref-from-doi -j sustain_cities_soc`, alphabetical):
  - Bansal & Quan 2026, 10.1016/j.scs.2026.107353;
  - Tian & Ooka 2025, 10.1016/j.scs.2024.106057;
  - Wan & Meyer 2025, 10.1016/j.scs.2025.106886.
  Differences from print: Crossref title capitalisation is kept ("...: evidence from Seoul";
  APA capitalises the word after a colon).
- **Indexing.** SJR 2025 2.982, Civil and Structural Engineering Q1 (#2 of 445, 2025), from a
  search excerpt of https://www.scimagojr.com/journalsearch.php?q=19700194105&tip=sid. Other
  categories (Geography, Planning and Development; Renewable Energy, Sustainability and the
  Environment; Transportation — all Q1) and "Web of Science (SCIE)" from
  https://journalsearches.com/journal.php?title=sustainable+cities+and+society (no year).
- **Open questions:**
  - Graphical-abstract status and AI-artwork rule for graphical abstracts.
  - Length limits for research and review papers.
  - Research-data option; artwork resolution and widths are Elsevier defaults.

## `j_fluids_struct` — Journal of Fluids and Structures (ISSN 0889-9746)

New guideline, checked 2026-12-16, from search-engine excerpts of
https://www.sciencedirect.com/journal/journal-of-fluids-and-structures/publish/guide-for-authors
(HTTP 403 to automated fetches). Elsevier-wide policies as in "Policies shared by all
Elsevier journals".

- **Scope.** https://shop.elsevier.com/journals/journal-of-fluids-and-structures/0889-9746:
  "publishes original papers on all aspects of the interaction between fluids and solids";
  single-physics studies only if they "directly contribute to the understanding" of FSI;
  "Authors must clearly identify the novelty of their work"; numerical studies need mesh and
  time-step convergence, experiments need uncertainty assessment.
- **Abstract: 250 words**; purpose, principal results, major conclusions.
- **Keywords: 1 to 7** ("You are required to provide 1 to 7 keywords for indexing
  purposes"), English, no multi-word "and"/"of" keywords.
- **Highlights: required.** 3 to 5 bullets, max 85 characters each including spaces.
- **Graphical abstract: encouraged**, separate file, TIFF, EPS, PDF or MS Office. Size not seen.
- **Generative AI in images.** AI-made images disclosed in each caption and in the AI
  declaration; graphical-abstract AI use "must align with Elsevier's GenAI Policies for
  Journals". No outright ban → no `ai_artwork_note`.
- **Length.** "The journal has no hard page limits except for JFS Instants (JFSi)"; papers near
  or above 25 pages need a justification; JFSi short papers at most 6 pages.
- **Reference style: Elsevier Harvard (author-date).**
  - Guide: three or more authors → first author "et al." and year; groups alphabetical then
    chronological or vice versa; list "arranged alphabetically and then chronologically".
    Any consistent style at submission.
  - CSL: `dependent/journal-of-fluids-and-structures.csl` → `elsevier-harvard`, author-date.
    (An old SciSpace page lists elsarticle-num; contradicted by guide, CSL and Crossref.)
  - Crossref (100 articles since 2025-06-01): 80 Harvard-like strings, 6 initials-first, 5
    Vancouver-like, 4 APA-like. Example: 10.1016/j.jfluidstructs.2026.104522 → "Guan, X.,
    Sun, P., Li, J., Sun, L., 2024. Numerical simulation of the water entry ...".
- **Examples** (rendered by `ref-from-doi -j j_fluids_struct`, alphabetical):
  - Gao, Deng, Yang & Chen 2021, 10.1016/j.jfluidstructs.2021.103348;
  - Wu & Laima 2021, 10.1016/j.jfluidstructs.2021.103282;
  - Zhang et al. 2022, 10.1016/j.jfluidstructs.2021.103444.
- **Indexing.** SJR 2025 0.890, Mechanical Engineering Q1 (#112 of 752, 2025), from a search
  excerpt of https://www.scimagojr.com/journalsearch.php?q=12490&tip=sid; same value and
  "Web of Science (SCIE)" on
  https://journalsearches.com/journal.php?title=journal+of+fluids+and+structures. Only one
  category was seen.
- **Open questions:**
  - Full article-type list (only regular papers and JFSi seen).
  - Other SJR categories; graphical-abstract size; research-data option; artwork resolution
    and widths are Elsevier defaults.

## `cacaie` — Computer-Aided Civil and Infrastructure Engineering (Elsevier from 2026; Wiley until 2025; ISSN 1093-9687 / 1467-8667)

Drafted 2026-12-16.

- **Publisher change.** Crossref lists Wiley `10.1111/mice.*` DOIs through Volume 40
  (December 2025) and Elsevier `10.1016/j.cacaie.*` DOIs from Volume 41 (January 2026),
  one volume per month (Volume 52 = December 2026, Volume 53 = January 2027), no issues,
  article numbers (`43 (2026) 100032`). The PDFs confirm "Computer-Aided Civil and
  Infrastructure Engineering 43 (2026) 100032 ... Publisher: Elsevier". The brief said
  "Wiley"; the profile follows the 2026 publisher. No announcement was read.
- **Guide** https://www.sciencedirect.com/journal/computer-aided-civil-and-infrastructure-engineering/publish/guide-for-authors
  returned 403 (as did the elsevier.com redirect). The following come from search-engine excerpts of that page:
  - The abstract is concise and factual and "does not exceed 250 words".
  - Use 1 to 7 English keywords. Avoid multi-word keywords joined by "and" or "of".
  - The paper must say what significant real-life civil/infrastructure engineering
    problem it addresses. It needs "at least one large or significant real-life
    application example".
  - Authors must declare any use of generative AI at submission. AI tools may not be
    listed as authors, and authors must check AI output, including its sources.
  - Generative AI may not be used to produce artwork such as graphical abstracts.
- **Published practice.** Two 2026 publisher PDFs were read:
  - 10.1016/j.cacaie.2026.100020, from the CityU Scholars repository (CC BY-NC).
  - 10.1016/j.cacaie.2026.100032, from the PoliTo IRIS repository.

  Both PDFs show:
  - numbered headings ("1. Introduction")
  - figure captions in the form "Fig. 1."
  - the declaration "Declaration of competing interest"
  - author-date citations, e.g. "(Tian et al., 2024)"
  - an alphabetical APA reference list

  Neither shows Highlights, a Data availability section or CRediT.
- **Crossref check.** Crossref deposits of 2026 articles are mostly structured. One article (10.1016/j.cacaie.2026.100297) includes an unstructured arXiv entry, "Xu, R., Yan, Y., 2026. ...", but the PDFs print "Xu, R., ... (2025)." in APA.
- **Before 2026-12-16: `apa`. Not an exact match.**
  - `python cli.py ref-from-doi 10.1016/j.cacaie.2026.100020 10.1016/j.cacaie.2026.100032 10.1111/mice.13111 -j cacaie`:
    - `Chen, Z., Wang, J., & Dai, J.-G. (2026). Attention-enhanced dual-stage deep learning for automated tunnel crack detection and quantification. Computer-Aided Civil and Infrastructure Engineering, 41, Article 100020. https://doi.org/10.1016/j.cacaie.2026.100020`
    - `Ye, Z., Li, Q., ... & Ninić, J. (2026). Maintenance-oriented ... images. Computer-Aided Civil and Infrastructure Engineering, 43, Article 100032. https://doi.org/10.1016/j.cacaie.2026.100032`
    - `Chu, H., & Chun, P.-J. (2024). Fine-grained crack segmentation ... network. Computer-Aided Civil and Infrastructure Engineering, 39(4), 575–594. https://doi.org/10.1111/mice.13111`
  - The page-range output matches the print character for character. The journal prints
    "Chu, H., & Chun, P. J. (2024). ... 39(4), 575–594."; the hyphen in "P.-J." comes from
    the Crossref data, not from the renderer.
- **Elsevier policies (2026-12-16).** As an Elsevier journal from 2026, cacaie follows the shared Elsevier policies above: the AI declaration is the section "Declaration of generative AI and AI-assisted technologies in the manuscript preparation process", placed immediately before the References (the draft listed "Declaration of Generative AI Use" before the Acknowledgements).
- **Renderer (2026-12-16): `apa` with a bare article number.** It reproduces every stored example exactly (`tests/test_reference_styles.py`); the gap below is what it closes.
  - The `apa` spec reads `bare_article_number` from the guideline: `formatting_rules` says "bare article number", so "202, 103860." is printed without "Article". Every other part was already exact.
  - The parser now reads "CMC-Computers, Materials & Continua" (added to the abbreviation table) and splits a chapter title that ends in "?" before "In Book".
  - The Borrmann (2018) chapter was dropped from the examples: its chapter title and book title both contain "?" and ":", so the other journals' layouts could not be parsed back into the same title.
- **Renderer gap.**
  - Article numbers: the journal prints the number bare, as in "Advances in Engineering Software, 202, 103860." (10.1016/j.cacaie.2026.100032, entry Alsharif 2025). The `apa` renderer prints "202, Article 103860." Other examples:
    - "Computer Methods and Programs in Biomedicine, 238. https://doi.org/10.1016/j.cmpb.2023.107614" (100020), where the article number is omitted altogether.
    - "Tunnelling and Underground Space Technology, 124. https://doi.org/..." (100020), likewise.
  - `apa_generic` prints the bare number but uses a hyphen, not an en dash, in page
    ranges ("8675-8690"), so it is no better.
  - A fix only needs an `apa` option that drops "Article ". Everything else matched: the
    name list with "&", "(Year).", the sentence-case title, the full journal name,
    "Volume(Issue), pages." and the final DOI with no period.
  - Parser note: in a round trip of the examples, the book chapter (Borrmann 2018, "In
    *Book* (pp. 1–24). Springer.") and the journal name "CMC-Computers, Materials &
    Continua" came out truncated. This is a limit of the parser, not of the renderer.
- **Open questions:** the full guide text, the data availability statement, CRediT,
  highlights, length limit, review type.
- **Indexing.**
  - SCIE (WoS categories: Computer Science, Interdisciplinary Applications; Construction & Building Technology; Engineering, Civil; Transportation Science & Technology). Source: a search excerpt of https://wos-journal.info/journalid/17279; the page itself returned a bot check.
  - SJR 2025: 2.155, Q1 in Civil and Structural Engineering (#9 of 445), Computational Theory and Mathematics, Computer Graphics and Computer-Aided Design, and Computer Science Applications. Source: a search summary of https://www.scimagojr.com/journalsearch.php?q=18144&tip=sid, since scimagojr.com is blocked.

## `struct_control_hm` — Structural Control and Health Monitoring (Wiley, ISSN 1545-2255 / 1545-2263)

Drafted 2026-12-16.

- **Guide.** https://onlinelibrary.wiley.com/page/journal/schm/homepage/author-guidelines returned 403, and so did the hindawi.com guidelines page. The following come from search excerpts.
  - The abstract is "self-contained, citation-free, and should not exceed 300 words".
  - The journal publishes original research and review articles.
  - Citations are numbers in square brackets ("[9, 10]"), numbered in order of first
    citation. Uncited references are removed.
  - "Authors may submit their references in any style. If accepted, these will be
    reformatted in Chicago style" (Hindawi/Wiley guideline wording).
  - The journal has been fully open access since 1 January 2023, under CC BY. The APC
    is USD 2,880 / GBP 2,110 / EUR 2,490 (source:
    https://onlinelibrary.wiley.com/page/journal/schm/homepage/open-access).
  - No keyword count was seen.
- **Published practice.** Two 2026 publisher PDFs were read:
  - 10.1155/stc/3858095, from Strathprints.
  - 10.1155/stc/1244542, from the Tsukuba repository.

  Both PDFs show:
  - the header "Volume 2026, Article ID ..."
  - 5 keywords separated by ";"
  - "1. Introduction"
  - captions in the forms "Figure 1:" and "Table 1:"
  - the closing sections Data Availability Statement, Conflicts of Interest ("The authors
    declare no conflicts of interest."), Funding and Acknowledgments, in that order
  - references in the form "[n]"
- **Crossref check.** Of 58 references in 10.1155/stc/6732571, 0 are unstructured. In
  10.1155/stc/1642963 there are 14 unstructured entries, but the tags were stripped
  without spaces ("SchonbergerJ. L.andFrahmJ.-M. ..."). The style was therefore
  confirmed from the PDFs.
- **CSL file.** `structural-control-and-health-monitoring.csl` (independent style,
  updated 2015) describes the old Wiley numbered layout: "Surname Initials. Title.
  *Journal* Year; **Vol**(Issue): pages". 2026 print no longer follows it.
- **Before 2026-12-16: `aci` (closest). Not an exact match.**
  - `python cli.py ref-from-doi 10.1155/stc/3858095 10.1155/stc/1244542 10.1002/stc.2810 -j struct_control_hm`:
    - `[1] Lotti, A.; Vattulainen, A. B.; Diaz Riofrio, S.; Suppi, C.; Tubaldi, E.; Zonta, D.; Milillo, P.; and Clemente, C., “Monitoring Bridge Vibrations via Spaceborne SAR Micro-Doppler,” Structural Control and Health Monitoring, V. 2026, No. 1, 2026, Article No. 3858095. doi: 10.1155/stc/3858095`
    - `[2] Asai, T., “Control Force Characteristics and Seismic Control Performance Produced by Deep Reinforcement Learning,” Structural Control and Health Monitoring, V. 2026, No. 1, 2026, Article No. 1244542. doi: 10.1155/stc/1244542`
    - `[3] Li, H.; Askari, M.; Li, J.; Li, Y.; and Yu, Y., “A novel structural seismic protection system with negative stiffness and controllable damping,” Structural Control and Health Monitoring, V. 28, No. 10, 2021. doi: 10.1002/stc.2810` (the article number e2810 is missing from the Crossref data).
  - For the third paper, the journal prints (10.1155/stc/1244542, ref. [26]):
    `[26] H. Li, M. Askari, J. Li, Y. Li, and Y. Yu, “A Novel Structural Seismic Protection System With Negative Stiffness and Controllable Damping,” Structural Control and Health Monitoring 28, no. 10 (2021): e2810, https://doi.org/10.1002/stc.2810.`
  - `wiley`, `weik`, `nlm` and `elsevier_vancouver` were also tried on 10.1177/1475921720972416 and are further off.
- **Renderer (2026-12-16): `wiley_chicago_numbered`.** It reproduces every stored example exactly (`tests/test_reference_styles.py`); the gap below is what it closes.
  - Seven or more authors print as the first three + ", et al." (the 7-author case is unobserved). The parser reads `Volume, no. Issue (Year): pages` and the book group `Title (Place: Publisher, Year)`.
  - Titles are printed as given, not converted to title case: a Crossref sentence-case title stays in sentence case (point 3). A suffix prints after the name ("B. F. Spencer Jr"), not before it (point 2), and editors of edited books are not printed.
  - The Kobori (1990) conference example was dropped: its place and date are part of the proceedings name, which the other layouts cannot carry back. Examples renumbered 1-4.
- **Renderer gap.** The house style is Wiley Chicago numbered. Example, verbatim from 10.1155/stc/3858095, ref. [4]:
  `[4] Y. Bao and H. Li, “Machine Learning Paradigm for Structural Health Monitoring,” Structural Health Monitoring 20, no. 4 (2021): 1353–1372, https://doi.org/10.1177/1475921720972416.`
  A new renderer needs:
  1. Label `[n] `.
  2. Every author with initials first ("Y. Bao"). Two authors are joined by " and ";
     three or more by ", " with ", and " before the last. Six authors appear in full
     (Valença 2024: "J. Valença, X. Qin, L. Chang, J. Dong, X. Shi, and J. R. Casas").
     Eight or more appear as the first three + ", et al." (Ozer 2022, 9 authors; Tonelli
     2023, 8). A suffix comes first: "Jr. B. F. Spencer".
  3. A comma after the names, then the title in **title case** (Crossref sentence case is
     converted: "Machine learning paradigm" → "Machine Learning Paradigm") inside curly
     quotes, with the comma inside: `“Title,”`.
  4. The full journal name, italic, with **no comma** after it.
  5. `Volume, no. Issue (Year): pages`, with an en dash in page ranges. With no issue:
     `Automation in Construction 173 (2025): 106101`. An article number replaces the
     pages (`e2810`, `4610`).
  6. `, https://doi.org/DOI.`: a comma before the DOI and a final period. Without a DOI
     the entry ends with a period after the pages.
  7. Book: `I. Goodfellow, Y. Bengio, and A. Courville, Deep Learning (MIT Press, 2016), https://www.deeplearningbook.org.` Edition: `Reinforcement Learning: An Introduction, 2nd ed. (The MIT Press, 2018).`
  8. Conference: `T. Kobori, “Title,” in International Workshop on Intelligent Structures (Taipei, Taiwan, July 1990).`

  Wiley now uses the same style for other journals. The `eesd` open question about
  "G. Tsampras “Title” …" Crossref strings fits this pattern, so one `wiley_chicago`
  renderer could serve both.
- **Open questions:**
  - The keyword count.
  - Whether a reference with exactly 7 authors is printed in full.
  - The journal-specific AI wording.
  - The review type.
  - The artwork dpi (300 is assumed from Wiley's general guidance).
- **Indexing.**
  - SCIE: from search excerpts of https://wos-journal.info/journalid/7117 and of Wiley's product-information page ("Science Citation Index Expanded").
  - SJR 2025: 1.147, Q1 in Civil and Structural Engineering (Q1 every year from 2007 to 2025). Source: a search summary of https://www.scimagojr.com/journalsearch.php?q=12246&tip=sid.

## `struct_health_monit` — Structural Health Monitoring (SAGE, ISSN 1475-9217 / 1741-3168)

Drafted 2026-12-16.

- **Guide.** Neither https://journals.sagepub.com/author-instructions/SHM nor the PDF copy
  (https://www.sagepub.com/docs/default-source/msg/submission-guidelines_-structural-health-monitoring_-sage-journals.pdf)
  could be fetched: both returned 403. Search excerpts of the guide give:
  - "The journal follows the Sage Vancouver reference style." Every in-text citation must
    match an entry in the list.
  - The abstract is unstructured and sits between the title and the main body, stating
    the purpose, major findings and conclusions.
  - Keywords are selected or entered at submission and are used to match reviewers.
  - Every co-author adds their own ORCID iD.
  - Preprints are accepted; the editorial office must be told about them.
  - Submission is through Sage Track, and a LaTeX template is available.

  No excerpt gave a numeric limit for the abstract, the keywords or the length.
  `abstract_word_limit: 300` is **provisional**: the printed abstracts measured 226 words
  (10.1177/14759217241235637) and 273 words (10.1177/14759217251316532).
- **Published practice.** PMC full-text XML was read for PMC13102299
  (10.1177/14759217251316532, 2026) and PMC12227173 (10.1177/14759217241235637, 2025).
  They show:
  - unnumbered headings
  - superscript citation numbers after punctuation (`costs.<sup>1</sup>`, `<sup>2–7</sup>`)
  - captions in the form "Figure 1."
  - footnotes headed "Declaration of conflicting interests", "Funding" and "ORCID iD"
    (in SAGE's standard wording)
  - a Supplemental Material section
- **Crossref check.** 10.1177/14759217261507287 has 57 references, 21 of them
  unstructured, e.g. "Ali L, Sallabi F, Khan W, et al. ... [C]//ISARC. ...". These are
  author-supplied strings, so the house style was taken from the PMC mixed-citations.
- **Before 2026-12-16: `wiley` (closest). Not an exact match.**
  - `python cli.py ref-from-doi 10.1177/14759217251316532 10.1177/14759217241235637 10.1177/14759217221075241 -j struct_health_monit`:
    - `1. Midwinter M, Al-Sabbag ZA, Bajaj R, Yeum CM. Learning monocular depth estimation for defect measurement from civil RGB-D dataset. Structural Health Monitoring 2026; 25(3):2055-2070. https://doi.org/10.1177/14759217251316532`
    - `2. Ge L, Singh P, Sadhu A. Advanced deep learning framework for underwater object detection with multibeam forward-looking sonar. Structural Health Monitoring 2025; 24(4):1991-2007. https://doi.org/10.1177/14759217241235637`
    - `3. Figueiredo E, Brownjohn J. Three decades of statistical pattern recognition paradigm for SHM of bridges. Structural Health Monitoring 2022; 21(6):3018-3054. https://doi.org/10.1177/14759217221075241`
  - For the third paper, the journal prints (PMC12227173, ref. 2):
    `Figueiredo E, Brownjohn J. Three decades of statistical pattern recognition paradigm for SHM of bridges. Struct Health Monit 2022; 21(6): 3018–3054.`
  - `nlm` adds the month and a period after the journal ("Struct Health Monit. 2022 Nov;21(6):3018-3054."). `elsevier_vancouver` drops the issue and abbreviates the pages ("2022;21:3018–54."). Both were tried and are further off.
- **Renderer (2026-12-16): `sage_vancouver`.** It reproduces every stored example exactly (`tests/test_reference_styles.py`); the gap below is what it closes.
  - Four or more authors print as the first three + "et al." (the 4-author case is unobserved). The journal prints no DOI; a known DOI follows the entry so that `verify-refs` can check it.
  - Titles are printed as given, not converted to sentence case (point 6). arXiv and web entries (points 10-11) use the generic book form.
  - The Spencer (2019) example was replaced by the verbatim Kaartinen (2022) entry of PMC12227173: the suffix "Spencer BF, Jr" (which `sage_vancouver` prints) does not survive the other journals' name layouts.
- **Renderer gap: SAGE Vancouver.** Verbatim examples, from 10.1177/14759217251316532 unless noted:
  - `2. Gao Y, Mosalam KM. Deep transfer learning for image-based structural damage recognition. Comput Aided Civ Infrastruct Eng 2018; 33(9): 748–768.`
  - `5. Yeum CM, Dyke SJ, Benes B, et al. Postevent reconnaissance image documentation using automated classification. J Perform Constr Facil 2019; 33(1): 04018103.`
  - `5. Kaartinen E, Dunphy K, Sadhu A. LiDAR-based structural health monitoring: applications in civil infrastructure systems. Sensors 2022; 22(12): 4610.` (PMC12227173)

  Differences from `wiley`:
  1. NLM journal abbreviation with no periods (`Struct Health Monit`, and `Comput Aided Civ
     Infrastruct Eng` with no hyphen). `wiley` prints the full Crossref name.
  2. A space after the colon: `21(6): 3018–3054`, not `21(6):3018-3054`.
  3. An en dash in page ranges.
  4. No DOI and a final period. None of the 2025-2026 journal entries read carries a DOI.
  5. Five or more authors become the first three + `et al.` (Yeum 2019 has 7 authors,
     Jiao 2023 has 5). Three are listed in full. The 4-author case was not observed.
  6. The title is in sentence case, converted from Crossref title case ("LiDAR-Based
     Structural Health Monitoring: Applications ..." → "LiDAR-based structural health
     monitoring: applications ...").
  7. Suffix: `Spencer BF, Jr, Hoskere V` (the renderer gave `Spencer Jr BF`).
  8. Conference: `In: Proceedings of ..., 2018, pp. 2041–2050. Salt Lake City, UT: IEEE Computer Society.`
  9. Book: `Forsyth D, Ponce J. Computer vision: a modern approach. 2nd ed. Boston: Pearson, 2012.` (the renderer gave `(2nd edn). Pearson: Boston, 2012.`)
  10. arXiv: `arXiv preprint arXiv:170202138, 2017.`
  11. Web: `OpenGLWiki. Depth buffer precision – opengl wiki [Internet]. [place unknown: Khronos]; 2012 July 23 [cited 2023 Feb 9]. https://...`
- **Open questions:** the abstract limit, keyword count, data availability statement and
  review type, and the 4-author et al. rule.
- **Indexing.**
  - SCIE (WoS title "Structural Health Monitoring-An International Journal"; categories Engineering, Multidisciplinary and Instruments & Instrumentation). Source: a search excerpt of https://wos-journal.info/journalid/9312.
  - SJR 2025: 1.364, Q1 in Biophysics and Mechanical Engineering. Source: a search summary of https://www.scimagojr.com/journalsearch.php?q=4700152204&tip=sid.
  - Civil and Structural Engineering was not shown in that summary, so it is not listed. Re-check both the value and the categories on the SCImago page.

## `earthq_spectra` — Earthquake Spectra (Wiley for EERI from 2026; SAGE until 2025; ISSN 8755-2930 / 1944-8201)

Drafted 2026-12-16.

- **Publisher change.**
  - The EERI notice "Earthquake Spectra now hosted at Wiley"
    (https://eeri.org/about-eeri/news/29127-spectra-transition-to-wiley, dated 2026-02-10)
    gives these links:
    - journal site: https://onlinelibrary.wiley.com/journal/19448201
    - author guidelines: https://onlinelibrary.wiley.com/page/journal/19448201/homepage/author-guidelines
    - submission site: https://submission.wiley.com/submission/dashboard?siteName=ESP4
  - Crossref lists SAGE `10.1177/87552930*` DOIs through Volume 41 (December 2025) and
    Wiley `10.1002/esp4.*` DOIs from Volume 42 (February 2026). Volume 43 started in
    November 2026.
  - The brief said "SAGE/EERI"; the profile follows the 2026 publisher.
- **Guide.** Wiley returned 403, so these points come from search excerpts:
  - The abstract has a limit of 300 words and there are up to 5 keywords.
  - The word count runs from the first word of the introduction to the last word of the
    conclusion. It includes figure captions and equations and excludes the title page,
    abstract, figures, tables, references and supplementary material.
  - A Data Availability Statement is required. Data needed for peer review should be in a
    public repository at review time, datasets need a DOI and must be cited, and
    "available on request" must explain the barrier.
  - Older EERI/ScholarOne format guides said 150 or 300 words.
  - A third-party template mentions overage fees above 40 Publication Units. This is not
    confirmed.
- **Published practice.** Two 2026 publisher PDFs from the PoliMi repository were read:
  - 10.1002/esp4.70077 (RESEARCH PAPER, abstract 183 words)
  - 10.1002/esp4.70066

  They show:
  - keywords separated by " | "
  - headings in the form "1 | Introduction"
  - captions in the forms "FIGURE 1 |" and "TABLE 1 |"

  The bar forms are typeset by Wiley. The guideline stores the submission forms "Figure 1."
  and "Table 1." and numbered headings "1." (2026-12-16), since the exporters do not write
  the bar.
  - the closing sections Author Contributions, Acknowledgments, Funding, Conflicts of
    Interest ("The authors declare no conflicts of interest.") and Data Availability
    Statement
  - an alphabetical author-date list, cited as "(Graves et al. 2011; Paolucci et al. 2018a)"
- **Crossref check.** 10.1002/esp4.70160 has 17 unstructured entries out of 51,
  10.1002/esp4.70158 has 11 of 54, and 10.1002/esp4.70139 has 6 of 60. All follow the
  same author-date pattern ("Boore D. M. W. B.Joyner andT. E.Fumal.1993. “Title.” ..."),
  but the stripped tags lose the spaces and commas.
- **CSL file.** `earthquake-spectra.csl` (independent style, updated 2017) describes the
  pre-2026 SAGE/EERI style.
- **Before 2026-12-16: `asce` (closest). Not an exact match.**
  - `python cli.py ref-from-doi 10.1002/esp4.70077 10.1002/esp4.70066 10.1177/87552930241259397 -j earthq_spectra`:
    - `Paolucci, R., C. Smerzini, M. Vanini, I. Mazzieri, V. M. Hernández-Aguirre, and L. Vadacca. 2026. "Near-Source Ground Motion From Normal Faults: Insights From the Physics-Based Numerical Simulations of the 1980 Irpinia Earthquake, Southern Italy." Earthq. Spectra, 42 (2), e70077. https://doi.org/10.1002/esp4.70077.`
    - `Smerzini, C., and V. Manfredi. 2026. "Validation of Physics-Based Simulated Accelerograms for Seismic Fragility Analyses of Italian RC Existing Building Types." Earthq. Spectra, 42 (2), e70066. https://doi.org/10.1002/esp4.70066.`
    - `Baker, J. W., H. Crowley, D. Wald, ... E. Seyhan, et al. 2024. "Sharing data and code facilitates reproducible and impactful research." Earthq. Spectra, 40 (3), 2210-2218. https://doi.org/10.1177/87552930241259397.` (20 names before et al.)
  - `apa`, `elsevier_harvard` and `kosham` were also tried and are further off.
- **Renderer (2026-12-16): `chicago_author_date`.** It reproduces every stored example exactly (`tests/test_reference_styles.py`); the gap below is what it closes.
  - Six or more authors print as the first three + ", et al."; up to five print in full. DOIs keep the case they are given (point 5).
  - Titles are printed as given, not converted to title case (point 7).
  - `doi_required` is false: the Evangelista (2017) entry is printed without a DOI.
- **Renderer gap: Wiley Chicago author-date.** Verbatim from 10.1002/esp4.70077:
  `Graves, R., and A. Pitarka. 2016. “Kinematic Ground-Motion Simulations on Rough Faults Including Effects of 3D Stochastic Velocity Perturbations.” Bulletin of the Seismological Society of America 106, no. 5: 2136–2153. https://doi.org/10.1785/0120160088.`
  For the same DOI, `asce` gives:
  `Graves, R., and A. Pitarka. 2016. "Kinematic ... Perturbations." Bull. Seismol. Soc. Am., 106 (5), 2136-2153. https://doi.org/10.1785/0120160088.`

  The differences:
  1. Curly quotes `“…”` instead of straight `"…"`.
  2. The full journal name instead of the ISO abbreviation, with **no comma** after it.
  3. `106, no. 5: 2136–2153` instead of `106 (5), 2136-2153`. With no issue:
     `Bulletin of Earthquake Engineering 15: 2645–2671`. An article number replaces the
     pages.
  4. An en dash in page ranges.
  5. The DOI keeps the publisher's case (`10.1061/(ASCE)ST.1943-541X.0000215`). `asce`
     printed the lower-case Crossref form `(asce)st.1943-541x`.
  6. Author lists: up to 5 in full (Akinci 2024 has 5). Longer lists are shown as the
     first three + `, et al.` (Evangelista 2017, Graves 2011, Gomez-Capera 2020). `asce`
     lists 20.
  7. Titles in title case (Wiley converts them; Baker 2024's Crossref title "Sharing data
     and code ..." would print as "Sharing Data and Code ...").

  The name layout ("Surname, I. I., I. I. Surname, and I. I. Surname. Year.") already
  matches `asce`. The book form `ASCE/SEI. 2022. Minimum Design Loads for Buildings and
  Other Structures. American Society of Civil Engineers – Structural Engineering
  Institute.` round-trips exactly.
- **Open questions:** length and page charges per article type, the AI wording, the
  review type, and the et al. threshold (one report entry shows four names + et al.).
- **Indexing.**
  - SCIE (Engineering, Civil and Engineering, Geological). Source: a search excerpt of https://wos-journal.info/journalid/13967.
  - SJR 2025: 1.254, Q1 in Geophysics (#20 of 181) and Geotechnical Engineering and Engineering Geology. Source: a search summary of https://www.scimagojr.com/journalsearch.php?q=27891&tip=sid.

## `bull_earthq_eng` — Bulletin of Earthquake Engineering (SCIE; European Association for Earthquake Engineering, Springer Nature; pISSN 1570-761X / eISSN 1573-1456)

Added 2026-12-16. English-language official publication of the European Association for
Earthquake Engineering; DOIs 10.1007/s10518-*, cite line "Bull Earthquake Eng 24, 6135–6159
(2026)"; hybrid.

- **Official pages, read 2026-12-16** (Springer Nature Link pages through a summarising
  fetcher, so quotes are short): submission guidelines
  https://link.springer.com/journal/10518/submission-guidelines, aims and scope
  https://link.springer.com/journal/10518/aims-and-scope; CSL
  dependent/bulletin-of-earthquake-engineering.csl → parent `springer-basic-author-date`.
  - Quotes: "Please provide an abstract of 150 to 250 words"; "Please provide 4 to 6
    keywords"; "line spacing at 1.5 line, with margins of 15 mm all round" (font 11 or 12,
    single column, line numbers, Word) — the text-formatting section also says "10-point
    Times Roman"; "Please use the decimal system of headings with no more than three
    levels"; citations "(Abbott 1991; Barakat et al. 1995a, b ...)"; "Reference list entries
    should be alphabetized by the last names of the first author of each work"; "Always use
    the standard abbreviation of a journal's name according to the ISSN List of Title Word
    Abbreviations"; "If available, please always include DOIs as full DOI links"; "All
    original research must include a data availability statement"; competing interests
    "Authors are required to disclose financial or non-financial interests"; "Large Language
    Models (LLMs), such as ChatGPT, do not currently satisfy our authorship criteria" (LLM use
    documented in the Methods section; AI-assisted copy editing need not be declared);
    authors must check "Springer's policy on generative AI images"; "Figure captions begin
    with the term Fig. in bold type"; line art 1200 dpi, combination 600 dpi, halftones 300
    dpi; widths 84 and 174 mm. Aims: "Seismic hazard studies and methods for mitigation of
    earthquake risks", "Performance based seismic evaluation and design"; "original and review
    papers, or as short technical notes". No length limit is stated. Four suggested referees
    are requested.
- **Published practice** (10.1007/s10518-026-02504-x, -025-02352-1, -026-02426-8; reference
  texts from Crossref deposits): unnumbered alphabetical Springer Basic lists; abstract one
  paragraph of about 250 words; 5 keywords; captions "Fig. 1"; end matter Data availability,
  Acknowledgements, Funding, Ethics declarations > Competing interests.
- **References.** Springer Basic author-date. Stored examples are verbatim from the Crossref
  deposits of 10.1007/s10518-025-02352-1 (Chang 2025) and 10.1007/s10518-026-02504-x
  (Diamantopoulos 2019, Clough 2003 book).
- **Renderer (2026-12-16): `springer_basic`.** It reproduces every stored example exactly (`tests/test_reference_styles.py`); the gap below is what it closes.
  - Authors are not cut: the printed entries list six names in full, and an "et al" already in the source is kept (`Luo Y et al`). Books end without a period (`Title, 3rd edn. Publisher, Place`); the parser reads the edition and the publisher/place pair.
- **Renderer gap.** No existing renderer matches; the profile uses `elsevier_harvard`
  (author-date, abbreviated journal names) as the closest. `ref-from-doi -j bull_earthq_eng`
  on 10.1007/s10518-025-02101-4, 10.1007/s10518-023-01712-z and 10.1007/s10518-023-01680-4:
  - printed (10.1007/s10518-025-02352-1): `Chang Z, Wu H, Li W, Yan Z, Peng L, Zhu G (2025)
    Analysis of near-fault ground motions in the February 2023 Kahramanmaras, Türkiye,
    earthquake sequence. Bull Earthq Eng 23:1349–1369. https://doi.org/10.1007/s10518-025-02101-4`
  - rendered: `Chang, Z., Wu, H., Li, W., Yan, Z., Peng, L., Zhu, G., 2025. Analysis ... sequence.
    Bull. Earthq. Eng. 23, 1349–1369. https://doi.org/10.1007/s10518-025-02101-4.`
  - printed (10.1007/s10518-026-02504-x): `Achmet Z, Diamantopoulos S, Fragiadakis M (2024) Rapid
    seismic response prediction of rocking blocks using machine learning. Bull Earthquake Eng
    22(7):3471–3489. https://doi.org/10.1007/s10518-023-01680-4`; rendered `Achmet, Z.,
    Diamantopoulos, S., Fragiadakis, M., 2024. ... Bull. Earthq. Eng. 22, 3471–3489. https://...4.`
  - Differences a `springer_basic` renderer must handle: (1) names `Surname AB` — no comma
    between surname and initials, initials without points or spaces, hyphenated initials kept
    (`Wang Z-Q`); (2) authors separated by ", " with no "and"; (3) year `(2025)` directly after
    the authors with no following punctuation, instead of `, 2025.`; (4) ISO 4 abbreviations
    without points (`Bull Earthq Eng`, `Earthq Eng Struct Dyn`) — `journal_form="iso_nodots"`;
    (5) `Volume(Issue):pages` with no space after the colon (issue printed when known:
    `48(7):689–708`), article numbers `Volume:Article`; (6) DOI link with no final period;
    (7) CSL `et-al-min="5" et-al-use-first="3"` with `et al` (no point) — e.g. `Wang Z-Q, Sun
    J-K, Ito E et al (2023)` — although many printed entries list all six authors; (8) books
    `Title, 3rd edn. Publisher, Place`. In-text citations `(Abbott 1991)` have no comma before
    the year, unlike `elsevier_harvard`'s `(Abbott, 1991)`.
- **Gates.** Abstract 150-250 words, keywords 4-6, data availability and competing interests
  required, AI artwork forbidden (Springer Nature), LLM use documented. Body minimum 6,000 words
  (PaperFactory default); no word limit.
- **Indexing.** SCIE (journalsearches.com). SJR 2025 1.010, Q1 in Building and Construction,
  Civil and Structural Engineering, Geophysics, Geotechnical Engineering and Engineering
  Geology (Wageningen University library page "Scopus Journal Metrics, 2025"; same in a search
  excerpt of the SCImago page; scimagojr.com not fetched).
- **Open questions:** 1.5 vs "10-point" formatting statements; position of Statements and
  Declarations (after vs before references); printed et al practice; the AI-image policy is
  referenced but not spelled out on the journal page (Springer Nature's ban recorded).

## `mater_struct` — Materials and Structures (SCIE; RILEM, Springer Nature; pISSN 1359-5997 / eISSN 1871-6873)

Added 2026-12-16. RILEM's flagship journal (Materials and Structures/Matériaux et
Constructions); DOIs 10.1617/s11527-*, article numbers ("Mater Struct 58, 251 (2025)"); hybrid.

- **Official pages, read 2026-12-16** (summarising fetcher, short quotes): submission
  guidelines https://link.springer.com/journal/11527/submission-guidelines, aims and scope
  https://link.springer.com/journal/11527/aims-and-scope; CSL
  dependent/materials-and-structures.csl → parent `springer-basic-brackets`.
  - Quotes: "Please provide a structured abstract of 150 to 250 words which should be divided
    into the following sections:" Purpose, Methods, Results, Conclusion; "Please provide 4 to
    6 keywords"; "Papers should not exceed 10.000 words and a maximum of 20 tables and
    figures"; "Reference citations in the text should be identified by numbers in square
    brackets" ("[1-3, 7]"); list "numbered consecutively"; journal names per ISSN LTWA, full
    title if unsure; DOIs as full links; example `Gamelin FX, Baquet G, Berthoin S, Thevenet D,
    Nourry C, Nottin S, Bosquet L (2009) Effect of high intensity intermittent training on
    heart rate variability in prepubescent children. Eur J Appl Physiol 105:731-738.
    https://doi.org/10.1007/s00421-008-0955-8` (guide uses a hyphen; print uses an en dash);
    funding and competing interests "placed in a 'Declarations' section before the reference
    list"; "All original research must include a data availability statement"; submissions
    missing declarations "will be returned as incomplete"; LLMs "do not currently satisfy our
    authorship criteria" (document use in Methods); Springer generative-AI image policy;
    "Fig." captions in bold, no final punctuation; 1200/600/300 dpi; 84/174 mm; LaTeX
    template with "[iicol]" or Word. Aims: "new and unpublished research on the performance of
    construction materials", "comprehensive reports prepared by the technical committees of
    RILEM". Line spacing, font, margins and line numbers are not stated.
- **Published practice** (10.1617/s11527-025-02773-z, -025-02898-1, -025-02849-w,
  -026-03175-5; reference texts from Crossref deposits; HTML of -025-02773-z read): numbered
  lists "1." to "37." in citation order; unstructured abstract of about 200 words; 5 keywords;
  captions "Fig. 1"; Data availability before the references, then Acknowledgements, Funding,
  Ethics declarations (Conflict of interest).
- **References.** Springer Basic numbered. Stored examples are verbatim Crossref deposits
  (Vincenzini 2021 and Gomez-Heras 2009 from 10.1617/s11527-025-02849-w / -025-02898-1, Ruan
  2025 from -026-03175-5) with the list number the HTML prints prefixed ("1. ").
- **Renderer (2026-12-16): `springer_basic_numbered` (the numbered variant of `springer_basic`, label "1. ").** It reproduces every stored example exactly (`tests/test_reference_styles.py`); the gap below is what it closes.
- **Renderer gap.** No existing renderer matches; the profile uses `elsevier_vancouver`
  (numbered, `Surname AB`, abbreviations without points; label "1. " from the examples).
  `ref-from-doi -j mater_struct` on 10.1617/s11527-021-01703-z, 10.1617/s11527-025-02852-1,
  10.1080/13556207.2009.10785047:
  - printed: `Vincenzini A, Augarde CE, Gioffrè M (2021) Experimental characterization of
    natural fibre–soil interaction: lessons for earthen construction. Mater Struct 54:110.
    https://doi.org/10.1617/s11527-021-01703-z` (10.1617/s11527-025-02849-w)
  - rendered: `1. Vincenzini A, Augarde CE, Gioffrè M. Experimental characterization ...
    construction. Mater Struct 2021;54:110. https://doi.org/10.1617/s11527-021-01703-z.`
  - printed `Ruan L, Zheng X, Luo Y et al (2025) Multi-crack propagation in asphalt mixtures
    using pixel-based finite element method. Mater Struct 58:339. https://doi.org/...-1`
    (10.1617/s11527-026-03175-5); rendered `2. Ruan L, Zheng X, Luo Y, Ge H-B, Shen Y.
    Multi-crack ... Mater Struct 2025;58:339. https://doi.org/...-1.`
  - printed `Gomez-Heras M, McCabe S, Smith BJ, Fort R (2009) Impacts of fire on stone-built
    heritage: an overview. J Archit Conserv 15:47–58. https://doi.org/10.1080/13556207.2009.10785047`
    (10.1617/s11527-025-02898-1); rendered from Crossref `... J Archit Conservation
    2009;15:47–58. https://doi.org/....` (the abbreviation table maps the Crossref title to
    "J Archit Conservation", and Crossref's title case is kept).
  - Differences a Springer Basic numbered renderer must handle: (1) year `(2021)` after the
    authors instead of `. ... 2021;` after the journal; (2) `Volume(Issue):pages` — `54:110`,
    `57(3):...` — rather than `2021;54:110`; (3) full last page (`47–58`, Vancouver shortens
    `1359–77`); (4) no final period after the DOI; (5) et al: CSL `et-al-min="5"
    et-al-use-first="3"` with ` et al` (no comma, no point) vs Vancouver's 6 + `, et al.`;
    (6) list number printed "1." (HTML) — in text `[1]`. The same Springer Basic name/journal
    block as `bull_earthq_eng`, so one renderer with an author-date and a numbered variant
    covers both.
- **Gates.** Abstract 150-250 words, keywords 4-6, 10,000-word limit (warning), data
  availability and competing interests required, AI artwork forbidden, LLM use documented.
- **Indexing.** SCIE (journalsearches.com). SJR 2025 1.277 (search excerpt of the SCImago page;
  scijournal.org "SJR score (2025): 1.277"), Q1 in Building and Construction and Mechanics of
  Materials (SCImago excerpt). Resurchify excerpt adds Civil and Structural Engineering and
  Materials Science (miscellaneous), both Q1 (not stored).
- **Open questions:** structured abstract asked but not printed; formatting (spacing, font,
  margins) not stated; whether the 10,000 words include references; some printed entries carry
  author-supplied errors (`Mater Struct 57(3):15` for article 48, 10.1617/s11527-024-02329-7).

## `build_simul` — Building Simulation (SCIE; Tsinghua University Press with Springer Nature; pISSN 1996-3599 / eISSN 1996-8744)

Added 2026-12-16. English-language journal of Tsinghua University Press, co-published with
Springer Nature; DOIs 10.1007/s12273-*; double-anonymous review.

- **Official pages, read 2026-12-16:** the Springer page
  https://link.springer.com/journal/12273/submission-guidelines only links to the
  "Instructions for Authors" PDF (dated 15-10-25)
  https://media.springer.com/full/springer-instructions-for-authors-assets/pdf/12273_Instructions_for_Authors_Building_Simulation__15-10-25.pdf
  (downloaded and read in full) and the 2025 Word template (Blinded Manuscript and Title Page
  files). No CSL style exists (dependent/building-simulation.csl: 404).
  - Quotes: abstract "one paragraph ... in 100–250 words ... motivation, problem statement,
    approach, results, and conclusions"; "Please provide 4 to 6 keywords"; "no strict limit
    ... less than 40 manuscript pages (12-point font, typed in double space) ... total number
    of tables should be less than 5 and the total number of figures should be less than 15";
    "Building Simulation follows double blind reviewing process"; title page "Author
    contributions statement", "Compliance with ethical standards: Declaration of competing
    interest and Ethical approval", acknowledgements on the title page; "Do not add line
    numbers"; "A list of symbols should follow the abstract if such a list is needed"; "decimal
    system of headings with no more than three levels"; figures "PDF, PNG, or JPEG with minimum
    resolution of 600dpi", colour free of charge; "Cite references in the text by name and year
    in parentheses" ("(Thompson 1990)", "(Becker and Seligman 1996)", "(Thompson 1990a, b)");
    "alphabetized by the last names of the first author"; example `Harris M, Karper E, Stacks
    G, et al. (2001). Writing labs and the Hollywood connection. Journal of Film Writing, 44:
    213–245.`; GenAI "should not be listed or cited as an author", "cannot be used to create,
    alter, or manipulate original research data and images", "can be used to help authors in
    formatting, language editing, and correcting. Authors should disclose the use of GenAI at
    submission" with a "Declaration of generative AI and AI-assisted technologies in the
    writing process"; AI images: "Building Simulation unable to permit its use for
    publication"; data deposit encouraged.
- **Published practice** (10.1007/s12273-025-1316-9, -026-1492-2, -025-1273-3, -026-1404-5;
  reference texts from Crossref deposits): alphabetical lists exactly in the guide's form, no
  DOIs, three authors then ", et al.", Chinese-language items with issue and "(in Chinese)".
- **References.** Stored examples verbatim from the Crossref deposits of 10.1007/s12273-026-1492-2
  (Amaripadath 2024, Li 2024) and -025-1273-3 (Crawley 2001), plus the guide's proceedings
  example (Mahdavi 2007).
- **Renderer (2026-12-16): `build_simul`.** It reproduces every stored example exactly (`tests/test_reference_styles.py`); the gap below is what it closes.
  - The journal prints no DOI; a known DOI follows the entry so that `verify-refs` can check it. The issue and "(in Chinese)" of Chinese-language journals are not printed.
  - The parser no longer leaves the comma in "Building Simulation, 17: 893–906."
- **Renderer gap.** No existing renderer matches; the profile uses the generic `author_date`.
  `ref-from-doi -j build_simul` on 10.1007/s12273-024-1116-7, 10.1007/s12273-024-1133-6,
  10.1007/s12273-022-0909-9:
  - printed (10.1007/s12273-026-1492-2): `Amaripadath D, Santamouris M, Attia S (2024). Climate
    change induced heat stress impact on workplace productivity in a net zero-carbon timber
    building towards the end of the century. Building Simulation, 17: 893–906.`
  - rendered: `Amaripadath, D., Santamouris, M., Attia, S. (2024). Climate change ... century.
    Building Simulation, 17(6), 893-906. https://doi.org/10.1007/s12273-024-1116-7`
  - printed `Yan D, Zhou X, An J, et al. (2022). DeST 3.0: A new-generation building performance
    simulation platform. Building Simulation, 15: 1849–1868.` (10.1007/s12273-026-1404-5);
    rendered `Yan, D., Zhou, X., An, J., Kang, X., ... Tian, Z., et al. (2022). DeST 3.0: ...
    Building Simulation, 15(11), 1849-1868. https://doi.org/10.1007/s12273-022-0909-9`
  - Differences a `build_simul` renderer must handle: (1) names `Surname AB` without commas or
    points; (2) more than three authors → first three + `, et al.` (generic renderer lists 20);
    (3) `(Year).` then title then full journal name, then `Volume: pages` — colon and space, no
    issue (issue only for Chinese journals: `34(11): 88–97. (in Chinese)`); (4) en dash in
    page ranges; (5) no DOI in print; (6) final period; (7) proceedings `In: Proceedings ...,
    Place, pp.1175–1181.` (no space after "pp."), theses `PhD Thesis, University, Country.`.
    Parser gap: re-parsing the stored examples yields `Building Simulation,, 17, 893-906.`
    (the "Vol: pages" layout leaves the comma in the journal name).
- **Gates.** Abstract 100-250 words, keywords 4-6, competing interests and ethical approval
  required (title page), GenAI declaration, AI images forbidden. Body minimum 6,000 words
  (PaperFactory default); no hard length limit.
- **Indexing.** SCIE (journalsearches.com). SJR 2025 1.361 (scijournal.org; search excerpt of
  the SCImago page), Q1 in Building and Construction and Energy (miscellaneous) (SCImago
  excerpt; journalsearches.com).
- **Open questions:** DOIs required by PaperFactory but not printed by the journal; figure
  widths not stated; double-anonymous review means author data and acknowledgements go only in
  the Title Page file, which PaperFactory's single-file export does not split.

## `ecam` — Engineering, Construction and Architectural Management (SCIE + SSCI; Emerald Publishing; pISSN 0969-9988 / eISSN 1365-232X)

Added 2026-12-16. Emerald journal (CIB-encouraged), Editor-in-Chief Chimay Anumba; DOIs
10.1108/ECAM-*; hybrid (CC BY 4.0 open access option).

- **Official pages, read 2026-12-16** (emeraldgrouppublishing.com returns 403 to the fetcher;
  emerald.com pages read through a summarising fetcher): journal page https://www.emerald.com/ecam,
  about page https://www.emerald.com/ecam/pages/about, Emerald author guidelines
  https://www.emerald.com/journals/author-guidance/1627/emerald-publishing-author-guidelines,
  publication ethics https://www.emerald.com/publish-with-us/pages/publication-ethics. No
  journal-specific CSL dependent; Emerald's parent style is `emerald-harvard.csl`.
  - Quotes: "Original Article — up to 8000 words"; "The word count includes all text, figures
    and tables"; "allow 280 words for each figure or table"; Editorial up to 2,000, Book Review
    up to 1,500 words; "choose up to 6 keywords"; "Use the Harvard reference style"; structured
    abstract with Purpose, Design/methodology/approach, Findings, Originality (optional
    Research limitations/implications, Practical implications, Social implications), "The
    maximum length of your abstract should be 250 words in total" including keywords and
    article classification; citations "(Adams, 2006)", "(Adams and Brown, 2006)", "(Adams et
    al., 2006)" with et al italic; article example `Capizzi, M.T. and Ferguson, R. (2005),
    "Loyalty trends for the twenty-first century", Journal of Consumer Marketing, Vol. 22 No. 2,
    pp.72-80.`; "Where a DOI is available, this should be included at the end of the
    reference"; funding "in the acknowledgements section"; figures ".ai, .eps, .jpeg, .bmp, and
    .tif", "Plate 1" for photographs, tables "in Roman numerals"; headings bold then medium
    italic. Ethics: "Copywriting any part of a submission using a generative AI tool/LLM is not
    permitted"; "Generating, manipulating, or reporting research data and results using a
    generative AI tool/LLM is not permitted"; AI use flagged "within the Methods and
    Acknowledgements"; "LLMs cannot be credited with authorship"; conflicts declared "at
    submission and within the work itself"; AI images: illustrative permitted,
    factual/evidential not permitted.
  - A search excerpt of an older ECAM author-guideline page says "up to 12" keywords and
    "between 6000 and 8000 words"; the current journal page says 6 and up to 8,000.
- **Published practice** (10.1108/ECAM-12-2025-1964, open access, read through the fetcher;
  10.1108/ECAM-05-2024-0552 landing page; Crossref deposits of 40 2025-2026 papers, mostly
  structured): structured abstract (Purpose, Design/methodology/approach, Findings,
  Originality/value), 6 keywords, paper type "Research Article"; captions "Figure A1", "Table
  A1" with "Source(s): Authors' own work"; statements "The authors declare that there are no
  conflicts of interest".
- **References.** Stored examples are the reference entries of 10.1108/ECAM-12-2025-1964 as
  reported by the fetcher in segments (Jeelani 2020, Zhang 2025, Gürer 2023, Bandura 1986);
  segment joins (", " and the final ".") were stated by the fetcher, not seen as raw HTML. The
  Crossref deposits that carry text (e.g. 10.1108/ecam-06-2025-0914: `Wang, Z.H. and Guo, Y.
  (2019), “Sentence-ranking-enhanced keywords extraction from Chinese patents”, Journal of
  Information Science and Engineering, Vol. 35 No. 3, doi: 10.6688/JISE.201905_35(3).0010`)
  use the bare `doi: 10.` form of emerald-harvard.csl.
- **Renderer (2026-12-16): `emerald_harvard`.** It reproduces every stored example exactly (`tests/test_reference_styles.py`); the gap below is what it closes.
  - All authors are listed; a hyphenated issue prints as `Nos 4-5`. The parser reads `Vol. 27 No. 8` and journal names with a comma that are in the abbreviation table ("Engineering, Construction and Architectural Management" → "Eng. Constr. Archit. Manag.").
- **Renderer gap.** No existing renderer matches; the profile uses `ksce_kr` (author-date with
  Vol./No./pp.). `ref-from-doi -j ecam` on 10.1108/ecam-07-2019-0391, 10.1108/ecam-11-2023-1157,
  10.1108/ECAM-12-2025-1964:
  - printed (10.1108/ECAM-12-2025-1964): `Jeelani, I., Han, K. and Albert, A. (2020), “Development
    of virtual reality and stereo-panoramic environments for construction safety training”,
    Engineering, Construction and Architectural Management, Vol. 27 No. 8, pp. 1853-1876, doi:
    https://doi.org/10.1108/ecam-07-2019-0391.`
  - rendered: `Jeelani, I., Han, K., and Albert, A. (2020). "Development of virtual reality and
    stereo-panoramic environments for construction safety training." Engineering, Construction
    and Architectural Management, Vol. 27, No. 8, pp. 1853-1876,
    https://doi.org/10.1108/ecam-07-2019-0391`
  - article number: printed `Gürer, S., Surer, E. and Erkayaoğlu, M. (2023), “MINING-VIRTUAL: a
    comprehensive ...”, Safety Science, Vol. 166, 106226, doi: https://doi.org/10.1016/j.ssci.2023.106226.`;
    rendered `... (2023). "MINING-VIRTUAL: A comprehensive ...." Safety Science, Vol. 166,
    Article No. 106226, https://doi.org/10.1016/j.ssci.2023.106226`
  - Differences an `emerald_harvard` renderer must handle: (1) no comma before "and" between
    the last two authors; (2) `(2020),` — comma, not period, after the year; (3) title in curly
    quotes followed by a comma outside (`”,`), not `."`; (4) `Vol. 27 No. 8` with no comma, `Nos
    4-5` for double issues; (5) article numbers bare (`, 106226,`), not `Article No.`; (6) DOI
    as `doi: https://doi.org/...` (CSL: `doi: 10....`); (7) final period; (8) books `Bandura, A.
    (1986), Title, Publisher, Place.` (title unquoted, italic); (9) CSL et al after 8 authors
    (first 7). Parser gap: re-parsing the stored Emerald examples splits journal names that
    contain commas (`Construction and Architectural Management, Vol. 27 No. 8: Engineering`).
- **Gates.** Structured abstract 250 words (limit includes keywords and classification; gated on
  the abstract), keywords up to 6, 8,000-word limit including references, figures and tables
  (warning; PaperFactory counts body text), competing interests required, AI declaration in
  Methods/Acknowledgements, AI policy warning (no AI copywriting). AI artwork is not gated
  (Emerald allows illustrative AI images; data figures are never AI-generated in PaperFactory).
- **Indexing.** SCIE and SSCI (peeref.com; JCR 2026 Engineering, Civil Q1). SJR 2025 1.027, Q1
  in Architecture, Building and Construction, Business, Management and Accounting, Civil and
  Structural Engineering (Wageningen University library page; same in a SCImago search
  excerpt and journalsearches.com).
- **Open questions:** Emerald forbids AI copywriting, which conflicts with PaperFactory's
  workflow (authors must rewrite); the keyword count (6 vs 12); whether the abstract limit counts
  keywords; review model not stated on the pages read; figure resolution and widths not stated;
  verbatim reference separators taken from the fetcher's report.

## `was`, `cac`, `eas` and `sss` — Wind and Structures, Computers and Concrete, Earthquakes and Structures, Smart Structures and Systems (SCIE; Techno-Press, Daejeon)

Added 2026-12-18. Four more English-language SCIE journals of Techno-Press. Each journal
page links to the site-wide 2026 Techno-Press guide used for `scs` and `sem` (record
above), so all four reuse its values: abstract 100-250 words, 5-10 keywords (alphabetical,
lower case, semicolons), numbered citations in order of appearance, captions "Figure 1.",
renderer `technopress`.

- **Official pages, read 2026-12-18:** the Techno-Press journal records
  https://www.techno-press.com/api/v1/views/journals/was, …/cac, …/eas and …/sss (ISSNs,
  aims and scope, index label "SCIE", submission through
  https://www.manuscriptlink.com/journals/<journal>), and the Guide to Authors
  https://www.techno-press.com/documents/guide-to-authors (unchanged since the `scs`/`sem`
  check).
  - *Wind and Structures* (pISSN 1226-6116 / eISSN 1598-6225) is published with the Wind
    Engineering Institute of Korea: its record names WEIK's publication ethics and the
    transfer of copyright to WEIK.
  - *Computers and Concrete* (1598-8198 / 1598-818X), *Earthquakes and Structures*
    (2092-7614 / 2092-7622) and *Smart Structures and Systems* (1738-1584 / 1738-1991)
    follow the Techno-Press ethics and copyright.
- **Published practice** (2026 reference lists read on KoreaScience): entries numbered
  "1." in order of citation, commas between authors, full journal names and DOIs, with the
  same small variations as SCS and SEM (comma after the surname, final period).
- **References.** `technopress` reproduces each stored entry verbatim; every article was
  checked against Crossref.
  - WAS, from 10.12989/was.2026.43.3.05: Argentini et al. 2014 (J. Wind Eng. Ind.
    Aerodyn. 128), Jain, Jones and Scanlan 1996 (vol. 60) and Ogawa, Shimodoi and Oryu
    2002 (vol. 90).
  - CAC: Theiner et al. 2017 (Strain 53(2), e12223; from cac 38.6.06), Tang et al. 2020
    (Thin-Walled Struct. 146, 106483) and Han, Yao and Zhao 2005 (J. Constr. Steel Res.
    61(9)), the last two from 10.12989/cac.2026.38.1.157.
  - EAS: Takeuchi et al. 2016 (Earthq. Eng. Struct. Dyn. 45(12); from eas.2026.30.6.777),
    Aslani and Miranda 2005 (Eng. Struct. 27(8)) and Ibarra's 2004 Stanford Ph.D.
    dissertation (both from eas.2027.32.1.01).
  - SSS: Nasimi and Moreu 2021 (Comput.-Aided Civ. Infrastruct. Eng. 36(4); from
    sss.2026.38.5.06), Liu, Frangopol and Kim 2009 (J. Struct. Eng. 135(6); from
    sss.2026.38.3.04) and Cha et al. 2020 (Sensors 20(24), 7117).
  - Candidates not stored: Simiu's "2nd Ed." book and Timoshenko's "Co." publisher do not
    survive a second rendering; Chen and Kareem (printed DOI lacks a hyphen), Irwin
    (printed issue 4, Crossref 2), Koo (printed 2013, Crossref 2012) and Dong (printed
    2021, Crossref 2020) disagree with Crossref; an Abbas entry omits its issue.
  - The printed label is "1."; "[n]" is PaperFactory's choice, as for `scs` and `sem`.
- **Gates.** As `scs`/`sem`: abstract 100-250 words, keywords 5-10, body minimum 6,000
  words (PaperFactory default); no declaration is gated.
- **Indexing.** SCIE from the journal records. SJR 2025 from search excerpts of the
  SCImago pages (sid 18031, 4000148802, 19700188258, 5300152722): WAS 0.443, Building and
  Construction Q2; CAC 0.602, Computational Mechanics Q2; EAS 0.289, Civil and Structural
  Engineering Q3; SSS 0.477, Control and Systems Engineering Q2. The SJR values match the
  University of Twente Journal Browser, whose "Quartile" column is the CiteScore quartile
  and was not used.
- **Open questions:** as for `scs`/`sem` (no AI, competing-interest or data policy, no
  figure resolution); only the categories shown in the excerpts were recorded, so a
  journal may have a better quartile in another category.

## `ijhe` — International Journal of Highway Engineering (한국도로학회논문집, pISSN 1738-7159 / eISSN 2287-3678)

Added 2026-12-18. Korean Society of Road Engineers (KSRE). Korean- or English-language
papers; an English abstract and keywords, English captions, English references and an
English "Conclusions".

- **Official pages, read 2026-12-18:** 논문투고규정 https://www.ksre.or.kr/sub_html/sub01_05_03.html
  (KSRE site); KCI status on https://www.ksre.or.kr/sub_html/sub03_01.html ("KCI등재지").
  The journal site www.ijhe.or.kr answers only after a browser cookie check and was not
  read.
  - Quotes: order "① 제목(국문 및 영문) ② 저자명(국문 및 영문) ③ Abstract(영문) ④ 본문 ⑤
    Conclusions(영문) ⑥ 감사의 글 ⑦ References (영문) ⑧ 기호 ⑨ 부록"; abstract "150-200 단어
    정도의 분량으로 영문으로"; "영문으로 핵심용어(Keywords)를 4～6개"; "연구논문은 16쪽 (약
    24,000자)이내"; "인쇄된 지면에서 각 그림의 폭은 7cm(1단)를 기준"; "그림 및 사진은 제목과
    내용을 영문으로"; "모든 참고문헌은 영문표기를 원칙으로 한다"; fees 200,000 KRW
    (urgent review 500,000 KRW), no submission fee since July 2023.
- **Published practice** (2026 lists deposited with Crossref, 10.7855/IJHE.2026.*):
  author-date citations, alphabetical lists with spaced initials ("Lawshe, C. H."), quoted
  titles and "Vol. V, No. N, pp. a-b", "(in Korean)" after Korean works; English abstracts
  of about 220 words. Deposits vary (no quotation marks, no serial comma, publisher added).
- **DOIs.** 10.7855 is registered with Crossref. DOIs are rarely printed; appending
  ", https://doi.org/..." is PaperFactory's choice so that `verify-refs` can check them
  (as for `jkssc`).
- **References.** The new renderer `ijhe` (a variant of `ksce_kr`: spaced initials, "A and
  B" for two authors, books and theses with an unquoted title and commas, bare article
  numbers) reproduces the stored entries verbatim: Lawshe 1975 and Martilla and James 1977
  (from deposited lists, checked against Crossref), Nunnally 1978 (book) and Yun et al.
  2011 (IJHE 13(4), 177-185, in Korean). A Jung 2019 IJHE entry with a publisher was not
  stored because it does not parse back.
- **Gates.** `abstract_word_limit: 200` on the English abstract, `min_body_words: 2500`
  (eojeol), keywords 4-6, `english_elements`.
- **Open questions:** the printed PDFs could not be compared with the deposits; 2026
  abstracts exceed 200 words; no competing-interest, data, AI or figure-resolution rule is
  written; the double-column figure width (150 mm) is an estimate.

## `jktua` — Journal of Korean Tunnelling and Underground Space Association (한국터널지하공간학회 논문집, pISSN 2233-8292 / eISSN 2287-4747)

Added 2026-12-18. Korean Tunnelling and Underground Space Association (KTA). Korean- or
English-language papers; Korean and English abstracts and keywords, English captions and
English references.

- **Official pages, read 2026-12-18:** Instructions for authors
  https://www.jkta.or.kr/journal-information/instructions-for-authors/ (Korean 논문원고
  작성 규정 and English instructions); KCI status on
  https://www.jkta.or.kr/journal-information/about/ ("KCI Accredited Journals since
  2006"); submission http://submission.jkta.or.kr/.
  - Quotes: order "① 제목, ② 저자명, ③ 저자의 회원 자격, 소속 및 직위, ④ 초록, ⑤ 주요어,
    ⑥ 기호, ⑦ 본문, ⑧ 감사의 글, ⑨ 저자 기여도, ⑩ 참고문헌, ⑪ 부록"; "영문초록은 … 200단어
    내외"; "주요어(Keywords)를 최대 5개"; "single column and double line spacing on the A4
    page"; "모든 참고문헌은 영문으로 작성한다"; citations "(Hong, 2010)"; the official list
    example "Lee, Y.J., Bassett, R.H. (2007), “Influence zones for 2D pile-soil-tunnelling
    interaction …”, Tunnelling and Underground Space Technology, Vol. 22, No. 3, pp.
    325-342." (curly quotation marks in the English instructions, straight in the Korean
    rules); author contributions in Korean with CRediT roles; open access CC BY-NC; review
    fee 120,000 KRW (urgent 270,000 KRW), publication fee 30,000 KRW.
- **Published practice** (2026 papers): English abstracts of 182-282 words; alphabetical
  lists numbered "1.", "2." …; "Art. 107077" for article numbers; DOI after the final
  period; no "(in Korean)".
- **DOIs.** 10.9711 is registered with KISTI, so `verify-refs` and `ref-from-doi` read it
  from doi.org.
- **References.** The new renderer `jkta` reproduces the stored entries verbatim: Breiman
  2001, Falcone et al. 2025 (article number), Hashash et al. 2001, Kim et al. 2024 (JKTA
  26(6), 611-622) and the official Lee and Bassett 2007 example. Author-date lists with
  serial labels are new: `validate_references` checks both the alphabetical order and the
  numbering, and `citation_check` expects author-date citations.
- **Gates.** `abstract_word_limit: 250` on the English abstract (PaperFactory's tolerance
  for "about 200"), `min_body_words: 2500` (eojeol), keywords up to 5, author
  contributions required, `english_elements`.
- **Open questions:** the tolerance of 250 words is PaperFactory's; no competing-interest,
  data, AI or figure-resolution rule is written; column widths are those of a two-column
  A4 page.

## Submission-file defaults for unprescribed formatting (2026-12-16)

`cacaie`, `struct_control_hm`, `struct_health_monit` and `earthq_spectra` prescribe no font,
spacing, page size or margins for the first submission. Their guidelines record that in
`formatting.formatting_note` and use the PaperFactory defaults of the other Elsevier and
Wiley journals: Times New Roman 12 pt, double spacing, A4, 1-inch margins.
`struct_control_hm` and `struct_health_monit` state no keyword count, so no
`keywords_count` is stored and the keyword gate does not apply.

## Korean-abstract limits and publication language

The Korean-abstract limits quoted in the journal sections above are stored as
`manuscript_structure.korean_abstract_max_chars` (JCOSEIK 400, JKSSC 299 for "less than 300
letters", JKIBC 300, KOSHAM 900, JWEIK 600) and `korean_abstract_words` (JKSMI 50-150).
Only JWEIK states that spaces count ("빈칸 포함", stored as `korean_abstract_chars_with_spaces`).
For the others an abstract over the limit without spaces fails the gate, and one over it only
with spaces is a warning. The other Korean journals have no Korean-abstract gate.
`language` is the publication language: a manuscript written in Korean fails at a venue
whose `language` does not include Korean.

## Conference venues (added 2026-12-18)

Eleven conferences are bundled with `venue_type: "conference"` (journals default to
`"journal"`). Conference guidelines may set `manuscript_structure.page_limit` (with
`page_limit_note`), `min_body_words`, `min_figures`, `min_tables`, `min_references` and
`anonymous_review`; the critical minimum gates read these through `min_body_words()`,
`min_figures()`, `min_tables()` and `min_references()` in `utils/quality_checker.py`
(journals keep 6,000 words, 6 figures, 3 tables and 15 references). The minimums are
PaperFactory's floors derived from samples of accepted papers (each section says which),
not conference rules, except ISSCC's seven figures. `page_limit` is a warning on an estimate
or, with `check --compile`, on the compiled pages (see "LaTeX classes, page counts and
accepted file types" below). `anonymous_review` adds a checklist reminder to submit a copy without author
names, affiliations, acknowledgments and funding. A mandatory checklist
(`submission_notes.checklist`: NeurIPS Paper Checklist, AAAI Reproducibility Checklist)
is an advisory checklist item, met when a section with that name exists. Mandatory LLM
statements (CVPR LLM Usage Statement, ICLR AI use statement) and the ACM authorship policy
(KDD) are stored as `submission_notes.ai_policy`, so the generative-AI declaration is a
critical check there; the ISSCC, VLSI and IEDM guidelines store the IEEE disclosure policy
as `submission_notes.ai_declaration`. Other statements (ICML Impact Statement, ICLR
Ethics and Reproducibility statements) are `submission_notes` advice.
`mandatory_sections` (ACL, EMNLP, NAACL: Limitations; CCS, USENIX Security: Open Science) and
`mandatory_statements` (CoNEXT: Ethics, which may be a sentence of the text) repeat the rules
quoted in each `sections_note` and are critical. ISSCC's `char_limit` (fewer than 11,000)
and `abstract_char_limit` (at most 500) are critical too. An Introduction or Conclusion is
critical only where the venue's `sections` list has one. The LaTeX
export uses the class in `formatting.latex`, or the generic `article` class where there is
none; `submission_notes.latex_template` names the venue template. The Word export needs a page size,
margins, line spacing and one font name; where a venue states none (margins set by a
LaTeX class, ISSCC's page size), the guideline uses the PaperFactory defaults (1-inch
margins, A4, single spacing of the template class) and says so in
`formatting.formatting_note`, as for the unprescribed journals above.

## `isscc` — IEEE International Solid-State Circuits Conference (ISSCC 2027 cycle)

- **Official pages, read 2026-12-18:**
  - ISSCC 2027 Call for Papers PDF https://sscs.ieee.org/wp-content/uploads/ISSCC2027CFP.pdf
  - Paper submission page https://www.isscc.org/paper-submission-26 and CFP overview
    https://www.isscc.org/call-for-papers-overview-26 (the un-suffixed URLs return 404)
  - Author Instructions and FAQ (June 2026), Sample Draft Manuscript (June 2026), "Writing a Good
    ISSCC Paper": https://submissions.mirasmart.com/ISSCC2027/PDF/ISSCC2027_AuthorInstructionsAndFAQ.pdf,
    .../ISSCC2027-SampleDraftManuscript.pdf, .../ISSCC2027_WritingGoodISSCCPaper.pdf
  - IEEE AI policy: https://conferences.ieeeauthorcenter.ieee.org/author-ethics/guidelines-and-policies/submission-policies/
    and the journal Author Center page (same wording).
- **Quotes:** "The Manuscript consists of two PDFs ... The first, for the draft manuscript text, is limited
  to five pages in single-column double-spaced format, using 12pt Arial Narrow font with fewer than
  11,000 characters, including spaces. The second, for the figures, must be no more than two pages, using
  the template ... six slots for figures per page"; FAQ: "limited to 11,000 characters, including spaces,
  but excluding the title, references, and author/affiliation/acknowledgement placeholders"; "The first
  seven figures, including a die photo, must be referred to in the text ... up to three optional
  supplementary figures ... 'Fig. S1 / S2 / S3'"; "Tables should be included in the figures"; "Up to 30
  references are allowed and are separately entered through the Submission Website. If your paper is
  accepted, the references will be placed on the 3rd page of the final digest"; "provide the URL to the
  reference of ALL published papers"; abstract "must not exceed 500 characters, including spaces";
  title "target ≤12-14 words"; "Papers exceeding the length limit will be immediately rejected";
  "Figure font sizes below 7-point font should be avoided"; sample manuscript: legible "when the
  submission PDF is subsampled to 120 dpi (check with the ISSCC Figure Density Check tool)"; FAQ: "Do not
  use subfigure labels"; "use only plain Roman characters and Greek characters".
- **Review:** double-blind (CFP "Double-Blind Review" paragraph; Author Instructions). Remove names,
  affiliations, product names, logos and PDF metadata; third-person self-citation; no patents; no
  acknowledgements or funding; contacting outside PC members = immediate rejection; COI declaration new
  for 2027; software plagiarism check; Pre-Publication Check after selection.
- **Pre-publication policy:** summarised in the JSON from the CFP (arXiv exempt; theses exempt unless for
  profit; material under review elsewhere counts).
- **Deadlines (data):** site opens 2026-07-01; papers 2026-09-09 15:00 EDT; LBN intent 2026-10-07;
  notification and SRP abstracts 2026-10-21; LBN papers 2026-12-01; conference 2027-02-14..18.
- **Published practice:** ISSCC 2024 paper 29.3 (B. Prabowo et al., pp. 474-476,
  10.1109/ISSCC49657.2024.10454300; TU Delft published version
  https://pure.tudelft.nl/ws/portalfiles/portal/182134631/...pdf): 3 pages — text + "References:" [1]-[4]
  on page 1, six figures on page 2, "ISSCC 2024 PAPER CONTINUATIONS" page with "Additional References:"
  [5]-[9] and Figure 29.3.7 (die photo). Captions "Figure 29.3.1: (Top-left) ...". ~1,590 words of text.
  ISSCC 2026 10.6 (10.1109/isscc49663.2026.11409347): 18 references, pp. 178-180 (Crossref).
- **Stored references** (verbatim from 29.3, each DOI checked at api.crossref.org/works/<doi> on 2026-12-18,
  title/first author/volume/issue/pages/year match):
  - [4] Mahajan → 10.1109/TED.2011.2173691 (IEEE TED 59(1) 197-205, 2012)
  - [5] Zhu & Kinget → 10.1109/JSSC.2016.2597154 (JSSC 51(12) 3137-3151, 2016)
  - [6] Purushothaman → 10.1109/JSSC.2019.2959489 (JSSC 55(5) 1139-1150, 2020)
- **Derived gate values (proposals, not rules):** min_body_words 1,300 (11,000 chars ≈ 1,700-1,850 words;
  observed 1,590); min_figures 7 (rule); min_tables 0 (tables are figures); min_references 8 (observed 9
  and 18; max 30).
- **Rankings:** Google Scholar Metrics h5-index 72, h5-median 102
  (https://scholar.google.com/citations?hl=en&view_op=search_venues&vq=Solid-State+Circuits+Conference,
  2025 release inferred).

### References

The renderer `ieee` (added 2026-12-18, shared with `vlsi_symp` and `iedm`) prints spaced initials, the first author + "et al." for three or more authors ("A and B" for two), the title in curly quotes with the comma inside, the venue as written, "vol. V, no. N, pp. a-b, YEAR" and no DOI unless one is stored; the hyphen or en dash in page ranges follows the stored examples. It reproduces [4]-[6] verbatim. Session-based figure numbers ("Figure 29.3.1:") are not expressible with `figure_caption_style`, so the guideline stores the review-draft form "Fig. {n}:" and lists "Figures" after "References" (the figures are a second PDF).

## `vlsi_symp` — Symposium on VLSI Technology and Circuits (VLSI 2027 cycle)

- **Official pages, read 2026-12-18:**
  - 1st Call for Papers https://www.vlsisymposium.org/assets/pdf/VLSI2027_1stCFP.pdf
  - Author's Guide https://www.vlsisymposium.org/authorsguide.html (posted 2026-09-24; templates updated
    2026-09-07)
  - Authors page https://www.vlsisymposium.org/authors.html; Pre-publication policy
    https://www.vlsisymposium.org/symposium-policy.html
  - Template + guideline (Letter, V1) https://www.vlsisymposium.org/files/author/VLSI2027_Letter-size-regular_paper_template_and_guideline_for_authors_V1.pdf
    (A4 and .docx versions alongside)
  - PDF eXpress instruction https://www.vlsisymposium.org/files/author/VLSI2027_IEEE_PDF_Express_Instruction_20261114.pdf
- **Quotes (template):** "The abstract is a concise (60 to 150 words) summary of your 3-page paper";
  "Keywords (optional): ... lower-case letters and followed by a comma"; "the paper length has been
  increased from 2 to 3 pages since VLSI 2025 ... doubling the number of figures with the same font size
  as in past VLSI papers is prohibited. The font size of the text in the figures must be at least 8
  points"; "The second and third pages are divided into a 2 x 3 grid, creating six panes ... The main text,
  acknowledgments, and references should be on page 1 ... one of the six panes in page 3 can be used for
  references"; margins and 88 mm columns; "Figure captions should be below the figures; table captions
  should be above the tables. Use the abbreviation (e.g., 'Fig.1') ..."; "DOI is required for each and every
  reference in VLSI papers"; "The hyperlink to DOI must be removed ... to comply with PDF eXpress";
  "Acknowledgements ... have to be on page 1, right after the main text and before the references";
  Table I font sizes (title 14, names 12, text 10, captions/references 9, footnotes 8).
- **Quotes (other):** PDF eXpress note: "Verify that your submission is 3 pages ... Any other page length will
  be grounds for automatic withdrawal"; "if your paper is published prior to the Symposium, it will be
  withdrawn"; conference ID 65865X. CFP: "Accepted papers will be published as-submitted with no revisions
  permitted"; extended versions to IEEE TED, JSSC, SSC-L. Authors page: abstract "You may not exceed 150
  words"; copyright transfer form link in the acceptance letter; in-person presentation and pre-recorded
  video; notification "around the middle of April 2027".
- **Review anonymity:** not stated anywhere; `anonymous_review: false` is inferred from the template
  (author names on the paper) and "published as submitted".
- **Deadlines (data):** submission 2027-01-25 23:59 JST; notification ~mid-April 2027; conference
  2027-06-20..24, Kyoto.
- **Published practice:** VLSI 2025 papers, both 3 pages:
  "DERMIS ..." M. D. Alea et al., 10.23919/vlsitechnologyandcir65189.2025.11074978 (KU Leuven Lirias
  https://lirias.kuleuven.be/retrieve/37a5ef2e-ea32-487d-8bd4-c3c6d14ceff6), 13 references, ~860 words,
  10 figures, Tables I-III; "A 7-Bit 150-GSa/s DAC in 5nm FinFET CMOS", 10.23919/vlsitechnologyandcir65189.2025.11075168
  (UGent biblio), 5 references, ~1,035 words, 9 figures, TABLE I. Neither prints titles or DOIs in references.
- **Printed references checked** (from DERMIS, DOIs checked at api.crossref.org/works/<doi> on 2026-12-18; not stored, see References below):
  - [3] Y. Chen → 10.1109/JSSC.2024.3357572 (JSSC 59(8) 2618-2629, 2024)
  - [6] J.-E. Park (Crossref "Jun-Eun Park") → 10.1109/JSSC.2019.2892597 (JSSC 54(5) 1497-1510, 2019)
  - [10] E. Genco → 10.1109/JSSC.2023.3274709 (JSSC 58(11) 3138-3149, 2023)
  - Template examples checked: [1] 10.1109/TED.2024.3403084 matches (Zhou, TED 71(8) 4445-4452);
    [7] 10.1109/ISSCC49657.2024.10454487 matches (G. Park, ISSCC 2024 pp. 374-376);
    [2] 10.1109/LED.2024.352425 → Crossref 404; [3] 10.1109/LED.2024.3368522 is H. Xie, IEEE EDL 45(4),
    not "Q. Xie, Symp. on VLSI"; [8] 10.1109/ESSDERC59256.2023.10268548 is ESSDERC 2023, not VLSI.
- **Derived gate values (proposals):** min_body_words 700, min_figures 6, min_tables 1, min_references 5
  (from the two 2025 papers above; no VLSI rule).
- **Rankings:** Google Scholar Metrics "IEEE Symposium on VLSI Technology" h5-index 44, h5-median 62
  (https://scholar.google.com/citations?hl=en&view_op=search_venues&vq=VLSI+Technology); may cover only
  the Technology part.

### References

The renderer `ieee` prints a title-less entry when the reference has no title (the parser reads such entries as layout `ieee_short`), "vol., no., pp." with an en dash (taken from the stored example) and ", doi: 10...." as plain text. Only the template's [1] Zhou entry is stored: the 2025 printed lists put the year before the volume ("JSSC, 2024, vol. 59, ...") and write "et. al", which differ from the 2027 template, and the template's [7] Park ISSCC entry puts the year before the pages, which the shared IEEE journal form does not do.

## `iedm` — IEEE International Electron Devices Meeting (IEDM 2026 cycle; 2027 not yet announced)

- **Official pages, read 2026-12-18:**
  - Call for papers page https://ieee-iedm.org/call-for-papers and main CFP PDF
    https://ieee-iedm.org/wp-content/uploads/2026/06/IEDM26_CfP_Main.pdf (plus nine subcommittee CFPs)
  - Submission details https://ieee-iedm.org/submission-details/
  - Paper preparation https://ieee-iedm.org/paper-preparation/ (LaTeX template ZIP
    https://ieee-iedm.org/wp-content/uploads/2026/05/IEDM_template_LaTeX.zip — **not read**: the site's
    Cloudflare firewall blocked the download)
  - Pre-submission checklist https://ieee-iedm.org/wp-content/uploads/2026/07/PreSubmissionChecklist.pdf
  - Pre-publish restrictions https://ieee-iedm.org/pre-publish-restrictions/
- **Quotes:** "Papers must be a 4-page camera-ready paper (2 pages of text and 2 pages of figures)"; "Papers
  with more than 2 pages of text or 2 pages of figures shall be grounds for immediate rejection"; "The font
  size for the body of the text must be at least 10 point"; "Avoid special international fonts"; "150-word
  abstract (Do not include as a separate page with your submission)"; "Submitted paper must be PDF Express
  compliant"; "Excessive photo reduction of figures and poor legibility will negatively impact acceptance";
  CFP: "Single submission of final, four-page paper"; papers must state "The purpose of the work" and "The
  manner and degree to which it advances the art with proper references"; checklist: "If accepted, paper
  will be published as submitted, no changes will be permitted", "Must use the IEDM paper template",
  "Confirm author names are correct and funding acknowledgement is listed", PDF eXpress conditions (PDF
  ≥1.4 not Acrobat 9/X/XI, fonts embedded, no bookmarks/links/security/attachments); "All submissions will
  be checked for plagiarism"; pre-publish: "the work will not be placed in the public domain by the author
  prior to the conference ... Violation will be grounds for automatic withdrawal"; "authors are required to
  transfer their copyrights in a final submission stage".
- **Review anonymity:** not stated; `anonymous_review: false` inferred (camera-ready with authors, published
  as submitted).
- **Deadlines (data, 2026 cycle, passed):** CFP 2026-07-16, extended to 2026-07-19 23:59 PDT; Late News
  2026-08-03..18; notification 2026-09-09; copyright form 2026-10-05; conference 2026-12-12..16.
- **Published practice:**
  - IEDM 2025 "Novel 3.3V RF-LDMOS in 16nm FinFET ...", T. V. Dinh et al., 10.1109/IEDM50572.2025.11353642
    (UNIMORE IRIS copy of the Xplore PDF): US Letter, 4 pages, Times New Roman/Arial, "Abstract—", 18
    references, ~1,500 words, 11-15 figures, captions "Fig. 1. ...".
  - IEDM 2025 "Disc-type phase-change memory devices ..." (Groningen Pure copy): 10 run-in references
    separated by semicolons, ~1,540 words, 12 figures, "Fig.1." captions.
  - IEDM 2024 "Sub-60mV/dec Swing ... Dirac-Source FETs", 10.1109/IEDM50854.2024.10873385 (Udine AIR accepted
    version with IEEE notice): 26 references.
- **Printed references checked** (DOIs checked at api.crossref.org/works/<doi> on 2026-12-18; the stored entries are listed under References below):
  - [8] Asbeck (2025 RF-LDMOS) → 10.1109/TMTT.2019.2896047 (IEEE TMTT 67(7) 3099-3109, 2019)
  - [4] Seabaugh (2024 DSFET) → 10.1109/JPROC.2010.2070470 (Proc. IEEE 98(12) 2095-2110, 2010)
  - [22] Lizzit (2024 DSFET) → 10.1109/TED.2024.3381572 (IEEE TED 71(5) 3301-3306, 2024); printed with a
    double comma "IEEE T-ED,,".
  - Not stored: [26] "P. Wu et al., IEEE T-ED, vol. 69, no. 9, pp.4674-4680, 2022" — Crossref
    10.1109/TED.2022.3181544 says issue **8**; [14] of the RF-LDMOS paper prints pages "4235-4231".
- **Derived gate values (proposals):** min_body_words 1,200, min_figures 6, min_tables 0, min_references 8.
- **Rankings:** Google Scholar Metrics h5-index 50, h5-median 62
  (https://scholar.google.com/citations?hl=en&view_op=search_venues&vq=Electron+Devices+Meeting).

### References

The renderer `ieee` reproduces the stored title-less entries ([1] Datta, [4] Seabaugh, [6] Qiu, all from the IEDM 2024 Dirac-source FET paper; DOIs checked on Crossref 2026-12-18: 10.1126/science.ade7656, 10.1109/JPROC.2010.2070470, 10.1126/science.aap9195). Not stored: [8] Asbeck ("Vol." capitalised, unlike the other entries) and [22] Lizzit (printed with a double comma).

## `cvpr` — IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-011, field AI / CV — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://cvpr.thecvf.com/Conferences/2027/AuthorGuidelines
- kit_url: https://media.eventhosts.cc/Conferences/CVPR2027/author-kit-CVPR2027-v1-latex.zip
- previous_guide_url: https://cvpr.thecvf.com/Conferences/2026/AuthorGuidelines

### Values and where they come from

- Page limit: 8 — 8 pages including figures and tables; additional pages with only cited references and the mandatory LLM Usage Statement are allowed. Over-length papers are rejected without review. No appendix in the main PDF (put it in the supplementary material).
- Camera-ready: 8
- Abstract: No word limit stated; the kit says 'Look at previous CVPR abstracts to get a feel for style and length' (single paragraph, italic, 10 pt).
- Review: Double-blind (papers not properly anonymized are rejected without review)
- Checklist: null
- LLM policy: CVPR 2027: mandatory 'LLM Usage Statement' (after main text, before references; not counted in the page limit); papers without it may be desk-rejected. CVPR 2026 text: authors are responsible for errors; citations of non-existent material lead to rejection; prompt injection may lead to desk rejection.
- Supplementary: Optional, separate file; reviewers not obliged to read it; videos, proofs, extra figures/tables, anonymized concurrent submissions; no external links; code encouraged.
- Dual submission: No concurrent submission; a 'publication' is peer-reviewed work longer than 4 pages excluding references; arXiv is not a publication; 20% overlap rule (CVPR 2026).
- Template: CVPR 2027 LaTeX author kit (cvpr.sty, ieeenat_fullname.bst) (https://media.eventhosts.cc/Conferences/CVPR2027/author-kit-CVPR2027-v1-latex.zip)
- Captions: Kit: 'Table captions should be above tables, while figure captions should be below figures' (9-pt Roman). 'Figure N.' / 'Table N.' observed in all sampled CVPR 2026 papers.

### Reference style

- Style: ieeenat_fullname (CVPR kit): numbered, full given names
- Renderer: The renderer `cvf` (added 2026-12-18; also `iccv` and `neurips`) prints "[n] " labels on an alphabetical list, full given names joined with ", and" ("A and B" for two), the italic journal and "Journal, V(N):a–b, YEAR."; proceedings read "In Booktitle, pages a–b, YEAR.". It reproduces the stored entries verbatim.
- Examples source: Copied from CVPR 2026 open-access papers (trailing back-reference page numbers removed): [18],[25] from 'LoD-Loc v3' (https://openaccess.thecvf.com/content/CVPR2026/papers/Peng_LoD-Loc_v3_Generalized_Aerial_Localization_in_Dense_Cities_using_Instance_CVPR_2026_paper.pdf); [40] from https://openaccess.thecvf.com/content/CVPR2026/papers/Wu_Enhancing_Visual_Representation_with_Textual_Semantics_Textual_Semantics-Powered_Prototypes_for_CVPR_2026_paper.pdf. Journal names are set in italic.

Crossref checks:

- cvpr_chum: https://doi.org/10.1109/tpami.2007.70787 (api.crossref.org/works/10.1109/tpami.2007.70787 returned 200 on 2026-12-18)
- cvpr_fischler: https://doi.org/10.1145/358669.358692 (api.crossref.org/works/10.1145/358669.358692 returned 200 on 2026-12-18)
- cvpr_wu: https://doi.org/10.1109/tnnls.2025.3585927 (api.crossref.org/works/10.1109/tnnls.2025.3585927 returned 200 on 2026-12-18)

### Accepted-paper statistics (min_* values)

- Sample: 8 CVPR 2026 papers from https://openaccess.thecvf.com/CVPR2026?day=all (every 500th listing entry).
- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest 'Figure N'/'Table N' caption number before References; references = numbered labels, or year-pattern count for author-year lists (approximate).
- Sampled 8 CVPR 2026 open-access papers: 3,719-5,375 words before References (median 4,754, p25 4,165), counted from extracted PDF text including captions and table text. Prose is therefore lower; 3,500 is a realistic floor for an 8-page paper.
- Sample of 8 CVPR 2026 papers: figures 4-13 (median 6), tables 1-6 (median 2.5), references 26-100 (median 46.5). Minimums sit near the lower quartile.
- Proposed: min_body_words 3500, min_figures 4, min_tables 2, min_references 30.

### Open questions

- llm_statement_template: The CVPR 2027 kit v1 has no LLM Usage Statement section yet; wording and length are not specified.
- camera_ready: Camera-ready page limit assumed equal to the 8-page submission limit (kit: 'excluding the references section, must be no longer than eight pages'); the 2027 final-copy rules are not yet published.
- abstract_limit: No abstract word limit stated.

## `iccv` — IEEE/CVF International Conference on Computer Vision (ICCV)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-020, field AI / CV — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://iccv.thecvf.com/Conferences/2025/AuthorGuidelines

### Values and where they come from

- Page limit: 8 — 8 pages including figures and tables; additional pages containing only cited references are allowed (ICCV 2025). Papers not using the template are rejected without review.
- Camera-ready: 8
- Abstract: No abstract word limit stated.
- Review: Double-blind
- Checklist: null
- LLM policy: ICCV 2025: authors may use any tools but are responsible for misrepresentation, factual errors and plagiarism; 'Papers containing citations of non-existent material will be rejected when found.' No mandatory statement in 2025 (CVPR 2027 added one; ICCV 2027 may follow).
- Supplementary: Optional; reviewers not required to read it; single-column allowed; code encouraged.
- Dual submission: No substantially similar (>=20% overlap) work under review or accepted elsewhere; arXiv is not a publication.
- Template: ICCV 2025 LaTeX author kit (ICCV style, ieeenat_fullname.bst) (https://iccv.thecvf.com/Conferences/2025/AuthorGuidelines)
- Captions: ICCV uses the CVPR-family kit; 'Figure N.'/'Table N.' in 38/32 sampled captions (one 'Fig. N.').

### Reference style

- Style: ieeenat_fullname (ICCV kit): numbered, full given names
- Renderer: The renderer `cvf` (same as `cvpr`) reproduces the stored entries verbatim.
- Examples source: From ICCV 2025 open-access papers (back-reference page numbers removed): [30] DriveArena (https://openaccess.thecvf.com/content/ICCV2025/papers/Yang_DriveArena_A_Closed-loop_Generative_Simulation_Platform_for_Autonomous_Driving_ICCV_2025_paper.pdf); [19] https://openaccess.thecvf.com/content/ICCV2025/papers/Zhou_Multimodal_LLMs_as_Customized_Reward_Models_for_Text-to-Image_Generation_ICCV_2025_paper.pdf; [3] https://openaccess.thecvf.com/content/ICCV2025/papers/Nagata_DACoN_DINO_for_Anime_Paint_Bucket_Colorization_with_Any_Number_ICCV_2025_paper.pdf. Journal names italic (checked in the PDF fonts).

Crossref checks:

- iccv_nerf: https://doi.org/10.1145/3503250 (api.crossref.org/works/10.1145/3503250 returned 200 on 2026-12-18)
- iccv_gan: https://doi.org/10.1145/3422622 (api.crossref.org/works/10.1145/3422622 returned 200 on 2026-12-18)
- iccv_anime: https://doi.org/10.1109/tvcg.2024.3357568 (api.crossref.org/works/10.1109/tvcg.2024.3357568 returned 200 on 2026-12-18)

### Accepted-paper statistics (min_* values)

- Sample: 7 ICCV 2025 papers from https://openaccess.thecvf.com/ICCV2025?day=all (1 of 8 had no parsable References heading).
- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest 'Figure N'/'Table N' caption number before References; references = numbered labels, or year-pattern count for author-year lists (approximate).
- Sampled 7 ICCV 2025 open-access papers: 4,089-4,890 words before References (median 4,665), extracted-PDF count incl. captions/tables. 3,500 leaves margin for figure-heavy papers.
- Sample of 7 ICCV 2025 papers: figures 3-10 (median 5), tables 2-8 (median 4), references 40-104 (median 51).
- Proposed: min_body_words 3500, min_figures 4, min_tables 2, min_references 30.

### Open questions

- iccv_2027: ICCV 2027 guidelines not yet published; values are ICCV 2025.
- camera_ready: Camera-ready length assumed 8 pages + references (as CVPR).
- llm_statement: Whether ICCV 2027 adopts CVPR 2027's mandatory LLM Usage Statement is unknown.

## `eccv` — European Conference on Computer Vision (ECCV)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-013, field AI / CV — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://eccv.ecva.net/Conferences/2026/SubmissionPolicies

### Values and where they come from

- Page limit: 14 — 14 pages including figures and tables, excluding references; over-length papers may be rejected without review. Changing fonts or margins can lead to desk rejection.
- Camera-ready: None
- Abstract: No word limit stated by ECCV; LNCS abstracts are typically 150-250 words.
- Review: Double-blind
- Checklist: null
- LLM policy: Authors may use any tools but are responsible for all content; papers citing non-existent material may be rejected; prompt injection may lead to desk rejection.
- Supplementary: Separate deadline (2026-03-12); videos, proofs, extra figures/tables and analyses; no improved-method results and no corrected paper PDF.
- Dual submission: Review period 2026-03-13 to final decision; publication = peer-reviewed work >4 pages excluding references; arXiv not a publication.
- Template: ECCV 2026 Author Kit (LNCS-based, llncs class, splncs04 bibliography) (https://github.com/paolo-favaro/paper-template)
- Captions: Observed in ECCV 2024 PDFs: 'Fig. N:' (27) and 'Table N:' (20). Positions follow LNCS (tables above, figures below); not restated in the ECCV policy page.

### Reference style

- Style: Springer LNCS (splncs04): numbered, alphabetical
- Renderer: The renderer `lncs` (added 2026-12-18) prints "n. Surname, I., Surname, I.: Title. Journal **V**(N), a–b (YEAR)" with no final period and "In: Booktitle. pp. a–b. Publisher (YEAR)" for proceedings. It reproduces the stored entries verbatim.
- Examples source: From ECCV 2024 paper 05527 (https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/05527.pdf); back-reference page numbers removed. Volume set in bold, journal roman (PDF fonts). The same paper's DeepLab entry prints '(2017)' while Crossref records 2018 (online 2017) - avoid such year mismatches with verify-refs.

Crossref checks:

- eccv_kitti: https://doi.org/10.1177/0278364913491297 (api.crossref.org/works/10.1177/0278364913491297 returned 200 on 2026-12-18)
- eccv_davis: https://doi.org/10.1145/2701413 (api.crossref.org/works/10.1145/2701413 returned 200 on 2026-12-18)

### Accepted-paper statistics (min_* values)

- Sample: 5 ECCV 2024 papers from https://www.ecva.net/papers.php (3 of 8 not parsable).
- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest 'Figure N'/'Table N' caption number before References; references = numbered labels, or year-pattern count for author-year lists (approximate).
- Sampled 5 ECCV 2024 papers (LNCS, 14 pages): 4,665-5,378 words before References (median 4,851), extracted-PDF count incl. captions/tables. 4,000 is a realistic floor.
- Sample of 5 ECCV 2024 papers: figures 3-7 (median 6), tables 1-8 (median 5), references 30-92 (median 44).
- Proposed: min_body_words 4000, min_figures 4, min_tables 2, min_references 30.

### Open questions

- kit: The ECCV 2026 kit (GitHub) could not be fetched from this environment; caption and reference format are taken from ECCV 2024 papers and may have changed with the 2026 kit.
- camera_ready: Camera-ready page allowance not found.
- proceedings_2026: ECCV 2026 open-access PDFs were not yet on ecva.net/papers.php.

## `neurips` — Conference on Neural Information Processing Systems (NeurIPS)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-040, field AI / ML — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://neurips.cc/Conferences/2026/CallForPapers
- handbook_url: https://neurips.cc/Conferences/2026/MainTrackHandbook
- kit_url: https://media.neurips.cc/Conferences/NeurIPS2026/Formatting_Instructions_For_NeurIPS_2026.zip

### Values and where they come from

- Page limit: 9 — Main text limited to 9 content pages including all figures and tables; acknowledgments, references, checklist and optional technical appendices do not count. Over-length papers are not reviewed. Max PDF 50 MB.
- Camera-ready: 10
- Abstract: Abstract must be one paragraph (style file); no word limit.
- Review: Double-blind (violations desk-rejected)
- Checklist: {"name": "NeurIPS Paper Checklist", "url": "https://neurips.cc/public/guides/PaperChecklist", "mandatory": true, "note": "Included in the template (checklist.tex) after references/appendix; 'The papers not including the checklist will be desk rejected.' Answers are published with the paper; does not count toward the page limit."}
- LLM policy: Describe LLM/agent use in the experimental setup if it is an important, original or non-standard component; editing/spell-check/basic code assistance need not be documented; LLMs cannot be authors; prompt injection prohibited.
- Supplementary: Technical appendices after references in the same PDF (no page limit); one anonymized ZIP up to 100 MB for code/data/videos; same deadline as the paper.
- Dual submission: No concurrent archival submission; non-archival workshops allowed; violations desk-rejected.
- Template: neurips_2026.sty (LaTeX only; Word template discontinued) (https://media.neurips.cc/Conferences/NeurIPS2026/Formatting_Instructions_For_NeurIPS_2026.zip)
- Captions: Style file: figure number and caption after the figure; table title before the table; captions lower case except first word and proper nouns; no vertical rules (booktabs). 'Figure N:'/'Table N:' observed.

### Reference style

- Style: Free choice, consistent (natbib loaded by default)
- Renderer: NeurIPS prescribes no style; PaperFactory uses the renderer `cvf` (the numbered natbib form with full given names seen in sampled NeurIPS 2025 papers). Only Schmidhuber 1992 is stored: Batzner et al. 2022 and Bannwarth et al. 2019 print their journals in lower case ("Nature communications", "Journal of chemical theory and computation"), which the other renderers' parsers do not read as journals, so they cannot survive the cross-style round trips.
- Examples source: [4] from 'Blending Complementary Memory Systems in Hybrid Quadratic-Linear Transformers' (https://proceedings.neurips.cc/paper_files/paper/2025/file/009e57699fe159424167f3693453e5dd-Paper-Conference.pdf); [7],[3] from 'E2Former' (https://proceedings.neurips.cc/paper_files/paper/2025/file/21f7b745f73ce0d1f9bcea7f40b1388e-Paper-Conference.pdf). One sampled NeurIPS 2025 paper printed 'doi: 10.1017/S0263574799271172' for 'Robot learning' (Robotica 1999) but Crossref resolves that DOI to a book review - printed DOIs need verify-refs too.

Crossref checks:

- nips_schmid: https://doi.org/10.1162/neco.1992.4.1.131 (api.crossref.org/works/10.1162/neco.1992.4.1.131 returned 200 on 2026-12-18)
- nips_batzner: https://doi.org/10.1038/s41467-022-29939-5 (api.crossref.org/works/10.1038/s41467-022-29939-5 returned 200 on 2026-12-18)
- nips_bannwarth: https://doi.org/10.1021/acs.jctc.8b01176 (api.crossref.org/works/10.1021/acs.jctc.8b01176 returned 200 on 2026-12-18)

### Accepted-paper statistics (min_* values)

- Sample: 8 NeurIPS 2025 main-track papers from https://proceedings.neurips.cc/paper_files/paper/2025/vol38-main-conference.
- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest 'Figure N'/'Table N' caption number before References; references = numbered labels, or year-pattern count for author-year lists (approximate).
- Sampled 8 NeurIPS 2025 main-track papers: 3,881-5,501 words before References (median 4,420, p25 4,268), extracted-PDF count incl. captions/tables.
- Sample of 8 NeurIPS 2025 papers: figures 0-6 (median 3.5; theory papers have none), tables 0-4 (median 2), references 9-113 (median 65). Values are floors for an empirical application paper.
- Proposed: min_body_words 3500, min_figures 3, min_tables 2, min_references 30.

### Open questions

- camera_ready: Handbook grants one extra content page (10) but another sentence mentions combining 'All 10 pages'; treat 10 as the camera-ready content limit.
- reference_style: No mandated style; PaperFactory should pick one consistent style per paper.

## `icml` — International Conference on Machine Learning (ICML)

Added 2026-12-18; checked 2026-12-22.

### Update 2026-12-22

This replaces the older values below where they differ.

- ICML 2027 policy post read (https://blog.icml.cc/2026/11/24/new-peer-review-policies-for-icml-2027/): AI disclosure statement mandatory, submission quotas and reciprocal reviewing, dates (abstract 2027-01-14, paper 2027-01-22). Fee post read (https://blog.icml.cc/2026/12/15/introducing-icml-submission-fees/): USD 20 per paper.
- icml.cc returned HTTP 503 or reset the connection, so the 2027 call, author instructions, author AI policy and style files were not read. The page limits, template and formatting are still ICML 2026 values; a search excerpt of the 2027 call also gives 8 pages. The placement and length of the AI disclosure statement are unconfirmed.

### KIISE grade

- S (최우수), list no. 2024-S-025, field AI / ML — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://icml.cc/Conferences/2026/CallForPapers
- author_instructions_url: https://icml.cc/Conferences/2026/AuthorInstructions
- kit_url: https://media.icml.cc/Conferences/ICML2026/Styles/icml2026.zip

### Values and where they come from

- Page limit: 8 — 8 pages for the main paper; unlimited pages for references, the impact statement and appendices; single file, total size max 10 MB (example paper). Non-conforming papers are rejected without review. Reviewers need not read beyond page 8.
- Camera-ready: 9
- Abstract: Abstract one paragraph, 'ideally between 4–6 sentences' (example paper); no word limit.
- Review: Double-blind; preprints allowed but must not be advertised as ICML submissions
- Checklist: null
- LLM policy: Generative AI allowed for writing/research; authors fully responsible; LLMs cannot be authors; prompt injection -> desk rejection; notable AI use encouraged to be explained in the methodology.
- Supplementary: Appendix in the same single PDF after references; no separate supplementary deadline.
- Dual submission: No identical/substantially similar published, accepted or parallel submissions; non-archival workshops allowed.
- Template: icml2026.sty / icml2026.bst (https://media.icml.cc/Conferences/ICML2026/Styles/icml2026.zip)
- Captions: Example paper: 'Place figure captions under the figure ... Place table captions over the table.' 'Figure N.' dominant in ICML 2026 PDFs (193 vs 15 'Figure N:').

### Reference style

- Style: ICML author-year (natbib, icml2026.bst)
- Renderer: The renderer `icml` (added 2026-12-18) prints "Surname, I. I., Surname, I., and Surname, I." ("A and B" for two), the year at the end and "Journal, V(N):a–b, YEAR.". It reproduces Downs and Vogel 1993 and Hao et al. 2021 verbatim. Runge et al. 2019 (21 authors) is not stored: APA's 20-author truncation drops its last author in the cross-style round trips.
- Examples source: First two from 'Causal Feature Learning via Generalized Rayleigh Quotients' (https://raw.githubusercontent.com/mlresearch/v306/main/assets/cao26t/cao26t.pdf); third from https://raw.githubusercontent.com/mlresearch/v306/main/assets/balik26a/balik26a.pdf (ICML 2026, PMLR 306). Journal italic (PDF fonts). Crossref pages for Hao et al. are '3573-3587.e29'.

Crossref checks:

- icml_downs: https://doi.org/10.1016/0098-1354(93)80018-i (api.crossref.org/works/10.1016/0098-1354(93)80018-i returned 200 on 2026-12-18)
- icml_runge: https://doi.org/10.1038/s41467-019-10105-3 (api.crossref.org/works/10.1038/s41467-019-10105-3 returned 200 on 2026-12-18)
- icml_hao: https://doi.org/10.1016/j.cell.2021.04.048 (api.crossref.org/works/10.1016/j.cell.2021.04.048 returned 200 on 2026-12-18)

### Accepted-paper statistics (min_* values)

- Sample: 8 ICML 2026 papers from PMLR vol. 306 (https://proceedings.mlr.press/v306/).
- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest 'Figure N'/'Table N' caption number before References; references = numbered labels, or year-pattern count for author-year lists (approximate).
- Sampled 8 ICML 2026 PMLR papers: 4,345-6,413 words before References (median 5,321, p25 4,723), extracted-PDF count incl. captions/tables.
- Sample of 8 ICML 2026 papers: figures 1-6 (median 5), tables 0-8 (median 1), references 35-88 (median 45).
- Proposed: min_body_words 4000, min_figures 3, min_tables 1, min_references 30.

### Open questions

- icml_2027: ICML 2027 call not checked/available; values are ICML 2026.
- numbered_refs: One of 8 sampled papers used [n] numbering; whether the program chairs enforce author-year is not stated.

## `iclr` — International Conference on Learning Representations (ICLR)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-024, field AI / ML — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://iclr.cc/Conferences/2027/AuthorGuidelines
- cfp_url: https://iclr.cc/Conferences/2027/CallForPapers
- ai_policy_url: https://iclr.cc/Conferences/2027/AIPolicyForAuthors
- kit_url: https://media.iclr.cc/Conferences/ICLR2027/iclr-2027-style-files.zip

### Values and where they come from

- Page limit: 9 — Main text 9 pages or fewer at submission (strict); references, appendices, AI use statement, optional ethics/reproducibility statements and acknowledgements do not count. Exceeding the limit -> desk rejection.
- Camera-ready: 10
- Abstract: Abstract limited to one paragraph (style); no word limit stated.
- Review: Double-blind; reviews and accepted papers public on OpenReview
- Checklist: null
- LLM policy: ICLR 2027 AI Policy for Authors: mandatory in-paper disclosure section (template boilerplate) plus disclosure in the submission form; required disclosure covers synthetic data generation, mathematical claims, method implementation and result interpretation; LLM-produced falsehoods/plagiarism may lead to desk rejection.
- Supplementary: Appendix after references in the main PDF or as a separate file; code may be uploaded; same deadline as the paper.
- Dual submission: No identical/substantially similar published or parallel submissions; arXiv and workshops allowed.
- Template: iclr2027_conference.sty / iclr2027_conference.bst (https://media.iclr.cc/Conferences/ICLR2027/iclr-2027-style-files.zip)
- Captions: Style file: figure number and caption after the figure; table title above. 'Figure N:' (160) and 'Table N:' (147) in sampled papers.

### Reference style

- Style: ICLR natbib author-year (iclr2027_conference.bst)
- Renderer: The renderer `iclr` (added 2026-12-18) prints an unnumbered alphabetical list with full given names, "Journal, V(N):a–b, YEAR." and "In Booktitle, pp. a–b, YEAR.". It reproduces the stored entries verbatim.
- Examples source: From ICLR 2026 camera-ready copies on arXiv headed 'Published as a conference paper at ICLR 2026' (OpenReview blocked automated access): arXiv 2603.18426 (Motetti), 2507.11818 (Axelrod), 2507.04832 (Dauparas). Journal italic (PDF fonts).

Crossref checks:

- iclr_motetti: https://doi.org/10.1109/tc.2024.3449084 (api.crossref.org/works/10.1109/tc.2024.3449084 returned 200 on 2026-12-18)
- iclr_axelrod: https://doi.org/10.1038/s41597-022-01288-4 (api.crossref.org/works/10.1038/s41597-022-01288-4 returned 200 on 2026-12-18)
- iclr_dauparas: https://doi.org/10.1126/science.add2187 (api.crossref.org/works/10.1126/science.add2187 returned 200 on 2026-12-18)

### Accepted-paper statistics (min_* values)

- Sample: 14 ICLR 2026 papers: arXiv copies whose first page reads 'Published as a conference paper at ICLR 2026' (OpenReview API returned a challenge/403).
- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest 'Figure N'/'Table N' caption number before References; references = numbered labels, or year-pattern count for author-year lists (approximate).
- Sampled 14 ICLR 2026 papers (arXiv camera-ready copies, 10-page limit): 4,316-6,190 words before References (median 5,033, p25 4,694), extracted-PDF count incl. captions/tables.
- Sample of 14 ICLR 2026 papers: figures 4-14 (median 6.5), tables 1-9 (median 3), references 38-119 (median 72).
- Proposed: min_body_words 4000, min_figures 4, min_tables 2, min_references 35.

### Open questions

- samples: Accepted-paper statistics come from arXiv copies of ICLR 2026 papers, not OpenReview originals.

## `aaai` — AAAI Conference on Artificial Intelligence (AAAI)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-001, field AI / ML — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://aaai.org/conference/aaai/aaai-27/submission-instructions/
- cfp_url: https://aaai.org/conference/aaai/aaai-27/main-technical-track-call/
- policy_url: https://aaai.org/conference/aaai/aaai-27/policies-aaai-27-authors/
- kit_url: https://aaai.org/authorkit27/

### Values and where they come from

- Page limit: 7 — Up to 9 pages total, pages 8-9 reserved exclusively for references, i.e. 7 pages of content (ethics statement included). Reproducibility checklist uploaded separately. Code/data and technical supplement are separate uploads.
- Camera-ready: None
- Abstract: No word limit; 'Do not include references in your abstract' (kit).
- Review: Double-blind (two-phase; one non-decisional AI-generated review in Phase 1)
- Checklist: {"name": "AAAI Reproducibility Checklist", "url": "https://aaai.org/authorkit27/", "mandatory": true, "note": "ReproducibilityChecklist.tex in the author kit; completed and uploaded separately at paper submission. Promises to release after acceptance do not count as evidence."}
- LLM policy: 'Authors may judiciously use generative AI tools, such as large language models and image generators' but remain fully responsible; AI systems cannot be authors.
- Supplementary: Technical supplement, multimedia archive, code and data archive; due 2026-07-31; reviewers not required to read; anything critical must be in the main paper.
- Dual submission: No papers under review/accepted/published at another archival venue; no simultaneous overlapping submissions; max 10 submissions per author.
- Template: AAAI-27 Author Kit (aaai2027.sty, aaai2027.bst; Word templates available) (https://aaai.org/authorkit27/)
- Captions: Kit: figure caption 'under the illustration'; table caption 'must appear under (not above) the table'; 10-pt roman, colon label separator. 'Figure N:'/'Table N:' observed.

### Reference style

- Style: AAAI author-year (aaai2027.bst)
- Renderer: The renderer `aaai` (added 2026-12-18) prints "Surname, I.; Surname, I.; and Surname, I. YEAR. Title. Journal, V(N): a–b." on an unnumbered alphabetical list. It reproduces Cheng et al. 2025 verbatim. Not stored: Yan et al. 2023 (journal printed in lower case, "Nature communications") and Fan et al. 2025c (the year suffix does not survive numbered styles).
- Examples source: First two from 'Transferring Causal Driving Patterns for Generalizable Traffic Simulation' (AAAI-26, https://ojs.aaai.org/index.php/AAAI/article/view/36970); third from 'Directing Uncertainty-Aware Information Flow for Robust Diffusion Prediction' (https://ojs.aaai.org/index.php/AAAI/article/view/37000). Journal italic (PDF fonts).

Crossref checks:

- aaai_yan: https://doi.org/10.1038/s41467-023-37677-5 (api.crossref.org/works/10.1038/s41467-023-37677-5 returned 200 on 2026-12-18)
- aaai_fan: https://doi.org/10.1109/tits.2024.3520589 (api.crossref.org/works/10.1109/tits.2024.3520589 returned 200 on 2026-12-18)
- aaai_cheng: https://doi.org/10.1109/tkde.2025.3568289 (api.crossref.org/works/10.1109/tkde.2025.3568289 returned 200 on 2026-12-18)

### Accepted-paper statistics (min_* values)

- Sample: 8 AAAI-26 papers from https://ojs.aaai.org/index.php/AAAI/issue/view/683.
- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest 'Figure N'/'Table N' caption number before References; references = numbered labels, or year-pattern count for author-year lists (approximate).
- Sampled 8 AAAI-26 papers (OJS): 4,028-5,209 words before References (median 4,430, p25 4,201), extracted-PDF count incl. captions/tables.
- Sample of 8 AAAI-26 papers: figures 3-8 (median 4), tables 2-4 (median 3), references 14-58 (median 22.5; references are capped at 2 pages).
- Proposed: min_body_words 3500, min_figures 3, min_tables 2, min_references 15.

### Open questions

- camera_ready: Camera-ready page limit and extra-page charges for AAAI-27 not stated on the pages read.
- abstract_limit: No abstract word limit stated.

## `kdd` — ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-032, field CS / DM — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://kdd2027.kdd.org/research-track-call-for-papers/
- acm_ai_policy_url: https://www.acm.org/publications/policies/new-acm-policy-on-authorship

### Values and where they come from

- Page limit: 8 — Up to 8 content pages, followed by references and an optional appendix with no page limit (submission). Resubmissions add a 1-page summary of changes as page 1 (not counted).
- Camera-ready: 9
- Abstract: No abstract word limit; placeholder abstracts forbidden.
- Review: Double-blind; OpenReview; accepted papers' reviews become public
- Checklist: null
- LLM policy: Generative AI use must follow the ACM Policy on Authorship (disclose use of generative AI tools in the acknowledgments or elsewhere in the work; AI tools cannot be authors).
- Supplementary: Only the appendix inside the single PDF; no separate supplementary upload.
- Dual submission: No work under review/accepted/published at venues with proceedings; preprints allowed (anonymized, need not cite); rejected-after-review papers may not be resubmitted to the next cycle.
- Template: ACM acmart (sigconf), Word Interim Template allowed (https://www.acm.org/publications/proceedings-template)
- Captions: acmart sigconf convention (table captions above, figure captions below); 'Figure N:'/'Table N:' observed in KDD '26 papers.

### Reference style

- Style: ACM-Reference-Format (acmart): numbered
- Renderer: The renderer `acm` (added 2026-12-18) prints "[n] Firstname Surname and Firstname Surname. YEAR. Title. Journal V, N (YEAR), a–b." and "In Booktitle. Publisher, Place, a–b." for proceedings, with the DOI URL when stored. It reproduces Hu et al. 2024 and Huang et al. 2024 verbatim. Not stored: Lim et al. 2021 (journal printed in lower case, "International journal of forecasting").
- Examples source: From 'CEDAR: Controlled and Event-Driven Demand Forecasting via Residual Decomposition' (KDD '26, Jeju), arXiv 2608.25871 (acmart output; the ACM DL version may add DOI URLs). ACM DL was not fetched.

Crossref checks:

- kdd_hu: https://doi.org/10.1109/tpami.2024.3408271 (api.crossref.org/works/10.1109/tpami.2024.3408271 returned 200 on 2026-12-18)
- kdd_lim: https://doi.org/10.1016/j.ijforecast.2021.03.012 (api.crossref.org/works/10.1016/j.ijforecast.2021.03.012 returned 200 on 2026-12-18)
- kdd_huang: https://doi.org/10.1109/tpami.2024.3364844 (api.crossref.org/works/10.1109/tpami.2024.3364844 returned 200 on 2026-12-18)

### Accepted-paper statistics (min_* values)

- Sample: 4 KDD 2026 papers (arXiv copies with the KDD '26 acmart footer).
- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest 'Figure N'/'Table N' caption number before References; references = numbered labels, or year-pattern count for author-year lists (approximate).
- Sampled 4 KDD 2026 papers (arXiv copies in acmart format): 3,568-5,969 words before References (median 5,460). Small sample; 4,000 is a conservative floor for 8-9 content pages.
- Sample of 4 KDD 2026 papers: figures 3-6 (median 4), tables 3 each, references 22-49 (median 37.5).
- Proposed: min_body_words 4000, min_figures 3, min_tables 2, min_references 25.

### Open questions

- acm_policy_text: ACM authorship policy wording not re-read on this date.
- ads_track: Applied Data Science track rules (often a better fit for civil-engineering applications) not checked.
- sample_size: Only 4 KDD '26 papers sampled (arXiv).

## `acl` — Annual Meeting of the Association for Computational Linguistics (ACL 2027 cycle)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-002, field AI / NLP — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- https://2027.aclweb.org/calls/main/ (second call, 2026-12-10)
- https://2027.aclweb.org/
- https://aclrollingreview.org/cfp
- https://aclrollingreview.org/dates
- https://acl-org.github.io/ACLPUB/formatting.html
- https://aclrollingreview.org/responsibleNLPresearch
- https://www.aclweb.org/adminwiki/index.php/ACL_Policy_on_Publication_Ethics#Guidelines_for_Generative_Assistance_in_Authorship (linked from the ARR CFP; the adminwiki page itself returned an empty body)

### Values and where they come from

- Page limit: 8 (long; short 4) — Long papers: up to 8 pages of content (figures and tables included) plus unlimited pages for Limitations, optional Ethical considerations, references and appendices. Short papers: 4 pages. Over-length or missing Limitations section = desk rejection.
- Camera-ready: 9 (long) / 5 (short), from the call for papers.
- Abstract: ACLPUB formatting guidelines: the abstract 'should be no longer than 200 words', plain text without markup.
- Review: Double-blind (two-way anonymized) through ACL Rolling Review (ARR) on OpenReview, then commitment of the reviewed paper to the conference
- Checklist: {'name': 'Responsible NLP Research Checklist', 'url': 'https://aclrollingreview.org/responsibleNLPresearch', 'mandatory': True, 'note': 'Answered in the ARR submission form, not as a paper section.'} — Completed as part of the ARR submission form (since February 2024; now a separate form due 48 h after the submission deadline), not as a section of the paper; answers point to paper sections. Incorrect or incomplete checklists can lead to desk rejection. PaperFactory's checklist gate looks for a section with this name, which ARR does not require; the stored checklist object makes that an advisory item only.
- AI policy (ai_policy, so the generative-AI declaration is critical): ARR/ACL Policy on AI Writing Assistance: generative AI tools do not qualify for authorship; their use for writing or coding, and its scope, must be disclosed in the Responsible NLP Checklist, with details in the Acknowledgements section (coding assistance may also be described in README files). Purely linguistic polishing, spell/grammar checking and predictive keyboards need no disclosure; automatically generated low-novelty text must be marked and checked; authors are fully responsible for correctness; prompt injections lead to desk rejection.
- Supplementary: Appendices after the references (same two-column format) and separate supplementary material (software, data) are allowed but optional for reviewers; the paper must be self-contained; supplementary material must be anonymized.
- Dual submission: ARR precludes papers under review at a journal or another conference/workshop and anything submitted elsewhere during the ARR review period; commitment counts as being under review; concurrent related submissions by overlapping authors must cite each other and be uploaded anonymized as supplementary material; non-anonymous preprints allowed (no anonymity period since 2024-02-15).
- Sustainable reviewing: From the October 2026 ARR cycle, submissions are guaranteed review only with a qualified service contributor (max 2 submissions each); caps of 20 submissions per author and 5 as first author; all authors need OpenReview profiles with ORCID.
- Deadlines: {"arr_submission": "2027-01-04", "reviewer_registration_all_authors": "2027-01-06", "author_response": "2027-02-14 to 2027-02-18", "reviews_released": "2027-03-09", "commitment": "2027-03-15", "notification": "2027-05-07", "camera_ready": "2027-05-21", "main_conference": "2027-08-20 to 2027-08-22"}
- Template and formatting: *ACL style files (LaTeX acl.sty / acl_natbib.bst, or the Word template); modification not allowed (https://github.com/acl-org/acl-style-files); From the ACLPUB formatting guidelines: A4 (21 x 29.7 cm), margins 2.5 cm each side, column width 7.7 cm, gap 0.6 cm; Times Roman (Times New Roman or Computer Modern Roman if unavailable); title 15 pt bold, section titles 12 pt bold, text 11 pt single-spaced, captions/abstract/bibliography 10 pt, footnotes 9 pt.
- Captions: ACLPUB formatting guidelines: 'Figure 1: Caption of the Figure.' and 'Table 1: Caption of the Table.'; 'Captions should be placed below figures/tables, in 10 point roman type.' Figures and tables must be at least one column wide (no wrapped text); vector graphics preferred; grayscale readability strongly encouraged. Many published papers still place table captions above tables.

### Reference style

- Bundled renderer: `acl`. Set 2026-12-18; the research notes below describe the gap it closes. Renderer `acl`. acl_natbib.bst prints 'and N others' for a truncated BibTeX author list; PaperFactory stores this as 'et al.', so such entries are not reproduced verbatim. Dropped the Singhal et al. 2025 entry (10.1038/s41591-024-03423-7): its 'and 1 others' author tail is stored as 'et al.' and cannot be reproduced verbatim.

- Style: ACL Anthology natbib (acl_natbib.bst): author-year, alphabetical
- Renderer: none (null). Gap: No existing renderer prints the ACL Anthology natbib form (acl_natbib.bst). Needed: unnumbered, alphabetical by first author; full given names ('Jeff Johnson, Matthijs Douze, and Hervé Jégou'), ' and ' between two authors and ', and ' before the last of three or more; the year (with a/b suffix) right after the authors ('. 2021. '); title in sentence case as written; journal articles 'Journal, Volume(Issue):pages.' with the journal in italics; proceedings 'In Proceedings of ..., pages a–b, Place. Publisher.'; arXiv 'Preprint, arXiv:NNNN.NNNNN.'; truncated author lists print 'et al.' or 'and N others' as BibTeX gives them. Nearest renderers: 'iclr'/'cvf' print the same names and 'Journal, V(N):pages' but put the year last; 'acm' puts the year after the authors but prints 'Journal V, N (YEAR), pages' and a [n] label. A new renderer could be 'iclr' with the year moved after the authors.
- Examples source: From 'ProMed: Shapley Information Gain Guided Reinforcement Learning for Proactive Medical LLMs' (ACL 2026, https://aclanthology.org/2026.acl-long.1500.pdf); line breaks joined. The Singhal entry shows acl_natbib's 'and 1 others' for a truncated BibTeX author list. Not stored: Kaelbling et al. 1996 (journal printed in lower case, 'Journal of artificial intelligence research').

Crossref checks (api.crossref.org/works/<doi>, 2026-12-18):

- https://doi.org/10.1093/jamia/ocae045: 200; Wu et al., JAMIA 31(9):1833-1843, issued 2024
- https://doi.org/10.1038/s41591-024-03423-7: 200 (after one 429 retry); Singhal et al., Nature Medicine 31(3):943-950, print 2025-03

### Accepted-paper statistics (min_* values)

- Sampled 4 ACL 2026 long papers (ACL Anthology): 4,704-6,439 words before References (median 5,740). 4,000 is a conservative floor for 8 content pages plus Limitations.
- Sample of 4 ACL 2026 long papers: 2026.acl-long.150, .800, .1500, .2100 (https://aclanthology.org/2026.acl-long.150.pdf etc.): figures 8/5/4/3, tables 0/6/4/5 (2026.acl-long.150 has its two tables only in the appendix), references 62/40/53/44. pdftotext (raw) of ACL Anthology PDFs; words = alphabetic tokens before the first 'References' heading (includes title, abstract, captions and table text; in two-column output pdftotext can place the end of the conclusion/Limitations after the heading, so counts are slightly low); figures/tables = highest 'Figure N:'/'Table N:' number before References (appendix figures excluded); references = entries matching '. YYYY. ' before the appendix (approximate).
- Proposed: min_body_words 4000, min_figures 3, min_tables 1, min_references 35.

### Open questions

- renderer: No renderer reproduces the ACL natbib layout (see references.renderer_gap); renderer is null until one is added.
- checklist_gate: The Responsible NLP checklist is a submission-form item, not a paper section; the PaperFactory checklist gate (section with that name) would misfire if checklist is kept.
- acl_ethics_page: The ACL Policy on Publication Ethics page (aclweb.org adminwiki) returned an empty page from this environment; the AI policy text is taken from the ARR call for papers, which quotes it.
- caption_position: The formatting guidelines put table captions below tables, but many published papers put them above; stored as below per the rule.
- sample_size: Only 4 ACL 2026 long papers sampled.

## `emnlp` — Conference on Empirical Methods in Natural Language Processing (EMNLP 2026 cycle; 2027 not yet posted)

Added 2026-12-18; checked 2026-12-22.

### Update 2026-12-22

This replaces the older values below where they differ.

- EMNLP 2027 home page read (https://2027.emnlp.org/): ARR submission 2027-04-05, conference 2027-11-02 to 11-07, other dates TBA. The call 'will be announced soon', so the rules are still EMNLP 2026 and ARR.

### KIISE grade

- S (최우수), list no. 2024-S-014, field AI / NLP — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- https://2026.emnlp.org/calls/main_conference_papers/
- https://2026.emnlp.org/paper-integrity-policy/
- https://2026.emnlp.org/
- https://aclrollingreview.org/cfp
- https://aclrollingreview.org/dates
- https://acl-org.github.io/ACLPUB/formatting.html
- https://aclrollingreview.org/responsibleNLPresearch
- https://www.aclweb.org/adminwiki/index.php/ACL_Policy_on_Publication_Ethics#Guidelines_for_Generative_Assistance_in_Authorship (linked from the ARR CFP; the adminwiki page itself returned an empty body)

### Values and where they come from

- Page limit: 8 (long; short 4) — Long papers: up to 8 pages of content (figures and tables included) plus unlimited pages for Limitations, optional Ethical considerations, references and appendices. Short papers: 4 pages. Over-length or missing Limitations section = desk rejection.
- Camera-ready: 9 (long) / 5 (short), from the call for papers.
- Abstract: ACLPUB formatting guidelines: the abstract 'should be no longer than 200 words', plain text without markup.
- Review: Double-blind (two-way anonymized) through ACL Rolling Review (ARR) on OpenReview, then commitment of the reviewed paper to the conference
- Checklist: {'name': 'Responsible NLP Research Checklist', 'url': 'https://aclrollingreview.org/responsibleNLPresearch', 'mandatory': True, 'note': 'Answered in the ARR submission form, not as a paper section.'} — Completed as part of the ARR submission form (since February 2024; now a separate form due 48 h after the submission deadline), not as a section of the paper; answers point to paper sections. Incorrect or incomplete checklists can lead to desk rejection. PaperFactory's checklist gate looks for a section with this name, which ARR does not require; the stored checklist object makes that an advisory item only.
- AI policy (ai_policy, so the generative-AI declaration is critical): ARR/ACL Policy on AI Writing Assistance: generative AI tools do not qualify for authorship; their use for writing or coding, and its scope, must be disclosed in the Responsible NLP Checklist, with details in the Acknowledgements section (coding assistance may also be described in README files). Purely linguistic polishing, spell/grammar checking and predictive keyboards need no disclosure; automatically generated low-novelty text must be marked and checked; authors are fully responsible for correctness; prompt injections lead to desk rejection.
- Supplementary: Appendices after the references (same two-column format) and separate supplementary material (software, data) are allowed but optional for reviewers; the paper must be self-contained; supplementary material must be anonymized.
- Dual submission: ARR precludes papers under review at a journal or another conference/workshop and anything submitted elsewhere during the ARR review period; commitment counts as being under review; concurrent related submissions by overlapping authors must cite each other and be uploaded anonymized as supplementary material; non-anonymous preprints allowed (no anonymity period since 2024-02-15).
- Sustainable reviewing: From the October 2026 ARR cycle, submissions are guaranteed review only with a qualified service contributor (max 2 submissions each); caps of 20 submissions per author and 5 as first author; all authors need OpenReview profiles with ORCID.
- Deadlines: {"arr_submission": "2026-05-25", "reviewer_registration_all_authors": "2026-05-27", "author_response": "2026-07-07 to 2026-07-13", "meta_reviews_released": "2026-07-30", "commitment": "2026-08-02", "notification": "2026-08-20", "camera_ready": "2026-08-30", "main_conference": "2026-10-24 to 2026-10-29"}
- Template and formatting: *ACL style files (LaTeX acl.sty / acl_natbib.bst, or the Word template); modification not allowed (https://github.com/acl-org/acl-style-files); From the ACLPUB formatting guidelines: A4 (21 x 29.7 cm), margins 2.5 cm each side, column width 7.7 cm, gap 0.6 cm; Times Roman (Times New Roman or Computer Modern Roman if unavailable); title 15 pt bold, section titles 12 pt bold, text 11 pt single-spaced, captions/abstract/bibliography 10 pt, footnotes 9 pt.
- Captions: ACLPUB formatting guidelines: 'Figure 1: Caption of the Figure.' and 'Table 1: Caption of the Table.'; 'Captions should be placed below figures/tables, in 10 point roman type.' Figures and tables must be at least one column wide (no wrapped text); vector graphics preferred; grayscale readability strongly encouraged. Many published papers still place table captions above tables.
- Paper integrity: EMNLP 2026 Paper Integrity Policy: GPTZero reference classification is applied to every bibliography entry; papers with any unverifiable reference may be desk rejected and all authors may be barred from committing to EMNLP 2026 and 2027; thinly sliced concurrent submissions must cite each other.

### Reference style

- Bundled renderer: `acl`. Set 2026-12-18; the research notes below describe the gap it closes. Renderer `acl`. acl_natbib.bst prints 'and N others' for a truncated BibTeX author list; PaperFactory stores this as 'et al.', so such entries are not reproduced verbatim.

- Style: ACL Anthology natbib (acl_natbib.bst): author-year, alphabetical
- Renderer: none (null). Gap: No existing renderer prints the ACL Anthology natbib form (acl_natbib.bst). Needed: unnumbered, alphabetical by first author; full given names ('Jeff Johnson, Matthijs Douze, and Hervé Jégou'), ' and ' between two authors and ', and ' before the last of three or more; the year (with a/b suffix) right after the authors ('. 2021. '); title in sentence case as written; journal articles 'Journal, Volume(Issue):pages.' with the journal in italics; proceedings 'In Proceedings of ..., pages a–b, Place. Publisher.'; arXiv 'Preprint, arXiv:NNNN.NNNNN.'; truncated author lists print 'et al.' or 'and N others' as BibTeX gives them. Nearest renderers: 'iclr'/'cvf' print the same names and 'Journal, V(N):pages' but put the year last; 'acm' puts the year after the authors but prints 'Journal V, N (YEAR), pages' and a [n] label. A new renderer could be 'iclr' with the year moved after the authors.
- Examples source: Johnson et al. from 'SAGA: Structured Applicability-Guided Alignment for Conversational Legal Retrieval' (https://aclanthology.org/2026.emnlp-main.702.pdf); Guo et al. from https://aclanthology.org/2026.emnlp-main.2004.pdf; line breaks joined. Crossref 'issued' for the Johnson DOI is 2021-07 (online-first 2019), matching the printed 2021. Not stored: Allcott and Gentzkow 2017 (journal printed in lower case, 'Journal of economic perspectives').

Crossref checks (api.crossref.org/works/<doi>, 2026-12-18):

- https://doi.org/10.1109/tbdata.2019.2921572: 200 (after one 429 retry); Johnson et al., IEEE Trans. Big Data 7(3):535-547, issued 2021-07
- https://doi.org/10.1038/s41586-025-09422-z: 200; Guo et al., Nature 645(8081):633-638, 2025

### Accepted-paper statistics (min_* values)

- Sampled 4 EMNLP 2026 main-conference papers (ACL Anthology, long-paper length): 4,409-4,967 words before References (median 4,966). 4,000 is a conservative floor.
- Sample of 4 EMNLP 2026 papers: 2026.emnlp-main.101, .702, .1303, .2004 (https://aclanthology.org/2026.emnlp-main.101.pdf etc.): figures 8/4/2/4, tables 5/4/4/2, references 51/28/38/44. EMNLP main IDs mix long and short papers; all four are long-paper length. pdftotext (raw) of ACL Anthology PDFs; words = alphabetic tokens before the first 'References' heading (includes title, abstract, captions and table text; in two-column output pdftotext can place the end of the conclusion/Limitations after the heading, so counts are slightly low); figures/tables = highest 'Figure N:'/'Table N:' number before References (appendix figures excluded); references = entries matching '. YYYY. ' before the appendix (approximate).
- Proposed: min_body_words 4000, min_figures 2, min_tables 2, min_references 25.

### Open questions

- renderer: No renderer reproduces the ACL natbib layout (see references.renderer_gap); renderer is null until one is added.
- emnlp_2027: EMNLP 2027 call not yet posted; values are from the EMNLP 2026 call and the current ARR rules (sustainable reviewing from October 2026 postdates EMNLP 2026).
- checklist_gate: The Responsible NLP checklist is a submission-form item, not a paper section; the PaperFactory checklist gate would misfire if checklist is kept.
- caption_position: Table captions stored as below per the ACLPUB rule; many published papers put them above.
- sample_size: Only 4 EMNLP 2026 papers sampled.

## `naacl` — Conference of the North American Chapter of the ACL (NAACL 2027 cycle)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-038, field AI / NLP — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- https://2027.naacl.org/calls/main_conference_papers/
- https://2027.naacl.org/
- https://aclrollingreview.org/cfp
- https://aclrollingreview.org/dates
- https://acl-org.github.io/ACLPUB/formatting.html
- https://aclrollingreview.org/responsibleNLPresearch
- https://www.aclweb.org/adminwiki/index.php/ACL_Policy_on_Publication_Ethics#Guidelines_for_Generative_Assistance_in_Authorship (linked from the ARR CFP; the adminwiki page itself returned an empty body)

### Values and where they come from

- Page limit: 8 (long; short 4) — Long papers: up to 8 pages of content (figures and tables included) plus unlimited pages for Limitations, optional Ethical considerations, references and appendices. Short papers: 4 pages. Over-length or missing Limitations section = desk rejection.
- Camera-ready: 9 (long) / 5 (short), from the call for papers.
- Abstract: ACLPUB formatting guidelines: the abstract 'should be no longer than 200 words', plain text without markup.
- Review: Double-blind (two-way anonymized) through ACL Rolling Review (ARR) on OpenReview, then commitment of the reviewed paper to the conference
- Checklist: {'name': 'Responsible NLP Research Checklist', 'url': 'https://aclrollingreview.org/responsibleNLPresearch', 'mandatory': True, 'note': 'Answered in the ARR submission form, not as a paper section.'} — Completed as part of the ARR submission form (since February 2024; now a separate form due 48 h after the submission deadline), not as a section of the paper; answers point to paper sections. Incorrect or incomplete checklists can lead to desk rejection. PaperFactory's checklist gate looks for a section with this name, which ARR does not require; the stored checklist object makes that an advisory item only.
- AI policy (ai_policy, so the generative-AI declaration is critical): ARR/ACL Policy on AI Writing Assistance: generative AI tools do not qualify for authorship; their use for writing or coding, and its scope, must be disclosed in the Responsible NLP Checklist, with details in the Acknowledgements section (coding assistance may also be described in README files). Purely linguistic polishing, spell/grammar checking and predictive keyboards need no disclosure; automatically generated low-novelty text must be marked and checked; authors are fully responsible for correctness; prompt injections lead to desk rejection.
- Supplementary: Appendices after the references (same two-column format) and separate supplementary material (software, data) are allowed but optional for reviewers; the paper must be self-contained; supplementary material must be anonymized.
- Dual submission: ARR precludes papers under review at a journal or another conference/workshop and anything submitted elsewhere during the ARR review period; commitment counts as being under review; concurrent related submissions by overlapping authors must cite each other and be uploaded anonymized as supplementary material; non-anonymous preprints allowed (no anonymity period since 2024-02-15).
- Sustainable reviewing: From the October 2026 ARR cycle, submissions are guaranteed review only with a qualified service contributor (max 2 submissions each); caps of 20 submissions per author and 5 as first author; all authors need OpenReview profiles with ORCID.
- Deadlines: {"arr_submission": "2026-10-12", "reviewer_registration_all_authors": "2026-10-12", "meta_reviews_released": "2026-12-18", "commitment": "2026-12-23", "notification": "2027-02-10", "camera_ready": "2027-03-03", "main_conference": "2027-06-01 to 2027-06-05"}
- Template and formatting: *ACL style files (LaTeX acl.sty / acl_natbib.bst, or the Word template); modification not allowed (https://github.com/acl-org/acl-style-files); From the ACLPUB formatting guidelines: A4 (21 x 29.7 cm), margins 2.5 cm each side, column width 7.7 cm, gap 0.6 cm; Times Roman (Times New Roman or Computer Modern Roman if unavailable); title 15 pt bold, section titles 12 pt bold, text 11 pt single-spaced, captions/abstract/bibliography 10 pt, footnotes 9 pt.
- Captions: ACLPUB formatting guidelines: 'Figure 1: Caption of the Figure.' and 'Table 1: Caption of the Table.'; 'Captions should be placed below figures/tables, in 10 point roman type.' Figures and tables must be at least one column wide (no wrapped text); vector graphics preferred; grayscale readability strongly encouraged. Many published papers still place table captions above tables.
- Commitment: At commitment authors choose NAACL 2027 or COLING 2027 as primary venue; dual commitment not allowed.

### Reference style

- Bundled renderer: `acl`. Set 2026-12-18; the research notes below describe the gap it closes. Renderer `acl`. acl_natbib.bst prints 'and N others' for a truncated BibTeX author list; PaperFactory stores this as 'et al.', so such entries are not reproduced verbatim.

- Style: ACL Anthology natbib (acl_natbib.bst): author-year, alphabetical
- Renderer: none (null). Gap: No existing renderer prints the ACL Anthology natbib form (acl_natbib.bst). Needed: unnumbered, alphabetical by first author; full given names ('Jeff Johnson, Matthijs Douze, and Hervé Jégou'), ' and ' between two authors and ', and ' before the last of three or more; the year (with a/b suffix) right after the authors ('. 2021. '); title in sentence case as written; journal articles 'Journal, Volume(Issue):pages.' with the journal in italics; proceedings 'In Proceedings of ..., pages a–b, Place. Publisher.'; arXiv 'Preprint, arXiv:NNNN.NNNNN.'; truncated author lists print 'et al.' or 'and N others' as BibTeX gives them. Nearest renderers: 'iclr'/'cvf' print the same names and 'Journal, V(N):pages' but put the year last; 'acm' puts the year after the authors but prints 'Journal V, N (YEAR), pages' and a [n] label. A new renderer could be 'iclr' with the year moved after the authors.
- Examples source: From 'Unmasking Implicit Bias: Evaluating Persona-Prompted LLM Responses in Power-Disparate Social Scenarios' (NAACL 2025, https://aclanthology.org/2025.naacl-long.50.pdf); line breaks joined. Crossref 'issued' for the Iyengar DOI is 2014-12 (online); published-print 2015-07 matches the printed year, so verify-refs may report a year difference. Not stored: Trivedi et al. 2022 (TACL; split by a page break in the PDF text).

Crossref checks (api.crossref.org/works/<doi>, 2026-12-18):

- https://doi.org/10.1111/0022-4537.00220: 200; Esses et al., J. Soc. Issues 57(3):389-412, 2001
- https://doi.org/10.1111/ajps.12152: 200; Iyengar and Westwood, AJPS 59(3):690-707, issued 2014-12 online, print 2015-07

### Accepted-paper statistics (min_* values)

- Sampled 3 NAACL 2025 long papers (ACL Anthology): 5,262-5,659 words before References (median 5,431). 4,500 leaves room below the sample; ACL/EMNLP use 4,000.
- Sample of 3 NAACL 2025 long papers: 2025.naacl-long.50, .300, .550 (https://aclanthology.org/2025.naacl-long.50.pdf etc.): figures 3/2/3, tables 7/6/3, references 53/38/35. pdftotext (raw) of ACL Anthology PDFs; words = alphabetic tokens before the first 'References' heading (includes title, abstract, captions and table text; in two-column output pdftotext can place the end of the conclusion/Limitations after the heading, so counts are slightly low); figures/tables = highest 'Figure N:'/'Table N:' number before References (appendix figures excluded); references = entries matching '. YYYY. ' before the appendix (approximate).
- Proposed: min_body_words 4500, min_figures 2, min_tables 2, min_references 30.

### Open questions

- renderer: No renderer reproduces the ACL natbib layout (see references.renderer_gap); renderer is null until one is added.
- sample_year: Sample from NAACL 2025 (no NAACL 2026); NAACL 2027 papers are not yet published.
- checklist_gate: The Responsible NLP checklist is a submission-form item, not a paper section; the PaperFactory checklist gate would misfire if checklist is kept.
- caption_position: Table captions stored as below per the ACLPUB rule; many published papers put them above.
- sample_size: Only 3 NAACL 2025 papers sampled.

## `ismb` — Intelligent Systems for Molecular Biology (ISMB/ECCB 2027 cycle; proceedings in Bioinformatics)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-030, field AI / Bio — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- https://easychair.org/cfp/ismbeccb2027 (read directly)
- https://www.iscb.org/ismbeccb2027/call-for-submissions/proceedings (via WebFetch; direct connections to iscb.org were reset)
- https://www.iscb.org/about-iscb/policy-statements-bylaws-and-legal-documents/acceptable-use-of-large-language-models-policy (via WebFetch)
- https://www.overleaf.com/latex/templates/oup-general-template/ybpypwncdxyb (via WebFetch)
- NCBI PMC XML (eutils efetch db=pmc) for the sampled ISMB 2025/2026 papers; academic.oup.com returned HTTP 403

### Values and where they come from

- Page limit: 9 — 'Using the OUP template, the paper length must not exceed nine (9) pages' including author information, abstract, figures, tables and bibliography; EasyChair rejects longer uploads. This supersedes the journal's seven-page limit. Font size or spacing changes are grounds for rejection.
- Abstract: 'The paper must contain a structured abstract whose length does not exceed 250 words, divided into sub-sections under the following five headings: Motivation, Results, Availability and Implementation, Contact, and Supplementary Information (the latter only if applicable).' Sampled abstracts: 178-261 words as extracted (headings and URLs included).
- Review: Not double-blind (author names on the submission); two review rounds, three reviews sought; area chairs; conditional acceptance with a short revision period; anonymous_review false ('submissions are not double-blind' — author information is part of the nine pages.)
- Code: No checklist. Code availability is mandatory: papers using code must link a public, documented repository in the abstract's Availability and Implementation part by the deadline; lack of code or reproducibility is grounds for rejection.
- LLM policy (llm_policy, advice; ai_policy null because no disclosure rule was found): ISMB/ECCB 2027 follows the ISCB policy for acceptable use of large language models (updated 2025-04-03). Acceptable: LLMs as a research technique, correcting written text (spell/grammar checking), translation aid (human responsible), evaluation aid, code-writing aid (human responsible), background discovery subject to verification. 'It is not acceptable to use LLMs or related technologies to draft paper sections or meeting/conference abstracts. In essence, papers/abstracts MUST be written by humans.' LLMs cannot be authors; LLM-generated text used as examples must be labelled. No disclosure section is prescribed.
- Supplementary: Only 'if absolutely necessary' (discouraged): one separate, marked file uploaded in EasyChair; published as received next to the article (not edited or typeset by OUP).
- Dual submission: No previously published peer-reviewed work; preprints (arXiv, bioRxiv, PeerJ), talks and personal websites are not prior publication; not under review elsewhere during the review period.
- Deadlines: {"proceedings_paper": "2027-01-14", "proceedings_notification": "2027-03-02", "fee_payment": "2027-05-06", "conference": "2027-07-18 to 2027-07-22"}
- Publication: Latest call: ISMB/ECCB 2027 (35th ISMB with the 26th ECCB, Bella Center Copenhagen, Denmark, 2027-07-18 to 2027-07-22); proceedings deadline 2027-01-14. Accepted proceedings papers appear in an open-access, online-only supplement of the journal Bioinformatics (Supplement 1; e.g. ISMB/ECCB 2025 = vol. 41 Suppl. 1, ISMB 2026 = vol. 42 Suppl. 1), CC BY, journal-style article numbers (btaf212) and page ranges (i332–i341). Publication fee USD 1,052 (waivers on request).
- Template: OUP Bioinformatics manuscript template (oup-authoring-template, LaTeX/Overleaf 'OUP General Template'); no other formats accepted; layout: two-column is the oup-authoring-template default (its source offers '\onecolumn % for one column layouts'); published PDFs on academic.oup.com could not be fetched (HTTP 403) to confirm; font, font_size, page_size, margins: set by the OUP class and not stated by ISMB; PaperFactory default (as for cacaie and the other unprescribed journals; SOURCES.md); line_spacing: single-spaced template class; not stated as a rule.
- Captions: Labels 'Figure 1.' / 'Table 1.' in the ISMB 2025 JATS records ('Figure 1' / 'Table 1' in 2026). Positions follow the OUP template convention (not restated by ISMB; PDFs not fetchable). Alt text is required for every image.

### Reference style

- Bundled renderer: `oup`. Set 2026-12-18; the research notes below describe the gap it closes.

- Style: Oxford SCIMED (OUP Bioinformatics): author-year, alphabetical
- Renderer: none (null). Gap: No existing renderer prints the unnumbered OUP Bioinformatics list. Needed: alphabetical, no labels; 'Surname Initials' without periods, comma-separated, no 'and' ('Katoh K, Standley DM.'); more than three authors -> first three + 'et al.' (three authors printed in full); sentence-case title; NLM-abbreviated journal without periods, then 'Year;Volume:pages' with no issue and abbreviated page ranges ('2004;32:1792–7.', article numbers as 'btad718' or 'e1003242'); in text '(Edgar 2004)', '(Gainza et al. 2025, Yuan et al. 2025)'. The 'elsevier_vancouver' renderer produces the same entry body (verified: 'Edgar RC. MUSCLE: ... Nucleic Acids Res 2004;32:1792–7.') but adds a '[n]' label, numbers in citation order and keeps six authors before 'et al.'; an author-date variant of it would fit.
- Examples source: Dai and Csermely from 'BiMba: using Vision Mamba to predict protein sites that bind other proteins' (ISMB 2026, Bioinformatics 42 Suppl. 1, btag243, PMC13340168); Li from PMC12261437 (ISMB/ECCB 2025, btaf240). Taken from the PMC JATS mixed-citation text (OUP PDFs returned HTTP 403), with the appended PMID/DOI/PMCID elements removed and the spaces that the XML element boundaries drop restored ('Bioinformatics2021' -> 'Bioinformatics 2021'). Whether the printed PDF shows DOIs is unconfirmed. Entries with 'et al' were not stored because the JATS text lacks the period after 'et al'.

Crossref checks (api.crossref.org/works/<doi>, 2026-12-18):

- https://doi.org/10.1093/bioinformatics/btab154: 200; Dai and Bailey-Kellogg, Bioinformatics 37(17):2580-2588, print 2021-09
- https://doi.org/10.1016/j.tibs.2010.04.009: 200; Csermely et al., Trends Biochem. Sci. 35(10):539-546, 2010
- https://doi.org/10.1093/bioinformatics/bty191: 200; Li, Bioinformatics 34(18):3094-3100, 2018

### Accepted-paper statistics (min_* values)

- Sampled 8 ISMB proceedings papers (4 ISMB 2026, 4 ISMB/ECCB 2025; PMC JATS full text): 4,707-8,084 words (title + abstract + body incl. captions and table text; median 5,970). 4,500 is a floor below the smallest paper.
- ISMB 2026 (Bioinformatics 42 Suppl. 1): PMC13340168 btag243 figures 4/tables 5/refs 45; PMC13340178 btag246 10/2/26; PMC13340228 btag278 5/3/18; PMC13340269 btag233 10/0/33. ISMB/ECCB 2025 (41 Suppl. 1): PMC12261412 btaf212 i332-i341 5/1/56; PMC12261437 btaf240 i304-i313 4/2/56; PMC12261439 btaf236 i323-i331 9/0/34; PMC12261476 btaf251 i275-i284 5/0/32. Counts from <fig>, <table-wrap> and <ref> elements of the NCBI PMC XML (efetch db=pmc). Three papers have no tables, so min_tables is 0. One paper (btag278) has 18 references; 20 is set below the other seven (26-56).
- Proposed: min_body_words 4500, min_figures 4, min_tables 0, min_references 20.

### Open questions

- ai_written_papers: The ISCB LLM policy forbids drafting paper sections with LLMs ('papers/abstracts MUST be written by humans'); a PaperFactory-generated manuscript does not comply with this venue's policy regardless of disclosure.
- iscb_site: iscb.org reset direct connections from this environment; the 2027 proceedings page and the ISCB LLM policy were read through the WebFetch tool (summarized/quoted), and the EasyChair CFP was read directly. Quotes on the 9-page limit, structured abstract, non-double-blind review and code availability are from the EasyChair CFP text.
- oup_pages: academic.oup.com returned HTTP 403: OUP author guidelines (reference style details, figure specs, OUP AI disclosure rule) and the published PDFs were not read; layout, caption positions and printed reference form are inferred from the template source and PMC JATS records.
- oup_ai_disclosure: A third-party summary says OUP requires an AI-use declaration at submission for non-language uses; not confirmed from OUP, so ai_policy is null.
- renderer: No renderer reproduces the OUP author-year list (see references.renderer_gap).
- keywords: 3-5 keywords reported by the fetch tool for the proceedings page; not verified verbatim.

AI-written text: `submission_notes.ai_text_prohibited` is true (rule: ISCB policy for acceptable use of large language models: 'It is not acceptable to use LLMs or related technologies to draft paper sections or meeting/conference abstracts. In essence, papers/abstracts MUST be written by humans.'); `check_paper` fails the critical `ai_text_policy` check unless `text_authorship` is "human".

## `miccai` — International Conference on Medical Image Computing and Computer Assisted Intervention (MICCAI 2027 cycle)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-034, field AI / Bio — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- https://conferences.miccai.org/2027/en/PAPER-SUBMISSION-GUIDELINES.html
- https://conferences.miccai.org/2027/en/
- https://conferences.miccai.org/2027/files/downloads/MICCAI2027_Submission_Template_LaTex.zip (template .tex read)
- https://papers.miccai.org/miccai-2026/ (open-access papers)

### Values and where they come from

- Page limit: 8 + 2 pages of references — Up to 8 pages (text incl. title, author section, abstract and keywords; figures, tables, conclusion, acknowledgment and disclaimer) plus up to 2 pages of references. Overlength main body or reference section, or changed margins, spacing, fonts or inline figures/tables, lead to automatic desk rejection.
- Abstract: Template: 'The abstract should briefly summarize the contents of the paper in 150--250 words.'
- Keywords: 'Authors must provide at least 3 keywords.' No maximum stated.
- Review: Double-blind; on average 3 reviewers and 1-3 area chairs; rebuttal; reviews and meta-reviews of accepted papers are published
- LLM policy (llm_policy, advice; no disclosure required, so ai_policy null): 'The use of LLMs (such as but not limited to ChatGPT) is allowed as a general-purpose writing assistance tool.' Authors take full responsibility for content, including LLM output that could be plagiarism or fabrication; LLMs are not eligible for authorship. 'Papers will be desk-rejected if references cannot be verified, or if hidden text is included in the submission.' No disclosure statement is required.
- Supplementary: MICCAI 2027: multimedia only (avi, mp4, wmv in one zip with a README naming the codec); no proofs, extra results, slides or video presentations; PDFs only for anonymized not-yet-published cited papers (incl. concurrent submissions).
- Dual submission: No published, accepted or under-review substantially similar work (publication = peer-reviewed work longer than 3 pages); arXiv allowed; no similar submission elsewhere 2027-02-25 to 2027-06-11; less than 20% material from prior publications.
- Review obligation: At least one qualified author must review (one paper per reviewer, up to 3 per area chair); otherwise desk rejection.
- Deadlines: {"intention_to_submit": "2027-02-11", "reviewer_application": "2027-02-11", "full_paper_and_supplementary": "2027-02-25", "reviews_and_early_acceptance": "2027-05-06", "rebuttal": "2027-05-07 to 2027-05-13", "final_notification": "2027-06-11", "camera_ready": "2027-05-21 (early accepts) / 2027-06-25", "conference": "2027-09-27 to 2027-10-01"}
- Template: MICCAI 2027 submission template (Springer LNCS llncs class, splncs04.bst; LaTeX or MS Word); no modifications permitted; font: Computer Modern / LNCS default (llncs class); page_size: LNCS page, printable on A4; margins: LNCS text block set by llncs, not read; PaperFactory default (as for cacaie and the other unprescribed journals; SOURCES.md); line_spacing: single-spaced template class; not stated as a rule. Word template: https://conferences.miccai.org/2027/files/downloads/MICCAI2027_Submission_Template_Word.zip
- Captions: Observed in 5 MICCAI 2026 PDFs: 'Fig. N.' (6) and 'Fig. N:' (4), 'Table N.' (5) and 'Table N:' (2); the llncs default is 'Fig. N.'/'Table N.'. Positions follow LNCS (tables above, figures below). Inline (wrapped) figures/tables are a format violation.

### Reference style

- Bundled renderer: `lncs`.

- Style: Springer LNCS (splncs04): numbered, alphabetical
- Renderer: `lncs`
- Examples source: From MICCAI 2026 papers 2015 (Lee), 4094 (Wang) and 2999 (Bellec) at https://papers.miccai.org/miccai-2026/paper/<id>_paper.pdf; line breaks joined. The 'lncs' renderer reproduces all three verbatim (checked with utils.reference_styles.render). Crossref 'issued' for BioBERT is 2019-09 (online); published-print 2020-02 matches the printed year.

Crossref checks (api.crossref.org/works/<doi>, 2026-12-18):

- https://doi.org/10.1093/bioinformatics/btz682: 200; Lee et al., Bioinformatics 36(4):1234-1240, issued 2019-09 online, print 2020-02
- https://doi.org/10.1007/s11548-023-02835-z: 200; Wang et al., IJCARS 18(8):1417-1427, 2023
- https://doi.org/10.1016/j.neuroimage.2016.06.034: 200; Bellec et al., NeuroImage 144:275-286, 2017

### Accepted-paper statistics (min_* values)

- Sampled 5 MICCAI 2026 papers (papers.miccai.org, LNCS, 10-11 pages): 2,496-3,099 words before References (median 2,894). 2,300 is a floor for 8 LNCS pages; it replaces the 6,000-word journal minimum.
- Sample of 5 MICCAI 2026 papers (https://papers.miccai.org/miccai-2026/paper/0024_paper.pdf, 1081, 2015, 2999, 4094): figures 3/2/2/3/4, tables 5/3/1/1/3, references 31/22/31/33/29. Method: pdftotext; words = alphabetic tokens before the References heading (title, abstract, captions and table text included); figures/tables = highest 'Fig. N'/'Table N' caption number; references = highest list number.
- Proposed: min_body_words 2300, min_figures 2, min_tables 1, min_references 20.

### Open questions

- camera_ready: Camera-ready page allowance not stated on the guidelines page (template gives 8 + 2 for submission).
- keywords_max: Only a minimum of 3 keywords is stated.
- springer_ai_policy: Springer Nature's own AI policy for LNCS book authors (MICCAI points to the Springer Code of Conduct for Book Authors) was not read.
- sample_size: Only 5 MICCAI 2026 papers sampled.

## `icfp` — ACM SIGPLAN International Conference on Functional Programming (ICFP)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-023, field CS / PL — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://icfp27.sigplan.org/track/icfp-2027-icfp-papers
- sigplan_author_url: https://www.sigplan.org/Resources/Author/
- acm_ai_policy_url: https://www.acm.org/publications/policies/new-acm-policy-on-authorship
- pacmpl_authors_url: https://pacmpl.acm.org/authors.cfm
- republication_policy_url: http://www.sigplan.org/Resources/Policies/Republication

### Values and where they come from

- Publisher: Papers appear in PACMPL Issue ICFP (journal-like series; DOIs 10.1145/*). Latest call: ICFP 2027 (PACMPL Issue ICFP 2027; submission 2027-02-25; conference 26 September - 1 October 2027, Nijmegen). Also Functional Pearls (25 pages) and Experience Reports (12 pages).
- Page limit: 25 — 25 pages for a full paper or Functional Pearl, 12 pages for an Experience Report; bibliography and an optional clearly marked appendix are not counted. Over-length or mis-formatted submissions are desk rejected.
- Camera-ready: 27 — Final versions: 27 pages plus bibliography (regular paper or Functional Pearl), 14 pages plus bibliography (Experience Report).
- Abstract: No abstract word limit in the call or PACMPL template.
- Anonymous review: True
- Review: Full double-blind; two-stage review with conditional acceptance and revised papers.
- Checklist: None — No checklist. SIGPLAN Empirical Evaluation Guidelines strongly encouraged. Reserve-reviewer registration (TPMS) for one senior author; at most four submissions per author.
- AI policy: ACM Policy on Authorship (as quoted in the 2027 call): when AI is used to conduct the research (design, data, coding, experiments, analysis, artifacts, figures), the specific use must be described in detail in the methods section; ACM no longer requires disclosure of AI used to assist with writing; all named authors are accountable, and AI-caused integrity problems can lead to rejection or retraction. ICFP 2027: 'Since most ICFP papers do not contain an explicit "methods" section, if AI tools were used, the paper should instead include a clearly identifiable AI Use section', explaining which AI tools were used and in what capacity (including help with proofs, program translation, debugging, tool creation).
- AI declaration placement: AI Use section (published, counts toward the page limit) when AI tools were used in the research
- Supplementary: Optional clearly marked appendix in the PDF and/or anonymized supplementary material (PDF or tarball) uploaded at submission time; no external URLs.
- Dual submission: SIGPLAN republication policy; ACM Policies for Authorship.
- Deadlines: paper 2027-02-25, reviews_released 2027-04-19, author_response 2027-04-19 to 2027-04-22, conditional_acceptance 2027-05-07, revised_papers 2027-06-01, final_notification 2027-06-11, camera_ready 2027-07-01
- Template: ACM acmart, acmsmall (PACMPL) (https://www.acm.org/publications/proceedings-template)
- Formatting: Text block 5.478 in x 7.884 in, 10 pt font, 12 pt line spacing (CFP); a different format is grounds for summary rejection. page_size: submissions must print on US Letter and A4; the published acmsmall page is 6.75 x 10 in (486 x 720 pt in the sampled PDFs). font: Linux Libertine/Biolinum embedded in the sampled PDFs (acmart default). margins: set by acmart, not read; PaperFactory default (as for the other unprescribed venues; SOURCES.md). line_spacing: single-spaced class.
- Captions: acmsmall convention: 'Fig. N.' and 'Table N.' observed in the sampled PACMPL 2026 papers; table captions above, figure captions below (acmart).

### Reference style

- Bundled renderer: `acm`. Set 2026-12-18; the research notes below describe the gap it closes. renderer_options: {"doi_format": "doi:{doi}", "month": true}. Renderer `acm` with renderer_options: PACMPL lists (acmart ACM-Reference-Format) keep the month in '(Mon. Year)' ('Oct.', 'Sept.', 'March', 'June') and print DOIs as 'doi:10.xxxx/yyyy'. Papers built with an older acmart print 'https://doi.org/...'. Dropped Hornik 2012 (10.1002/wics.1212): a colon in the journal name ('Wiley Interdisciplinary Reviews: Computational Statistics'), so it fails the cross-style round-trip test.

- Style: ACM-Reference-Format (acmart, PACMPL): numeric; renderer: None
- Renderer gap: Closest renderer: 'acm'. PACMPL 2026 lists (acmart ACM-Reference-Format) print '[n] Given Surname, Given Surname, and Given Surname. Year. Title. Journal Volume, Issue (Mon. Year), first–last. doi:10.xxxx/yyyy' (journal not abbreviated by the style; month abbreviated as in 'Jan.', 'Aug.', 'Sept.', 'Oct.', 'Dec.', with 'March', 'April', 'May', 'June', 'July' in full; PACMPL items read 'Proc. ACM Program. Lang. 9, ICFP, Article 256 (Aug. 2025), 19 pages.'). The 'acm' renderer drops the month ('(2012)' for '(Oct. 2012)') and prints the DOI as 'https://doi.org/10.xxxx' instead of 'doi:10.xxxx'. Every stored example equals the 'acm' output once those two differences are applied (checked). Papers built with an older acmart print 'https://doi.org/...'. List order: alphabetical by first author; numeric '[n]' labels with \citestyle{acmnumeric}, or unlabelled author-year entries with \citestyle{acmauthoryear}.
- In-text: Numeric [n] (the ICFP 2027 call asks for numeric citation style).
- Examples source: Copied from the numbered reference list of arXiv 2602.18602 (ICFP 2026, 'Package Managers a la Carte', DOI 10.1145/3828699); line breaks joined, hyphenation at line ends removed. Journal articles with DOIs; every DOI returned 200 from api.crossref.org on 2026-12-18 and utils.reference_verifier.verify_references() reported 'verified' for each entry. All parse with parse_reference() (type article).

Crossref checks:

- https://doi.org/10.1145/17919.806833 (api.crossref.org/works/10.1145/17919.806833 returned 200 on 2026-12-18; Crossref: Agnarsson 1985, vol. 20, issue 7, pp. 117-130; closest renderer output equals the example after the gap transformation: True)
- https://doi.org/10.1002/wics.1212 (api.crossref.org/works/10.1002/wics.1212 returned 200 on 2026-12-18; Crossref: Hornik 2012, vol. 4, issue 4, pp. 394-398; closest renderer output equals the example after the gap transformation: True)
- https://doi.org/10.1145/3761803 (api.crossref.org/works/10.1145/3761803 returned 200 on 2026-12-18; Crossref: Madhavapeddy 2026, vol. 69, issue 3, pp. 56-65; closest renderer output equals the example after the gap transformation: True)

### Accepted-paper statistics (min_* values)

- Method: pdftotext; words = alphabetic tokens before the References heading (includes title, abstract, captions, table text, code listings and math identifiers, so prose is lower); figures/tables = highest 'Fig. N'/'Figure N'/'Table N' caption number before References; references = last list label, or a year-pattern count for author-year lists (approximate).
- Sampled 4 accepted papers (PACMPL, ACM acmsmall; arXiv copies of the accepted papers, mostly extended versions with appendices after the references): 10,745-13,602 (median 12,808.5) words before References. 9,000 is set below the lowest sample because the counts include math identifiers and captions.
- Figures 0-19 (median 9.5), tables 0-1 (median 0.5), references 33-67 (median 47). Per paper: arXiv 2503.10863 '2-Functoriality of Initial Semantics, and Applications' (ICFP 2025, DOI 10.1145/3747527, 'identical to the one published'): 13,602 words, 0 fig, 0 tab, 43 refs; arXiv 2602.18602 'Package Managers a la Carte' (ICFP 2026, PACMPL 10 ICFP Article 301, DOI 10.1145/3828699): 12,093 words, 12 fig, 1 tab, 67 refs; arXiv 2606.22616 'Compositional Generator Equivalence (Extended Version)' (ICFP 2026; author-year list, count approximate): 10,745 words, 19 fig, 1 tab, 33 refs; arXiv 2606.28042 'Same Coeffect, Different Base' (ICFP 2026, DOI 10.1145/3828697; author-year list, count approximate): 13,524 words, 7 fig, 0 tab, 51 refs. URLs: https://arxiv.org/abs/2503.10863, https://arxiv.org/abs/2602.18602, https://arxiv.org/abs/2606.22616, https://arxiv.org/abs/2606.28042.
- Proposed: min_body_words 9000, min_figures 0, min_tables 0, min_references 30.

### Open questions

- pacmpl_page: https://pacmpl.acm.org/authors.cfm returned HTTP 403 (Cloudflare).
- acm_policy_text: The ACM authorship policy page returned HTTP 403 to automated access; wording taken from the quotation in the call.
- sample: Only three ICFP 2026 papers were found on arXiv; the fourth sample is an ICFP 2025 paper. Two ICFP 2026 samples use author-year lists, so their reference counts are approximate.

## `oopsla` — ACM SIGPLAN International Conference on Object-Oriented Programming, Systems, Languages, and Applications (OOPSLA)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-041, field CS / PL — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://2027.splashcon.org/track/splashoopsla2027
- sigplan_author_url: https://www.sigplan.org/Resources/Author/
- acm_ai_policy_url: https://www.acm.org/publications/policies/new-acm-policy-on-authorship
- republication_policy_url: http://www.sigplan.org/Resources/Policies/Republication

### Values and where they come from

- Publisher: Papers appear in PACMPL Issue OOPSLA (OOPSLA1/OOPSLA2; journal-like series, DOIs 10.1145/*) and are presented at SPLASH. Latest call: OOPSLA 2027 (SPLASH 2027, 10-15 October 2027, Prague): Round 1 submission 2026-10-14, Round 2 submission 2027-04-07.
- Page limit: 23 — Initial submissions at most 23 pages, excluding required statements, references and supplementary material (appendices); revisions up to 25 pages.
- Camera-ready: 25
- Abstract: No abstract word limit in the call or PACMPL template.
- Anonymous review: True
- Review: Double-blind; two review rounds per year; decisions Accept / Minor Revision / Major Revision / Reject; author response.
- Checklist: None — No checklist. Reserve-reviewer registration (TPMS) for one senior author; at most 5 submissions per author per round (at most 2 without a senior author).
- AI policy: OOPSLA follows the ACM Policy on Authorship and its FAQ on generative AI. 'Citations/references to non-existed work and claims of results or artifacts that do not exist are grounds for desk rejection. We run automated checks on references.' FAQ: 'May I use AI tools to write my paper? Yes, within the policy above; you remain responsible for every claim and reference.' ACM Policy on Authorship (as quoted in the 2027 call): when AI is used to conduct the research (design, data, coding, experiments, analysis, artifacts, figures), the specific use must be described in detail in the methods section; ACM no longer requires disclosure of AI used to assist with writing; all named authors are accountable, and AI-caused integrity problems can lead to rejection or retraction.
- AI declaration placement: None
- Data availability: Required: a 'Data-Availability Statement' section just before the references in the initial submission (does not count toward the page limit; usually one paragraph).
- Supplementary: Supplementary material (appendices, artifact descriptions) allowed and anonymized; reviewers are not obliged to read it; papers must be self-contained.
- Dual submission: SIGPLAN Re-Publication Policy; no submission under review at another archival venue; closely related submissions must be disclosed. Papers rejected in Round 1 may not be resubmitted to Round 2.
- Deadlines: round1_paper 2026-10-14, round1_author_response 2026-12-01 to 2026-12-05, round1_notification 2026-12-18, round1_revision 2027-01-22, round1_final_notification 2027-02-12, round1_camera_ready 2027-03-05, round2_paper 2027-04-07, round2_author_response 2027-06-15 to 2027-06-19, round2_notification 2027-07-02, round2_revision 2027-07-30, round2_final_notification 2027-08-13, round2_camera_ready 2027-08-27
- Template: ACM acmart, acmsmall (PACMPL) (https://www.acm.org/publications/proceedings-template)
- Formatting: Text block 5.478 in x 7.884 in, 10 pt font, 12 pt line spacing (CFP); a different format is grounds for summary rejection. page_size: submissions must print on US Letter and A4; the published acmsmall page is 6.75 x 10 in (486 x 720 pt in the sampled PDFs). font: Linux Libertine/Biolinum embedded in the sampled PDFs (acmart default). margins: set by acmart, not read; PaperFactory default (as for the other unprescribed venues; SOURCES.md). line_spacing: single-spaced class.
- Captions: acmsmall convention: 'Fig. N.' and 'Table N.' observed in the sampled PACMPL 2026 papers; table captions above, figure captions below (acmart).

### Reference style

- Bundled renderer: `acm`. Set 2026-12-18; the research notes below describe the gap it closes. renderer_options: {"doi_format": "doi:{doi}", "month": true}. Renderer `acm` with renderer_options: PACMPL lists (acmart ACM-Reference-Format) keep the month in '(Mon. Year)' ('Oct.', 'Sept.', 'March', 'June') and print DOIs as 'doi:10.xxxx/yyyy'. Papers built with an older acmart print 'https://doi.org/...'.

- Style: ACM-Reference-Format (acmart, PACMPL): numeric or author-year; renderer: None
- Renderer gap: Closest renderer: 'acm'. PACMPL 2026 lists (acmart ACM-Reference-Format) print '[n] Given Surname, Given Surname, and Given Surname. Year. Title. Journal Volume, Issue (Mon. Year), first–last. doi:10.xxxx/yyyy' (journal not abbreviated by the style; month abbreviated as in 'Jan.', 'Aug.', 'Sept.', 'Oct.', 'Dec.', with 'March', 'April', 'May', 'June', 'July' in full; PACMPL items read 'Proc. ACM Program. Lang. 9, ICFP, Article 256 (Aug. 2025), 19 pages.'). The 'acm' renderer drops the month ('(2012)' for '(Oct. 2012)') and prints the DOI as 'https://doi.org/10.xxxx' instead of 'doi:10.xxxx'. Every stored example equals the 'acm' output once those two differences are applied (checked). Papers built with an older acmart print 'https://doi.org/...'. List order: alphabetical by first author; numeric '[n]' labels with \citestyle{acmnumeric}, or unlabelled author-year entries with \citestyle{acmauthoryear}.
- In-text: Not stated in the call; SIGPLAN author page: author-year (acmauthoryear) or numeric (acmnumeric).
- Examples source: Copied from the numbered reference list of arXiv 2603.12485 (OOPSLA 2026, 'Hunting CUDA Bugs at Scale with cuFuzz', DOI 10.1145/3798231); line breaks joined, hyphenation at line ends removed. Journal articles with DOIs; every DOI returned 200 from api.crossref.org on 2026-12-18 and utils.reference_verifier.verify_references() reported 'verified' for each entry. All parse with parse_reference() (type article).

Crossref checks:

- https://doi.org/10.1016/j.future.2021.09.006 (api.crossref.org/works/10.1016/j.future.2021.09.006 returned 200 on 2026-12-18; Crossref: Li 2022, vol. 127, issue None, pp. 384-395; closest renderer output equals the example after the gap transformation: True)
- https://doi.org/10.1145/96267.96279 (api.crossref.org/works/10.1145/96267.96279 returned 200 on 2026-12-18; Crossref: Miller 1990, vol. 33, issue 12, pp. 32-44; closest renderer output equals the example after the gap transformation: True)

### Accepted-paper statistics (min_* values)

- Method: pdftotext; words = alphabetic tokens before the References heading (includes title, abstract, captions, table text, code listings and math identifiers, so prose is lower); figures/tables = highest 'Fig. N'/'Figure N'/'Table N' caption number before References; references = last list label, or a year-pattern count for author-year lists (approximate).
- Sampled 4 accepted papers (PACMPL, ACM acmsmall; arXiv copies of the accepted papers, mostly extended versions with appendices after the references): 12,191-13,913 (median 13,020) words before References. 10,000 is set below the lowest sample because the counts include math identifiers and captions.
- Figures 5-13 (median 11.5), tables 1-6 (median 4), references 48-99 (median 61.5). Per paper: arXiv 2412.15042 'Scylla: Translating an Applicative Subset of C to Safe Rust' (OOPSLA 2026 camera-ready): 13,556 words, 12 fig, 1 tab, 60 refs; arXiv 2510.10066 'OBsmith: LLM-Powered JavaScript Obfuscator Testing' (OOPSLA 2026, DOI 10.1145/3798204): 12,191 words, 5 fig, 6 tab, 99 refs; arXiv 2512.24594 'A Tale of 1001 LoC' (OOPSLA 2026, DOI 10.1145/3798268; author-year list, count approximate): 13,913 words, 11 fig, 2 tab, 63 refs; arXiv 2603.12485 'Hunting CUDA Bugs at Scale with cuFuzz' (OOPSLA 2026, DOI 10.1145/3798231): 12,484 words, 13 fig, 6 tab, 48 refs. URLs: https://arxiv.org/abs/2412.15042, https://arxiv.org/abs/2510.10066, https://arxiv.org/abs/2512.24594, https://arxiv.org/abs/2603.12485.
- Proposed: min_body_words 10000, min_figures 4, min_tables 1, min_references 40.

### Open questions

- citation_style: The OOPSLA 2027 call does not state a citation style; the SIGPLAN author page allows acmauthoryear or acmnumeric.
- acm_policy_text: The ACM authorship policy page returned HTTP 403 to automated access.
- camera_ready_pages: Final version: at most 25 pages plus at most 1 page for data-availability, funding and acknowledgments, plus references (stated); camera_ready_page_limit stores 25.
- sample: Word counts come from arXiv copies; the ACM DL returned HTTP 403.

## `popl` — ACM SIGPLAN Symposium on Principles of Programming Languages (POPL)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-046, field CS / PL — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://popl27.sigplan.org/track/POPL-2027-popl-research-papers
- sigplan_author_url: https://www.sigplan.org/Resources/Author/
- acm_ai_policy_url: https://www.acm.org/publications/policies/new-acm-policy-on-authorship
- republication_policy_url: http://www.sigplan.org/Resources/Policies/Republication

### Values and where they come from

- Publisher: Papers appear in PACMPL Issue POPL (journal-like series; DOIs 10.1145/*). Latest call: POPL 2027 (PACMPL Issue POPL 2027; submission 2026-07-09, camera ready 2026-11-30; conference 10-16 January 2027, Mexico City). The POPL 2028 call was not yet posted (popl28.sigplan.org did not resolve on 2026-12-18).
- Page limit: 25 — At most 25 pages of text excluding bibliography, acmsmall (10 pt, 12 pt leading, 5.478 x 7.884 in text block); Word not supported; appendices only as supplementary material.
- Camera-ready: None
- Abstract: No abstract word limit in the call or PACMPL template.
- Anonymous review: True
- Review: Full double-blind (identities hidden until conditional acceptance); author response; conditional acceptance with a required revision checked by the original reviewers.
- Checklist: None — No checklist. Reserve-reviewer registration (TPMS) for one senior author is required (new for 2027).
- AI policy: ACM Policy on Authorship (as quoted in the 2027 call): when AI is used to conduct the research (design, data, coding, experiments, analysis, artifacts, figures), the specific use must be described in detail in the methods section; ACM no longer requires disclosure of AI used to assist with writing; all named authors are accountable, and AI-caused integrity problems can lead to rejection or retraction. The POPL 2027 call states: 'ACM no longer requires disclosure of the use of AI in writing a submission and instead places further emphasis on the authors' responsibility for the reliability and correctness of their submissions.'
- AI declaration placement: None
- Supplementary: Optional, fully anonymized single file (PDF or tarball): proofs, proof scripts, implementations, data; reviewers need not examine it.
- Dual submission: SIGPLAN Republication Policy and ACM Policy on Plagiarism; concurrent submissions to other conferences, workshops, journals or similar forums are not allowed. Preprints (arXiv) allowed without publicity.
- Deadlines: paper 2026-07-09, author_response 2026-09-07 to 2026-09-10, notification 2026-10-05, revision 2026-10-26, final_notification 2026-11-09, camera_ready 2026-11-30
- Template: ACM acmart, acmsmall (PACMPL) (https://www.acm.org/publications/proceedings-template)
- Formatting: Text block 5.478 in x 7.884 in, 10 pt font, 12 pt line spacing (CFP); a different format is grounds for summary rejection. page_size: submissions must print on US Letter and A4; the published acmsmall page is 6.75 x 10 in (486 x 720 pt in the sampled PDFs). font: Linux Libertine/Biolinum embedded in the sampled PDFs (acmart default). margins: set by acmart, not read; PaperFactory default (as for the other unprescribed venues; SOURCES.md). line_spacing: single-spaced class.
- Captions: acmsmall convention: 'Fig. N.' and 'Table N.' observed in the sampled PACMPL 2026 papers; table captions above, figure captions below (acmart).

### Reference style

- Bundled renderer: `acm`. Set 2026-12-18; the research notes below describe the gap it closes. renderer_options: {"doi_format": "doi:{doi}", "month": true}. Renderer `acm` with renderer_options: PACMPL lists (acmart ACM-Reference-Format) keep the month in '(Mon. Year)' ('Oct.', 'Sept.', 'March', 'June') and print DOIs as 'doi:10.xxxx/yyyy'. Papers built with an older acmart print 'https://doi.org/...'. Dropped Sheng et al. 2022 (10.1007/s10817-022-09625-3): the abbreviation 'J. Automat. Reason.' does not expand back to the same journal, so it fails the cross-style round-trip test.

- Style: ACM-Reference-Format (acmart, PACMPL): numeric or author-year; renderer: None
- Renderer gap: Closest renderer: 'acm'. PACMPL 2026 lists (acmart ACM-Reference-Format) print '[n] Given Surname, Given Surname, and Given Surname. Year. Title. Journal Volume, Issue (Mon. Year), first–last. doi:10.xxxx/yyyy' (journal not abbreviated by the style; month abbreviated as in 'Jan.', 'Aug.', 'Sept.', 'Oct.', 'Dec.', with 'March', 'April', 'May', 'June', 'July' in full; PACMPL items read 'Proc. ACM Program. Lang. 9, ICFP, Article 256 (Aug. 2025), 19 pages.'). The 'acm' renderer drops the month ('(2012)' for '(Oct. 2012)') and prints the DOI as 'https://doi.org/10.xxxx' instead of 'doi:10.xxxx'. Every stored example equals the 'acm' output once those two differences are applied (checked). Papers built with an older acmart print 'https://doi.org/...'. List order: alphabetical by first author; numeric '[n]' labels with \citestyle{acmnumeric}, or unlabelled author-year entries with \citestyle{acmauthoryear}.
- In-text: Numeric [n] or author-year, author's choice ('either author-year (the mandate for final versions in previous years) or numeric'); DOIs encouraged.
- Examples source: Copied from the numbered reference list of arXiv 2511.17374 (POPL 2026, 'Characterizing Sets of Theories That Can Be Disjointly Combined'); line breaks joined, hyphenation at line ends removed. Journal articles with DOIs; every DOI returned 200 from api.crossref.org on 2026-12-18 and utils.reference_verifier.verify_references() reported 'verified' for each entry. All parse with parse_reference() (type article).

Crossref checks:

- https://doi.org/10.1145/357073.357079 (api.crossref.org/works/10.1145/357073.357079 returned 200 on 2026-12-18; Crossref: Nelson 1979, vol. 1, issue 2, pp. 245-257; closest renderer output equals the example after the gap transformation: True)
- https://doi.org/10.1016/0304-3975(80)90059-6 (api.crossref.org/works/10.1016/0304-3975(80)90059-6 returned 200 on 2026-12-18; Crossref: Oppen 1980, vol. 12, issue 3, pp. 291-302; closest renderer output equals the example after the gap transformation: True)
- https://doi.org/10.1007/s10817-022-09625-3 (api.crossref.org/works/10.1007/s10817-022-09625-3 returned 200 on 2026-12-18; Crossref: Sheng 2022, vol. 66, issue 3, pp. 331-355; closest renderer output equals the example after the gap transformation: True)

### Accepted-paper statistics (min_* values)

- Method: pdftotext; words = alphabetic tokens before the References heading (includes title, abstract, captions, table text, code listings and math identifiers, so prose is lower); figures/tables = highest 'Fig. N'/'Figure N'/'Table N' caption number before References; references = last list label, or a year-pattern count for author-year lists (approximate).
- Sampled 4 accepted papers (PACMPL, ACM acmsmall; arXiv copies of the accepted papers, mostly extended versions with appendices after the references): 8,184-14,177 (median 11,983.5) words before References. 7,500 is set below the lowest sample because the counts include math identifiers and captions.
- Figures 0-3 (median 3), tables 0-5 (median 0.5), references 18-66 (median 37.5). Per paper: arXiv 2504.12158 'What is a monoid?' (POPL 2026, DOI 10.1145/3776727, 'Version accepted to POPL 2026'): 8,184 words, 3 fig, 1 tab, 18 refs; arXiv 2511.17374 'Characterizing Sets of Theories That Can Be Disjointly Combined' (POPL 2026): 14,177 words, 3 fig, 5 tab, 43 refs; arXiv 2512.00314 'Counting and Sampling Traces in Regular Languages' (POPL 2026, DOI 10.1145/3776723): 12,282 words, 3 fig, 0 tab, 32 refs; arXiv 2512.11762 'The Relative Monadic Metalanguage' (POPL 2026, DOI 10.1145/3776702): 11,685 words, 0 fig, 0 tab, 66 refs. URLs: https://arxiv.org/abs/2504.12158, https://arxiv.org/abs/2511.17374, https://arxiv.org/abs/2512.00314, https://arxiv.org/abs/2512.11762.
- Proposed: min_body_words 7500, min_figures 0, min_tables 0, min_references 15.

### Open questions

- acm_policy_text: The ACM authorship policy page returned HTTP 403 to automated access; its AI wording is taken from the quotation in the POPL/PLDI/ICFP 2027 calls.
- camera_ready_pages: No final-version page limit is stated in the POPL 2027 call.
- sample: Word counts come from arXiv copies (some extended versions); the ACM DL returned HTTP 403.
- next_call: POPL 2028 call not yet published; deadlines above are for POPL 2027 and have passed.

## `pldi` — ACM SIGPLAN Conference on Programming Language Design and Implementation (PLDI)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-043, field CS / PL — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://pldi27.sigplan.org/track/pldi-2027-papers
- sigplan_author_url: https://www.sigplan.org/Resources/Author/
- acm_ai_policy_url: https://www.acm.org/publications/policies/new-acm-policy-on-authorship
- republication_policy_url: http://www.sigplan.org/Resources/Policies/Republication

### Values and where they come from

- Publisher: Papers appear in PACMPL Issue PLDI (journal-like series; DOIs 10.1145/*). Latest call: PLDI 2027 (PACMPL Issue PLDI 2027; submission 2026-11-12, camera ready 2027-04-15; conference 5-11 June 2027, Atlanta).
- Page limit: 20 — At most 20 pages of text including any AI Use section, excluding the Data-Availability Statement, references and supplementary material (appendices); acmsmall 10 pt with 12 pt leading; Word and LaTeX templates allowed; over-length papers are rejected.
- Camera-ready: None
- Abstract: No abstract word limit in the call or PACMPL template.
- Anonymous review: True
- Review: Double-blind; two rounds: conditional acceptance after author response, then a revision checked by the same reviewers.
- Checklist: None — No checklist. SIGPLAN Empirical Evaluation Guidelines recommended. Reserve-reviewer registration (TPMS) for one senior author is required.
- AI policy: ACM Policy on Authorship (as quoted in the 2027 call): when AI is used to conduct the research (design, data, coding, experiments, analysis, artifacts, figures), the specific use must be described in detail in the methods section; ACM no longer requires disclosure of AI used to assist with writing; all named authors are accountable, and AI-caused integrity problems can lead to rejection or retraction. PLDI 2027: 'If AI tools were used in the process of creating code, proofs, data, tests, or other research artifacts, the paper should include a clearly identifiable "AI Use" section/paragraph in the main text of the paper that describes which AI tools were used and how they were employed.' Citations to non-existent work are grounds for desk rejection.
- AI declaration placement: AI Use section in the main text (when AI tools were used to create research artifacts)
- Data availability: Required: a 'Data-Availability Statement' section right before the references in the initial submission (not counted toward the page limit).
- Supplementary: Optional anonymized supplementary material (proofs, results, data sets) uploaded with the submission; mechanized proofs that are a main contribution should be provided at submission.
- Dual submission: SIGPLAN Republication Policy and ACM Policy on Plagiarism; concurrent submissions to other conferences, workshops, journals or similar venues are disallowed.
- Deadlines: paper 2026-11-12, author_response 2027-02-16 to 2027-02-18, notification 2027-03-04, revision 2027-03-23, final_notification 2027-04-01, camera_ready 2027-04-15
- Template: ACM acmart, acmsmall (PACMPL) (https://www.acm.org/publications/proceedings-template)
- Formatting: Text block 5.478 in x 7.884 in, 10 pt font, 12 pt line spacing (CFP); a different format is grounds for summary rejection. page_size: submissions must print on US Letter and A4; the published acmsmall page is 6.75 x 10 in (486 x 720 pt in the sampled PDFs). font: Linux Libertine/Biolinum embedded in the sampled PDFs (acmart default). margins: set by acmart, not read; PaperFactory default (as for the other unprescribed venues; SOURCES.md). line_spacing: single-spaced class.
- Captions: acmsmall convention: 'Fig. N.' and 'Table N.' observed in the sampled PACMPL 2026 papers; table captions above, figure captions below (acmart).

### Reference style

- Bundled renderer: `acm`. Set 2026-12-18; the research notes below describe the gap it closes. renderer_options: {"doi_format": "doi:{doi}", "month": true}. Renderer `acm` with renderer_options: PACMPL lists (acmart ACM-Reference-Format) keep the month in '(Mon. Year)' ('Oct.', 'Sept.', 'March', 'June') and print DOIs as 'doi:10.xxxx/yyyy'. Papers built with an older acmart print 'https://doi.org/...'.

- Style: ACM-Reference-Format (acmart, PACMPL): numeric or author-year; renderer: None
- Renderer gap: Closest renderer: 'acm'. PACMPL 2026 lists (acmart ACM-Reference-Format) print '[n] Given Surname, Given Surname, and Given Surname. Year. Title. Journal Volume, Issue (Mon. Year), first–last. doi:10.xxxx/yyyy' (journal not abbreviated by the style; month abbreviated as in 'Jan.', 'Aug.', 'Sept.', 'Oct.', 'Dec.', with 'March', 'April', 'May', 'June', 'July' in full; PACMPL items read 'Proc. ACM Program. Lang. 9, ICFP, Article 256 (Aug. 2025), 19 pages.'). The 'acm' renderer drops the month ('(2012)' for '(Oct. 2012)') and prints the DOI as 'https://doi.org/10.xxxx' instead of 'doi:10.xxxx'. Every stored example equals the 'acm' output once those two differences are applied (checked). Papers built with an older acmart print 'https://doi.org/...'. List order: alphabetical by first author; numeric '[n]' labels with \citestyle{acmnumeric}, or unlabelled author-year entries with \citestyle{acmauthoryear}.
- In-text: Numeric [n] or author-year, author's choice ('Papers may be submitted using either author-year or numeric format for citations').
- Examples source: Copied from the numbered reference list of arXiv 2504.04132 (PLDI 2026 camera ready, 'Supermartingales for Unique Fixed Points'); line breaks joined, hyphenation at line ends removed. Journal articles with DOIs; every DOI returned 200 from api.crossref.org on 2026-12-18 and utils.reference_verifier.verify_references() reported 'verified' for each entry. All parse with parse_reference() (type article).

Crossref checks:

- https://doi.org/10.1017/S0960129522000330 (api.crossref.org/works/10.1017/S0960129522000330 returned 200 on 2026-12-18; Crossref: Aguirre 2022, vol. 32, issue 4, pp. 472-510; closest renderer output equals the example after the gap transformation: True)
- https://doi.org/10.1145/3208102 (api.crossref.org/works/10.1145/3208102 returned 200 on 2026-12-18; Crossref: Kaminski 2018, vol. 65, issue 5, pp. 1-68; closest renderer output equals the example after the gap transformation: True)
- https://doi.org/10.1145/3156018 (api.crossref.org/works/10.1145/3156018 returned 200 on 2026-12-18; Crossref: Olmedo 2018, vol. 40, issue 1, pp. 1-50; closest renderer output equals the example after the gap transformation: True)

### Accepted-paper statistics (min_* values)

- Method: pdftotext; words = alphabetic tokens before the References heading (includes title, abstract, captions, table text, code listings and math identifiers, so prose is lower); figures/tables = highest 'Fig. N'/'Figure N'/'Table N' caption number before References; references = last list label, or a year-pattern count for author-year lists (approximate).
- Sampled 4 accepted papers (PACMPL, ACM acmsmall; arXiv copies of the accepted papers, mostly extended versions with appendices after the references): 10,574-12,158 (median 11,719) words before References. 8,000 is set below the lowest sample because the counts include math identifiers and captions.
- Figures 0-19 (median 10.5), tables 0-2 (median 1), references 33-107 (median 49.5). Per paper: arXiv 2504.04132 'Supermartingales for Unique Fixed Points' (PLDI 2026 camera ready): 11,401 words, 0 fig, 2 tab, 39 refs; arXiv 2511.12253 'The Search for Constrained Random Generators' (PLDI 2026, DOI 10.1145/3808329): 12,158 words, 19 fig, 0 tab, 60 refs; arXiv 2511.15028 'Decoupling Data Layouts from Bounding Volume Hierarchies' (PLDI 2026 camera ready, DOI 10.1145/3808253): 12,037 words, 19 fig, 1 tab, 107 refs; arXiv 2512.00270 'A Hierarchy of Supermartingales for omega-Regular Verification' (PLDI 2026 camera ready): 10,574 words, 2 fig, 1 tab, 33 refs. URLs: https://arxiv.org/abs/2504.04132, https://arxiv.org/abs/2511.12253, https://arxiv.org/abs/2511.15028, https://arxiv.org/abs/2512.00270.
- Proposed: min_body_words 8000, min_figures 0, min_tables 0, min_references 30.

### Open questions

- acm_policy_text: The ACM authorship policy page returned HTTP 403 to automated access; wording taken from the quotation in the call.
- camera_ready_pages: No final-version page limit is stated in the PLDI 2027 call.
- sample: Word counts come from arXiv copies (camera-ready or extended); the ACM DL returned HTTP 403.
- deadline: The PLDI 2027 submission deadline (2026-11-12) has passed; PLDI 2028 call not yet published.

## `cav` — International Conference on Computer-Aided Verification (CAV)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-005, field CS / PL — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://conferences.i-cav.org/2027/cfp/
- submission_instructions_url: https://conferences.i-cav.org/2027/submission-instructions/
- springer_ai_policy_url: https://www.springer.com/gp/editorial-policies/artificial-intelligence--ai-/25428500
- lncs_guidelines_url: https://link.springer.com/series/558/information-for-authors-and-editors

### Values and where they come from

- Publisher: Latest call: CAV 2027 (39th CAV, 19-23 July 2027, KIT Amsterdam; submission 2027-01-20). Proceedings in Springer LNCS (CAV 2026: 978-3-032-32526-6, 978-3-032-32537-2, DOIs 10.1007/*). Selected papers invited to Formal Methods in System Design and J. ACM special issues.
- Page limit: 18 — Regular and tool papers 18 pages, application/industrial/case-study papers 10 pages; excluding references, appendices, the data-availability statement and the AI declaration.
- Camera-ready: 20 — Camera-ready: regular and tool papers up to 20 pages, application papers up to 12 pages, excluding bibliography and data-availability statement (2 extra pages included).
- Abstract: No abstract word limit stated in the CAV 2027 call or submission instructions.
- Anonymous review: True — Double-blind for regular papers only; tool and application papers are single-blind.
- Review: Two-stage review: two reviews, early rejection, then two more reviews and a rebuttal; regular papers double-blind, tool and application papers single-blind
- Checklist: None — No checklist. Required: data-availability statement and AI declaration before the references; artifact intent declared at submission; tool papers need a passing artifact. SIGPLAN Empirical Evaluation Guidelines encouraged. At most 5 submissions per author; reserve reviewer (TPMS) for one senior author.
- AI policy: CAV 2027: 'The use of generative AI (LLMs) is permitted. Authors must disclose generative AI used in their research or manuscript preparation and declare full accountability for the work by means of an AI declaration. Usage of AI for spell checking and grammar correction is exempt.' The declaration names tool and version, the specific purpose and task, and a human-oversight statement; AI tools cannot be authors. The call also points to Springer's AI authorship guidelines.
- AI declaration placement: AI declaration before the references (not counted toward the page limit)
- Data availability: Required: a 'Data Availability' statement saying where the artifacts (tool, benchmarks, data, proofs) can be obtained, preferably a DOI archive such as Zenodo or Figshare, or why not; papers without data or software say so in one sentence.
- Supplementary: Clearly marked appendix inside the PDF (reviewers not obliged to read); artifacts through the separate artifact evaluation.
- Dual submission: Simultaneous submission to other conferences with proceedings, or of material already published elsewhere, is not allowed. arXiv drafts allowed without publicity.
- Deadlines: paper 2027-01-20, early_rejection 2027-03-04, artifact_registration_tool_papers 2027-03-08, author_response 2027-04-05 to 2027-04-08, notification 2027-04-23, camera_ready 2027-05-18
- Template: Springer LNCS (llncs class, splncs04 bibliography style) (https://link.springer.com/series/558/information-for-authors-and-editors)
- Formatting: font: CAV 2027 submission instructions say the LNCS instructions 'require your paper to be in Times Roman font' (the sampled CAV 2026 PDFs embed Computer Modern). page_size: LNCS page (439 x 666 pt in the published PDFs), printable on A4; margins set by llncs, not read; PaperFactory default. line_spacing: single-spaced class.
- Captions: Observed in CAV 2026 Springer PDFs: 'Fig. N.' and 'Table N.'; positions follow LNCS (tables above, figures below).

### Reference style

- Bundled renderer: `lncs`. Set 2026-12-18; the research notes below describe the gap it closes. Renderer `lncs` prints '(Year). https://doi.org/...' as splncs04 does. CAV proceedings entries ('In: Editor, I. (eds.) TACAS 2000. LNCS, vol. 1785, pp. 395–410. Springer, Heidelberg (2000).') are not reproduced: `lncs` prints 'In: Booktitle. pp. a–b.'.

- Style: Springer LNCS (splncs04): numbered, alphabetical, DOI required when available; renderer: None
- Renderer gap: Closest renderer: 'lncs'. CAV 2026 lists print '9. Surname, I., Surname, I.: Title. Journal Volume(Issue), first–last (Year). https://doi.org/10.xxxx/yyyy' with a period after '(Year)' before the DOI link; 'lncs' prints '(Year) https://doi.org/...' without that period. Every stored example equals the 'lncs' output once the period is removed (checked). Proceedings entries read 'In: Editor, I. (eds.) TACAS 2000. LNCS, vol. 1785, pp. 395–410. Springer, Heidelberg (2000). https://doi.org/...', which 'lncs' does not reproduce (it prints 'In: Booktitle. pp. a–b.').
- In-text: Numeric in square brackets [12]
- Examples source: [9] from 'String Solving with Stabilization and Transducers' (CAV 2026, 10.1007/978-3-032-32526-6_3), [14] from 'SMT-Based Active Learning of Weighted Automata' (10.1007/978-3-032-32526-6_15), [35] from 'Consistency-Based Software Diagnosis' (10.1007/978-3-032-32537-2_10); line breaks joined and PDF ligatures (ﬃ, ﬁ) written as letters. Every DOI returned 200 from api.crossref.org on 2026-12-18 and verify_references() reported 'verified'. Dropped: entries with a second publisher URL after the DOI (Angluin 1987, Bonsangue 2013, Jobstmann 2012) and entries without pages or with garbled volumes (Bošnački 2011, Biermann 1972).

Crossref checks:

- https://doi.org/10.1016/j.tcs.2022.12.009 (api.crossref.org/works/10.1016/j.tcs.2022.12.009 returned 200 on 2026-12-18; Crossref: Berzish 2023, vol. 943, issue None, pp. 50-72; closest renderer output equals the example after the gap transformation: True)
- https://doi.org/10.1145/3230639 (api.crossref.org/works/10.1145/3230639 returned 200 on 2026-12-18; Crossref: Cimatti 2018, vol. 19, issue 3, pp. 1-52; closest renderer output equals the example after the gap transformation: True)
- https://doi.org/10.1049/IET-SEN.2018.5137 (api.crossref.org/works/10.1049/IET-SEN.2018.5137 returned 200 on 2026-12-18; Crossref: Zakari 2019, vol. 13, issue 1, pp. 60-74; closest renderer output equals the example after the gap transformation: True)

### Accepted-paper statistics (min_* values)

- Method: pdftotext; words = alphabetic tokens before the References heading (includes title, abstract, captions, table text, code listings and math identifiers, so prose is lower); figures/tables = highest 'Fig. N'/'Figure N'/'Table N' caption number before References; references = last list label, or a year-pattern count for author-year lists (approximate).
- Sampled 4 accepted papers (Springer LNCS, CAV 2026 open-access chapters, 23-25 pages each including references): 7,668-9,992 (median 7,962) words before References. 7,000 is set below the lowest sample because the counts include math identifiers and captions.
- Figures 3-8 (median 5.5), tables 0-1 (median 0), references 34-49 (median 35.5). Per paper: Springer OA PDF 10.1007/978-3-032-32526-6_15 'SMT-Based Active Learning of Weighted Automata' (CAV 2026): 7,668 words, 4 fig, 0 tab, 36 refs; Springer OA PDF 10.1007/978-3-032-32526-6_3 'String Solving with Stabilization and Transducers' (CAV 2026): 9,992 words, 3 fig, 1 tab, 49 refs; Springer OA PDF 10.1007/978-3-032-32537-2_10 'Consistency-Based Software Diagnosis' (CAV 2026): 7,990 words, 8 fig, 0 tab, 35 refs; Springer OA PDF 10.1007/978-3-032-32537-2_24 'Tensor Probabilistic Model Checking of Finite-Horizon Markov Chains' (CAV 2026): 7,934 words, 7 fig, 0 tab, 34 refs. URLs: https://link.springer.com/content/pdf/10.1007/978-3-032-32526-6_15.pdf, https://link.springer.com/content/pdf/10.1007/978-3-032-32526-6_3.pdf, https://link.springer.com/content/pdf/10.1007/978-3-032-32537-2_10.pdf, https://link.springer.com/content/pdf/10.1007/978-3-032-32537-2_24.pdf.
- Proposed: min_body_words 7000, min_figures 3, min_tables 0, min_references 30.

### Open questions

- springer_ai_text: The Springer AI policy link redirected to the general editorial-policies page; its AI section was not found in the fetched text.
- lncs_guidelines: LNCS author guidelines page not re-read; font requirement taken from the CAV submission instructions.
- doi_checker: CAV plans a DOI-checking tool before the deadline; not yet available.
- sample_extra_text: Word counts of the Springer PDFs include the open-access licence paragraph and running heads.

## `lics` — ACM/IEEE Symposium on Logic in Computer Science (LICS)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-033, field CS / PL — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://lics.siglog.org/lics27/cfp.php
- lipics_url: https://drops.dagstuhl.de/entities/series/LIPIcs
- lics2026_cfp_url: https://lics.siglog.org/lics26/cfp.php

### Values and where they come from

- Publisher: Latest call: LICS 2027 (42nd LICS, 21-24 June 2027, UQAM Montreal; titles and short abstracts 2027-01-14, full papers 2027-01-21). Proceedings in LIPIcs since LICS 2026 (vol. 380, DOIs 10.4230/LIPIcs.LICS.2026.*); earlier proceedings were published by IEEE. LICS 2026 submissions used the ACM sigconf 2-column format with a LIPIcs camera-ready; LICS 2027 submits in LIPIcs format.
- Page limit: 22 — Submission at most 22 pages in LIPIcs format, excluding references; a clearly marked appendix may be added.
- Camera-ready: None
- Abstract: No limit for the paper's abstract; a title and a short abstract of about 100 words must be registered by 2027-01-14.
- Anonymous review: False — New for 2027: single-blind; the submitted version must be posted on arXiv within one week after the deadline.
- Review: Single-blind (new for 2027); author response; Associate Chairs coordinate reviews
- Checklist: None — No checklist. At most three submissions per person, at most one with no author who has published at LICS; arXiv posting of the submitted version within one week of the deadline is mandatory.
- AI policy: LICS 2027: 'Authors may use large language models (LLMs) and other generative AI tools when preparing their papers. Any substantive use, such as generating text, proofs, code, or ideas, must be disclosed in the paper, in a well-marked heading at the end of the paper (before references). Minor edits to the authors' own text, such as correcting grammar or improving clarity, do not need to be disclosed.'
- AI declaration placement: Well-marked heading at the end of the paper, before the references (substantive use only)
- Supplementary: Clearly labelled appendix with detailed proofs, consulted at the PC's discretion.
- Dual submission: Results must be unpublished and not submitted elsewhere (including other symposia or workshops); the chairs must be told in advance about closely related work submitted to a conference or journal.
- Deadlines: titles_abstracts 2027-01-14, paper 2027-01-21, author_response 2027-03-25 to 2027-03-28, notification 2027-04-15
- Template: LIPIcs LaTeX class (Dagstuhl) (https://drops.dagstuhl.de/entities/series/LIPIcs)
- Formatting: font: Latin Modern Roman/Sans embedded in the LICS 2026 LIPIcs PDFs (class default, not a stated rule); font_size: body set in the class, not stated; page_size: A4 (595 x 842 pt) in the sampled PDFs; margins set by the class, not read; PaperFactory default. LIPIcs class version for 2027 not confirmed.
- Captions: LIPIcs captions have a bold label without punctuation ('Figure 1 Illustration of ...') in the LICS 2026 PDFs. No table appeared in the four samples, so the table caption form and position are the LIPIcs pattern assumed, not observed.

### Reference style

- Bundled renderer: `lipics`. Set 2026-12-18; the research notes below describe the gap it closes. The stored examples print the LIPIcs bare-number label ('3 Christophe Andrieu ...').

- Style: LIPIcs (plainurl BibTeX style): numbered, alphabetical; renderer: None
- Renderer gap: Closest renderer: 'cvf'. LIPIcs lists print the bare number in the margin ('3   Christophe Andrieu and ...'; the text cites [3]) and 'Given Surname and Given Surname. Title. Journal, Volume(Issue):first–last, Year. doi:10.xxxx/yyyy.' with the DOI as 'doi:...' and a final period; 'cvf' prints '[n] ' labels and 'https://doi.org/10.xxxx' with no final period. With '[n] ' labels the stored examples equal the 'cvf' output once 'doi:X.' is written as 'https://doi.org/X' (checked). arXiv items read 'arXiv:2012.14881.'; URLs read 'URL: https://....'.
- In-text: Numeric in square brackets [12]
- Examples source: [3] Andrieu and [7] Cho from 'A categorical account of the Metropolis-Hastings algorithm' (LIPIcs.LICS.2026.32); [3] Andréka from 'Guarded Negation Transitive Closure Logic' (LIPIcs.LICS.2026.43). Written with '[n] ' labels because the reference parser needs a bracketed label; the PDF prints the bare number. Line breaks joined. Every DOI returned 200 from api.crossref.org on 2026-12-18 and verify_references() reported 'verified'.

Crossref checks:

- https://doi.org/10.1214/20-AOS2008 (api.crossref.org/works/10.1214/20-AOS2008 returned 200 on 2026-12-18; Crossref: Andrieu 2021, vol. 49, issue 4, pp. 1958-1981; closest renderer output equals the example after the gap transformation: True)
- https://doi.org/10.1017/S0960129518000488 (api.crossref.org/works/10.1017/S0960129518000488 returned 200 on 2026-12-18; Crossref: Cho 2019, vol. 29, issue 7, pp. 938-971; closest renderer output equals the example after the gap transformation: True)
- https://doi.org/10.1023/A:1004275029985 (api.crossref.org/works/10.1023/A:1004275029985 returned 200 on 2026-12-18; Crossref: Andréka 1998, vol. 27, issue 3, pp. 217-274; closest renderer output equals the example after the gap transformation: True)

### Accepted-paper statistics (min_* values)

- Method: pdftotext; words = alphabetic tokens before the References heading (includes title, abstract, captions, table text, code listings and math identifiers, so prose is lower); figures/tables = highest 'Fig. N'/'Figure N'/'Table N' caption number before References; references = last list label, or a year-pattern count for author-year lists (approximate).
- Sampled 4 accepted papers (LIPIcs vol. 380, LICS 2026 camera-ready PDFs, 26-30 pages including references): 9,895-13,471 (median 11,627) words before References. 8,000 is set below the lowest sample because the counts include math identifiers and captions.
- Figures 0-10 (median 4), tables 0-0 (median 0), references 38-48 (median 40). Per paper: LIPIcs PDF 10.4230/LIPIcs.LICS.2026.32 'A categorical account of the Metropolis-Hastings algorithm' (26 pp.): 9,895 words, 0 fig, 0 tab, 38 refs; LIPIcs PDF 10.4230/LIPIcs.LICS.2026.43 'Guarded Negation Transitive Closure Logic' (29 pp.): 13,471 words, 7 fig, 0 tab, 48 refs; LIPIcs PDF 10.4230/LIPIcs.LICS.2026.59 'Generalized Decidability via Brouwer Trees' (27 pp.): 11,367 words, 1 fig, 0 tab, 40 refs; LIPIcs PDF 10.4230/LIPIcs.LICS.2026.76 'Fixed-parameter tractable inference for discrete probabilistic programs' (30 pp.): 11,887 words, 10 fig, 0 tab, 40 refs. URLs: https://drops.dagstuhl.de/storage/00lipics/lipics-vol380-lics2026/LIPIcs.LICS.2026.32/LIPIcs.LICS.2026.32.pdf, https://drops.dagstuhl.de/storage/00lipics/lipics-vol380-lics2026/LIPIcs.LICS.2026.43/LIPIcs.LICS.2026.43.pdf, https://drops.dagstuhl.de/storage/00lipics/lipics-vol380-lics2026/LIPIcs.LICS.2026.59/LIPIcs.LICS.2026.59.pdf, https://drops.dagstuhl.de/storage/00lipics/lipics-vol380-lics2026/LIPIcs.LICS.2026.76/LIPIcs.LICS.2026.76.pdf.
- Proposed: min_body_words 8000, min_figures 0, min_tables 0, min_references 30.

### Open questions

- camera_ready: No camera-ready page limit or LIPIcs author-kit version stated in the 2027 call.
- submission_site: Submission link 'will be announced in due course'.
- acm_ieee_policies: LICS is ACM/IEEE-sponsored but the call cites no ACM or IEEE AI policy; only its own rule is recorded.
- word_counts: LIPIcs counts include math identifiers, front matter and theorem labels; prose is lower.

## `focs` — IEEE Symposium on Foundations of Computer Science (FOCS)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-017, field CS / Alg — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- https://focs.computer.org/2026/call-for-papers/ (via WebFetch; curl blocked by Cloudflare)

### Values and where they come from

- Page limit: None — No page limit: 'authors are encouraged to use the full version of their paper as the submission'. Material other than the abstract, references and the first ten pages after the title page is read at the committee's discretion.
- Camera-ready: None
- Abstract: No word limit; 'The abstract should summarize the paper's contributions.'
- Review: Double-blind (FOCS 2026): submissions must not reveal author identity; important references must not be omitted or anonymised; no acknowledgements at submission
- Checklist: None
- AI policy: FOCS 2026: only humans may be authors; use of LLMs or other generative AI tools to generate or materially affect substantive content should be disclosed at submission in an 'AI Disclosure' statement placed at the end of the paper (tool, affected parts; methodological use also described in the body). Minor copy-editing needs no disclosure. Authors are responsible for errors, plagiarism and fabricated ('hallucinatory') references. Complements IEEE's policy on AI-generated text.
- Supplementary: No separate supplementary upload described; the full version (with proofs) is the submission. Accepted authors are expected to make full papers with proofs publicly available by the camera-ready deadline.
- Dual submission: Work published or scheduled for publication before November 2026 in conference proceedings or a journal is not considered; simultaneous submission to another conference with published proceedings or a journal is not allowed.
- Template: No template prescribed (any LaTeX class meeting the typesetting rules) (None)
- Formatting: Call: '11-point or larger fonts, in a single-column, single-space (between lines) format with ample spacing throughout and at least 1-inch margins all around, on letter-size (8 1/2 x 11 inch) paper.' Font face not prescribed (null). Camera-ready (IEEE CS proceedings) format not stated in the call.
- Captions: No caption rule in the call. 'Figure N:' in 9 captions of 2504.06700 (LaTeX article default); 2510.17645 prints 'Figure N' without colon. No tables in the sample, so the table style is the article-class default, not observed.

### Reference style

- Bundled renderer: `alpha`. Set 2026-12-18; the research notes below describe the gap it closes.

- Style: BibTeX alpha / alphaurl (alphanumeric labels, recommended); renderer: None
- Renderer gap: No existing renderer prints alphanumeric labels. Needed: '[BDS22] Firstname Surname, Firstname Surname, and Firstname Surname. Title. Journal, V(N):a–b, YEAR. doi:10.xxxx/yyyy.' - label = first letters of up to three surnames (+ when more) and two-digit year, list sorted by label; body as in `cvf` (full given names, ', and', 'Journal, V(N):a–b, YEAR.'), with alphaurl appending 'doi:<DOI>.' instead of the https://doi.org/ URL that `cvf` prints. Without an explicit renderer PaperFactory falls back to its generic numbered style.
- Examples source: [BDS22] from 'Collapsing Catalytic Classes' (FOCS 2025, https://arxiv.org/pdf/2504.08444); [BM77] and [Bom65] from 'Near-Optimal Property Testers for Pattern Matching' (FOCS 2025, https://arxiv.org/pdf/2510.17645). Line breaks joined. Dropped [BKLS18] Buhrman et al. (printed 2018, Crossref issued 2017).

Crossref checks:

- focs_bisoyi: https://doi.org/10.1016/j.tcs.2022.04.005 (api.crossref.org/works/10.1016/j.tcs.2022.04.005 returned 200 on 2026-12-18)
- focs_boyer: https://doi.org/10.1145/359842.359859 (api.crossref.org/works/10.1145/359842.359859 returned 200 on 2026-12-18)
- focs_bombieri: https://doi.org/10.1112/S0025579300005313 (api.crossref.org/works/10.1112/S0025579300005313 returned 200 on 2026-12-18)
- focs_buhrman_dropped: https://doi.org/10.1007/s00224-017-9784-7 (api.crossref.org/works/10.1007/s00224-017-9784-7 returned 200 on 2026-12-18)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext`; words = alphabetic tokens before the last References/Bibliography heading (includes title, abstract, captions, table text and, in full versions, any appendix placed before the references); figures/tables = highest 'Figure N'/'Fig. N'/'Table N' number before References; references = highest numbered label, or count of alphanumeric labels (script: conf_s2/work/tools/stats.py).
- Sampled 4 FOCS 2025 papers (arXiv full versions): 6,863-23,955 words before References (median about 13,150). 6,000 sits just below the shortest (15-page) paper.
- FOCS 2025 sample (arXiv full versions; DOIs from Crossref): 2410.23225 Deterministic Counting from Coupling Independence (10.1109/focs63196.2025.00036) 11,926 words / 0 figures / 0 tables / 43 refs; 2504.06700 Handling LP-Rounding for Hierarchical Clustering (…00060) 14,368 / 9 / 0 / 34; 2504.08444 Collapsing Catalytic Classes (…00025) 6,863 / 0 / 0 / 28; 2510.17645 Near-Optimal Property Testers for Pattern Matching (…00086) 23,955 / 3 / 0 / about 19 (alphanumeric labels counted by hand). Figures 0-9 and tables 0 in every paper, so no figure or table minimum is imposed.
- Proposed: min_body_words 6000, min_figures 0, min_tables 0, min_references 15.

### Open questions

- access: focs.computer.org returns a Cloudflare block to curl; the call was read through WebFetch (quoted text), the IEEE AI-policy link target was not captured.
- focs_2027: FOCS 2027 call not yet posted; values are from FOCS 2026.
- camera_ready: Camera-ready format and page allowance (IEEE CS proceedings) not stated in the call.
- sample: Accepted-paper counts use arXiv full versions (IEEE Xplore copies are not open access).

## `stoc` — ACM Symposium on Theory of Computing (STOC)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-061, field CS / Alg — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- https://acm-stoc.org/stoc2027/stoc2027-cfp.html
- https://acm-stoc.org/stoc2027/
- https://acm-stoc.org/stoc2027/stoc2027-policy-explanations.pdf
- https://acm-stoc.org/stoc2027/stoc2027-LLM_feedback.html

### Values and where they come from

- Page limit: None — No page limit; the full version is encouraged. Material beyond the abstract, table of contents and first twelve pages is read at the committee's discretion. Proceedings version: 12 pages (ACM sigconf).
- Camera-ready: 12
- Abstract: 'an abstract of a few paragraphs summarizing the paper's contributions'; no word limit.
- Review: Not anonymous (STOC 2027 experiment): names and affiliations of all authors in the submission; all submissions posted publicly; review confidential
- Checklist: None
- AI policy: STOC 2027: only humans may be authors; use of LLMs or other generative AI tools to generate or materially affect substantive content must be disclosed at submission in an 'AI methodology' statement at the end of the paper (tool and affected parts; methodological use described in the body). Minor copy-editing needs no disclosure; AI use is not weighed in evaluation. Authors are responsible for errors and fabricated ('hallucinatory') references. Authors must consent to reviewers using LLMs on the public submission.
- Supplementary: Mandatory 20-30 minute video explaining the work (due two weeks after the paper deadline; seen only by PC and reviewers). No separate supplementary material; the full version is the submission.
- Dual submission: SIGACT policy: no work previously published in proceedings or journals or scheduled for publication before July 2027 (Science and Nature excepted); no simultaneous submission to another conference with published proceedings or a journal.
- Template: Submission: no template (11-pt single-column); camera-ready: ACM acmart v2.16+ \documentclass[sigconf,screen]{acmart} (https://www.acm.org/publications/proceedings-template)
- Formatting: Call: '11-point or larger fonts, in a single-column, single-space (between lines) format with ample spacing throughout and 1-inch margins all around, on letter-size (8 1/2 x 11 inch) paper.' Font face not prescribed (null). Camera-ready is two-column acmart sigconf.
- Captions: No caption rule in the call. 'Figure N:' (9) and 'Table N:' (2) in the STOC 2026 arXiv sample; the same form as acmart sigconf.

### Reference style

- Bundled renderer: `alpha`. Set 2026-12-18; the research notes below describe the gap it closes. Renderer `alpha` (submission form). The camera-ready (acmart sigconf with ACM-Reference-Format) matches renderer `acm`. ACM article numbers printed as pages ('13–es') are not parsed. Dropped the Andersson and Thorup 2007 entry (10.1145/1236457.1236460): the ACM article-number page '13–es' is not parsed.

- Style: BibTeX alpha / alphaurl (alphanumeric labels, recommended for submission); ACM-Reference-Format in the acmart proceedings version; renderer: None
- Renderer gap: Submission: no existing renderer prints alphanumeric labels ('[AFK84] Firstname Surname, Firstname Surname, and Firstname Surname. Title. Journal, V(N):a–b, YEAR.'; body as in `cvf`, label = surname initials + two-digit year, list sorted by label). The camera-ready (acmart sigconf with the ACM Reference Format BibTeX style) matches the existing `acm` renderer, which could be set instead if PaperFactory targets the proceedings version. The call also asks authors to avoid 'et al.' in citations and name all surnames.
- Examples source: From 'Compressing Dynamic Fully Indexable Dictionaries in Word-RAM' (STOC 2026, https://arxiv.org/pdf/2603.23119); line breaks joined. DOIs added from Crossref (not printed). Dropped [ADS16] Arroyuelo et al. (printed 2016, Crossref issued 2015). ACM DL copies (acmart) could not be fetched.

Crossref checks:

- stoc_ajtai: https://doi.org/10.1016/s0019-9958(84)80015-7 (api.crossref.org/works/10.1016/s0019-9958(84)80015-7 returned 200 on 2026-12-18)
- stoc_andersson: https://doi.org/10.1145/1236457.1236460 (api.crossref.org/works/10.1145/1236457.1236460 returned 200 on 2026-12-18)
- stoc_arroyuelo_dropped: https://doi.org/10.1007/s00453-015-9969-x (api.crossref.org/works/10.1007/s00453-015-9969-x returned 200 on 2026-12-18)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext`; words = alphabetic tokens before the last References/Bibliography heading (includes title, abstract, captions, table text and, in full versions, any appendix placed before the references); figures/tables = highest 'Figure N'/'Fig. N'/'Table N' number before References; references = highest numbered label, or count of alphanumeric labels (script: conf_s2/work/tools/stats.py).
- Sampled 4 STOC 2026 papers (arXiv full versions): 10,730-20,654 words before References (median about 13,800). 8,000 is a floor below the shortest full version and near a 12-page two-column proceedings paper.
- STOC 2026 sample (arXiv full versions; proceedings DOIs 10.1145/3798129.*): 2512.19515 Negations Are Powerful Even in Small Depth (.3800911) 14,994 words / 0 figures / 0 tables / 66 refs; 2510.09002 Planar Length-Constrained Minimum Spanning Trees (.3800861) 20,654 / 8 / 0 / 43; 2603.23119 Compressing Dynamic Fully Indexable Dictionaries in Word-RAM (.3800839) 12,588 / 1 / 2 / 43; 2510.00076 Private Learning of Littlestone Classes, Revisited (.3800924) 10,730 / 0 / 0 / 29.
- Proposed: min_body_words 8000, min_figures 0, min_tables 0, min_references 25.

### Open questions

- video_deadline: The call gives 2026-11-16 in its dates list and 2026-11-17 at the top; the home page says 2026-11-17.
- renderer_choice: Submission recommends alpha labels, proceedings use ACM-Reference-Format (`acm`); which one PaperFactory should render is a project decision.
- sample: Accepted-paper counts use arXiv full versions (ACM DL PDFs returned an HTML challenge page).

## `soda` — ACM-SIAM Symposium on Discrete Algorithms (SODA)

Added 2026-12-18; checked 2026-12-22.

### Update 2026-12-22

This replaces the older values below where they differ.

- SODA 2027 camera-ready page read (https://sites.google.com/view/soda2027cameraready/home, contact address of the SODA27 chairs): no page length restriction, SIAM single-column proceedings style, 2027 copyright stamp, final version due 2026-10-16 AoE, rules on what the final version may leave out.
- siam.org and epubs.siam.org still return HTTP 403. No page limit for submissions, the ten-page reading rule and lightweight double-blind reviewing come from a search excerpt of the SIAM submission page. Font, margins and AI policy remain null.

### KIISE grade

- S (최우수), list no. 2024-S-059, field CS / Alg — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- https://www.siam.org/conferences-events/siam-conferences/soda27/submissions/ (HTTP 403)
- https://soda27.hotcrp.com/ (registration closed)
- https://followthearc.org/venues/soda

### Values and where they come from

- Page limit: None — Unknown: the SODA 2027 submission page returned HTTP 403 and no other source quoted the page rules.
- Camera-ready: None
- Abstract: Not confirmed (official page not readable).
- Review: None
- Checklist: None
- AI policy: None
- Supplementary: None
- Dual submission: Search excerpt of the SIAM page: results previously published in another conference proceedings or journal, or scheduled for publication prior to SODA, will not be accepted.
- Template: None (None)
- Formatting: Only the PDF rule is confirmed (search excerpt of the SIAM submissions page). Template, layout, font, page size and margins unknown.
- Captions: Observed in the arXiv sample: 'Figure N:' (11) and 'Figure N.' (11); no tables. Not a SODA rule.

### Reference style

- Bundled renderer: `cvf`. Dropped Andreae 1986 (10.1016/0095-8956(86)90026-2): a book-like tail without volume punctuation that other renderers read back as a different type, so it fails the cross-style round-trip test.

- Style: Not prescribed in any readable source; plain/plainurl-like numbered lists observed in accepted papers; renderer: cvf
- Examples source: From 'Centered colorings in minor-closed graph classes' (SODA 2026, https://arxiv.org/pdf/2411.02122); line breaks joined. `cvf` reproduces both verbatim. Other sampled SODA papers use alphanumeric labels (2510.01916, 2504.00544), so the format is the authors' choice in the arXiv versions; the SIAM-typeset proceedings were not readable (epubs.siam.org not fetched).

Crossref checks:

- soda_andreae: https://doi.org/10.1016/0095-8956(86)90026-2 (api.crossref.org/works/10.1016/0095-8956(86)90026-2 returned 200 on 2026-12-18)
- soda_eppstein: https://doi.org/10.7155/jgaa.00014 (api.crossref.org/works/10.7155/jgaa.00014 returned 200 on 2026-12-18)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext`; words = alphabetic tokens before the last References/Bibliography heading (includes title, abstract, captions, table text and, in full versions, any appendix placed before the references); figures/tables = highest 'Figure N'/'Fig. N'/'Table N' number before References; references = highest numbered label, or count of alphanumeric labels (script: conf_s2/work/tools/stats.py).
- Sampled 4 SODA 2026 papers (arXiv full versions): 12,275-20,387 words before References (median about 15,400). 8,000 is a conservative floor.
- SODA 2026 sample (arXiv full versions; DOIs 10.1137/1.9781611978971.*): 2411.02122 Centered colorings in minor-closed graph classes (.8) 12,275 words / 10 figures / 0 tables / 16 refs; 2510.01916 Short circuit walks in fixed dimension (.23) 14,409 / 5 / 0 / 32; 2507.13296 Efficiently Constructing Sparse Navigable Graphs (.59) 16,347 / 6 / 0 / 56; 2504.00544 Expander Pruning with Polylogarithmic Worst-Case Recourse and Update Time (.103) 20,387 / 2 / 0 / 27.
- Proposed: min_body_words 8000, min_figures 1, min_tables 0, min_references 15.

### Open questions

- access: siam.org returned HTTP 403 to curl and WebFetch; format, page limit, anonymity, AI policy, supplementary and template are unknown and left null.
- dates: Deadline taken from third-party trackers (followthearc.org, getpaperpilot.com, ccfddl.com).
- reference_style: Renderer `cvf` matches the observed arXiv entries only; the SIAM-typeset proceedings style was not checked.
- sample: Accepted-paper counts use arXiv full versions.

## `socg` — International Symposium on Computational Geometry (SoCG)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-058, field CS / Alg — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- https://cgweek27.computational-geometry.org/contribute/
- https://computational-geometry.org/cg-week/socg
- https://doi.org/10.4230/LIPIcs.SoCG.2026

### Values and where they come from

- Page limit: None — Line limit, not pages: at most 500 lines excluding front matter (title), references and a clearly marked appendix, but including abstract, algorithms, tables and captions (counted by the socg-lipics class). The final version has the same 500-line limit and no appendix. About 15 LIPIcs pages in the SoCG 2026 sample.
- Camera-ready: None
- Abstract: 'a short abstract'; no word limit. Abstract lines count toward the 500-line limit.
- Review: Lightweight double-blind (no names, affiliations, funding or e-mails; self-references in third person; anonymous links for software/data; preprints and talks allowed)
- Checklist: None
- AI policy: SoCG 2027: all authors must be human and are responsible for integrity, accuracy and originality. Authors who use AI tools to generate, derive or substantially construct any major technical contribution must disclose it in a dedicated section titled 'AI Statement' placed just below the references, and in the submission form; the statement stays in the final version and is used only for statistics. Routine assistance (code completion, proofreading, grammar) needs no disclosure. Authors must consent to reviewers' LLM use; ACM retraction policy applies.
- Supplementary: Clearly marked appendix or supplemental data (source code, test data, proofs) for full reproducibility; not part of the proceedings. Final versions must put such material in persistent public storage (arXiv, HAL, Zenodo, Software Heritage) and reference it.
- Dual submission: No results published or accepted in another conference with proceedings, no simultaneous submission to a conference with proceedings (EuroCG allowed, CCCG not), no results accepted by a journal at submission time.
- Template: socg-lipics-v2021.cls (V0.9, 2022-09-19; wrapper around the LIPIcs class) with option 'anonymous' (https://computational-geometry.org/documents/socg-lipics-v2021.cls)
- Formatting: LIPIcs author instructions: https://www.dagstuhl.de/en/publishing/series/details/lipics#author. Font, size and margins are set by the LIPIcs class (not read; left null). Page size A4 is the LIPIcs page (pdfinfo of SoCG 2026 PDFs not re-checked for this field).
- Captions: LIPIcs prints 'Figure N' / 'Table N' with no colon or period (21 figure and 3 table captions in the sample). Table caption above the table in LIPIcs.SoCG.2026.10; figure position is the LIPIcs default (below), not restated in the call.

### Reference style

- Bundled renderer: `lipics`. Set 2026-12-18; the research notes below describe the gap it closes.

- Style: LIPIcs (plainurl BibTeX style): numbered, alphabetical, DOIs as 'doi:'; renderer: None
- Renderer gap: No existing renderer. LIPIcs prints a bare number label in the margin ('16 David Kirkpatrick. Title. Journal, V(N):a–b, YEAR. doi:10.xxxx/yyyy.'): full given names, ', and', 'Journal, V(N):a–b, YEAR.' as in `cvf`, but the label is a bare number (no brackets or period) and the DOI is appended as 'doi:<DOI>.' (with final period) where `cvf` prints 'https://doi.org/<DOI>' without a period. The call also asks authors to avoid 'et al.' in citations.
- Examples source: [16], [22] from LIPIcs.SoCG.2026.40 (https://drops.dagstuhl.de/storage/00lipics/lipics-vol367-socg2026/LIPIcs.SoCG.2026.40/LIPIcs.SoCG.2026.40.pdf); [6] from LIPIcs.SoCG.2026.60. Labels read with pdftotext -layout; line breaks joined.

Crossref checks:

- socg_kirkpatrick: https://doi.org/10.1137/0212002 (api.crossref.org/works/10.1137/0212002 returned 200 on 2026-12-18)
- socg_mitchell: https://doi.org/10.1137/0216045 (api.crossref.org/works/10.1137/0216045 returned 200 on 2026-12-18)
- socg_andoni: https://doi.org/10.1145/1327452.1327494 (api.crossref.org/works/10.1145/1327452.1327494 returned 200 on 2026-12-18)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext`; words = alphabetic tokens before the last References/Bibliography heading (includes title, abstract, captions, table text and, in full versions, any appendix placed before the references); figures/tables = highest 'Figure N'/'Fig. N'/'Table N' number before References; references = highest numbered label, or count of alphanumeric labels (script: conf_s2/work/tools/stats.py).
- Sampled 4 SoCG 2026 LIPIcs papers (final versions): 7,318-7,819 words before References (median about 7,440, includes front matter and captions). 6,000 leaves margin for figure-heavy papers within 500 lines.
- SoCG 2026 sample (LIPIcs vol. 367 PDFs from drops.dagstuhl.de): LIPIcs.SoCG.2026.10 Fast Free Resolutions of Bifiltered Chain Complexes 7,819 words / 15 figures / 2 tables / 26 refs; .25 The Typical Algebraic Shifting of Graphs and Surfaces 7,442 / 3 / 0 / 28; .40 Computing the Intrinsic Delaunay Triangulation of a Closed Polyhedral Surface 7,318 / 4 / 0 / 32; .60 Space-Efficient Approximate Spherical Range Counting in High Dimensions 7,440 / 0 / 1 / 39.
- Proposed: min_body_words 6000, min_figures 0, min_tables 0, min_references 20.

### Open questions

- page_limit: page_limit is null because the limit is 500 lines; PaperFactory's page-estimate warning does not apply. A line-count gate is not implemented.
- font_margins: LIPIcs class font, size and margins not read (null).

## `podc` — ACM Symposium on Principles of Distributed Computing (PODC)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-044, field CS / HPC — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- https://www.podc.org/podc2027/call-for-papers/
- https://www.podc.org/

### Values and where they come from

- Page limit: 15 — Regular papers: at most 15 pages including title and abstract, excluding references; additional material (even a full version) as an appendix. Brief announcements: at most 5 pages including title, abstract and references (title starts 'Brief Announcement: ').
- Camera-ready: 10
- Abstract: 'a brief abstract summarizing the submission's contributions'; no word limit.
- Review: Not anonymous (PODC 2027): names and affiliations required; all submissions posted publicly; rebuttal for all reviewed submissions
- Checklist: None
- AI policy: PODC 2027: only humans may be authors and they are responsible for accuracy, correctness, originality and references. Substantive AI use must be disclosed at submission and in a section at the end of the paper (tools, affected parts, how used; AI in the research itself described as methodology), e.g. 'AI methodology: We used [Tool Name] to assist with ...'. Minor copy-editing needs no disclosure. Prompt injection is grounds for rejection.
- Supplementary: Appendix (may contain the full version) read at the committee's discretion.
- Dual submission: No concurrent submission of the same material to journals or conferences with proceedings.
- Template: 11-pt single-column, or ACM acmart v1.80+ \documentclass[acmsmall,nonacm]{acmart}; proceedings: two-column ACM format (https://www.acm.org/publications/proceedings-template)
- Formatting: Call: '11-point or larger fonts, in a single-column, single-spaced format with ample spacing throughout and 1-inch margins all around' or acmart acmsmall,nonacm. Page size not stated (null). Font face not prescribed.
- Captions: acmart acmsmall (the submission option) prints 'Fig. N.' and 'Table N.' (8 'Fig. N.', 2 'Table N.' in the sample); the two-column sigconf proceedings print 'Figure N:' / 'Table N:'. Other sampled arXiv versions use 'Figure N:'.

### Reference style

- Bundled renderer: `acm`.

- Style: ACM-Reference-Format (acmart): numbered; renderer: acm
- Examples source: From 'From Few to Many Faults: Optimal Adaptive Byzantine Agreement' (PODC 2026, acmart acmsmall arXiv copy https://arxiv.org/pdf/2505.19989); line breaks joined. DOIs added from Crossref (not printed). Dropped [8] Boneh et al. and [25] Fischer et al.: current acmart prints 'doi:10.xxxx' and keeps the month '(Sept. 2004)', while `acm` prints 'https://doi.org/10.xxxx' and no month. Other sampled PODC arXiv versions use alphanumeric or SIAM-like styles; the call prescribes no reference style.

Crossref checks:

- podc_dolev: https://doi.org/10.1145/96559.96565 (api.crossref.org/works/10.1145/96559.96565 returned 200 on 2026-12-18)
- podc_radhakrishnan: https://doi.org/10.1137/s0895480197329508 (api.crossref.org/works/10.1137/s0895480197329508 returned 200 on 2026-12-18)
- podc_boneh_dropped: https://doi.org/10.1007/s00145-004-0314-9 (api.crossref.org/works/10.1007/s00145-004-0314-9 returned 200 on 2026-12-18)
- podc_fischer_dropped: https://doi.org/10.1145/3149.214121 (api.crossref.org/works/10.1145/3149.214121 returned 200 on 2026-12-18)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext`; words = alphabetic tokens before the last References/Bibliography heading (includes title, abstract, captions, table text and, in full versions, any appendix placed before the references); figures/tables = highest 'Figure N'/'Fig. N'/'Table N' number before References; references = highest numbered label, or count of alphanumeric labels (script: conf_s2/work/tools/stats.py).
- Sampled 4 PODC 2026 papers (arXiv versions): 5,492-13,612 words before References (median about 10,500); the 5,492 paper places its appendices after the references, so it measures the main body only. 5,000 fits a 15-page main body.
- PODC 2026 sample (arXiv; proceedings DOIs 10.1145/3796701.*): 2505.19989 From Few to Many Faults: Optimal Adaptive Byzantine Agreement (.3815964) 12,436 words / 2 figures / 1 table / 38 refs; 2605.19157 Meta-Theorems for Cuttable Distributed Problems (.3815958) 5,492 / 1 / 0 / 33; 2502.05591 Round and Resilience-Optimal Approximate Agreement on Trees and Block Graphs (.3815967) 13,612 / 6 / 0 / 41; 2510.19972 New Hardness Results for the LOCAL Model via a Simple Self-Reduction (.3815938) 8,516 / 0 / 1 / 29.
- Proposed: min_body_words 5000, min_figures 0, min_tables 0, min_references 25.

### Open questions

- page_size: Page size not stated for the single-column option.
- doi_form: acmart prints DOIs as 'doi:10.xxxx'; the `acm` renderer prints 'https://doi.org/10.xxxx' (KDD examples carried no DOIs either).
- sample: Accepted-paper counts use arXiv versions (ACM DL PDFs returned an HTML challenge page).

## `crypto` — International Cryptology Conference (CRYPTO)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-010, field CS / Sec — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- https://crypto.iacr.org/2027/callforpapers.php
- https://crypto.iacr.org/2027/papersubmission.php
- https://iacr.org/policy/AIPolicy.html

### Values and where they come from

- Page limit: 30 — Main body at most 30 pages in Springer LNCS format, excluding bibliography; any amount of clearly marked supplementary material (appendix or separate files) that reviewers need not read. Do not modify LNCS fonts, sizes or margins; page numbers required.
- Camera-ready: 30
- Abstract: 'a short abstract'; no word limit.
- Review: Anonymous (blind refereeing); authors known to PC chairs only; prescreening, two review rounds with author response
- Checklist: None
- AI policy: Crypto 2027 follows the IACR generative-AI policy (revised 2026-11-10): authors must be human; at submission authors classify AI use as 'Predominantly AI-generated work', 'Substantial AI contribution' or 'Limited or no AI contribution' (the designation is displayed in the article) and choose whether reviewers may upload the manuscript to AI tools; detailed description of AI use (model, version, prompts) strongly encouraged. A single independent AI review may be added unless 'No AI upload' is chosen.
- Supplementary: Any amount of clearly marked supplemental material (appendix or separate files); reviewers not required to read it.
- Dual submission: No substantial duplication of published work or parallel submission to a journal or conference/workshop with proceedings; IACR irregular-submission policy enforced.
- Template: Springer LNCS (llncs class), LaTeX required; BibTeX splncs04 strongly recommended; CryptoBib encouraged (https://www.springer.com/gp/computer-science/lncs/conference-proceedings-guidelines)
- Formatting: LNCS defaults must not be changed; page numbers required (\pagestyle{plain}). font/font_size: llncs default (10 pt Computer Modern), not restated by Crypto. Page size and margins set by llncs (null).
- Captions: LNCS (llncs) convention 'Fig. N.' / 'Table N.'; the CRYPTO arXiv sample has few captions (one 'Figure N:' in a non-LNCS full version), so the style is the llncs default, confirmed in the EUROCRYPT 2026 LNCS sample.

### Reference style

- Bundled renderer: `lncs`. Dropped Brooksbank et al. (10.1090/tran/7884): the abbreviation 'Trans. Amer. Math. Soc.' does not expand back to the same journal, so it fails the cross-style round-trip test.

- Style: Springer LNCS (splncs04): numbered; renderer: lncs
- Examples source: From 'Highway to Hull: An Algorithm for Solving the General Matrix Code Equivalence Problem' (CRYPTO 2025, LNCS layout, https://arxiv.org/pdf/2504.01230); line breaks joined. `lncs` reproduces all three verbatim. DOIs added from Crossref (not printed). Three of four sampled arXiv versions use alphanumeric labels; splncs04 is only 'strongly recommended'.

Crossref checks:

- crypto_brooksbank: https://doi.org/10.1090/tran/7884 (api.crossref.org/works/10.1090/tran/7884 returned 200 on 2026-12-18)
- crypto_grochow: https://doi.org/10.1137/21m1441110 (api.crossref.org/works/10.1137/21m1441110 returned 200 on 2026-12-18)
- crypto_leon: https://doi.org/10.1109/tit.1982.1056498 (api.crossref.org/works/10.1109/tit.1982.1056498 returned 200 on 2026-12-18)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext`; words = alphabetic tokens before the last References/Bibliography heading (includes title, abstract, captions, table text and, in full versions, any appendix placed before the references); figures/tables = highest 'Figure N'/'Fig. N'/'Table N' number before References; references = highest numbered label, or count of alphanumeric labels (script: conf_s2/work/tools/stats.py).
- Sampled 4 CRYPTO 2025 papers (arXiv full versions): 10,152-25,233 words before References (median about 17,600); the one in LNCS layout (32 pages) has 10,152. 8,000 suits a 30-page LNCS main body.
- CRYPTO 2025 sample (LNCS DOIs from Crossref, PDFs from arXiv): 2502.12491 PKE and ABE with Collusion-Resistant Secure Key Leasing (10.1007/978-3-032-01881-6_2) 25,233 words / 0 figures / 1 table / 53 refs; 2502.15629 Computationally Differentially Private Inner-Product Protocols Imply Oblivious Transfer (978-3-032-01884-7_6) 12,861 / 0 / 0 / 33; 2504.01230 Highway to Hull (978-3-032-01855-7_9) 10,152 / 2 / 0 / 30; 2502.07159 Pseudorandomness Properties of Random Reversible Circuits (978-3-032-01855-7_21) 22,372 / 3 / 0 / 25.
- Proposed: min_body_words 8000, min_figures 0, min_tables 0, min_references 20.

### Open questions

- page_rule_wording: The call says 'main body at most 30 pages, excluding bibliography'; the submission page says '30 pages excluding any auxiliary supporting material' and lists the appendix before the references 'within 30 pages'. The call (posted 2026-12-15) is taken as current.
- policy_revision: The call notes the IACR AI policy may be revised again after 2026-11-11.
- sample: Accepted-paper counts use arXiv full versions (Springer LNCS chapters not open access; ePrint PDFs behind a Cloudflare challenge).

## `eurocrypt` — International Conference on the Theory and Applications of Cryptographic Techniques (EUROCRYPT)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-015, field CS / Sec — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- https://eurocrypt.iacr.org/2027/callforpapers.php
- https://eurocrypt.iacr.org/2027/papersubmission.php
- https://eurocrypt.iacr.org/2027/aipolicy.php
- https://iacr.org/policy/AIPolicy.html

### Values and where they come from

- Page limit: 27 — At most 27 pages excluding references, LNCS format with default margins, line spacing and font (\documentclass{llncs} with no layout-changing package); page numbers required. Any amount of clearly marked supplementary material may follow the main body (reviewers need not read it).
- Camera-ready: 30
- Abstract: 'a short abstract'; no word limit.
- Review: Anonymous (no names, affiliations or obvious references); two-round review with rebuttal; early rejects may resubmit elsewhere after round one
- Checklist: None
- AI policy: Eurocrypt 2027 'AI tool policy' (generally following the ACM policy): generative-AI use to create text, images, tables, code etc. must be disclosed in the acknowledgements or elsewhere prominently, commensurate with the amount generated; grammar/spelling/basic editing stated in the acknowledgements; more extensive editing described (tool version, prompts) in the text, an appendix or supplementary material. Authors remain responsible for all content.
- Supplementary: Any amount of clearly marked supplementary material after the main body (code as a separate file); reviewers not required to read it; responses to prior IACR reviews encouraged there.
- Dual submission: No substantial duplication of published or parallel-submitted work (journal or conference/workshop with proceedings); no submission elsewhere before notification; IACR irregular-submission policy enforced.
- Template: Springer LNCS (\documentclass{llncs}, no other layout or font package), LaTeX2e mandatory; BibTeX splncs04 strongly recommended; CryptoBib encouraged (https://www.springer.com/gp/computer-science/lncs/conference-proceedings-guidelines)
- Formatting: Submission page: default margins, line spacing and font; \pagestyle{plain}; 'References should include DOIs where possible.' font/font_size: llncs default (10 pt Computer Modern), not restated. Page size and margins set by llncs (null).
- Captions: 'Fig. N.' and 'Table N.' in the LNCS-layout EUROCRYPT 2026 paper (hal-05634621); llncs places table captions above and figure captions below.

### Reference style

- Bundled renderer: `lncs`.

- Style: Springer LNCS (splncs04): numbered; DOIs where possible; renderer: lncs
- Examples source: From 'Reducing the Number of Qubits in Quantum Discrete Logarithms on Elliptic Curves' (EUROCRYPT 2026, LNCS layout, https://inria.hal.science/hal-05634621v1/file/2026-280.pdf); line breaks joined, journal case as printed. [1] Babbush et al. and [10] Ekerå print '(2018). https://doi.org/...' with a period before the DOI, which `lncs` now reproduces verbatim. Dropped [19] Gouzien et al. (10.1103/physrevlett.131.040602) and [26] Li et al. (10.1038/srep00260): their journal names are printed in lower case and do not survive the other renderers, so they fail the cross-style round-trip test.

Crossref checks:

- ec_gouzien: https://doi.org/10.1103/physrevlett.131.040602 (api.crossref.org/works/10.1103/physrevlett.131.040602 returned 200 on 2026-12-18)
- ec_li: https://doi.org/10.1038/srep00260 (api.crossref.org/works/10.1038/srep00260 returned 200 on 2026-12-18)
- ec_babbush_dropped: https://doi.org/10.1103/physrevx.8.041015 (api.crossref.org/works/10.1103/physrevx.8.041015 returned 200 on 2026-12-18)
- ec_ekera_dropped: https://doi.org/10.1007/s10623-020-00783-2 (api.crossref.org/works/10.1007/s10623-020-00783-2 returned 200 on 2026-12-18)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext`; words = alphabetic tokens before the last References/Bibliography heading (includes title, abstract, captions, table text and, in full versions, any appendix placed before the references); figures/tables = highest 'Figure N'/'Fig. N'/'Table N' number before References; references = highest numbered label, or count of alphanumeric labels (script: conf_s2/work/tools/stats.py).
- Sampled 4 EUROCRYPT 2026 papers (full versions on arXiv/HAL): 10,004-18,774 words before References (median about 13,500). 8,000 suits a 27-page LNCS main body.
- EUROCRYPT 2026 sample (LNCS DOIs from Crossref): 2510.06432 Proofs of No Intrusion (10.1007/978-3-032-25291-3_18) 15,937 words / 0 figures / 0 tables / 24 refs; HAL hal-05634406 Solving the Shortest Vector Problem in 2^0.63269n+o(n) Time on Random Lattices (978-3-032-25327-9_4) 10,004 / 2 / 0 / 43; HAL hal-05634621 Reducing the Number of Qubits in Quantum Discrete Logarithms on Elliptic Curves (978-3-032-25291-3_13) 10,980 / 1 / 8 / 37; HAL lirmm-05396888 Leftover Hash Lemma(s) Over Cyclotomic Rings (978-3-032-25327-9_3) 18,774 (count includes a table of contents) / 0 / 0 / 56.
- Proposed: min_body_words 8000, min_figures 0, min_tables 0, min_references 20.

### Open questions

- ai_policy_versions: The Eurocrypt 2027 page follows the ACM policy, while the IACR-wide policy (revised 2026-11-10, after the 2026-09-17 deadline) requires a three-level AI designation; which applies to Eurocrypt 2027 camera-ready versions is not stated.
- lncs_doi_period: `lncs` drops the period between '(Year)' and the DOI URL that splncs04 prints; the call asks for DOIs where possible.
- sample: Counts use full versions on arXiv/HAL (Springer chapters not open access; ePrint behind a Cloudflare challenge).

## `ccs` — ACM Conference on Computer and Communications Security (CCS)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-006, field CS / Sec — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://www.sigsac.org/ccs/CCS2026/call-for/call-for-papers.html
- next_edition_url: https://www.sigsac.org/ccs/CCS2027/
- acm_ai_policy_url: https://www.acm.org/publications/policies/new-acm-policy-on-authorship

### Values and where they come from

- Edition: Latest posted call: CCS 2026 (33rd), two review cycles (cycle A paper 2026-01-14, cycle B paper 2026-04-29). The CCS 2027 site (Atlanta, 2027-10-11 to 15) only says 'Coming Soon' on 2026-12-18, so the CCS 2026 rules are recorded. Multi-track format (one track chosen at registration with a ~200-word track justification). DOIs 10.1145/*.
- Page limit: 12 — At most 12 pages in the ACM sigconf two-column format, excluding the bibliography, well-marked appendices and supplementary material (reviewers need not read appendices). The Open Science, Ethical Considerations and Generative AI Usage sections go after the 12 pages and the bibliography and do not count. Removing whitespace or changing fonts/margins is forbidden.
- Camera-ready: content limit None; total pages None
- Abstract: No word limit; the definitive title and abstract must be registered one week before the deadline and must not change in the submitted PDF.
- Review: Double-blind (third-person self-citation; no deanonymizing repositories or funding acknowledgements); decisions accept / minor revision / reject per cycle (anonymous_review = true)
- Checklist: None — No checklist. Mandatory Open Science appendix (artifact locations, anonymous URLs also entered in HotCRP); Ethical Considerations appendix when relevant; track justification statement on HotCRP; all authors' ORCIDs on HotCRP.
- AI policy: CCS follows the ACM Policy on Authorship: generative AI may assist but cannot be an author; authors must disclose all uses. Minor editorial use (grammar, spelling, light style) needs a brief statement in the Acknowledgements; AI that generated or substantially rewrote substantive content (text, code, data, experiment descriptions) needs a dedicated 'Generative AI Usage' section after the 12-page main content and the bibliography naming the tools, the parts affected and how the output was validated. Hallucinated citations or fabricated data may be desk rejected as research misconduct; prompt injection may be desk rejected.
- AI declaration location: Acknowledgements (editorial use) or a 'Generative AI Usage' section after the bibliography (substantive use)
- Supplementary: Supplementary material allowed (reviewers not required to read it); artifacts via anonymous hosting (e.g. anonymous.4open.science) with a 3-day grace period in cycle B; artifacts must not change after the artifact deadline.
- Dual submission: No substantial overlap with published/accepted work or work simultaneously submitted to a journal or a conference/workshop with proceedings; papers rejected in cycle A may not be resubmitted to cycle B (unless desk rejected without reviews); at most 7 submissions per author per cycle; no withdrawal before notification.
- Deadlines: cycle_a_abstract 2026-01-07; cycle_a_paper 2026-01-14; cycle_b_abstract 2026-04-22; cycle_b_paper 2026-04-29; cycle_b_artifacts 2026-05-02
- Template: ACM acmart (sigconf), unaltered; CCS 2026 minimal sample-ccs2026.tex (https://www.acm.org/publications/proceedings-template); margins: set by acmart, not read; PaperFactory default; line_spacing: single-spaced template class, not stated as a rule; font and font_size: acmart sigconf defaults (Linux Libertine 9 pt), CCS forbids changing them. CCS sample: https://members.loria.fr/VCortier/files/CCS2026/sample-ccs2026.tex
- Captions: acmart sigconf convention; 'Figure N:' (56) and 'Table N:' (35) captions observed in the 5 sampled CCS '26 papers. Teaser figure optional.

### Reference style

- Bundled renderer: `acm`.

- Style: ACM-Reference-Format (acmart): numbered; renderer: acm
- Examples source: Copied from 'RustGo: Fairly Directed Greybox Fuzzing for Enforcing Rust Memory Safety' (CCS '26), arXiv 2608.05870 (acmart output). All three render verbatim with the `acm` renderer. Recent acmart prints a known DOI as 'doi:10.1109/...' (e.g. PhantomTac [8] '... IEEE Trans. Robotics 26, 1 (2010), 1–20. doi:10.1109/TRO.2009.2033627'), while the `acm` renderer writes 'https://doi.org/10.1109/...'; entries printed with a DOI were therefore dropped. Dropped Fu et al. (printed 2021, Crossref issue year 2022).

Render check with `acm` (`utils.reference_styles.render` on the guideline dict, label number from the example):

- verbatim: [47] Barton P Miller, Lars Fredriksen, and Bryan So. 1990. An empirical study of the relia...
- verbatim: [19] Ahmad Hazimeh, Adrian Herrera, and Mathias Payer. 2020. Magma: A groundtruth fuzzing ...
- verbatim: [77] Robert P Wilson and Monica S Lam. 1995. Efficient context-sensitive pointer analysis ...

Crossref checks:

- https://doi.org/10.1145/96267.96279 (api.crossref.org/works/10.1145/96267.96279 returned 200 on 2026-12-18; An empirical study of the reliability of UNIX utilities, Communications of the ACM, 33 12 32-44 1990)
- https://doi.org/10.1145/3428334 (api.crossref.org/works/10.1145/3428334 returned 200 on 2026-12-18; Magma, Proceedings of the ACM on Measurement and Analysis of Computing Systems, 4 3 1-29 2020)
- https://doi.org/10.1145/223428.207111 (api.crossref.org/works/10.1145/223428.207111 returned 200 on 2026-12-18; Efficient context-sensitive pointer analysis for C programs, ACM SIGPLAN Notices, 30 6 1-12 1995)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest 'Figure/Fig. N' and 'Table/TABLE N' caption number (Roman numerals converted) before References; references = highest [n] label in the reference list.
- Per paper (words, figures, tables, references):

  - 2608.05870.pdf: 12,927 / 4 / 9 / 87
  - 2609.03280.pdf: 10,486 / 4 / 8 / 72
  - 2609.16336.pdf: 12,128 / 14 / 2 / 67
  - 2609.26352.pdf: 8,682 / 11 / 10 / 43
  - 2610.26174.pdf: 9,400 / 16 / 2 / 59

- Sampled 5 CCS '26 papers (arXiv copies with the CCS '26 acmart footer): 8,682-12,927 words before References (median 10,486, p25 9,041). Counts include captions and table text and, in arXiv copies, appendix text placed before the bibliography; 8,000 is a floor for a 12-page sigconf paper.
- Sample of 5 CCS '26 papers: figures 4-16 (median 11), tables 2-10 (median 8), references 43-87 (median 67). Papers: arXiv 2608.05870 (RustGo), 2609.03280 (Long-Range Indirect Control-Flow Prediction ...), 2609.16336 (Illusion of Depth), 2609.26352 (HYDRA), 2610.26174 (PhantomTac).
- Proposed: min_body_words 8000, min_figures 4, min_tables 2, min_references 40.

### Open questions

- ccs2027: CCS 2027 call not posted on 2026-12-18 ('Coming Soon'); page limit, cycles and AI rule may change.
- camera_ready: The CCS 2026 call states no camera-ready page limit (left null).
- acm_policy_text: acm.org returned HTTP 403 to automated fetches; the ACM authorship policy (updated 2026-05-14 per the ISSTA 2027 call) was not read directly. The CCS call's own disclosure rule is recorded.
- sample_source: Sample uses arXiv copies; the ACM DL versions (403 to automated fetch) were not compared.

## `ndss` — Network and Distributed System Security Symposium (NDSS)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-039, field CS / Sec — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://www.ndss-symposium.org/ndss2027/submissions/call-for-papers/
- templates_url: https://www.ndss-symposium.org/ndss2027/submissions/templates/
- accepted_papers_url: https://www.ndss-symposium.org/ndss2026/accepted-papers/

### Values and where they come from

- Edition: Latest call: NDSS Symposium 2027 (summer cycle paper 2026-05-06, fall cycle paper 2026-08-19). Proceedings free on ndss-symposium.org; DOIs 10.14722/ndss.2027.23xxxx (summer) / 24xxxx (fall).
- Page limit: 13 — Technical papers must not exceed 13 pages, excluding the 'Ethics Considerations' section, references and appendices; US Letter, two columns (columns at most 9.25 in. high and 3.5 in. wide), Times 10 pt or larger on 11 pt or larger leading.
- Camera-ready: content limit None; total pages 18
- Abstract: No abstract word limit stated.
- Review: Double-blind, two review rounds per cycle (early reject after round 1), rebuttal and interactive discussion; decisions accept / minor revision / major revision (one resubmission within the cycle) / reject (anonymous_review = true)
- Checklist: None — No checklist. Optional Ethics Considerations section before the references; responsible-disclosure plan expected for high-impact vulnerabilities; artifact evaluation encouraged after acceptance.
- AI policy: Generative AI may be used for paper preparation if the result does not plagiarize, misrepresent or falsify content, the work is not primarily the result of the tools, and authors take responsibility for all material. Use must be disclosed in the submission, commensurate with the generated content: AI-generated (sub)sections, tables, graphs or images require naming the sections, tools and tool versions; small amounts of generated text need a citation or footnote plus a general disclaimer in the Acknowledgements; pure editing/grammar use need not be disclosed.
- AI declaration location: Acknowledgements (general disclaimer) plus citation/footnote or section-level disclosure in the paper
- Supplementary: Appendices allowed after the references (not counted toward the 13 pages); artifacts encouraged via the separate call for artifacts.
- Dual submission: No substantial overlap with published work or work simultaneously submitted to a journal or a conference/workshop with proceedings; major overlap between a rejected summer-cycle paper and a fall-cycle submission is disallowed; at most 6 submissions per author per cycle (12 total); arXiv preprints allowed but wide advertisement disallowed; no withdrawal after reviews are released.
- Deadlines: summer_paper 2026-05-06; fall_paper 2026-08-19; fall_camera_ready 2027-02-07
- Template: NDSS 2027 IEEEtran template (bare_conf_NDSS2027.tex, NDSS IEEEtran.cls) (https://www.ndss-symposium.org/ndss2027/submissions/templates/); Call: US Letter (not A4), two columns no more than 9.25 in. high and 3.5 in. wide, Times 10 pt or larger with 11 pt or larger line spacing. margins: not stated (the column box fixes the text area); PaperFactory default. Final papers carry the NDSS block and DOI at the bottom of the first column and page numbers on all but the title page.
- Captions: IEEEtran with Roman table numbers ('TABLE I:'); 'Fig. N:' (44) and 'TABLE N:' (31) observed in the 7 sampled NDSS 2026 papers. Figures must render in black-and-white print.

### Reference style

- Bundled renderer: `ieeetran`. Set 2026-12-18; the research notes below describe the gap it closes.

- Style: IEEEtran (NDSS template): numbered in citation order; renderer: None
- Renderer gap: No exact match. IEEEtran.bst output: '[n] A. B. Surname, C. Surname, and D. Surname, “Title,” Journal, vol. V, no. N, pp. a–b, Year.' - spaced initials, every author listed (or 'et al.' only when the .bib entry has 'and others'), serial comma ', and' before the last of three or more authors, title in double quotes with the comma inside, journal as given in the .bib (full name or IEEE abbreviation), en dash page ranges, list in citation order; proceedings read 'in Proc. ..., Year, pp. a–b.' or 'in Booktitle, Year, pp. a–b.'. Closest existing renderer: `ieee` (used for ISSCC/VLSI/IEDM), which reproduces one- and two-author entries verbatim when the guideline's examples carry en dashes, but prints 'A. Surname et al.' for three or more authors and joins three or more names without the serial comma.
- Examples source: [3] and [18] from 'RTrace: Towards Better Visibility of Shared Library Execution' (https://www.ndss-symposium.org/wp-content/uploads/2026-s1243-paper.pdf); [48] from 'IoTBec: An Accurate and Efficient Recurring Vulnerability Detection Framework for Black-Box IoT Devices' (https://www.ndss-symposium.org/wp-content/uploads/2026-f634-paper.pdf). [3] and [18] render verbatim with `ieee` given these examples (en dash); [48] does not (see renderer_gap). One sampled NDSS 2026 paper (2026-f1200) used a natbib-style list ('Dan Boneh and Matthew K. Franklin. Title. SIAM J. Comput., 32(3):586–615, 2003.'), so the bibliography style is not enforced.

Render check with `ieee` (`utils.reference_styles.render` on the guideline dict, label number from the example):

- verbatim: [3] W. Enck and L. Williams, “Top five challenges in software supply chain security: Obser...
- verbatim: [18] B. Hammi and S. Zeadally, “Software supply-chain security: Issues and countermeasures...
- differs: [48] T. Kamiya, S. Kusumoto, and K. Inoue, “CCFinder: A multilinguistic token-based code c...
  - renderer output: [48] T. Kamiya et al., “CCFinder: A multilinguistic token-based code clone detection system for large scale source code,” IEEE Transactions on Software Engineering, vol. 28, no. 7, pp. 654–670, 2002.

Crossref checks:

- https://doi.org/10.1109/msec.2022.3142338 (api.crossref.org/works/10.1109/msec.2022.3142338 returned 200 on 2026-12-18; Top Five Challenges in Software Supply Chain Security: Observations From 30 Industry and Government Organizations, IEEE Security &amp; Privacy, 20 2 96-100 2022)
- https://doi.org/10.1109/mc.2023.3273491 (api.crossref.org/works/10.1109/mc.2023.3273491 returned 200 on 2026-12-18; Software Supply-Chain Security: Issues and Countermeasures, Computer, 56 7 54-66 2023)
- https://doi.org/10.1109/tse.2002.1019480 (api.crossref.org/works/10.1109/tse.2002.1019480 returned 200 on 2026-12-18; CCFinder: a multilinguistic token-based code clone detection system for large scale source code, IEEE Transactions on Software Engineering, 28 7 654-670 2002)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest 'Figure/Fig. N' and 'Table/TABLE N' caption number (Roman numerals converted) before References; references = highest [n] label in the reference list.
- Per paper (words, figures, tables, references):

  - 2026-f1200-paper.pdf: 13,503 / 8 / 3 / 80
  - 2026-f2857-paper.pdf: 10,437 / 9 / 3 / 59
  - 2026-f634-paper.pdf: 10,168 / 3 / 5 / 57
  - 2026-f797-paper.pdf: 9,688 / 9 / 13 / 56
  - 2026-f94-paper.pdf: 11,453 / 12 / 3 / 40
  - 2026-s1243-paper.pdf: 10,191 / 6 / 8 / 57
  - 2026-s148-paper.pdf: 11,328 / 6 / 6 / 73

- Sampled 7 NDSS 2026 papers (official proceedings PDFs): 9,688-13,503 words before References (median 10,437, p25 10,168), extracted-PDF count incl. captions and table text. 9,000 is a floor for 13 two-column pages.
- Sample of 7 NDSS 2026 papers (every 40th entry of https://www.ndss-symposium.org/ndss2026/accepted-papers/): figures 3-12 (median 8), tables 3-13 (median 5), references 40-80 (median 57). PDFs: https://www.ndss-symposium.org/wp-content/uploads/2026-f797-paper.pdf, 2026-f94-paper.pdf, 2026-f1200-paper.pdf, 2026-f634-paper.pdf, 2026-s148-paper.pdf, 2026-s1243-paper.pdf, 2026-f2857-paper.pdf.
- Proposed: min_body_words 9000, min_figures 4, min_tables 2, min_references 40.

### Open questions

- abstract_registration: No separate abstract-registration date was found in the NDSS 2027 call text.
- camera_ready: Templates page: final papers at most 18 pages in total including references and appendices (plus up to 2 pages of artifact appendix for badged papers); recorded as camera_ready_total_pages, camera_ready_page_limit left null.
- reference_style: The call does not prescribe a bibliography style; IEEEtran is the template default and one sampled paper used a natbib-style list.

## `sp` — IEEE Symposium on Security and Privacy (S&P)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-050, field CS / Sec — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://sp2027.ieee-security.org/cfpapers.html

### Values and where they come from

- Edition: Latest call: IEEE S&P 2027 (48th), two deadlines (first: paper 2026-06-11; second: abstract 2026-11-10, paper 2026-11-17). IEEE Xplore DOIs of the form 10.1109/SP.YYYY.NNNNN (e.g. 10.1109/sp.2019.00002, Crossref).
- Page limit: 13 — Up to 13 pages of text plus up to 5 pages of references and appendices (18 pages total). Reviewers are not required to read appendices. For SoK papers references do not count. Extra pages need explicit PC chair approval; over-length papers are rejected without review. No changes to margins, fonts or line spacing.
- Camera-ready: content limit None; total pages 18
- Abstract: No abstract word limit stated.
- Review: Double-blind (no author names, including IEEE template placeholders; third-person self-citation; anonymized artifact repositories); improperly anonymized papers may be rejected without review (anonymous_review = true)
- Checklist: None — No paper checklist. HotCRP fields 'Ethics Considerations' (mandatory; 'None' with a brief reason allowed) and 'Generative AI usage considerations'. Vulnerability disclosure required by the rebuttal deadline; financial competing interests disclosed at camera-ready; artifacts strongly encouraged and frozen after the deadline.
- AI policy: Generative AI is permitted as a research object and for manuscript preparation. Authors must complete the HotCRP 'Generative AI usage considerations' field, disclosing and justifying use, explaining how AI-related limitations (e.g. reproducibility with non-open models) were handled and justifying the environmental footprint of experiments; suggested editorial statement: 'Generative AI was used for editorial purposes in this manuscript, and all outputs were inspected by the authors to ensure accuracy and originality.' AI cannot be an author; authors remain responsible for accuracy and originality. Non-compliance can lead to desk rejection and a submission ban of more than one year.
- AI declaration location: HotCRP form field (the call does not require an in-paper section)
- Supplementary: Appendices within the 18-page total (reviewers need not read them); artifacts via anonymized repositories, not updated after the paper deadline; theory papers encouraged to submit proofs as artifacts.
- Dual submission: Simultaneous submission to another venue with proceedings or a journal is grounds for automatic rejection; overlap must be documented; papers under submission elsewhere at registration cannot be registered; rejected papers wait one year from original submission (desk rejections for format/anonymity may resubmit next cycle); at most 6 submissions per author per cycle.
- Deadlines: first_abstract 2026-06-04; first_paper 2026-06-11; second_abstract 2026-11-10; second_paper 2026-11-17; second_camera_ready 2027-04-08
- Template: IEEE Computer Society conference template (IEEEtran.cls v1.8b, 'conference,compsoc'); no Word template (https://www.overleaf.com/latex/templates/ieee-demo-template-for-computer-society-conferences/hzzszpqfkqky); Call: US Letter (not A4), IEEEtran 1.8b 'conference,compsoc', no changes to margins, fonts or line spacing; packages that override compsoc formatting (e.g. usenix) must be removed. font and font_size: IEEEtran conference defaults, not restated in the call; margins: set by IEEEtran, not read; PaperFactory default.
- Captions: compsoc conference captions with Arabic numbers: 'Figure N.' / 'TABLE N.' in 3 of 5 sampled S&P 2026 papers, 'Figure N:' / 'TABLE N:' in the other 2 (caption package).

### Reference style

- Bundled renderer: `ieeetran`. Set 2026-12-18; the research notes below describe the gap it closes. Dropped Impagliazzo et al. (10.1016/s0022-0000(02)00024-7): 'vs.' in the title is read as a sentence break, so it fails the cross-style round-trip test.

- Style: IEEEtran (compsoc): numbered in citation order; renderer: None
- Renderer gap: No exact match. IEEEtran.bst output: '[n] A. B. Surname, C. Surname, and D. Surname, “Title,” Journal, vol. V, no. N, pp. a–b, Year.' - spaced initials, every author listed (or 'et al.' only when the .bib entry has 'and others'), serial comma ', and' before the last of three or more authors, title in double quotes with the comma inside, journal as given in the .bib (full name or IEEE abbreviation), en dash page ranges, list in citation order; proceedings read 'in Proc. ..., Year, pp. a–b.' or 'in Booktitle, Year, pp. a–b.'. Closest existing renderer: `ieee` (used for ISSCC/VLSI/IEDM), which reproduces one- and two-author entries verbatim when the guideline's examples carry en dashes, but prints 'A. Surname et al.' for three or more authors and joins three or more names without the serial comma.
- Examples source: [4] from 'EyeSpy: Inferring Eye Gaze via Side-Channel Attacks Against Foveated Rendering' (arXiv 2605.27939); [30] from 'SatBleed: Security of Commoditized Communication Modules in Satellites' (arXiv 2610.06258); [33] from 'Hollow-LLM Attack: Computationally Trivial Weights in Zero-Knowledge Verification of LLM Inference' (arXiv 2607.28884). [4] renders verbatim with `ieee`; [30] and [33] do not (see renderer_gap). IEEE Xplore copies were not fetched (ieee-security.org and computer.org were not used for PDFs).

Render check with `ieee` (`utils.reference_styles.render` on the guideline dict, label number from the example):

- verbatim: [4] M. Zyda, “From visual simulation to virtual reality to games,” Computer, vol. 38, no. ...
- differs: [30] D. He, X. Li, S. Chan, J. Gao, and M. Guizani, “Security analysis of a space-based wi...
  - renderer output: [30] D. He et al., “Security analysis of a space-based wireless network,” IEEE Network, vol. 33, no. 1, pp. 36–43, 2019.
- differs: [33] R. Impagliazzo, V. Kabanets, and A. Wigderson, “In search of an easy witness: Exponen...
  - renderer output: [33] R. Impagliazzo et al., “In search of an easy witness: Exponential time vs. probabilistic polynomial time,” Journal of Computer and System Sciences, vol. 65, no. 4, pp. 672–694, 2002.

Crossref checks:

- https://doi.org/10.1109/mc.2005.297 (api.crossref.org/works/10.1109/mc.2005.297 returned 200 on 2026-12-18; From visual simulation to virtual reality to games, Computer, 38 9 25-32 2005)
- https://doi.org/10.1109/mnet.2018.1800194 (api.crossref.org/works/10.1109/mnet.2018.1800194 returned 200 on 2026-12-18; Security Analysis of a Space-Based Wireless Network, IEEE Network, 33 1 36-43 2019)
- https://doi.org/10.1016/s0022-0000(02)00024-7 (api.crossref.org/works/10.1016/s0022-0000(02)00024-7 returned 200 on 2026-12-18; In search of an easy witness: exponential time vs. probabilistic polynomial time, Journal of Computer and System Sciences, 65 4 672-694 2002)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest 'Figure/Fig. N' and 'Table/TABLE N' caption number (Roman numerals converted) before References; references = highest [n] label in the reference list.
- Per paper (words, figures, tables, references):

  - 2605.27939.pdf: 11,647 / 10 / 6 / 80
  - 2606.10148.pdf: 11,441 / 18 / 5 / 67
  - 2607.09930.pdf: 11,211 / 18 / 4 / 79
  - 2607.28884.pdf: 11,323 / 6 / 2 / 45
  - 2610.06258.pdf: 10,701 / 5 / 1 / 65

- Sampled 5 S&P 2026 papers (arXiv copies in compsoc format): 10,701-11,647 words before References (median 11,323), extracted-PDF count incl. captions and table text. 9,500 is a floor for 13 two-column pages.
- Sample of 5 S&P 2026 papers: figures 5-18 (median 10), tables 1-6 (median 4), references 45-80 (median 67). Papers: arXiv 2605.27939 (EyeSpy), 2606.10148 (RadKey), 2607.09930 (Banshee), 2607.28884 (Hollow-LLM Attack), 2610.06258 (SatBleed).
- Proposed: min_body_words 9500, min_figures 4, min_tables 1, min_references 40.

### Open questions

- fetch: sp2027.ieee-security.org refused direct connections from this environment; the call was read through a web-fetch summary tool, so wording is paraphrased except the quoted editorial statement.
- camera_ready: Call: camera-ready limit 18 pages (PC chairs may allow more); Ethics Considerations section does not count. Recorded as camera_ready_total_pages.
- reference_style: The call prescribes no bibliography style; IEEEtran compsoc default observed.

## `usenix_security` — USENIX Security Symposium

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-068, field CS / Sec — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://www.usenix.org/conference/usenixsecurity27/call-for-papers
- ethics_guidelines_url: https://www.usenix.org/conference/usenixsecurity26/call-for-papers#ethics
- authorship_policy_url: https://www.usenix.org/conferences/authorship-policy

### Values and where they come from

- Edition: Latest call: USENIX Security '27 (36th, Denver, 2027-08-11 to 13), two cycles (cycle 1 paper 2026-08-25; cycle 2 registration 2027-01-19, paper 2027-01-26). Papers are free on usenix.org; the sampled '26 title pages print an ISBN and no DOI.
- Page limit: 13 — Main body at most 13 pages excluding references and appendices; unlimited references and appendices at submission (reviewers need not read appendices; the paper must be self-contained without them). Whitespace tricks or changed formatting defaults may lead to rejection.
- Camera-ready: content limit None; total pages 20
- Abstract: No word limit; a non-blank abstract is registered one week before the deadline.
- Review: Double-blind; early reject, rebuttal, then accept / accept on shepherd approval / reject (anonymous_review = true)
- Checklist: None — No checklist. Mandatory Open Science appendix (artifacts and access, or why they cannot be shared; anonymous links in HotCRP, 3-day grace period); ethics/disclosure appendix strongly recommended; mandatory AI usage statement on the HotCRP form.
- AI policy: AI tools may assist; authors are responsible for all content and acknowledge on submission that they reviewed all AI-generated text, code, data and references. Every submission must include a statement in the HotCRP submission form describing how AI tools were used, if at all: editing/translation/formatting must be reported; substantive use (ideas, methods, code, data, analyses, literature summaries, drafted text, or AI as a system component/object of study) must state what the AI did, which systems were used and how the output was verified. Fabrications or hallucinated references are academic misconduct and may lead to desk rejection.
- AI declaration location: HotCRP form statement (the call does not require an in-paper section)
- Supplementary: Unlimited appendices at submission; artifacts through anonymous links (e.g. anonymous.4open.science with conference ID 'SEC27'), frozen after the 3-day grace period; acceptance conditional on public availability of shareable artifacts.
- Dual submission: No simultaneous submission to venues with archived proceedings, no previously published work; papers rejected from either '26 cycle may be submitted; papers rejected in '27 cycle 1 may not go to cycle 2; at most 7 papers per author per cycle; preprints and talks allowed.
- Deadlines: cycle1_registration 2026-08-18; cycle1_paper 2026-08-25; cycle1_artifacts 2026-08-28; cycle2_registration 2027-01-19; cycle2_paper 2027-01-26; cycle2_artifacts 2027-01-29
- Template: USENIX Security 2027 LaTeX template (LaTeX only) (https://www.usenix.org/sites/default/files/usenixsecurity2027_latex_templates.zip); Call: US Letter, two columns, 10-point Times Roman on 12-point leading (single-spaced), text block 7 in. x 9 in.; only the LaTeX template is allowed. margins: implied by the 7 x 9 in. text block on US Letter (about 0.75 in. sides, 1 in. top/bottom); PaperFactory default recorded.
- Captions: 'Figure N:' (52) and 'Table N:' (27) observed in the 7 sampled USENIX Security '26 papers; positions follow the template convention (not stated in the call).

### Reference style

- Bundled renderer: `cvf`. Dropped Kocher et al. (10.1145/3399742): PaperFactory's parser cannot read it, so it fails the cross-style round-trip test.

- Style: USENIX template bibliography (plain-style natbib numbered, full given names, alphabetical); renderer: cvf
- Examples source: [30] from 'SoK: PHILTER: Uncovering Security and Functional Gaps in AI-based Phishing Website Detection Literature via an LLM-based Reasoning Framework' (https://www.usenix.org/system/files/usenixsecurity26-alam.pdf); [17] from 'Charting the Cache Side-Channel Frontier' (https://www.usenix.org/system/files/usenixsecurity26-wang-han.pdf); [14] from 'An Integer Overflow Endgame' (https://www.usenix.org/system/files/usenixsecurity26-zhang-zheng.pdf). All three render verbatim with `cvf` (natbib numbered, full given names, italic journal). The style is not mandated: 'BatchBoot' (usenixsecurity26-li-zhihao.pdf) used an LNCS-like list ('Albrecht, M.R., Player, R., Scott, S.: Title. Journal 9(3), 169–203 (2015)').

Render check with `cvf` (`utils.reference_styles.render` on the guideline dict, label number from the example):

- verbatim: [30] Dinil Mon Divakaran and Adam Oest. Phishing detection leveraging machine learning and...
- verbatim: [17] Paul Kocher, Jann Horn, Anders Fogh, Daniel Genkin, Daniel Gruss, Werner Haas, Mike H...
- verbatim: [14] Will Dietz, Peng Li, John Regehr, and Vikram Adve. Understanding integer overflow in ...

Crossref checks:

- https://doi.org/10.1109/msec.2022.3175225 (api.crossref.org/works/10.1109/msec.2022.3175225 returned 200 on 2026-12-18; Phishing Detection Leveraging Machine Learning and Deep Learning: A Review, IEEE Security &amp; Privacy, 20 5 86-95 2022)
- https://doi.org/10.1145/3399742 (api.crossref.org/works/10.1145/3399742 returned 200 on 2026-12-18; Spectre attacks, Communications of the ACM, 63 7 93-101 2020)
- https://doi.org/10.1145/2743019 (api.crossref.org/works/10.1145/2743019 returned 200 on 2026-12-18; Understanding Integer Overflow in C/C++, ACM Transactions on Software Engineering and Methodology, 25 1 1-29 2015)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest 'Figure/Fig. N' and 'Table/TABLE N' caption number (Roman numerals converted) before References; references = highest [n] label in the reference list.
- Per paper (words, figures, tables, references):

  - usenixsecurity26-alam.pdf: 9,097 / 1 / 10 / 115
  - usenixsecurity26-dellepere.pdf: 10,824 / 4 / 0 / 54
  - usenixsecurity26-hochrainer.pdf: 10,862 / 8 / 3 / 50
  - usenixsecurity26-li-zhihao.pdf: 10,197 / 1 / 8 / 51
  - usenixsecurity26-qi-bing.pdf: 11,086 / 10 / 3 / 59
  - usenixsecurity26-wang-han.pdf: 10,349 / 17 / 4 / 44
  - usenixsecurity26-zhang-zheng.pdf: 10,088 / 13 / 2 / 62

- Sampled 7 USENIX Security '26 papers (official PDFs): 9,097-11,086 words before References (median 10,349, p25 10,088), extracted-PDF count incl. captions and table text. 9,000 is a floor for a 13-page body.
- Sample of 7 USENIX Security '26 papers (every 60th presentation on the technical-sessions page): figures 1-17 (median 8; the two 1-figure papers are an SoK and a cryptography paper), tables 0-10 (median 3), references 44-115 (median 54). PDFs: https://www.usenix.org/system/files/usenixsecurity26-alam.pdf, -dellepere.pdf, -hochrainer.pdf, -li-zhihao.pdf, -qi-bing.pdf, -wang-han.pdf, -zhang-zheng.pdf.
- Proposed: min_body_words 9000, min_figures 3, min_tables 2, min_references 40.

### Open questions

- camera_ready: Final papers at most 20 pages in total, including Ethical Considerations and Open Science appendices, bibliography and optional appendices; recorded as camera_ready_total_pages.
- reference_style: The call does not prescribe a bibliography style; the template default (natbib numbered) was observed in 6 of 7 sampled papers.
- doi: No DOI was printed on the sampled USENIX Security '26 papers; whether USENIX registers DOIs for them was not checked.

## `ase` — IEEE/ACM International Conference on Automated Software Engineering (ASE)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-003, field CS / SE — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://conf.researchr.org/track/ase-2027/ase-2027-research-track
- ieee_ai_policy_url: https://journals.ieeeauthorcenter.ieee.org/become-an-ieee-journal-author/publishing-ethics/guidelines-and-policies/submission-and-peer-review-policies/

### Values and where they come from

- Edition: Latest call: ASE 2027 Research Papers (El Paso, 2027-10-24 to 28; abstract 2027-03-04, paper 2027-03-10). Minimums sampled from ASE 2025 (40th) papers, also in the IEEE format.
- Page limit: 10 — At most 10 pages of main text including all figures, tables and appendices; up to 2 additional pages containing references and the data availability statement. Non-compliant papers are desk-rejected; the HotCRP format checker is recommended.
- Camera-ready: content limit 11; total pages None
- Abstract: No word limit; title/abstract registered at the abstract deadline (placeholders not allowed; may be augmented at full submission).
- Review: Double-anonymous; early rejection, author response, accept / major revision (up to four weeks, concrete criteria) / reject (anonymous_review = true)
- Checklist: None — No checklist. Data Availability section after the Conclusion (not counted); IEEE policy on research involving humans applies.
- AI policy: ASE follows the IEEE Policy on Authorship and the Use of Generative AI Tools: 'The use of content generated by artificial intelligence (AI) in an article (including but not limited to text, figures, images, and code) shall be disclosed in the acknowledgments section of any article submitted to an IEEE publication.' The AI system and the sections using AI-generated content must be identified with a brief explanation; AI use for editing and grammar is outside the policy (disclosure recommended, not required).
- AI declaration location: Acknowledgments (IEEE policy)
- Supplementary: Supplementary material may be published anonymously before submission and referenced by DOI (scrubbed of identifying history/metadata).
- Dual submission: Not published elsewhere and not under review or submitted elsewhere while considered for ASE 2027 (ACM plagiarism policy and IEEE plagiarism FAQ); chairs may share submission lists with other PCs and use plagiarism detection.
- Deadlines: abstract 2027-03-04; paper 2027-03-10; initial_notification 2027-06-10; major_revision 2027-07-08; camera_ready 2027-08-11
- Template: IEEE Conference Proceedings template (\documentclass[10pt,conference]{IEEEtran}, without compsoc/compsocconf) (https://www.ieee.org/conferences/publishing/templates.html); Call: title 24 pt, full text 10 pt, IEEEtran conference without compsoc. page_size: not stated (IEEE offers Letter and A4); US Letter recorded as the IEEEtran default. font: IEEEtran default, not stated; margins: set by IEEEtran, not read; PaperFactory default.
- Captions: IEEEtran conference captions with Roman table numbers; in the 5 sampled ASE 2025 papers 'Fig. N:' (22), 'Fig. N.' (11), 'TABLE N:' (6) and 'TABLE N' on its own line (7).

### Reference style

- Bundled renderer: `ieeetran`. Set 2026-12-18; the research notes below describe the gap it closes.

- Style: IEEEtran: numbered in citation order; renderer: None
- Renderer gap: No exact match. IEEEtran.bst output: '[n] A. B. Surname, C. Surname, and D. Surname, “Title,” Journal, vol. V, no. N, pp. a–b, Year.' - spaced initials, every author listed (or 'et al.' only when the .bib entry has 'and others'), serial comma ', and' before the last of three or more authors, title in double quotes with the comma inside, journal as given in the .bib (full name or IEEE abbreviation), en dash page ranges, list in citation order; proceedings read 'in Proc. ..., Year, pp. a–b.' or 'in Booktitle, Year, pp. a–b.'. Closest existing renderer: `ieee` (used for ISSCC/VLSI/IEDM), which reproduces one- and two-author entries verbatim when the guideline's examples carry en dashes, but prints 'A. Surname et al.' for three or more authors and joins three or more names without the serial comma.
- Examples source: All three from 'ADPerf: Investigating and Testing Performance in Autonomous Driving Systems' (ASE 2025, arXiv 2510.13078). [50] (two authors) renders verbatim with `ieee` given en-dash examples; [10] and [6] (four authors) do not (see renderer_gap).

Render check with `ieee` (`utils.reference_styles.render` on the guideline dict, label number from the example):

- verbatim: [50] Z. M. Jiang and A. E. Hassan, “A survey on load testing of large-scale software syste...
- differs: [10] J. M. Zhang, M. Harman, L. Ma, and Y. Liu, “Machine learning testing: Survey, landsca...
  - renderer output: [10] J. M. Zhang et al., “Machine learning testing: Survey, landscapes and horizons,” IEEE Transactions on Software Engineering, vol. 48, no. 1, pp. 1–36, 2022.
- differs: [6] Z. Xiong, H. Xu, W. Li, and Z. Cai, “Multi-source adversarial sample attack on autonom...
  - renderer output: [6] Z. Xiong et al., “Multi-source adversarial sample attack on autonomous vehicles,” IEEE Transactions on Vehicular Technology, vol. 70, no. 3, pp. 2822–2835, 2021.

Crossref checks:

- https://doi.org/10.1109/tse.2015.2445340 (api.crossref.org/works/10.1109/tse.2015.2445340 returned 200 on 2026-12-18; A Survey on Load Testing of Large-Scale Software Systems, IEEE Transactions on Software Engineering, 41 11 1091-1118 2015)
- https://doi.org/10.1109/tse.2019.2962027 (api.crossref.org/works/10.1109/tse.2019.2962027 returned 200 on 2026-12-18; Machine Learning Testing: Survey, Landscapes and Horizons, IEEE Transactions on Software Engineering, 48 1 1-36 2022)
- https://doi.org/10.1109/tvt.2021.3061065 (api.crossref.org/works/10.1109/tvt.2021.3061065 returned 200 on 2026-12-18; Multi-Source Adversarial Sample Attack on Autonomous Vehicles, IEEE Transactions on Vehicular Technology, 70 3 2822-2835 2021)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest 'Figure/Fig. N' and 'Table/TABLE N' caption number (Roman numerals converted) before References; references = highest [n] label in the reference list.
- Per paper (words, figures, tables, references):

  - 2510.00532.pdf: 9,543 / 4 / 5 / 48
  - 2510.01994.pdf: 8,388 / 3 / 6 / 50
  - 2510.07604.pdf: 8,683 / 7 / 8 / 52
  - 2510.13078.pdf: 8,920 / 9 / 3 / 78
  - 2601.14912.pdf: 8,707 / 12 / 4 / 48

- Sampled 5 ASE 2025 research papers (arXiv copies in IEEE format): 8,388-9,543 words before References (median 8,707, p25 8,536), extracted-PDF count incl. captions and table text. 7,500 is a floor for 10 two-column pages.
- Sample of 5 ASE 2025 papers: figures 3-12 (median 7), tables 3-8 (median 5), references 48-78 (median 50). Papers: arXiv 2510.00532 (LSPFuzz), 2510.01994 (Clarifying Semantics of In-Context Examples for Unit Test Generation), 2510.07604 (RustAssure), 2510.13078 (ADPerf), 2601.14912 (AlertGuardian). Short 4-6 page ASE 2025 papers found in the same arXiv search were excluded.
- Proposed: min_body_words 7500, min_figures 3, min_tables 3, min_references 40.

### Open questions

- sample: Sample uses arXiv copies of ASE 2025 papers; IEEE Xplore versions were not compared.
- proceedings_publisher: The ASE 2027 call names IEEE policies and the IEEE Digital Library; ACM co-sponsorship of the proceedings was not checked.

## `fse` — ACM International Conference on the Foundations of Software Engineering (FSE)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-018, field CS / SE — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://conf.researchr.org/track/fse-2027/fse-2027-papers
- how_to_submit_url: https://conf.researchr.org/track/fse-2027/fse-2027-how-to-submit
- acm_ai_policy_url: https://www.acm.org/publications/policies/new-acm-policy-on-authorship

### Values and where they come from

- Edition: Latest call: FSE 2027 Research Papers (Shenzhen, 2027-07-12 to 16; paper deadline 2026-10-02, extended to 2026-10-03 after a HotCRP outage). Research papers appear in the journal-like PACMSE series ('Proc. ACM Softw. Eng. 3, FSE, Article FSExxx (July 2026)' on the sampled FSE 2026 papers); the FSE 2027 call itself only says ACM Digital Library. Open access (ACM Open or APC; subsidized APC USD 500/750 in 2027).
- Page limit: 18 — At most 18 pages for all text and figures plus 4 pages for references (major revisions: 20 + 4), single-column acmsmall. The Data Availability section does not count. Non-compliant papers are desk-rejected.
- Camera-ready: content limit None; total pages None
- Abstract: No abstract word limit stated.
- Review: Heavy double-anonymous (anonymity kept through discussion and major revision); author response, major revision (anonymous_review = true)
- Checklist: None — No checklist. Open science policy: replication package for the PC (private/public repository, Zenodo, Figshare) or explanation; Data Availability section after the Conclusion; artifact evaluation after acceptance.
- AI policy: ACM Policy on Authorship and the Use of Generative AI Tools (as quoted in the call): AI used in the research itself (design, data, coding, experiments, analysis, artifacts such as code, datasets and figures) must be described in detail in the methods section; 'When using Artificial Intelligence to assist with writing an ACM submission, ACM no longer requires the disclosure of information regarding the use of AI.' All named authors are accountable for the content. Prohibited: fabricated or hallucinated results, citations or datasets, plagiarism or unattributed AI-generated content, prompt injection or hidden instructions; references are checked and confirmed fabricated citations lead to desk rejection.
- AI declaration location: Methods section (AI used in the research); no disclosure required for writing assistance
- Supplementary: Replication package via a link (private or public repository, Zenodo, Figshare) described in the Data Availability section.
- Dual submission: Not already published and not under review elsewhere during the reviewing period (refereed journals and conferences; arXiv is fine); chairs may compare with overlapping conferences and use plagiarism detection.
- Deadlines: paper 2026-10-02 (extended to 2026-10-03 AoE); author_response 2026-12-14 to 2026-12-18; initial_notification 2027-01-22; major_revision 2027-03-05; final_notification 2027-03-31
- Template: ACM Primary Article Template, acmsmall (\documentclass[acmsmall,screen,review,anonymous]{acmart}); Word ACM Small templates allowed (https://portalparts.acm.org/hippo/latex_templates/acmart-primary.zip); font, font_size and page_size: acmart acmsmall defaults, not stated in the call (not measured from the PDFs); margins: set by acmart, not read; PaperFactory default. Citations may be numeric or author-year.
- Captions: acmsmall captions: 'Fig. N.' (20) and 'Table N.' (14) in the 4 sampled FSE 2026 papers.

### Reference style

- Bundled renderer: `acm`.

- Style: ACM-Reference-Format (acmart): numeric or author-year allowed; numeric observed; renderer: acm
- Examples source: [14] from 'Automated Detection of Configuration-Specific Security Vulnerabilities via Patch Analysis' (FSE 2026, arXiv 2606.25863); [26] and [19] from 'Satisfiability Solving with LLMs: A Matched-Pair Evaluation of Reasoning Capability' (FSE 2026, arXiv 2605.28602). All render verbatim with `acm`. Most FSE 2026 entries print 'doi:10....' at the end (acmart 2.x), which `acm` writes as 'https://doi.org/...'; such entries were not used.

Render check with `acm` (`utils.reference_styles.render` on the guideline dict, label number from the example):

- verbatim: [14] Michael D. Ernst, Greg J. Badros, and David Notkin. 2002. An Empirical Analysis of C ...
- verbatim: [26] Scott Kirkpatrick and Bart Selman. 1994. Critical behavior in the satisfiability of r...
- verbatim: [19] Sándor P Fekete and Jörg Schepers. 2004. A combinatorial characterization of higher-d...

Crossref checks:

- https://doi.org/10.1109/tse.2002.1158288 (api.crossref.org/works/10.1109/tse.2002.1158288 returned 200 on 2026-12-18; An empirical analysis of c preprocessor use, IEEE Transactions on Software Engineering, 28 12 1146-1170 2002)
- https://doi.org/10.1126/science.264.5163.1297 (api.crossref.org/works/10.1126/science.264.5163.1297 returned 200 on 2026-12-18; Critical Behavior in the Satisfiability of Random Boolean Expressions, Science, 264 5163 1297-1301 1994)
- https://doi.org/10.1287/moor.1030.0079 (api.crossref.org/works/10.1287/moor.1030.0079 returned 200 on 2026-12-18; A Combinatorial Characterization of Higher-Dimensional Orthogonal Packing, Mathematics of Operations Research, 29 2 353-368 2004)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest 'Figure/Fig. N' and 'Table/TABLE N' caption number (Roman numerals converted) before References; references = highest [n] label in the reference list.
- Per paper (words, figures, tables, references):

  - 2605.28602.pdf: 9,655 / 4 / 0 / 53
  - 2606.21919.pdf: 9,797 / 7 / 7 / 84
  - 2606.25863.pdf: 10,061 / 5 / 3 / 55
  - 2606.27747.pdf: 9,102 / 4 / 4 / 63

- Sampled 4 FSE 2026 papers (arXiv copies in PACMSE format, 23-24 pages): 9,102-10,061 words before References (median 9,726), extracted-PDF count incl. captions and table text. 8,500 is a floor for 18 acmsmall pages.
- Sample of 4 FSE 2026 papers: figures 4-7 (median 4.5), tables 0-7 (median 3.5), references 53-84 (median 59). Papers: arXiv 2605.28602 (Satisfiability Solving with LLMs ...), 2606.21919 (Bringing Managed Language Support to WebAssembly ...), 2606.25863 (Automated Detection of Configuration-Specific Security Vulnerabilities via Patch Analysis), 2606.27747 (UNICS). Venue in journal-like series: PACMSE.
- Proposed: min_body_words 8500, min_figures 4, min_tables 2, min_references 50.

### Open questions

- camera_ready: No camera-ready page limit in the FSE 2027 call (left null).
- pacmse: PACMSE publication inferred from the FSE 2026 papers' running heads; the FSE 2027 call does not name the series.
- acm_policy_text: acm.org returned HTTP 403 to automated fetches; the ACM policy is recorded as quoted in the FSE 2027 call.
- how_to_submit: The general 'How to Submit' page shows the sigconf class for other tracks; the Research Papers call requires acmsmall.

## `icse` — IEEE/ACM International Conference on Software Engineering (ICSE)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-026, field CS / SE — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://conf.researchr.org/track/icse-2027/icse-2027-research-track
- open_science_url: https://conf.researchr.org/track/icse-2027/icse-2027-icse-2027-open-science-policies
- ieee_ai_policy_url: https://journals.ieeeauthorcenter.ieee.org/become-an-ieee-journal-author/publishing-ethics/guidelines-and-policies/submission-and-peer-review-policies/
- acm_ai_policy_url: https://www.acm.org/publications/policies/new-acm-policy-on-authorship

### Values and where they come from

- Edition: Latest call: ICSE 2027 Research Track (Dublin, 2027-04-25 to 05-01), single submission cycle (abstract 2026-06-23, paper 2026-06-30). The call states 'IEEE format is being used this year, whereas last year it was ACM format' (ICSE 2026 used ACM). Minimums were therefore sampled from ICSE 2025 papers, which also used the IEEE format.
- Page limit: 10 — At most 10 pages of main text inclusive of all figures, tables and appendices, plus 2 pages containing only references. Alterations of spacing or font size may lead to desk rejection.
- Camera-ready: content limit 11; total pages None
- Abstract: No word limit; the abstract must be registered by 2026-06-23 (mandatory).
- Review: Double-anonymous (author names omitted, third-person self-citation, preprints allowed without naming ICSE); single cycle with author response and major revision (anonymous_review = true)
- Checklist: None — No checklist. Open Science policy: artifacts shared by default (supplemental upload or anonymous repository with instructions in the paper) or non-sharing justified; human-participant research follows the ACM policy (declared at submission); ORCIDs needed for publication.
- AI policy: Authors conform to IEEE and ACM authorship policies. The call quotes: ACM - generative AI may not be an author; content created with generative AI must be fully disclosed (e.g. in the Acknowledgements), editing/grammar-level use need not be disclosed; IEEE - 'The use of artificial intelligence (AI)-generated text in an article shall be disclosed in the acknowledgements section of any paper submitted to an IEEE Conference or Periodical. The sections of the paper that use AI-generated text shall have a citation to the AI system used to generate the text.' Submissions are checked for hallucinated, fabricated or unverifiable references; confirmed cases are desk-rejected.
- AI declaration location: Acknowledgements (IEEE policy), with citations in the sections that use AI-generated text
- Supplementary: Supplemental material or anonymous repository link for artifacts (Open Science policy); appendices must fit in the 10 pages.
- Dual submission: Not published elsewhere and not under review or submitted elsewhere while under consideration; chairs may share submission lists with other PCs and use plagiarism detection; resubmitting elsewhere before the final decision without withdrawing violates the policy.
- Deadlines: abstract 2026-06-23; paper 2026-06-30; notification 2026-10-20; revision 2026-11-17; camera_ready 2026-11-24; camera_ready_revised 2027-01-25
- Template: IEEE Conference Proceedings template (\documentclass[10pt,conference]{IEEEtran}, without compsoc/compsocconf) (https://www.ieee.org/conferences/publishing/templates.html); Call: title 24 pt, full text 10 pt, IEEEtran conference without compsoc options. page_size: not stated in the call (IEEE offers Letter and A4 templates); US Letter recorded as the IEEEtran default. font: IEEEtran default (Times), not stated; margins: set by IEEEtran, not read; PaperFactory default.
- Captions: IEEEtran conference: 'Fig. N.' (default) or 'Fig. N:' (caption package) and Roman-numbered 'TABLE I' above tables; in the 5 sampled ICSE 2025 papers 'Fig. N:' (17), 'Fig. N.' (9), 'TABLE N:' (13), 'TABLE N' on its own line (10).

### Reference style

- Bundled renderer: `ieeetran`. Set 2026-12-18; the research notes below describe the gap it closes.

- Style: IEEEtran: numbered in citation order; renderer: None
- Renderer gap: No exact match. IEEEtran.bst output: '[n] A. B. Surname, C. Surname, and D. Surname, “Title,” Journal, vol. V, no. N, pp. a–b, Year.' - spaced initials, every author listed (or 'et al.' only when the .bib entry has 'and others'), serial comma ', and' before the last of three or more authors, title in double quotes with the comma inside, journal as given in the .bib (full name or IEEE abbreviation), en dash page ranges, list in citation order; proceedings read 'in Proc. ..., Year, pp. a–b.' or 'in Booktitle, Year, pp. a–b.'. Closest existing renderer: `ieee` (used for ISSCC/VLSI/IEDM), which reproduces one- and two-author entries verbatim when the guideline's examples carry en dashes, but prints 'A. Surname et al.' for three or more authors and joins three or more names without the serial comma.
- Examples source: [23] from 'Show Me Your Code! Kill Code Poisoning: A Lightweight Method Based on Code Naturalness' (ICSE 2025, arXiv 2502.15830); [3] and [35] from 'How Scientists Use Jupyter Notebooks: Goals, Quality Attributes, and Opportunities' (ICSE 2025, arXiv 2503.12309). [3] and [35] are one-/two-author entries that `ieee` reproduces given en-dash examples; [23] (five authors) does not (see renderer_gap). ICSE 2025 papers are used because ICSE 2027 returns to the IEEE format.

Render check with `ieee` (`utils.reference_styles.render` on the guideline dict, label number from the example):

- differs: [23] A. Hindle, E. T. Barr, M. Gabel, Z. Su, and P. T. Devanbu, “On the naturalness of sof...
  - renderer output: [23] A. Hindle et al., “On the naturalness of software,” Communications of the ACM, vol. 59, no. 5, pp. 122–131, 2016.
- verbatim: [3] B. E. Granger and F. Pérez, “Jupyter: Thinking and Storytelling with Code and Data,” C...
- verbatim: [35] D. E. Knuth, “Literate Programming,” The Computer Journal, vol. 27, no. 2, pp. 97–111...

Crossref checks:

- https://doi.org/10.1145/2902362 (api.crossref.org/works/10.1145/2902362 returned 200 on 2026-12-18; On the naturalness of software, Communications of the ACM, 59 5 122-131 2016)
- https://doi.org/10.1109/mcse.2021.3059263 (api.crossref.org/works/10.1109/mcse.2021.3059263 returned 200 on 2026-12-18; Jupyter: Thinking and Storytelling With Code and Data, Computing in Science &amp; Engineering, 23 2 7-14 2021)
- https://doi.org/10.1093/comjnl/27.2.97 (api.crossref.org/works/10.1093/comjnl/27.2.97 returned 200 on 2026-12-18; Literate Programming, The Computer Journal, 27 2 97-111 1984)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest 'Figure/Fig. N' and 'Table/TABLE N' caption number (Roman numerals converted) before References; references = highest [n] label in the reference list.
- Per paper (words, figures, tables, references):

  - 2502.15830.pdf: 9,902 / 12 / 13 / 41
  - 2503.12309.pdf: 9,934 / 0 / 3 / 51
  - 2503.12873.pdf: 8,088 / 5 / 6 / 82
  - 2504.15474.pdf: 7,589 / 7 / 2 / 59
  - 2505.07768.pdf: 8,577 / 6 / 11 / 62

- Sampled 5 ICSE 2025 research papers (arXiv copies in IEEE format): 7,589-9,934 words before References (median 8,577, p25 7,838), extracted-PDF count incl. captions and table text. 7,000 is a floor for 10 two-column pages.
- Sample of 5 ICSE 2025 papers: figures 0-12 (median 6; the 0 is a caption-extraction failure in 2503.12309, whose captions are not extractable text), tables 2-13 (median 6), references 41-82 (median 59). Papers: arXiv 2502.15830 (Show Me Your Code! Kill Code Poisoning ...), 2503.12309 (How Scientists Use Jupyter Notebooks ...), 2503.12873 (SeeAction), 2504.15474 (Agent for User: Testing Multi-User Interactive Features in TikTok), 2505.07768 (Enhancing Code Generation via Bidirectional Comment-Level Mutual Grounding).
- Proposed: min_body_words 7000, min_figures 4, min_tables 2, min_references 40.

### Open questions

- format_switch: ICSE alternates formats (ICSE 2026 ACM, ICSE 2027 IEEE); recheck for ICSE 2028.
- acm_quote: The ICSE 2027 call quotes an older ACM wording ('must be fully disclosed'); the ACM policy updated 2026-05-14 (quoted by FSE/ISSTA 2027) no longer requires disclosing writing assistance. acm.org returned HTTP 403 to automated fetches, so the current ACM text was not read directly.
- sample: Sample uses arXiv copies of ICSE 2025 papers; IEEE Xplore versions were not compared.

## `issta` — ACM SIGSOFT International Symposium on Software Testing and Analysis (ISSTA)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-031, field CS / SE — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://conf.researchr.org/track/issta-2027/issta-2027-research-papers
- acm_ai_policy_url: https://www.acm.org/publications/policies/new-acm-policy-on-authorship
- acm_faq_url: https://www.acm.org/publications/policies/frequently-asked-questions

### Values and where they come from

- Edition: Latest call: ISSTA 2027 Research Papers (abstract 2027-01-08, paper 2027-01-11). The call states the proceedings are published in PACMSE, Issue: ISSTA 2027 (journal-like series); open access, APCs may apply.
- Page limit: 18 — Strict: at most 18 pages for everything except references (including any appendix), excluding the Data Availability section; unlimited references. Papers over 18 pages are desk-rejected.
- Camera-ready: content limit None; total pages None
- Abstract: No word limit; mandatory abstract submission on 2027-01-08.
- Review: Double-anonymous; two-phase review (early reject after two negative reviews), author response, accept / major revision / reject (anonymous_review = true)
- Checklist: None — No checklist; compliance confirmation at submission (double-blind, open science, plagiarism, human studies). Data Availability section before the References; anonymous artifact link or explanation.
- AI policy: Submissions must follow the ACM Policy on Authorship updated 2026-05-14 and the ACM FAQ on when generative AI tools can be used with or without acknowledgement (the call does not restate the rules). As quoted in the FSE 2027 call, the updated policy requires AI used in the research to be described in the methods section and no longer requires disclosure of AI writing assistance; AI cannot be an author.
- AI declaration location: Methods section (AI used in the research), per the ACM policy
- Supplementary: Anonymized supplemental material upload or anonymous repository link (e.g. anonymous.4open.science); long-term archival suggested after acceptance.
- Dual submission: Original, not previously published and not under consideration elsewhere (ACM plagiarism and prior-publication/simultaneous-submission policies); at most 7 submissions per author per edition from 2027.
- Deadlines: abstract 2027-01-08; paper 2027-01-11; author_response 2027-03-22 to 2027-03-25; initial_notification 2027-04-20; major_revision 2027-05-20; final_notification 2027-06-17; camera_ready 2027-07-22
- Template: ACM Primary Article Template, acmsmall (\documentclass[acmsmall,screen,review,anonymous]{acmart}); Word ACM Small templates allowed (https://portalparts.acm.org/hippo/latex_templates/acmart-primary.zip); font, font_size and page_size: acmart acmsmall defaults, not stated in the call (not measured from the PDFs); margins: set by acmart, not read; PaperFactory default. Citations may be numeric or author-year.
- Captions: acmsmall captions: 'Table N.' (39) and 'Fig. N.' (28) in the 5 sampled ISSTA 2026 papers.

### Reference style

- Bundled renderer: `acm`. Dropped Pearce et al. 2025 (10.1145/3610721): the journal name does not survive the other renderers, so it fails the cross-style round-trip test.

- Style: ACM-Reference-Format (acmart): numeric or author-year allowed; numeric observed; renderer: acm
- Examples source: All from 'Understanding and Improving Model Editing for Secure Code Generation' (ISSTA 2026, arXiv 2608.06848). All render verbatim with `acm`. The other sampled ISSTA 2026 papers print 'doi:10....' after most entries (acmart 2.x), e.g. ConFL [1] '... Journal of Systems and Software 82, 11 (2009), 1780–1792. doi:10.1016/j.jss.2009.06.035', which `acm` writes as 'https://doi.org/...'; those were not used.

Render check with `acm` (`utils.reference_styles.render` on the guideline dict, label number from the example):

- verbatim: [2] Federico Cassano, John Gouwar, Daniel Nguyen, Sydney Nguyen, Luna Phipps-Costin, Donal...
- verbatim: [10] Lishui Fan, Jiakun Liu, Zhongxin Liu, David Lo, Xin Xia, and Shanping Li. 2025. Explo...
- verbatim: [41] Hammond Pearce, Baleegh Ahmad, Benjamin Tan, Brendan Dolan-Gavitt, and Ramesh Karri. ...

Crossref checks:

- https://doi.org/10.1109/tse.2023.3267446 (api.crossref.org/works/10.1109/tse.2023.3267446 returned 200 on 2026-12-18; MultiPL-E: A Scalable and Polyglot Approach to Benchmarking Neural Code Generation, IEEE Transactions on Software Engineering, 49 7 3675-3691 2023)
- https://doi.org/10.1145/3709358 (api.crossref.org/works/10.1145/3709358 returned 200 on 2026-12-18; Exploring the Capabilities of LLMs for Code-Change-Related Tasks, ACM Transactions on Software Engineering and Methodology, 34 6 1-36 2025)
- https://doi.org/10.1145/3610721 (api.crossref.org/works/10.1145/3610721 returned 200 on 2026-12-18; Asleep at the Keyboard? Assessing the Security of GitHub Copilot’s Code Contributions, Communications of the ACM, 68 2 96-105 2025)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest 'Figure/Fig. N' and 'Table/TABLE N' caption number (Roman numerals converted) before References; references = highest [n] label in the reference list.
- Per paper (words, figures, tables, references):

  - 2608.02974.pdf: 9,956 / 5 / 13 / 32
  - 2608.06848.pdf: 9,746 / 5 / 14 / 65
  - 2608.09530.pdf: 9,777 / 13 / 9 / 87
  - 2608.15225.pdf: 10,591 / 7 / 3 / 36
  - 2608.26209.pdf: 9,897 / 1 / 7 / 73

- Sampled 5 ISSTA 2026 papers (arXiv copies in PACMSE format, 22-24 pages): 9,746-10,591 words before References (median 9,897), extracted-PDF count incl. captions and table text. 8,500 is a floor for 18 acmsmall pages.
- Sample of 5 ISSTA 2026 papers: figures 1-13 (median 5), tables 3-14 (median 9), references 32-87 (median 65). Papers: arXiv 2608.02974 (ConFL), 2608.06848 (Understanding and Improving Model Editing for Secure Code Generation), 2608.09530 (The Unseen Delta), 2608.15225 (Inferring 1-Minimal Trigger Configurations ...), 2608.26209 (Fairness Invariants). Venue in journal-like series: PACMSE.
- Proposed: min_body_words 8500, min_figures 3, min_tables 3, min_references 30.

### Open questions

- acm_policy_text: acm.org returned HTTP 403 to automated fetches; the 2026-05-14 ACM policy text was not read directly (gist taken from the FSE 2027 call's quotation).
- camera_ready: No camera-ready page limit in the ISSTA 2027 call (left null).
- venue_location: ISSTA 2027 dates/location were not recorded.

## `osdi` — USENIX Symposium on Operating Systems Design and Implementation (OSDI)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-067, field CS / OS — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://www.usenix.org/conference/osdi27/call-for-papers
- requirements_url: https://www.usenix.org/conference/osdi27/requirements-authors
- authorship_policy_url: https://www.usenix.org/conferences/authorship-policy
- submissions_policy_url: https://www.usenix.org/conferences/author-resources/submissions-policy
- templates_url: https://www.usenix.org/conferences/author-resources/paper-templates

### Values and where they come from

- Venue: Annual since 2021. Latest call: OSDI '27 (21st), Baltimore, MD, 2027-07-07 to 07-09; abstracts 2026-12-01, papers 2026-12-08. Proceedings are free on usenix.org; no DOIs for USENIX papers.
- Page limit: 12 — At most 12 single-spaced 8.5 x 11 in pages including figures and tables, plus as many pages as needed for references; no appendices in the submission (supplementary material as separate files). Papers not meeting the format are desk-rejected.
- Camera-ready: 14 — Accepted papers are allowed 14 pages in the proceedings, plus references.
- Abstract: No abstract word limit; abstract registration a week before the paper deadline, placeholder abstracts desk-rejected.
- Review: Double-blind (Operational Systems track may name companies/systems); possible early review round reading the first two pages; conditional accepts, no revise-and-resubmit
- Checklist: None — No paper checklist. Each submission names a Volunteer Candidate Senior Reviewer (some papers exempt); at most 8 submissions per author; resubmissions describe improvements on the submission form.
- AI policy: USENIX OSDI '27: submission of a paper whose text was wholly or largely generated by AI constitutes fraud; AI editing tools are acceptable. A system built with coding agents must clearly disclose their use in the paper (e.g. in the 'Implementation' section). USENIX Authorship Policy: AI cannot be an author. PaperFactory drafts manuscript text with an AI model; a paper whose text is wholly or substantively generated by AI is not allowed here, so the authors must write the text themselves and use generated material at most as notes or for editing.
- AI declaration location: Implementation (coding-agent disclosure)
- Supplementary: Optional separate files (proofs, code snippets, methodological details); PC not required to read them; the paper must stand alone.
- Dual submission: Simultaneous submission is fraud (USENIX Conference Submissions Policy); NSDI '27 Fall submissions may not go to OSDI '27; workshop versions allowed with explanation; arXiv allowed but the submission must use a different project/system name.
- Template: USENIX LaTeX template (usenix-2020-09.sty) or USENIX Word template (https://www.usenix.org/conferences/author-resources/paper-templates); 10-point Times Roman (or similar) on 12-point leading, two columns, text block 7 in x 9 in on 8.5 x 11 in paper (CFP), i.e. about 0.75 in side and 1 in top/bottom margins; PaperFactory's Word export takes one margin value, so the 1-inch default is kept (SOURCES.md, unprescribed formatting). Pages must be numbered; figures legible in black and white.
- Captions: Observed in OSDI '26 PDFs: 'Figure N:' (52) and 'Table N:' (9); one paper uses 'Figure N.'. Figure captions below, table captions above.

### Reference style

- Bundled renderer: `cvf`.

- Style: USENIX (BibTeX plain/unsrt via usenix-2020-09.sty): numbered; renderer: `cvf`; list: Numbered [n]; order follows the BibTeX style the authors pick: alphabetical by first author (plain) and citation order (unsrt) both occur in accepted papers
- Renderer: The renderer `cvf` (natbib plain style) prints "[n] Firstname Surname and Firstname Surname. Title. Journal, vol(issue):first–last, year.", which matches the USENIX template's BibTeX output.
- Examples source: [29] and [30] from 'WiseCode' (OSDI '26, https://www.usenix.org/system/files/osdi26-cai.pdf; list in citation order); [51] from 'hS' (OSDI '26, https://www.usenix.org/system/files/osdi26-liargkovas.pdf; alphabetical list). The renderer `cvf` reproduces all three verbatim. Crossref stores the BTRFS title as 'BTRFS' with the rest as subtitle.

Crossref checks:

- https://doi.org/10.1109/tit.2014.2321280 (api.crossref.org/works/10.1109/tit.2014.2321280 returned 200 on 2026-12-18)
- https://doi.org/10.1145/3381832 (api.crossref.org/works/10.1145/3381832 returned 200 on 2026-12-18)
- https://doi.org/10.1145/2501620.2501623 (api.crossref.org/works/10.1145/2501620.2501623 returned 200 on 2026-12-18)

### Accepted-paper statistics (min_* values)

- Sample: 4 OSDI '26 papers (USENIX open-access PDFs).
- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, author block, abstract, captions, table text and text inside vector figures, so prose is lower); figures/tables = highest 'Figure N'/'Table N' caption number before References; references = highest numbered label [n].
  - WiseCode: Breaking the Scalability Barriers of Wide-Stripe Vector Codes — https://www.usenix.org/system/files/osdi26-cai.pdf: 9,398 words, 18 figures, 5 tables, 65 references
  - Ichnaea: A Framework for Precise Tracking of Memory Objects — https://www.usenix.org/system/files/osdi26-haque.pdf: 10,440 words, 6 figures, 6 tables, 47 references
  - Cocoon: A System Architecture for Differentially Private Training with Correlated Noises — https://www.usenix.org/system/files/osdi26-kim-donghwan.pdf: 9,235 words, 19 figures, 1 tables, 113 references
  - hS: Speculative Script Reordering at Subprocess Granularity — https://www.usenix.org/system/files/osdi26-liargkovas.pdf: 10,374 words, 8 figures, 2 tables, 67 references
- Words 9235-10440 (median 9886); figures 6-19 (median 13); tables 1-6 (median 3.5); references 47-113 (median 66).
- Proposed: min_body_words 8000, min_figures 6, min_tables 1, min_references 40.

### Open questions

- camera_ready_format: Final-paper formatting instructions for OSDI '27 not yet posted; values from the CFP and the requirements page.
- early_review: Whether the early review round runs depends on submission volume (October 2026 update).
- sample_size: Only 4 OSDI '26 papers sampled; word counts include figure text.

AI-written text: `submission_notes.ai_text_prohibited` is true (rule: USENIX OSDI '27: submission of a paper whose text was wholly or largely generated by AI constitutes fraud; AI editing tools are acceptable.); `check_paper` fails the critical `ai_text_policy` check unless `text_authorship` is "human".

## `nsdi` — USENIX Symposium on Networked Systems Design and Implementation (NSDI)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-066, field CS / Net — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://www.usenix.org/conference/nsdi27/call-for-papers
- authorship_policy_url: https://www.usenix.org/conferences/authorship-policy
- submissions_policy_url: https://www.usenix.org/conferences/author-resources/submissions-policy
- templates_url: https://www.usenix.org/conferences/author-resources/paper-templates

### Values and where they come from

- Venue: Two deadlines per year. Latest call: NSDI '27 (spring paper 2026-04-23, fall paper 2026-09-17, fall notification 2026-12-08). The NSDI '28 call was not posted on 2026-12-18. No DOIs for USENIX papers.
- Page limit: 12 — Submissions and final papers at most 12 pages including footnotes, figures and tables; additional pages allowed for references and for supplementary material in appendices (reviewers need not read them).
- Camera-ready: 12 — The 12-page limit applies to final papers as well (CFP).
- Abstract: No abstract word limit; titles and abstracts registered one week before the paper deadline.
- Review: Double-blind (Operational Systems track may keep company and system names); prescreening on the Introduction; one-shot revisions
- Checklist: None — No paper checklist. At most 8 submissions per author across both deadlines; ethics attestation on the submission form; papers rejected without a one-shot revision may not go to the next deadline.
- AI policy: USENIX NSDI '27: authors must not submit papers produced entirely or substantively by generative AI; using AI to write an entire section, including related work or conclusion, violates the policy; authors attest in HotCRP that all text was primarily human written; AI for grammar and clarity is encouraged. PaperFactory drafts manuscript text with an AI model; a paper whose text is wholly or substantively generated by AI is not allowed here, so the authors must write the text themselves and use generated material at most as notes or for editing.
- AI declaration location: None — Attestation in HotCRP that all text was primarily human written; no in-paper section required.
- Supplementary: Appendices after the references (reviewers need not read them); the paper must stand alone.
- Dual submission: Simultaneous submission prohibited (USENIX Conference Submissions Policy); concurrent workshop submission not allowed; arXiv/technical reports allowed with a different title and system name; rejected SIGCOMM papers and extended HotNets papers allowed if notified before the NSDI deadline.
- Template: USENIX LaTeX template (usenix-2020-09.sty) or USENIX Word template (https://www.usenix.org/conferences/author-resources/paper-templates); 10-point Times Roman (or similar) on 12-point leading, two columns, text block 7 in x 9 in on 8.5 x 11 in paper (CFP), i.e. about 0.75 in side and 1 in top/bottom margins; PaperFactory's Word export takes one margin value, so the 1-inch default is kept (SOURCES.md, unprescribed formatting). Pages must be numbered; figures legible in black and white.
- Captions: Observed in NSDI '26 PDFs: 'Figure N:' (54) and 'Table N:' (6). Figure captions below, table captions above.

### Reference style

- Bundled renderer: `cvf`.

- Style: USENIX (BibTeX plain/unsrt via usenix-2020-09.sty): numbered; renderer: `cvf`; list: Numbered [n]; order follows the BibTeX style the authors pick: alphabetical by first author (plain) and citation order (unsrt) both occur in accepted papers
- Renderer: The renderer `cvf` (natbib plain style) prints "[n] Firstname Surname and Firstname Surname. Title. Journal, vol(issue):first–last, year.", which matches the USENIX template's BibTeX output.
- Examples source: [16] from 'Decoding RSSI Compression in RFID' (https://www.usenix.org/system/files/nsdi26-liu-jia.pdf), [126] from 'Hierarchical Integration of WebAssembly in Serverless' (https://www.usenix.org/system/files/nsdi26-baqershahi.pdf), [10] from 'Express Lane to Efficiency and Reliability' (https://www.usenix.org/system/files/nsdi26-iqbal.pdf). The renderer `cvf` reproduces all three verbatim. Crossref stores the B4 title as 'B4' with the rest as subtitle; the B4 entry keeps the authors' 'et al.' after ten names.

Crossref checks:

- https://doi.org/10.1109/tap.1963.1138078 (api.crossref.org/works/10.1109/tap.1963.1138078 returned 200 on 2026-12-18)
- https://doi.org/10.1109/tc.2023.3288751 (api.crossref.org/works/10.1109/tc.2023.3288751 returned 200 on 2026-12-18)
- https://doi.org/10.1145/2534169.2486019 (api.crossref.org/works/10.1145/2534169.2486019 returned 200 on 2026-12-18)

### Accepted-paper statistics (min_* values)

- Sample: 4 NSDI '26 papers (USENIX open-access PDFs).
- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, author block, abstract, captions, table text and text inside vector figures, so prose is lower); figures/tables = highest 'Figure N'/'Table N' caption number before References; references = highest numbered label [n].
  - Hierarchical Integration of WebAssembly in Serverless for Efficiency and Interoperability — https://www.usenix.org/system/files/nsdi26-baqershahi.pdf: 8,961 words, 12 figures, 2 tables, 126 references
  - RollPacker: Taming Long-Tail Rollouts for RL Post-Training with Tail Batching — https://www.usenix.org/system/files/nsdi26-gao-wei.pdf: 9,963 words, 16 figures, 4 tables, 56 references
  - Express Lane to Efficiency and Reliability: Multi-Dimensional Control in Meta's Express Backbone Network — https://www.usenix.org/system/files/nsdi26-iqbal.pdf: 8,241 words, 16 figures, 1 tables, 25 references
  - Decoding RSSI Compression in RFID: Dynamic RCS Modeling and Tag-Intrinsic Power Metrics for Reliable Backscatter Networks — https://www.usenix.org/system/files/nsdi26-liu-jia.pdf: 8,727 words, 19 figures, 1 tables, 45 references
- Words 8241-9963 (median 8844); figures 12-19 (median 16); tables 1-4 (median 1.5); references 25-126 (median 50.5).
- Proposed: min_body_words 7500, min_figures 8, min_tables 1, min_references 25.

### Open questions

- next_call: Both NSDI '27 deadlines have passed; the NSDI '28 call (https://www.usenix.org/conference/nsdi28/call-for-papers) returned 404 on 2026-12-18.
- sample_size: Only 4 NSDI '26 papers sampled; word counts include figure text.

AI-written text: `submission_notes.ai_text_prohibited` is true (rule: USENIX NSDI '27: authors must not submit papers produced entirely or substantively by generative AI; using AI to write an entire section, including related work or conclusion, violates the policy; authors attest in HotCRP that all text was primarily human written.); `check_paper` fails the critical `ai_text_policy` check unless `text_authorship` is "human".

## `fast` — USENIX Conference on File and Storage Technologies (FAST)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-065, field CS / OS — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://www.usenix.org/conference/fast28/call-for-papers
- previous_call_url: https://www.usenix.org/conference/fast27/call-for-papers
- authorship_policy_url: https://www.usenix.org/conferences/authorship-policy
- submissions_policy_url: https://www.usenix.org/conferences/author-resources/submissions-policy
- templates_url: https://www.usenix.org/conferences/author-resources/paper-templates

### Values and where they come from

- Venue: Two deadlines per year. Latest call: FAST '28 (26th), Seattle, 2028-02-28 to 03-01; spring paper deadline 2027-03-16, fall 2027-09-07. FAST '27 (Renton, WA, 2027-02-23 to 02-25) closed its fall deadline on 2026-09-15. No DOIs for USENIX papers.
- Page limit: 12 — Long papers at most 12 pages, short papers at most 6 pages, excluding references; one separate supplemental PDF without page limit (reviewers need not read it).
- Camera-ready: None — Final-paper page allowance not stated in the FAST '27 or FAST '28 call.
- Abstract: No abstract word limit; no separate abstract deadline.
- Review: Double-blind (deployed-systems papers may name the product or company); author response; early rejection; one-shot revisions
- Checklist: None — No paper checklist. Rapid resubmissions within 6 months describe the changes (about 500 words) on the submission form; ethics attestation.
- AI policy: USENIX FAST '28: authors must not submit papers produced entirely or substantively by generative AI; using AI to write an entire section, including related work or conclusion, violates the policy; AI for grammar and clarity of human-written text is encouraged. PaperFactory drafts manuscript text with an AI model; a paper whose text is wholly or substantively generated by AI is not allowed here, so the authors must write the text themselves and use generated material at most as notes or for editing.
- AI declaration location: None — No in-paper statement required by the FAST '28 call.
- Supplementary: Optional single separate supplemental PDF without page limit, anonymized; a prior workshop paper goes here (anonymized).
- Dual submission: Simultaneous submission prohibited (USENIX Conference Submissions Policy); arXiv and talks allowed but disclosed to the chairs on the form; papers rejected at the spring deadline cannot go to the fall deadline of the same FAST.
- Template: USENIX LaTeX template (usenix-2020-09.sty) or USENIX Word template (https://www.usenix.org/conferences/author-resources/paper-templates); 10-point Times Roman (or similar) on 12-point leading, two columns, text block 7 in x 9 in on 8.5 x 11 in paper (CFP), i.e. about 0.75 in side and 1 in top/bottom margins; PaperFactory's Word export takes one margin value, so the 1-inch default is kept (SOURCES.md, unprescribed formatting). Pages must be numbered; figures legible in black and white.
- Captions: Observed in FAST '26 PDFs: 'Figure N:' (72) and 'Table N:' (4). Figure captions below, table captions above.

### Reference style

- Bundled renderer: `cvf`.

- Style: USENIX (BibTeX plain/unsrt via usenix-2020-09.sty): numbered; renderer: `cvf`; list: Numbered [n]; order follows the BibTeX style the authors pick: alphabetical by first author (plain) and citation order (unsrt) both occur in accepted papers
- Renderer: The renderer `cvf` (natbib plain style) prints "[n] Firstname Surname and Firstname Surname. Title. Journal, vol(issue):first–last, year.", which matches the USENIX template's BibTeX output.
- Examples source: [32] from 'How Soon is Now?' (https://www.usenix.org/system/files/fast26-chen.pdf), [71] from 'Range as a Key is the Key!' (https://www.usenix.org/system/files/fast26-zhao.pdf). The renderer `cvf` reproduces both verbatim. Not stored: the Kunpeng 920 IEEE Micro entry (fast26-liu-yubo) because a line-break hyphen could not be told apart from the printed text.

Crossref checks:

- https://doi.org/10.1145/3572779 (api.crossref.org/works/10.1145/3572779 returned 200 on 2026-12-18)
- https://doi.org/10.1145/1089733.1089735 (api.crossref.org/works/10.1145/1089733.1089735 returned 200 on 2026-12-18)

### Accepted-paper statistics (min_* values)

- Sample: 4 FAST '26 long papers (USENIX open-access PDFs).
- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, author block, abstract, captions, table text and text inside vector figures, so prose is lower); figures/tables = highest 'Figure N'/'Table N' caption number before References; references = highest numbered label [n].
  - How Soon is Now? Preloading Images for Virtual Disks with ThinkAhead — https://www.usenix.org/system/files/fast26-chen.pdf: 9,407 words, 30 figures, 2 tables, 56 references
  - RosenBridge: A Framework for Enabling Express I/O Paths Across the Virtualization Boundary — https://www.usenix.org/system/files/fast26-qiu.pdf: 9,649 words, 15 figures, 1 tables, 84 references
  - “Range as a Key” is the Key! Fast and Compact Cloud Block Store Index with RASK — https://www.usenix.org/system/files/fast26-zhao.pdf: 10,748 words, 23 figures, 2 tables, 101 references
  - Accelerating Model Loading in LLM Inference by Programmable Page Cache — https://www.usenix.org/system/files/fast26-liu-yubo.pdf: 10,890 words, 12 figures, 3 tables, 41 references
- Words 9407-10890 (median 10198.5); figures 12-30 (median 19); tables 1-3 (median 2); references 41-101 (median 70).
- Proposed: min_body_words 8000, min_figures 10, min_tables 1, min_references 35.

### Open questions

- camera_ready: Final-paper page allowance not found in either call.
- figure_count: The fast26-chen count (30) includes figures numbered after the main text; the floor uses the lower papers.
- sample_size: Only 4 FAST '26 long papers sampled; word counts include figure text.

AI-written text: `submission_notes.ai_text_prohibited` is true (rule: USENIX FAST '28: authors must not submit papers produced entirely or substantively by generative AI; using AI to write an entire section, including related work or conclusion, violates the policy.); `check_paper` fails the critical `ai_text_policy` check unless `text_authorship` is "human".

## `usenix_atc` — ACM SIGOPS Annual Technical Conference (ATC), successor of the USENIX Annual Technical Conference

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-064, field CS / OS — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://atc.sigops.org/2026/cfp.html
- author_instructions_url: https://atc.sigops.org/2026/authors.html
- usenix_end_announcement_url: https://www.usenix.org/blog/usenix-atc-announcement
- usenix_legacy_statement_url: https://www.usenix.org/blog/preserving-legacy-usenix-atc
- last_usenix_call_url: https://www.usenix.org/conference/atc25/call-for-papers
- acm_ai_policy_url: https://www.acm.org/publications/policies/new-acm-policy-on-authorship

### Values and where they come from

- Venue: USENIX ended USENIX ATC after USENIX ATC '25 (Boston, 2025-07-07 to 07-09; announced in https://www.usenix.org/blog/usenix-atc-announcement; https://www.usenix.org/conference/atc26 redirects to atc25). ACM SIGOPS started 'ATC 2026' with 'the same community and scope as before' (Hong Kong, 2026-11-16 to 11-18; paper deadline 2026-06-10). This guideline follows the ATC 2026 call; no ATC 2027 call was posted on 2026-12-18. DOIs 10.1145/*.
- Page limit: 12 — Long submissions at most 12 pages, short at most 6, including all text, figures, tables and footnotes, excluding references and appendices; plus a 2-page extended abstract (references excluded).
- Camera-ready: 13 — Camera-ready: 13 pages of technical content (7 for short papers), up to 14 if the shepherd approves; references excluded; no appendices.
- Abstract: No abstract word limit; the two-page extended abstract is a separate review document.
- Review: Double-blind; two rounds (two-page extended abstract read by two reviewers, then 3-4 full reviews); early rejection; author response; conditional acceptance with shepherding
- Checklist: None — No paper checklist. Resubmissions give a summary of changes (about one page) on the submission form; artifact evaluation after acceptance.
- AI policy: ATC 2026: authors must not submit papers produced entirely or substantively by generative AI and must provide a statement attesting to that in HotCRP. As an ACM publication, the ACM Policy on Authorship applies (disclose generative-AI use; AI cannot be an author). PaperFactory drafts manuscript text with an AI model; a paper whose text is wholly or substantively generated by AI is not allowed here, so the authors must write the text themselves and use generated material at most as notes or for editing.
- AI declaration location: None — Attestation in HotCRP; ACM authorship policy also applies to the published paper.
- Supplementary: Optional appendix after the references in the submission (not central to the contributions); no appendices in the camera-ready.
- Dual submission: No simultaneous submission or previously published work; workshop versions allowed with significant new content; arXiv, technical reports, talks and social media explicitly permitted, but a known system name must be anonymized.
- Template: ACM acmart, sigplan format: \documentclass[sigplan,10pt]{acmart} (or the ACM Word template) (https://www.acm.org/publications/proceedings-template); A4 or US letter, text block 178 x 229 mm (7 x 9 in), two columns 8 mm apart, 10-point Times Roman or Linux Libertine on 12-point leading, numbered pages, hyperlinked references (CFP); the sigplan class sets these. margins: the 7 x 9 in block implies about 0.75 in side margins on letter; the 1-inch PaperFactory default is kept (SOURCES.md, unprescribed formatting).
- Captions: Observed in ATC 2026 arXiv PDFs: 'Figure N.' (85) and 'Table N.' (15) (acmart sigplan). Figure captions below, table captions above.

### Reference style

- Bundled renderer: `acm`. Dropped Savage et al. 1997 (10.1145/265924.265927): PaperFactory's parser cannot read it, so it fails the cross-style round-trip test. Dropped Dempster et al. 1977 (10.1111/j.2517-6161.1977.tb01600.x): the journal name does not survive the other renderers, so it fails the cross-style round-trip test.

- Style: ACM-Reference-Format (acmart): numbered; renderer: `acm`; list: Numbered, alphabetical by first author
- Renderer: The renderer `acm` prints "[n] Firstname Surname and Firstname Surname. YEAR. Title. Journal V, N (YEAR), a–b."; gap: current acmart prints DOIs as 'doi:10.xxxx/...' (renderer: https://doi.org/...) and may print a month inside the parentheses ('(May 2023)').
- Examples source: [28] and [48] from 'NosRacer' (arXiv 2610.11875v3), [8] from 'D-Pingmesh' (arXiv 2610.29787v1). The renderer `acm` reproduces all three verbatim. Not stored: entries that print a DOI, because current acmart prints 'doi:10.xxxx/...' while the renderer prints 'https://doi.org/10.xxxx/...' (e.g. '[25] M. Mitzenmacher. 2001. ... doi:10.1109/71.963420' in ELDR), and entries with a month inside the parentheses ('(Nov. 2024)'), which the renderer drops. Crossref stores the Eraser title as 'Eraser' with the rest as subtitle.

Crossref checks:

- https://doi.org/10.1145/359545.359563 (api.crossref.org/works/10.1145/359545.359563 returned 200 on 2026-12-18)
- https://doi.org/10.1145/265924.265927 (api.crossref.org/works/10.1145/265924.265927 returned 200 on 2026-12-18)
- https://doi.org/10.1111/j.2517-6161.1977.tb01600.x (api.crossref.org/works/10.1111/j.2517-6161.1977.tb01600.x returned 200 on 2026-12-18)

### Accepted-paper statistics (min_* values)

- Sample: 6 ATC 2026 papers (arXiv copies in acmart sigplan format, comments state acceptance at SIGOPS ATC 2026).
- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, author block, abstract, captions, table text and text inside vector figures, so prose is lower); figures/tables = highest 'Figure N'/'Table N' caption number before References; references = highest numbered label [n].
  - D-Pingmesh: Dynamic Probing and Fault Localization for Reconfigurable Datacenter Networks — https://arxiv.org/abs/2610.29787: 8,639 words, 13 figures, 1 tables, 37 references
  - gKSM: GPU Memory Deduplication at Driver Layer for Serverless LLM Inference — https://arxiv.org/abs/2610.25219: 9,428 words, 17 figures, 2 tables, 64 references
  - ELDR: Expert-Locality-Aware Decode Routing for PD-Disaggregated MoE Serving — https://arxiv.org/abs/2607.00466: 8,671 words, 19 figures, 3 tables, 46 references
  - PrefixFlow: Training-Time KV Caching for Schedule-Level Prefix Reuse in LLM RL Training — https://arxiv.org/abs/2606.01143: 9,119 words, 11 figures, 3 tables, 56 references
  - NosRacer: Dynamic Detection of Race Conditions in On-Device Network Operating Systems — https://arxiv.org/abs/2610.11875: 9,396 words, 4 figures, 6 tables, 64 references
  - Scaling LLM Agent Tool Access: The MCP Gateway — https://arxiv.org/abs/2607.15593: 9,744 words, 22 figures, 6 tables, 74 references
- Words 8639-9744 (median 9257.5); figures 4-22 (median 15); tables 1-6 (median 3); references 37-74 (median 60).
- Proposed: min_body_words 7500, min_figures 4, min_tables 1, min_references 35.

### Open questions

- kiise_mapping: KIISE list 2024-S-064 names 'USENIX Annual Technical Conference', which ended in 2025. Whether KIISE carries the S grade over to ACM SIGOPS ATC is not stated; the next KIISE revision should be checked. The key 'usenix_atc' is kept for the KIISE entry; the coordinator may prefer a key such as 'atc'.
- next_call: No ATC 2027 call (https://atc.sigops.org/2027/cfp.html returned 404 on 2026-12-18).
- usenix_name_statement: USENIX's statement asks any event reusing the 'ATC' name to keep USENIX ATC's ideals (e.g. free open access); ATC 2026 publishes under ACM Open Access with APCs for non-member institutions.
- acm_policy_text: ACM authorship policy page returned 403 on 2026-12-18; wording not re-read.
- sample_source: Papers sampled from arXiv versions (ACM DL returned 403); camera-ready formatting may differ.

AI-written text: `submission_notes.ai_text_prohibited` is true (rule: ATC 2026: authors must not submit papers produced entirely or substantively by generative AI and must provide a statement attesting to that in HotCRP.); `check_paper` fails the critical `ai_text_policy` check unless `text_authorship` is "human".

## `sosp` — ACM Symposium on Operating Systems Principles (SOSP)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-060, field CS / OS — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://sigops.org/s/conferences/sosp/2026/cfp.html
- author_instructions_url: https://sigops.org/s/conferences/sosp/2026/authors.html
- accepted_url: https://sigops.org/s/conferences/sosp/2026/accepted.html
- acm_ai_policy_url: https://www.acm.org/publications/policies/new-acm-policy-on-authorship

### Values and where they come from

- Venue: Annual. Latest call: SOSP 2026 (32nd), Prague, 2026-09-29 to 10-02; abstracts 2026-03-26, papers 2026-04-01. No SOSP 2027 call on 2026-12-18. DOIs 10.1145/*; papers of merit forwarded to ACM TOCS and CACM Research Highlights.
- Page limit: 12 — At most 12 pages of technical content including all text, figures and tables; references excluded.
- Camera-ready: 13 — Camera-ready: 13 pages of technical content, up to 14 with shepherd approval; references excluded; appendices only with shepherd approval and marked as not peer-reviewed.
- Abstract: No abstract word limit; abstract registration a week before the paper deadline.
- Review: Double-blind; author response (keep under 500 words); shepherding; optional artifact evaluation
- Checklist: None — No checklist; the Data Availability section (after the conclusion) is required from 2026 and feeds artifact evaluation.
- AI policy: Generative AI use must follow the ACM Policy on Authorship (use of generative AI tools must be disclosed in the work, e.g. in the acknowledgments; AI tools cannot be authors). The SOSP 2026 call states no venue-specific generative-AI rule.
- AI declaration location: Acknowledgments (ACM policy)
- Supplementary: Optional separate document (proofs, extra analyses, methodological details); PC not required to read it.
- Dual submission: No simultaneous submission or previously published work; workshop versions allowed with a copy and explanation; arXiv, technical reports, talks and social media explicitly permitted, but a known system name must be anonymized.
- Template: ACM acmart, sigplan format: \documentclass[sigplan,10pt]{acmart} (or the ACM Word template) (https://www.acm.org/publications/proceedings-template); A4 or US letter, text block 178 x 229 mm (7 x 9 in), two columns 8 mm apart, 10-point Times Roman or Linux Libertine on 12-point leading, numbered pages, hyperlinked references (CFP); the sigplan class sets these. margins: the 7 x 9 in block implies about 0.75 in side margins on letter; the 1-inch PaperFactory default is kept (SOURCES.md, unprescribed formatting).
- Captions: Observed in SOSP 2026 arXiv PDFs: 'Figure N.' (59) and 'Table N.' (15); a few use 'Figure N:'. Figure captions below, table captions above.

### Reference style

- Bundled renderer: `acm`. Dropped Hillis and Steele 1986 (10.1145/7902.7903): the 'Jr' name suffix is not kept by every renderer, so it fails the cross-style round-trip test.

- Style: ACM-Reference-Format (acmart): numbered; renderer: `acm`; list: Numbered, alphabetical by first author
- Renderer: The renderer `acm` prints "[n] Firstname Surname and Firstname Surname. YEAR. Title. Journal V, N (YEAR), a–b."; gap: current acmart prints DOIs as 'doi:10.xxxx/...' (renderer: https://doi.org/...) and may print a month inside the parentheses ('(May 2023)').
- Examples source: [12] from 'MeshRT' (arXiv 2611.08508v1), [84] from 'M2K' (arXiv 2603.24595v2), [47] from 'CryptDough' (arXiv 2608.17529v1, on the SOSP 2026 accepted list). The renderer `acm` reproduces all three verbatim. Not stored: entries printing 'doi:10.xxxx/...' (renderer prints https://doi.org/...) or a month in the parentheses, e.g. '[32] Sean Lie. 2023. ... IEEE Micro 43, 3 (May 2023), 18–30. doi:10.1109/MM.2023.3256384'. Crossref stores the Chandy-Lamport title as 'Distributed snapshots' with the rest as subtitle.

Crossref checks:

- https://doi.org/10.1145/214451.214456 (api.crossref.org/works/10.1145/214451.214456 returned 200 on 2026-12-18)
- https://doi.org/10.1109/tpds.2013.44 (api.crossref.org/works/10.1109/tpds.2013.44 returned 200 on 2026-12-18)
- https://doi.org/10.1145/7902.7903 (api.crossref.org/works/10.1145/7902.7903 returned 200 on 2026-12-18)

### Accepted-paper statistics (min_* values)

- Sample: 4 SOSP 2026 papers (arXiv copies in acmart sigplan format; titles on the SOSP 2026 accepted list).
- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, author block, abstract, captions, table text and text inside vector figures, so prose is lower); figures/tables = highest 'Figure N'/'Table N' caption number before References; references = highest numbered label [n].
  - Cerium: A Multi-GPU Framework for Terabyte-Scale Encrypted Inference — https://arxiv.org/abs/2512.11269: 9,891 words, 13 figures, 2 tables, 50 references
  - M2K: Making the Model-Kernel Interface Explicit for Reliable CUDA Kernel Verification — https://arxiv.org/abs/2603.24595: 10,618 words, 7 figures, 6 tables, 87 references
  - AgileLog: A Forkable Shared Log for Agents on Data Streams — https://arxiv.org/abs/2604.14590: 12,488 words, 17 figures, 0 tables, 144 references
  - MeshRT: Compile-Time Governed Wafer-Scale Runtime for Low-Latency High-Throughput Inference — https://arxiv.org/abs/2611.08508: 9,638 words, 10 figures, 4 tables, 74 references
- Words 9638-12488 (median 10254.5); figures 7-17 (median 11.5); tables 0-6 (median 3); references 50-144 (median 80.5).
- Proposed: min_body_words 8000, min_figures 6, min_tables 1, min_references 40.

### Open questions

- next_call: SOSP 2026 has taken place; https://sigops.org/s/conferences/sosp/2027/cfp.html returned 404 on 2026-12-18.
- acm_policy_text: ACM authorship policy page returned 403 on 2026-12-18; wording not re-read.
- tables: AgileLog has no table; min_tables 1 may reject a valid SOSP-style paper.
- sample_source: Papers sampled from arXiv versions (ACM DL returned 403); camera-ready formatting may differ.

## `eurosys` — European Conference on Computer Systems (EuroSys)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-016, field CS / OS — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://2027.eurosys.org/cfp.html
- acm_ai_policy_url: https://www.acm.org/publications/policies/new-acm-policy-on-authorship
- templates_url: https://www.acm.org/publications/proceedings-template

### Values and where they come from

- Venue: Two deadlines per year. Latest call: EuroSys 2027, Rabat, Morocco, 2027-04-19 to 04-22; spring paper 2026-05-14, fall paper 2026-09-24, fall notification 2027-01-29. No EuroSys 2028 call on 2026-12-18. DOIs 10.1145/*.
- Page limit: 12 — At most 12 pages of technical content plus as many pages as needed for references.
- Camera-ready: None — Camera-ready page allowance not stated in the EuroSys 2027 call.
- Abstract: No abstract word limit; titles and abstracts due one week before the paper.
- Review: Double-blind; author response (500 words recommended); revise-and-resubmit to the next cycle; shepherding
- Checklist: None — No checklist. At most three submissions per author per cycle; ORCID iDs for all authors; optional artifact evaluation after acceptance.
- AI policy: EuroSys 2027 adheres to ACM policies; the ACM Policy on Authorship requires that any use of AI tools (such as ChatGPT) be fully disclosed in the submission.
- AI declaration location: Acknowledgments (ACM policy)
- Supplementary: Optional separate file (proofs, additional results); reading it is optional for reviewers.
- Dual submission: No simultaneous submission or previously published work; arXiv, technical reports, talks and social media are not concurrent submissions but need a substantially different title and system name; a paper rejected in one cycle may not go to the immediately following cycle.
- Template: ACM acmart, sigplan format: \documentclass[sigplan,10pt]{acmart} (or the ACM Word template) (https://www.acm.org/publications/proceedings-template); A4 or US letter, text block 178 x 229 mm (7 x 9 in), two columns 8 mm apart, 10-point Times Roman or Linux Libertine on 12-point leading, numbered pages, hyperlinked references (CFP); the sigplan class sets these. margins: the 7 x 9 in block implies about 0.75 in side margins on letter; the 1-inch PaperFactory default is kept (SOURCES.md, unprescribed formatting).
- Captions: Observed in EuroSys 2026 arXiv PDFs: 'Figure N.' (44) and 'Table N.' (11). Figure captions below, table captions above.

### Reference style

- Bundled renderer: `acm`.

- Style: ACM-Reference-Format (acmart): numbered; renderer: `acm`; list: Numbered, alphabetical by first author
- Renderer: The renderer `acm` prints "[n] Firstname Surname and Firstname Surname. YEAR. Title. Journal V, N (YEAR), a–b."; gap: current acmart prints DOIs as 'doi:10.xxxx/...' (renderer: https://doi.org/...) and may print a month inside the parentheses ('(May 2023)').
- Examples source: [47] and [68] from 'CSnake' (arXiv 2509.26529v2), [24] from 'LCMP' (arXiv 2604.07836v1, EuroSys '26 footer). The renderer `acm` reproduces all three verbatim. Not stored: entries printing 'doi:10.xxxx/...' (renderer prints https://doi.org/...).

Crossref checks:

- https://doi.org/10.1109/2.585157 (api.crossref.org/works/10.1109/2.585157 returned 200 on 2026-12-18)
- https://doi.org/10.1145/3381915 (api.crossref.org/works/10.1145/3381915 returned 200 on 2026-12-18)
- https://doi.org/10.1109/jsac.2011.111002 (api.crossref.org/works/10.1109/jsac.2011.111002 returned 200 on 2026-12-18)

### Accepted-paper statistics (min_* values)

- Sample: 4 EuroSys 2026 papers (arXiv copies in acmart sigplan format; comments state acceptance at EuroSys 2026, main track).
- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, author block, abstract, captions, table text and text inside vector figures, so prose is lower); figures/tables = highest 'Figure N'/'Table N' caption number before References; references = highest numbered label [n].
  - CSnake: Detecting Self-Sustaining Cascading Failure via Causal Stitching of Fault Propagations — https://arxiv.org/abs/2509.26529: 10,937 words, 7 figures, 4 tables, 95 references
  - LoRAFusion: Efficient LoRA Fine-Tuning for LLMs — https://arxiv.org/abs/2510.00206: 10,472 words, 22 figures, 1 tables, 113 references
  - NecoFuzz: Effective Fuzzing of Nested Virtualization via Fuzz-Harness Virtual Machines — https://arxiv.org/abs/2512.08858: 10,339 words, 5 figures, 6 tables, 60 references
  - LCMP: Distributed Long-Haul Cost-Aware Multi-Path Routing for Inter-Datacenter RDMA Networks — https://arxiv.org/abs/2604.07836: 8,484 words, 11 figures, 0 tables, 67 references
- Words 8484-10937 (median 10405.5); figures 5-22 (median 9); tables 0-6 (median 2.5); references 60-113 (median 81).
- Proposed: min_body_words 7500, min_figures 4, min_tables 1, min_references 40.

### Open questions

- next_call: Both EuroSys 2027 deadlines have passed; https://2028.eurosys.org/ did not resolve on 2026-12-18.
- camera_ready: Camera-ready page allowance not found.
- acm_policy_text: ACM authorship policy page returned 403 on 2026-12-18; wording not re-read.
- tables: LCMP has no table; min_tables 1 may reject a valid EuroSys-style paper.
- sample_source: Papers sampled from arXiv versions (EuroSys 2026 accepted list and dblp could not be fetched); camera-ready formatting may differ.

## `sigmetrics` — ACM SIGMETRICS International Conference on Measurement and Modeling of Computer Systems (SIGMETRICS)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-056, field CS / OS — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://www.sigmetrics.org/sigmetrics2027/pages/cfp.html
- conference_url: https://www.sigmetrics.org/sigmetrics2027/
- acm_ai_policy_url: https://www.acm.org/publications/policies/new-acm-policy-on-authorship
- templates_url: https://www.acm.org/publications/proceedings-template

### Values and where they come from

- Venue: Three deadlines per year; papers are published in POMACS (journal-like series, 'Proc. ACM Meas. Anal. Comput. Syst., Vol. V, No. N, Article A'). Latest call: SIGMETRICS 2027, part of FCRC, Atlanta, 2027-06-07 to 06-10; winter paper deadline 2027-01-11. DOIs 10.1145/*.
- Page limit: 20 — Up to 20 pages of technical content in single-column acmsmall format (including tables and figures), plus unlimited pages for references; an appendix of unlimited length only to justify technical correctness (reviewers need not read it). No changes to margins, spacing or font sizes.
- Camera-ready: None — Final POMACS length not stated in the call.
- Abstract: No abstract word limit; substantive title and abstract required by the registration deadline.
- Review: Double-anonymous (Operational Systems track may name the organization or system); journal-style outcomes: accept with shepherding, reject (12-month ban), resubmit
- Checklist: None — No checklist; a reproducibility declaration at submission and, if accepted, a short reproducibility paragraph in the introduction; Fall/Winter submissions nominate a senior co-author as reviewer.
- AI policy: SIGMETRICS 2027: generative AI may be used to create content if the submission has no plagiarized, misrepresented or falsified content, the work as a whole represents the authors' own work and contributions rather than primarily the tool's output, and the authors take responsibility for all material; hallucinated content leads to summary rejection. The extent of AI and LLM use must be disclosed in the Methods section (ACM Policy on Authorship).
- AI declaration location: Methods
- Supplementary: Unlimited appendix in the same PDF, only to justify technical correctness; reviewers need not read it.
- Dual submission: ACM policy: no simultaneous submissions (including a paper under one-shot revision); preprints on arXiv or personal pages allowed; prior workshop extended abstracts (at most about 6 pages) allowed with substantial new material.
- Template: ACM acmart, acmsmall format: \documentclass[acmsmall, screen, review]{acmart} (https://www.acm.org/publications/proceedings-template); acmsmall prints on a 6.75 x 10 in page (486 x 720 pt in the sampled PDFs); page_size and margins are PaperFactory defaults because the export offers only A4/US Letter (SOURCES.md, unprescribed formatting). font_size: acmart default; not restated in the call.
- Captions: Observed in SIGMETRICS 2026 / POMACS arXiv PDFs (acmsmall): 'Fig. N.' (53) and 'Table N.' (32). Figure captions below, table captions above.

### Reference style

- Bundled renderer: `acm`.

- Style: ACM-Reference-Format (acmart): numbered; renderer: `acm`; list: Numbered, alphabetical by first author
- Renderer: The renderer `acm` prints "[n] Firstname Surname and Firstname Surname. YEAR. Title. Journal V, N (YEAR), a–b."; gap: current acmart prints DOIs as 'doi:10.xxxx/...' (renderer: https://doi.org/...) and may print a month inside the parentheses ('(May 2023)').
- Examples source: [35] and [31] from 'Geographical Centralization Resilience in Ethereum's Block-Building Paradigms' (arXiv 2509.21475v3, POMACS footer), [30] from 'The Price of Interoperability' (arXiv 2604.03083v1). The renderer `acm` reproduces all three verbatim. POMACS lists are numbered [n] with numeric citations in the sampled papers.

Crossref checks:

- https://doi.org/10.1109/18.61115 (api.crossref.org/works/10.1109/18.61115 returned 200 on 2026-12-18)
- https://doi.org/10.1145/3771572 (api.crossref.org/works/10.1145/3771572 returned 200 on 2026-12-18)
- https://doi.org/10.1109/tifs.2023.3281064 (api.crossref.org/works/10.1109/tifs.2023.3281064 returned 200 on 2026-12-18)

### Accepted-paper statistics (min_* values)

- Sample: 3 SIGMETRICS 2026 / POMACS papers (arXiv copies in acmsmall format).
- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, author block, abstract, captions, table text and text inside vector figures, so prose is lower); figures/tables = highest 'Figure N'/'Table N' caption number before References; references = highest numbered label [n].
  - Geographical Centralization Resilience in Ethereum's Block-Building Paradigms (POMACS 10(2), Article 39) — https://arxiv.org/abs/2509.21475: 11,596 words, 12 figures, 3 tables, 64 references
  - Assessing Resilience in Authoritative DNS Infrastructure Supporting Government Services — https://arxiv.org/abs/2512.13946: 11,060 words, 10 figures, 1 tables, 86 references
  - The Price of Interoperability: Exploring Cross-Chain Bridges and Their Economic Consequences (POMACS 10(2), Article 52) — https://arxiv.org/abs/2604.03083: 9,518 words, 5 figures, 15 tables, 55 references
- Words 9518-11596 (median 11060); figures 5-12 (median 10); tables 1-15 (median 3); references 55-86 (median 64).
- Proposed: min_body_words 8000, min_figures 4, min_tables 1, min_references 40.

### Open questions

- page_size: acmsmall pages are 6.75 x 10 in; PaperFactory's Word/PDF export only offers A4 or US Letter, so US Letter is recorded.
- camera_ready: Final POMACS page allowance not found.
- acm_policy_text: ACM authorship policy page returned 403 on 2026-12-18; wording not re-read.
- sample_size: Only 3 papers sampled; two other arXiv copies that claimed SIGMETRICS 2026 acceptance (2601.11696, 2608.14073) were not in acmsmall/ACM-Reference format and were dropped.

## `asplos` — ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-004, field CS / OS — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://www.asplos-conference.org/asplos2027/cfp/
- cfp_post_url: https://www.asplos-conference.org/?p=8512
- acm_ai_policy_url: https://www.acm.org/publications/policies/new-acm-policy-on-authorship
- empirical_evaluation_url: https://www.sigplan.org/Resources/EmpiricalEvaluation/

### Values and where they come from

- Call used: Latest call: ASPLOS 2027 (Heraklion, Crete, Greece, April 11-15, 2027), two cycles: April (paper 2026-04-15) and September (paper 2026-09-09). Papers of each cycle are published in separate volumes ahead of the conference. DOIs 10.1145/*.
- Page limit: 11 — At most 11 pages of single-spaced two-column text including all text, figures, tables and footnotes. Not counted: the acknowledgment section (only for generative-AI disclosure), the references and appendices. 'Squeezing' space (\vspace, packages) is forbidden and checked visually and automatically. All pages numbered. Resubmissions upload a separate change note (about one page).
- Camera-ready: 13 — Accepted papers and major revisions get +2 pages (13); 1-2 further pages may be purchased.
- Abstract: null — No abstract word limit stated; no separate abstract deadline. The rapid review reads only the first two pages.
- Review: Double-blind; rapid review of the first two pages, then full review; Accept / Major Revision / Reject; all accepted papers shepherded (anonymous_review True)
- Checklist: null
- AI policy: ASPLOS 2027 CFP 'Using Generative AI': authors must abide by the ACM authorship policy, which states that submissions must fully disclose their use of generative AI; AI tools may not be listed as authors; if the Acknowledgments section is used for the disclosure it must appear immediately before the References and is not counted in the 11-page limit.
- AI declaration section: Acknowledgments (immediately before References, not counted)
- Supplementary: Anonymized supplemental material and appendixes may be part of the submission PDF, no page limit; reviewers are neither required nor encouraged to read them.
- Dual submission: Not previously published or accepted in substantially similar form; no significant overlap under review elsewhere during the cycle. Exceptions: workshops without archived proceedings, IEEE CAL; technical reports and arXiv are not prior publications. No advertising from two weeks before the deadline until results. Papers rejected in one cycle may not go to the next cycle. At most 4 submissions per author per cycle.
- Deadlines: april_paper 2026-04-15; april_notification 2026-07-27; september_paper 2026-09-09; september_response 2026-12-01 to 2026-12-04; september_notification 2026-12-21
- Template: ACM acmart (sigplan), options sigplan, anonymous, review, nonacm (https://www.acm.org/publications/proceedings-template)
- Formatting: CFP table: body 10 pt (not 9 pt), abstract 10 pt, section headings 12 pt bold, subsections 10 pt bold, captions 9 pt, text in figures/tables >= 8 pt (preferably >= 9 pt), reference entries 8 pt. Figures should be color-blind friendly. The review option adds line numbers. Font family is the acmart default, not stated by the CFP.
- Captions: acmart sigplan prints 'Figure N.'/'Table N.' (37 of 48 figure and 13 of 17 table captions in the sample; the rest 'Figure N:'/'Table N:'). Positions are the acmart convention, not restated in the CFP.

### Reference style

- Bundled renderer: `acm`. Renderer `acm` prints a known DOI as 'https://doi.org/10....'. acmart 2.x (ACM-Reference-Format.bst v2.2, shipped e.g. in the ISCA 2027 kit) prints 'doi:10....' (linked), as seen in most ASPLOS 2026, ISCA 2025, DAC 2026 and PACT 2026 lists; older kits (bst v2.1, e.g. the MICRO 2026 kit) print 'https://doi.org/...'. references.renderer_options {"doi_format": "doi:{doi}"} gives the 'doi:' form; it is not set here because the stored examples print 'https://doi.org/'.

- Style: ACM-Reference-Format (acmart): numbered, alphabetical, full names of all authors
- List: Numbered, alphabetical by first author; full first and last names of every author (no 'et al.'); a link (preferably DOI) for each entry is appreciated
- Renderer: `acm` reproduces the stored entries verbatim (checked with `render()` and `validate_references()` on 2026-12-18). Renderer `acm` prints a known DOI as 'https://doi.org/10....'. acmart 2.x (ACM-Reference-Format.bst v2.2, shipped e.g. in the ISCA 2027 kit) prints 'doi:10....' (linked), as seen in most ASPLOS 2026, ISCA 2025, DAC 2026 and PACT 2026 lists; older kits (bst v2.1, e.g. the MICRO 2026 kit) print 'https://doi.org/...'. Entries printed with 'doi:' are therefore not reproduced and were not stored.
- Examples source: [11] from 'The Configuration Wall' (ASPLOS 2026, https://arxiv.org/abs/2511.10397); [39] and [6] from 'A Data-Driven Dynamic Execution Orchestration Architecture' (ASPLOS 2026, https://arxiv.org/abs/2602.17119), which uses the older 'https://doi.org/' form. Not stored: [26] Ilic et al. 2014 and [57] Sakaguchi et al. 2021 (printed 'doi:10....', see renderer_note); [6] Baccarani et al. in 2511.10397 prints year 2005 for a 1984 paper. Line-break spaces inside DOIs from pdftotext were removed.

Crossref checks:

- https://doi.org/10.1109/mm.2023.3256796 (api.crossref.org/works/10.1109/mm.2023.3256796 returned 200 on 2026-12-18; title, authors, volume, issue, pages and year match the stored entry)
- https://doi.org/10.1109/mm.2017.60 (api.crossref.org/works/10.1109/mm.2017.60 returned 200 on 2026-12-18; title, authors, volume, issue, pages and year match the stored entry)
- https://doi.org/10.1109/jssc.2016.2616357 (api.crossref.org/works/10.1109/jssc.2016.2616357 returned 200 on 2026-12-18; title, authors, volume, issue, pages and year match the stored entry)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest 'Figure N'/'Fig. N' and 'Table N'/'TABLE R' caption number before References (IEEE Roman table numbers checked by hand); references = highest numbered label.
- Sampled 6 ASPLOS 2026 papers (arXiv copies in acmart sigplan): 7,776-9,602 words before References (median 8,525), counted from pdftotext including title, abstract, captions and table text. 6,500 is a floor for an 11-page paper.
- Sample of 6 ASPLOS 2026 papers: figures 10-17 (median 13), tables 1-8 (median 2), references 39-73 (median 54). Papers: https://arxiv.org/abs/2511.10397, https://arxiv.org/abs/2512.00722, https://arxiv.org/abs/2601.19213, https://arxiv.org/abs/2602.12422, https://arxiv.org/abs/2601.17580, https://arxiv.org/abs/2602.17119.
- Proposed: min_body_words 6500, min_figures 8, min_tables 1, min_references 35.

### Open questions

- next_call: ASPLOS 2028 call not found; the 2027 deadlines have passed (September notification 2026-12-21).
- acm_policy_text: ACM authorship policy page itself not re-read; the CFP quotes it.
- sample_versions: Sampled arXiv copies may differ from the ACM DL versions of record (ACM DL not fetched).
- doi_form: Most ASPLOS 2026 lists print 'doi:10...' (acmart 2.x); the renderer prints 'https://doi.org/...'.

## `hpca` — IEEE International Symposium on High-Performance Computer Architecture (HPCA)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-019, field CS / Arch — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://conf.researchr.org/track/hpca-2027/hpca-2027-main-conference
- sigarch_cfp_url: https://www.sigarch.org/call-contributions/hpca-2027/
- ieee_ai_policy_url: https://pspb.ieee.org/images/files/PSPB/opsmanual.pdf

### Values and where they come from

- Call used: Latest call: HPCA 2027 (33rd), Salt Lake City, Utah, 20-24 March 2027 (co-located with CGO, PPoPP, CC); paper registration 2026-07-24, paper 2026-07-31. A separate Industry Track exists. DOIs 10.1109/HPCA*.
- Page limit: 11 — At most 11 pages of single-spaced two-column text, not including references (unlimited). The 'AI use' appendix after the references is not counted. Page numbers required.
- Camera-ready: null — Camera-ready instructions for 2027 are 'TBA' on the call page.
- Abstract: null — No word limit; abstract set in 9 pt Times bold. The registered abstract must reflect the submitted paper.
- Review: Double-blind; revision/rebuttal period; each paper names a senior author who may serve on the light PC (anonymous_review True)
- Checklist: null
- AI policy: HPCA 2027 'Policy on use of AI' quotes IEEE PSPB Operations Manual 8.2.1.B.10: AI-generated content (text, figures, images, code) shall be disclosed in the acknowledgments, naming the AI system and the sections that use it, with the level of use; editing/grammar use is outside the policy (disclosure recommended). HPCA implements this as an appendix titled 'AI use' after the references, not counted in the page limit.
- AI declaration section: Appendix 'AI use' after References (not counted)
- Supplementary: Not mentioned in the call.
- Dual submission: Not previously published or accepted in substantially similar form (conference, journal, archived workshop) and not under review elsewhere during HPCA review. Exceptions: workshops without archived proceedings, IEEE CAL, arXiv (change the title for the HPCA version). Do not omit or anonymize self-references; cite in the third person.
- Deadlines: registration 2026-07-24; paper 2026-07-31; rebuttal 2026-09-28 to 2026-10-11; notification 2026-11-06
- Template: HPCA 2027 LaTeX template (IEEEtran conference, IEEEtranS.bst) (https://conf.researchr.org/getImage/hpca-2027/orig/hpca2027-latex-template.tar.gz)
- Formatting: Call table: body 10 pt Times (minimum), abstract 9 pt Times bold, section headings 12 pt small caps, subsection headings 10 pt italic, captions 9 pt minimum, references 8 pt with all authors' names. Colors must stay distinguishable in grayscale.
- Captions: IEEEtran convention: 'Fig. N.' (53 of 77 sampled captions; the rest 'Fig. N:') and 'TABLE I' with the title on the next line, above the table.

### Reference style

- Bundled renderer: `ieeetran`. Set 2026-12-18; the research notes below describe the gap it closes.

- Style: IEEEtranS (IEEE numbered, sorted alphabetically): all authors listed
- List: Numbered, alphabetical by first author (IEEEtranS); every author listed, papers not meeting this are rejected
- Renderer: null. No existing renderer matches. The venue requires every author to be listed (no 'et al.') and the IEEEtran list uses spaced initials and a serial comma: '[n] A. B. Surname, C. Surname, and D. Surname, “Sentence-case title,” Journal Name in Full, vol. V, no. N, pp. a–b, YEAR.' (en dash in page ranges). Renderer `ieee` reproduces only 1-2 author entries: with three or more authors it prints 'First et al.' (max_authors 2) and, if max_authors is raised through formatting_rules, it still drops the serial comma ('H. Rastogi and O. Mutlu' instead of 'H. Rastogi, and O. Mutlu'). A fix would be an `ieee` option with max_authors=None and ', and' before the last of three or more names. HPCA lists are sorted alphabetically (IEEEtranS).
- Examples source: [37] from 'BARD' (HPCA 2026, https://arxiv.org/abs/2512.18300); [38] and [11] from 'Focus' (HPCA 2026, https://arxiv.org/abs/2512.14661). Titles are lower-cased by IEEEtran from the bib entries. No 1-2 author journal entry was found in the sampled lists, so renderer `ieee` reproduces none of these (see renderer_gap). Not stored: entries with '[Online]. Available:' URLs or 'p. a–b' page forms (Cyclone, https://arxiv.org/abs/2511.15910).

Crossref checks:

- https://doi.org/10.1109/tpds.2016.2526003 (api.crossref.org/works/10.1109/tpds.2016.2526003 returned 200 on 2026-12-18; title, authors, volume, issue, pages and year match the stored entry)
- https://doi.org/10.1109/lca.2020.2973991 (api.crossref.org/works/10.1109/lca.2020.2973991 returned 200 on 2026-12-18; title, authors, volume, issue, pages and year match the stored entry)
- https://doi.org/10.1109/mm.2021.3061394 (api.crossref.org/works/10.1109/mm.2021.3061394 returned 200 on 2026-12-18; title, authors, volume, issue, pages and year match the stored entry)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest 'Figure N'/'Fig. N' and 'Table N'/'TABLE R' caption number before References (IEEE Roman table numbers checked by hand); references = highest numbered label.
- Sampled 5 HPCA 2026 papers (IEEEtran, arXiv copies): 8,501-10,593 words before References (median 9,966), extracted-PDF count incl. title, abstract, captions and table text.
- Sample of 5 HPCA 2026 papers: figures 13-24 (median 17), tables 0-10 (median 5; one paper had none), references 36-83 (median 59). Papers: https://arxiv.org/abs/2511.15910, https://arxiv.org/abs/2512.01541, https://arxiv.org/abs/2512.18300, https://arxiv.org/abs/2601.20429, https://arxiv.org/abs/2512.14661.
- Proposed: min_body_words 7000, min_figures 10, min_tables 1, min_references 35.

### Open questions

- redirect: The call says full instructions are at https://2027.hpca-conf.org/call-for-papers/, which returned 404 on 2026-12-18; the researchr track page was used.
- camera_ready: Camera-ready deadline and page limit are TBA.
- dates_conflict: The track page header gives 20-24 March 2027; a search snippet of the same page mentioned 30 January - 3 February 2027. The header date was used.
- supplementary: No rule on supplementary material or appendices other than 'AI use'.
- next_call: HPCA 2027 deadlines have passed; HPCA 2028 call not found.

## `isca` — ACM/IEEE International Symposium on Computer Architecture (ISCA)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-028, field CS / Arch — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://iscaconf.org/isca2027/submit/guidelines.php
- cfp_url: https://iscaconf.org/isca2027/submit/callforpapers.php
- acm_ai_policy_url: https://www.acm.org/publications/policies/new-acm-policy-on-authorship
- ieee_ai_policy_url: https://journals.ieeeauthorcenter.ieee.org/become-an-ieee-journal-author/publishing-ethics/guidelines-and-policies/submission-and-peer-review-policies/#ai-generated-text

### Values and where they come from

- Call used: Latest call: ISCA 2027 (54th), Atlanta, June 5-9, 2027; abstract 2026-11-09, paper 2026-11-16, decisions 2027-03-26. Main and industry tracks. Recent ISCA proceedings alternate between ACM and IEEE; the 2027 template is ACM acmart sigconf (submission format matches camera-ready).
- Page limit: 11 — At most 11 pages of single-spaced two-column text, not including references (unlimited). Everything else, including any appendix, must fit in the 11 pages. A resubmission change note (about one page) is uploaded separately and not counted. Phase 0 compliance check desk-rejects format, figure-font, page-limit, anonymity and AI-disclosure violations.
- Camera-ready: null — Not stated in the ISCA 2027 pages.
- Abstract: null — No word limit stated.
- Review: Double-blind; Phase 0 compliance check; three first-round reviews, a fourth for papers that advance; rebuttal/revision period (anonymous_review True)
- Checklist: null
- AI policy: ISCA 2027 'Guidelines for Use of Generative AI Tools': refers to the ACM and IEEE authorship policies; generative AI may be used with explicit disclosure of how it was used in the Acknowledgement section; AI cannot be an author; co-authors take full responsibility; editing/grammar use needs no disclosure (recommended). Generative-AI disclosure is part of the Phase 0 desk-reject check.
- AI declaration section: Acknowledgments
- Supplementary: Not allowed outside the page limit: all material other than references, including appendices, must fit within 11 pages.
- Dual submission: Concurrent submission policy in the call: not previously published or accepted in substantially similar form, not under review elsewhere; exceptions for IEEE CAL, arXiv and workshops without archived proceedings (use a different title if on arXiv). Resubmissions from ISCA, HPCA, ASPLOS, MICRO or elsewhere need a change note. At most 8 main-track submissions per author; at least one senior author registers as reserve reviewer.
- Deadlines: abstract 2026-11-09; paper 2026-11-16; rebuttal 2027-02-16 to 2027-03-08; notification 2027-03-26
- Template: ISCA 2027 ACM LaTeX template (acmart sigconf, screen, review) (https://iscaconf.org/isca2027/submit/ISCA2027_ACM_template.zip)
- Formatting: Guidelines: use the ACM Primary Article Template in sigconf style matching the camera-ready format; do not modify margins, fonts or line spacing; include page numbers. font_size 9 is the sigconf class default, not stated by ISCA. Figures must be legible and distinguishable in grayscale.
- Captions: acmart sigconf: 'Figure N:' (57 of 58 sampled) and 'Table N:' (15 of 15). Positions are the acmart convention.

### Reference style

- Bundled renderer: `acm`. Renderer `acm` prints a known DOI as 'https://doi.org/10....'. acmart 2.x (ACM-Reference-Format.bst v2.2, shipped e.g. in the ISCA 2027 kit) prints 'doi:10....' (linked), as seen in most ASPLOS 2026, ISCA 2025, DAC 2026 and PACT 2026 lists; older kits (bst v2.1, e.g. the MICRO 2026 kit) print 'https://doi.org/...'. references.renderer_options {"doi_format": "doi:{doi}"} gives the 'doi:' form; it is not set here because the stored examples print 'https://doi.org/'.

- Style: ACM-Reference-Format (acmart): numbered, alphabetical, all authors
- List: Numbered, alphabetical by first author; each reference must list all authors (no 'et al.'), otherwise the paper is rejected
- Renderer: `acm` reproduces the stored entries verbatim (checked with `render()` and `validate_references()` on 2026-12-18). Renderer `acm` prints a known DOI as 'https://doi.org/10....'. acmart 2.x (ACM-Reference-Format.bst v2.2, shipped e.g. in the ISCA 2027 kit) prints 'doi:10....' (linked), as seen in most ASPLOS 2026, ISCA 2025, DAC 2026 and PACT 2026 lists; older kits (bst v2.1, e.g. the MICRO 2026 kit) print 'https://doi.org/...'. Entries printed with 'doi:' are therefore not reproduced and were not stored.
- Examples source: [7] and [30] from 'Ecco' (ISCA 2025, https://arxiv.org/abs/2505.06901); [98] from 'DX100' (ISCA 2025, https://arxiv.org/abs/2505.23073). ISCA 2025 was the latest ACM-format ISCA sampled; the ISCA 2027 kit's bst v2.2 prints DOIs as 'doi:...'. Not stored: [31] Jeon et al. 'HMC-MAC' (printed 2017, Crossref 2018); [59] Sakaguchi et al. (Crossref title is only 'WinoGrande'); DX100 entries printed with 'doi:'.

Crossref checks:

- https://doi.org/10.1109/mm.2021.3061394 (api.crossref.org/works/10.1109/mm.2021.3061394 returned 200 on 2026-12-18; title, authors, volume, issue, pages and year match the stored entry)
- https://doi.org/10.1109/jrproc.1952.273898 (api.crossref.org/works/10.1109/jrproc.1952.273898 returned 200 on 2026-12-18; title, authors, volume, issue, pages and year match the stored entry)
- https://doi.org/10.1109/mm.2015.33 (api.crossref.org/works/10.1109/mm.2015.33 returned 200 on 2026-12-18; title, authors, volume, issue, pages and year match the stored entry)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest 'Figure N'/'Fig. N' and 'Table N'/'TABLE R' caption number before References (IEEE Roman table numbers checked by hand); references = highest numbered label.
- Sampled 4 ISCA 2025 papers (ACM sigconf, arXiv copies): 9,659-11,676 words before References (median 10,497), extracted-PDF count incl. captions and table text.
- Sample of 4 ISCA 2025 papers: figures 14-17 (median 14), tables 3-4, references 66-134 (median 84.5). ISCA 2026 papers were not sampled. Papers: https://arxiv.org/abs/2503.23076, https://arxiv.org/abs/2504.16339, https://arxiv.org/abs/2505.06901, https://arxiv.org/abs/2505.23073.
- Proposed: min_body_words 8000, min_figures 10, min_tables 2, min_references 50.

### Open questions

- camera_ready: Camera-ready page limit and publisher of the ISCA 2027 proceedings not stated (template is ACM).
- sample_year: Minimums and examples come from ISCA 2025 (ACM format); ISCA 2026 papers were not sampled.
- font_size: font_size 9 is the acmart sigconf default, not an ISCA rule.

## `micro` — IEEE/ACM International Symposium on Microarchitecture (MICRO)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-035, field CS / Arch — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://www.microarch.org/micro59/submit/guidelines.php
- cfp_url: https://www.microarch.org/micro59/submit/papers.php
- sigarch_cfp_url: https://www.sigarch.org/call-contributions/micro-2026/

### Values and where they come from

- Call used: Latest call: MICRO 2026 (59th), Athens, Greece, October 31 - November 4, 2026; abstract 2026-03-31, paper 2026-04-07, notification 2026-07-07, camera-ready 2026-09-11. No MICRO 2027 call was posted on microarch.org on 2026-12-18. Industry Track since 2026.
- Page limit: 11 — At most 11 pages of single-spaced two-column text, not including references (unlimited). No appendix allowed. No space squeezing; submissions are visually and automatically inspected.
- Camera-ready: null — Not stated on the MICRO 2026 pages read.
- Abstract: null — No word limit; title and abstract must be close to final by the abstract deadline.
- Review: Double-blind; rebuttal/revision period (2026: June 3-17) (anonymous_review True)
- Checklist: null
- AI policy: null — No generative-AI rule found on the MICRO 2026 call, guidelines or main pages. Submissions must not include acknowledgments, so an ACM- or IEEE-style acknowledgment disclosure cannot be placed in the review copy.
- AI declaration section: null
- Supplementary: No appendix allowed; no supplementary material mentioned.
- Dual submission: Not previously published or accepted (conference, journal, archived workshop) and not under review elsewhere during MICRO review; exceptions for workshops without archived proceedings, IEEE CAL and arXiv (declare on the submission form).
- Deadlines: abstract 2026-03-31; paper 2026-04-07; rebuttal 2026-06-03 to 2026-06-17; notification 2026-07-07; camera_ready 2026-09-11
- Template: MICRO 2026 LaTeX template (acmart sigconf, screen, review) (https://www.microarch.org/micro59/submit/micro59-latex-template.zip)
- Formatting: Guidelines table (for non-template users): body 9 pt Times minimum, abstract 9 pt Times, section headings 12 pt, subsection headings 10 pt, captions 9 pt minimum, references 8 pt listing all authors. The template is strongly encouraged and must not be adjusted. Figures distinguishable in grayscale.
- Captions: Published MICRO 2026 papers (IEEEtran): 34 'Fig. N.' and 34 'Fig. N:' captions and 'TABLE I' above tables. The acmart submission template prints 'Figure N:'/'Table N:'.

### Reference style

- Bundled renderer: `ieeetran`. Set 2026-12-18; the research notes below describe the gap it closes. Renderer `ieeetran` (published MICRO 2026 papers). The submission template produces ACM-Reference-Format (renderer `acm`, alphabetical, 'https://doi.org/' DOI form from bst v2.1).

- Style: Submission: ACM-Reference-Format (template); published MICRO 2026 papers: IEEEtran numbered in citation order; all authors listed
- List: Numbered in order of citation (IEEE camera-ready); each reference must list all authors (no 'et al.'), otherwise rejected
- Renderer: null. No existing renderer matches. The venue requires every author to be listed (no 'et al.') and the IEEEtran list uses spaced initials and a serial comma: '[n] A. B. Surname, C. Surname, and D. Surname, “Sentence-case title,” Journal Name in Full, vol. V, no. N, pp. a–b, YEAR.' (en dash in page ranges). Renderer `ieee` reproduces only 1-2 author entries: with three or more authors it prints 'First et al.' (max_authors 2) and, if max_authors is raised through formatting_rules, it still drops the serial comma ('H. Rastogi and O. Mutlu' instead of 'H. Rastogi, and O. Mutlu'). A fix would be an `ieee` option with max_authors=None and ', and' before the last of three or more names. Published MICRO 2026 lists are in citation order. The submission template instead produces ACM-Reference-Format (renderer `acm`, alphabetical, 'https://doi.org/' DOI form from bst v2.1).
- Examples source: [52] and [49] from 'Superscalar Loop Processors' (MICRO 2026, https://arxiv.org/abs/2611.01904); [51] from 'CacheFlex' (MICRO 2026, https://arxiv.org/abs/2610.12940). Renderer `ieee` reproduces [52] and [49] verbatim but not [51] (five authors; see renderer_gap). Not stored: [33] Shomron and Weiser in SnakeCharmer (printed 2018, Crossref 2019); [47] Tomasulo (also reproduced by `ieee`) left out to keep three examples.

Crossref checks:

- https://doi.org/10.1109/5.476078 (api.crossref.org/works/10.1109/5.476078 returned 200 on 2026-12-18; title, authors, volume, issue, pages and year match the stored entry)
- https://doi.org/10.1109/40.755465 (api.crossref.org/works/10.1109/40.755465 returned 200 on 2026-12-18; title, authors, volume, issue, pages and year match the stored entry)
- https://doi.org/10.1109/tvlsi.2009.2020989 (api.crossref.org/works/10.1109/tvlsi.2009.2020989 returned 200 on 2026-12-18; title, authors, volume, issue, pages and year match the stored entry)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest 'Figure N'/'Fig. N' and 'Table N'/'TABLE R' caption number before References (IEEE Roman table numbers checked by hand); references = highest numbered label.
- Sampled 4 MICRO 2026 papers (IEEE camera-ready format, arXiv copies): 9,072-11,701 words before References (median 10,032), extracted-PDF count incl. captions and table text.
- Sample of 4 MICRO 2026 papers: figures 9-26 (median 18), tables 2-4 (median 3), references 41-95 (median 59.5). Papers: https://arxiv.org/abs/2610.12940, https://arxiv.org/abs/2610.30990, https://arxiv.org/abs/2610.39797, https://arxiv.org/abs/2611.01904.
- Proposed: min_body_words 7500, min_figures 8, min_tables 2, min_references 40.

### Open questions

- next_call: MICRO 2027 call not posted (microarch.org/micro60/ returned 404 on 2026-12-18); all values are for MICRO 2026.
- ai_policy: No AI-use rule found; ACM/IEEE publisher policies probably apply but the venue does not say where to disclose.
- camera_ready: Camera-ready page limit and template not read; sampled MICRO 2026 papers are IEEEtran with an IEEE copyright line.
- template_vs_published: Submission template (acmart) and published format (IEEEtran) differ; references and captions here follow the published papers.

## `pact` — International Conference on Parallel Architectures and Compilation Techniques (PACT)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-042, field CS / Arch — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://pact2026.github.io/submit
- sigarch_cfp_url: https://www.sigarch.org/call-contributions/pact-2026/
- acm_policies_url: https://www.acm.org/publications/policies
- ieee_policies_url: https://ieeexplore.ieee.org/Xplorehelp/author-center/publishing-policies

### Values and where they come from

- Call used: Latest call: PACT 2026, Chicago, IL, October 19-22, 2026; abstracts 2026-04-17 (extended to 04-23), papers 2026-04-24 (extended to 04-30). PACT 2026 papers use the ACM sigconf format; PACT 2025 papers were in IEEE format. No PACT 2027 call found.
- Page limit: 10 — Submission: at most 10 pages excluding references, ACM 8.5 x 11 in double-column, 9 pt, text box no larger than 7.15 x 9 in. The SIGARCH listing says 12 pages; the official call's 12 pages is the camera-ready limit.
- Camera-ready: 12 — 12 pages excluding references, plus an optional 2-page Artifact Appendix.
- Abstract: 299 — Call: 'Papers must include an abstract of under 300 words' (stored as 299).
- Review: Double-blind; rebuttal period; non-accepted papers considered for 2-page posters unless opted out (anonymous_review True)
- Checklist: null
- AI policy: null — The PACT 2026 call has no generative-AI rule; it only says authors agree to all ACM and IEEE publication policies (both include AI-disclosure rules).
- AI declaration section: null
- Supplementary: A single anonymized PDF with additional proofs, results or datasets; reviewers need not consult it.
- Dual submission: Original material not previously published or under review elsewhere; workshops without copyrighted proceedings allowed; arXiv/technical reports permitted but authors should not publicize or upload the submitted version during review.
- Deadlines: abstract 2026-04-23 (extended from 2026-04-17); paper 2026-04-30 (extended from 2026-04-24); rebuttal 2026-07-19 to 2026-07-23; notification 2026-08-05; camera_ready 2026-09-16
- Template: ACM acmart (sigconf) (https://authors.acm.org/proceedings/production-information/taps-production-workflow)
- Formatting: Figures and graphs must be readable without magnification. Font family is the acmart default, not stated by the call.
- Captions: acmart sigconf: 'Figure N:' (66/66) and 'Table N:' (20/20) in the PACT 2026 sample.

### Reference style

- Bundled renderer: `acm`. Renderer `acm` prints a known DOI as 'https://doi.org/10....'. acmart 2.x (ACM-Reference-Format.bst v2.2, shipped e.g. in the ISCA 2027 kit) prints 'doi:10....' (linked), as seen in most ASPLOS 2026, ISCA 2025, DAC 2026 and PACT 2026 lists; older kits (bst v2.1, e.g. the MICRO 2026 kit) print 'https://doi.org/...'. references.renderer_options {"doi_format": "doi:{doi}"} gives the 'doi:' form; it is not set here because the stored examples print 'https://doi.org/'.

- Style: ACM-Reference-Format (acmart): numbered, alphabetical
- List: Numbered, alphabetical by first author
- Renderer: `acm` reproduces the stored entries verbatim (checked with `render()` and `validate_references()` on 2026-12-18). Renderer `acm` prints a known DOI as 'https://doi.org/10....'. acmart 2.x (ACM-Reference-Format.bst v2.2, shipped e.g. in the ISCA 2027 kit) prints 'doi:10....' (linked), as seen in most ASPLOS 2026, ISCA 2025, DAC 2026 and PACT 2026 lists; older kits (bst v2.1, e.g. the MICRO 2026 kit) print 'https://doi.org/...'. Entries printed with 'doi:' are therefore not reproduced and were not stored.
- Examples source: From PACT 2024 ACM-format papers: [12] 'SZKP' (https://arxiv.org/abs/2408.05890); [42] and [6] 'Trimma' (https://arxiv.org/abs/2402.16343). The PACT 2026 lists print DOIs as 'doi:10....' (e.g. [43] Shreedhar and Varghese in EAServe, https://arxiv.org/abs/2609.31551), which renderer `acm` does not reproduce, and one PACT 2026 paper (2610.30448) uses a different surname-first ACM variant. Not stored: [45] Lee et al. 'CLOCK-DWF' (title hyphenation lost in the PDF text).

Crossref checks:

- https://doi.org/10.1109/te.1969.4320436 (api.crossref.org/works/10.1109/te.1969.4320436 returned 200 on 2026-12-18; title, authors, volume, issue, pages and year match the stored entry)
- https://doi.org/10.1038/nature14539 (api.crossref.org/works/10.1038/nature14539 returned 200 on 2026-12-18; title, authors, volume, issue, pages and year match the stored entry)
- https://doi.org/10.1145/362686.362692 (api.crossref.org/works/10.1145/362686.362692 returned 200 on 2026-12-18; title, authors, volume, issue, pages and year match the stored entry)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest 'Figure N'/'Fig. N' and 'Table N'/'TABLE R' caption number before References (IEEE Roman table numbers checked by hand); references = highest numbered label.
- Sampled 4 PACT 2026 papers (ACM sigconf, arXiv copies): 7,847-10,054 words before References (median 9,018), extracted-PDF count incl. captions and table text. A 2-page poster (2611.08526) was excluded.
- Sample of 4 PACT 2026 papers: figures 12-18 (median 16), tables 3-7 (median 5), references 40-112 (median 48). Papers: https://arxiv.org/abs/2609.22335, https://arxiv.org/abs/2609.31551, https://arxiv.org/abs/2610.05123, https://arxiv.org/abs/2610.30448.
- Proposed: min_body_words 7000, min_figures 10, min_tables 2, min_references 35.

### Open questions

- page_limit_conflict: Official call: 10 pages (submission), 12 (camera-ready); SIGARCH listing: 12 pages. 10 is stored.
- ai_policy: No venue-specific AI disclosure rule; ACM authorship policy would apply to ACM-format proceedings (not confirmed by the call).
- next_call: PACT 2027 call not found (pact2027.github.io returned 404).
- examples_year: Reproducible examples are from PACT 2024 (older 'https://doi.org/' form); PACT 2026 lists use 'doi:'.

## `dac` — ACM/IEEE Design Automation Conference (DAC)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-012, field CS / Arch — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://dac.com/2027/program/research-manuscript-submissions
- cfc_url: https://dac.com/2027/authors/call-for-contributions
- ieee_submission_policies_url: https://conferences.ieeeauthorcenter.ieee.org/author-ethics/guidelines-and-policies/submission-policies/

### Values and where they come from

- Call used: Latest call: DAC 2027 Research Manuscripts; abstract 2026-11-11, manuscript 2026-11-18 (5 PM US Pacific), notifications 2027-03-08, proceedings manuscript 2027-03-31; DAC begins 2027-07-11. Publication requires registration and in-person presentation (poster). Acceptance rates 20-25%.
- Page limit: 6 — Up to 6 pages excluding references, double-column, 9 or 10 pt, plus exactly one additional page for references only ('6+1, not 7'); any other content on the reference page means desk rejection. All references must fit on that one page.
- Camera-ready: 6 — Final version must not differ significantly from the submission and must fit author information and acknowledgments within the 6 pages (reference page as in the submission).
- Abstract: null — The stage-one submission form asks for an abstract of approximately 100 words; no limit is stated for the abstract in the manuscript.
- Review: Double-blind (TPC chair knows identities); two-stage submission (abstract, then manuscript); no resubmission to fix problems after the deadline (anonymous_review True)
- Checklist: null
- AI policy: DAC 2027 'Policy on AI/LLMs/ChatGPT' (follows ACM/IEEE policy): use of AI tools is permitted; content generated by LLMs (text, figures, images, code) must be disclosed in a separate section headed 'Content Generated by AI', naming the LLMs and the sections that use them with the level of use; editing, grammar, translation and knowledge retrieval need no disclosure (recommended); authors are fully responsible; LLMs cannot be authors. DAC 2027 also pilots an organizer-run LLM report per paper after human reviews are locked.
- AI declaration section: Content Generated by AI
- Supplementary: Not allowed: the FAQ says all submissions are subject to the 6+1 page limit (no 4-page supplement).
- Dual submission: Original work not previously published in indexed databases and not under review elsewhere; extended versions may not be submitted before DAC notification; overlapping papers under review must be disclosed (with PDFs for unpublished related work); arXiv allowed.
- Deadlines: abstract 2026-11-11 (5 PM US Pacific); manuscript 2026-11-18 (5 PM US Pacific); accepted_ids 2027-02-22; notification 2027-03-08; proceedings_manuscript 2027-03-31
- Template: IEEE conference templates (submission); sampled DAC 2026 camera-ready papers use ACM acmart sigconf (https://www.ieee.org/conferences/publishing/templates)
- Formatting: Call: 'within 6 pages, excluding references, double-columned, 9 or 10-pt font, in PDF format only ... follow the IEEE Templates'. font_size 10 is the IEEE conference template default (9 pt also allowed). Margins and page size are those of the IEEE template, not restated by DAC.
- Captions: Published DAC 2026 papers (acmart sigconf): 'Figure N:' (29/29) and 'Table N:' (10/10). The IEEE submission template would print 'Fig. N.' and 'TABLE I'.

### Reference style

- Bundled renderer: `acm`. Renderer `acm` prints a known DOI as 'https://doi.org/10....'. acmart 2.x (ACM-Reference-Format.bst v2.2, shipped e.g. in the ISCA 2027 kit) prints 'doi:10....' (linked), as seen in most ASPLOS 2026, ISCA 2025, DAC 2026 and PACT 2026 lists; older kits (bst v2.1, e.g. the MICRO 2026 kit) print 'https://doi.org/...'. references.renderer_options {"doi_format": "doi:{doi}"} gives the 'doi:' form; it is not set here because the stored examples print 'https://doi.org/'. The DAC submission rule names the IEEE templates, whose IEEEtran list is not reproduced by any renderer (see the HPCA/MICRO renderer_gap); `acm` matches the published DAC 2026 lists.

- Style: ACM-Reference-Format in the published DAC 2026 papers (numbered, alphabetical); submission template IEEE
- List: Numbered, alphabetical by first author (published DAC 2026 papers); all references on the single extra reference page
- Renderer: `acm` reproduces the stored entries verbatim (checked with `render()` and `validate_references()` on 2026-12-18). Renderer `acm` prints a known DOI as 'https://doi.org/10....'. acmart 2.x (ACM-Reference-Format.bst v2.2, shipped e.g. in the ISCA 2027 kit) prints 'doi:10....' (linked), as seen in most ASPLOS 2026, ISCA 2025, DAC 2026 and PACT 2026 lists; older kits (bst v2.1, e.g. the MICRO 2026 kit) print 'https://doi.org/...'. Entries printed with 'doi:' are therefore not reproduced and were not stored. The DAC submission rule names the IEEE templates, whose IEEEtran list is not reproduced by any renderer (see the HPCA/MICRO renderer_gap); `acm` matches the published DAC 2026 lists.
- Examples source: All from 'SePArate' (DAC 2026, https://arxiv.org/abs/2608.30410). Not stored: [6] Kim and Behdinan (printed 2023, Crossref issued 2022); entries in ZK-Flex and the EM side-channel paper printed with 'doi:'.

Crossref checks:

- https://doi.org/10.1109/tsm.2018.2841416 (api.crossref.org/works/10.1109/tsm.2018.2841416 returned 200 on 2026-12-18; title, authors, volume, issue, pages and year match the stored entry)
- https://doi.org/10.1109/tsm.2020.3020985 (api.crossref.org/works/10.1109/tsm.2020.3020985 returned 200 on 2026-12-18; title, authors, volume, issue, pages and year match the stored entry)
- https://doi.org/10.1109/tsm.2019.2940334 (api.crossref.org/works/10.1109/tsm.2019.2940334 returned 200 on 2026-12-18; title, authors, volume, issue, pages and year match the stored entry)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest 'Figure N'/'Fig. N' and 'Table N'/'TABLE R' caption number before References (IEEE Roman table numbers checked by hand); references = highest numbered label.
- Sampled 4 DAC 2026 papers (ACM sigconf camera-ready, arXiv copies): 4,120-5,085 words before References (median 4,409), extracted-PDF count incl. captions and table text.
- Sample of 4 DAC 2026 papers: figures 4-9 (median 8), tables 0-6 (median 2), references 28-39 (median 34). Papers: https://arxiv.org/abs/2606.03046, https://arxiv.org/abs/2608.28412, https://arxiv.org/abs/2608.30394, https://arxiv.org/abs/2608.30410.
- Proposed: min_body_words 3500, min_figures 4, min_tables 1, min_references 25.

### Open questions

- template_conflict: Submission rule: IEEE templates; sampled DAC 2026 camera-ready papers are ACM acmart sigconf ('DAC ’26', ACM Reference Format). The camera-ready template for 2027 was not read.
- conference_location: DAC 2027 location not read (timeline gives the start date 2027-07-11 only).
- abstract_form: The ~100-word abstract applies to the submission form; no in-paper abstract limit found.

## `sc` — International Conference for High Performance Computing, Networking, Storage, and Analysis (SC)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-051, field CS / HPC — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://sc27.supercomputing.org/?p=449
- previous_call_url: https://sc26.supercomputing.org/?p=449
- ad_ae_url: https://sc27.supercomputing.org/program/papers/ad-ae-appendices/
- template_url: https://www.acm.org/publications/proceedings-template
- SC27 call read on the papers page (?p=449); SC26 and SC25 pages read for comparison: SC26 required the IEEE template and a paper checklist, SC25 and SC27 the ACM sigconf template.
- AI-generated text policy quoted from the SC27 page (same as SC26 apart from wording).

### Values and where they come from

- Call: Latest call: SC27 Technical Papers (paper submissions close 2027-04-01; papers presented 2027-11-16 to 2027-11-18). SC alternates templates: SC25 and SC27 use the ACM proceedings template (sigconf), SC26 used the IEEE proceedings template. Accepted papers must be presented in person.
- Page limit: 10 — Submissions are limited to 10 two-column pages (US letter), excluding the bibliography, using the ACM proceedings template. AD and AE appendices do not count against the 10 pages. Papers exceeding the page limit are rejected without review (SC26 wording).
- Camera-ready: None
- Abstract: None — No abstract word limit stated; title, abstract and metadata are submitted first (abstract deadline 2027-03-25).
- Review: Double-anonymous for the paper, potentially double-open for the AD/AE appendices; 3-4 reviews per paper; rebuttal
- Checklist: None — SC26 required a paper checklist (embedded in the submission form, not counted in the page limit); the SC27 page does not mention it. The mandatory Artifact Description appendix and the badge application are the SC27 reproducibility requirements.
- AI policy: SC permits AI tools to help improve the submission text; authors must verify accuracy and are accountable for any AI-generated content that could be plagiarism or misconduct (e.g. fabrication of facts or data); AI tools cannot be authors. Any AI-generated text must be disclosed in the acknowledgments section, and the sections that use AI-generated text must cite the AI system; the acknowledgment stays double-anonymous (no funding or author information).
- AI disclosure location: Acknowledgments (anonymous at submission), with a citation to the AI system in the affected sections
- Supplementary: Artifact Description appendix mandatory (AD form within two weeks of submission; 2027-04-28); Artifact Evaluation appendix optional; badge application mandatory; accepted papers may add supplemental material (proofs, videos, images) to the final version.
- Dual submission: Only work not previously published in peer-reviewed venues; arXiv, institutional repositories and personal websites allowed; workshop papers eligible with 30% new material. Gordon Bell Prize submissions go through the nomination portal and cannot be submitted in parallel as technical papers.
- Template: ACM acmart (sigconf; 'review' option recommended), Word Interim Layout allowed (https://www.acm.org/publications/proceedings-template)
- Formatting defaults: margins: margins set by acmart, not read; PaperFactory default (as for cacaie and the other unprescribed journals; SOURCES.md); line_spacing: single-spaced template class; not stated as a rule; font: Linux Libertine (acmart; LinLibertine/LinBiolinum embedded in the sampled SC25 PDFs); font_size: acmart sigconf default, not stated by SC
- Captions: acmart sigconf convention (table captions above, figure captions below); 'Figure N:'/'Table N:' observed in SC25 papers (LCI, MLP-Offload, arXiv 2510.23330).
- Deadlines: cycle SC27; submissions_open 2027-02-25; abstract 2027-03-25; paper 2027-04-01 (no extensions); ad_appendix 2027-04-28; rebuttal 2027-05-31 to 2027-06-03; notification 2027-07-01; ae_appendix_badge_application 2027-07-26; final_paper 2027-08-30; conference_papers 2027-11-16 to 2027-11-18

### Reference style

- Bundled renderer: `acm`.

- Style: ACM-Reference-Format (acmart): numbered; renderer: `acm`; list: Numbered, alphabetical by first author.
- Examples: [3] from arXiv 2510.23330 (SC '25, ACM sigconf; the title typo 'Hiearchical' is the paper's own); [5] from arXiv 2509.02480 (MLP-Offload, SC '25). Both print no DOI; DOIs found on Crossref. Crossref dates the Cai et al. issue 2022 (online 2021). SC strongly encourages DOIs for all cited works; current acmart prints them as 'doi:10....' after the pages, while the 'acm' renderer prints 'https://doi.org/10....', so SC25 entries with printed DOIs (e.g. LCI [18] Demaine et al. 2001, 'doi:10.1109/71.932714') are not stored.
- Every stored example renders verbatim with the renderer (checked with `render(example, key, number=n)` against this draft via `PAPERFACTORY_GUIDELINES_DIR`), and `verify_references()` reports all of them `verified` (Cai et al. with the note 'year 2021 != 2022 (within one year: online vs issue date)').

Crossref checks (api.crossref.org/works/<doi>, 2026-12-18):

- sc_cai: https://doi.org/10.1109/tpds.2021.3132413 returned 200 — 'TensorOpt: Exploring the Tradeoffs in Distributed DNN Training With Auto-Parallelism', IEEE Transactions on Parallel and Distributed Systems 33(8) 1967-1981, 2022, first author Cai
- sc_barnes: https://doi.org/10.1038/324446a0 returned 200 — 'A hierarchical O(N log N) force-calculation algorithm', Nature 324(6096) 446-449, 1986, first author Barnes

### Accepted-paper statistics (min_* values)

- Method: `pdftotext` of the arXiv PDF; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest caption number before References (Roman numerals for IEEE tables); references = highest [n] label.

- https://arxiv.org/abs/2507.11512 'Scaling the memory wall using mixed-precision -- HPG-MxP on an exascale machine': 7,270 words, 9 figures, 2 tables, 31 references
- https://arxiv.org/abs/2505.01864 'LCI: a Lightweight Communication Interface for Efficient Asynchronous Multithreaded Communication': 9,045 words, 8 figures, 2 tables, 62 references
- https://arxiv.org/abs/2509.02480 'MLP-Offload: Multi-Level, Multi-Path Offloading for LLM Pre-training to Break the GPU Memory Wall': 9,647 words, 15 figures, 2 tables, 53 references
- https://arxiv.org/abs/2510.23330 'The First Star-by-star $N$-body/Hydrodynamics Simulation of Our Galaxy Coupling with a Surrogate Model': 7,700 words, 7 figures, 4 tables, 36 references

- Sampled 4 SC25 papers (arXiv copies in the ACM sigconf format, 12-13 pages): 7,270-9,647 words before References (median 8,373). 6,500 is a floor for 10 two-column pages.
- Sample of 4 SC25 papers: figures 7-15 (median 8.5), tables 2-4 (median 2), references 31-62 (median 44.5). arXiv 2507.11512 (HPG-MxP), 2505.01864 (LCI), 2509.02480 (MLP-Offload), 2510.23330 (star-by-star galaxy simulation; possibly the Gordon Bell track).
- Proposed: min_body_words 6500, min_figures 6, min_tables 2, min_references 30.

### Open questions

- camera_ready: No camera-ready page limit stated on the SC27 page.
- checklist: SC26's mandatory paper checklist is not mentioned for SC27; confirm on the submission form.
- page_limit_enforcement: The SC27 page's rejection sentence is truncated ('Examples include papers the AD artifacts'); the SC26 wording (double-blind, page limit, AD) is used.
- sample: Samples are SC25 (ACM template, like SC27); SC26 papers used the IEEE template. arXiv 2510.23330 may be a Gordon Bell paper; 2507.11512 uses a biblatex list, so its reference count is approximate.

## `ppopp` — ACM SIGPLAN Annual Symposium on Principles and Practice of Parallel Programming (PPoPP)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-047, field CS / HPC — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://ppopp27.sigplan.org/track/PPoPP-2027-papers
- acm_ai_policy_url: https://www.acm.org/publications/policies/new-acm-policy-on-authorship
- template_url: https://www.acm.org/publications/proceedings-template
- Call quoted: 'two-column ACM Conference Format, specifically the acmart document class ... with the sigplan option and 10-point font size'; 'maximum of 10 pages of text and figures, but NOT INCLUDING references'; references 'must include the names of all authors (not et al.)'; 'Appendices are not allowed'; abstract '(100–400 words)'.
- Generative-AI paragraph quoted from the call (ACM Policy on Authorship section).

### Values and where they come from

- Call: Latest call: PPoPP 2027 (32nd; paper submission 2026-08-03, closed; co-located with HPCA/CGO/CC 2027, Salt Lake City, 2027-03-20 to 2027-03-24). All accepted papers are published Open Access in the ACM DL (APC or ACM OPEN). DOIs 10.1145/*. Rejected papers become poster candidates (two-page summaries in the proceedings).
- Page limit: 10 — Maximum 10 pages of text and figures, not including references (no page limit for references). Appendices are not allowed. Papers that exceed the length requirement, deviate from the format or are late are rejected. Caption fonts at least 9 pt, fonts in figures/tables at least 8 pt; format checked with tools.
- Camera-ready: None
- Abstract: 400 — The submission must include an abstract of 100-400 words (call for papers); PaperFactory applies the 400-word maximum to the paper abstract.
- Review: Double-blind (ACM SIGPLAN review policy); author response period; TPMS may be used for assignment
- Checklist: None — No checklist. Artifact Evaluation is optional and encouraged for accepted papers.
- AI policy: ACM Policy on Authorship: generative AI tools (e.g. ChatGPT, Copilot, Claude) may not be listed as authors. Their use to assist in creating content (text, code, figures, data) is permitted but must be fully disclosed in the Acknowledgments section. Authors are fully responsible for all content, including the accuracy of text, references, data and figures; undisclosed AI-generated content or fabricated references may be desk-rejected or retracted.
- AI disclosure location: Acknowledgments
- Supplementary: Supplementary material (proofs, source code) as PDF or ZIP; reviewers look at it at their discretion. Appendices are not allowed in the paper.
- Dual submission: No explicit rule in the call beyond ACM publication policies; drafts may be posted on the web and presented in talks; author list fixed at submission.
- Template: ACM acmart (sigplan option, 10 pt); Word or other LaTeX templates only if all formatting rules are followed (https://www.acm.org/publications/proceedings-template)
- Formatting defaults: margins: margins set by acmart, not read; PaperFactory default (as for cacaie and the other unprescribed journals; SOURCES.md); line_spacing: single-spaced template class; not stated as a rule; font: Linux Libertine (acmart; LinLibertine/LinBiolinum in the sampled PDFs); page_size: acmart US Letter observed (612 x 792 pt); the PDF must print on A4 and US Letter
- Captions: acmart sigplan prints 'Figure N.'/'Table N.' (observed in PDScope, LIBRA and the eigensolver paper); EvoCG prints 'Figure N:'. Caption fonts at least 9 pt, figure/table fonts at least 8 pt.
- Deadlines: cycle PPoPP 2027 (closed); paper 2026-08-03; author_response 2026-10-13 to 2026-10-15; notification 2026-10-26; artifact_submission 2026-11-09; artifact_notification 2026-12-14; final_paper TBA on the call page; conference 2027-03-20 to 2027-03-24, Salt Lake City

### Reference style

- Bundled renderer: `acm`.

- Style: ACM-Reference-Format (acmart): numbered; renderer: `acm`; list: Numbered, alphabetical by first author.
- Examples: From 'EvoCG: Self-Evolving Precision Control for Faster Conjugate Gradient' (PPoPP '27), arXiv 2611.04469, acmart output. PPoPP rule: references must list all authors (not et al.) and spell out year and venue rather than only a DOI link; [1] of the same paper ends its author list with 'et al.', against that rule, and is not stored. Other PPoPP '27 papers (LIBRA) print 'doi:10....' (newer acmart), which the 'acm' renderer writes as 'https://doi.org/...'.
- Every stored example renders verbatim with the renderer (checked with `render(example, key, number=n)` against this draft via `PAPERFACTORY_GUIDELINES_DIR`), and `verify_references()` reports all of them `verified`.

Crossref checks (api.crossref.org/works/<doi>, 2026-12-18):

- ppopp_choquette: https://doi.org/10.1109/MM.2021.3061394 returned 200 — 'NVIDIA A100 Tensor Core GPU: Performance and Innovation', IEEE Micro 41(2) 29-35, 2021, first author Choquette
- ppopp_clark: https://doi.org/10.1016/j.cpc.2010.05.002 returned 200 — 'Solving lattice QCD systems of equations using mixed precision solvers on GPUs', Computer Physics Communications 181(9) 1517-1528, 2010, first author Clark
- ppopp_williams: https://doi.org/10.1145/1498765.1498785 returned 200 — 'Roofline', Communications of the ACM 52(4) 65-76, 2009, first author Williams

### Accepted-paper statistics (min_* values)

- Method: `pdftotext` of the arXiv PDF; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest caption number before References (Roman numerals for IEEE tables); references = highest [n] label.

- https://arxiv.org/abs/2611.04469 'EvoCG: Self-Evolving Precision Control for Faster Conjugate Gradient': 6,430 words, 10 figures, 2 tables, 46 references
- https://arxiv.org/abs/2610.39216 'PDScope: Breaking the Prefill-Decode Seesaw for Memory-Bound MoE Inference': 6,241 words, 14 figures, 5 tables, 45 references
- https://arxiv.org/abs/2611.32008 'LIBRA: Runtime Co-Tuning of Batch Size and Parallelism for Time-Efficient LLM Training': 7,489 words, 10 figures, 5 tables, 45 references
- https://arxiv.org/abs/2605.26599 'Revisiting Eigenvalue-Only Divide-and-Conquer Tridiagonal Eigensolver from Algorithmic Perspective': 7,384 words, 6 figures, 5 tables, 35 references

- Sampled 4 PPoPP 2027 papers (arXiv copies in the acmart sigplan format, 11-15 pages): 6,241-7,489 words before References (median 6,907). 5,500 is a floor for 10 two-column pages.
- Sample of 4 PPoPP 2027 papers: figures 6-14 (median 10), tables 2-5 (median 5), references 35-46 (median 45). arXiv 2611.04469 (EvoCG), 2610.39216 (PDScope), 2611.32008 (LIBRA), 2605.26599 (tridiagonal eigensolver).
- Proposed: min_body_words 5500, min_figures 6, min_tables 2, min_references 30.

### Open questions

- camera_ready: No camera-ready page limit and no final-paper date (TBA) on the call page.
- response_period: The dates table says 2026-10-13 to 2026-10-15; the text says October 6-8, 2026.
- acm_policy_text: acm.org returned HTTP 403; the ACM authorship policy (updated 2026-05-14 per CoNEXT) was not re-read; the PPoPP call's own summary is stored.
- next_cycle: PPoPP 2028 call not yet posted.

## `rtas` — IEEE Real-Time and Embedded Technology and Applications Symposium (RTAS)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-048, field CS / OS — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://2027.rtas.org/cfp/
- submission_url: https://2027.rtas.org/submission
- tcrts_transparency_url: https://cmte.ieee.org/tcrts/conferences/transparency/
- tcrts_anonymity_url: https://cmte.ieee.org/tcrts/double-anonymous-submission-requirements/
- Submission page quoted: '\documentclass[10pt, conference]{IEEEtran}', 'strictly limited to 11 pages of technical content. Additional pages are permitted only for acknowledgments and references', 'Accepted papers may use up to 12 pages'.
- TCRTS Transparency Policy read (Responsible Use of Generative-AI section).

### Values and where they come from

- Call: Latest call: RTAS 2027 (33rd; part of CPS-IoT Week, Boulder, Colorado, 2027-05-17 to 2027-05-20; firm submission deadline 2026-11-05, closed). Two tracks: Track 1 Systems (real implementation or industrial case study required), Track 2 Applied Methodologies and Foundations (experimental results section required). Papers not presented in person are removed from IEEE Xplore.
- Page limit: 11 — The main body is strictly limited to 11 pages of technical content; additional pages only for acknowledgments and references. Violations of format, page limits, anonymity or the AI policy may be desk-rejected.
- Camera-ready: 12
- Abstract: None — No abstract word limit stated.
- Review: Double-anonymous (TCRTS Double-Anonymous Submission Requirements); possibly two-round review; rebuttal for papers under review
- Checklist: None — No checklist. Optional Artifact Evaluation for accepted papers; anonymous repositories encouraged; every author needs an ORCID iD.
- AI policy: IEEE rules on AI-generated text and the IEEE TCRTS Transparency Policy apply. Generative AI may assist paper preparation (e.g. language editing), but any AI-generated content (text, figures, images, code) must be disclosed in the Acknowledgments section, detailing the exact sections or research artifacts assisted; authors remain solely responsible for accuracy and plagiarism.
- AI disclosure location: Acknowledgments
- Supplementary: Supplementary PDF or ZIP (max 600 MB) through HotCRP; must be anonymous; no links to personal websites, GitHub or cloud storage in the paper; must not circumvent the page limit.
- Dual submission: Original work not published or concurrently submitted elsewhere; extensions of workshop papers with a DOI need at least 30% new technical material and must be disclosed.
- Template: IEEE conference template, \documentclass[10pt, conference]{IEEEtran}; default margins and line spacing (https://www.ieee.org/conferences/publishing/templates.html)
- Formatting defaults: margins: margins set by IEEEtran, not read; PaperFactory default (as for cacaie and the other unprescribed journals; SOURCES.md); line_spacing: single-spaced template class (default line spacing required); font: Times (IEEEtran; NimbusRomNo9L in the sampled PDFs); page_size: US Letter observed in the sampled RTAS 2026 PDFs, not stated; the PC chair may request sources to check the format
- Captions: IEEEtran: 'Fig. N.' below figures, 'TABLE I' above tables; RTAS 2026 papers also print 'Fig. N:' and 'TABLE I:' (subcaption packages).
- Deadlines: cycle RTAS 2027; paper 2026-11-05 (firm); author_response 2027-01-11 to 2027-01-15; notification 2027-01-28 (tentative); brief_presentation 2027-02-11; artifact_evaluation 2027-02-18; camera_ready 2027-03-30; conference 2027-05-17 to 2027-05-20, Boulder (CPS-IoT Week)

### Reference style

- Bundled renderer: `ieeetran`. Set 2026-12-18; the research notes below describe the gap it closes.

- Style: IEEE (IEEEtran): numbered in order of citation; renderer: `ieee`; list: Numbered in order of citation.
- Examples: From 'Real-Time Language Model Jamming: A Case Study for Live Music Accompaniment Generation' (RTAS 2026), arXiv 2606.11886. The 'ieee' renderer reproduces IEEEtran entries with one or two authors and entries printed as 'First et al.'; the sampled RTAS/RTSS papers list every author with a serial comma ('A, B, and C'), which the renderer prints as 'A et al.' (max_authors 2) without the serial comma, so entries with three or more listed authors are not stored as examples. The en dash in page ranges is taken from these examples.
- Every stored example renders verbatim with the renderer (checked with `render(example, key, number=n)` against this draft via `PAPERFACTORY_GUIDELINES_DIR`), and `verify_references()` reports all of them `verified`.

Crossref checks (api.crossref.org/works/<doi>, 2026-12-18):

- rtas_pachet: https://doi.org/10.1076/jnmr.32.3.333.16861 returned 200 — 'The Continuator: Musical Interaction With Style', Journal of New Music Research 32(3) 333-341, 2003, first author Pachet
- rtas_cont: https://doi.org/10.1109/tpami.2009.106 returned 200 — 'A Coupled Duration-Focused Architecture for Real-Time Music-to-Score Alignment', IEEE Transactions on Pattern Analysis and Machine Intelligence 32(6) 974-987, 2010, first author Cont

### Accepted-paper statistics (min_* values)

- Method: `pdftotext` of the arXiv PDF; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest caption number before References (Roman numerals for IEEE tables); references = highest [n] label.

- https://arxiv.org/abs/2606.11886 'Real-Time Language Model Jamming: A Case Study for Live Music Accompaniment Generation': 8,385 words, 4 figures, 3 tables, 34 references
- https://arxiv.org/abs/2603.26054 'Per-Bank Memory Bandwidth Regulation for Predictable and Performant Real-Time System': 7,740 words, 8 figures, 6 tables, 66 references
- https://arxiv.org/abs/2603.20146 'A Controller Synthesis Framework for Weakly-Hard Control Systems': 9,601 words, 5 figures, 8 tables, 61 references

- Sampled 3 RTAS 2026 papers (arXiv copies in IEEEtran, 13-14 pages): 7,740-9,601 words before References (median 8,385). 7,000 is a floor for 11 two-column pages.
- Sample of 3 RTAS 2026 papers: figures 4-8 (median 5), tables 3-8 (median 6), references 34-66 (median 61). arXiv 2606.11886 (live music accompaniment), 2603.26054 (per-bank bandwidth regulation), 2603.20146 (weakly-hard controller synthesis). RTAS 2027 papers are not yet accepted (notification 2027-01-28).
- Proposed: min_body_words 7000, min_figures 4, min_tables 2, min_references 30.

### Open questions

- dates: The site's sidebar gives the Artifact Evaluation deadline as 'Feb 18, 2026' while the dates table says 2027-02-18; the table is used.
- page_size: No page size stated; US Letter observed in RTAS 2026 PDFs.
- sample_size: Only 3 RTAS 2026 papers sampled (RTAS 2027 notification is 2027-01-28).

## `rtss` — IEEE Real-Time Systems Symposium (RTSS)

Added 2026-12-18; checked 2026-12-22.

### Update 2026-12-22

This replaces the older values below where they differ.

- RTSS 2027 home page read (https://2027.rtss.org/): abstract 2027-05-24, paper 2027-05-27, notification 2027-07-30. The call and submission instructions are 'coming soon', so the format rules are still RTSS 2026.

### KIISE grade

- S (최우수), list no. 2024-S-049, field CS / OS — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://2026.rtss.org/submissions/cfp/
- submission_rules_url: https://2026.rtss.org/submissions/submission/
- next_edition_url: https://2027.rtss.org/author-info/
- tcrts_transparency_url: https://cmte.ieee.org/tcrts/conferences/transparency/
- tcrts_anonymity_url: https://cmte.ieee.org/tcrts/double-anonymous-submission-requirements/
- RTSS 2027 site (https://2027.rtss.org/) read: dates TBD, Author Info says the call is 'coming soon'. RTSS 2026 call and submission rules are stored.
- Submission rules quoted: 'limited to 11 pages of technical content, with additional pages permitted for acknowledgements and bibliography only. Final versions ... limited to 12 pages'.
- TCRTS Transparency Policy read (Responsible Use of Generative-AI section, with an indicative acknowledgment example).

### Values and where they come from

- Call: Latest posted call: RTSS 2026 (47th; Yokohama, 2026-12-09 to 2026-12-11; abstract 2026-05-21, paper 2026-05-26). RTSS 2027 (48th, Naples, 2027-11-30 to 2027-12-03) has a site but its call and dates are 'coming soon'/TBD. Two tracks: Track 1 Real-Time Systems and Foundations, Track 2 Design and Applications.
- Page limit: 11 — The main body is limited to 11 pages of technical content, with additional pages permitted for acknowledgements and bibliography only.
- Camera-ready: 12
- Abstract: None — No abstract word limit stated; abstracts registered before the paper deadline (placeholder abstracts were withdrawn in 2026).
- Review: Double-anonymous (TCRTS Double-Anonymous Submission Requirements); RTSS 2026 used a staged (two-round) review with rebuttal and conditional acceptance with shepherding
- Checklist: None — No checklist. Optional Artifact Evaluation for accepted papers.
- AI policy: IEEE rules on AI-generated text and the IEEE TCRTS Transparency Policy ('Responsible Use of Generative-AI'): generative-AI tools are not authors; tools that can synthesize text, suggest arguments, insert citations, rewrite sections or create diagrams/images must be supervised and their use disclosed in the acknowledgments, naming the tools and cross-referencing the paragraphs, sections, figures and research artifacts (e.g. code) they helped create; all factual claims must be verified by humans. Pure editing tools (spell/grammar checking, sentence rephrasing, translation) need no attribution.
- AI disclosure location: Acknowledgments
- Supplementary: Supplementary materials and artifacts (code, proofs, data, short videos) up to 600 MB as a ZIP through the submission form, anonymous, not published afterwards; not a way to add an arbitrary-length appendix.
- Dual submission: Original work not previously published or concurrently submitted; workshop papers with a DOI need at least 30% new material; accepted papers must be presented in person (no pre-recorded talks) or are left out of the proceedings.
- Template: IEEE conference template (IEEEtran conference mode) (https://www.ieee.org/conferences/publishing/templates.html)
- Formatting defaults: margins: margins set by IEEEtran, not read; PaperFactory default (as for cacaie and the other unprescribed journals; SOURCES.md); line_spacing: single-spaced template class; font, font_size: IEEEtran conference default (Times 10 pt, NimbusRomNo9L in the sampled PDFs), not stated by RTSS; page_size: US Letter observed in the sampled RTSS 2026 PDFs, not stated
- Captions: IEEEtran: 'Fig. N.' below figures, 'TABLE I' above tables (observed in RTSS 2026 papers).
- Deadlines: cycle RTSS 2026 (passed; RTSS 2027 dates TBD); abstract 2026-05-21; paper 2026-05-26; artifact 2026-08-21; conference 2026-12-09 to 2026-12-11, Yokohama; next_conference RTSS 2027: 2027-11-30 to 2027-12-03, Naples

### Reference style

- Bundled renderer: `ieeetran`. Set 2026-12-18; the research notes below describe the gap it closes.

- Style: IEEE (IEEEtran): numbered in order of citation; renderer: `ieee`; list: Numbered in order of citation.
- Examples: [2] from 'ProsaBuddy' (RTSS 2026, arXiv 2610.03796); [40] from 'JENGA' (RTSS 2026, arXiv 2609.01077); [7] from 'Real-Time Hard Peak Age-of-Information Safety with No-Regret Learning' (RTSS 2026, arXiv 2607.27626). The 'ieee' renderer reproduces IEEEtran entries with one or two authors and entries printed as 'First et al.'; the sampled RTAS/RTSS papers list every author with a serial comma ('A, B, and C'), which the renderer prints as 'A et al.' (max_authors 2) without the serial comma, so entries with three or more listed authors are not stored as examples. JENGA [34] Bloomfield and Lala (IEEE Security & Privacy 2013, 10.1109/msp.2013.95) also renders and verifies but is not stored.
- Every stored example renders verbatim with the renderer (checked with `render(example, key, number=n)` against this draft via `PAPERFACTORY_GUIDELINES_DIR`), and `verify_references()` reports all of them `verified`.

Crossref checks (api.crossref.org/works/<doi>, 2026-12-18):

- rtss_gunzel: https://doi.org/10.1007/s11241-020-09353-0 returned 200 — 'Correspondence Article: Counterexample for suspension-aware schedulability analysis of EDF scheduling', Real-Time Systems 56(4) 490-493, 2020, first author Günzel
- rtss_bloomfield: https://doi.org/10.1109/msp.2013.95 returned 200 — 'Safety-Critical Systems: The Next Generation', IEEE Security & Privacy 11(4) 11-13, 2013, first author Bloomfield (not stored)
- rtss_hassan: https://doi.org/10.1109/tcad.2018.2857379 returned 200 — 'Bounding DRAM Interference in COTS Heterogeneous MPSoCs for Mixed Criticality Systems', IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems 37(11) 2323-2336, 2018, first author Hassan
- rtss_tripathi: https://doi.org/10.1109/tnet.2024.3452006 returned 200 — 'A Whittle Index Approach to Minimizing Functions of Age of Information', IEEE/ACM Transactions on Networking 32(6) 5144-5158, 2024, first author Tripathi

### Accepted-paper statistics (min_* values)

- Method: `pdftotext` of the arXiv PDF; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest caption number before References (Roman numerals for IEEE tables); references = highest [n] label.

- https://arxiv.org/abs/2610.03796 'ProsaBuddy: Assisting Mechanized Real-Time Schedulability Analysis with LLM-based Agents': 10,622 words, 5 figures, 9 tables, 69 references
- https://arxiv.org/abs/2609.01077 'JENGA: Exploiting Counter-Based RowHammer Countermeasures to Break Real-Time Predictability': 9,329 words, 11 figures, 1 tables, 53 references
- https://arxiv.org/abs/2609.01032 'On Synthesis of Metric Interval Temporal Logics': 9,144 words, 2 figures, 10 tables, 45 references
- https://arxiv.org/abs/2607.27626 'Real-Time Hard Peak Age-of-Information Safety with No-Regret Learning': 9,142 words, 4 figures, 3 tables, 36 references

- Sampled 4 RTSS 2026 papers (arXiv copies in IEEEtran, 13-14 pages): 9,142-10,622 words before References (median 9,237). 8,000 is a floor for 11 two-column pages.
- Sample of 4 RTSS 2026 papers: figures 2-11 (median 4.5), tables 1-10 (JENGA has one table; median 6), references 36-69 (median 49). arXiv 2610.03796 (ProsaBuddy, best paper), 2609.01077 (JENGA), 2609.01032 (MITL synthesis), 2607.27626 (peak AoI safety). Theory-heavy papers have few figures, so the figure and table floors are low.
- Proposed: min_body_words 8000, min_figures 2, min_tables 1, min_references 30.

### Open questions

- next_call: RTSS 2027 call for papers not yet posted ('coming soon'); RTSS 2026 rules are stored.
- font: RTSS states only 'IEEE conference template'; Times 10 pt is the IEEEtran conference default.
- camera_ready_use: TCRTS: the two extra camera-ready pages may only be used to address reviewer comments.

## `conext` — ACM International Conference on emerging Networking EXperiments and Technologies (CoNEXT)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-009, field CS / Net — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://conferences.sigcomm.org/co-next/2027/#!/cfp
- cfp_partial_url: https://conferences.sigcomm.org/co-next/2027/partials/cfp.html
- submission_url: https://conferences.sigcomm.org/co-next/2027/partials/submission.html
- acm_ai_policy_url: https://www.acm.org/publications/policies/new-acm-policy-on-authorship
- CoNEXT 2027 call and submission partials read (the site is an Angular app; partials/cfp.html and partials/submission.html hold the text). Compared with the CoNEXT 2026 call: same lengths and template; new 2027 items are the .bbl requirement and the updated AI paragraph (2026-11-26).
- Journal-like series: all accepted papers appear in PACMNET (Proc. ACM Netw.).

### Values and where they come from

- Call: Journal-like series: accepted papers are published in the Proceedings of the ACM on Networking (PACMNET) and presented at CoNEXT. Latest call: CoNEXT 2027, two cycles (December: registration 2026-11-27, submission 2026-12-04, June 2027 PACMNET issue; June: registration 2027-05-28, submission 2027-06-04, December 2027 issue). One-shot major revision option. DOIs 10.1145/*.
- Page limit: 16 — Long papers: at most 16 pages of main content, up to 4 pages of appendices, unlimited references. Short papers: at most 10 pages, up to 2 pages of appendices. Authors may get up to two extra pages to address reviews.
- Camera-ready: 18
- Abstract: None — No abstract word limit stated.
- Review: Double-anonymous; multiple rounds with early reject; accept, reject or one-shot major revision (about two months, same reviewers)
- Checklist: None — No checklist; mandatory ethics statement. Optional ACM reproducibility badges (opt in before the submission deadline).
- AI policy: CoNEXT follows the ACM Policy on Authorship (updated 2026-05-14; CoNEXT text updated 2026-11-26): if AI tools (e.g. coding agents) were used in conducting the research, the paper must clearly describe their use, including artifacts relevant to the conclusions (code, datasets, charts or figures relying on AI tools), e.g. stating in the implementation section that the system was developed with AI coding agents. A separate AI usage disclosure section must be in the body, not the appendix. ACM no longer requires disclosure of AI used to assist with writing. Authors are fully responsible for the content.
- AI disclosure location: Body text (e.g. implementation section, or an AI usage disclosure section after the conclusion and ethics statement)
- Supplementary: Appendices inside the PDF (long 4 pages, short 2 pages); artifact release summary in the appendix; artifact evaluation for ACM badges.
- Dual submission: Under review until a final decision (including during a one-shot revision); papers rejected at any stage may not be resubmitted to any CoNEXT deadline within 12 months of the initial submission; non-peer-reviewed preprints allowed without advertising.
- Template: ACM acmart acmsmall (single column, 10 pt): \documentclass[acmsmall,anonymous,review]{acmart} (https://www.overleaf.com/latex/templates/association-for-computing-machinery-acm-small-standard-format-template/sksvmbxyfhnw)
- Formatting defaults: margins: margins set by acmart, not read; PaperFactory default (as for cacaie and the other unprescribed journals; SOURCES.md); line_spacing: single-spaced template class; not stated as a rule; page_size: acmsmall prints on a 6.75 x 10 in trim (486 x 720 pt observed in the sampled PACMNET PDFs); PaperFactory's Word/PDF export supports only A4 and US Letter, so US Letter is stored; camera-ready preparation is handled by Sheridan
- Captions: acmart acmsmall prints 'Fig. N.' below figures and 'Table N.' above tables (observed in the sampled PACMNET papers 2610.21069, 2510.19322, 2505.09222, 2402.05709).
- Deadlines: cycle CoNEXT 2027; december_registration 2026-11-27; december_submission 2026-12-04; december_notification 2027-03-31; december_camera_ready 2027-04-30; june_registration 2027-05-28; june_submission 2027-06-04; june_notification 2027-09-10; june_camera_ready 2027-10-11

### Reference style

- Bundled renderer: `acm`.

- Style: ACM-Reference-Format (acmart): numbered; renderer: `acm`; list: Numbered, alphabetical by first author.
- Examples: [3] and [14] from 'Probabilistic Optical-Layer Surrogate for Risk-Aware Control-Plane Decision Making' (CoNEXT 2026, PACMNET 4(CoNEXT4)), arXiv 2610.21069; [18] from the Nostr paper (CoNEXT '25), arXiv 2402.05709. [3] and [14] print no DOI (DOIs found on Crossref). The same 2026 paper prints DOIs as 'doi:10....' (newer acmart), which the 'acm' renderer writes as 'https://doi.org/...'; those entries are not stored. From 2027 the .bbl file is submitted so references can be checked for fabricated entries.
- Every stored example renders verbatim with the renderer (checked with `render(example, key, number=n)` against this draft via `PAPERFACTORY_GUIDELINES_DIR`), and `verify_references()` reports all of them `verified`.

Crossref checks (api.crossref.org/works/<doi>, 2026-12-18):

- conext_azodolmolky: https://doi.org/10.1016/j.comnet.2008.11.014 returned 200 — 'A survey on physical layer impairments aware routing and wavelength assignment algorithms in optical networks', Computer Networks 53(7) 926-944, 2009, first author Azodolmolky
- conext_koenker: https://doi.org/10.2307/1913643 returned 200 — 'Regression Quantiles', Econometrica 46(1) 33, 1978, first author Koenker
- conext_guidi: https://doi.org/10.1109/TCSS.2020.3042745 returned 200 — 'A Graph-Based Socioeconomic Analysis of Steemit', IEEE Transactions on Computational Social Systems 8(2) 365-376, 2021, first author Guidi

### Accepted-paper statistics (min_* values)

- Method: `pdftotext` of the arXiv PDF; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest caption number before References (Roman numerals for IEEE tables); references = highest [n] label.

- https://arxiv.org/abs/2610.21069 'Probabilistic Optical-Layer Surrogate for Risk-Aware Control-Plane Decision Making': 7,569 words, 6 figures, 11 tables, 33 references
- https://arxiv.org/abs/2510.19322 'Enabling Reconfiguration-Communication Overlap for Collective Communication in Optical Networks': 8,132 words, 11 figures, 1 tables, 43 references
- https://arxiv.org/abs/2402.05709 'An Empirical Analysis of the Nostr Social Network: Decentralization, Availability, and Replication Overhead': 11,061 words, 10 figures, 1 tables, 51 references
- https://arxiv.org/abs/2505.09222 'QUIC Steps: Evaluating Pacing Strategies in QUIC Implementations': 5,637 words, 7 figures, 2 tables, 48 references

- Sampled 4 CoNEXT/PACMNET papers (arXiv copies in acmsmall): 5,637-11,061 words before References (median 7,851). 5,000 covers the short-paper sample (QUIC Steps); long papers run longer.
- Sample: figures 6-11 (median 8.5), tables 1-11 (median 1.5), references 33-51 (median 45.5). arXiv 2610.21069 (CoNEXT 2026, PACMNET 4(CoNEXT4)), 2510.19322 (SWOT, PACMNET 4(CoNEXT2)), 2402.05709 (Nostr, CoNEXT '25), 2505.09222 (QUIC Steps, PACMNET 3(CoNEXT2), 14 pages).
- Proposed: min_body_words 5000, min_figures 5, min_tables 1, min_references 30.

### Open questions

- acm_policy_text: acm.org returned HTTP 403; the ACM authorship policy is summarized from the CoNEXT call.
- conference_dates: CoNEXT 2027 venue and dates not stated in the call.
- camera_ready_limit: 18 = 16 + up to two extra pages to address reviews (long papers); short papers would be 12.
- sample: 2402.05709 and 2505.09222 are 2025 papers; only two 2026 PACMNET papers were sampled.

## `infocom` — IEEE International Conference on Computer Communications (INFOCOM)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-027, field CS / Net — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://infocom2027.ieee-infocom.org/submission-guidelines
- cfp_url: https://infocom2027.ieee-infocom.org/call-papers
- template_url: https://www.ieee.org/conferences/publishing/templates.html
- Submission guidelines quoted: 'maximum length limit of 10 printed pages. The main text (including figures, tables, appendices, and any material other than references) must be no more than 9 pages'; '\documentclass[10pt, conference, letterpaper]{ IEEEtran}' (IEEEtran.cls 1.8, unmodified); EDAS abstract 'up to 200 words'; 'Use of AI Disclosure' section within the first 9 pages.

### Values and where they come from

- Call: Latest call: IEEE INFOCOM 2027 (Hawaii, 2027-05-24 to 2027-05-27; full paper 2026-07-31, closed; acceptance notification 2026-12-08). Accepted papers require a full-rate registration and in-person presentation by an author.
- Page limit: 10 — Maximum 10 printed pages; the main text (figures, tables, appendices and anything other than references) must be no more than 9 pages, so page 10 holds only references. Non-compliant papers are not reviewed. Must print legibly in black and white; self-contained.
- Camera-ready: None
- Abstract: 200 — A concise abstract of up to 200 words is entered in EDAS as paper metadata; PaperFactory applies the 200-word limit to the paper abstract.
- Review: Double-blind (non-conforming papers rejected without review); automated TPC assignment; early-reject round
- Checklist: None — No checklist. Open-sourcing data and code via anonymous repositories encouraged (not required for review). At most five submissions per author.
- AI policy: IEEE INFOCOM Policy on the Use of Artificial Intelligence: AI use must be responsible, disclosed and consistent with IEEE policy. Use of AI in any part of the research that affects the scientific conclusions (experiment design, data generation, analysis, simulations, software, figures, datasets) must be disclosed in a section titled 'Use of AI Disclosure' within the 9-page main text, naming the AI system, purpose, extent and the validation performed. Routine language editing need not be disclosed. AI cannot be an author; fabricated results or references and undisclosed AI content are prohibited and may lead to rejection or retraction.
- AI disclosure location: Use of AI Disclosure (main text)
- Supplementary: Not allowed: the manuscript must be self-contained; no extra material via links (e.g. proofs on Dropbox) and no references to extended or technical reports.
- Dual submission: Only original papers not published or submitted elsewhere; arXiv preprints and talks allowed (no wide advertising); author list fixed after submission.
- Template: IEEE Transactions template, unmodified IEEEtran.cls 1.8: \documentclass[10pt, conference, letterpaper]{IEEEtran}; or the unmodified Word IEEE Transactions template (US letter) (https://www.ieee.org/conferences/publishing/templates.html)
- Formatting defaults: margins: margins set by IEEEtran, not read; PaperFactory default (as for cacaie and the other unprescribed journals; SOURCES.md); line_spacing: single-spaced template class (default line spacing required); no LaTeX commands or packages may change line spacing, font sizes, margins, column spacing or fonts
- Captions: IEEEtran: 'Fig. N.' below figures, 'TABLE I' above tables (observed in BehaveFL; PRISMA prints 'Fig. N:').
- Deadlines: cycle INFOCOM 2027 (closed); abstract 2026-07-24; paper 2026-07-31; early_reject 2026-10-09; notification 2026-12-08; conference 2027-05-24 to 2027-05-27, Hawaii

### Reference style

- Bundled renderer: `ieeetran`. Set 2026-12-18; the research notes below describe the gap it closes.

- Style: IEEE (IEEEtran): numbered in order of citation; renderer: `ieee`; list: Numbered in order of citation.
- Examples: From 'PRISMA: Multivariate Anomaly Detection and Root-Cause Diagnosis for Open RAN' (INFOCOM 2027), arXiv 2612.20180, which abbreviates three or more authors to 'First et al.'. The 'ieee' renderer reproduces IEEEtran entries with one or two authors and entries printed as 'First et al.'; the sampled RTAS/RTSS papers list every author with a serial comma ('A, B, and C'), which the renderer prints as 'A et al.' (max_authors 2) without the serial comma, so entries with three or more listed authors are not stored as examples. Dropped PRISMA [48] Pearson 1901: Crossref titles it 'LIII. On lines and planes of closest fit ...' in 'The London, Edinburgh, and Dublin Philosophical Magazine and Journal of Science', which does not match the printed 'Philosophical Magazine'.
- Every stored example renders verbatim with the renderer (checked with `render(example, key, number=n)` against this draft via `PAPERFACTORY_GUIDELINES_DIR`), and `verify_references()` reports all of them `verified`.

Crossref checks (api.crossref.org/works/<doi>, 2026-12-18):

- infocom_klaine: https://doi.org/10.1109/comst.2017.2727878 returned 200 — 'A Survey of Machine Learning Techniques Applied to Self-Organizing Cellular Networks', IEEE Communications Surveys & Tutorials 19(4) 2392-2431, 2017, first author Klaine
- infocom_ahmed: https://doi.org/10.1109/tnet.2017.2761758 returned 200 — 'Detecting and Localizing End-to-End Performance Degradation for Cellular Data Services Based on TCP Loss Ratio and Round Trip Time', IEEE/ACM Transactions on Networking 25(6) 3709-3722, 2017, first author Ahmed
- infocom_pearson: https://doi.org/10.1080/14786440109462720 returned 200 — 'LIII. <i>On lines and planes of closest fit to systems of points in space</i>', The London, Edinburgh, and Dublin Philosophical Magazine and Journal of Science 2(11) 559-572, 1901, first author Pearson (not stored)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext` of the arXiv PDF; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest caption number before References (Roman numerals for IEEE tables); references = highest [n] label.

- https://arxiv.org/abs/2612.28163 'BehaveFL: Behavior-Aware Safety Aggregation for Federated LoRA Fine-Tuning at the Edge': 6,376 words, 4 figures, 4 tables, 42 references
- https://arxiv.org/abs/2612.20180 'PRISMA: Multivariate Anomaly Detection and Root-Cause Diagnosis for Open RAN': 6,872 words, 12 figures, 4 tables, 48 references
- https://arxiv.org/abs/2612.13901 'ELIAS: Efficient LLM Inference via Adaptive Speculative Decoding in the Collaborative Edge-Cloud Continuum': 6,656 words, 9 figures, 0 tables, 28 references
- https://arxiv.org/abs/2612.23383 'DT-Ops: Freshness-Guaranteed Operational Digital Twins for Real-Time Open RAN Control': 7,453 words, 6 figures, 5 tables, 51 references

- Sampled 4 INFOCOM 2027 papers (arXiv copies, IEEEtran, 10 pages): 6,376-7,453 words before References (median 6,764). 5,500 is a floor for 9 two-column pages.
- Sample of 4 INFOCOM 2027 papers: figures 4-12 (median 7.5), tables 0-5 (median 4; ELIAS has none), references 28-51 (median 45). arXiv 2612.28163 (BehaveFL), 2612.20180 (PRISMA), 2612.13901 (ELIAS), 2612.23383 (DT-Ops).
- Proposed: min_body_words 5500, min_figures 4, min_tables 1, min_references 25.

### Open questions

- camera_ready: No camera-ready page limit stated in the submission guidelines (final instructions follow acceptance).
- abstract: The 200-word limit is stated for the EDAS metadata abstract, not explicitly for the paper.

## `mobicom` — ACM International Conference on Mobile Computing and Networking (MobiCom)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-036, field CS / Net — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://www.sigmobile.org/mobicom/2027/cfp.html
- home_url: https://www.sigmobile.org/mobicom/2027/
- acm_ai_policy_url: https://www.acm.org/publications/policies/new-acm-policy-on-authorship

### Values and where they come from

- Page limit: 12 — At most twelve single-spaced numbered pages including figures, tables and all other material, followed by unlimited pages of references; appendices after the references do not count (reviewers need not read them). Non-bibliographic content over 12 pages is not reviewed. PDF under 15 MB, no embedded hyperlinks.
- Camera-ready: None
- Abstract: None — No maximum; the abstract registered by the abstract deadline must be meaningful and at least 100 words ('TBD' abstracts are desk-rejected).
- Anonymous review: True — Double-blind; two review rounds with early reject, 500-word rebuttal, conditional accept with anonymous shepherding, one-shot revision; HotCRP
- Checklist: None — No checklist. Mandatory reciprocal reviewing (the most senior author reviews up to three submissions); previously rejected MobiCom papers must summarise how reviews were addressed.
- AI policy: 'MobiCom adheres to the ACM Policy on Authorship, including guidance on the use of artificial intelligence (AI). Authors are expected to comply with all requirements outlined in the ACM Policy on Authorship' (ACM: disclose generative AI use, e.g. in the acknowledgments; AI tools cannot be authors). Reviewers may not upload submissions to language models.
- AI declaration location: Acknowledgments (ACM policy)
- Supplementary: Appendices after the references (not counted, reviewers not required to read); anonymized links to code/supplemental material allowed but may not carry text beyond the 12-page limit.
- Dual submission: No concurrent submission to another conference or journal (ACM policy); arXiv/technical reports allowed; extended workshop papers (e.g. HotMobile, HotNets) allowed with an anonymous self-citation and a statement of differences; rejected papers may not be resubmitted for 11 months.
- Template: ACM acmart (sigconf, 10pt) (https://www.acm.org/publications/proceedings-template)
- Captions: acmart sigconf convention; 'Figure N:'/'Table N:' observed in all 4 sampled papers.
- Deadlines: {"summer_abstract": "2026-08-26", "summer_paper": "2026-09-02", "winter_abstract": null, "winter_paper": null}

### Reference style

- Bundled renderer: `acm`.

- Style: ACM-Reference-Format (acmart): numbered; renderer: acm
- Examples source: [13] from GRADE (MobiCom '26), https://arxiv.org/abs/2609.10756; [42] and [38] from Nexus (MobiCom '26), https://arxiv.org/abs/2509.04625 (arXiv acmart output; ACM DL not fetched). Renderer 'acm' reproduces these examples exactly. acmart v2.x prints DOIs as 'doi:10.xxxx/...' while the renderer writes 'https://doi.org/10.xxxx/...' (older acmart output), so examples with printed DOIs are not stored. IoT-Brain prints Semantic Scholar URLs instead of DOIs, so none of its entries is stored.

Crossref checks:

- https://doi.org/10.1109/tvt.2021.3092355 (api.crossref.org/works/10.1109/tvt.2021.3092355 returned 200 on 2026-12-18; 'MIMO-SAR: A Hierarchical High-Resolution Imaging Algorithm for mmWave FMCW Radar in Autonomous Driving', IEEE Transactions on Vehicular Technology 70(8) 7322-7334, issued 2021)
- https://doi.org/10.1109/mnet.2015.7018201 (api.crossref.org/works/10.1109/mnet.2015.7018201 returned 200 on 2026-12-18; 'Cloud radio access network (C-RAN): a primer', IEEE Network 29(1) 35-41, issued 2015)
- https://doi.org/10.1145/1866739.1866760 (api.crossref.org/works/10.1145/1866739.1866760 returned 200 on 2026-12-18; 'Sora', Communications of the ACM 54(1) 99-107, issued 2011)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest 'Figure N'/'Fig. N'/'Table N' (IEEE: Roman 'TABLE N') caption number before References; references = highest numbered label before any appendix.
- QuinID (MobiCom '25), https://arxiv.org/abs/2504.03412: 9,265 words, 29 figures, 1 tables, 75 references (acmart, 15 pp.)
- Nexus (MobiCom '26), https://arxiv.org/abs/2509.04625: 7,964 words, 8 figures, 5 tables, 46 references (acmart, 14 pp.)
- IoT-Brain (MobiCom '26), https://arxiv.org/abs/2604.08033: 8,923 words, 11 figures, 2 tables, 85 references (acmart, 16 pp.)
- GRADE (MobiCom '26), https://arxiv.org/abs/2609.10756: 7,879 words, 14 figures, 7 tables, 64 references (acmart, 15 pp.)
- Range: words 7,879-9,265 (median 8,444), figures 8-29 (median 12.5), tables 1-7 (median 3.5), references 46-85 (median 69.5).
- Proposed: min_body_words 7000, min_figures 6, min_tables 1, min_references 40.

### Open questions

- winter_deadline: Winter-cycle dates are 'TBD' on the 2027 site.
- camera_ready: camready.html is empty on 2026-12-18; camera-ready page limit not stated.
- acm_policy_text: ACM authorship policy page returned HTTP 403 to automated fetch; its wording not re-read on this date (gist as recorded for kdd).
- font: CFP fixes only font size (>= 10 pt), not the typeface.

## `mobisys` — ACM International Conference on Mobile Systems, Applications, and Services (MobiSys)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-037, field CS / Net — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://www.sigmobile.org/mobisys/2027/call_for_papers/
- home_url: https://www.sigmobile.org/mobisys/2027/
- acm_ai_policy_url: https://www.acm.org/publications/policies/new-acm-policy-on-authorship

### Values and where they come from

- Page limit: 12 — Main content at most twelve single-spaced numbered pages including figures and tables; appendix and references are unlimited and not counted (reviewers need not read the appendix). Any material intended for review beyond 12 pages leads to no review.
- Camera-ready: None
- Abstract: None — No maximum; the registered abstract must be meaningful and at least 100 words.
- Anonymous review: False — Single-blind (author names, affiliations and contact information on the manuscript); early rejection, 500-word rebuttal, conditional accept with anonymous shepherding; one-page public review for accepted papers; HotCRP
- Checklist: None — No checklist. Ethics review (IRB or similar) certification required for human-subject work; optional summary of previous reviews for resubmissions.
- AI policy: 'Any text in submissions that is generated using large-scale language models (LLMs), such as ChatGPT, Claude, or Google Gemini, must be clearly identified by the authors in the submitted paper. This policy does not apply to using LLMs for editing or proofreading the author's own text.' Hidden text that encourages LLMs to review favourably is forbidden; see the ACM Policy on Authorship.
- AI declaration location: In the paper text: LLM-generated text must be clearly identified where it appears (no fixed section)
- Supplementary: Unlimited appendix after the main content (not counted, read at reviewers' discretion); artifact evaluation after acceptance (optional, ACM badges).
- Dual submission: No overlap with work under review elsewhere; overlap with an earlier paper only if it was a published workshop paper and the submission adds significant new contributions; arXiv/technical reports allowed (different system names recommended, no publicity).
- Template: ACM acmart (sigconf, 10pt) (https://www.acm.org/publications/proceedings-template)
- Captions: acmart sigconf convention; 'Figure N:'/'Table N:' observed (two of the four sampled papers have no tables).
- Deadlines: {"abstract": "2026-11-27", "paper": "2026-12-04", "notification": "2027-03-06", "camera_ready": "2027-04-14"}

### Reference style

- Bundled renderer: `acm`.

- Style: ACM-Reference-Format (acmart): numbered; renderer: acm
- Examples source: [5] from 'Needle in a Haystack' (MobiSys '26), https://arxiv.org/abs/2603.29187; [45] from 'Physical Self-Supervised Learning' (MobiSys '26), https://arxiv.org/abs/2607.18361 (title printed in lower case 'Tlio' as in the source). Renderer 'acm' reproduces these examples exactly. acmart v2.x prints DOIs as 'doi:10.xxxx/...' while the renderer writes 'https://doi.org/10.xxxx/...' (older acmart output), so examples with printed DOIs are not stored. Dropped Ahmed and Tahir (printed 2016, Crossref issued 2017, 10.1109/tits.2016.2627536) to avoid a year mismatch in verify-refs.

Crossref checks:

- https://doi.org/10.1109/tits.2024.3373411 (api.crossref.org/works/10.1109/tits.2024.3373411 returned 200 on 2026-12-18; 'UITDE: A UAV-Assisted Intelligent True Data Evaluation Method for Ubiquitous IoT Systems in Intelligent Transportation of Smart City', IEEE Transactions on Intelligent Transportation Systems 25(8) 9597-9607, issued 2024)
- https://doi.org/10.1109/lra.2020.3007421 (api.crossref.org/works/10.1109/lra.2020.3007421 returned 200 on 2026-12-18; 'TLIO: Tight Learned Inertial Odometry', IEEE Robotics and Automation Letters 5(4) 5653-5660, issued 2020)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest 'Figure N'/'Fig. N'/'Table N' (IEEE: Roman 'TABLE N') caption number before References; references = highest numbered label before any appendix.
- Physical Self-Supervised Learning (MobiSys '26), https://arxiv.org/abs/2607.18361: 8,258 words, 20 figures, 5 tables, 90 references (acmart, 15 pp.)
- Fine-grained Soundscape Control (MobiSys '26), https://arxiv.org/abs/2603.00395: 8,967 words, 10 figures, 4 tables, 66 references (acmart, 21 pp. incl. appendix)
- OrbitTransit (MobiSys '26), https://arxiv.org/abs/2604.04368: 8,140 words, 21 figures, 0 tables, 75 references (17 pp.)
- Needle in a Haystack (MobiSys '26), https://arxiv.org/abs/2603.29187: 8,388 words, 25 figures, 0 tables, 68 references (acmart, 14 pp.)
- Range: words 8,140-8,967 (median 8,323), figures 10-25 (median 20.5), tables 0-5 (median 2), references 66-90 (median 71.5).
- Proposed: min_body_words 7500, min_figures 8, min_tables 0, min_references 50.

### Open questions

- camera_ready: Camera-ready page limit not stated in the CFP.
- sample: OrbitTransit arXiv copy (https://arxiv.org/abs/2604.04368) prints references without '(Year)' after the volume, i.e. not the final acmart output.
- font: Only font size (>= 10 pt) is fixed.

## `sigcomm` — ACM Conference on Applications, Technologies, Architectures, and Protocols for Computer Communication (SIGCOMM)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-052, field CS / Net — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://conferences.sigcomm.org/sigcomm/2027/cfp/
- submission_url: https://conferences.sigcomm.org/sigcomm/2027/submission/
- acm_ai_policy_url: https://www.acm.org/publications/policies/new-acm-policy-on-authorship

### Values and where they come from

- Page limit: 12 — Paper body (all content before references and appendices) at most twelve single-spaced two-column pages including figures and tables, followed by unlimited references and optional appendices (not required reading; claims may not depend on appendix experiments). Pre-reference content over 12 pages is not reviewed. Pages must be numbered; PDF under 15 MB.
- Camera-ready: None
- Abstract: 200 — 'You must provide an abstract, and it should be of no more than 200 words.'
- Anonymous review: True — Double-blind; collaborative reviewing with a single consensus review; no author response; all acceptances conditional on shepherd approval (minor/major revision); reciprocal reviewer required; HotCRP
- Checklist: None — No checklist. Ethical issues must be described on the submission form; compliance with the ACM authorship/generative-AI policy is stated on the submission form; ORCID required at submission.
- AI policy: 'Authors should consult the ACM Policy on Authorship when it comes to the use of generative AI. Authors will be required to state their compliance with this policy on the submission form.'
- AI declaration location: Submission form statement of compliance with the ACM Policy on Authorship (disclosure per ACM, e.g. acknowledgments)
- Supplementary: Optional appendices after the references (may include anonymized videos, datasets, code); shepherds review appendices and must approve their necessity.
- Dual submission: No previously published work or simultaneous submission; technical reports/arXiv allowed; extended workshop papers need an anonymized self-citation and an explanation of differences.
- Template: ACM acmart (official SIGCOMM 2027 template; '\documentclass[sigplan,review]' recommended) (https://conferences.sigcomm.org/sigcomm/2027/submission/)
- Captions: 'Figure N:'/'Table N:' in three sampled SIGCOMM '26 papers; Presto prints 'Figure N.'/'Table N.' (sigplan-style). Labels in graphs must stay legible.
- Deadlines: {"paper": "2027-02-02", "minor_revision_publication": "2027-07-18"}

### Reference style

- Bundled renderer: `acm`.

- Style: ACM-Reference-Format (acmart): numbered; renderer: acm
- Examples source: [35] from MonkeyTree (SIGCOMM '26), https://arxiv.org/abs/2602.08296 (older acmart output with https://doi.org/ DOIs); [17] from EPIC, https://arxiv.org/abs/2605.18683; [34] from DynamiQ, https://arxiv.org/abs/2602.08923. Renderer 'acm' reproduces all three. Dropped ACCL (IEEE Micro 41, 5 (Sept. 2021)) because the renderer omits the month in '(Sept. 2021)'; Presto prints 'doi:10.xxxx' DOIs, which the renderer writes as https://doi.org/.

Crossref checks:

- https://doi.org/10.1016/j.comcom.2014.07.009 (api.crossref.org/works/10.1016/j.comcom.2014.07.009 returned 200 on 2026-12-18; 'Virtual machine placement with two-path traffic routing for reduced congestion in data center networks', Computer Communications 53(None) 1-12, issued 2014)
- https://doi.org/10.1109/tnet.2023.3244794 (api.crossref.org/works/10.1109/tnet.2023.3244794 returned 200 on 2026-12-18; 'GRID: Gradient Routing With In-Network Aggregation for Distributed Training', IEEE/ACM Transactions on Networking 31(5) 2267-2280, issued 2023)
- https://doi.org/10.1109/tnet.2018.2822734 (api.crossref.org/works/10.1109/tnet.2018.2822734 returned 200 on 2026-12-18; 'ICE Buckets: Improved Counter Estimation for Network Measurement', IEEE/ACM Transactions on Networking 26(3) 1165-1178, issued 2018)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest 'Figure N'/'Fig. N'/'Table N' (IEEE: Roman 'TABLE N') caption number before References; references = highest numbered label before any appendix.
- EPIC (SIGCOMM '26), https://arxiv.org/abs/2605.18683: 10,063 words, 17 figures, 6 tables, 92 references (acmart, 12 pp. body, 28 pp. total)
- DynamiQ (SIGCOMM '26), https://arxiv.org/abs/2602.08923: 9,394 words, 18 figures, 7 tables, 94 references (acmart, 17 pp.)
- MonkeyTree (SIGCOMM '26), https://arxiv.org/abs/2602.08296: 10,452 words, 17 figures, 3 tables, 75 references (acmart, 16 pp.)
- Presto (SIGCOMM '26), https://arxiv.org/abs/2504.19058: 10,082 words, 14 figures, 3 tables, 107 references (19 pp.)
- Range: words 9,394-10,452 (median 10,072), figures 14-18 (median 17), tables 3-7 (median 4.5), references 75-107 (median 93).
- Proposed: min_body_words 8500, min_figures 10, min_tables 2, min_references 60.

### Open questions

- template_class: Instructions name '\documentclass[sigplan,review]' (sigplan is normally a SIGPLAN format); the downloadable template was not opened.
- pacmnet_format: Camera-ready format and length in PACMNET not stated; samples are SIGCOMM '26 conference-proceedings copies.
- abstract_registration: No separate abstract-registration date found on the 2027 pages.
- journal_option: Journal-only option for major-revision papers: journal not yet named (details promised in January 2027).

## `icde` — IEEE International Conference on Data Engineering (ICDE)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-021, field CS / DB — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://icde2027.github.io/cf-research-papers.html
- submission_guidelines_url: https://icde2027.github.io/submission-guidelines.html
- ieee_ai_guidelines_url: https://icbc2025.ieee-icbc.org/ai-content-generation-guidelines

### Values and where they come from

- Page limit: 12 — Research and EAB papers at most 12 pages excluding references and the AI-generated content acknowledgment; no appendix; negative spaces or content in the margins are format violations. Same 12-page limit at camera-ready.
- Camera-ready: 12
- Abstract: None — No abstract word limit stated.
- Anonymous review: False — Single-blind; at least 3 reviewers, meta-review, accept/reject only, rebuttal period; Microsoft CMT
- Checklist: None — No checklist. ORCID for all authors and complete CMT conflict profiles required (missing profile = desk reject); supplemental material (code/data) expected, mandatory for EAB papers.
- AI policy: IEEE guidelines: 'the use of content generated by artificial intelligence (AI) in a submission (including but not limited to, text, figures, images, and code) shall be disclosed in the acknowledgments section', identifying the AI system and the sections that use AI-generated content with the level of use; editing and grammar enhancement are generally outside the policy; AI tools may not be authors. Camera-ready: 'the AI-generated content disclosure acknowledgments are mandatory'.
- AI declaration location: Acknowledgments (mandatory; excluded from the 12-page limit)
- Supplementary: Supplemental material (code, data, artifacts) via a URL to an openly accessible service (e.g. public GitHub); considered in evaluation; mandatory for EAB papers. No appendix in the paper.
- Dual submission: No concurrent review elsewhere; must differ substantially from prior publications longer than 4 double-column pages (overlap must be cited); rejected papers wait one year before resubmission to ICDE.
- Template: IEEE conference template (IEEEtran, LaTeX or Word) (https://www.ieee.org/conferences_events/conferences/publishing/templates.html)
- Captions: IEEE template: figure captions below, table captions above, tables numbered with Roman numerals (TABLE I). Three of four ICDE 2026 samples print 'Fig. N:'/'TABLE I:'; Nezha prints the IEEEtran default 'Fig. N.'/'TABLE I'.
- Deadlines: {"round1_paper": "2026-06-11", "round1_camera_ready": "2026-10-10", "round2_paper": "2026-11-11", "round2_notification": "2027-02-10", "round2_camera_ready": "2027-03-10"}

### Reference style

- Bundled renderer: `ieeetran`. Set 2026-12-18; the research notes below describe the gap it closes. Dropped O'Neil et al. (10.1007/s002360050048): the journal name as printed ('Acta informatica', lower case) does not survive the other renderers, so it fails the cross-style round-trip test.

- Style: IEEE (IEEEtran) numbered; renderer: None
- Renderer gap: No exact match. Closest is 'ieee': it abbreviates to 'et al.' after two authors and joins the last author without a serial comma. ICDE papers (IEEEtran) list all authors with a serial comma: '[n] F. Surname, G. Surname, and H. Surname, “Title,” Journal Name, vol. V, no. N, pp. a–b, Year.' (en dash in pages; journal names as printed, often unabbreviated). With the 'ieee' renderer, a guideline 'formatting_rules' text 'up to 10 authors' and en-dash examples, only the missing serial comma before 'and' remains (tested 2026-12-18). Some papers add 'Mon. Year. [Online]. Available: https://doi.org/...', which the parser does not read.
- Examples source: All three from Nezha (ICDE 2026), https://arxiv.org/abs/2603.09122 (titles and journal capitalisation as printed). Not reproduced by any renderer (see renderer_gap). Another sample (https://arxiv.org/abs/2603.20622) uses a natbib-like 'Proc. VLDB Endow., 14(9):1613–1625, 2021.' form, so reference formatting varies across ICDE papers.

Crossref checks:

- https://doi.org/10.1145/1365815.1365816 (api.crossref.org/works/10.1145/1365815.1365816 returned 200 on 2026-12-18; 'Bigtable', ACM Transactions on Computer Systems 26(2) 1-26, issued 2008)
- https://doi.org/10.1109/tnet.2012.2188815 (api.crossref.org/works/10.1109/tnet.2012.2188815 returned 200 on 2026-12-18; 'The Little Engine(s) That Could: Scaling Online Social Networks', IEEE/ACM Transactions on Networking 20(4) 1162-1175, issued 2012)
- https://doi.org/10.1007/s002360050048 (api.crossref.org/works/10.1007/s002360050048 returned 200 on 2026-12-18; 'The log-structured merge-tree (LSM-tree)', Acta Informatica 33(4) 351-385, issued 1996)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest 'Figure N'/'Fig. N'/'Table N' (IEEE: Roman 'TABLE N') caption number before References; references = highest numbered label before any appendix.
- Incremental GNN Embedding Computation on Streaming Graphs (ICDE 2026), https://arxiv.org/abs/2603.20622: 9,709 words, 12 figures, 7 tables, 59 references (IEEE, 14 pp.)
- Low-Latency Stateful Stream Processing (ICDE 2026), https://arxiv.org/abs/2603.19890: 9,529 words, 11 figures, 2 tables, 56 references (IEEE, 14 pp.)
- Nezha (ICDE 2026), https://arxiv.org/abs/2603.09122: 9,003 words, 11 figures, 2 tables, 55 references (IEEE, 14 pp.)
- HaS (ICDE 2026), https://arxiv.org/abs/2604.20452: 8,250 words, 14 figures, 9 tables, 38 references (IEEE, 14 pp.)
- Range: words 8,250-9,709 (median 9,266), figures 11-14 (median 11.5), tables 2-9 (median 4.5), references 38-59 (median 55.5).
- Proposed: min_body_words 7500, min_figures 8, min_tables 2, min_references 35.

### Open questions

- formatting_page: https://icde2027.github.io/formatting-guidelines.html has no content on 2026-12-18.
- page_size: Letter vs A4 not specified.
- reference_style: Reference style not prescribed beyond the IEEE template; sampled papers differ.

## `sigmod` — ACM SIGMOD International Conference on Management of Data (SIGMOD)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-057, field CS / DB — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://2027.sigmod.org/calls_papers_sigmod_research.shtml
- important_dates_url: https://2027.sigmod.org/calls_papers_important_dates.shtml
- acm_ai_policy_url: https://www.acm.org/publications/policies/new-acm-policy-on-authorship

### Values and where they come from

- Page limit: 12 — At most 12 pages excluding references (unlimited references) in the 2-column ACM format; template font size, margins, inter-column spacing and line spacing must not be changed. Optional short appendix as a separate PDF (review only, not in camera-ready).
- Camera-ready: 13
- Abstract: None — No abstract word limit stated; abstracts are submitted one week before the paper.
- Anonymous review: True — Double-anonymous (AEs see authors); at least 3 reviews, author feedback with revision plan, accept/reject/revision with about one month for the revision; Microsoft CMT
- Checklist: None — No checklist. ORCIDs and verified CMT accounts with declared conflicts required at abstract submission; anonymous artifact link expected (not mandatory) or an explanation.
- AI policy: 'We follow the ACM policy on authorship requirements. All submissions must comply with the ACM policy on the use of Artificial Intelligence.' (ACM: disclose generative AI use, e.g. in the acknowledgments; AI tools cannot be authors.)
- AI declaration location: Acknowledgments (ACM policy)
- Supplementary: Short appendix as a separate PDF (review only); anonymous artifact repository link in the submission form.
- Dual submission: No concurrent review at any venue; must differ from prior publications of five pages or more (overlap must be cited); rejected papers wait one year before resubmission.
- Template: ACM acmart sigconf (sample-sigconf.tex, version 2e) for submission; PACMMOD (acmsmall) for the final version (https://www.acm.org/publications/proceedings-template)
- Captions: sigconf submissions print 'Figure N:'/'Table N:'; PACMMOD (acmsmall) published versions print 'Fig. N.'/'Table N.' (DFLOP, Acyclic Graph Pattern Counting).
- Deadlines: {"round1_paper": "2026-01-17", "round2_paper": "2026-04-17", "round3_paper": "2026-07-17", "round4_abstract": "2026-10-10", "round4_paper": "2026-10-17", "round4_final_notification": "2027-03-12"}

### Reference style

- Bundled renderer: `acm`. Dropped Fu et al. 2019 (10.14778/3303753.3303754): the APA rendering of 'Proc. VLDB Endow.' is read back as a book, so it fails the cross-style round-trip test.

- Style: ACM-Reference-Format (acmart): numbered; renderer: acm
- Examples source: [9] from GEM (SIGMOD 2026), https://arxiv.org/abs/2603.20336; [22] and [3] from 'Acyclic Graph Pattern Counting under Local Differential Privacy' (PACMMOD 4(3), Art. 129), https://arxiv.org/abs/2603.19671. Renderer 'acm' reproduces these examples exactly. acmart v2.x prints DOIs as 'doi:10.xxxx/...' while the renderer writes 'https://doi.org/10.xxxx/...' (older acmart output), so examples with printed DOIs are not stored. Dropped EI-LSH and Pitoura et al. (VLDB J.) because the printed years (2021, 2022) differ from the Crossref issued years (2020, 2021).

Crossref checks:

- https://doi.org/10.14778/3303753.3303754 (api.crossref.org/works/10.14778/3303753.3303754 returned 200 on 2026-12-18; 'Fast approximate nearest neighbor search with the navigating spreading-out graph', Proceedings of the VLDB Endowment 12(5) 461-474, issued 2019)
- https://doi.org/10.1137/s0097539703427203 (api.crossref.org/works/10.1137/s0097539703427203 returned 200 on 2026-12-18; 'The Parameterized Complexity of Counting Problems', SIAM Journal on Computing 33(4) 892-922, issued 2004)
- https://doi.org/10.1145/210332.210337 (api.crossref.org/works/10.1145/210332.210337 returned 200 on 2026-12-18; 'Color-coding', Journal of the ACM 42(4) 844-856, issued 1995)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest 'Figure N'/'Fig. N'/'Table N' (IEEE: Roman 'TABLE N') caption number before References; references = highest numbered label before any appendix.
- DFLOP (SIGMOD 2026, PACMMOD 4(3) Art. 160), https://arxiv.org/abs/2603.25120: 9,846 words, 16 figures, 4 tables, 73 references (acmsmall PACMMOD, 28 pp.)
- GEM (SIGMOD 2026), https://arxiv.org/abs/2603.20336: 10,246 words, 16 figures, 3 tables, 66 references (acmart, 15 pp.)
- Fair Data Pre-Processing with Imperfect Attribute Space (SIGMOD 2026), https://arxiv.org/abs/2603.26456: 10,238 words, 12 figures, 2 tables, 56 references (acmart, 15 pp.)
- Acyclic Graph Pattern Counting under LDP (SIGMOD 2026, PACMMOD 4(3) Art. 129), https://arxiv.org/abs/2603.19671: 10,648 words, 6 figures, 5 tables, 55 references (acmsmall PACMMOD, 40 pp.)
- Range: words 9,846-10,648 (median 10,242), figures 6-16 (median 14), tables 2-5 (median 3.5), references 55-73 (median 61).
- Proposed: min_body_words 8500, min_figures 6, min_tables 2, min_references 45.

### Open questions

- next_call: All SIGMOD 2027 rounds have closed by 2026-12-18; the SIGMOD 2028 call was not found.
- acm_policy_text: ACM AI policy page returned HTTP 403 to automated fetch; wording not re-read.
- pacmmod_format: PACMMOD camera-ready is acmsmall; the 13-page limit is stated in 2-column ACM format before conversion.

## `pods` — ACM SIGMOD-SIGACT-SIGART Symposium on Principles of Database Systems (PODS)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-045, field CS / DB — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://2027.sigmod.org/calls_papers_pods_research.shtml
- pods_home_url: https://sigmod.org/pods-home/

### Values and where they come from

- Page limit: 15 — Up to 15 pages in acmsmall, not including references (unlimited); an appendix of unlimited length may follow and is read at the PC's discretion. Longer papers or other formats risk rejection without review.
- Camera-ready: None
- Abstract: None — No abstract word limit stated.
- Anonymous review: True — Double-blind (double-anonymous); rebuttal phase, initial notification, revision, final notification; EasyChair
- Checklist: None — No checklist. Conflicts of interest listed at submission; no acknowledgements, grant numbers or links to public repositories in the submission.
- AI policy: None (No generative-AI statement on the PODS 2027 call; as an ACM PACMMOD publication the ACM Policy on Authorship presumably applies (not stated on the call).)
- AI declaration location: None
- Supplementary: Clearly marked appendix of unlimited length inside the submission PDF (read at the PC's discretion).
- Dual submission: No concurrent review at any venue; wait for the PODS decision before resubmitting elsewhere; drafts on the web and talks allowed.
- Template: ACM acmart (acmsmall, review, anonymous) (https://www.acm.org/publications/proceedings-template)
- Captions: acmsmall (PACMMOD) prints 'Fig. N.'/'Table N.' (2 PACMMOD samples); figure captions below, table captions above.
- Deadlines: {"cycle1_abstract": "2026-05-23", "cycle1_paper": "2026-05-30", "cycle2_abstract": "2026-12-03", "cycle2_paper": "2026-12-10", "cycle2_final_notification": "2027-03-01"}

### Reference style

- Bundled renderer: `acm`.

- Style: ACM-Reference-Format (acmart): numbered; renderer: acm
- Examples source: Both from 'Near-Optimality for Single-Source Personalized PageRank' (PODS 2026, PACMMOD 4(2) Art. 110), https://arxiv.org/abs/2507.14462. Renderer 'acm' reproduces these examples exactly. acmart v2.x prints DOIs as 'doi:10.xxxx/...' while the renderer writes 'https://doi.org/10.xxxx/...' (older acmart output), so examples with printed DOIs are not stored. Dropped Liao et al. (The VLDB Journal 33, 3; printed 2024, Crossref issued 2023).

Crossref checks:

- https://doi.org/10.1137/19m1266976 (api.crossref.org/works/10.1137/19m1266976 returned 200 on 2026-12-18; 'Sublinear Algorithms for Local Graph-Centrality Estimation', SIAM Journal on Computing 52(4) 968-1008, issued 2023)
- https://doi.org/10.1137/050643799 (api.crossref.org/works/10.1137/050643799 returned 200 on 2026-12-18; 'Monte Carlo Methods in PageRank Computation: When One Iteration is Sufficient', SIAM Journal on Numerical Analysis 45(2) 890-904, issued 2007)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest 'Figure N'/'Fig. N'/'Table N' (IEEE: Roman 'TABLE N') caption number before References; references = highest numbered label before any appendix.
- Near-Optimality for Single-Source Personalized PageRank (PODS 2026, PACMMOD 4(2) Art. 110), https://arxiv.org/abs/2507.14462: 9,043 words, 3 figures, 1 tables, 52 references (acmsmall, 55 pp.)
- On Sketching Trimmed Statistics (PODS 2026, PACMMOD 4(2) Art. 111), https://arxiv.org/abs/2506.07342: 9,937 words, 1 figures, 1 tables, 48 references (acmsmall, 27 pp.)
- Bounding the Fragmentation of B-trees Subject to Batched Insertions (PODS 2026), https://arxiv.org/abs/2603.12211: 12,699 words, 5 figures, 1 tables, 26 references (arXiv full version, 30 pp.)
- Towards Parameterized Hardness on Maintaining Conjunctive Queries (PODS 2026), https://arxiv.org/abs/2603.14754: 15,158 words, 3 figures, 0 tables, 38 references (arXiv version, 28 pp.)
- Range: words 9,043-15,158 (median 11,318), figures 1-5 (median 3), tables 0-1 (median 1), references 26-52 (median 43).
- Proposed: min_body_words 6000, min_figures 1, min_tables 0, min_references 25.

### Open questions

- ai_policy: No generative-AI rule found on the PODS 2027 call.
- camera_ready: Camera-ready length not stated; PACMMOD PODS articles run 27-55 pages in the samples.
- sample: Two of the four sampled arXiv copies are full versions, not the PACMMOD layout.

## `vldb` — International Conference on Very Large Data Bases (VLDB) / Proceedings of the VLDB Endowment (PVLDB)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-070, field CS / DB — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://www.vldb.org/pvldb/volumes/20/submission
- formatting_url: https://www.vldb.org/pvldb/volumes/20/formatting
- policies_url: https://vldb.org/pvldb/general-information/publication-policies
- template_url: https://github.com/vldbproceedings/VLDB-Template

### Values and where they come from

- Page limit: 12 — Regular and Experiment, Analysis & Benchmark papers up to 12 pages excluding references; Scalable Data Science 8 pages; Vision 6 pages. All content including appendices and acknowledgements must fit; only the reference section may extend beyond the limit. Papers are formatted in the camera-ready format at submission.
- Camera-ready: 12
- Abstract: None — No abstract word limit stated; abstract submission mandatory by the 25th of the previous month.
- Anonymous review: False — Single-blind; monthly cycles with accept/reject/revision (one revision); Microsoft CMT
- Checklist: None — No checklist. Supplemental material (code, data) in a public archival repository is required or must be excused; EA&B papers must include a full reproducibility package at submission. Self-declaration of related concurrent submissions; a qualified author must be nominated as reviewer.
- AI policy: PVLDB Code of Ethics 3.2.3: 'The use of these tools [automated systems that generate sections or complete scholarly Works] to produce any Work must be documented as described in this PVLDB Code of Ethics. Using these tools without disclosure is a form of content falsification.' Automated tools cannot be listed as authors.
- AI declaration location: Documented in the paper (PVLDB Code of Ethics; no section named)
- Supplementary: Mandatory supplemental material link (public archival repository, e.g. GitHub) unless excused; reproducibility evaluation encouraged (mandatory for EA&B).
- Dual submission: No concurrent review elsewhere; must differ from prior publications over 4 double-column VLDB-style pages (overlap cited); rejected research papers wait 12 months; related concurrent submissions must be cited as 'under submission'.
- Template: PVLDB LaTeX template (acmart v2.19 sigconf nonacm + pvldb.sty) (https://github.com/vldbproceedings/VLDB-Template)
- Captions: 'Figure N:'/'Table N:' in the PVLDB Vol. 19 samples (acmart sigconf).
- Deadlines: {"monthly_paper": "1st of each month, 2026-04-01 to 2027-03-01", "monthly_abstract": "25th of the previous month", "last_revision_for_vldb2027": "2027-06-01"}

### Reference style

- Bundled renderer: `acm`.

- Style: ACM-Reference-Format (acmart): numbered; renderer: acm
- Examples source: [24] and [30] from BBC (PVLDB 19(11)), https://www.vldb.org/pvldb/vol19/p3468-yin.pdf; [34] from Aker (PVLDB 19(10)), https://www.vldb.org/pvldb/vol19/p2727-oh.pdf. Renderer 'acm' reproduces all three. Quantization Meets Projection prints 'https://doi.org/...' DOIs (older acmart), consistent with the renderer.

Crossref checks:

- https://doi.org/10.1109/tpami.2012.193 (api.crossref.org/works/10.1109/tpami.2012.193 returned 200 on 2026-12-18; 'Iterative Quantization: A Procrustean Approach to Learning Binary Codes for Large-Scale Image Retrieval', IEEE Transactions on Pattern Analysis and Machine Intelligence 35(12) 2916-2929, issued 2013)
- https://doi.org/10.14778/2850469.2850470 (api.crossref.org/works/10.14778/2850469.2850470 returned 200 on 2026-12-18; 'Query-aware locality-sensitive hashing for approximate nearest neighbor search', Proceedings of the VLDB Endowment 9(1) 1-12, issued 2015)
- https://doi.org/10.1145/3768628 (api.crossref.org/works/10.1145/3768628 returned 200 on 2026-12-18; 'RAGCache: Efficient Knowledge Caching for Retrieval-Augmented Generation', ACM Transactions on Computer Systems 44(1) 1-27, issued 2025)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest 'Figure N'/'Fig. N'/'Table N' (IEEE: Roman 'TABLE N') caption number before References; references = highest numbered label before any appendix.
- Quantization Meets Projection (PVLDB 19(6)), https://www.vldb.org/pvldb/vol19/p1240-yang.pdf: 6,231 words, 8 figures, 1 tables, 77 references (PVLDB, 10 pp. in text extraction)
- Swan (PVLDB 19(9)), https://www.vldb.org/pvldb/vol19/p1977-guo.pdf: 10,712 words, 14 figures, 1 tables, 56 references (PVLDB, 14 pp.)
- Aker (PVLDB 19(10)), https://www.vldb.org/pvldb/vol19/p2727-oh.pdf: 10,034 words, 15 figures, 3 tables, 65 references (PVLDB, 14 pp.)
- BBC (PVLDB 19(11)), https://www.vldb.org/pvldb/vol19/p3468-yin.pdf: 9,458 words, 9 figures, 2 tables, 93 references (PVLDB, 15 pp.)
- Range: words 6,231-10,712 (median 9,746), figures 8-15 (median 11.5), tables 1-3 (median 1.5), references 56-93 (median 71).
- Proposed: min_body_words 6000, min_figures 7, min_tables 1, min_references 50.

### Open questions

- page_size_font: Page size and font size are not stated outside the template.
- ai_location: The Code of Ethics requires documentation but names no section.
- sample: Quantization Meets Projection text extraction gave 10 page breaks and 6,231 words (lowest of the sample).

## `icdm` — IEEE International Conference on Data Mining (ICDM)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-022, field CS / DM — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://icdm2026.neu.edu.cn/_s271/calls/list.psp
- mirror_url: https://www3.cs.stonybrook.edu/~icdm2026/calls/list.htm
- ieee_ai_policy_url: https://conferences.ieeeauthorcenter.ieee.org/author-ethics/guidelines-and-policies/submission-policies/

### Values and where they come from

- Page limit: 10 — Maximum 10 pages in the IEEE 2-column format, including the references and any appendices; longer submissions are rejected without review. No long/short distinction at submission; after acceptance papers are designated Regular or Short, 'with limits of ten pages'.
- Camera-ready: 10
- Abstract: No abstract word limit stated in the call (IEEE template guidance not checked).
- Review: Triple-blind (author names hidden from referees; referee names hidden among referees and area chairs); CyberChair
- Checklist: ICDM Reproducibility Checklist (https://www.cs.mcgill.ca/~jpineau/ReproducibilityChecklist-v2.0.pdf)
- AI policy: No ICDM-specific statement found. IEEE policy: 'The use of content generated by artificial intelligence (AI) in an article (including but not limited to text, figures, images, and code) shall be disclosed in the acknowledgments section', naming the AI system and the sections, with a brief explanation of the level of use; editing and grammar enhancement need not be disclosed but disclosure is recommended.
- Supplementary: Anonymized code and data strongly encouraged (e.g., Anonymous GitHub/OSF); appendices count toward the 10 pages.
- Dual submission: Original papers not published elsewhere and not under consideration at another journal, conference or workshop. Authors should not upload or publicize submissions on preprint servers during review; preprints posted before submission may remain online but must not be cited in a way that compromises anonymity.
- Template: IEEE conference template (2-column; LaTeX IEEEtran or Word) (https://www.ieee.org/conferences/publishing/templates.html)
- Captions: IEEE conference template convention: 'Fig. N.' below figures; 'TABLE I' (Roman numeral) with the title in small capitals above tables. Observed in 3 of 4 sampled ICDM 2026 papers; one used 'Fig. N:' and 'TABLE I:'. PaperFactory numbers tables with Arabic numerals.

### Reference style

- Bundled renderer: `ieeetran`. Set 2026-12-18; the research notes below describe the gap it closes.

- Style: IEEE numbered (IEEEtran): [n] initials surname, “Title,” Journal, vol. V, no. N, pp. a–b, YEAR.; renderer: `ieee`
- Examples source: [40] from 'SHAPE' (ICDM 2026), arXiv 2612.13760 (https://arxiv.org/pdf/2612.13760v1); [2] from 'Structural Conditional Independence Test via Neural Quantile Regression' (ICDM 2026), arXiv 2611.07165 (https://arxiv.org/pdf/2611.07165v2). Only entries with one or two authors or a printed 'et al.' are reproduced by renderer `ieee` (see renderer_gap). Dropped Bergmann et al. 2022 (IJCV, 10.1007/s11263-022-01578-9, Crossref 200: five authors with a serial comma, which renderer `ieee` prints as 'P. Bergmann et al.'), Bradley & Terry 1952 (Crossref title adds 'I.' and records page 324 only) and An et al. 2025 (nine authors listed).
- Renderer gap: Renderer `ieee` (ISSCC variant) prints 'First et al.' for three or more authors and joins two names with ' and '. ICDM 2026 papers (IEEEtran) mostly list every author with a serial comma ('P. Bergmann, K. Batzner, M. Fauser, D. Sattlegger, and C. Steger, “Title,” Journal, vol. V, no. N, pp. a–b, YEAR.'), sometimes up to 12 names, and use 'First et al.' only in some bib-dependent entries. A full-author IEEE variant (serial comma, 'et al.' only beyond six authors per the IEEE Reference Guide) would match better.

Crossref checks:

- icdm_bergmann (dropped example): https://doi.org/10.1007/s11263-022-01578-9 (api.crossref.org/works/10.1007/s11263-022-01578-9 returned 200 on 2026-12-18)
- icdm_matheson: https://doi.org/10.1287/mnsc.22.10.1087 (api.crossref.org/works/10.1287/mnsc.22.10.1087 returned 200 on 2026-12-18)
- icdm_barretina: https://doi.org/10.1038/nature11003 (api.crossref.org/works/10.1038/nature11003 returned 200 on 2026-12-18)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest 'Figure N'/'Table N' (IEEE: 'Fig. N'/'TABLE <roman>') caption number before References; references = highest numbered label in the list.
- Sample: 4 ICDM 2026 research-track papers (arXiv copies, 10-11 pages, IEEE format), found by an arXiv search for 'ICDM 2026'.
- Sampled 4 ICDM 2026 research-track papers (arXiv copies in IEEE format): 5,459-6,702 words before References (median 5,647). The 10-page limit includes references, so 5,000 is a realistic floor.
- Sample of 4 ICDM 2026 papers: figures 5-6 (median 5.5), tables 4-7 (median 5.5; one paper's extraction found TABLE I-IV while its text cites Table VI), references 30-44 (median 41). arXiv 2611.07165 (https://arxiv.org/pdf/2611.07165v2), 2611.13820 (https://arxiv.org/pdf/2611.13820v1), 2612.13760 (https://arxiv.org/pdf/2612.13760v1), 2612.27149 (https://arxiv.org/pdf/2612.27149v1).
- Proposed: min_body_words 5000, min_figures 4, min_tables 3, min_references 30.

### Open questions

- icdm_2027: No official ICDM 2027 call on 2026-12-18 (an aggregator lists Brisbane, 15-18 November 2027, unverified); values are from ICDM 2026.
- handbook: ICDM 2026 author handbook PDF (linked from the call) not read.
- formatting: Font, size and paper size are IEEE template defaults, not stated in the call.
- author_count: Sampled papers are inconsistent on et al. (bib-dependent); renderer `ieee` collapses three or more authors to et al. (renderer_gap).

## `cikm` — ACM International Conference on Information and Knowledge Management (CIKM)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-008, field CS / DM — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://cikm2026.diag.uniroma1.it/full-research-papers/
- policies_url: https://cikm2026.diag.uniroma1.it/?p=3812

### Values and where they come from

- Page limit: 10 — Full research papers: at most 10 pages including all figures, tables and appendices, plus up to 2 additional pages exclusively for references. Overlength papers are rejected without review. The GenAI Usage Disclosure section is not counted.
- Camera-ready: None
- Abstract: No abstract word limit stated.
- Review: Double-blind; EasyChair; at least one author per submission must be nominated as reviewer (else desk rejection)
- Checklist: None
- AI policy: All submissions must comply with the ACM Policy on the use of AI and must include a 'GenAI Usage Disclosure' section at the end of the main content and appendix, right before the references, giving 'full disclosure of all use of GenAI tools in all stages of the research (including the code and data) and the writing'; not counted toward the page limit.
- Supplementary: Appendices count toward the 10 pages; no separate supplementary upload mentioned.
- Dual submission: Original work not previously published or concurrently submitted to another conference or journal (including another CIKM 2026 track). Non-anonymized preprints allowed but must be disclosed on the EasyChair form, and their title and abstract must be sufficiently distinct from the submission (else desk rejection).
- Template: ACM Master Article Submission Templates (acmart sigconf, 2-column) (https://www.acm.org/publications/proceedings-template)
- Captions: acmart sigconf convention (table captions above, figure captions below); 'Figure N:'/'Table N:' observed in all 4 sampled CIKM '26 papers.

### Reference style

- Bundled renderer: `acm`.

- Style: ACM-Reference-Format (acmart): numbered; renderer: `acm`
- Examples source: From 'ExplainCC: Explaining Correlated Clusters by Node Labels' (CIKM 2026), arXiv 2610.38667 (https://arxiv.org/pdf/2610.38667v1). Current acmart (ACM-Reference-Format) prints a DOI as 'doi:10.xxxx/...' at the end of the entry when the BibTeX record has one; renderer `acm` prints 'https://doi.org/10.xxxx/...', so DOI-bearing entries are not reproduced verbatim. The examples below are entries printed without a DOI (DOIs recorded separately in example_dois). All journal entries with DOIs in the four sampled papers used the 'doi:' form, so the examples come from a fifth CIKM '26 paper. Dropped Bertsimas et al. 2021 (Machine Learning; Crossref issued year 2020, so verify-refs would flag the year) and Bouman et al. 2024 (JMLR, no DOI).

Crossref checks:

- cikm_ghattas: https://doi.org/10.1016/j.patcog.2017.01.031 (api.crossref.org/works/10.1016/j.patcog.2017.01.031 returned 200 on 2026-12-18)
- cikm_tatti: https://doi.org/10.1007/s10618-024-01053-8 (api.crossref.org/works/10.1007/s10618-024-01053-8 returned 200 on 2026-12-18)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest 'Figure N'/'Table N' (IEEE: 'Fig. N'/'TABLE <roman>') caption number before References; references = highest numbered label in the list.
- Sample: 4 CIKM 2026 full research papers (arXiv copies with the CIKM '26 acmart footer, 11-12 pages incl. references), found by an arXiv search for 'CIKM 2026'.
- Sampled 4 CIKM 2026 full papers (arXiv copies in acmart format): 5,687-7,200 words before References (median 6,826). 5,000 is a conservative floor for 10 pages.
- Sample of 4 CIKM 2026 full papers: figures 3-12 (median 6), tables 5-14 (median 7), references 34-40 (median 38.5). arXiv 2609.39007 (https://arxiv.org/pdf/2609.39007v1), 2610.02345 (https://arxiv.org/pdf/2610.02345v1), 2610.25121 (https://arxiv.org/pdf/2610.25121v1), 2611.04217 (https://arxiv.org/pdf/2611.04217v1).
- Proposed: min_body_words 5000, min_figures 3, min_tables 3, min_references 30.

### Open questions

- cikm_2027: No CIKM 2027 call posted on 2026-12-18; values are from the CIKM 2026 call (CIKM 2025 allowed 9 pages, 2026 allows 10 + 2 for references).
- camera_ready: Camera-ready page allowance not stated in the 2026 full-paper call.
- acm_policy_text: ACM AI policy pages return HTTP 403 to automated fetches; the venue's own wording is recorded.

## `sigir` — International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-055, field CS / DM — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://sigir2027.org/pages/submit-full.html
- policies_url: https://sigir2027.org/pages/policies.html
- acm_ai_policy_url: https://www.acm.org/publications/policies/frequently-asked-questions#h-can-i-use-generative-ai-software-tools-to-prepare-my-manuscript (linked from the call; not fetched)

### Values and where they come from

- Page limit: 9 — At most 9 pages including figures, tables, proofs, appendixes, acknowledgments and any content except references, with unrestricted space for references. Any content other than references after page 9 is a desk-rejection reason. The generative-AI disclosure does not count toward the page limit.
- Camera-ready: 10
- Abstract: No abstract word limit stated.
- Review: Double-anonymous; OpenReview; at least three PC members and a senior PC member; reciprocal reviewing (one nominated author per submission reviews five papers)
- Checklist: None
- AI policy: 'Any use of generative AI to create content, such as text, tables, figures, code, data or citations, must be fully disclosed in a dedicated section (e.g. the Acknowledgements), saying which tool was used and for what.' Basic editing tools (spelling, grammar, translation) need not be disclosed; 'If in doubt, authors should disclose.' AI tools may not be authors. The disclosure does not count toward the page limit.
- Supplementary: Appendices count toward the 9 pages; code and artifacts may be linked through anonymous repositories (e.g., anonymous.4open.science). No separate supplementary upload mentioned.
- Dual submission: Not published or accepted elsewhere and not under review at another venue, including other SIGIR 2027 tracks; preprints (arXiv), web drafts and talks allowed; dual submissions referred to the ACM Ethics & Plagiarism Committee and desk-rejected.
- Template: ACM acmart (sigconf, natbib=true, anonymous=true), Word Interim Template or Overleaf allowed (https://www.acm.org/publications/proceedings-template)
- Captions: acmart sigconf convention (table captions above, figure captions below); 'Figure N:'/'Table N:' observed in all sampled SIGIR '26 papers.

### Reference style

- Bundled renderer: `acm`.

- Style: ACM-Reference-Format (acmart): numbered; renderer: `acm`
- Examples source: From 'An Epistemic Position-Based Click Model' (SIGIR '26), arXiv 2607.18712 (https://arxiv.org/pdf/2607.18712v1). Current acmart (ACM-Reference-Format) prints a DOI as 'doi:10.xxxx/...' at the end of the entry when the BibTeX record has one; renderer `acm` prints 'https://doi.org/10.xxxx/...', so DOI-bearing entries are not reproduced verbatim. The examples below are entries printed without a DOI (DOIs recorded separately in example_dois). Dropped Blanchard et al. 2021 (IMA J. Numer. Anal.; Crossref issued year is 2020, so verify-refs would flag the year) and Hüllermeier & Waegeman 2021 (journal printed in lower case, 'Machine learning').

Crossref checks:

- sigir_jarvelin: https://doi.org/10.1145/582415.582418 (api.crossref.org/works/10.1145/582415.582418 returned 200 on 2026-12-18)
- sigir_oosterhuis: https://doi.org/10.1145/3569453 (api.crossref.org/works/10.1145/3569453 returned 200 on 2026-12-18)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest 'Figure N'/'Table N' (IEEE: 'Fig. N'/'TABLE <roman>') caption number before References; references = highest numbered label in the list.
- Sample: 4 SIGIR 2026 full papers (arXiv copies with the SIGIR '26 acmart footer, 10-12 pages), found by an arXiv comment search for 'SIGIR 2026'.
- Sampled 4 SIGIR 2026 full papers (arXiv copies in acmart format): 5,765-7,568 words before References (median 6,143). Small sample; 4,500 is a conservative floor for 9 pages.
- Sample of 4 SIGIR 2026 full papers: figures 3-9 (median 6), tables 0-13 (median 4.5; a reproducibility paper and a click-model paper had no tables), references 22-64 (median 37.5). arXiv 2605.27105 (https://arxiv.org/pdf/2605.27105v2), 2607.06765 (https://arxiv.org/pdf/2607.06765v1), 2607.18712 (https://arxiv.org/pdf/2607.18712v1), 2610.02572 (https://arxiv.org/pdf/2610.02572v1). Two 5-6-page SIGIR '26 short papers found by the same search were excluded.
- Proposed: min_body_words 4500, min_figures 3, min_tables 1, min_references 20.

### Open questions

- abstract_limit: No abstract length rule found in the full-paper call.
- sample_size: Only 4 SIGIR '26 full papers sampled (arXiv); SIGIR 2027 papers are not yet published.
- min_tables: Two of four sampled full papers had no tables; min_tables 1 is a PaperFactory floor, not a venue rule.

## `wsdm` — ACM International Conference on Web Search and Data Mining (WSDM)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-072, field CS / DM — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://wsdm-conference.org/2027/cffp.html
- home: https://wsdm-conference.org/2027/

### Values and where they come from

- Page limit: 9 — At most 9 pages including diagrams, tables, appendices, etc., plus unrestricted space for references and an ethical consideration section. Non-standard fonts must be embedded; non-conforming submissions may be rejected without review.
- Camera-ready: None
- Abstract: No abstract word limit stated.
- Review: Mixed: double-blind to PC and senior PC members, author metadata visible to Associate Chairs for COI checks; Microsoft CMT; at least three PC members and a senior PC member
- Checklist: None
- AI policy: Submissions must adhere to the ACM authorship policy, 'recently updated to govern the use of generative AI tools in authoring papers'; the call points to the ACM guide on the use of Generative AI (generative-AI-created content must be fully disclosed in the work, e.g., Acknowledgments; basic spelling/grammar tools need no disclosure; AI cannot be an author).
- Supplementary: References to external repositories (proofs, setup details, hyperparameters, datasets, code) allowed only if anonymity is kept; reviewers may ignore them; appendices count toward the 9 pages.
- Dual submission: No concurrent submissions; papers published/accepted in peer-reviewed venues with proceedings or under review elsewhere are not allowed; arXiv preprints and non-archival presentations allowed. Max 10 full-paper submissions per author.
- Template: ACM acmart (sigconf, anonymous, review) (https://www.acm.org/publications/proceedings-template)
- Captions: acmart sigconf convention (table captions above, figure captions below); 'Figure N:'/'Table N:' observed in all 4 sampled WSDM '27 papers (one also used 'Fig. N' in running text).

### Reference style

- Bundled renderer: `acm`.

- Style: ACM-Reference-Format (acmart): numbered; renderer: `acm`
- Examples source: From 'Code×KT: A Unified Framework for Programming Knowledge Tracing' (WSDM 2027), arXiv 2612.18091 (https://arxiv.org/pdf/2612.18091v1). Current acmart (ACM-Reference-Format) prints a DOI as 'doi:10.xxxx/...' at the end of the entry when the BibTeX record has one; renderer `acm` prints 'https://doi.org/10.xxxx/...', so DOI-bearing entries are not reproduced verbatim. The examples below are entries printed without a DOI (DOIs recorded separately in example_dois). The four sampled papers printed journal DOIs in the 'doi:' form, so the examples come from a fifth WSDM '27 paper. Dropped Gama et al. 2014 (article number '44:1–44:37' without issue is mis-parsed).

Crossref checks:

- wsdm_abdelrahman: https://doi.org/10.1145/3569576 (api.crossref.org/works/10.1145/3569576 returned 200 on 2026-12-18)
- wsdm_liang: https://doi.org/10.1038/s41598-022-07956-0 (api.crossref.org/works/10.1038/s41598-022-07956-0 returned 200 on 2026-12-18)
- wsdm_naveed: https://doi.org/10.1145/3744746 (api.crossref.org/works/10.1145/3744746 returned 200 on 2026-12-18)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest 'Figure N'/'Table N' (IEEE: 'Fig. N'/'TABLE <roman>') caption number before References; references = highest numbered label in the list.
- Sample: 4 WSDM 2027 main-track papers (arXiv copies with the WSDM '27 acmart footer, 10-11 pages), found by an arXiv comment search for 'WSDM 2027'.
- Sampled 4 WSDM 2027 main-track papers (arXiv copies in acmart format): 4,891-7,162 words before References (median 5,598). 4,500 is a conservative floor for 9 pages.
- Sample of 4 WSDM 2027 papers: figures 5-7 (median 5), tables 2-6 (median 4.5), references 28-47 (median 33). arXiv 2611.34436 (https://arxiv.org/pdf/2611.34436v1), 2611.35455 (https://arxiv.org/pdf/2611.35455v1), 2611.37305 (https://arxiv.org/pdf/2611.37305v1), 2612.01200 (https://arxiv.org/pdf/2612.01200v1).
- Proposed: min_body_words 4500, min_figures 4, min_tables 2, min_references 25.

### Open questions

- camera_ready: Camera-ready date and page allowance listed as 'TBD' on 2026-12-18.
- acm_policy_text: ACM authorship policy page returned HTTP 403 to automated fetches; not re-read.
- findings: Findings-track papers (poster only) are drawn from main-track submissions; no separate format rules found.

## `www` — The ACM Web Conference (WWW)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-073, field CS / DM — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).

### Official pages read

- guide_url: https://www2027.thewebconf.org/research-track-papers/
- home: https://www2027.thewebconf.org/
- acm_ai_policy_url: https://www.acm.org/publications/policies/new-acm-policy-on-authorship (HTTP 403 to automated fetch)

### Values and where they come from

- Page limit: 8 — Long papers: 8 pages main paper, plus pages for references and an optional appendix, up to a maximum of 12 pages in total; the first 8 pages must be self-contained (reviewers need not read beyond). Short papers: 4 pages including references and appendix.
- Camera-ready: 8
- Abstract: No abstract word limit stated; placeholder/dummy abstracts are forbidden.
- Review: Double-blind; OpenReview; rebuttal with interactive author-reviewer discussion; ACs write meta-reviews
- Checklist: None
- AI policy: ACM Policy on Authorship applies: LLMs (e.g., ChatGPT) cannot be authors; 'You can use LLMs to rephrase your text, but you are solely responsible for the text in the paper.' ACM policy: generative-AI-created content must be fully disclosed in the work (e.g., Acknowledgments); basic spelling/grammar tools need no disclosure.
- Supplementary: Optional appendix inside the single PDF (within the 12-page total); no separate supplementary upload mentioned.
- Dual submission: No work under review at or published/accepted to a peer-reviewed conference/journal with proceedings; non-archival presentations allowed; anonymized preprints (arXiv, SSRN) allowed without citing them. Max 7 submissions per author per submission type.
- Template: ACM acmart (sigconf), Word Interim Template allowed (https://www.acm.org/publications/proceedings-template)
- Captions: acmart sigconf convention (table captions above, figure captions below); 'Figure N:'/'Table N:' observed in all 4 sampled WWW '26 papers.

### Reference style

- Bundled renderer: `acm`.

- Style: ACM-Reference-Format (acmart): numbered; renderer: `acm`
- Examples source: From 'AlphaFree: Recommendation Free from Users, IDs, and GNNs' (WWW '26, Dubai), arXiv 2603.02653 (https://arxiv.org/pdf/2603.02653v1). Current acmart (ACM-Reference-Format) prints a DOI as 'doi:10.xxxx/...' at the end of the entry when the BibTeX record has one; renderer `acm` prints 'https://doi.org/10.xxxx/...', so DOI-bearing entries are not reproduced verbatim. The examples below are entries printed without a DOI (DOIs recorded separately in example_dois). Dropped Newman 2006 ('M. E. J. Newman' is re-spaced to 'M.E.J. Newman' by the parser) and Rossetti & Cazabet 2018 (article number '35:1–35:37' with 'ACM Comput. Surv.' is mis-parsed).

Crossref checks:

- www_he: https://doi.org/10.1109/tkde.2016.2611584 (api.crossref.org/works/10.1109/tkde.2016.2611584 returned 200 on 2026-12-18)
- www_johnson: https://doi.org/10.1109/tbdata.2019.2921572 (api.crossref.org/works/10.1109/tbdata.2019.2921572 returned 200 on 2026-12-18)
- www_malkov: https://doi.org/10.1109/tpami.2018.2889473 (api.crossref.org/works/10.1109/tpami.2018.2889473 returned 200 on 2026-12-18)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext`; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest 'Figure N'/'Table N' (IEEE: 'Fig. N'/'TABLE <roman>') caption number before References; references = highest numbered label in the list.
- Sample: 4 WWW 2026 long papers (arXiv copies with the WWW '26 acmart footer), found by an arXiv comment search for 'WWW 2026'.
- Sampled 4 WWW 2026 long papers (arXiv copies in acmart format): 4,758-5,900 words before References (median 5,262). 4,000 is a conservative floor for 8 content pages.
- Sample of 4 WWW 2026 papers: figures 3-9 (median 4.5), tables 3-6 (median 4.5), references 54-96 (median 67). arXiv 2603.02653 (https://arxiv.org/pdf/2603.02653v1), 2603.13799 (https://arxiv.org/pdf/2603.13799v1), 2603.16800 (https://arxiv.org/pdf/2603.16800v1), 2604.15699 (https://arxiv.org/pdf/2604.15699v2).
- Proposed: min_body_words 4000, min_figures 3, min_tables 2, min_references 40.

### Open questions

- acm_policy_text: ACM authorship policy page returned HTTP 403 to automated fetches; its wording is taken from the venue pages and ACM's published FAQ summary, not re-read.
- camera_ready: The call says accepted papers get 'the same maximum page length in the proceedings (12 pages, of which 8 are content pages)'; no extra content page at camera-ready.
- sample_size: Only 4 WWW '26 long papers sampled (arXiv); WWW 2027 papers are not yet published.

## `chi` — ACM CHI Conference on Human Factors in Computing Systems (CHI)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-007, field CS / CGI — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).
- Note: Conference proceedings: no SCI/SCIE or SJR quartile is recorded (wos_index left null rather than guessed).

### Official pages read

- guide_url: https://chi2027.acm.org/authors/papers/
- formats_url: https://chi2027.acm.org/chi-publication-formats/
- publication_ready_url: https://chi2027.acm.org/publication-ready-author-instructions/
- acm_ai_policy_url: https://www.acm.org/publications/policies/new-acm-policy-on-authorship

### Values and where they come from

- Latest call: Annual. Latest call: CHI 2027 Papers (Pittsburgh, 2027-05-10 to 05-14; submission 2026-09-10, revise-and-resubmit to 2026-12-03, final notification 2026-12-17). All CHI 2027 papers are published under ACM Open (APC USD 500 members / 750 non-members unless the institution is in ACM Open). DOIs 10.1145/*.
- Page limit: None — No page limit; length is measured in words. 'Submissions between 5000 and 8000 words are encouraged'; under 5,000 words are short papers (same review); average 7,000-8,000 words 'excluding references, figure/table captions, and appendices'; above 12,000 words desk-rejected unless justified.
- Camera-ready: None
- Abstract: 150 — 'Abstracts on all submissions must be 150 words or fewer.'
- Anonymous review: True
- Review: Anonymous (CHI Anonymization Policy); revise-and-resubmit phase for papers above a threshold
- Checklist: None — No checklist. Short note to reviewers on ethics review context for human-subjects research; ORCID and DBLP field required for all authors; Review Responsibility Policy (four reviewers per submission put forward by the authors).
- AI policy: CHI 2027: 'Authors must follow the ACM policy on the use of artificial intelligence, such as large language models, in the creation of academic work.' Generative AI use must follow the ACM Policy on Authorship (disclose use of generative AI tools in the acknowledgments or elsewhere in the work; AI tools cannot be authors).
- AI declaration section: Acknowledgments (ACM policy)
- Supplementary: Optional video figures (no fixed limit, <= 5 min recommended) and one .zip with a README (survey text, protocols, code, data); all anonymized; the paper must stand alone.
- Dual submission: Original, not published or under concurrent review elsewhere; closely related concurrent submissions (same study, artifact or dataset) must be uploaded anonymized or the paper is desk-rejected (ACM prior and simultaneous submissions policy).
- Deadlines: paper 2026-09-10; resubmission 2026-12-03; final_notification 2026-12-17; publication_ready 2027-02-18
- Template: ACM Primary Article Template (acmart): \documentclass[manuscript,review,anonymous]{acmart} for review, \documentclass[sigconf]{acmart} for publication; 1-column Word submission template (https://chi2027.acm.org/chi-publication-formats/)
- Formatting: margins: set by acmart, not read; PaperFactory default (as for kdd); line_spacing: single-spaced template class; not stated as a rule; font: Linux Libertine/Biolinum (acmart; fonts embedded in the sampled PDFs); font_size: not stated on the CHI pages
- Captions: CHI publication instructions: 'Tables should have their caption above. Figures and listings should have the caption below.' 'Figure N:'/'Table N:' in the sampled CHI '26 papers. Accessibility descriptions (alt text) required for all figures, including the appendix.
- Word limit: 12000 — Desk-rejection threshold (excluding references, figure/table captions and appendices); 5,000-8,000 words encouraged.

### Reference style

- Bundled renderer: `acm`. Dropped Lee and See 2004 (10.1518/hfes.46.1.50.30392): the journal name as printed ('Human factors', lower case) does not survive the other renderers, so it fails the cross-style round-trip test.

- Style: ACM-Reference-Format (acmart): numbered; renderer: acm
- Examples source: [56] from arXiv 2604.17843 (CHI '26); [29] and [47] from arXiv 2605.15812 (CHI '26). Entries printed without a DOI were chosen because the acm renderer reproduces them verbatim. Most CHI '26 entries end in 'doi:10.xxxx/...' (acmart ACM-Reference-Format), which the acm renderer writes as 'https://doi.org/10.xxxx/...'; that DOI prefix is the only difference found.

Examples (verbatim):

- [56] John D Lee and Katrina A See. 2004. Trust in automation: Designing for appropriate reliance. Human factors 46, 1 (2004), 50–80.
- [29] Bo Hu, Yuanyi Mao, and Ki Joon Kim. 2023. How social anxiety leads to problematic use of conversational AI: The roles of loneliness, rumination, and mind perception. Computers in Human Behavior 145 (2023), 107760.
- [47] Agata Mirowska and Jbid Arsenyan. 2023. Sweet escape: The role of empathy in social media engagement with human versus virtual influencers. International Journal of Human-Computer Studies 174 (2023), 103008.

Crossref checks:

- https://doi.org/10.1518/hfes.46.1.50.30392 (api.crossref.org/works/10.1518/hfes.46.1.50.30392 returned 200 on 2026-12-18; Crossref: Lee, 2004, Human Factors: The Journal of the Human Factors and Ergonomics Society)
- https://doi.org/10.1016/j.chb.2023.107760 (api.crossref.org/works/10.1016/j.chb.2023.107760 returned 200 on 2026-12-18; Crossref: Hu, 2023, Computers in Human Behavior)
- https://doi.org/10.1016/j.ijhcs.2023.103008 (api.crossref.org/works/10.1016/j.ijhcs.2023.103008 returned 200 on 2026-12-18; Crossref: Mirowska, 2023, International Journal of Human-Computer Studies)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext` of arXiv copies; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest caption number before References; references = numbered labels (largest of distinct-label count and longest 1..n run), or year-pattern count for unnumbered acmtog lists (approximate).
- CHI calls submissions under 5,000 words short papers. Sampled 5 CHI 2026 papers (arXiv, acmart sigconf): 8,463-12,817 words before References (median 10,585), counted from extracted PDF text including captions and table text, so prose is lower. 5,000 follows the CHI short/standard boundary rather than the sample.
- Sample of 5 CHI 2026 papers (arXiv 2604.17843, 2605.15812, 2606.29808, 2607.00518, 2611.40473): figures 5-12 (median 5), tables 2-10 (median 6), references 73-124 (median 84).
- Proposed: min_body_words 5000, min_figures 4, min_tables 2, min_references 60.

### Open questions

- acm_policy_text: acm.org returned a Cloudflare block (403) on this date; the ACM authorship policy wording was not re-read (gist as recorded for kdd).
- chi_2028: CHI 2028 call not posted; CHI 2027 submission deadline has passed.
- font_size: Font size of the 1-column review format not stated on the CHI pages.
- min_body_words: min_body_words 5,000 follows the CHI short-paper boundary, not the sample lower end (8,463).

## `uist` — ACM Symposium on User Interface Software and Technology (UIST)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-063, field CS / CGI — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).
- Note: Conference proceedings: no SCI/SCIE or SJR quartile is recorded (wos_index left null rather than guessed).

### Official pages read

- guide_url: https://uist.acm.org/2026/cfp
- author_guide_url: https://uist.acm.org/2026/author-guide/
- deadlines_url: https://uist.acm.org/2027/
- acm_ai_policy_url: https://www.acm.org/publications/policies/new-acm-policy-on-authorship

### Values and where they come from

- Latest call: Annual. Latest full call: UIST 2026 (Detroit; paper 2026-03-31). The UIST 2027 site (Vienna, 2027-10-26 to 10-29) lists only the paper deadlines (abstract 2027-03-31, paper 2027-04-07, supplementary 2027-04-09, 17:00 Vienna time); other rules here are from the UIST 2026 call. ACM Open from 2026. DOIs 10.1145/*.
- Page limit: 10 — UIST 2026: standard papers 10 pages or short papers 5 pages in the 2-column format; references and appendices excluded; acknowledgements count. Over-length submissions are desk-rejected.
- Camera-ready: 11 — After conditional acceptance authors may add up to 10% (1 page for standard papers, 0.5 page for short papers) to address reviewers.
- Abstract: None — No abstract word limit stated; the abstract (title, author list) is due one week before the paper.
- Anonymous review: True
- Review: Anonymous (authors removed from paper, video and supplementary material; own work cited in the third person with full reference); rebuttal
- Checklist: None — No checklist. Mandatory 30-second video preview after acceptance; alt text and video subtitles required.
- AI policy: UIST 2026: 'authors should avoid generating content using AI agents (e.g., LLMs such as ChatGPT or similar), but the usage of these tools is allowed for editing and checking the author's own text.' Generative AI use must follow the ACM Policy on Authorship (disclose use of generative AI tools in the acknowledgments or elsewhere in the work; AI tools cannot be authors).
- AI declaration section: Acknowledgments (ACM policy)
- Supplementary: Optional video (<= 5 min, 1080p/4K MP4 H.264, < 250 MB, subtitles .srt/.sbv) and supplementary material; all files < 300 MB; due 9 days after the paper.
- Dual submission: Original; not published or under concurrent review at another peer-reviewed venue; closely related concurrent submissions must be declared in PCS; non-archival work (arXiv, CHI extended abstracts, UIST posters/demos) does not count as published.
- Deadlines: abstract 2027-03-31; paper 2027-04-07; supplementary 2027-04-09
- Template: ACM acmart \documentclass[sigconf,review,anonymous]{acmart}; ACM Word submission template (2-column) (https://www.acm.org/publications/proceedings-template)
- Formatting: margins: set by acmart, not read; PaperFactory default (as for kdd); line_spacing: single-spaced template class; not stated as a rule; font: Linux Libertine/Biolinum (acmart; fonts embedded in the sampled PDFs); font_size: acmart sigconf default (as for kdd), not stated on the UIST pages
- Captions: acmart sigconf convention; 'Figure N:'/'Table N:' in the sampled UIST 2026 papers. Alt text for all figures and tables due with the materials deadline.

### Reference style

- Bundled renderer: `acm`. Dropped Sicat et al. (10.1109/tvcg.2018.2865152): the journal name does not survive the other renderers, so it fails the cross-style round-trip test.

- Style: ACM-Reference-Format (acmart): numbered; renderer: acm
- Examples source: [4] and [71] from arXiv 2610.26338 (SplatXR, UIST 2026); [1] from arXiv 2610.40653 (Micro-Edits, UIST '26). The acm renderer reproduces them verbatim. Entries printed with 'doi:10.xxxx/...' are rendered with 'https://doi.org/' instead (only difference). Crossref dates DXR to 2019 (issue year) while the list prints 2018. The UIST call warns that 'different citation styles' may lead to desk rejection.

Examples (verbatim):

- [4] Jonas Auda, Uwe Gruenefeld, Sarah Faltaous, Sven Mayer, and Stefan Schneegass. 2023. A scoping survey on cross-reality systems. Comput. Surveys 56, 4 (2023), 1–38.
- [71] Ronell Sicat, Jiabao Li, Junyoung Choi, Maxime Cordeil, Won-Ki Jeong, Benjamin Bach, and Hanspeter Pfister. 2018. DXR: A toolkit for building immersive data visualizations. IEEE transactions on visualization and computer graphics 25, 1 (2018), 715–725.
- [1] Ido Arev, Hyun Soo Park, Yaser Sheikh, Jessica Hodgins, and Ariel Shamir. 2014. Automatic editing of footage from multiple social cameras. ACM Transactions on Graphics (TOG) 33, 4 (2014), 1–11.

Crossref checks:

- https://doi.org/10.1145/3616536 (api.crossref.org/works/10.1145/3616536 returned 200 on 2026-12-18; Crossref: Auda, 2023, ACM Computing Surveys)
- https://doi.org/10.1109/tvcg.2018.2865152 (api.crossref.org/works/10.1109/tvcg.2018.2865152 returned 200 on 2026-12-18; Crossref: Sicat, 2019, IEEE Transactions on Visualization and Computer Graphics)
- https://doi.org/10.1145/2601097.2601198 (api.crossref.org/works/10.1145/2601097.2601198 returned 200 on 2026-12-18; Crossref: Arev, 2014, ACM Transactions on Graphics)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext` of arXiv copies; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest caption number before References; references = numbered labels (largest of distinct-label count and longest 1..n run), or year-pattern count for unnumbered acmtog lists (approximate).
- Sampled 4 UIST 2026 papers (arXiv, acmart sigconf): 5,723-8,272 words before References (median 8,147), counted from extracted PDF text including captions and table text. 5,000 sits below the sample minimum for a 10-page paper.
- Sample of 4 UIST 2026 papers (arXiv 2608.26715, 2610.26338, 2610.40653, 2611.02599): figures 7-9 (median 8), tables 1-2 (median 1), references 56-92 (median 79.5).
- Proposed: min_body_words 5000, min_figures 6, min_tables 1, min_references 50.

### Open questions

- uist_2027_call: Only the UIST 2027 deadlines are posted; page limits, anonymity, AI and supplementary rules are from the UIST 2026 call and may change.
- deadline_time_zone: UIST 2027 deadlines are 17:00 Vienna time (UIST 2026 used 23:59 AoE).
- acm_policy_text: acm.org returned a Cloudflare block (403); ACM authorship policy wording not re-read.

## `siggraph` — ACM SIGGRAPH Conference on Computer Graphics and Interactive Techniques (SIGGRAPH) — Technical Papers

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-053, field CS / CGI — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).
- Note: Conference listed by KIISE. Journal Papers appear in ACM Transactions on Graphics; the journal's SCIE/SJR status was not checked here, so wos_index is left null.

### Official pages read

- guide_url: https://s2027.siggraph.org/program/technical-papers/
- acm_ai_policy_url: https://www.acm.org/publications/policies/new-acm-policy-on-authorship

### Values and where they come from

- Latest call: Annual. Latest call: SIGGRAPH 2027 Technical Papers (Anaheim, 2027-08-08 to 08-12; submission form 2027-01-21, paper 2027-01-28). Single submission track: accepted as a Journal Paper (SIGGRAPH issue of ACM TOG, a journal series) or as a Conference Paper (SIGGRAPH Conference Papers, ACM DL). DOIs 10.1145/*.
- Page limit: None — No maximum or minimum length ('typical lengths are between eight and 12 pages, not including references'). Only submissions of at most 9 pages excluding references (figures and tables count, no appendices) can also be accepted as Conference Papers.
- Camera-ready: None — Conference Papers: at most 10 pages plus references (one page for authors, affiliations, copyright, acknowledgements). Journal Papers: length changes need referee approval; more than one extra page unlikely.
- Abstract: None — No abstract word limit; after acceptance a 50-word summary is submitted for the website.
- Anonymous review: True
- Review: Double-blind; four full reviews; rebuttal (1,000 words, plain text)
- Checklist: None — No checklist. Every co-author must commit to review, enter conflicts and expertise keywords by the upload deadline or the paper is rejected.
- AI policy: SIGGRAPH 2027: 'the policy requires authors to disclose any use of Generative AI tools in the submission if they are used to generate new content (i.e., beyond the use of grammar corrections). Furthermore, authors are responsible for any misrepresentation, factual inaccuracy, or plagiarism in their submission. Papers containing citations of non-existent material or obvious factual inaccuracies will be immediately rejected when found.' Hidden prompts for reviewers or tools lead to rejection without review.
- AI declaration section: In the submission (ACM policy)
- Supplementary: Optional video (<= 5 min) and other material (code, data, results) up to 500 MB, anonymized; published in the ACM DL by default; separate review-only materials allowed (e.g., anonymized related papers, cover letter).
- Dual submission: Claimed contributions not previously published or accepted; no substantially similar manuscript under review elsewhere during the review period; extended conference/workshop papers should go to TOG directly.
- Deadlines: submission_form 2027-01-21; paper 2027-01-28; upload_and_conflicts 2027-01-29; reviews_released 2027-03-08; rebuttal 2027-03-15
- Template: ACM acmart acmtog \documentclass[acmtog,anonymous,review]{acmart} (acmart 2.21 or newer; LuaLaTeX with TeX Live 2025+ recommended) (https://www.acm.org/publications/proceedings-template)
- Formatting: margins: set by acmart, not read; PaperFactory default (as for kdd); line_spacing: single-spaced template class; not stated as a rule; font: Linux Libertine/Biolinum (acmart; fonts embedded in the sampled PDFs); page_size: US Letter in the sampled TOG and Conference Papers PDFs; font_size: not stated
- Captions: 'Fig. N.'/'Table N.' in all sampled SIGGRAPH 2026 papers (acmtog); a teaser figure is common on page 1. Positions per acmart convention.

### Reference style

- Bundled renderer: `acmtog`. Set 2026-12-18; the research notes below describe the gap it closes. Dropped Müller et al. 2022 (10.1145/3528223.3530127): PaperFactory's parser cannot read it, so it fails the cross-style round-trip test.

- Style: ACM-Reference-Format (acmtog): author-year, unnumbered; renderer: None
- Renderer gap: No match: acmtog lists are unnumbered and sorted alphabetically, cited author-year in brackets ('[Holden et al. 2017]'); each entry reads 'Firstname Surname, Firstname Surname, and Firstname Surname. Year. Title. Journal Volume, Issue (Year), first–last.' (ACM-Reference-Format, journal in italics). The acm renderer reproduces the entry text of all examples below but always prefixes '[n] ', so the list label differs.
- Examples source: Holden from arXiv 2607.08741 (ARDY, ACM TOG 45(4), SIGGRAPH 2026); Müller and Song from arXiv 2608.30184 (ATGS, ACM TOG 45(4)). The CFP stresses the 'required citation style', including the year-dependent format for prior SIGGRAPH Conference Papers.

Examples (verbatim):

- Daniel Holden, Taku Komura, and Jun Saito. 2017. Phase-functioned neural networks for character control. ACM Transactions on Graphics (TOG) 36, 4 (2017), 1–13.
- Thomas Müller, Alex Evans, Christoph Schied, and Alexander Keller. 2022. Instant neural graphics primitives with a multiresolution hash encoding. ACM transactions on graphics (TOG) 41, 4 (2022), 1–15.
- Liangchen Song, Anpei Chen, Zhong Li, Zhang Chen, Lele Chen, Junsong Yuan, Yi Xu, and Andreas Geiger. 2023. Nerfplayer: A streamable dynamic scene representation with decomposed neural radiance fields. IEEE Transactions on Visualization and Computer Graphics 29, 5 (2023), 2732–2742.

Crossref checks:

- https://doi.org/10.1145/3072959.3073663 (api.crossref.org/works/10.1145/3072959.3073663 returned 200 on 2026-12-18; Crossref: Holden, 2017, ACM Transactions on Graphics)
- https://doi.org/10.1145/3528223.3530127 (api.crossref.org/works/10.1145/3528223.3530127 returned 200 on 2026-12-18; Crossref: Müller, 2022, ACM Transactions on Graphics)
- https://doi.org/10.1109/tvcg.2023.3247082 (api.crossref.org/works/10.1109/tvcg.2023.3247082 returned 200 on 2026-12-18; Crossref: Song, 2023, IEEE Transactions on Visualization and Computer Graphics)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext` of arXiv copies; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest caption number before References; references = numbered labels (largest of distinct-label count and longest 1..n run), or year-pattern count for unnumbered acmtog lists (approximate).
- Sampled 4 SIGGRAPH 2026 papers (arXiv; 2 SIGGRAPH Conference Papers '26, 2 ACM TOG 45(4)): 5,110-9,259 words before References (median 6,008), counted from extracted PDF text including captions and table text.
- Sample of 4 SIGGRAPH 2026 papers (arXiv 2606.23489 and 2607.11644 Conference Papers; 2607.08741 and 2608.30184 TOG): figures 6-11 (median 8.5), tables 2-9 (median 4.5), references 56-105 (median 74; approximate: unnumbered lists counted by year pattern).
- Proposed: min_body_words 4500, min_figures 5, min_tables 2, min_references 45.

### Open questions

- page_limit: No page limit for Journal Papers; page_limit left null (9 pages excluding references only for Conference-Paper eligibility).
- renderer: acmtog unnumbered author-year list has no PaperFactory renderer (see renderer_gap).
- font_size: Font size not stated on the CFP page.
- reference_counts: Reference counts for unnumbered acmtog lists are approximate (year-pattern count).

## `siggraph_asia` — ACM SIGGRAPH Conference and Exhibition on Computer Graphics and Interactive Techniques in Asia (SIGGRAPH Asia) — Technical Papers

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-054, field CS / CGI — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).
- Note: KIISE 2024 note: 약칭 변경 (acronym changed). Journal-track papers appear in ACM Transactions on Graphics; its SCIE/SJR status was not checked here, so wos_index is left null.

### Official pages read

- guide_url: https://asia.siggraph.org/2026/submissions/technical-papers/
- acm_ai_policy_url: https://www.acm.org/publications/policies/new-acm-policy-on-authorship

### Values and where they come from

- Latest call: Annual. Latest call: SIGGRAPH Asia 2026 Technical Papers (Kuala Lumpur, 2026-12-01 to 12-04; paper deadline 2026-05-12, closed). No SIGGRAPH Asia 2027 call was posted on the checked date. Two integrated tracks: Journal (ACM TOG, journal series) and Conference; authors choose journal-only or dual-track. DOIs 10.1145/*.
- Page limit: None — Journal-only submissions: no maximum or minimum length. Dual-track (Journal + Conference) submissions: at most 7 pages excluding references and up to 2 figures-only pages placed after the references; appendices only as supplementary material.
- Camera-ready: None — Conference-track papers: at most 10 pages plus references (figures-only pages may be integrated; one extra page for authors, affiliations, copyright, acknowledgements).
- Abstract: None — No abstract word limit; 50-word website summary after acceptance.
- Anonymous review: True
- Review: Double-blind; four full reviews; rebuttal (1,000 words, plain text)
- Checklist: None — No checklist. Conflicts form required from all co-authors by the upload deadline (else desk rejection).
- AI policy: SIGGRAPH Asia 2026: ACM policy 'requires authors to disclose any use of Generative AI tools in the submission if they are used to generate new content (i.e., beyond the use of grammar corrections)'; authors are responsible for misrepresentation, factual inaccuracy or plagiarism.
- AI declaration section: In the submission (ACM policy)
- Supplementary: Up to 500 MB (videos, code, result images, appendices); anonymized; separate review-only material allowed.
- Dual submission: Claimed contributions not previously published or accepted; no substantially similar manuscript under review elsewhere during the review period.
- Deadlines: submission_form 2026-05-05; paper 2026-05-12; upload 2026-05-13
- Template: ACM acmart acmtog \documentclass[acmtog,anonymous,review]{acmart} (acmart 2.16 or newer) (https://www.acm.org/publications/proceedings-template)
- Formatting: margins: set by acmart, not read; PaperFactory default (as for kdd); line_spacing: single-spaced template class; not stated as a rule; font: Linux Libertine/Biolinum (acmart; fonts embedded in the sampled PDFs); page_size: US Letter in the sampled PDFs; font_size: not stated
- Captions: 'Fig. N.'/'Table N.' in all sampled SIGGRAPH Asia 2025 papers (acmtog). Figures-only pages may hold only figures and their captions (no tables).

### Reference style

- Bundled renderer: `acmtog`. Set 2026-12-18; the research notes below describe the gap it closes.

- Style: ACM-Reference-Format (acmtog): author-year, unnumbered; renderer: None
- Renderer gap: No match: acmtog lists are unnumbered and sorted alphabetically, cited author-year in brackets ('[Laine et al. 2020]'); each entry reads 'Firstname Surname, Firstname Surname, and Firstname Surname. Year. Title. Journal Volume, Issue (Year), first–last.' (ACM-Reference-Format, journal in italics). The acm renderer reproduces the entry text of all examples below but always prefixes '[n] ', so the list label differs.
- Examples source: Laine and Wang from arXiv 2512.10424 (SA Conference Papers '25); Zhang and Agrawala from arXiv 2512.20479 (UTDesign, SA Conference Papers '25).

Examples (verbatim):

- Samuli Laine, Janne Hellsten, Tero Karras, Yeongho Seol, Jaakko Lehtinen, and Timo Aila. 2020. Modular primitives for high-performance differentiable rendering. ACM Transactions on Graphics (TOG) 39, 6 (2020), 1–14.
- Lvmin Zhang and Maneesh Agrawala. 2024. Transparent Image Layer Diffusion using Latent Transparency. ACM Transactions on Graphics (TOG) 43, 4 (2024), 1–15.
- Zhou Wang, Alan C Bovik, Hamid R Sheikh, and Eero P Simoncelli. 2004. Image quality assessment: from error visibility to structural similarity. IEEE Transactions on Image Processing (TIP) 13, 4 (2004), 600–612.

Crossref checks:

- https://doi.org/10.1145/3414685.3417861 (api.crossref.org/works/10.1145/3414685.3417861 returned 200 on 2026-12-18; Crossref: Laine, 2020, ACM Transactions on Graphics)
- https://doi.org/10.1145/3658150 (api.crossref.org/works/10.1145/3658150 returned 200 on 2026-12-18; Crossref: Zhang, 2024, ACM Transactions on Graphics)
- https://doi.org/10.1109/tip.2003.819861 (api.crossref.org/works/10.1109/tip.2003.819861 returned 200 on 2026-12-18; Crossref: Zhou Wang, 2004, IEEE Transactions on Image Processing)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext` of arXiv copies; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest caption number before References; references = numbered labels (largest of distinct-label count and longest 1..n run), or year-pattern count for unnumbered acmtog lists (approximate).
- Sampled 4 SIGGRAPH Asia 2025 papers (arXiv; 3 SA Conference Papers '25, 1 ACM TOG 44(6)): 4,490-5,741 words before References (median 5,177), counted from extracted PDF text including captions and table text. 2026 papers were not yet on arXiv in the searched listings.
- Sample of 4 SIGGRAPH Asia 2025 papers (arXiv 2512.07807, 2512.10424, 2512.20479 Conference Papers; 2512.14284 TOG): figures 5-8 (median 6.5), tables 2-6 (median 3), references 56-63 (median 58.5; approximate year-pattern count).
- Proposed: min_body_words 4000, min_figures 4, min_tables 2, min_references 45.

### Open questions

- siggraph_asia_2027: No SIGGRAPH Asia 2027 call posted (asia.siggraph.org/2027 shows 2026 content); 2026 deadlines have passed.
- page_limit: Journal-only submissions have no length limit; page_limit left null (7 + 2 figures-only pages for dual-track).
- renderer: acmtog unnumbered author-year list has no PaperFactory renderer (see renderer_gap).
- sample_year: Minimums sampled from SIGGRAPH Asia 2025 papers.

## `ieee_vr` — IEEE Conference on Virtual Reality and 3D User Interfaces (IEEE VR)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-071, field CS / CGI — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).
- Note: Conference listed by KIISE. Journal-track papers appear in IEEE TVCG; its SCIE/SJR status was not checked here, so wos_index is left null.

### Official pages read

- guide_url: https://ieeevr.org/2027/contribute/papers/
- template_url: https://tc.computer.org/vgtc/publications/conference/

### Values and where they come from

- Latest call: Annual. Latest call: IEEE VR 2027 (Melbourne, 2027-02-27 to 03-03; abstract 2026-08-24, paper 2026-08-31). Unified review: accepted as IEEE TVCG paper (journal series) or as IEEE VR conference paper, or rejected. DOIs 10.1109/*.
- Page limit: 9 — 'Papers should be 4-9 pages of text, figures, and tables, but NOT including references. References should not exceed 2 pages in length.' Minimum 4 full pages; appendices included in the page count; violations are desk-rejected.
- Camera-ready: None
- Abstract: None — No abstract word limit stated; abstract required one week before the paper.
- Anonymous review: True
- Review: Double-blind (desk rejection if not anonymized); two review cycles with revision
- Checklist: None — No checklist. PCS form: ethics review option, board name, protocol title/number and approval date; participant demographics must be reported; all senior authors must volunteer as reviewers.
- AI policy: IEEE VR 2027: IEEE: 'the use of content generated by artificial intelligence (AI) in an article (including but not limited to text, figures, images, and code) shall be disclosed in the acknowledgments section of any article submitted to an IEEE publication. The AI system used shall be identified, and specific sections of the article that use AI-generated content shall be identified and accompanied by a brief explanation regarding the level at which the AI system was used to generate the content.'
- AI declaration section: Acknowledgments (IEEE policy)
- Supplementary: Separate file; videos encouraged and considered for the video proceedings; anonymized.
- Dual submission: Not previously published (peer-reviewed journal, magazine, book or proceedings, any language) and not simultaneously under consideration elsewhere; arXiv posting allowed but may compromise anonymity; IEEE CrossCheck plagiarism checks.
- Deadlines: abstract 2026-08-24; paper 2026-08-31; initial_notification 2026-11-30; revision 2026-12-31; final_notification 2027-01-07; camera_ready 2027-01-12
- Template: IEEE Computer Society VGTC conference style (vgtc_conference_latex; Word users: the .dotx file) (https://tc.computer.org/vgtc/publications/conference/)
- Formatting: VGTC conference style: columns 3.33 in, gutter 0.34 in, body 9 pt Times on 10 pt leading, references 8 pt on 9.5 pt leading, paper size 8.5 x 11 in; margins not read (left null).
- Captions: VGTC conference style: figures and tables 'should be labelled 'Figure:' or 'Table:' (note the use of a colon not a period)'; figure captions centered below, table captions centered above. TVCG-track camera-ready versions use the journal template ('Fig. N:').

### Reference style

- Bundled renderer: `vgtc`. Set 2026-12-18; the research notes below describe the gap it closes. Dropped Gutierrez and Atkinson (10.1016/j.eswa.2010.11.058): the journal name does not survive the other renderers, so it fails the cross-style round-trip test.

- Style: IEEE VGTC (abbrv-doi BibTeX): numbered; renderer: None
- Renderer gap: No match: IEEE VGTC templates use BibTeX abbrv-doi(-hyperref): '[n] A. B. Surname, C. Surname, and D. Surname. Title. Journal, Volume(Issue):first–last, Year. doi: 10.xxxx/...' — spaced initials, ', and' before the last author, Volume(Issue):pages, year last and a plain 'doi: ' prefix; list numbered alphabetically. The cvf renderer reproduces entries whose authors have single initials and no DOI, but it compacts multiple initials ('A. G.' -> 'A.G.') and writes DOIs as 'https://doi.org/...'.
- Examples source: [21] and [17] from arXiv 2602.03059 (Speech-to-Spatial, IEEE VR 2026 conference paper, 10.1109/VR67842.2026.00045); [14] from arXiv 2603.07627 (IEEE VR 2026, TVCG). Trailing back-reference page numbers removed. The sampled VR 2026 lists print no DOIs. Crossref dates Grubert et al. to 2017 (issue year); the list prints 2016.

Examples (verbatim):

- [21] J. Grubert, T. Langlotz, S. Zollmann, and H. Regenbrecht. Towards pervasive augmented reality: Context-awareness in augmented reality. IEEE TVCG, 23(6):1706–1724, 2016.
- [17] C. G. Fidalgo, Y. Yan, H. Cho, M. Sousa, D. Lindlbauer, and J. Jorge. A survey on remote assistance and training in mixed reality environments. IEEE TVCG, 29(5):2291–2303, 2023.
- [14] F. Gutierrez and J. Atkinson. Adaptive feedback selection for intelligent tutoring systems. Expert Systems with Applications, 38(5):6146–6152, 2011.

Crossref checks:

- https://doi.org/10.1109/tvcg.2016.2543720 (api.crossref.org/works/10.1109/tvcg.2016.2543720 returned 200 on 2026-12-18; Crossref: Grubert, 2017, IEEE Transactions on Visualization and Computer Graphics)
- https://doi.org/10.1109/tvcg.2023.3247081 (api.crossref.org/works/10.1109/tvcg.2023.3247081 returned 200 on 2026-12-18; Crossref: Fidalgo, 2023, IEEE Transactions on Visualization and Computer Graphics)
- https://doi.org/10.1016/j.eswa.2010.11.058 (api.crossref.org/works/10.1016/j.eswa.2010.11.058 returned 200 on 2026-12-18; Crossref: Gutierrez, 2011, Expert Systems with Applications)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext` of arXiv copies; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest caption number before References; references = numbered labels (largest of distinct-label count and longest 1..n run), or year-pattern count for unnumbered acmtog lists (approximate).
- Sampled 4 IEEE VR 2026 papers (arXiv; 2 TVCG journal track, 2 conference proceedings): 5,909-8,542 words before References (median 8,377), counted from extracted PDF text including captions and table text.
- Sample of 4 IEEE VR 2026 papers (arXiv 2602.00793, 2602.03059, 2603.07627, 2603.19529): figures 5-10 (median 7.5), tables 0-2 (median 0.5), references 52-77 (median 63).
- Proposed: min_body_words 5000, min_figures 5, min_tables 0, min_references 45.

### Open questions

- camera_ready: Camera-ready page limits not stated in the call (accepted papers follow the camera-ready guidelines).
- renderer: VGTC abbrv-doi list format has no exact PaperFactory renderer (see renderer_gap).
- abstract_limit: No abstract word limit stated.

## `ismar` — IEEE International Symposium on Mixed and Augmented Reality (ISMAR)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-029, field CS / CGI — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).
- Note: Conference listed by KIISE. Journal papers appear in IEEE TVCG; its SCIE/SJR status was not checked here, so wos_index is left null.

### Official pages read

- guide_url: https://www.ieeeismar.net/2026/call-for-papers/
- next_year_url: https://www.ieeeismar.net/2027/
- template_url: https://tc.computer.org/vgtc/publications/conference/

### Values and where they come from

- Latest call: Annual. Latest call: ISMAR 2026 (Bari, 2026-10-05 to 10-09; abstract 2026-03-09, paper 2026-03-16, closed). The ISMAR 2027 site (Kobe, 2027-10-11 to 10-15) has no call yet. Unified review: TVCG journal paper (journal series) or ISMAR conference paper. DOIs 10.1109/*.
- Page limit: 9 — 'The submission's main body may be 4-9 pages in length. Total length, including references, should not exceed 11 pages. Review papers can request one additional page for references.'
- Camera-ready: None
- Abstract: None — No abstract word limit stated in the call.
- Anonymous review: True
- Review: Anonymous (double-blind); single review cycle with rebuttal; desk rejection possible at all stages
- Checklist: None — No checklist. Authors agree to the ISMAR 2026 Code of Conduct.
- AI policy: ISMAR 2026: IEEE: 'the use of content generated by artificial intelligence (AI) in an article (including but not limited to text, figures, images, and code) shall be disclosed in the acknowledgments section of any article submitted to an IEEE publication. The AI system used shall be identified, and specific sections of the article that use AI-generated content shall be identified and accompanied by a brief explanation regarding the level at which the AI system was used to generate the content.'
- AI declaration section: Acknowledgments (IEEE policy)
- Supplementary: None
- Dual submission: None
- Deadlines: abstract 2026-03-09; paper 2026-03-16; rebuttal 2026-05-31; final_notification 2026-06-22; camera_ready 2026-07-21
- Template: IEEE Computer Society VGTC conference style (vgtc_conference_latex or vgtc_conference_word .dotx) (https://tc.computer.org/vgtc/publications/conference/)
- Formatting: VGTC conference style: columns 3.33 in, gutter 0.34 in, body 9 pt Times on 10 pt leading, references 8 pt on 9.5 pt leading, paper size 8.5 x 11 in; margins not read (left null).
- Captions: VGTC conference style ('Figure:'/'Table:' with a colon; figure captions below, table captions above). TVCG camera-ready versions use 'Fig. N:'.

### Reference style

- Bundled renderer: `vgtc`. Set 2026-12-18; the research notes below describe the gap it closes. Dropped Kilteni et al. (10.1162/PRES_a_00124): the colon in 'Presence: Teleoperators and Virtual Environments', so it fails the cross-style round-trip test.

- Style: IEEE VGTC (abbrv-doi BibTeX): numbered; renderer: None
- Renderer gap: No match: IEEE VGTC templates use BibTeX abbrv-doi(-hyperref): '[n] A. B. Surname, C. Surname, and D. Surname. Title. Journal, Volume(Issue):first–last, Year. doi: 10.xxxx/...' — spaced initials, ', and' before the last author, Volume(Issue):pages, year last and a plain 'doi: ' prefix; list numbered alphabetically. The cvf renderer reproduces entries whose authors have single initials and no DOI, but it compacts multiple initials ('A. G.' -> 'A.G.') and writes DOIs as 'https://doi.org/...'.
- Examples source: [32] and [46] from arXiv 2610.16277 (FlowAvatar, ISMAR 2026 conference track); [53] from arXiv 2608.05570 (ISMAR 2026, TVCG). Trailing back-reference page numbers removed.

Examples (verbatim):

- [32] K. Kilteni, R. Groten, and M. Slater. The sense of embodiment in virtual reality. Presence: Teleoperators and Virtual Environments, 21(4):373–387, 2012. doi: 10.1162/PRES_a_00124
- [46] A. Mottelson, A. Muresan, K. Hornbæk, and G. Makransky. A systematic review and meta-analysis of the effectiveness of body ownership illusions in virtual reality. ACM Transactions on Computer-Human Interaction, 30(5):1–42, 2023. doi: 10.1145/3590767
- [53] J. Zhang, E. Langbehn, D. Krupke, N. Katzakis, and F. Steinicke. Detection thresholds for rotation and translation gains in 360° video-based telepresence systems. IEEE Transactions on Visualization and Computer Graphics, 24(4):1671–1680, 2018. doi: 10.1109/TVCG.2018.2793679

Crossref checks:

- https://doi.org/10.1162/PRES_a_00124 (api.crossref.org/works/10.1162/PRES_a_00124 returned 200 on 2026-12-18; Crossref: Kilteni, 2012, Presence: Teleoperators and Virtual Environments)
- https://doi.org/10.1145/3590767 (api.crossref.org/works/10.1145/3590767 returned 200 on 2026-12-18; Crossref: Mottelson, 2023, ACM Transactions on Computer-Human Interaction)
- https://doi.org/10.1109/TVCG.2018.2793679 (api.crossref.org/works/10.1109/TVCG.2018.2793679 returned 200 on 2026-12-18; Crossref: Zhang, 2018, IEEE Transactions on Visualization and Computer Graphics)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext` of arXiv copies; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest caption number before References; references = numbered labels (largest of distinct-label count and longest 1..n run), or year-pattern count for unnumbered acmtog lists (approximate).
- Sampled 4 ISMAR 2026 papers (arXiv; 3 TVCG, 1 conference track): 6,561-8,199 words before References (median 7,654), counted from extracted PDF text including captions and table text.
- Sample of 4 ISMAR 2026 papers (arXiv 2607.28583, 2608.05570, 2610.16277, 2610.18183): figures 8-10 (median 9), tables 0-8 (median 2), references 56-74 (median 64.5).
- Proposed: min_body_words 5500, min_figures 6, min_tables 0, min_references 50.

### Open questions

- ismar_2027: ISMAR 2027 call not posted; 2026 deadlines have passed.
- author_guidelines: The separate ISMAR 2026 Author Guidelines page (supplementary material, dual submission, camera-ready) was not read; supplementary and dual_submission left null.
- renderer: VGTC abbrv-doi list format has no exact PaperFactory renderer (see renderer_gap).

## `ieee_vis` — IEEE Visualization and Visual Analytics Conference (IEEE VIS)

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-069, field CS / CGI — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).
- Note: Conference listed by KIISE (as 'VIS'). Full papers appear in IEEE TVCG; its SCIE/SJR status was not checked here, so wos_index is left null.

### Official pages read

- guide_url: https://ieeevis.org/year/2027/info/call-participation/paper-submission-guidelines
- cfp_url: https://ieeevis.org/year/2027/info/call-participation/call-for-participation
- template_url: https://tc.computer.org/vgtc/publications/journal/

### Values and where they come from

- Latest call: Annual. Latest call: IEEE VIS 2027 Full Papers (abstract 2027-03-21, paper 2027-03-31, supplementary 2027-04-07). Full papers appear in IEEE TVCG (journal series). VIS 2028 will be in Seoul. DOIs 10.1109/*.
- Page limit: 9 — 'Paper length may be up to a maximum of nine (9) pages with additional two (2) pages allowed mainly for references'; non-reference content beyond page 9 may be desk-rejected; more than 11 pages needs justification and TVCG approval.
- Camera-ready: None
- Abstract: None — No word limit; the VGTC journal template requires a one-paragraph abstract.
- Anonymous review: False — Single- or double-blind at the authors' choice; double-blind strongly recommended; the second-round revision is single-blind.
- Review: Single- or double-blind (author's choice, double-blind recommended); at least three reviewers; two rounds (conditional acceptance)
- Checklist: None — No checklist. Reviewer expertise descriptors, area selection and one external reviewer volunteer slot per paper; optional past reviews and response letter for resubmissions.
- AI policy: IEEE VIS 2027: 'According to IEEE guidelines, AI tools (such as LLMs) may be used by authors provided it is disclosed.' Editing and grammar use is outside the policy (disclosure optional); AI-generated research contributions and every AI-generated or AI-edited figure or video must be disclosed to reviewers in the supplemental materials (and mentioned in the paper when integral); at publication the acknowledgements should state 'AI was used in the creation of this paper, see the Supplemental materials for more information.'
- AI declaration section: Supplemental materials (review) and Acknowledgments (publication)
- Supplementary: Editable until 2027-04-07 (videos, code, data, protocols); a 'Supplemental Material Index' section with links only goes in the extra 2 pages; appendices may be combined into the main PDF after page 11.
- Dual submission: Original, not previously published or concurrently submitted anywhere, in any language or form; no verbatim reuse of published text; prior VIS posters/workshops may be extended with substantial new material.
- Deadlines: abstract 2027-03-21; paper 2027-03-31; supplementary 2027-04-07
- Template: IEEE VIS TVCG journal track template (tvcg-journal-latex / tvcg-journal-word) (https://tc.computer.org/vgtc/publications/journal/)
- Formatting: VGTC journal style: columns 3.48 in, gutter 0.17 in, body 9 pt Times, title 18 pt Helvetica, paper size 8.5 x 11 in; margins not read (left null).
- Captions: VGTC journal style: figure captions flush left below, numbered 'Fig.#' (colon in the template-built samples, e.g. 'Fig. 1:'); table titles centered above. Sampled arXiv copies vary ('Fig. N.', 'Figure N:') because some were rebuilt in other layouts.

### Reference style

- Bundled renderer: `vgtc`. Set 2026-12-18; the research notes below describe the gap it closes.

- Style: IEEE VGTC (abbrv-doi-hyperref BibTeX): numbered, DOIs required; renderer: None
- Renderer gap: No match: IEEE VGTC templates use BibTeX abbrv-doi(-hyperref): '[n] A. B. Surname, C. Surname, and D. Surname. Title. Journal, Volume(Issue):first–last, Year. doi: 10.xxxx/...' — spaced initials, ', and' before the last author, Volume(Issue):pages, year last and a plain 'doi: ' prefix; list numbered alphabetically. The cvf renderer reproduces entries whose authors have single initials and no DOI, but it compacts multiple initials ('A. G.' -> 'A.G.') and writes DOIs as 'https://doi.org/...'.
- Examples source: [2] and [39] from arXiv 2609.33403 (DataMagic, IEEE VIS 2026); [12] from arXiv 2610.12371 (FeatureZ, IEEE VIS 2026 / TVCG 2027). Trailing back-reference page numbers removed. VIS 2027 requires a hyperlinked DOI for every entry that has one (short DOIs allowed); papers missing many DOIs may be desk-rejected.

Examples (verbatim):

- [2] F. Amini, N. H. Riche, B. Lee, A. Monroy-Hernandez, and P. Irani. Authoring data-driven videos with DataClips. IEEE Trans. Vis. Comput. Graph., 23(1):501–510, 2017. doi: 10.1109/TVCG.2016.2598647
- [39] A. Satyanarayan, D. Moritz, K. Wongsuphasawat, and J. Heer. Vega-Lite: A grammar of interactive graphics. IEEE Trans. Vis. Comput. Graph., 23(1):341–350, 2017. doi: 10.1109/TVCG.2016.2599030
- [12] H. Bhatia, A. G. Gyulassy, V. Lordi, J. E. Pask, V. Pascucci, and P.-T. Bremer. TopoMS: Comprehensive topological exploration for molecular and condensed-matter systems. Journal of Computational Chemistry, 39(16):936–952, 2018. doi: 10.1002/jcc.25181

Crossref checks:

- https://doi.org/10.1109/TVCG.2016.2598647 (api.crossref.org/works/10.1109/TVCG.2016.2598647 returned 200 on 2026-12-18; Crossref: Amini, 2017, IEEE Transactions on Visualization and Computer Graphics)
- https://doi.org/10.1109/TVCG.2016.2599030 (api.crossref.org/works/10.1109/TVCG.2016.2599030 returned 200 on 2026-12-18; Crossref: Satyanarayan, 2017, IEEE Transactions on Visualization and Computer Graphics)
- https://doi.org/10.1002/jcc.25181 (api.crossref.org/works/10.1002/jcc.25181 returned 200 on 2026-12-18; Crossref: Bhatia, 2018, Journal of Computational Chemistry)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext` of arXiv copies; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest caption number before References; references = numbered labels (largest of distinct-label count and longest 1..n run), or year-pattern count for unnumbered acmtog lists (approximate).
- Sampled 4 IEEE VIS 2026 papers (arXiv, TVCG): 7,882-9,779 words before References (median 8,942), counted from extracted PDF text including captions and table text.
- Sample of 4 IEEE VIS 2026 papers (arXiv 2609.33403, 2609.37964, 2610.12371, 2610.34652): figures 2-7 (median 5), tables 2-5 (median 3.5), references 53-77 (median 60).
- Proposed: min_body_words 6500, min_figures 2, min_tables 2, min_references 45.

### Open questions

- anonymous_review: anonymous_review set to false because anonymization is optional; PaperFactory users should still anonymize when choosing double-blind.
- camera_ready: Camera-ready page limit not stated separately (the 9 + 2 page rule describes the post-review sections too).
- renderer: VGTC abbrv-doi list format has no exact PaperFactory renderer (see renderer_gap).
- min_figures: min_figures 2 follows one sampled paper (CAPED) with 2 figures; the other three have 5-7.

## `ubicomp` — ACM International Joint Conference on Pervasive and Ubiquitous Computing (UbiComp) — papers in Proc. ACM IMWUT

Added 2026-12-18; checked 2026-12-18.

### KIISE grade

- S (최우수), list no. 2024-S-062, field CS / CGI — KIISE 2024 우수학술대회 목록 (4th revision, announced 2024-11).
- Official PDF: http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (PDF created 2024-11-20; index page https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400).
- Note: KIISE 2024 note: 상향 (upgraded to S). Papers are published in Proc. ACM IMWUT (journal series); its index status was not checked here, so wos_index is left null.

### Official pages read

- guide_url: https://www.ubicomp.org/ubicomp-iswc-2026/imwut-papers/
- imwut_url: https://dl.acm.org/journal/imwut
- conference_url: https://www.ubicomp.org/ubicomp-iswc-2027/
- deadline_source_url: https://ubicomp.hosting.acm.org/ubicompiswc2025_wp/?p=1597
- formatting_url: https://ubicomp.hosting.acm.org/ubicompiswc2025_wp/?p=1587
- acm_ai_policy_url: https://www.acm.org/publications/policies/new-acm-policy-on-authorship

### Values and where they come from

- Latest call: The UbiComp/ISWC main technical track presents papers published in IMWUT, a journal series with 1 volume and 4 issues a year (March, June, September, December); UbiComp/ISWC 2026 (Shanghai) presented IMWUT 2025 Issue 4 and 2026 Issues 1-3. UbiComp/ISWC 2027 is in Seoul, 2027-10-03 to 10-07. Submission goes to the IMWUT journal system (dl.acm.org/journal/imwut), not to the conference. DOIs 10.1145/*.
- Page limit: None — No IMWUT page limit could be confirmed. Sampled IMWUT 2026 papers run 31-46 pages in the single-column layout including references and appendices.
- Camera-ready: None
- Abstract: None — Not confirmed (IMWUT author guidelines not readable on the checked date).
- Anonymous review: True — Not confirmed: set to true only because the schema requires a boolean and anonymizing is the safe default; the IMWUT guidelines were not readable. UbiComp/ISWC conference tracks (not IMWUT) use acmart 'anonymous'.
- Review: None
- Checklist: None — No checklist found; IMWUT review rules not readable.
- AI policy: Generative AI use must follow the ACM Policy on Authorship (disclose use of generative AI tools in the acknowledgments or elsewhere in the work; AI tools cannot be authors). (ACM-wide policy; no IMWUT-specific text was readable.)
- AI declaration section: Acknowledgments (ACM policy)
- Supplementary: None
- Dual submission: None
- Deadlines: imwut_quarterly February 1, May 1, November 1 (as stated in the UbiComp/ISWC 2025 ISWC Author's Guide; not confirmed on an IMWUT page)
- Template: ACM acmart (journal format, acmsmall) for IMWUT; conference tracks other than IMWUT use sigconf (https://www.acm.org/publications/proceedings-template)
- Formatting: margins: set by acmart, not read; PaperFactory default (as for kdd); line_spacing: single-spaced template class; not stated as a rule; font: Linux Libertine/Biolinum (acmart; fonts embedded in the sampled PDFs); layout and page size from the sampled IMWUT PDFs (612 x 792 pt, single column); acmsmall not confirmed from an IMWUT page; font_size: not stated
- Captions: 'Fig. N.'/'Table N.' in all sampled IMWUT 2026 papers (acmart journal format). Positions per acmart convention.

### Reference style

- Bundled renderer: `acm`. Dropped Harper and Konstan 2015 (10.1145/2827872): the journal name as printed (lower case) does not survive the other renderers, so it fails the cross-style round-trip test. Dropped Whittle 1996 (10.1016/0167-9457(96)00006-1): the journal name as printed (lower case) does not survive the other renderers, so it fails the cross-style round-trip test.

- Style: ACM-Reference-Format (acmart): numbered; renderer: acm
- Examples source: [22] and [39] from arXiv 2608.03152 (IMWUT 10(3), Article 166); [51] from arXiv 2611.08795 (MotionDecipher, IMWUT 10(4), Article 245). The acm renderer reproduces them verbatim; entries printed with 'doi:10.xxxx/...' render with 'https://doi.org/' instead. UbiComp/ISWC 2025 formatting page: 'UbiComp/ISWC publications use the "ACM-Reference-Format" numbered bibliography style.'

Examples (verbatim):

- [22] F Maxwell Harper and Joseph A Konstan. 2015. The movielens datasets: History and context. Acm transactions on interactive intelligent systems (tiis) 5, 4 (2015), 1–19.
- [51] Michael W Whittle. 1996. Clinical gait analysis: A review. Human movement science 15, 3 (1996), 369–387.
- [39] Chris Stone, Rosie Essery, Joe Matthews, Felix Naughton, Marcus Munafo, Angela Attwood, and Andy Skinner. 2024. Presenting and evaluating a smartwatch-based intervention for smoking relapse (StopWatch): feasibility and acceptability study. JMIR Formative Research 8 (2024), e56999.

Crossref checks:

- https://doi.org/10.1145/2827872 (api.crossref.org/works/10.1145/2827872 returned 200 on 2026-12-18; Crossref: Harper, 2015, ACM Transactions on Interactive Intelligent Systems)
- https://doi.org/10.1016/0167-9457(96)00006-1 (api.crossref.org/works/10.1016/0167-9457(96)00006-1 returned 200 on 2026-12-18; Crossref: Whittle, 1996, Human Movement Science)
- https://doi.org/10.2196/56999 (api.crossref.org/works/10.2196/56999 returned 200 on 2026-12-18; Crossref: Stone, 2024, JMIR Formative Research)

### Accepted-paper statistics (min_* values)

- Method: `pdftotext` of arXiv copies; words = alphabetic tokens before the References heading (includes title, abstract, captions and table text, so prose is lower); figures/tables = highest caption number before References; references = numbered labels (largest of distinct-label count and longest 1..n run), or year-pattern count for unnumbered acmtog lists (approximate).
- Sampled 4 IMWUT 2026 papers (arXiv, Vol. 10 Issues 3-4): 9,931-12,685 words before References (median 11,794), counted from extracted PDF text including captions and table text.
- Sample of 4 IMWUT 2026 papers (arXiv 2608.03152, 2610.24389, 2611.08795, 2612.08917): figures 1-33 (median 15; the 1-figure paper is an interview study), tables 0-5 (median 2), references 49-77 (median 71.5).
- Proposed: min_body_words 8000, min_figures 1, min_tables 0, min_references 45.

### Open questions

- imwut_guidelines: dl.acm.org (IMWUT author guidelines) returned a Cloudflare 403 to both curl and WebFetch; page limit, anonymity, abstract limit, template option and supplementary rules are unconfirmed.
- deadlines: IMWUT deadlines (Feb 1, May 1, Nov 1) come from a UbiComp/ISWC 2025 page, not from IMWUT; an older page listed four deadlines (Feb/May/Aug/Nov 15).
- anonymous_review: anonymous_review set to true without confirmation (schema requires a boolean); confirm IMWUT anonymization rules.
- acm_policy_text: ACM authorship policy wording not re-read (acm.org blocked).

## KIISE list of excellent SW conferences (`indexing.kiise_grade`)

Added 2026-12-18. `indexing.kiise_grade` ("S" or "A") with `kiise_source`, `kiise_no` and
`kiise_field` comes from 한국정보과학회 (KIISE) "SW분야 우수학술대회 목록 2024" (4th list,
announced November 2024; PDF created 2024-11-20):
http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (index page
https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400). The list
has 216 venues, 73 of grade S and 143 of grade A; KIISE's history page listed no later
revision on 2026-12-18. All 73 S-grade venues are bundled: `aaai` (2024-S-001), `cvpr`
(2024-S-011), `eccv` (2024-S-013), `iccv` (2024-S-020), `iclr` (2024-S-024), `icml`
(2024-S-025; the PDF prints "IEEE International Conference on Machine Learning"), `kdd`
(2024-S-032) and `neurips` (2024-S-040) since the first conference change, and the other 65
(added 2026-12-18, sections above, each with its `kiise_no`). `usenix_atc` keeps the KIISE
entry for USENIX ATC, which ended after 2025; the guideline follows the ACM SIGOPS ATC 2026
call until KIISE revises the list. ISSCC, VLSI and IEDM are not on the list (it covers
software venues); their guidelines record Google Scholar Metrics instead. `paperfactory
journals --kiise S` lists the S-grade venues.

Venues that do not accept text written by generative AI (`ismb`, `osdi`, `nsdi`, `fast`,
`usenix_atc`) set `submission_notes.ai_text_prohibited: true` with the rule in
`ai_text_rule`; `check_paper` then fails the critical `ai_text_policy` check unless the
paper sets `text_authorship: "human"`. UIST 2026 only asks authors to "avoid generating
content using AI agents", so `uist` is not flagged.

## Not covered: figure requirements (audit item gdl-12)

Line-art resolution, file formats and figure widths are still not enforced by
`figure_utils`. This change corrected only values with a source: MDPI (600 dpi;
PNG/JPEG/TIFF) and ASCE (BMP/EPS/PDF/PS/TIFF).

## LaTeX classes, page counts and accepted file types (`formatting.latex`, `submission_formats`)

Added 2026-12-29. No new venue rule was researched: the values restate texts recorded above.

- **`formatting.latex`** (61 conferences) repeats the class and options of
  `submission_notes.latex_template` and `formatting.template` (35 `acmart`, 11 `IEEEtran`, 5
  `llncs`, 10 `article` with a style file). `review` options are the ones the call names;
  where it names none, `anonymous` only (acmart's own switch). `journal` is acmart's code of
  the proceedings series named in the venue's section (PACMPL, PACMSE, PACMNET, PACMMOD,
  POMACS, IMWUT, TOG). ISCA and MICRO `preamble` lines are copied from their template
  `main.tex`; the ones of SOSP and ATC from their calls; `\pagestyle{plain}` from the page
  number rules of HPCA, CRYPTO and EUROCRYPT.
- **Style files**, downloaded 2026-12-29 from the address in `download` and compiled with an
  export without errors: `acl.sty`, `cvpr.sty` (2027), `neurips_2026.sty`,
  `iclr2027_conference.sty`, `usenix.sty` (USENIX Security 2027), `usenix-2020-09.sty`,
  `eccv.sty` (2026). They are not bundled (licences, yearly changes). `text_block_in` (text
  width, height and column gap in inches) was read from the files (CVPR 6.875 x 8.875,
  gap 0.3125; NeurIPS and ICLR 5.5 x 9), from the USENIX call (7 x 9; gap 0.33 as in the
  file) and from the ACLPUB rules (16 x 24.7 cm on A4, gap 0.6 cm).
- **No class block:** ICML, AAAI, LICS, SoCG, IEEE VR, ISMAR, IEEE VIS (own front-matter
  macros, not implemented), ICCV and SODA (style files not read), FOCS, STOC, ISSCC, IEDM and
  VLSI (no LaTeX template recorded). ISMB's `oup-authoring-template` is in TeX Live but needs
  `algorithm.sty` and `algpseudocode.sty` (texlive-science), so it did not compile with the
  packages of the PaperFactory CI and keeps the `article` export.
- **`page_limit_includes_references`** (`icdm`, `infocom`, `ismb`, `iedm`, `vlsi_symp`) follows the
  quoted `page_limit_note` of each. INFOCOM's further rule (page 10 holds only references) is
  not checked.
- **Page estimate**, calibrated 2026-12-29 (PaperFactory, not a venue rule): words per page =
  density x text area / font size, with 146 (acmart), 137 (IEEEtran), 133 (llncs) and 132
  (article) words·pt/in², plus the printed area of figures and tables. Against 122 compiled
  exports of the two bundled demos (page on which the text ends, less half a page) the mean
  error is 0.52 and 0.42 page (before: 2.70 and 3.08), and no estimate is more than half a page
  above the compiled count; against 14 accepted papers (arXiv
  sources, FSE, ISSTA, SIGIR, ICSE, ISCA, INFOCOM, SIGCOMM) it is 1.2 pages.
- **`submission_formats`** (27 venues) lists the file types in the order of the recorded
  text; `submission_formats_note` quotes it where it is not `file_format`. LaTeX only:
  NeurIPS, USENIX Security, CRYPTO, EUROCRYPT, POPL ("Word not supported"). No LaTeX: ACI SJ,
  the six Techno-Press journals, ECAM, Building Simulation ("Word preferred") and the
  thirteen Korean-language journals; JKSMI and KOSHAM name only an HWP template, so the Word
  export is a step towards it. Venues whose text names no file type have no entry.

## Indexing: Web of Science, KCI and SJR (all journals)

Added 2026-12-16. Each guideline's optional `indexing` block records where the journal is
indexed, with a source link per field; `paperfactory journals --q1 --index SCI+SCIE` lists
the journals that meet an "SCI(E) and SJR Q1" requirement.

- **SJR.** scimagojr.com refuses automated requests (HTTP 403), so the SJR 2025 values
  (Scopus data as of March 2026) were read from the SCImago journal pages as served by a
  search engine. Only the categories shown were recorded; `best_quartile` is the best of
  them. Fifteen of the original English journals are Q1, and so are the eighteen journals
  added on 2026-12-16 (four ASCE, fourteen Elsevier; values in their sections above); KSCE J. Civ. Eng., Steel Compos. Struct.,
  Struct. Eng. Mech., Wind Struct., Comput. Concr. and Smart Struct. Syst. are Q2 and Int. J.
  Steel Struct. and Earthq. Struct. are Q3. Of the Korean-language
  journals only 한국콘크리트학회 논문집 (Q4) and 대한건축학회논문집 (Q3; Q4 in Civil and Building)
  have an SJR entry.
- **Web of Science.** The Clarivate Master Journal List needs a login, so SCIE coverage
  comes from the publisher's indexing page (Springer: IJCSM, IJSS, KSCE JCE before 2025;
  MDPI: Buildings since 2020) or from sites that copy Web of Science data (wos-journal.info,
  Peeref). No source used the legacy label "SCI".
- **KCI.** Read from each journal's kci.go.kr citation page: 대한토목학회논문집 and
  대한건축학회논문집 우수등재, the other nine 등재. 한국도로학회논문집 and
  한국터널지하공간학회 논문집 (등재) were read from the societies' own pages.
- **Open questions:** the SJR values are second-hand; re-check them on scimagojr.com, and
  the SCIE status on the Master Journal List, before relying on them for funding rules.
