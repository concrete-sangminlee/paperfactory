# Guideline sources

Where each value in `guidelines/*.json` comes from, checked **2026-12-02**. Change a
value only with a source, and record it here. If something can't be verified, leave
the data as it is and list it under *Open questions*.

Each bundled journal stores its guide URL, audit date and applicable open questions in
`rule_sources`. Rules with excerpt evidence or a CSL mapping identify those sources in
the CLI, web checklist and final report. On 2026-12-03 the dependent CSL files for
JWEIA and Engineering Structures were checked again and mapped to Elsevier Harvard and
Elsevier Vancouver respectively. The journal-guide audit date remains 2026-12-02.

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

## Conference venues (added 2026-12-18)

Eleven conferences are bundled with `venue_type: "conference"` (journals default to
`"journal"`). Conference guidelines may set `manuscript_structure.page_limit` (with
`page_limit_note`), `min_body_words`, `min_figures`, `min_tables`, `min_references` and
`anonymous_review`; the critical minimum gates read these through `min_body_words()`,
`min_figures()`, `min_tables()` and `min_references()` in `utils/quality_checker.py`
(journals keep 6,000 words, 6 figures, 3 tables and 15 references). The minimums are
PaperFactory's floors derived from samples of accepted papers (each section says which),
not conference rules, except ISSCC's seven figures. `page_limit` is a warning that uses
the same rough single-spaced estimate as the EESD page check; it over-counts two-column
templates. `anonymous_review` adds a checklist reminder to submit a copy without author
names, affiliations, acknowledgments and funding. A mandatory checklist
(`submission_notes.checklist`: NeurIPS Paper Checklist, AAAI Reproducibility Checklist)
is an advisory checklist item, met when a section with that name exists. Mandatory LLM
statements (CVPR LLM Usage Statement, ICLR AI use statement) and the ACM authorship policy
(KDD) are stored as `submission_notes.ai_policy`, so the generative-AI declaration is a
critical check there; the ISSCC, VLSI and IEDM guidelines store the IEEE disclosure policy
as `submission_notes.ai_declaration`. Other statements (ICML Impact Statement, ICLR
Ethics and Reproducibility statements) are `submission_notes` advice. PaperFactory's LaTeX
export keeps the generic `article` class for conferences; `submission_notes.latex_template`
names the venue template to move the content into. The Word export needs a page size,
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

Added 2026-12-18; checked 2026-12-18.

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

## KIISE list of excellent SW conferences (`indexing.kiise_grade`)

Added 2026-12-18. `indexing.kiise_grade` ("S" or "A") with `kiise_source`, `kiise_no` and
`kiise_field` comes from 한국정보과학회 (KIISE) "SW분야 우수학술대회 목록 2024" (4th list,
announced November 2024; PDF created 2024-11-20):
http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf (index page
https://www.kiise.or.kr/academy/main/getContent.fa?content_no=73&MENU_ID=130400). The list
has 216 venues, 73 of grade S and 143 of grade A; KIISE's history page listed no later
revision on 2026-12-18. Bundled S-grade venues: `aaai` (2024-S-001), `cvpr` (2024-S-011),
`eccv` (2024-S-013), `iccv` (2024-S-020), `iclr` (2024-S-024), `icml` (2024-S-025; the PDF
prints "IEEE International Conference on Machine Learning"), `kdd` (2024-S-032) and
`neurips` (2024-S-040). ISSCC, VLSI and IEDM are not on the list (it covers software
venues); their guidelines record Google Scholar Metrics instead. `paperfactory journals
--kiise S` lists the S-grade venues.

## Not covered: figure requirements (audit item gdl-12)

Line-art resolution, file formats and figure widths are still not enforced by
`figure_utils`. This change corrected only values with a source: MDPI (600 dpi;
PNG/JPEG/TIFF) and ASCE (BMP/EPS/PDF/PS/TIFF).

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
