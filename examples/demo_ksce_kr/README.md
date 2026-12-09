# Demo: Korean-Language Manuscript for 대한토목학회논문집 (`ksce_kr`)

This example writes the seismic damage-state benchmark of
[`demo_seismic_dl`](../demo_seismic_dl/README.md) as a **Korean-language paper** for
대한토목학회논문집 (KSCE Journal of Civil and Environmental Engineering Research) and takes
it through the full Step 5 gate.

**Target journal:** 대한토목학회논문집 (`ksce_kr`, alias `jksce`): Korean body; English
title, abstract, keywords, tables, figure captions and references; author-date citations
with an alphabetical reference list.

## Run

From the repository root (the seismic demo's figures must exist; run
`examples/demo_seismic_dl/generate_paper.py` first if `figures/` is missing):

```bash
python examples/demo_ksce_kr/build_paper.py
```

```bash
python cli.py finalize -p examples/demo_ksce_kr/paper/paper_content.json -j ksce_kr --online --format docx pdf
```

`finalize --online` checks the manuscript, verifies all 22 references on Crossref, runs the
citation check, the submission checklist and the pre-review, and only then writes the Word
and PDF files, the cover letter and `submission_report.md` ("Ready to submit: YES").

## What it generates

| Output | Path |
|--------|------|
| Korean manuscript as JSON (bilingual front matter) | `paper/paper_content.json` |
| Word and PDF manuscript (Korean title, abstract and 핵심용어, then the English block) | `paper/seismic_damage_ksce_kr.docx`, `paper/seismic_damage_ksce_kr.pdf` |
| Quality report (`check_paper`) | `quality_report.json` |

The PDF embeds a Korean TrueType font when one is installed (Nanum, Noto KR, Un, Baekmuk,
Malgun Gothic, AppleMyungjo, or `PAPERFACTORY_KOREAN_FONT=<.ttf>`).

## How the journal's rules are met

| Rule (from `guidelines/ksce_kr.json`) | In this manuscript |
|---------------------------------------|--------------------|
| English abstract of at most 250 words (`abstract_language: "en"`) | `abstract_en`, 210 words; the Korean `abstract` is not counted |
| Body of at least 2,500 eojeol (`min_body_words`) | about 2,600 eojeol in four numbered chapters (`1. 서 론` ... `4. 결 론`) |
| Up to 5 keywords, in English and Korean | `keywords_en` and `keywords` (핵심용어), 5 each |
| Tables, figure captions and references in English (`english_elements`) | reused from the English demo; no Hangul in them |
| KSCE author-date references, alphabetical | generated with `ref-from-doi <DOI> -j ksce_kr` from Crossref and sorted by `format_references(..., "ksce_kr")` (same-author, same-year works become 2023a/2023b) |
| Citations as published: `Kim et al. (2024)`, `(Kim et al., 2024)` | Korean particles follow the parenthesis: `Xie et al. (2020)은` |

## Notes

- Every number in the text is read from the seismic demo's `analysis_results.json` or
  quoted from its manuscript; the Korean text adds no new results.
- The demo exposed and fixed three issues in PaperFactory: letter-spaced Korean headings
  (`서 론`, `결 론`) were not recognised as Introduction/Conclusions; `ref-from-doi` used
  the online-first year instead of the issue year (Vamvatsikos and Cornell, 2002, came out
  as 2001); and the cover letter ignored the English title and abstract of a Korean
  manuscript.
- The data and labels are synthetic, so the accuracies are not field-validated predictions
  (see Section 3.8 of the manuscript).
