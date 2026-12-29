# PaperFactory user guide

[Project overview](../README.md) · [한국어 시작 안내](../README.ko.md)

Run the commands in this guide from the repository root unless a command changes directories.

## How It Works

```mermaid
flowchart LR
    A["**You**\nTopic + Journal"] --> B

    subgraph PaperFactory["PaperFactory Pipeline"]
        direction LR
        B["Step 1\nLiterature\nReview"] --> C["Step 2\nResearch\nDesign"]
        C --> D["Step 3\nCode\nExecution"]
        D --> E["Step 4\nResult\nAnalysis"]
        E --> F["Step 5\nPaper\nWriting"]
    end

    F --> G["**.docx / .tex**\nJournal-formatted\nManuscript"]

    style A fill:#4A90D9,color:#fff,stroke:none
    style G fill:#2ECC71,color:#fff,stroke:none
    style B fill:#E8F4FD,stroke:#4A90D9
    style C fill:#E8F4FD,stroke:#4A90D9
    style D fill:#E8F4FD,stroke:#4A90D9
    style E fill:#E8F4FD,stroke:#4A90D9
    style F fill:#E8F4FD,stroke:#4A90D9
```

Each step runs inside Claude Code using native tools:

| Step | What Happens | Tools Used |
|:----:|:-------------|:-----------|
| **1** | Searches Google Scholar, ScienceDirect for real papers. Collects 15+ references with DOIs. Identifies research gaps. | `WebSearch` `WebFetch` |
| **2** | Designs hypothesis, methodology, experiment plan. Plans 6+ figures and 3+ tables. Checks journal scope fit. | `Read` (guidelines JSON) |
| **3** | Writes Python code, executes it, auto-debugs errors (up to 5 retries). Generates publication-quality figures. | `Bash` `Write` |
| **4** | Statistical interpretation (p-values with effect sizes and CIs, multiple-comparison correction, CV-aware model comparison), comparison with prior work, honest limitations. Drafts Results & Discussion. | `Read` (outputs) `utils/stats_utils.py` |
| **5** | Assembles full manuscript per journal guidelines. Validates references. Exports Word (default) or LaTeX. | `utils/` |

> **Human-in-the-loop**: After each step, you review the output and can request changes before proceeding.

---

## Supported Journals

<table>
<tr>
<td>

| Journal | Key | Field |
|:--------|:----|:------|
| ASCE J. Structural Engineering | `asce_jse` | Structural |
| ACI Structural Journal | `aci_sj` | Concrete |
| J. Wind Eng. & Ind. Aerodynamics | `jweia` | Wind |
| J. Building Engineering | `jbe` | Building |
| Engineering Structures | `eng_structures` | Structural |

</td>
<td>

| Journal | Key | Field |
|:--------|:----|:------|
| Earthquake Eng. & Struct. Dynamics | `eesd` | Seismic |
| Thin-Walled Structures | `thin_walled` | Structural |
| Cement & Concrete Composites | `cem_con_comp` | Concrete |
| Computers & Structures | `comput_struct` | Computational |
| Automation in Construction | `autom_constr` | AI + Construction |

</td>
</tr>
<tr>
<td>

| Journal | Key | Field |
|:--------|:----|:------|
| Structural Safety | `struct_safety` | Reliability |
| Construction & Building Materials | `const_build_mat` | Materials |
| J. Constructional Steel Research | `steel_comp_struct` | Steel |

</td>
<td>

| Journal | Key | Field |
|:--------|:----|:------|
| KSCE J. Civil Engineering | `ksce_jce` | General (English; Elsevier since 2025) |
| 대한토목학회논문집 (KSCE J. Civ. Environ. Eng. Res.) | `ksce_kr` | General (Korean body, English abstract) |
| 한국콘크리트학회 논문집 (J. Korea Concr. Inst.) | `jkci` | Concrete (Korean body, English abstract) |
| 한국강구조학회 논문집 (J. Korean Soc. Steel Constr.) | `jkssc` | Steel (Korean body, English abstract) |
| 한국지진공학회 논문집 (J. Earthq. Eng. Soc. Korea) | `jeesk` | Earthquake (Korean body, English abstract) |
| 대한건축학회논문집 (J. Archit. Inst. Korea) | `jaik` | Architecture (Korean body, English abstract) |
| 한국구조물진단유지관리공학회 논문집 (J. Korea Inst. Struct. Maint. Insp.) | `jksmi` | Maintenance and inspection (Korean body, English abstract) |
| 한국전산구조공학회 논문집 (J. Comput. Struct. Eng. Inst. Korea) | `jcoseik` | Computational structures (Korean body, English abstract) |
| 한국건축시공학회지 (J. Korea Inst. Build. Constr.) | `jkibc` | Building construction (Korean body, English abstract) |
| 한국방재학회논문집 (J. Korean Soc. Hazard Mitig.) | `jkosham` | Hazard mitigation (Korean body, English abstract) |
| 한국건설관리학회 논문집 (Korean J. Constr. Eng. Manag.) | `kjcem` | Construction management (Korean body, English abstract) |
| 한국풍공학회지 (J. Wind Eng. Inst. Korea) | `jweik` | Wind engineering (Korean body, English abstract) |
| 한국도로학회논문집 (Int. J. Highw. Eng.) | `ijhe` | Highway engineering (Korean body, English abstract) |
| 한국터널지하공간학회 논문집 (J. Korean Tunn. Undergr. Sp. Assoc.) | `jktua` | Tunnelling and underground space (Korean body, English abstract) |
| Buildings (MDPI) | `buildings_mdpi` | Open Access |
| Int. J. Concrete Structures and Materials (Korea Concrete Institute, SCIE) | `ijcsm` | Concrete structures and materials (open access) |
| Int. J. Steel Structures (Korean Society of Steel Construction, SCIE) | `ijss` | Steel structures |
| Steel and Composite Structures (Techno-Press, SCIE) | `scs` | Steel and composite structures |
| Structural Engineering and Mechanics (Techno-Press, SCIE) | `sem` | Structural engineering and mechanics |
| Wind and Structures (Techno-Press, SCIE) | `was` | Wind engineering |
| Computers and Concrete (Techno-Press, SCIE) | `cac` | Computational concrete mechanics |
| Earthquakes and Structures (Techno-Press, SCIE) | `eas` | Earthquake engineering |
| Smart Structures and Systems (Techno-Press, SCIE) | `sss` | Smart structures and structural health monitoring |
| Journal of Bridge Engineering (ASCE) | `asce_jbe` | Bridge engineering |
| Journal of Materials in Civil Engineering (ASCE) | `asce_jmce` | Civil engineering materials |
| Journal of Construction Engineering and Management (ASCE) | `asce_jcem` | Construction engineering and management |
| Journal of Computing in Civil Engineering (ASCE) | `asce_jcce` | Computing in civil engineering |
| Cement and Concrete Research (Elsevier) | `cem_con_res` | Cement and concrete science |
| Composite Structures (Elsevier) | `compos_struct` | Composite structures |
| Structures (Elsevier) | `structures` | Structural engineering |
| Soil Dynamics and Earthquake Engineering (Elsevier) | `soil_dyn_earthq` | Soil dynamics and earthquake engineering |
| Energy and Buildings (Elsevier) | `energy_build` | Building energy |
| Building and Environment (Elsevier) | `build_environ` | Building environment and indoor quality |
| Composites Part B: Engineering (Elsevier) | `compos_part_b` | Composite materials and structures |
| Mechanical Systems and Signal Processing (Elsevier) | `mech_syst_signal_pr` | Vibration, monitoring and signal processing |
| Advanced Engineering Informatics (Elsevier) | `adv_eng_inform` | Engineering informatics and knowledge |
| Tunnelling and Underground Space Technology (Elsevier) | `tunn_undergr_space` | Tunnels and underground space |
| Reliability Engineering & System Safety (Elsevier) | `reliab_eng_syst_saf` | Reliability and system safety |
| Probabilistic Engineering Mechanics (Elsevier) | `probab_eng_mech` | Probabilistic mechanics |
| Sustainable Cities and Society (Elsevier) | `sustain_cities_soc` | Sustainable cities and buildings |
| Journal of Fluids and Structures (Elsevier) | `j_fluids_struct` | Fluid-structure interaction |
| Computer-Aided Civil and Infrastructure Engineering (Elsevier) | `cacaie` | Computing and AI in civil engineering |
| Structural Control and Health Monitoring (Wiley) | `struct_control_hm` | Structural control and health monitoring |
| Structural Health Monitoring (SAGE) | `struct_health_monit` | Structural health monitoring |
| Earthquake Spectra (Wiley/EERI) | `earthq_spectra` | Earthquake engineering |
| Bulletin of Earthquake Engineering (Springer Nature) | `bull_earthq_eng` | Earthquake engineering |
| Materials and Structures (Springer Nature/RILEM) | `mater_struct` | Construction materials |
| Building Simulation (Tsinghua/Springer) | `build_simul` | Building performance simulation |
| Engineering, Construction and Architectural Management (Emerald) | `ecam` | Construction management |
| IEEE Int. Solid-State Circuits Conference (conference) | `isscc` | Integrated circuits |
| Symposium on VLSI Technology and Circuits (conference) | `vlsi_symp` | Semiconductor devices and circuits |
| IEEE Int. Electron Devices Meeting (conference) | `iedm` | Electron devices |
| CVPR (conference, KIISE S) | `cvpr` | Computer vision |
| ICCV (conference, KIISE S) | `iccv` | Computer vision |
| ECCV (conference, KIISE S) | `eccv` | Computer vision |
| NeurIPS (conference, KIISE S) | `neurips` | Machine learning |
| ICML (conference, KIISE S) | `icml` | Machine learning |
| ICLR (conference, KIISE S) | `iclr` | Machine learning |
| AAAI (conference, KIISE S) | `aaai` | Artificial intelligence |
| KDD (conference, KIISE S) | `kdd` | Data mining |

</td>
</tr>
</table>

### Conference venues

Seventy-six conferences are bundled with `venue_type: "conference"`: ISSCC, VLSI and IEDM
(IEEE) and all 73 KIISE S-grade software venues: CVPR, ICCV, ECCV, NeurIPS, ICML, ICLR,
AAAI and KDD, and ACL, EMNLP, NAACL, ISMB, MICCAI, ICFP, OOPSLA, POPL, PLDI, CAV, LICS,
FOCS, STOC, SODA, SoCG, PODC, CRYPTO, EUROCRYPT, CCS, NDSS, IEEE S&P (`sp`), USENIX
Security, ASE, FSE, ICSE, ISSTA, OSDI, NSDI, FAST, ATC (`usenix_atc`, following the ACM
SIGOPS ATC 2026 call after USENIX ATC ended in 2025), SOSP, EuroSys, SIGMETRICS, ASPLOS,
HPCA, ISCA, MICRO, PACT, DAC, SC, PPoPP, RTAS, RTSS, CoNEXT, INFOCOM, MobiCom, MobiSys,
SIGCOMM, ICDE, SIGMOD, PODS, VLDB, ICDM, CIKM, SIGIR, WSDM, WWW, CHI, UIST, SIGGRAPH,
SIGGRAPH Asia, IEEE VR, ISMAR, IEEE VIS and UbiComp. Their guidelines set the critical minimums per venue (`min_body_words`,
`min_figures`, `min_tables`, `min_references` in `manuscript_structure`; for example ISSCC
1,300 words, 7 figures, 0 tables and 8 references, NeurIPS 3,500 words, 3 figures, 2
tables and 30 references); journals keep 6,000 words, 6 figures, 3 tables and 15
references. `page_limit` adds a rough page-count warning, `anonymous_review` a checklist
reminder to remove author names, affiliations, acknowledgments and funding from the review
copy (`--blind` writes one), and `submission_notes.checklist` (NeurIPS Paper Checklist, AAAI Reproducibility
Checklist) a checklist item. CVPR's LLM Usage Statement, ICLR's AI use statement, ICML's AI Disclosure Statement (from 2027) and the
ACM and IEEE disclosure policies make the generative-AI declaration a critical check.
Venues that do not accept text written by generative AI (ISMB, OSDI, NSDI, FAST, ATC) set
`submission_notes.ai_text_prohibited: true` and quote the rule in `ai_text_rule`; the
critical `ai_text_policy` check fails until the authors have written the text themselves
and set `paper_content["text_authorship"] = "human"`.

Guidelines may also set `mandatory_sections` and `mandatory_statements` (critical when missing),
`char_limit`, `abstract_char_limit`, `korean_abstract_max_chars`, `korean_abstract_words` and
`language`. A custom guideline without `language` gives a warning, not a failure, for a
manuscript in Korean.

A standard, book, report, thesis, web page or proceedings paper may have no DOI. After you have
checked the source yourself, put the reference text, or a part of it that occurs only once, in
`paper_content["manually_verified_references"]`. `finalize --online` and `verify-refs --strict`
then accept it and name it as confirmed by hand. Journal articles cannot be confirmed this way.

References use the renderers `ieee` (ISSCC, VLSI, IEDM; title-less entries for VLSI and
IEDM), `ieeetran` (every author, `, and` before the last: NDSS, S&P, ASE, ICSE, HPCA,
MICRO, RTAS, RTSS, INFOCOM, ICDE, ICDM), `cvf` (CVPR, ICCV, NeurIPS, SODA, USENIX
Security, OSDI, NSDI, FAST), `iclr`, `icml`, `lncs` (ECCV, MICCAI, CAV, CRYPTO, EUROCRYPT;
`(2023). https://doi.org/...`), `aaai`, `acm` (KDD and the other ACM venues; PACMPL's
POPL, PLDI, OOPSLA and ICFP add `references.renderer_options`
`{"doi_format": "doi:{doi}", "month": true}` for `(Oct. 1979)` and `doi:10...`),
`acmtog` (unnumbered ACM, SIGGRAPH and SIGGRAPH Asia), `acl` (ACL Anthology, year after
the authors), `lipics` (LICS, SoCG: bare number label, `doi:X.`), `alpha` (FOCS, STOC:
`[BDS22]` labels), `vgtc` (IEEE VR, ISMAR, IEEE VIS: `doi: 10...`) and `oup` (ISMB,
Bioinformatics author-year).
The LaTeX export uses the class of the venue; see
[LaTeX classes and page limits](#latex-classes-and-page-limits).
`paperfactory journals --kiise S` lists the KIISE S-grade venues
(`indexing.kiise_grade`; source in [`guidelines/SOURCES.md`](../guidelines/SOURCES.md)).

Each journal has a detailed JSON guideline file in `guidelines/` covering: manuscript structure (including the required declarations), formatting (font, spacing, margins), citation style, figure/table rules, and submission requirements. Where each value comes from (official guide for authors, date checked, open questions) is recorded in [`guidelines/SOURCES.md`](../guidelines/SOURCES.md). Forty-nine journals publish in English. Eighteen SJR Q1 SCIE journals reuse an existing house style: the ASCE journals `asce_jbe`, `asce_jmce`, `asce_jcem` and `asce_jcce` follow `asce_jse` (ASCE author-date, AI use disclosed), and the Elsevier journals `cem_con_res`, `energy_build` and `build_environ` (numbered with titles) `mech_syst_signal_pr`, `adv_eng_inform` and `probab_eng_mech` (numbered with titles), `compos_struct`, `structures`, `soil_dyn_earthq`, `compos_part_b` and `reliab_eng_syst_saf` (Vancouver), `tunn_undergr_space` and `j_fluids_struct` (Elsevier Harvard) and `sustain_cities_soc` (APA 7) follow the shared Elsevier policies; `reliab_eng_syst_saf` limits the abstract to 200 words; `energy_build` requires a graphical abstract, `compos_struct` bans AI artwork and `soil_dyn_earthq`, `energy_build` and `build_environ` require highlights. `scs` and `sem` (Techno-Press, SCIE) follow the 2026 Techno-Press guide: 100-250-word abstract, 5-10 keywords and references numbered in order of appearance without quotation marks or italics (`[1] Mojtabaei, S.M., Becque, J., Hajirasouliha, I. (2021). Title. Journal of Structural Engineering, 147(4), 04021013. https://doi.org/....`); Crossref holds no metadata for their DOIs after 2017, so `verify-refs` asks for a manual check. Four more Techno-Press SCIE journals use the same guide and renderer: `was` (Wind and Structures, published with the Wind Engineering Institute of Korea), `cac` (Computers and Concrete), `eas` (Earthquakes and Structures) and `sss` (Smart Structures and Systems). Eight more SJR Q1 SCIE journals have their own reference renderers (title capitalisation is kept as given, not converted): `cacaie` (Elsevier from 2026, APA 7 with bare article numbers), `bull_earthq_eng` and `mater_struct` (Springer Basic, author-date and numbered: `Kim S, Lee J-H (2022) Title. Eng Struct 258(4):1291–1318. https://doi.org/...`), `build_simul` (`Kim S, Lee J-H, Park C, et al. (2022). Title. Engineering Structures, 258: 1291–1318.`), `ecam` (Emerald Harvard: `Kim, S. and Lee, J.-H. (2022), “Title”, Journal, Vol. 258 No. 4, pp. 1-10, doi: ...`), `struct_control_hm` (Chicago numbered: `[1] S. Kim and J.-H. Lee, “Title,” Journal 258, no. 4 (2022): 1291–1318.`), `struct_health_monit` (SAGE Vancouver: `1. Kim S, Lee J-H. Title. Eng Struct 2022; 258(4): 1291–1318.`) and `earthq_spectra` (Chicago author-date: `Kim, S., and J.-H. Lee. 2022. “Title.” Journal 258, no. 4: 1291–1318.`). Also in English are two SCIE journals of Korean societies published by Springer Nature in APA 7 author-date style: `ijcsm` (250-word abstract, up to 9 keywords, mandatory Declarations with data availability and competing interests) and `ijss` (150-250-word abstract, 4-6 keywords, 10,000 word-equivalents). `ksce_kr` (대한토목학회논문집) takes a Korean body with an English title, abstract and keywords, English references and captions: its abstract limit applies to `abstract_en`, its body minimum is 2,500 eojeol (`min_body_words`) instead of 6,000 words, and Hangul in the references or captions is a warning (`english_elements`). `jkci` (한국콘크리트학회 논문집) and `jkssc` (한국강구조학회 논문집) use the same bilingual front matter and gates with their own limits: JKCI keeps up to 5 keywords, author-date references without a comma before the year (`(Wang and Roush 2000)`) and a conflict-of-interest statement in the acknowledgements; JKSSC limits the English abstract to less than 100 words, asks for 5-10 keywords and numbers its references `[1]` in order of citation. `jeesk` (한국지진공학회 논문집) limits the English abstract to 200 words with 3-6 keywords and lists its numbered references in NLM (Vancouver) form (`1. Kim HH, Park JH. Title. J Earthq Eng Soc Korea. 2026 Nov;30(6):241-252.`); `jaik` (대한건축학회논문집) allows a 300-word English abstract and 3-8 keywords, cites author-date (`Kim(2013)`) with an alphabetical list (`Kim, H. G., & Kim, J. P. (2024). Title, *Journal*, 36(6), 553-560.`), captions figures `Figure 1.` and uses 150% line spacing. `jksmi` (한국구조물진단유지관리공학회 논문집) allows a 300-word English abstract and 3-10 keywords and lists author-date references alphabetically in a comma form (`Barone, G., and Frangopol, D. M. (2014), Title, *Structural Safety*, Elsevier, 48, 40–50.`, `(in Korean)` after Korean works); its DOIs are registered with KISTI, so `verify-refs` and `ref-from-doi` read them from doi.org. `jcoseik` (한국전산구조공학회 논문집) limits the English abstract to 200 words with 3-7 keywords and writes `Elkady, A., Lignos, D.G. (2015) Title, *Earthq. Eng. Struct. Dyn.*, 44(8), pp.1289~1307.` (tilde page ranges, `p.N` for an article number or page count). Both print a Korean abstract (요지) after the references and caption figures `Fig. 1 Title`. `jkibc` (한국건축시공학회지) limits the English abstract to 200 words with 3-5 keywords, numbers NLM references in citation order with full journal names and abbreviated page ranges (`3. Kim TH, An SJ, Lee YD, Nam KY. Title. Journal of the Korea Institute of Building Construction. 2018 Dec;18(6):577-84. https://doi.org/...`, Korean works with translated titles and no language tag), captions `Figure 1. Title` and requires a generative-AI disclosure before the references; its DOIs are registered with KISTI. `jkosham` (한국방재학회논문집) allows a 300-word English abstract and 3-5 keywords and lists author-date references alphabetically without quotation marks (`Atkinson, G.M., and Boore, D.M. (2006). Title. Bulletin of the Seismological Society of America, Vol. 96, No. 6, pp. 2181-2205.`, bare article numbers), with captions `Fig. 1. Title`. `kjcem` (한국건설관리학회 논문집) allows a 250-word English abstract and 3-5 keywords, prints a Korean abstract at the end and lists author-date references alphabetically (`Fischler, M.A., and Bolles, R.C. (1981). "Title." *Communications of the ACM*, 24(6), 381-395. https://dx.doi.org/...`); its DOIs are registered with KISTI. `jweik` (한국풍공학회지) allows a 300-word English abstract and up to ten keywords, numbers references in citation order (`1. Lee, S. and Ham, H.J., “Title”, Journal of the Architectural Institute of Korea, Vol.27, No.1, pp.77-84, 2011.`) and captions figures `Fig. 1 Title`; its Crossref records list an affiliation as the first author, which `verify-refs` drops. `ijhe` (한국도로학회논문집) limits the English abstract to 200 words with 4-6 keywords, captions `Fig. 1. Title` and lists author-date references alphabetically (`Martilla, J. A. and James, J. C. (1977). "Importance-performance analysis." *Journal of Marketing*, Vol. 41, No. 1, pp. 77-79.`, `(in Korean)` after Korean works); its DOIs (10.7855) are registered with Crossref. `jktua` (한국터널지하공간학회 논문집) asks for an English abstract of about 200 words (gated at 250) and up to 5 keywords, cites author-date (`(Hong, 2010)`) and numbers an alphabetical list (`5. Lee, Y.J., Bassett, R.H. (2007), “Title”, Tunnelling and Underground Space Technology, Vol. 22, No. 3, pp. 325-342.`); its DOIs (10.9711) are registered with KISTI.

---

## Quick Start

### 1. Install

```bash
# Install Claude Code CLI
npm install -g @anthropic-ai/claude-code

# Clone and set up PaperFactory
git clone https://github.com/concrete-sangminlee/paperfactory.git paperfactory
cd paperfactory
python -m venv .venv && source .venv/bin/activate
pip install -e ".[ui]"        # installs the `paperfactory` CLI + Streamlit UI
```

> An editable install picks up changes to this checkout. The wheel also includes
> all bundled guidelines for standalone CLI use. Custom journal files can live elsewhere via
> `PAPERFACTORY_GUIDELINES_DIR`: that folder is searched first and *adds* journals to the
> 138 bundled ones (a file with a bundled key overrides it).

### 2. Run

```bash
claude
```

### 3. Tell it what you want

```
> "Deep learning-based seismic damage detection in RC frame structures" 주제로
  Engineering Structures 저널에 낼 논문 써줘
```

Claude will execute the 5-step pipeline, showing results and asking for your approval at each step. The final `.docx` file appears in `outputs/papers/`.

---

## Example Topics

<table>
<tr>
<td width="50%">

**Wind Engineering**
> CFD-validated ML model for across-wind response prediction of super-tall buildings above 300m

**Seismic Engineering**
> Deep learning-based rapid seismic damage assessment of RC frame structures using acceleration sensor data

</td>
<td width="50%">

**Concrete**
> Ensemble ML prediction of compressive strength of recycled aggregate concrete with fly ash and slag

**AI + Structural**
> Physics-informed neural network for real-time structural health monitoring of cable-stayed bridges

</td>
</tr>
</table>

---

## Architecture

```mermaid
graph TB
    subgraph "CLAUDE.md"
        direction TB
        A["Agent Instructions\n5-step pipeline definition\nQuality criteria per step\nFailure handling"]
    end

    subgraph "guidelines/"
        direction TB
        B["Journal JSONs\nloaded via utils/guidelines.py\n(aliases, caching, schema check)"]
    end

    subgraph "utils/"
        direction TB
        C["word_generator.py\nJournal-formatted .docx"]
        D["latex_generator.py\nJournal-formatted .tex + .bib"]
        E["figure_utils.py\nStandardized matplotlib style"]
        F["reference_utils.py\nDOI/format validation"]
    end

    subgraph "outputs/"
        direction TB
        G["figures/ — PNG plots"]
        H["data/ — CSV results"]
        I["papers/ — .docx / .tex / .pdf\n+ pipeline run state"]
    end

    A --> |reads| B
    A --> |calls| C
    A --> |calls| D
    A --> |calls| E
    A --> |calls| F
    C --> I
    D --> I
    E --> G

    style A fill:#FFF3E0,stroke:#F57C00
    style B fill:#E3F2FD,stroke:#1976D2
    style C fill:#E8F5E9,stroke:#388E3C
    style D fill:#E8F5E9,stroke:#388E3C
    style E fill:#E8F5E9,stroke:#388E3C
    style F fill:#E8F5E9,stroke:#388E3C
    style G fill:#F3E5F5,stroke:#7B1FA2
    style H fill:#F3E5F5,stroke:#7B1FA2
    style I fill:#F3E5F5,stroke:#7B1FA2
```

---

## PaperBanana Integration

PaperFactory uses **two different tools** for figure generation depending on the type:

| Figure Type | Tool | Examples |
|:------------|:-----|:--------|
| **Diagrams** | PaperBanana (Nano Banana Pro) | Methodology overview, framework architecture, pipeline illustration |
| **Data plots & tables** | matplotlib + `figure_utils.py` | Scatter, box plot, contour, bar chart, time series, polar plot |

> **Why the split?** AI image generation (PaperBanana) excels at conceptual diagrams but cannot render accurate numerical data — axis scales, data points, and legends will be wrong. Data-driven figures must be generated from code for reproducibility and accuracy.

```mermaid
flowchart LR
    subgraph "Diagrams"
        A1["Methodology text"] --> B1["PaperBanana\nNano Banana Pro"]
        B1 --> C1["diagram.png"]
    end

    subgraph "Data Plots"
        A2["Research data"] --> B2["matplotlib +\nfigure_utils.py"]
        B2 --> C2["plot.png"]
    end

    C1 --> D["outputs/figures/\n→ Paper"]
    C2 --> D

    style B1 fill:#FFF3E0,stroke:#F57C00
    style B2 fill:#E8F4FD,stroke:#4A90D9
    style D fill:#E8F5E9,stroke:#388E3C
```

### Supported Image Models (Nano Banana Family)

| Model | ID | Quality | Speed | Recommended |
|:------|:---|:--------|:------|:------------|
| Nano Banana | `gemini-2.5-flash-image` | Basic | Fast | |
| Nano Banana 2 | `gemini-3.1-flash-image-preview` | Good | Fast | |
| **Nano Banana Pro** | `gemini-3-pro-image-preview` | **Best** | Medium | **Yes** |

### Setup

> **Important**: A Google Cloud project with **billing enabled** (not free trial) is required. Free trial accounts are treated as free tier with `limit: 0` on image generation. [Upgrade to a full account](https://console.cloud.google.com/billing) — remaining free credits are preserved.

1. Get an API key at [Google AI Studio](https://aistudio.google.com/apikey) — create it in a **billing-enabled project**
2. Create `.mcp.json` in the project root (gitignored):

```json
{
  "mcpServers": {
    "paperbanana": {
      "command": ".venv/bin/paperbanana-mcp",
      "args": [],
      "env": { "GOOGLE_API_KEY": "your-api-key" }
    }
  }
}
```

3. Install dependencies:

```bash
pip install "paperbanana[mcp]"   # PyPI; provides the paperbanana-mcp server
```

### CLI Usage (without MCP)

```bash
paperbanana generate \
  --input method.txt \
  --caption "Overview of the proposed framework" \
  --vlm-model gemini-2.5-flash \
  --image-model gemini-3-pro-image-preview \
  --optimize --auto --aspect-ratio 16:9
```

Once configured, Claude will automatically use PaperBanana when methodology diagrams are needed.

---

## Utilities

PaperFactory includes Python utilities that Claude calls during the pipeline. They can also be used independently in your own research scripts.

<details>
<summary><b>figure_utils.py</b> — Publication-quality figure styling</summary>

```python
from utils.figure_utils import setup_style, save_figure, get_colors, get_figsize, get_styles

setup_style()                        # Times New Roman, DPI 300, inward ticks
colors = get_colors()                # 8 colors with distinct grey levels (B&W print safe)
for style in get_styles(3):          # colour + dash pattern + marker per series
    ax.plot(x, y, **style)
w, h = get_figsize("single")        # 3.5 x 2.8 in (single column)

fig, ax = plt.subplots(figsize=get_figsize("double"))
ax.plot(x, y, color=colors[0])
save_figure(fig, "fig_1_model_comparison")   # → outputs/figures/
```

| Size Preset | Dimensions | Use Case |
|:------------|:-----------|:---------|
| `single` | 3.5 x 2.8 in | Single column figure |
| `double` | 7.0 x 4.5 in | Full width figure |
| `square` | 3.5 x 3.5 in | Correlation plots |

In grayscale the first four default colours are at least 50/255 apart and all
eight at least 20/255 apart (tested); the `muted` palette is not B&W safe.

A graphical abstract can be composed without PaperBanana (and for journals that
forbid AI artwork, such as JBE) from your own result figures:

```python
from utils.graphical_abstract import make_graphical_abstract

paper_content["graphical_abstract"] = make_graphical_abstract(
    ["outputs/figures/fig_3.png", "outputs/figures/fig_5.png"],
    ["RF predicts peak Cp with R2 = 0.94", "22% lower RMSE than the peak-factor method"],
    "jbe", "outputs/figures/graphical_abstract.png",
)   # landscape PNG, at least the journal minimum (JBE 1328 x 531 px)
```

</details>

<details>
<summary><b>table_utils.py</b> — Table images in journal (booktabs) style</summary>

```python
from utils.table_utils import create_table_figure, format_mean_std, format_p_value

create_table_figure(headers, rows, caption="Table 2. Model performance.",
                    highlight_best="max", highlight_col=2)
format_mean_std(0.00012, 0.00003)   # "0.00012 ± 0.00003" (a non-zero std never prints as 0)
format_p_value(3e-7)                # "p < 0.0001"
```

Horizontal rules only (top, below the header, bottom), no shading, serif font,
caption above (all 138 guidelines). Columns are sized from the measured text and
long cells wrap within 7 in, so tables with many rows or long text do not
overflow. Manuscript tables should stay editable in `paper_content["tables"]`;
use the image for slides or supplements.

</details>

<details>
<summary><b>word_generator.py</b> — Journal-formatted Word documents</summary>

```python
from utils.word_generator import generate_word

paper_content = {
    "title": "Paper Title",
    "authors": "A. Author, B. Author",
    "affiliations": ["Dept. of Civil Engineering, Example University"],  # centred under the authors
    "abstract": "Abstract text...",
    "keywords": "keyword1; keyword2",
    "sections": [
        {"heading": "INTRODUCTION", "content": "...", "subsections": [
            {"heading": "Background", "content": "..."},
        ]},
    ],
    "tables": [{"caption": "Table 1.", "headers": ["A", "B"], "rows": [["1", "2"]]}],
    "references": ["[1] Author, Title, Journal..."],
    "data_availability": "Data available on request.",
}

output_path = generate_word(paper_content, "asce_jse", figures=["outputs/figures/fig1.png"])
```

</details>

<details>
<summary><b>latex_generator.py</b> — LaTeX + BibTeX output</summary>

```python
from utils.latex_generator import generate_latex

tex_path, bib_path = generate_latex(paper_content, "eng_structures", figures=["fig1.png"])
# → outputs/papers/Paper_Title_eng_structures.tex
# → outputs/papers/Paper_Title_eng_structures.bib   (one .bib per journal export)
```

Selects the document class: the venue's class for 61 conferences, `elsarticle` (Elsevier), `ascelike` (ASCE), `article` (others).

</details>

<details>
<summary><b>reference_utils.py</b> — Reference validation</summary>

```python
from utils.reference_utils import validate_references, check_duplicates

issues = validate_references(refs, guideline)    # Missing DOI, year, etc.
dupes = check_duplicates(refs)                   # Duplicate detection
```

</details>

<details>
<summary><b>quality_checker.py</b> — Automated paper quality validation</summary>

```python
from utils.quality_checker import check_paper

result = check_paper(paper_content, "jweia", figures=figure_paths)
print(result["summary"])
# Quality Score: 100/100
# Status: PASS
# Checks: 25/25 passed   (the number of checks depends on the journal)
```

Validates against journal requirements and CLAUDE.md quality criteria:

| Check | Severity | Threshold |
|:------|:---------|:----------|
| Abstract word count | Critical | Journal-specific limit |
| Body word count | Critical | 6,000 words min |
| Required sections | Critical | Introduction + Conclusions |
| Reference count | Critical | 15 min |
| Figure count | Critical | 6 min |
| Recent references | Warning | 50% within 5 years |
| Table count | Critical | 3 min |
| Keywords | Critical when the journal requires it, else warning | At least 1, or the journal's range |
| Highlights | Critical when the journal requires it, else warning | Journal's number and length |
| Data availability | Critical when the journal requires it, else warning or info | Present/missing |

</details>


<details>
<summary><b>submission_utils.py</b> — Submission workflow (checklist, cover letter, reformat)</summary>

```python
from utils.submission_utils import submission_checklist, generate_cover_letter, reformat_paper

# Pre-submission checklist
result = submission_checklist(paper_content, "jweia", figures=figure_paths)
print("Checklist passed:", result["checks_passed"])

# Generate cover letter
letter = generate_cover_letter(paper_content, "jweia", editor_name="Prof. Smith")

# Reformat for different journal after rejection
new_content = reformat_paper(paper_content, from_journal="jweia", to_journal="eng_structures")
```

To include a statement about author approval, prior publication, or simultaneous submission, put the wording confirmed by the authors in the manuscript’s optional `cover_letter_declaration` text field. The generator includes that wording as a separate paragraph. An optional `cover_letter_novelty` text field supplies the paragraph on the contribution, and the signature takes the affiliation and e-mail of each author marked `corresponding`. For a conference the letter is addressed to the program chairs, and `finalize` writes none.

</details>

<details>
<summary><b>ai_reviewer.py</b> — Pre-submission peer review simulation</summary>

```python
from utils.ai_reviewer import review_paper

result = review_paper(paper_content, "jweia")
print(result["decision"])   # "Accept with minor revisions", "Minor revision required",
                            # "Major revision required", "... (significant concerns)" or "Reject and resubmit"
print(result["summary"])    # Detailed review with major/minor issues
```

Checks: structural completeness, introduction quality (gap analysis), methodology detail, results comparison, novelty statement, reference recency, figure/table adequacy. The content cues are recognised in English and Korean (연구 공백, 교차 검증, 표 1/그림 4, 선행 연구와 비교, 한계/향후 연구, ...), and length thresholds are scaled for Korean eojeol counts.

</details>

<details>
<summary><b>abstract_generator.py</b> — Generate or improve an abstract</summary>

```python
from utils.abstract_generator import generate_abstract, improve_abstract

abstract = generate_abstract(paper_content, journal_key="aci_sj")   # journal limit (150 words)
feedback = improve_abstract(abstract, paper_content, journal_key="aci_sj")
```

Each part gets a word budget (purpose 25%, methods 25%, results 35%, conclusions 15%),
and a quantitative result sentence is chosen first. In-text citations and
figure/table references are removed, and sentences that depend on them, or on the
previous paragraph ("these gaps"), are skipped. Korean headings (서론, 연구 방법,
결과 및 고찰, 결론) and cue words are understood; Korean length is counted in eojeol.

</details>

<details>
<summary><b>research_advisor.py</b> — Statistical test + figure type advisor</summary>

```python
from utils.research_advisor import recommend_statistical_tests, recommend_figure_type

# Statistical test recommendations (item 0: per-group normality; last item: matching effect size)
recs = recommend_statistical_tests(data, groups=labels)
# → [..., {"test": "One-way ANOVA", "stats_utils": "stats_utils.compare_groups(*groups, test='anova', ...)",
#          "effect_size": {"name": "Eta-squared", ...}}, {"test": "Eta-squared", ...}]

# Cross-validation fold scores (model label per score): corrected tests only
recs = recommend_statistical_tests(fold_scores, groups=model_names, cv_folds=10, n_repeats=10)
# → "Corrected resampled t-test" (pairwise + Holm for 3+ models); design="5x2cv" also supported
recs = recommend_statistical_tests(x, y=y)   # correlation is recommended only when y is given

# Figure type recommendations
figs = recommend_figure_type(data, data_type="continuous", comparison="groups")
# → [{"type": "Box plot", "best_for": "Comparing distributions", "code": "ax.boxplot(...)"}]
figs = recommend_figure_type(data, comparison="prediction")  # parity, residuals, Q-Q
```

Snippets use only scipy and `utils.stats_utils` (no statsmodels or scikit-posthocs). Rows with a missing group label are dropped and counted in `note`. Groups too small to test for normality (n < 8) are not called normal; the non-parametric alternative is given in `alternative`. Unknown `data_type`/`comparison` values raise `ValueError` (spellings such as `"time series"` and `"group"` are accepted).

</details>

<details>
<summary><b>stats_utils.py</b> — Step 4 statistics: CV-aware tests, bootstrap CIs, effect sizes, p-value adjustment</summary>

Every function uses numpy/scipy only and returns a JSON-serialisable dict (`test`, `method`, `statistic`, `statistic_name`, `df`, `p_value`, `estimate`, `ci`, `confidence`, `effect_size`, `n`, `notes`) that can be stored in `analysis.json` as is.

> **Do not put cross-validation fold scores into a plain paired t-test, repeated-measures ANOVA or Wilcoxon test.** The folds share training data, so the scores are not independent: with 10x10-fold CV a plain paired t-test calls about 60% of truly equal model pairs "significant" (5% expected; see `tests/test_stats_utils.py`). Use the corrected resampled t-test (Nadeau & Bengio, 2003, [doi:10.1023/A:1024068626366](https://doi.org/10.1023/A:1024068626366)) or the 5x2cv test (Dietterich, 1998, [doi:10.1162/089976698300017197](https://doi.org/10.1162/089976698300017197)), pairwise with Holm correction for 3+ models.

```python
from utils import stats_utils as su

# Two models on the same (repeated) k-fold splits
res = su.corrected_resampled_ttest(rmse_a, rmse_b, n_folds=10, n_repeats=10)
res = su.paired_5x2cv_ttest(scores_a, scores_b)          # shape (5, 2); method="f" for the combined F test
res = su.mcnemar_test(y_true, pred_a, pred_b)            # one classification test set
su.format_apa(res)   # → "t(99) = 1.12, p = .265, 95% CI [-0.01, 0.03]"

# Models compared over independent units (data sets, wind directions, specimens)
res = su.wilcoxon_test(err_a, err_b)                     # rank-biserial r
res = su.friedman_test(errors, ["RF", "XGB", "MLP"])     # (n_units, k); Kendall's W, Holm-adjusted Wilcoxon post-hoc

# Run the test the advisor recommends, with the matching effect size and post-hoc tests
res = su.compare_groups(g1, g2, g3, test="welch_anova", labels=["C30", "C40", "C50"])

# Confidence intervals, effect sizes, multiple comparisons
ci = su.bootstrap_ci((y_true, y_pred), lambda t, p: np.sqrt(np.mean((t - p) ** 2)))  # BCa, seed=42
ci = su.bootstrap_ci(x, np.median, method="percentile", groups=building_id)       # cluster bootstrap
su.hedges_g(a, b); su.cohens_d(a, b, paired=True); su.cliffs_delta(a, b)
su.eta_squared(*groups); su.epsilon_squared(*groups, rank=True); su.kendalls_w(matrix)
su.p_adjust(p_values, "holm")                            # or "bh", "bonferroni"
```

</details>

<details>
<summary><b>data_sources.py</b> — Curated catalogue of public research datasets</summary>

A static catalogue (metadata only, no downloader) of public datasets for all five supported
fields. Each entry records `url`, `organization`, `description`, `fields`, `keywords`,
`data_type`, `access` (`open` / `registration` / `request`, with an optional `access_note`),
`license` (as stated by the provider, otherwise "see provider terms"), `citation_doi` (the DOI
the provider asks you to cite, plus `paper_doi` where relevant) and the `verified` date.

```python
from utils.data_sources import (suggest_sources, list_sources, list_fields, get_source,
                                general_repositories)

# Rank catalogue entries by keyword-phrase relevance
sources = suggest_sources("concrete compressive strength prediction with machine learning")
# → [{"key": "uci_concrete", "name": "UCI Concrete Compressive Strength", "url": "...",
#     "relevance_score": 1, "matched_keywords": ["compressive strength"],
#     "license": "CC BY 4.0", "citation_doi": "10.24432/C5PK67", ...}]
suggest_sources("crack detection", field="building_materials", limit=3)

# List one field (main fields, sub-fields such as wind_engineering, or aliases)
list_sources("structural_reliability")
list_fields()            # [{"field", "description", "count"}, ...]
general_repositories()   # DesignSafe, DataCenterHub, Mendeley Data, Zenodo
```

| Field | Sources |
|-------|---------|
| `structural_engineering` | TPU, NIST Aerodynamic, PEER NGA-West2, CESMD, DesignSafe, K-NET/KiK-net, COSMOS, UW-PEER Structural Performance Database, ACI 369 column database, FHWA NBI, LTBP InfoBridge, SDNET2018, CODEBRIM, METU crack images |
| `construction_automation` | SHWD (safety helmets), Pictor-PPE, ACID (construction machines), SDNET2018, CODEBRIM, METU crack images |
| `building_materials` | UCI Concrete Compressive Strength, UCI Concrete Slump Test, EC3 (EPD / embodied carbon), SDNET2018, CODEBRIM |
| `structural_reliability` | RPrepo, JCSS Probabilistic Model Code, NIST Extreme Winds, USGS Earthquake Hazard Toolbox, FHWA NBI, LTBP InfoBridge |
| `building_engineering` | Building Data Genome 2 (ASHRAE GEPIII), UCI Energy Efficiency, NREL End-Use Load Profiles (ResStock/ComStock), DOE Commercial Reference Buildings, CBECS, RECS, ASHRAE Global Thermal Comfort Database II, EC3 |

Keywords are phrases ("wind pressure", "compressive strength"); generic words such as
"pressure", "roof", "concrete" or "building" never match on their own. An unknown field raises
`ValueError` naming the closest field. When nothing matches, search the general repositories.
Set `PAPERFACTORY_ONLINE_TESTS=1` to run the live URL and DOI check in
`tests/test_data_sources.py`.

</details>

---

## Pipeline Orchestrator

```python
from pipeline import PaperPipeline

# Start a new pipeline: the run is saved right away; keep its run_id
pipeline = PaperPipeline("ML wind pressure prediction", "jweia")
run_id = pipeline.state.run_id
print(pipeline.show_status())

# Complete steps with their outputs (returns quality-gate warnings)
warnings = pipeline.complete_step(references=[...], note="18 papers approved")
pipeline.complete_step(research_design={...})

# Later / in another session: resume this run by id (or by folder / state file)
pipeline = PaperPipeline.resume(run_id=run_id)
```

| Step | `complete_step()` / `update_outputs()` keywords | Quality gate (warnings; `strict=True` raises `StepGateError`) |
|:-----|:-----|:-----|
| `literature_review` | `references=[...]` | ≥ 15 references, ≥ 50 % from the last 5 years |
| `research_design` | `research_design={"novelty", "figures", "tables", ...}` | novelty statement, ≥ 6 planned figures, ≥ 3 tables |
| `code_execution` | `code_outputs={...}`, `figure_paths=[...]` | ≥ 6 figure files that exist |
| `result_analysis` | `analysis_results={"comparisons", "limitations", ...}` | ≥ 3 comparisons, ≥ 3 limitations |
| `paper_writing` | `paper_content={...}` | critical `check_paper()` checks |

Only the fields passed are written (earlier outputs are kept), and a keyword that does not
belong to the current step raises `ValueError` listing the allowed ones. `update_outputs()`
saves outputs mid-step without completing it; `add_note()` annotates a step.

Step back when results need rework (e.g. Step 4 → Step 3), list runs, or locate the latest one:

```python
from pipeline import PipelineStep, find_state, list_runs

pipeline.revert_to(PipelineStep.CODE_EXECUTION, note="R² below target; retune model")
print(list_runs())          # newest first: run_id, topic, journal, step, progress
latest = find_state()       # path to the most recent pipeline_state.json
```

Runs are stored under `outputs/papers/<run_id>/` (override with `PAPERFACTORY_RUNS_DIR`):
in the repository when PaperFactory runs from a checkout or an editable install, and in the
folder where you run the command when it is installed from a wheel.
`revert_to()` and `step revert` first copy the state, with the outputs they discard, to
`pipeline_state.before_revert_<time>.json` in the run folder.
State files are written atomically and journal keys are validated on creation. A run's id is
its folder name: a runs folder that is moved, synced or mounted elsewhere is resumed and saved
in place. Unreadable state files are skipped by `list_runs()` with a warning.

## Command-Line Interface

`pip install -e .` installs the `paperfactory` command (or run `python cli.py ...`).
Every command exits non-zero on errors (`Error: ...`, no traceback; `--debug` shows one);
`--strict` turns quality gates into exit codes for CI, and `--json` gives machine-readable
output. Output is UTF-8 even when piped on Windows code pages, and paper JSON may be UTF-8
(with or without BOM), UTF-16 or CP949.

```bash
paperfactory journals                                   # 138 supported venues
paperfactory journals --q1 --index SCI+SCIE            # SJR Q1 journals in SCI/SCIE
paperfactory new -t "ML wind pressure prediction" -j jweia   # prints the RUN_ID
paperfactory status                                     # most recent run (or -r RUN_ID) + quality gate
paperfactory runs                                       # all saved runs

# Record pipeline progress (only the current step's outputs are accepted)
paperfactory step complete -r RUN_ID --references refs.json --note "approved: 18 papers"
paperfactory step complete -r RUN_ID --design design.json
paperfactory step complete -r RUN_ID --figures outputs/figures --code-outputs code.json
paperfactory step complete -r RUN_ID --analysis analysis.json --strict
paperfactory step save     -r RUN_ID --paper paper.json   # store without completing
paperfactory step revert   -r RUN_ID --to code_execution --note "R² below target"
paperfactory step note     -r RUN_ID "searching Scopus"

# Paper commands take -p paper.json, or -r RUN_ID for the run's paper, figures and journal
paperfactory check      -r RUN_ID --strict              # check the run's manuscript
paperfactory export     -r RUN_ID --format docx         # writes into the run folder
paperfactory check      -p paper.json -j jweia --strict # quality gate (exit 1 on FAIL)
paperfactory check      -p paper.json -j ase --compile  # page limit on compiled pages
paperfactory check-numbers -p paper.json --strict       # abstract, text, tables and tests agree
paperfactory review     -p paper.json -j jweia          # simulated peer review
paperfactory checklist  -r RUN_ID --online --strict      # verify readiness for submission
paperfactory validate-refs -p paper.json -j jweia       # format / DOI presence / duplicates (offline)
paperfactory find-refs "seismic retrofit of RC columns with FRP" -j aci_sj -o refs.json   # confirmed papers on a topic
paperfactory find-refs  -p paper.json -j jweia          # papers your references share but your list leaves out
paperfactory verify-refs -p paper.json --strict         # every reference exists on Crossref, matches and is not retracted
paperfactory verify-refs -p paper.json -j jweia --fix -o fixed.json   # rewrite failing entries from the registered record
paperfactory check-citations -p paper.json -j jweia     # in-text citations vs list, Fig./Table refs
paperfactory check-evidence -p paper.json --strict       # trace registered manuscript claims
paperfactory ref-from-doi 10.1016/j.enbuild.2017.11.045 -j jweia   # format a reference from its DOI
paperfactory export     -p paper.json -j jweia --format docx latex pdf -o out/
paperfactory export     -p paper.json -j cvpr --blind -o out/   # also out/review/ without author details
paperfactory reformat   -p paper.json --from jweia --to eng_structures -o new.json
paperfactory cover-letter -p paper.json -j jweia -e "Prof. Kim" -o letter.txt

paperfactory analytics  -p paper.json -j jweia          # readability, balance, reference profile
paperfactory abstract   -p paper.json -j aci_sj [-g -o paper.json]  # journal word limit (-m overrides)
paperfactory import-bib -b refs.bib -o refs.json [--into paper.json]
paperfactory convert-refs -p paper.json -s apa [-o converted.json]
paperfactory convert-refs -p paper.json -s cvpr -o new.json   # journal key: in-text citations follow
paperfactory convert-refs -p paper.json -j jweik -s asce_jse -o new.json   # -j: journal the paper is written for
paperfactory convert-refs -p paper.json -s jweia --sentence-case -o new.json
paperfactory templates [-g ml_comparison -t "topic" -j jweia -o skeleton.json]
paperfactory sources    -t "seismic damage of RC frames"   # English topic; or --field building_materials, --all, --list-fields

# After a revision decision: response to reviewers
paperfactory revision init    -p paper.json -c comments.json      # → revision_record.json
paperfactory revision status                                      # pending comments
paperfactory revision address --id 1 --response "..." --changes "..."   (or --response-file)
paperfactory renumber         -p paper_v2.json -j jweia --old paper_v1.json -o paper_v3.json   # order of first citation
paperfactory revision check   --new paper_v2.json --strict        # do the responses match the revised paper?
paperfactory revision letter  -o response.docx --new paper_v2.json -j jweia --strict   # exit 1 while comments are pending
paperfactory revision markup  --new paper_v2.json -j jweia -o marked/    # Word file with tracked changes
paperfactory revision diff    --old paper_v1.json --new paper_v2.json   # body + title, abstract, tables, references, declarations

# After a rejection: remaining work per venue, least first
paperfactory venues -p paper.json --from jweia --q1 -n 10
```

Journal keys are case-insensitive and accept aliases (`jcsr`, `cbm`, `ccc`, `aic`, …);
typos get a "Did you mean …?" hint.

A successful offline `finalize` can export a draft and exit 0. In checklist and
finalization reports, `checks_passed` describes the checks performed. `ready`
also requires figure files and verified references. Use `finalize --online` or
`checklist --online --strict` for submission. `reference_verification` records
`not_run`, `verified`, `failed`, or `unavailable`. Completing Step 5 through
`finalize --complete-step` requires `--online`.

Without `-r` or `-o`, `finalize` writes to `outputs/papers/<title>_<journal>/`. When files of an
earlier `finalize` are left in the folder, the console and the report list them as out of date.

For venues with anonymous review, `export --blind` and `finalize --blind` also write a copy to
the `review` subfolder. It has no authors, affiliations, acknowledgments, funding or author
contributions, neither as fields nor as sections, and the author in the file properties is
anonymous. Figures are copied to `review/blinded_figures/figure_<n>` without their original names
or image metadata (metadata in PDF, EPS and SVG files is only warned about), and each removed
section is named in a warning. The text is not rewritten: author names, institutions, e-mail addresses, repository
links and phrases such as "our previous work" that remain in it are printed as warnings. Check
self-citations, figures and anything the warnings do not cover by hand.

### LaTeX classes and page limits

The LaTeX export uses the venue's class where the guideline names one in `formatting.latex`:
`acmart`, `IEEEtran`, `llncs`, or a style file such as `neurips_2026.sty`. TeX distributions do not
ship the style files and PaperFactory does not download them. The export prints the file name and
address; put the file next to the `.tex` and compile again. Until then the page count is marked
approximate. The NeurIPS and ICLR styles hide the author names until their final-copy option is set.
ICML, AAAI, ICCV, LICS, SoCG, SODA, IEEE VR, ISMAR, IEEE VIS, ISMB, FOCS, STOC, ISSCC, IEDM and VLSI
still export the `article` class.

`paperfactory check --compile` compiles the paper in that class and compares the pages before the
reference list (or all pages where the limit includes the references) with the venue's limit; venues
with anonymous review are measured on the blinded copy. Statements printed before the references are
counted, although some calls exclude them. EPS figures appear as empty frames in the compiled PDF,
because pdflatex runs without shell escape; their size and the page count are right. Without
pdflatex the length is estimated from the words, figure sizes and table rows.

### Find and repair references

`find-refs` starts a literature review. Give the topic in English. It returns up to 50 papers (25 by
default), about half from the last five years. OpenAlex proposes them, Crossref confirms every one,
and the reference text is written from the registered record. The ranking is by relevance, not by
quality, and abstracts and free copies are missing for many papers, so read each paper before you
cite it. The output file goes straight into `step save --references` and `verify-refs -p`.

With `-p`, `-r` or `--doi` the command lists papers that at least three of your references cite (two
in lists under ten) but your list leaves out; this favours older, well-known work. The topic text, or
only the DOIs of your list, is sent to OpenAlex; Crossref gets only DOIs. OpenAlex gives each network
a small free daily budget; a free key from openalex.org/settings/api-key in `OPENALEX_API_KEY` raises
it. `verify-refs` sends the DOIs of articles without registered authors and of preprints to OpenAlex
too.

`verify-refs --fix` changes an entry only when title and first author name the registered paper, and
prints both versions. `convert-refs --sentence-case` cannot know every place, bridge or product
name: about one title in ten needs a look.

### Check the numbers

`paperfactory check-numbers -p paper.json` compares the printed numbers with each other; no claims
need to be registered. A warning is either a contradiction (the text states 0.159, Table 3 has
0.1946) or a number in the abstract, highlights or conclusions that is printed nowhere in the body.
The second kind is often an omission rather than a wrong value: add the number to the results section
or correct it. Notes are differences that may have an innocent explanation, such as a coarser
rounding in the body, shares that add to less than 100% or a bound such as "over 90%". The same
warnings appear in `check`, `checklist`, `review` and `finalize` as `number_consistency`; they never
block a submission.

With `--results FILE...` the command also reports how many numbers have a saved source and, with
`-o claims.json`, proposes claims for sentences whose numbers all match a JSON value. For `-p` the
result files must be in the folder of the manuscript, for `-r` in the run folder. A saved source does
not prove that a number is right: read each proposal before you add it to `paper_content["claims"]`.

### Revise and resubmit

After the decision, run `revision init` with the submitted paper: it stores the paper and the figure
files named in `paper_content["figures"]` (with `-r`, the run's figures) next to the record. Revise
the paper as a new file. If a figure, table or numbered reference was inserted, run `renumber` with
`--old` pointing to the submitted paper, and write its output next to the paper, because relative
figure paths are read from the folder of the JSON file.

Answer the comments with `revision address`, naming places as "Section 3.3", "Table 5" or "Fig. 9"
and quoting new text in quotation marks. `revision check` then says which of these statements the
revised paper does not support. It does not read words inside a picture or section numbers such as
"Section III-B". `revision letter -o response.docx --new paper_v2.json -j KEY` writes the letter,
quotes the changes and writes the PDF whose pages and lines it cites: submit that PDF, because a Word
file breaks lines differently.

`revision markup` writes the marked copy. A moved section appears as deleted and inserted. For LaTeX,
changes in the author list and in a .bib reference list (`elsarticle`, `ascelike`) are not marked,
because latexdiff compares only the .tex file. The tracked-changes file was tested against the file
format and LibreOffice, not in Microsoft Word; open it once in Word before submitting.

After a rejection, `venues` shows the critical items each venue would still need after a reformat.
Whether the topic fits a venue is for the author to judge.

### Rule sources and claim evidence

Quality checks, checklist items and final-report blockers for the bundled journals
carry a `rule_source`. Open the linked source to see whether a threshold comes from
PaperFactory, a journal guide or a publisher policy. Journal records include the
audit date and any unresolved question. [Guideline audit](../guidelines/SOURCES.md)

To trace a claim, add an entry to the optional `claims` list in the manuscript.
The entry's `text` must occur in the passage named by its JSON Pointer, for example
`/sections/1/content`. Each `evidence` entry gives either a local JSON `artifact`
with a `pointer` and expected `value`, or an external `url` and a page, table or
section in `locator`. Local paths resolve from the manuscript folder or the saved
run directory. The checker marks matched values as `matched`, external sources as
`source_review`, and missing or inconsistent evidence as `needs_attention`.
`--strict` requires at least one registered claim and complete links. A human
reviews the interpretation of external sources. `finalize` includes this review
when the manuscript supplies claims. To include the same check before creating
submission files, use `finalize --strict-evidence`. A missing result, altered value
or missing manuscript passage then stops export and appears in the report.
`step save` and `step complete` copy the result files that the claims name into the run folder.
An external link can include a short verbatim `quote` alongside its `locator` for the
reviewer. [Worked example](../examples/measured_nile/README.md#trace-the-manuscript-claims)

If the claim text prints numbers, a linked numeric value must appear among them at the printed
rounding (the sign is ignored; a fraction may be printed as a percentage). Set `"derived": true`
on a link whose value only supports a computed or unit-converted number. Every result number of the
sentence needs evidence; a whole number under 100 without a unit is not checked. Claims may also point to
`practical_applications`, `research_significance` and `novelty_statement`.

To share the checked passages and their evidence as a single file, run
`paperfactory check-evidence -p paper.json --html > evidence.html`. The report opens
offline, can be filtered by claim status, and prints all claims. Add `--strict` to
produce the same report and return exit code 1 when claims are missing or links are broken.

To let a reader repeat the check, run `paperfactory check-evidence -p paper.json --bundle review.zip`.
The ZIP includes the current manuscript, its saved source assessments, the referenced result
JSON files, both reports and a README with the recheck command. A saved pipeline run also works with
`-r RUN_ID`. Supply each referenced result file to create the ZIP. A value mismatch stays
visible in the archived report and still returns exit code 1 with `--strict`.

To check a downloaded ZIP in one step (including the v1.2.0 examples), run
`paperfactory verify-bundle review.zip --strict`. It reads the manuscript and result files
inside the archive, recomputes the claims offline, and compares the stored JSON values and the
HTML generated by the installed renderer. A missing input, unreadable ZIP or report difference
returns exit code 1. With matching reports, `--strict` applies the same evidence rules as
`check-evidence --strict`. Add `--json` to get the two comparisons in `reports_match` and the
fresh claim results in `report`.
ZIPs from releases up to 1.10.0 are rechecked with the rules of those releases, and the JSON result
then has `legacy_rules: true`.

When the JSON differs, the CLI and web app show the report path and the saved and
recomputed values side by side. For example, `/claims/0/evidence/1/value` points to
the recorded value of **claim 1, evidence 2**. An absent field is displayed as
`(absent)`, and an explicit JSON null is displayed as `null`.

For automation, `json_diff.total` counts all differences and `json_diff.changes` lists
the first 50. Set `--max-differences N` to adjust the CLI limit, or use zero for the
count alone. Each entry has a JSON Pointer in `path`. The keys `saved` and `recomputed`
are present when the corresponding value exists. Text and web views shorten long
values for readability. JSON output keeps their full values. Arrays are compared by
position. An added or removed subtree counts once. If the stored JSON cannot be
parsed, `json_diff.error` gives the reason and `total` is null.

In the web app, upload the ZIP under **Quality Check → Recheck an evidence ZIP** to see
the comparisons and the recomputed claims. Both readers accept up to 128 MiB of uncompressed
content by default. For a larger archive, the CLI accepts `--max-mib N`. The web app also
applies its configured upload size limit.

### Compare two evidence revisions

Save an evidence ZIP for each version of the manuscript, then pass the earlier one first.

```bash
paperfactory compare-bundles before.zip after.zip
paperfactory compare-bundles before.zip after.zip --claims-only --max-differences 10
```

Both archives are rechecked offline. The claim summary lists additions, removals, moves and
edits with the earlier and revised claim numbers. For matched claims it also lists changed
fields, including recorded numbers, observed mismatches and source assessments. For example,
if Nile claim 3 moves to position 1 and receives its two source reviews, one row reads
**Moved and edited · Claim 3 → 1**. Its seven edited fields refer to that same claim.

To track rewrites, assign IDs once before editing. Save the tracked manuscript beside the
original result files, then make both ZIPs from that manuscript and its revised copy.

```bash
paperfactory assign-claim-ids -p paper.json > tracked_paper.json
paperfactory check-evidence -p tracked_paper.json --bundle before.zip
# Edit tracked_paper.json, keeping each existing claim_id with its claim.
paperfactory check-evidence -p tracked_paper.json --bundle after.zip
paperfactory compare-bundles before.zip after.zip --claims-only
```

You can also assign IDs under **Quality Check → Track rewritten claims**. Download the
manuscript with its IDs and the baseline evidence ZIP in that session before editing.
Authors can supply unique printable strings such as `"claim_id": "nile-period-means"`.
Running the command on a tracked copy fills in missing IDs for new claims and preserves
existing IDs. For a newly added claim, leave its ID empty by omitting the field or using
JSON null. Generating IDs independently on two copies creates different identities.

A shared ID connects earlier and revised wording, even after a move. The aligned field
`/text` shows the full edit. In the web app, expand **Read revised wording** to read both
versions in full. Source assessments still depend on their original passage and
claim wording, so a rewrite can reopen them. Conflicting IDs identify separate claims.
Invalid or duplicate IDs are reported with the affected claim numbers and ignored for matching.

For manuscripts without IDs, matching uses exact text. Repeated text is distinguished by
its passage pointer and untagged repetitions at the same passage are paired in order.
An unambiguous exact-text match also connects a tagged claim to an untagged one. A rewrite
without a shared ID appears as a removal and an addition. Insertions and removals leave the remaining
claims in their relative order. A reorder reports a minimum set of moves. For a swap,
either claim could explain the move and the tool consistently picks one. Evidence entries
within a claim are compared in their registered order.

In **Quality Check**, upload the revised ZIP under **Recheck an evidence ZIP**, then upload
the original under **Compare with an earlier evidence ZIP**. The summary and its field
table are shown first. Expand **Position-by-position report differences** to inspect every
kind of change in the underlying reports, including the review queue.
Choose **Download comparison JSON** for the full values of the listed fields.

In JSON output, `before.reports_match` and `after.reports_match` give each archive's JSON
and HTML checks. `claim_diff` includes exact counts by kind, the total number of changed
claims and a list of changes. Each row has one-based `before_claim` and `after_claim`
numbers, with null for an absent side. Rows include `claim_id` when available. Each
archive's `claim_id_warnings` field, when present, explains ignored IDs. Edited rows include a `field_diff` whose JSON
Pointers are relative to the matched claim. `--max-differences N` limits the displayed
claims, the total aligned field rows across them and the positional field rows separately.
Each listed edit retains its full field count.

`report_diff.total` counts all positional field differences. Each retained change
has a `path` and the `before` and `after` values that exist. A new or removed subtree counts
once. `--claims-only` omits the positional field rows and keeps their count. By default,
two readable archives with matching saved reports return exit code 0 even
when the revisions differ. Add `--fail-on-change` to return 1 for any positional report
difference or changed claim identity,
including when `--max-differences 0` requests just the count. An unreadable input or a stale
saved report in either archive returns 1. The `--max-mib` limit applies to each ZIP.

After reading an external source, use **Record a source review** in the web UI and download
the reviewed manuscript. Each assessment records the reviewer's name, UTC date, decision
and reason on that evidence entry. The CLI can also write a reviewed copy. For example,
with the reviewer name and their reason in shell variables:

```bash
paperfactory record-source-review -p paper.json --claim 3 --evidence 3 \
  --decision supports --reviewer "$reviewer" --note "$reason" > reviewed_paper.json
paperfactory check-evidence -p reviewed_paper.json --html > evidence.html
```

Keep the copy beside the original result files. Claim and evidence numbers start at 1 and
follow manuscript order, including local result entries. A claim becomes `source_supported`
when every external source has a current supporting review and the remaining checks pass.
A current `needs_revision` assessment flags the claim and makes strict checking fail.
Changes to the manuscript title, claim, referenced passage or the source's URL, locator or
quotation return that source to pending review. The previous assessment and the fields
that changed remain visible until a reader saves a new decision on that source.
Reviews compare against the stored citation details. Revisiting a live source is up to the reader.

For a live connectivity check, run
`PAPERFACTORY_ONLINE_TESTS=1 python -m pytest -q tests/test_reference_verifier.py::test_live_crossref`.
It asks Crossref about a real DOI and a nonexistent one with caching disabled.
The **Tests** workflow exposes the optional `live_crossref` input when launched
manually on GitHub Actions. It checks connectivity and looks up each entry in both
engineering demo manuscripts. The `reference-audit` artifact includes each
manuscript's `references.json`, including lookup errors. When a bibliography
passes, its folder also contains the final online submission report.

## Web UI

```bash
pip install -e ".[ui]"
streamlit run app.py
```

10 tabs: Pipeline (saved runs + data-source suggestions), Quality Check, AI Review,
References (format/duplicates, in-text citation check, Crossref verification behind an
explicit *online* button), Analytics (readability, section balance, abstract vs the journal
limit), Data Sources, Submission (checklist + downloadable cover letter), Export (Word, PDF,
or LaTeX as a .zip with .tex/.bib/figures), Revision (response-to-reviewers letter) and
Journals. Paper JSON can be pasted or uploaded per tab, or once in the sidebar for every tab;
figures are uploaded (or given as server paths) in the sidebar and used by the checks and the
export. The Export tab shows the warnings that the CLI prints. A downloaded
`revision_record.json` can be opened again in the Revision tab. `.streamlit/config.toml` limits uploads to 25 MB per file and disables usage statistics.

Under **Quality Check → Claim evidence**, select **Use the Nile flow example** to inspect
the four worked claims and the two saved AI assessments. Clear **Include saved AI source reviews**
to start a fresh review. For your own manuscript, upload the JSON file requested for each
artifact path. Expand a claim to see its passage location, recorded values and any
differences. External sources include a link and a page or section for manual review.
**Download HTML report** saves a standalone copy for readers. **Download evidence report**
saves the results as JSON. **Download evidence ZIP** includes the manuscript and result files
for an offline recheck.

Docker: `docker build -t paperfactory . && docker run -p 127.0.0.1:8501:8501 paperfactory`
(non-root user, health check on `/_stcore/health`). The UI has no login: publish the port on
`127.0.0.1` as shown, not on all interfaces.

---

## Demos

The two manuscript demos cover wind and seismic engineering. A Korean manuscript reuses the seismic study, and two short examples work from measured river flows and concrete strengths.

### 1. Wind Engineering (JWEIA)

```bash
cd examples/demo_tpu_ml && python generate_paper.py
```

ML prediction of full-record peak wind pressure from short TPU-style records (leakage-free design with leakage controls) — synthetic data, 8 figures, 4 tables, 21 Crossref-verified references in Elsevier Harvard style, Word + PDF output.

### 2. Seismic Engineering (Engineering Structures)

```bash
cd examples/demo_seismic_dl && python generate_paper.py
```

Simulation-based benchmark for classifying the seismic damage state of RC frames from ground-motion intensity measures and building attributes. The data are synthetic but physics-based: 4,000 nonlinear shear-building models (3-12 stories, bilinear story springs) under stochastic ground motions (modulated, Kanai-Tajimi filtered white noise), with peak inter-story drift from explicit Newmark time integration and damage states from assumed drift thresholds. The drift is never an input (no target leakage). RF / GB / DNN vs a one-feature baseline, stratified 5-fold CV, confidence intervals and McNemar tests — 7 figures, 6 tables, 33 Crossref-verified references in Elsevier Vancouver style, Word + PDF output, runs in about two minutes.

### 3. Korean-language manuscript (대한토목학회논문집)

```bash
python examples/demo_ksce_kr/build_paper.py
paperfactory finalize -p examples/demo_ksce_kr/paper/paper_content.json -j ksce_kr --online --format docx pdf
```

The seismic benchmark written as a Korean paper for `ksce_kr`: Korean title, abstract, 핵심용어 and a body of about 2,600 eojeol in numbered chapters (`1. 서 론` ... `4. 결 론`), with the English title, abstract, keywords, tables, figure captions and 22 references (from `ref-from-doi -j ksce_kr`, alphabetical, author-date citations) the journal requires. It reuses the seismic demo's results and figures and passes `finalize --online`. [How the journal's rules are met](../examples/demo_ksce_kr/README.md)

In the demos the data are synthetic and labelled as such; every number and comparative statement about the demo's own results is computed by the script, every reference was checked with `paperfactory verify-refs`, and claims about prior work are limited to what the cited papers' titles and abstracts state. Each script also writes `paper/paper_content.json`, so the checks can be re-run:

```bash
paperfactory verify-refs -p examples/demo_seismic_dl/paper/paper_content.json --strict
paperfactory check-citations -p examples/demo_seismic_dl/paper/paper_content.json -j eng_structures --strict
paperfactory check-evidence -p examples/demo_seismic_dl/paper/paper_content.json --strict
paperfactory check-evidence -p examples/demo_tpu_ml/paper/paper_content.json --strict
```

Each generator writes `paper/analysis_results.json` alongside the manuscript. It
records the unrounded metrics used in three selected highlights, so the evidence
can be inspected after training and rechecked before export.

The three manuscript demos illustrate the pipeline; their results are not validated against measured data.

### 4. Measured Nile flow at Aswan

Compare two one-year-ahead forecasts on 20 held-out years of measured flow. The repository includes the 100-year public-domain series, both forecasts and their errors for each year, a figure, and four claims linked to their sources. [Data, methods and reproduction instructions](../examples/measured_nile/README.md)

### 5. Measured concrete compressive strength

Compare 10-fold cross-validation with specimens assigned at random and with each mixture kept in one fold, on the 1,030 specimens (428 mixtures) of the UCI Concrete Compressive Strength dataset (CC BY 4.0). The random forest's RMSE is 4.83 MPa with random folds and 6.04 MPa with mixture-level folds. [Data, methods and reproduction instructions](../examples/measured_concrete/README.md)

---

## Usage Tips

**Be specific with your topic** — the more precise, the better the output:

| Instead of... | Try... |
|:--------------|:-------|
| "ML for structures" | "Gradient boosting prediction of lateral drift in RC shear walls under cyclic loading" |
| "Wind on buildings" | "CFD-validated ML surrogate for across-wind response of super-tall buildings above 300m" |

**Request changes at any step** — Claude waits for your approval:
- "Add more references on LSTM-based structural monitoring."
- "Change methodology to Random Forest instead of neural networks."
- "Figures look good. Proceed."

**Output locations:**
| Type | Path |
|:-----|:-----|
| Figures | `outputs/figures/*.png` |
| Data | `outputs/data/*.csv` |
| Papers | `outputs/papers/*.docx` or `*.tex` |

---

## Project Structure

```
paperfactory/
├── CLAUDE.md               # Agent instructions (pipeline + quality criteria)
├── README.md / README.ko.md
├── LICENSE                 # MIT License
├── CHANGELOG.md, CONTRIBUTING.md, CITATION.cff
├── app.py                  # Streamlit web UI (streamlit run app.py)
├── cli.py                  # `paperfactory` command-line interface (33 commands; `paperfactory -h`)
├── pyproject.toml          # Packaging, ruff, pytest, coverage config
├── requirements.txt        # Runtime dependencies
├── requirements-dev.txt    # Test and lint tools
├── Dockerfile              # Streamlit UI container
├── .mcp.json               # PaperBanana MCP config (optional; create during setup, gitignored)
├── .github/                # CI (tests.yml, release-evidence.yml), Dependabot, issue/PR templates
├── docs/                   # guide.md (this file), ROADMAP.md, project-review.ko.md
├── guidelines/             # 138 venue guideline JSON files + SOURCES.md (provenance)
├── examples/
│   ├── sample_paper.json   # Small paper_content used in examples and tests
│   ├── demo_tpu_ml/        # Wind-pressure ML demo (JWEIA): script, figures, manuscript
│   ├── demo_seismic_dl/    # Seismic damage-state classification demo (Engineering Structures)
│   ├── demo_ksce_kr/       # The same study as a Korean paper (대한토목학회논문집)
│   ├── measured_nile/      # Measured-data example with claim-evidence review
│   └── measured_concrete/  # Measured strengths: random vs mixture-level cross-validation
├── pipeline/
│   └── orchestrator.py     # 5-step pipeline state, quality gates per step
├── utils/
│   ├── guidelines.py       # Journal guideline registry (aliases, cache, validation)
│   ├── rule_sources.py     # Provenance of each check (project rule, publisher policy, journal)
│   │   # Manuscript export
│   ├── word_generator.py   # Word (.docx) builder
│   ├── pdf_generator.py    # Direct PDF output (no LaTeX needed)
│   ├── latex_generator.py  # LaTeX + BibTeX builder (self-contained bundle)
│   ├── latex_classes.py    # Front matter and options of acmart, IEEEtran, llncs, style files
│   ├── latex_build.py      # Compile with pdflatex and count the pages of the main text
│   ├── manuscript_model.py # Document-level helpers shared by the three generators
│   ├── body_text.py        # Body-text markup (lists, emphasis, sub/superscripts)
│   ├── math_render.py      # LaTeX math -> Word OMML, PDF markup, mathtext
│   ├── equation_utils.py   # Equation extraction, numbering, rendering
│   ├── rich_text.py        # *italic* / **bold** markup in reference strings
│   │   # Figures, tables, statistics
│   ├── figure_utils.py     # Matplotlib style, journal artwork sizes and formats
│   ├── table_utils.py      # Journal-style (booktabs) table figures + CSV export
│   ├── graphical_abstract.py # Graphical abstract from result figures (no PaperBanana needed)
│   ├── research_advisor.py # Statistical test + figure type recommender
│   ├── stats_utils.py      # CV-aware model comparison, bootstrap CIs, effect sizes, p-adjust
│   │   # References and citations
│   ├── reference_model.py  # Structured reference model and parser
│   ├── reference_styles.py # Journal reference renderers
│   ├── reference_utils.py  # Reference style / DOI / numbering / duplicate validation
│   ├── reference_verifier.py # Crossref verification of references
│   ├── literature_search.py # find-refs: OpenAlex proposals confirmed at Crossref
│   ├── reference_repair.py # verify-refs --fix
│   ├── citation_converter.py # Journal and generic style conversion
│   ├── citation_rewrite.py # Rewrite in-text citations after a style or order change
│   ├── citation_check.py   # In-text citations vs reference list, Fig./Table numbering
│   ├── journal_abbrev.py   # Offline ISO 4 journal-title abbreviation
│   ├── bibtex_import.py    # Import .bib files into paper_content
│   │   # Quality gates and submission
│   ├── quality_checker.py  # check_paper(): critical / warning checks and score
│   ├── number_check.py     # Abstract, text, tables and tests state the same numbers
│   ├── table_check.py      # Recompute metrics, intervals, totals and ANOVA in tables
│   ├── submission_utils.py # Submission checklist, cover letter, journal reformatting
│   ├── ai_reviewer.py      # Pre-submission peer review simulation
│   ├── revision_tracker.py # Reviewer comment tracking + response letter
│   ├── revision_changes.py # Changes between versions, responses checked against them
│   ├── tracked_docx.py     # Word file with tracked changes
│   │   # Claim-evidence review
│   ├── claim_evidence.py   # Check registered claims against cited passages and result files
│   ├── claim_ids.py        # Persistent claim IDs for revision matching
│   ├── claim_revisions.py  # Match claims across two evidence reports
│   ├── evidence_bundle.py  # Evidence ZIP that repeats a claim review offline
│   ├── evidence_diff.py    # Field differences between evidence reports
│   ├── evidence_html.py    # Self-contained HTML report of a claim check
│   │   # Writing helpers
│   ├── abstract_generator.py # Generate/improve abstracts within the journal limit
│   ├── template_system.py  # 4 paper templates (ML, experimental, numerical, review)
│   ├── paper_analytics.py  # Readability scores, vocabulary, section balance
│   ├── data_sources.py     # Curated public dataset catalogue (31 sources, 5 fields)
│   └── paper_io.py         # Tolerant paper JSON reading (BOM, UTF-16, CP949)
├── tests/                  # pytest suite: one file per module + CLI, web UI, guidelines,
│   │                       # Word layout, LaTeX compile, end-to-end CLI run
│   └── conftest.py         # sys.path, Agg backend, isolated runs dir; removes PAPERFACTORY_* settings
└── outputs/
    ├── figures/            # Generated plots
    ├── data/               # Result CSVs and JSONs
    └── papers/             # Pipeline runs (<run_id>/) and exported manuscripts
```

---

## Troubleshooting

| Problem | Solution |
|:--------|:---------|
| `claude: command not found` | `npm install -g @anthropic-ai/claude-code` and add Node.js bin to PATH |
| Authentication errors | Run `claude login` and follow the browser prompt |
| `ModuleNotFoundError` | `pip install -e ".[ui]"` inside a virtual environment |
| `Guideline not found for journal ...` | Run `paperfactory journals` for valid keys; the error suggests the closest match |
| `No guideline files found` | Install from a clone with `pip install -e .`, or set `PAPERFACTORY_GUIDELINES_DIR` |
| `Unknown output(s) for step ...` | `complete_step()` / `step complete` only accept the current step's outputs; the message lists them |
| `Corrupt pipeline state: ...` | The run's `pipeline_state.json` was edited by hand; fix the named field (`runs` skips such runs) |
| `pdflatex`: `Font TS1/ntxtlf/... ts1-qtmr ... not loadable` (ASCE export) | The ASCE class `ascelike` uses the newtx fonts, which need the TeX Gyre fonts. Install them (`tlmgr install tex-gyre`, or `apt-get install tex-gyre` on Debian/Ubuntu) |
| WebSearch not working | Allow web access when prompted. Check tool permissions and the web access available to your account. |

---

## Requirements

- **[Claude Code CLI](https://docs.anthropic.com/en/docs/claude-code)** — `npm install -g @anthropic-ai/claude-code`
- **Claude access** for the guided authoring workflow. The standalone checks and local web UI run with Python.
- **Python 3.10+** — with `python-docx`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `scipy`, `seaborn`
- **Google API key** (optional) — only needed for PaperBanana diagram generation. Requires a [billing-enabled Google Cloud project](#setup). Not needed for the core paper-writing pipeline.

---

## Disclaimer

Papers generated by PaperFactory are AI-assisted drafts. They require thorough human review, verification, and refinement before submission. Always validate research results, citations, numerical claims, and conclusions independently.

---

<div align="center">

**MIT License** — see [LICENSE](../LICENSE)

Built with [Claude Code](https://docs.anthropic.com/en/docs/claude-code)

</div>
