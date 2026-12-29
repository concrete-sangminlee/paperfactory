# PaperFactory

Prepare a civil engineering manuscript for one of 62 journals or 76 conferences, check its citations and trace numerical claims back to the results that produced them. Use the CLI in a research pipeline, review a manuscript in Streamlit, or work through the five authoring stages with Claude Code.

[![Tests](https://github.com/concrete-sangminlee/paperfactory/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/concrete-sangminlee/paperfactory/actions/workflows/tests.yml) [![GitHub release](https://img.shields.io/github/v/release/concrete-sangminlee/paperfactory)](https://github.com/concrete-sangminlee/paperfactory/releases/latest) [![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB)](pyproject.toml) [![MIT license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[한국어](README.ko.md) · [Quick start](#quick-start) · [Example manuscripts](#demos) · [User guide](docs/guide.md) · [Release downloads](https://github.com/concrete-sangminlee/paperfactory/releases/latest)

## Demos

How well does last year's measured Nile flow predict the next year's? Across the 20 test years at Aswan, the previous-year forecast missed by **13.00 km³** on average. A fixed mean fitted to the first 80 years missed by **10.80 km³**. You can inspect every observation and both forecasts. [Year-by-year comparison](examples/measured_nile/results/annual_forecasts.csv)

![Measured Nile flow at Aswan from 1871 to 1970 with the training mean and the held-out forecast years](examples/measured_nile/results/figure_1.png)

| Example | Data and question | Read the result | Recheck offline |
| --- | --- | --- | --- |
| Nile flow at Aswan | 100 measured annual flows. Compare two forecasting baselines. | [Methods and results](examples/measured_nile/README.md) | [Nile evidence ZIP](https://github.com/concrete-sangminlee/paperfactory/releases/latest/download/nile.zip) |
| Concrete compressive strength | 1,030 measured specimens from 428 mixtures (UCI, CC BY 4.0). Random folds report an RMSE of 4.83 MPa, folds that keep each mixture together 6.04 MPa. | [Methods and results](examples/measured_concrete/README.md) | [Every out-of-fold prediction](examples/measured_concrete/results/predictions.csv) |
| Wind pressure on low-rise roofs | Synthetic wind-tunnel-style records. Predict peak suction from the first 12.5% of a record. | [JWEIA manuscript (PDF)](examples/demo_tpu_ml/paper/Machine_Learning_Prediction_of_Peak_Wind_Pressure_495e3a_jweia.pdf) | [Wind evidence ZIP](https://github.com/concrete-sangminlee/paperfactory/releases/latest/download/wind.zip) |
| Seismic damage in concrete frames | 4,000 simulated frames. Classify damage using ground motion and building properties. | [Engineering Structures manuscript (PDF)](examples/demo_seismic_dl/paper/Machine_learning_classification_of_seismic_damage_616366_eng_structures.pdf) | [Seismic evidence ZIP](https://github.com/concrete-sangminlee/paperfactory/releases/latest/download/seismic.zip) |
| Same study in Korean | The seismic benchmark as a Korean paper for 대한토목학회논문집, with English abstract, captions and references. | [대한토목학회논문집 manuscript (PDF)](examples/demo_ksce_kr/paper/seismic_damage_ksce_kr.pdf) | [How it was built](examples/demo_ksce_kr/README.md) |

Extract a ZIP and open `evidence.html` to read the saved report. With PaperFactory installed, run `paperfactory verify-bundle nile.zip --strict` to recompute it directly from the archive. In the web app, choose **Quality Check → Recheck an evidence ZIP** to see which claim and evidence field changed, with the saved and recomputed values side by side. The Nile manuscript identifies both saved external-source assessments as AI reviews.

Before editing, run `paperfactory assign-claim-ids -p paper.json > tracked_paper.json` and save an evidence ZIP from that copy. Revise the tracked manuscript and save a second ZIP. To follow a rewritten claim and see which evidence changed, run `paperfactory compare-bundles before.zip after.zip --claims-only` or open **Quality Check** in the web app. [Comparison guide](docs/guide.md#compare-two-evidence-revisions)

## Quick start

From a shell with Python 3.10 or newer, clone the project and install the CLI and web app.

```bash
git clone https://github.com/concrete-sangminlee/paperfactory.git
cd paperfactory
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[ui]"
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`. Run this command from the repository root to check the four Nile claims and write a review archive.

```bash
paperfactory check-evidence -p examples/measured_nile/results/reviewed_paper.json --strict --bundle nile-review.zip
```

To review the same manuscript visually, run `streamlit run app.py`, open **Quality Check**, and select **Use the Nile flow example**. Expand a claim to see the underlying value or source passage. [Web UI guide](docs/guide.md#web-ui)

## Supported journals

The 62 journal profiles (49 English-language journals, including eighteen SJR Q1 SCIE journals added from ASCE and Elsevier (Journal of Bridge Engineering, Journal of Materials in Civil Engineering, Journal of Construction Engineering and Management, Journal of Computing in Civil Engineering, Cement and Concrete Research, Composite Structures, Structures, Soil Dynamics and Earthquake Engineering, Energy and Buildings, Building and Environment, Composites Part B, Mechanical Systems and Signal Processing, Advanced Engineering Informatics, Tunnelling and Underground Space Technology, Reliability Engineering & System Safety, Probabilistic Engineering Mechanics, Sustainable Cities and Society, Journal of Fluids and Structures), eight more SJR Q1 SCIE journals with their own reference styles (Computer-Aided Civil and Infrastructure Engineering, Structural Control and Health Monitoring, Structural Health Monitoring, Earthquake Spectra, Bulletin of Earthquake Engineering, Materials and Structures, Building Simulation, Engineering, Construction and Architectural Management), the SCIE journals of the Korea Concrete Institute and the Korean Society of Steel Construction and Techno-Press's Steel and Composite Structures, Structural Engineering and Mechanics, Wind and Structures, Computers and Concrete, Earthquakes and Structures and Smart Structures and Systems, and thirteen Korean-language ones: 대한토목학회논문집, 한국콘크리트학회 논문집, 한국강구조학회 논문집, 한국지진공학회 논문집, 대한건축학회논문집, 한국구조물진단유지관리공학회 논문집, 한국전산구조공학회 논문집, 한국건축시공학회지, 한국방재학회논문집, 한국건설관리학회 논문집, 한국풍공학회지, 한국도로학회논문집 and 한국터널지하공간학회 논문집) cover structural, wind, earthquake, materials, construction, construction-management, hazard-mitigation, highway, tunnelling and building engineering. Each records formatting, manuscript sections, references and declarations. Seventy-six conference profiles (`venue_type: "conference"`) add ISSCC, VLSI and IEDM and all 73 KIISE S-grade venues (CVPR, ICCV, ECCV, NeurIPS, ICML, ICLR, AAAI, KDD, ACL, EMNLP, NAACL, ISMB, MICCAI, ICFP, OOPSLA, POPL, PLDI, CAV, LICS, FOCS, STOC, SODA, SoCG, PODC, CRYPTO, EUROCRYPT, CCS, NDSS, IEEE S&P, USENIX Security, ASE, FSE, ICSE, ISSTA, OSDI, NSDI, FAST, ATC, SOSP, EuroSys, SIGMETRICS, ASPLOS, HPCA, ISCA, MICRO, PACT, DAC, SC, PPoPP, RTAS, RTSS, CoNEXT, INFOCOM, MobiCom, MobiSys, SIGCOMM, ICDE, SIGMOD, PODS, VLDB, ICDM, CIKM, SIGIR, WSDM, WWW, CHI, UIST, SIGGRAPH, SIGGRAPH Asia, IEEE VR, ISMAR, IEEE VIS and UbiComp), with per-venue page limits, minimum lengths, figure, table and reference counts, anonymous-review and checklist reminders and their own reference renderers. Venues that do not accept AI-written text (ISMB, OSDI, NSDI, FAST, ATC) fail a critical check until the authors state they wrote the text. Run `paperfactory journals` to see the 138 keys, `paperfactory journals --q1` for the SJR Q1 journals and `paperfactory journals --kiise S` for the KIISE S-grade conferences. The audit lists the publisher sources, dates checked and open questions. [Journal directory](docs/guide.md#supported-journals) · [Guideline audit](guidelines/SOURCES.md)

## Command-line interface

| Research task | Where to start |
| --- | --- |
| Track a project from literature review through writing | [Pipeline commands](docs/guide.md#pipeline-orchestrator) · [Claude Code workflow](CLAUDE.md#pipeline-5-steps) |
| Find papers on a topic and repair wrong reference entries | [Find and repair references](docs/guide.md#find-and-repair-references) |
| Check journal requirements, in-text citations and DOI metadata | [CLI commands and strict checks](docs/guide.md#command-line-interface) |
| Compare the numbers in the abstract, text, tables and statistical tests | [Check the numbers](docs/guide.md#check-the-numbers) |
| Link a claim to data and record an assessment of an external source | [Worked evidence review](examples/measured_nile/README.md#trace-the-manuscript-claims) |
| Generate Word, PDF or LaTeX and prepare submission files | [Export and finalization](docs/guide.md#command-line-interface) |
| Export a conference paper in its LaTeX class and count the pages | [LaTeX classes and page limits](docs/guide.md#latex-classes-and-page-limits) |
| Answer reviewers, mark the changes, or move to another venue | [Revise and resubmit](docs/guide.md#revise-and-resubmit) |
| Add a journal or report a reproducible problem | [Contributor guide](CONTRIBUTING.md) · [Open an issue](https://github.com/concrete-sangminlee/paperfactory/issues/new/choose) |

For changes between versions and software citation details, see the [changelog](CHANGELOG.md) and [citation record](CITATION.cff).
