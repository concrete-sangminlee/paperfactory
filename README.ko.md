# PaperFactory 한국어 안내

PaperFactory는 토목·구조공학 연구자가 원고를 저널 형식에 맞추고, 논문 속 수치를 분석 결과와 대조하고, 출처 검토 기록을 공유하는 Python 도구입니다. CLI와 로컬 웹 앱을 제공하며, Claude Code에서는 문헌 조사부터 집필까지 다섯 단계로 작업을 진행할 수 있습니다. [English](README.md) · [전체 사용 설명서](docs/guide.md)

## 설치 없이 예제 읽기

| 예제 | 확인할 수 있는 내용 |
| --- | --- |
| [나일강 연간 유량](examples/measured_nile/README.md) | 아스완의 실측 유량 100년으로 두 예측법을 비교합니다. 검증 기간 20년의 평균절대오차는 학습 기간 평균을 썼을 때 10.80 km³, 직전 해 유량을 썼을 때 13.00 km³였습니다. |
| [콘크리트 압축강도](examples/measured_concrete/README.md) | 실측 시험체 1,030개(배합 428종)로 검증 방법을 비교합니다. 랜덤 포리스트의 RMSE는 시험체를 무작위로 나누면 4.83 MPa, 같은 배합을 한 폴드에 묶으면 6.04 MPa였습니다. |
| [풍공학 원고 PDF](examples/demo_tpu_ml/paper/Machine_Learning_Prediction_of_Peak_Wind_Pressure_495e3a_jweia.pdf) | 합성 풍압 시계열 앞부분으로 남은 구간의 최대 흡입압을 예측하는 JWEIA 형식의 원고입니다. |
| [지진공학 원고 PDF](examples/demo_seismic_dl/paper/Machine_learning_classification_of_seismic_damage_616366_eng_structures.pdf) | 철근콘크리트 골조 시뮬레이션 4,000건에서 손상 등급을 분류하는 Engineering Structures 형식의 원고입니다. |
| [대한토목학회논문집 한국어 원고 PDF](examples/demo_ksce_kr/paper/seismic_damage_ksce_kr.pdf) | 같은 연구를 한국어 본문, 영문 초록·캡션·참고문헌으로 쓴 대한토목학회논문집 형식의 원고입니다. `finalize --online`을 통과합니다. [만든 방법](examples/demo_ksce_kr/README.md) |

릴리스에서 예제 ZIP을 받아 압축을 풀고 `evidence.html`을 열면 주장별 근거를 볼 수 있습니다. 설치 후에는 `paperfactory verify-bundle nile.zip --strict` 한 줄로 ZIP 안의 원고와 결과를 다시 검사하고, 저장된 JSON·HTML 보고서가 일치하는지 확인할 수 있습니다. 웹에서는 **Quality Check → Recheck an evidence ZIP**에 파일을 올리면 달라진 주장·근거 번호와 저장값·재계산값을 나란히 볼 수 있습니다. [검토 ZIP 다운로드](https://github.com/concrete-sangminlee/paperfactory/releases/tag/v1.9.0)

수정 전에 `paperfactory assign-claim-ids -p paper.json > tracked_paper.json`으로 주장에 ID를 붙이세요. 이 사본에서 수정 전후의 근거 ZIP을 만들면 문구와 순서를 함께 바꿔도 같은 주장의 변경 내역을 볼 수 있습니다. `paperfactory compare-bundles before.zip after.zip --claims-only`로 비교하거나, 웹의 **Quality Check**에 수정본 ZIP과 이전 ZIP을 차례로 올리세요. [비교 방법](docs/guide.md#compare-two-evidence-revisions)

## 내 컴퓨터에서 검증하기

Python 3.10 이상에서 다음 명령을 실행합니다. Windows PowerShell에서는 가상환경 활성화 명령으로 `.\.venv\Scripts\Activate.ps1`을 사용합니다.

```bash
git clone https://github.com/concrete-sangminlee/paperfactory.git
cd paperfactory
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[ui]"
paperfactory check-evidence -p examples/measured_nile/results/reviewed_paper.json --strict --bundle nile-review.zip
```

웹 화면은 `streamlit run app.py`로 엽니다. **Quality Check → Use the Nile flow example**을 선택하면 같은 네 가지 주장이 표시됩니다. 내 원고를 사용할 때는 화면에 표시된 경로별로 근거 JSON을 올리면 **Download evidence ZIP**이 활성화됩니다.

## 상황별 명령

| 하려는 일 | 명령 |
| --- | --- |
| 주제로 문헌 찾기 (OpenAlex 검색, Crossref 확인) | `paperfactory find-refs "seismic retrofit of RC columns" -j aci_sj -o refs.json` |
| 참고문헌이 실제 논문인지 확인하고 틀린 서지 고치기 | `paperfactory verify-refs -p paper.json -j jweia --fix -o fixed.json` |
| 초록·본문·표·통계의 숫자가 서로 맞는지 확인 | `paperfactory check-numbers -p paper.json` |
| 학회 LaTeX 클래스로 조판해 쪽수 확인 | `paperfactory check -p paper.json -j ase --compile` |
| 심사 답변이 수정 원고와 맞는지 확인하고 변경 표시본 만들기 | `paperfactory revision check ...`, `paperfactory revision markup ...` |
| 게재 거절 뒤 저널별로 남는 작업 비교 | `paperfactory venues -p paper.json --from jweia --q1` |

자세한 사용법은 [사용 설명서](docs/guide.md#latex-classes-and-page-limits)에 있습니다.

지원 저널 62곳(영어 저널 49곳 — ASCE와 Elsevier의 SJR Q1 SCIE 저널 18곳(`asce_jbe`, `asce_jmce`, `asce_jcem`, `asce_jcce`, `cem_con_res`, `compos_struct`, `structures`, `soil_dyn_earthq`, `energy_build`, `build_environ`, `compos_part_b`, `mech_syst_signal_pr`, `adv_eng_inform`, `tunn_undergr_space`, `reliab_eng_syst_saf`, `probab_eng_mech`, `sustain_cities_soc`, `j_fluids_struct`), 전용 참고문헌 형식을 쓰는 SJR Q1 SCIE 저널 8곳(`cacaie`, `struct_control_hm`, `struct_health_monit`, `earthq_spectra`, `bull_earthq_eng`, `mater_struct`, `build_simul`, `ecam`), 한국콘크리트학회 IJCSM `ijcsm`, 한국강구조학회 IJSS `ijss`, Techno-Press의 Steel and Composite Structures `scs`·Structural Engineering and Mechanics `sem`·Wind and Structures `was`·Computers and Concrete `cac`·Earthquakes and Structures `eas`·Smart Structures and Systems `sss` 등 SCIE 저널 포함 —과 국문 저널 13곳: 대한토목학회논문집 `ksce_kr`, 한국콘크리트학회 논문집 `jkci`, 한국강구조학회 논문집 `jkssc`, 한국지진공학회 논문집 `jeesk`, 대한건축학회논문집 `jaik`, 한국구조물진단유지관리공학회 논문집 `jksmi`, 한국전산구조공학회 논문집 `jcoseik`, 한국건축시공학회지 `jkibc`, 한국방재학회논문집 `jkosham`, 한국건설관리학회 논문집 `kjcem`, 한국풍공학회지 `jweik`, 한국도로학회논문집 `ijhe`, 한국터널지하공간학회 논문집 `jktua`)과 학술대회 76곳(`venue_type: "conference"`: ISSCC `isscc`, VLSI `vlsi_symp`, IEDM `iedm`과 한국정보과학회 우수학술대회 S등급 73곳 전체 — CVPR `cvpr`·ICCV `iccv`·ECCV `eccv`·NeurIPS `neurips`·ICML `icml`·ICLR `iclr`·AAAI `aaai`·KDD `kdd`·ACL `acl`·SIGGRAPH `siggraph`·OSDI `osdi`·IEEE S&P `sp` 등, 생성형 AI가 쓴 본문을 받지 않는 ISMB·OSDI·NSDI·FAST·ATC는 critical 검사, 학술대회별 쪽수 제한·최소 분량·그림·표·참고문헌 수, 익명 심사·체크리스트 안내, 전용 참고문헌 렌더러)의 키 138개는 `paperfactory journals`로, SJR Q1 저널은 `paperfactory journals --q1`로, 한국정보과학회 S등급 학술대회는 `paperfactory journals --kiise S`로 확인할 수 있습니다. 저널별 발행사 지침, 확인 날짜, 추가 확인이 필요한 항목도 공개합니다. [저널 지침 감사 기록](guidelines/SOURCES.md) · [프로젝트 검증 기록](docs/project-review.ko.md)
