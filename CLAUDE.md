# PaperFactory -- AI Research Paper Agent

AI agent that automatically writes civil engineering research papers: user provides a **topic** + **target journal**, and the agent executes a 5-step pipeline from literature review to final manuscript export.

## Supported Fields

구조공학을 중심으로, 아래 토목공학 세부 분야를 지원합니다:
- **구조공학**: RC 구조, 강구조, 합성구조, 내진설계, 풍공학
- **건설관리/자동화**: AI 기반 건설 자동화, 스마트 건설
- **건축재료**: 콘크리트, 강재, 복합재, 지속가능 건축자재
- **구조 신뢰성**: 확률론적 안전성 평가, 리스크 분석
- **건물공학**: 에너지 효율, 실내환경, 건물 성능

## Language Support

- **논문 본문은 영어**: 지원하는 138곳(저널 62곳, 학술대회 76곳) 중 저널 49곳과 학술대회 76곳은 영어다. SCIE·SJR Q1 저널 18곳이 기존 저널의 형식을 그대로 쓴다: ASCE 4곳(`asce_jbe`, `asce_jmce`, `asce_jcem`, `asce_jcce`)은 `asce_jse`와 같은 ASCE Author-Date이고 AI 사용 공개가 필수이며, Elsevier 14곳은 Cement and Concrete Research·Energy and Buildings·Building and Environment·Mechanical Systems and Signal Processing·Advanced Engineering Informatics·Probabilistic Engineering Mechanics가 numbered with titles, Composite Structures·Structures·Soil Dynamics and Earthquake Engineering·Composites Part B·Reliability Engineering & System Safety가 Vancouver, Tunnelling and Underground Space Technology·Journal of Fluids and Structures가 Elsevier Harvard, Sustainable Cities and Society가 APA 7이다 (`energy_build`는 graphical abstract 필수, `compos_struct`는 AI artwork 금지, `reliab_eng_syst_saf`는 초록 200단어, `soil_dyn_earthq`·`energy_build`·`build_environ`·`mech_syst_signal_pr`·`tunn_undergr_space`·`reliab_eng_syst_saf`·`j_fluids_struct`는 highlights 필수). Techno-Press의 SCIE 영문지 Steel and Composite Structures(`scs`)와 Structural Engineering and Mechanics(`sem`)는 2026년 지침을 따른다: 초록 100-250단어, Keywords 5-10개(알파벳순·소문자·세미콜론), 본문 인용은 등장 순 번호 `[1]`, 참고문헌은 `[1] Surname, I.I., Surname, I.I. (Year). Title. Journal Name in Full, 147(4), 04021013. https://doi.org/....`(렌더러 `technopress`, 따옴표·이탤릭·"and" 없음, DOI 끝 마침표), 캡션 `Figure 1.`. 같은 Techno-Press SCIE 영문지 Wind and Structures(`was`, 저작권은 한국풍공학회)·Computers and Concrete(`cac`)·Earthquakes and Structures(`eas`)·Smart Structures and Systems(`sss`)도 같은 지침과 렌더러를 쓴다 (SJR 2025: `was`·`cac`·`sss` Q2, `eas` Q3). 2017년 이후 Techno-Press DOI(10.12989)는 Crossref·doi.org에 메타데이터가 없어 `verify-refs`가 수동 확인 오류로 표시한다. SJR Q1 SCIE 8곳은 전용 렌더러를 쓴다 (제목 대소문자는 변환하지 않는다): Computer-Aided Civil and Infrastructure Engineering(`cacaie`, 2026년부터 Elsevier, APA 7·논문 번호만 표기, 렌더러 `apa`), Bulletin of Earthquake Engineering(`bull_earthq_eng`, 렌더러 `springer_basic`)·Materials and Structures(`mater_struct`, `springer_basic_numbered`)는 Springer Basic `Kim S, Lee J-H (2022) Title. Eng Struct 258(4):1291–1318. https://doi.org/...`, Building Simulation(`build_simul`, 렌더러 `build_simul`) `Kim S, Lee J-H, Park C, et al. (2022). Title. Engineering Structures, 258: 1291–1318.`, Engineering, Construction and Architectural Management(`ecam`, `emerald_harvard`) `Kim, S. and Lee, J.-H. (2022), “Title”, Journal, Vol. 258 No. 4, pp. 1-10, doi: ...`, Structural Control and Health Monitoring(`struct_control_hm`, `wiley_chicago_numbered`) `[1] S. Kim and J.-H. Lee, “Title,” Journal 258, no. 4 (2022): 1291–1318.`, Structural Health Monitoring(`struct_health_monit`, `sage_vancouver`) `1. Kim S, Lee J-H. Title. Eng Struct 2022; 258(4): 1291–1318.`, Earthquake Spectra(`earthq_spectra`, `chicago_author_date`) `Kim, S., and J.-H. Lee. 2022. “Title.” Journal 258, no. 4: 1291–1318.`. 한국 학회의 SCIE 영문지인 International Journal of Concrete Structures and Materials(`ijcsm`, 한국콘크리트학회, Springer Nature 오픈 액세스: 초록 250단어, Keywords 9개 이하, Declarations에 Availability of data and materials·Competing interests 필수)와 International Journal of Steel Structures(`ijss`, 한국강구조학회, Springer Nature: 초록 150-250단어, Keywords 4-6개, 10,000 word-equivalents 권장)는 APA 7 저자-연도(렌더러 `apa`)를 쓰고, Springer Nature 정책상 AI 생성 이미지는 금지된다. KSCE Journal of Civil Engineering(`ksce_jce`)도 2025년부터 Elsevier가 발행하는 **영어** 저널이다.
- **한국어 본문 논문 — 대한토목학회논문집(`ksce_kr`, 별칭 `jksce`)**: 본문은 한국어, 영문 초록·Keywords와 참고문헌·그림/표 캡션은 영어다. 게이트는 가이드라인 데이터를 따른다: 초록 250단어 제한은 **영문 초록**(`abstract_en`)에 적용되고 없으면 critical 실패 (`abstract_language: "en"`), 본문 최소 분량은 6,000단어 대신 **2,500어절** (`min_body_words`), 핵심용어 5개 이하, 참고문헌·캡션에 한글이 있으면 `english_elements` 경고. 참고문헌은 공식 예시 형식(`Surname, I.I., and Surname, I. (Year). "Title." Journal, KSCE, Vol. V, No. N, pp. a-b, https://doi.org/...`, 알파벳순)이고 한국어 문헌은 `(in Korean)`을 붙인다. DOI(10.12652)는 KISTI 등록이라 `verify-refs`가 doi.org로 확인한다. 공식 지침과 게재 관행이 다른 항목(번호식 인용 vs 저자-연도, 초록 200/250단어, 2,500단어 상한)은 `guidelines/SOURCES.md`에 있다. 출력기는 국·영문 이중 원고를 만든다: 제목·초록·핵심용어를 한국어로 쓰고 `title_en`/`authors_en`/`abstract_en`/`keywords_en`(또는 `english` dict)을 채우면 Word/PDF/LaTeX 모두 영문 제목·초록·Keywords 블록을 함께 출력하고, 섹션 라벨(초록, 핵심용어, 참고문헌, 감사의 글 …)을 한국어로 바꾼다. 한국어 여부는 `language`(`"ko"`/`"en"`)로 정하거나 제목·초록·섹션 제목의 한글로 판단한다. PDF는 한글용 TrueType 폰트(Nanum, Noto KR, Un, Baekmuk, 맑은 고딕, AppleMyungjo 또는 `PAPERFACTORY_KOREAN_FONT=<.ttf>`)를 찾아 임베드한다 (없으면 경고 후 비임베드 CID 폰트). 전체 예제: [`examples/demo_ksce_kr`](examples/demo_ksce_kr/README.md) (`finalize --online` 통과).
- **한국어 본문 논문 — 한국콘크리트학회 논문집(`jkci`, 별칭 `kci`)·한국강구조학회 논문집(`jkssc`, 별칭 `kssc`·`kjoss`)**: `ksce_kr`와 같은 국·영문 이중 원고와 게이트(`abstract_language: "en"`, 2,500어절, `english_elements`)를 쓴다. 저널별 차이: JKCI는 영문 초록 15줄(게이트 250단어 추정), 핵심용어 5개 이하, 캡션 `Fig. 1 Title`(마침표 없음), 참고문헌은 저자-연도 쉼표 없이 `(Wang and Roush 2000)`, 알파벳순, `Surname, I. I. (Year) Title. Journal 79(4), 257-269. (In Korean)`, 이해상충은 감사의 글에 쓴다. JKSSC는 영문 초록 **100단어 미만**(게이트 99단어), Key words 5-10개, 번호식 `[1]`(인용 순), `Surname, I.I. (Year) Title, Journal, KSSC, Vol.11, No.1, pp.111-120 (in Korean).`, 이해상충 문장은 원고에 요구하지 않는다. 두 저널 모두 게재 목록에는 DOI가 없지만 `verify-refs`를 위해 DOI를 붙인다 (DOI 10.4334·10.7781은 Crossref 등록). 공식 지침과 게재 관행 차이는 `guidelines/SOURCES.md`.
- **한국어 본문 논문 — 한국지진공학회 논문집(`jeesk`, 별칭 `eesk`)·대한건축학회논문집(`jaik`, 별칭 `aik`)**: 같은 국·영문 이중 원고와 게이트(`abstract_language: "en"`, 2,500어절, `english_elements`)를 쓴다. JEESK는 영문 초록 200단어, 핵심용어 3-6개, 번호식 `[1]`(인용 순), 참고문헌은 NLM/Vancouver 형식 `1. Kim HH, Park JH. Title. J Earthq Eng Soc Korea. 2026 Nov;30(6):241-252.`(렌더러 `nlm`), 캡션 `Fig. 1.`. JAIK는 영문 초록 300단어, 핵심용어 3-8개, 저자-연도 `Kim(2013)`, 알파벳순, `Kim, H. G., Yang, K. H., & Kim, J. P. (2024). Title, *Journal*, 36(6), 553-560.`(렌더러 `jaik`), 캡션 `Figure 1.`, 줄 간격 150%. DOI(10.5000, 10.5659)는 `verify-refs`로 확인한다. 공식 지침과 게재 관행 차이는 `guidelines/SOURCES.md`.
- **한국어 본문 논문 — 한국구조물진단유지관리공학회 논문집(`jksmi`, 별칭 `ksmi`)·한국전산구조공학회 논문집(`jcoseik`, 별칭 `coseik`)**: 같은 국·영문 이중 원고와 게이트(`abstract_language: "en"`, 2,500어절, `english_elements`)를 쓴다. 두 저널 모두 국문 요지도 받는다(JKSMI 50–150단어, COSEIK 400자, 둘 다 논문 끝에 인쇄). JKSMI는 영문 초록 300단어, 핵심용어 3-10개(국·영문 순서 일치), 저자-연도 `(Ha and Park, 2010)`, 알파벳순, `Barone, G., and Frangopol, D. M. (2014), Title, *Structural Safety*, Elsevier, 48, 40–50.`(렌더러 `jksmi`), 한국어 문헌은 `(in Korean)`, 캡션 `Fig. 1 Title`, 이해상충은 감사의 글. COSEIK는 영문 초록 200단어, 핵심용어 3-7개, 저자-연도 `(Go and Kim, 2025)`, 알파벳순, `Elkady, A., Lignos, D.G. (2015) Title, *Earthq. Eng. Struct. Dyn.*, 44(8), pp.1289~1307.`(렌더러 `coseik`, 쪽은 물결표, 논문 번호·전체 쪽수는 `p.N`), `(in Korean)` 없음, 캡션 `Fig. 1 Title`. JKSMI DOI(10.11112)는 KISTI 등록이라 `verify-refs`·`ref-from-doi`가 doi.org 메타데이터를 쓰고, COSEIK DOI(10.7734)는 Crossref 등록이다. 공식 지침과 게재 관행 차이는 `guidelines/SOURCES.md`.
- **한국어 본문 논문 — 한국건축시공학회지(`jkibc`, 별칭 `kibc`)·한국방재학회논문집(`jkosham`, 별칭 `kosham`)**: 같은 국·영문 이중 원고와 게이트(`abstract_language: "en"`, 2,500어절, `english_elements`)를 쓴다. JKIBC는 영문 초록 200단어(150–200), 핵심용어 3-5개, 번호식 `[1]`(인용 순), NLM 형식에 저널 전체 이름과 축약 쪽수 `3. Kim TH, An SJ. Title. Journal of the Korea Institute of Building Construction. 2018 Dec;18(6):577-84. https://doi.org/...`(렌더러 `jkibc`, 모든 저자, 한국어 문헌은 영문 번역 제목만 쓰고 `(in Korean)` 없음), 캡션 `Figure 1. Title`, References 앞에 생성형 AI 사용 공개(`Use of Generative AI`) 필수, Funding·ORCID 절 인쇄. KOSHAM은 영문 초록 300단어(국문 900자), 핵심용어 3-5개, 저자-연도 `(Atkinson and Boore, 2006)`, 알파벳순, `Atkinson, G.M., and Boore, D.M. (2006). Title. Journal, Vol. 96, No. 6, pp. 2181-2205.`(렌더러 `kosham`, 따옴표 없음, 논문 번호는 `Vol. 148, 106850.`), 캡션 `Fig. 1. Title`. JKIBC DOI(10.5345)는 KISTI 등록이라 `verify-refs`·`ref-from-doi`가 doi.org 메타데이터를 쓰고, KOSHAM DOI(10.9798)는 Crossref 등록이다. 공식 지침과 게재 관행 차이는 `guidelines/SOURCES.md`.
- **한국어 본문 논문 — 한국건설관리학회 논문집(`kjcem`, 별칭 `kicem`)·한국풍공학회지(`jweik`, 별칭 `weik`)**: 같은 국·영문 이중 원고와 게이트(`abstract_language: "en"`, 2,500어절, `english_elements`)를 쓴다. KJCEM은 영문 초록 250단어, 핵심용어 3-5개, 논문 끝에 국문 요약·키워드, 저자-연도 `(Kim, 2005)`, 알파벳순, `Fischler, M.A., and Bolles, R.C. (1981). "Title." *Communications of the ACM*, 24(6), 381-395. https://dx.doi.org/...`(렌더러 `kjcem`, 학회지는 `Journal, KICEM, 14(3), 71-75.`, `(in Korean)` 없음), 캡션 `Fig. 1. Title`, ORCID 절, 단어 상한 10,000. JWEIK는 영문 초록 300단어(국문 600자), 핵심용어 10개 이하, 번호식 `(1,2)`(인용 순), `1. Lee, S. and Ham, H.J., “Title”, Journal of the Architectural Institute of Korea, Vol.27, No.1, pp.77-84, 2011.`(렌더러 `weik`, 저널 전체 이름, 연도는 끝, DOI는 마지막 마침표 뒤), 캡션 `Fig. 1 Title`(마침표 없음). KJCEM DOI(10.6106, 2018년 이후)는 KISTI 등록이라 `verify-refs`·`ref-from-doi`가 doi.org 메타데이터를 쓰고, JWEIK DOI(10.37109)는 Crossref 등록이지만 소속 기관이 첫 저자로 들어 있어 `verify-refs`가 걸러 낸다. 공식 지침과 게재 관행 차이는 `guidelines/SOURCES.md`.
- **한국어 본문 논문 — 한국도로학회논문집(`ijhe`, 별칭 `ksre`)·한국터널지하공간학회 논문집(`jktua`, 별칭 `kta`)**: 같은 국·영문 이중 원고와 게이트(`abstract_language: "en"`, 2,500어절, `english_elements`)를 쓴다. IJHE는 영문 초록만 150–200단어(게이트 200단어), Keywords 4-6개, 영문 Conclusions, 저자-연도 `(Lee and Kim)`, 알파벳순, `Martilla, J. A. and James, J. C. (1977). "Title." Journal of Marketing, Vol. 41, No. 1, pp. 77-79.`(렌더러 `ijhe`, 띄어 쓴 이니셜, 두 저자는 `and`, 저서·학위논문은 따옴표 없이 쉼표, 논문 번호는 그대로), 한국어 문헌은 `(in Korean)`, 캡션 `Fig. 1. Title`. JKTA는 국·영문 초록 약 200단어(게이트 250단어), 주요어 5개 이하, 저자 기여도(국문, CRediT) 필수, 저자-연도 `(Hong, 2010)`, 알파벳순 목록에 일련번호 `1. Lee, Y.J., Bassett, R.H. (2007), “Title”, Tunnelling and Underground Space Technology, Vol. 22, No. 3, pp. 325-342.`(렌더러 `jkta`, 논문 번호는 `Art. 107077.`, DOI는 마지막 마침표 뒤), 캡션 `Fig. 1. Title`. IJHE DOI(10.7855)는 Crossref 등록이고, JKTA DOI(10.9711)는 KISTI 등록이라 `verify-refs`·`ref-from-doi`가 doi.org 메타데이터를 쓴다. 공식 지침과 게재 관행 차이는 `guidelines/SOURCES.md`.
- **학술대회 (`venue_type: "conference"`, 76곳)**: ISSCC(`isscc`)·VLSI Symposium(`vlsi_symp`)·IEDM(`iedm`)과 한국정보과학회 우수학술대회 S등급(`indexing.kiise_grade`, 2024년 목록) 73곳 전체: CVPR(`cvpr`)·ICCV(`iccv`)·ECCV(`eccv`)·NeurIPS(`neurips`)·ICML(`icml`)·ICLR(`iclr`)·AAAI(`aaai`)·KDD(`kdd`)와 아래 표의 65곳(ACL·EMNLP·NAACL, ISMB, MICCAI, PL·이론·보안·SE·시스템·아키텍처·네트워크·DB·IR·HCI·그래픽스 학회). USENIX ATC는 2025년에 끝나 `usenix_atc`는 ACM SIGOPS ATC 2026 공고를 따르고 KIISE 등급의 불확실성은 `indexing.note`에 적었다. SODA는 siam.org를 읽지 못해 글꼴·여백·AI 정책이 비어 있다(추정하지 않는다). 저널은 `venue_type`이 없으면 `"journal"`이다. 학술대회 가이드라인은 최소 기준을 학회별로 정한다(`min_body_words`·`min_figures`·`min_tables`·`min_references`; 예: ISSCC 1,300단어·그림 7개·표 0개·참고문헌 8편, NeurIPS 3,500단어·3·2·30편 — ISSCC 그림 7개만 규정이고 나머지는 게재 논문 표본에서 정한 PaperFactory 하한). `page_limit`은 쪽수 경고(`check --compile`과 LaTeX를 포함한 `finalize`는 pdflatex로 조판한 쪽수, 그 밖에는 추정), `anonymous_review`는 심사용 사본에서 저자·소속·감사의 글·연구비를 지우라는 체크리스트 알림이고 `export --blind`/`finalize --blind`가 그 사본을 `review/` 폴더에 만든다 (본문에 남은 이름·자기 식별 표현은 경고만 하므로 직접 고친다; 그림은 `review/blinded_figures/`에 이름·메타데이터 없이 복사된다), `submission_notes.checklist`(NeurIPS Paper Checklist, AAAI Reproducibility Checklist)는 체크리스트 항목이다. CVPR LLM Usage Statement·ICLR AI use statement·ICML AI Disclosure Statement(2027년부터)·ACM(KDD)·IEEE 공개 정책 때문에 이 학회들에서는 생성형 AI 선언이 critical이다. 생성형 AI가 쓴 본문을 받지 않는 학회(ISMB·OSDI·NSDI·FAST·ATC, `submission_notes.ai_text_prohibited: true`와 `ai_text_rule`)에서는 `check_paper()`의 critical `ai_text_policy`가 실패한다 — 저자가 본문을 직접 쓰고 `paper_content["text_authorship"] = "human"`을 넣어야 통과한다 (UIST는 "avoid" 권고라 제외). 참고문헌 렌더러는 `ieee`(ISSCC·VLSI·IEDM, VLSI·IEDM은 제목 없는 형식 `[1] Z. Zhou et al., IEEE TED, vol. 71, no. 8, pp. 4445–4452, 2024, doi: ...`), `cvf`(CVPR·ICCV·NeurIPS `[18] Ondřej Chum and Jiří Matas. Title. Journal, 30(8):1472–1482, 2008.`), `iclr`, `icml`, `lncs`(ECCV `23. Geiger, A., Lenz, P.: Title. Journal **32**(11), 1231–1237 (2013)`), `aaai`, `acm`(KDD 등 ACM 학회; PACMPL의 POPL·PLDI·OOPSLA·ICFP는 `references.renderer_options` `{"doi_format": "doi:{doi}", "month": true}`로 `(Oct. 1979)`와 `doi:10...`을 출력), `ieeetran`(NDSS·S&P·ASE·ICSE·HPCA·MICRO·RTAS·RTSS·INFOCOM·ICDE·ICDM, 모든 저자와 `, and`), `acl`(ACL·EMNLP·NAACL `Jeff Johnson, Matthijs Douze, and Hervé Jégou. 2021. Title. Journal, 7(3):535–547.`), `lipics`(LICS·SoCG `16 David Kirkpatrick. Title. Journal, 12(1):28–35, 1983. doi:10.1137/0212002.`), `alpha`(FOCS·STOC `[BDS22] ...`), `acmtog`(SIGGRAPH·SIGGRAPH Asia, 번호 없는 ACM), `vgtc`(IEEE VR·ISMAR·IEEE VIS `[2] F. Amini, N. H. Riche, and P. Irani. Title. Journal, 23(1):501–510, 2017. doi: 10...`), `oup`(ISMB, Bioinformatics 저자-연도 `Li H. Title. Bioinformatics 2018;34:3094–100.`)이다. `lncs`는 DOI 앞에 마침표를 찍는다(`(2023). https://doi.org/...`). LaTeX는 61개 학회에서 가이드라인 `formatting.latex`의 클래스(`acmart` 35·`IEEEtran` 11·`llncs` 5·스타일 파일 10)로 출력한다. 스타일 파일은 `.tex` 옆에 두면 자동으로 쓰이고, 없으면 파일 이름과 주소를 한 줄로 알려 준다. `short_title`(머리글 제목)과 `ccs_concepts`(ACM CCS 블록)는 선택 필드다. S등급 목록: `paperfactory journals --kiise S`.
- 사용자와의 대화는 항상 **한국어**, 논문 내용은 **영어**

## Usage

사용자가 **연구 주제**와 **타겟 저널**을 제시하면, 아래 5단계 파이프라인을 순차적으로 수행합니다.

## Supported Journals

| Journal | Key | Guideline File |
|---------|-----|----------------|
| ASCE Journal of Structural Engineering | `asce_jse` | `guidelines/asce_jse.json` |
| ACI Structural Journal | `aci_sj` | `guidelines/aci_sj.json` |
| Journal of Wind Engineering and Industrial Aerodynamics | `jweia` | `guidelines/jweia.json` |
| Journal of Building Engineering | `jbe` | `guidelines/jbe.json` |
| Engineering Structures | `eng_structures` | `guidelines/eng_structures.json` |
| Earthquake Engineering & Structural Dynamics | `eesd` | `guidelines/eesd.json` |
| Thin-Walled Structures | `thin_walled` | `guidelines/thin_walled.json` |
| Cement and Concrete Composites | `cem_con_comp` | `guidelines/cem_con_comp.json` |
| Computers & Structures | `comput_struct` | `guidelines/comput_struct.json` |
| Automation in Construction | `autom_constr` | `guidelines/autom_constr.json` |
| Structural Safety | `struct_safety` | `guidelines/struct_safety.json` |
| Construction and Building Materials | `const_build_mat` | `guidelines/const_build_mat.json` |
| KSCE Journal of Civil Engineering | `ksce_jce` | `guidelines/ksce_jce.json` |
| 대한토목학회논문집 (KSCE J. Civ. Environ. Eng. Res., 한국어) | `ksce_kr` | `guidelines/ksce_kr.json` |
| 한국콘크리트학회 논문집 (J. Korea Concr. Inst., 한국어) | `jkci` | `guidelines/jkci.json` |
| 한국강구조학회 논문집 (J. Korean Soc. Steel Constr., 한국어) | `jkssc` | `guidelines/jkssc.json` |
| 한국지진공학회 논문집 (J. Earthq. Eng. Soc. Korea, 한국어) | `jeesk` | `guidelines/jeesk.json` |
| 대한건축학회논문집 (J. Archit. Inst. Korea, 한국어) | `jaik` | `guidelines/jaik.json` |
| 한국구조물진단유지관리공학회 논문집 (J. Korea Inst. Struct. Maint. Insp., 한국어) | `jksmi` | `guidelines/jksmi.json` |
| 한국전산구조공학회 논문집 (J. Comput. Struct. Eng. Inst. Korea, 한국어) | `jcoseik` | `guidelines/jcoseik.json` |
| 한국건축시공학회지 (J. Korea Inst. Build. Constr., 한국어) | `jkibc` | `guidelines/jkibc.json` |
| 한국방재학회논문집 (J. Korean Soc. Hazard Mitig., 한국어) | `jkosham` | `guidelines/jkosham.json` |
| 한국건설관리학회 논문집 (Korean J. Constr. Eng. Manag., 한국어) | `kjcem` | `guidelines/kjcem.json` |
| 한국풍공학회지 (J. Wind Eng. Inst. Korea, 한국어) | `jweik` | `guidelines/jweik.json` |
| 한국도로학회논문집 (Int. J. Highw. Eng., 한국어) | `ijhe` | `guidelines/ijhe.json` |
| 한국터널지하공간학회 논문집 (J. Korean Tunn. Undergr. Sp. Assoc., 한국어) | `jktua` | `guidelines/jktua.json` |
| Buildings (MDPI) | `buildings_mdpi` | `guidelines/buildings_mdpi.json` |
| Int. J. Concrete Structures and Materials (SCIE, 한국콘크리트학회) | `ijcsm` | `guidelines/ijcsm.json` |
| Int. J. Steel Structures (SCIE, 한국강구조학회) | `ijss` | `guidelines/ijss.json` |
| Steel and Composite Structures (SCIE, Techno-Press) | `scs` | `guidelines/scs.json` |
| Structural Engineering and Mechanics (SCIE, Techno-Press) | `sem` | `guidelines/sem.json` |
| Wind and Structures (SCIE, Techno-Press) | `was` | `guidelines/was.json` |
| Computers and Concrete (SCIE, Techno-Press) | `cac` | `guidelines/cac.json` |
| Earthquakes and Structures (SCIE, Techno-Press) | `eas` | `guidelines/eas.json` |
| Smart Structures and Systems (SCIE, Techno-Press) | `sss` | `guidelines/sss.json` |
| J. Constructional Steel Research | `steel_comp_struct` | `guidelines/steel_comp_struct.json` |
| ASCE Journal of Bridge Engineering | `asce_jbe` | `guidelines/asce_jbe.json` |
| ASCE Journal of Materials in Civil Engineering | `asce_jmce` | `guidelines/asce_jmce.json` |
| ASCE Journal of Construction Engineering and Management | `asce_jcem` | `guidelines/asce_jcem.json` |
| ASCE Journal of Computing in Civil Engineering | `asce_jcce` | `guidelines/asce_jcce.json` |
| Cement and Concrete Research | `cem_con_res` | `guidelines/cem_con_res.json` |
| Composite Structures | `compos_struct` | `guidelines/compos_struct.json` |
| Structures | `structures` | `guidelines/structures.json` |
| Soil Dynamics and Earthquake Engineering | `soil_dyn_earthq` | `guidelines/soil_dyn_earthq.json` |
| Energy and Buildings | `energy_build` | `guidelines/energy_build.json` |
| Building and Environment | `build_environ` | `guidelines/build_environ.json` |
| Composites Part B: Engineering | `compos_part_b` | `guidelines/compos_part_b.json` |
| Mechanical Systems and Signal Processing | `mech_syst_signal_pr` | `guidelines/mech_syst_signal_pr.json` |
| Advanced Engineering Informatics | `adv_eng_inform` | `guidelines/adv_eng_inform.json` |
| Tunnelling and Underground Space Technology | `tunn_undergr_space` | `guidelines/tunn_undergr_space.json` |
| Reliability Engineering & System Safety | `reliab_eng_syst_saf` | `guidelines/reliab_eng_syst_saf.json` |
| Probabilistic Engineering Mechanics | `probab_eng_mech` | `guidelines/probab_eng_mech.json` |
| Sustainable Cities and Society | `sustain_cities_soc` | `guidelines/sustain_cities_soc.json` |
| Journal of Fluids and Structures | `j_fluids_struct` | `guidelines/j_fluids_struct.json` |
| Computer-Aided Civil and Infrastructure Engineering | `cacaie` | `guidelines/cacaie.json` |
| Structural Control and Health Monitoring | `struct_control_hm` | `guidelines/struct_control_hm.json` |
| Structural Health Monitoring | `struct_health_monit` | `guidelines/struct_health_monit.json` |
| Earthquake Spectra | `earthq_spectra` | `guidelines/earthq_spectra.json` |
| Bulletin of Earthquake Engineering | `bull_earthq_eng` | `guidelines/bull_earthq_eng.json` |
| Materials and Structures | `mater_struct` | `guidelines/mater_struct.json` |
| Building Simulation | `build_simul` | `guidelines/build_simul.json` |
| Engineering, Construction and Architectural Management | `ecam` | `guidelines/ecam.json` |
| IEEE Int. Solid-State Circuits Conference (학술대회) | `isscc` | `guidelines/isscc.json` |
| Symposium on VLSI Technology and Circuits (학술대회) | `vlsi_symp` | `guidelines/vlsi_symp.json` |
| IEEE Int. Electron Devices Meeting (학술대회) | `iedm` | `guidelines/iedm.json` |
| CVPR (학술대회, KIISE S) | `cvpr` | `guidelines/cvpr.json` |
| ICCV (학술대회, KIISE S) | `iccv` | `guidelines/iccv.json` |
| ECCV (학술대회, KIISE S) | `eccv` | `guidelines/eccv.json` |
| NeurIPS (학술대회, KIISE S) | `neurips` | `guidelines/neurips.json` |
| ICML (학술대회, KIISE S) | `icml` | `guidelines/icml.json` |
| ICLR (학술대회, KIISE S) | `iclr` | `guidelines/iclr.json` |
| AAAI (학술대회, KIISE S) | `aaai` | `guidelines/aaai.json` |
| KDD (학술대회, KIISE S) | `kdd` | `guidelines/kdd.json` |
| ACL (학술대회, KIISE S) | `acl` | `guidelines/acl.json` |
| EMNLP (학술대회, KIISE S) | `emnlp` | `guidelines/emnlp.json` |
| NAACL (학술대회, KIISE S) | `naacl` | `guidelines/naacl.json` |
| ISMB (학술대회, KIISE S) | `ismb` | `guidelines/ismb.json` |
| MICCAI (학술대회, KIISE S) | `miccai` | `guidelines/miccai.json` |
| ICFP (학술대회, KIISE S) | `icfp` | `guidelines/icfp.json` |
| OOPSLA (학술대회, KIISE S) | `oopsla` | `guidelines/oopsla.json` |
| POPL (학술대회, KIISE S) | `popl` | `guidelines/popl.json` |
| PLDI (학술대회, KIISE S) | `pldi` | `guidelines/pldi.json` |
| CAV (학술대회, KIISE S) | `cav` | `guidelines/cav.json` |
| LICS (학술대회, KIISE S) | `lics` | `guidelines/lics.json` |
| FOCS (학술대회, KIISE S) | `focs` | `guidelines/focs.json` |
| STOC (학술대회, KIISE S) | `stoc` | `guidelines/stoc.json` |
| SODA (학술대회, KIISE S) | `soda` | `guidelines/soda.json` |
| SoCG (학술대회, KIISE S) | `socg` | `guidelines/socg.json` |
| PODC (학술대회, KIISE S) | `podc` | `guidelines/podc.json` |
| CRYPTO (학술대회, KIISE S) | `crypto` | `guidelines/crypto.json` |
| EUROCRYPT (학술대회, KIISE S) | `eurocrypt` | `guidelines/eurocrypt.json` |
| CCS (학술대회, KIISE S) | `ccs` | `guidelines/ccs.json` |
| NDSS (학술대회, KIISE S) | `ndss` | `guidelines/ndss.json` |
| IEEE S&P (학술대회, KIISE S) | `sp` | `guidelines/sp.json` |
| USENIX Security (학술대회, KIISE S) | `usenix_security` | `guidelines/usenix_security.json` |
| ASE (학술대회, KIISE S) | `ase` | `guidelines/ase.json` |
| FSE (학술대회, KIISE S) | `fse` | `guidelines/fse.json` |
| ICSE (학술대회, KIISE S) | `icse` | `guidelines/icse.json` |
| ISSTA (학술대회, KIISE S) | `issta` | `guidelines/issta.json` |
| OSDI (학술대회, KIISE S) | `osdi` | `guidelines/osdi.json` |
| NSDI (학술대회, KIISE S) | `nsdi` | `guidelines/nsdi.json` |
| FAST (학술대회, KIISE S) | `fast` | `guidelines/fast.json` |
| ATC (학술대회, KIISE S) | `usenix_atc` | `guidelines/usenix_atc.json` |
| SOSP (학술대회, KIISE S) | `sosp` | `guidelines/sosp.json` |
| EuroSys (학술대회, KIISE S) | `eurosys` | `guidelines/eurosys.json` |
| SIGMETRICS (학술대회, KIISE S) | `sigmetrics` | `guidelines/sigmetrics.json` |
| ASPLOS (학술대회, KIISE S) | `asplos` | `guidelines/asplos.json` |
| HPCA (학술대회, KIISE S) | `hpca` | `guidelines/hpca.json` |
| ISCA (학술대회, KIISE S) | `isca` | `guidelines/isca.json` |
| MICRO (학술대회, KIISE S) | `micro` | `guidelines/micro.json` |
| PACT (학술대회, KIISE S) | `pact` | `guidelines/pact.json` |
| DAC (학술대회, KIISE S) | `dac` | `guidelines/dac.json` |
| SC (학술대회, KIISE S) | `sc` | `guidelines/sc.json` |
| PPoPP (학술대회, KIISE S) | `ppopp` | `guidelines/ppopp.json` |
| RTAS (학술대회, KIISE S) | `rtas` | `guidelines/rtas.json` |
| RTSS (학술대회, KIISE S) | `rtss` | `guidelines/rtss.json` |
| CoNEXT (학술대회, KIISE S) | `conext` | `guidelines/conext.json` |
| INFOCOM (학술대회, KIISE S) | `infocom` | `guidelines/infocom.json` |
| MobiCom (학술대회, KIISE S) | `mobicom` | `guidelines/mobicom.json` |
| MobiSys (학술대회, KIISE S) | `mobisys` | `guidelines/mobisys.json` |
| SIGCOMM (학술대회, KIISE S) | `sigcomm` | `guidelines/sigcomm.json` |
| ICDE (학술대회, KIISE S) | `icde` | `guidelines/icde.json` |
| SIGMOD (학술대회, KIISE S) | `sigmod` | `guidelines/sigmod.json` |
| PODS (학술대회, KIISE S) | `pods` | `guidelines/pods.json` |
| VLDB (학술대회, KIISE S) | `vldb` | `guidelines/vldb.json` |
| ICDM (학술대회, KIISE S) | `icdm` | `guidelines/icdm.json` |
| CIKM (학술대회, KIISE S) | `cikm` | `guidelines/cikm.json` |
| SIGIR (학술대회, KIISE S) | `sigir` | `guidelines/sigir.json` |
| WSDM (학술대회, KIISE S) | `wsdm` | `guidelines/wsdm.json` |
| WWW (학술대회, KIISE S) | `www` | `guidelines/www.json` |
| CHI (학술대회, KIISE S) | `chi` | `guidelines/chi.json` |
| UIST (학술대회, KIISE S) | `uist` | `guidelines/uist.json` |
| SIGGRAPH (학술대회, KIISE S) | `siggraph` | `guidelines/siggraph.json` |
| SIGGRAPH Asia (학술대회, KIISE S) | `siggraph_asia` | `guidelines/siggraph_asia.json` |
| IEEE VR (학술대회, KIISE S) | `ieee_vr` | `guidelines/ieee_vr.json` |
| ISMAR (학술대회, KIISE S) | `ismar` | `guidelines/ismar.json` |
| IEEE VIS (학술대회, KIISE S) | `ieee_vis` | `guidelines/ieee_vis.json` |
| UbiComp (학술대회, KIISE S) | `ubicomp` | `guidelines/ubicomp.json` |

저널 키는 대소문자를 구분하지 않으며 별칭도 허용된다 (`jcsr` → `steel_comp_struct`, `cbm`, `ccc`, `aic`, `engstruct`, `buildings`, `ksce`, `jksce`·`ksce_jcer` → `ksce_kr`, `kci` → `jkci`, `kssc`·`kjoss` → `jkssc`, `eesk` → `jeesk`, `aik` → `jaik`, `ksmi` → `jksmi`, `coseik` → `jcoseik`, `kibc` → `jkibc`, `kosham` → `jkosham`, `kicem` → `kjcem`, `weik` → `jweik`, `ksre` → `ijhe`, `kta` → `jktua`). 가이드라인은 **반드시** `utils.guidelines.load_guideline()`으로 읽는다 (JSON 파일을 직접 열지 않는다). 잘못된 키는 `UnknownJournalError`와 함께 가장 가까운 키를 제안한다. 유효한 키 목록: `paperfactory journals`. 각 가이드라인 값의 출처(공식 Guide for Authors 등)와 확인 날짜, 미확인 항목은 `guidelines/SOURCES.md`에 있다. 가이드라인 값을 바꿀 때는 출처를 함께 기록한다.

---

## Pipeline (5 Steps)

사용자가 주제와 저널을 말하면, 아래 단계를 **순차적으로** 실행합니다.
각 단계 완료 후 결과를 사용자에게 보여주고 **승인/수정 의견**을 받은 뒤 다음 단계로 진행합니다.

**진행 상태 기록 (필수)**
- 시작할 때 `paperfactory new -t "<주제>" -j <저널>`로 run을 만들고 출력된 `RUN_ID`를 기억해 둔다 (생성 즉시 저장된다). 이후 모든 단계 명령에 `-r RUN_ID`를 명시한다 — "가장 최근 run"에 의존하지 않는다 (`paperfactory runs`로 목록 확인).
- 사용자가 단계를 승인하면 `paperfactory step complete -r RUN_ID <출력 옵션> --note "<승인 내용>"`으로 기록한다. 긴 단계(특히 Step 1) 도중에는 `paperfactory step save -r RUN_ID <출력 옵션>`으로 중간 저장한다.
- 각 단계는 아래 출력만 받는다 (다른 단계의 출력이나 잘못된 이름은 거부되며 허용 목록이 출력된다). 완료 시 품질 게이트 경고가 표시되고, `--strict`를 주면 게이트를 통과하지 못한 단계는 완료되지 않는다. 현재 단계의 게이트는 `paperfactory status -r RUN_ID`로 확인한다.

| 단계 | CLI 출력 옵션 | Python `complete_step()` 키워드 | 품질 게이트 |
|------|---------------|----------------------------------|-------------|
| 1 `literature_review` | `--references refs.json` (JSON 목록, paper JSON, `.bib`, 또는 한 줄에 하나인 텍스트) | `references=[...]` | 15편 이상, 50% 이상이 최근 5년 |
| 2 `research_design` | `--design design.json` | `research_design={"title", "hypothesis", "methodology", "novelty", "figures": [...], "tables": [...]}` | novelty, Figure 계획 6개 이상, Table 계획 3개 이상 |
| 3 `code_execution` | `--figures outputs/figures` (폴더 또는 쉼표 구분 파일), `--code-outputs code.json` | `figure_paths=[...]`, `code_outputs={...}` | 실제 존재하는 Figure 파일 6개 이상 |
| 4 `result_analysis` | `--analysis analysis.json` | `analysis_results={"comparisons": [...], "limitations": [...], ...}` | 기존 연구 비교 3건 이상, 한계점 3개 이상 |
| 5 `paper_writing` | `--paper paper.json` | `paper_content={...}` | `check_paper()` critical 항목 통과 |

---

### Step 1: Literature Review (문헌 조사)

**Procedure**
1. 해당 저널의 가이드라인을 `utils.guidelines.load_guideline(<journal>)`로 읽는다 (JSON 파일을 직접 열지 않는다).
2. 주제 관련 검색 키워드를 여러 조합으로 도출한다.
3. **WebSearch** 도구를 사용하여 실제 학술 논문을 검색한다 (Google Scholar, ScienceDirect, Scopus 등).
4. 찾은 논문마다 **WebFetch**로 상세 정보를 확인한다 (제목, 저자, 연도, 저널, DOI).
5. 참고문헌 문자열은 손으로 쓰지 않고 DOI로부터 생성한다: `paperfactory ref-from-doi <DOI ...> -j <journal>` (Crossref 메타데이터 사용). `paperfactory find-refs "<영어 주제>" -j <journal> -o refs.json`은 OpenAlex에서 찾은 논문을 Crossref로 확인해 저널 형식으로 쓰므로 2-5를 대신할 수 있다 (`-p`/`-r`/`--doi`는 목록이 빠뜨린 공통 인용 문헌). 나온 논문도 읽은 것만 인용한다.
6. 최소 **15편** 이상의 실제 논문을 수집한다.
7. 수집한 목록을 `paperfactory verify-refs -p refs.json --strict` (또는 `-r RUN_ID`)로 검증한다. 제목과 제1저자가 같은 항목의 틀린 서지는 `--fix -j <journal> -o FILE`이 등록된 기록으로 고친다. `MISM`(제목/저자 불일치), `404`(존재하지 않는 DOI), `NODOI` 항목은 고치거나 제외한다 — 검증을 통과하지 못한 논문은 쓰지 않는다. 철회된 논문은 `RETRACTED:`로 시작하는 `MISM`이며 반드시 뺀다. DOI가 없는 표준·단행본·보고서·학위논문·웹·학술대회 논문은 **사람이 원문을 직접 확인한 뒤에만** `paper_content["manually_verified_references"]`에 참고문헌 문자열(또는 고유한 일부)을 넣으면 `finalize --online`을 통과하고 보고서에 이름이 남는다. 학술지 논문에는 쓸 수 없다.
8. 연구 gap 분석, state-of-the-art 정리, 사용 가능한 데이터셋을 파악한다.
9. 결과를 사용자에게 보여주고 승인/수정을 받는다. 승인되면 `paperfactory step complete -r RUN_ID --references refs.json --note "<승인 내용>"` (수집 도중에는 `step save`로 중간 저장).

**Quality Criteria**
- 최소 15편 이상의 논문 수집
- 수집 논문의 50% 이상이 최근 5년 이내 출판
- 모든 논문에 DOI 포함 (가능한 경우)
- **절대 논문을 지어내지 않는다** -- WebSearch로 찾고 `verify-refs`로 Crossref와 대조해 통과한 실제 논문만 포함
- 논문에 인용하는 수치·결론은 해당 논문에서 직접 확인한 것만 쓴다 (기억이나 추정으로 쓰지 않는다)

**Failure Handling**
- 검색 결과가 15편 미만이면 키워드를 수정/확장하여 재검색한다.
- 3회 재검색 후에도 부족하면 관련 분야로 범위를 넓힌다.

---

### Step 2: Research Design (연구 설계)

**Procedure**
1. Step 1의 문헌 조사 결과를 바탕으로 연구 가설, 방법론, 실험 계획을 수립한다.
2. 논문 제목, 연구 목적, 가설, 방법론(모델/알고리즘), 데이터 계획을 구체화한다.
3. 저널의 scope에 맞는 연구 방향을 설정한다.
4. 예상 Figure(최소 6개) / Table(최소 3개) 목록을 정리한다.
5. 결과를 사용자에게 보여주고 승인/수정을 받는다. 승인되면 설계를 `design.json`(`title`, `hypothesis`, `methodology`, `novelty`, `figures`, `tables` 키)으로 저장하고 `paperfactory step complete -r RUN_ID --design design.json --note "<승인 내용>"`.

**Quality Criteria**
- 명확한 novelty statement 포함 (기존 연구 대비 차별점)
- 최소 6개의 Figure 계획
- 최소 3개의 Table 계획
- 저널 scope와의 적합성 확인

**Failure Handling**
- Novelty가 약하다고 판단되면 대안적 연구 각도를 제시한다.
- 사용자와 협의하여 연구 방향을 조정한다.

---

### Step 3: Code Execution (코드 실행)

**Procedure**
1. 연구 설계에 따라 Python 연구 코드를 작성한다.
2. `utils/figure_utils.py`의 `setup_style()`을 스크립트 상단에서 호출한다.
3. **Bash** 도구로 코드를 직접 실행한다.
4. 에러가 발생하면 직접 디버깅하고 수정하여 재실행한다.
5. 결과 데이터는 `outputs/data/`에, 그림은 `outputs/figures/`에 저장한다.
6. `figure_utils.save_figure()`로 Figure를 저장한다 (기본 DPI=300 PNG; `save_figure(fig, name, journal_key="<journal>")`는 저널 artwork 규정의 해상도·형식(예: ACI는 EPS/TIFF, Elsevier line art 1000 dpi 또는 벡터 PDF)으로 저장하고, `get_figsize("single", journal_key=...)`는 저널 단 폭(예: 90 mm)을 쓴다).
7. 실행 결과와 생성된 Figure를 사용자에게 보여주고 승인/수정을 받는다. 승인되면 `paperfactory step complete -r RUN_ID --figures <이 논문의 Figure 파일들> --code-outputs code.json --note "<승인 내용>"` (`outputs/figures/`에 다른 논문의 그림이 섞여 있으면 폴더 대신 파일 목록을 쉼표로 준다).

**Allowed Packages**
- 기본: `numpy`, `pandas`, `scipy`, `matplotlib`, `seaborn`, `scikit-learn`
- ML/DL: `xgboost`, `lightgbm`, `tensorflow`, `keras`, PyTorch (`pip install torch`, `import torch`; PyPI의 `pytorch`는 다른 패키지)
- 시각화: `plotly`
- 구조해석: `openseespy`
- 신호처리: PyWavelets (`pip install PyWavelets`, `import pywt`)
- 이 패키지들은 PaperFactory 의존성이 아니다: 처음 쓸 때 `python -c "import <module>"`로 확인하고 없으면 위 배포 이름으로 설치한다 (설치 실패는 5회 디버깅 횟수에 넣지 않는다).

**Code Rules**
- 공개 데이터셋 사용. 불가능하면 현실적인 합성 데이터를 생성한다.
- 모든 Figure는 `utils/figure_utils.py`를 통해 생성한다 (일관된 스타일 보장).
- 최소 **6개** 이상의 Figure를 생성한다.
- 재현성을 위해 모든 난수에 `random_seed`를 고정한다 (예: `np.random.seed(42)`).
- 모든 수치 결과를 stdout으로 출력한다.

**Failure Handling**
- 에러 시 최대 **5회** 디버깅/재실행을 시도한다.
- 5회 시도 후에도 실패하면 에러 내용과 시도한 해결 방법을 사용자에게 보고한다.

---

### Step 4: Result Analysis (결과 분석)

**Procedure**
1. Step 3의 실행 결과(stdout, 생성된 데이터/그림)를 학술적으로 해석한다.
2. 통계적 유의성을 검증한다 (p-value, confidence interval, effect size). 검정은 `utils.research_advisor.recommend_statistical_tests()`로 고르고 `utils/stats_utils.py`로 실행한다 (statistic, p, CI, 검정에 맞는 effect size를 담은 JSON 직렬화 가능한 dict → `analysis.json`에 그대로 저장, `format_apa()`로 원고 문장 생성). 비교가 여러 개면 `p_adjust()`(Holm 기본, BH)로 보정한다.
   - **CV fold 점수를 일반 paired t-test / repeated-measures ANOVA / Wilcoxon에 넣지 않는다**: fold끼리 학습 데이터가 겹쳐 독립이 아니므로 귀무가설이 참이어도 10x10-fold에서 약 60%가 "유의"하게 나온다. 같은 fold에서 평가한 모델 비교는 `corrected_resampled_ttest(a, b, n_folds=k, n_repeats=r)`(Nadeau & Bengio, 2003), 5x2cv는 `paired_5x2cv_ttest()`(Dietterich, 1998), 모델이 3개 이상이면 쌍별 검정 후 Holm 보정을 쓴다 (advisor에 `design="cv", cv_folds=k, n_repeats=r`를 준다).
   - 하나의 분류 test set: `mcnemar_test()`. 독립 단위(데이터셋, 건물, 풍향, 시험체) 위의 비교: `wilcoxon_test()`(2개), `friedman_test()`(3개 이상, Holm 보정 Wilcoxon post-hoc). 오차 지표의 CI: `bootstrap_ci((y_true, y_pred), metric)` (고정 seed, 상관된 관측은 `groups=`로 cluster bootstrap).
3. 기존 연구 대비 성능/결과를 비교 분석한다 (최소 3건).
4. 연구의 한계점을 식별한다 (최소 3개).
5. Results & Discussion 섹션의 초안을 작성한다.
6. 결과를 사용자에게 보여주고 승인/수정을 받는다. 승인되면 `analysis.json`(`comparisons`, `limitations` 목록과 통계 결과)을 저장하고 `paperfactory step complete -r RUN_ID --analysis analysis.json --note "<승인 내용>"`.

**Quality Criteria**
- 모든 주장에 수치적 근거 포함 (numbers backing claims)
- p-value에는 effect size와 CI를 함께 보고하고, 다중 비교는 보정한다 (CV fold 점수에는 보정된 검정만)
- 기존 연구와 최소 **3건** 이상 비교
- 최소 **3개** 이상의 한계점 명시
- Step 5 원고에서도 확인된다: `check_paper()`의 `prior_comparisons`(인용이 붙은 비교 문장, Introduction 제외)와 `limitations`(Limitations 소절의 항목 또는 한계 문장) 경고. `paper_content["comparisons"]` / `["limitations"]` 목록(analysis.json과 같은 내용)을 주면 그 개수를 쓴다.

**Failure Handling**
- 결과가 가설과 크게 다를 경우 원인 분석을 수행한다.
- 필요시 Step 3로 돌아가 코드/파라미터를 수정한다: `paperfactory step revert -r RUN_ID --to code_execution --note "<이유>"` (Step 3·4의 저장된 출력은 지워지고, 이전 상태는 run 폴더의 `pipeline_state.before_revert_<시각>.json`에 남는다).

---

### Step 5: Paper Writing & Export (논문 작성 및 출력)

**Procedure**
1. 저널 가이드라인 JSON을 읽고 포맷 요구사항을 확인한다.
2. Step 1~4의 모든 결과를 종합하여 완성된 논문을 작성한다.
3. 논문 구조는 저널 가이드라인의 `manuscript_structure.sections`를 따른다. 선언문(declaration)도 빠뜨리지 않는다:
   - **Generative AI 사용 선언**: PaperFactory 논문은 AI로 작성되므로 **항상** `paper_content["ai_declaration"]`을 채운다. Elsevier 저널(KSCE 포함)은 이 내용을 References 바로 앞의 별도 섹션으로 출력한다 (`submission_notes.ai_declaration`의 템플릿 문구 사용). MDPI(`buildings_mdpi`)는 Methods와 Acknowledgments에 기재하라는 규정이므로 `ai_declaration` 대신 해당 위치에 쓴다 (`submission_notes.ai_disclosure`).
   - **AI가 쓴 본문 금지 학회**: `submission_notes.ai_text_prohibited`가 true인 학회(ISMB, OSDI, NSDI, FAST, ATC)는 생성형 AI가 쓴 본문을 받지 않는다. 사용자에게 알리고, 저자가 본문을 직접 쓴 뒤에만 `paper_content["text_authorship"] = "human"`을 넣는다 (그 전에는 critical `ai_text_policy` 실패).
   - **Competing interests**: `conflict_of_interest` (Elsevier는 이해상충이 없어도 문장 필요).
   - **CRediT / Author Contributions**: `credit_statement` 또는 `author_contributions`, **Funding**: `funding`, **Data availability**: `data_availability`.
   - **저널 고유 필수 항목**: EESD는 `novelty_statement`(100단어 미만 bullet — 정확히 100단어는 실패), ACI는 Research Significance 섹션(100단어 이하)과 12,000 word-equivalents 상한(그림·표 포함), ASCE 제목은 관사/"Analysis of" 등으로 시작하지 않는다. 모두 `check_paper()`가 가이드라인 데이터로 검사한다.
   - **Figure 파일**: `paper_content["figures"]`에 Figure 파일 경로 목록을 넣거나 (`-r RUN_ID`면 Step 3의 `figure_paths`) `-f`로 준다. 캡션만으로는 Figure 수 게이트를 통과할 수 없고, 존재하지 않는 파일은 critical 실패다.
   - **AI 생성 이미지**: PaperBanana 등으로 만든 그림/graphical abstract의 경로는 `paper_content["ai_generated_figures"]`에 기록한다. JBE처럼 AI artwork를 금지하는 저널(`figures_tables.ai_artwork_note`)에서는 critical 실패이므로 PaperBanana를 쓰지 말고 matplotlib/`figure_utils`로 직접 그린다.
   - **템플릿 placeholder**: `generate_skeleton()`의 `[FILL ...]`, `[PLAN] ...`, `[OUTLINE]`, 빈 표는 모두 실제 내용으로 바꾼다 (남아 있으면 critical `placeholders` 실패, `export --strict`/`finalize`가 출력을 거부).
4. 참고문헌 형식은 `references.style`, `references.format`(본문 인용 방식), `references.list_format`(목록 정렬)과 `references.examples`를 따른다. 저널마다 방식이 다르다: JWEIA는 Elsevier Harvard(저자-연도, 알파벳순), KSCE는 APA(저자-연도, 알파벳순), Eng. Struct./Struct. Saf./Comput. Struct.는 Elsevier Vancouver(번호), ACI는 번호 또는 Harvard 중 선택. 저널에 `manuscript_structure.word_limit`이 있으면 (예: KSCE 약 8,000 단어) 그 분량을 넘지 않는다.
5. `utils/reference_utils.py`로 참고문헌 형식을 검증하고, `paperfactory check-citations -p paper.json -j <journal> --strict`로 본문 인용 ↔ 참고문헌 목록, 그림/표 번호 참조를 대조한다 (인용됐지만 목록에 없는 문헌, 인용되지 않은 문헌, 번호 순서, 저널 인용 방식). `paperfactory check-numbers -p paper.json`으로 초록·결론의 숫자가 본문·표에 있는지, p값·증감률·표 계산이 맞는지 확인하고 경고를 고친다.
6. 원고를 `paper.json`으로 저장하고 `paperfactory step save -r RUN_ID --paper paper.json`으로 run에 기록한다. 이후 검증·출력 명령은 `-p paper.json -j <journal>` 대신 `-r RUN_ID`를 써도 된다 (run의 원고·Figure·저널 사용).
7. 초록은 `paperfactory abstract -p paper.json -j <journal>`로 저널 단어 수 제한 기준의 점수·제안을 확인한다 (`-g -o paper.json`으로 제한에 맞춘 초록 생성).
8. `utils/word_generator.py`의 `generate_word()`로 Word 파일을 생성한다 (기본 출력; `paperfactory export -r RUN_ID`는 run 폴더에 저장). 본문의 수식은 LaTeX로 쓴다: `$$...$$`/`\[...\]` display 수식은 Word에서 편집 가능한 수식(OMML)으로 오른쪽에 (1), (2) 번호가 붙고, `\label{eq:x}` + `\eqref{eq:x}`로 번호를 참조한다. 목록·기울임·위첨자 등은 아래 *Body text markup*을 따른다 — 원문에 `$`나 `*`가 그대로 남지 않는다.
9. 사용자가 LaTeX를 요청하면 `utils/latex_generator.py`의 `generate_latex()`로 출력한다.
10. **`paperfactory finalize -r RUN_ID --online`** (또는 `-p paper.json -j <journal> -f <figures> --online`)로 Post-Generation 전체를 한 번에 실행한다 (아래). exit 0이고 `submission_report.md`에 "Ready to submit: YES"일 때만 최종 파일 경로와 보고서를 사용자에게 보여주고, 승인되면 `paperfactory step complete -r RUN_ID --note "<승인 내용>"`으로 파이프라인을 완료한다 (`finalize --complete-step`은 승인을 받은 뒤에만 쓴다).

**Quality Criteria**
- Abstract: 저널별 단어 수 제한 준수 (`paperfactory abstract -j <journal>`)
- 모든 필수 섹션 포함 (저널 가이드라인 기준)
- 모든 참고문헌이 `paperfactory verify-refs --strict`를 통과한 실제 논문 (Crossref 대조)
- 본문 인용과 참고문헌 목록이 일치 (`check-citations --strict` 통과)
- 본문 최소 **6,000 단어** 이상

**Output Format**
- 기본: 투고처가 받는 첫 형식 — 대부분 Word (.docx, `utils/word_generator.py`), NeurIPS·USENIX Security·POPL·CRYPTO·EUROCRYPT는 LaTeX
- 선택: LaTeX (.tex + .bib) -- `utils/latex_generator.py`
- 선택: PDF (.pdf) -- `utils/pdf_generator.py`

**Post-Generation** — 하나의 게이트 명령으로 실행한다:

```bash
paperfactory finalize -r RUN_ID --online [--format docx pdf latex] [-o DIR]
paperfactory finalize -p paper.json -j jweia -f outputs/figures/fig_*.png --online
```

`finalize`는 순서대로 ① `check_paper()` (+ `--online`이면 Crossref 검증), ② `check-citations`, ③ `submission_checklist()`, ④ `review_paper()`를 실행하고, **차단 항목이 하나도 없을 때만** ⑤ Word(기본)/PDF/LaTeX 출력과 ⑥ `cover_letter.txt`(저널만)를 만든다. `-r`/`-o`가 없으면 `outputs/papers/<제목>_<저널>/`에 쓴다. 항상 `submission_report.json`/`.md`(모든 검사 결과, 체크리스트, 리뷰, 파일 경로)를 쓰고, 차단 항목이 있으면 exit 1이다. 차단 항목: critical 검사 실패, 체크리스트 필수 항목 실패, Figure 파일 없음(캡션만 있음). `--strict-review`는 리뷰의 major 코멘트도 차단한다. 오프라인 실행은 통과 시 초안을 출력하고 exit 0을 반환한다. 투고 준비 완료 표시와 `finalize --complete-step`에는 `--online` 검증 통과가 필요하다.

- 실패하면 보고서의 "Blocking issues"를 고치고 다시 실행한다. 개별 명령(`check`, `checklist`, `review`, `check-citations`, `verify-refs`, `cover-letter`, `export`)은 원인 조사용이다.
- 차단 항목의 `rule_source`에서 프로젝트 공통 기준, 출판사 정책, 저널 지침과 미확인 사항을 확인한다. 원고의 `claims`에 주요 결과나 인용 주장을 등록하면 `paperfactory check-evidence -r RUN_ID --strict`로 본문 위치와 근거 링크를 대조한다. 주장 문장의 모든 결과 숫자에 근거가 필요하다(단위 없는 100 미만 정수 제외; `"derived": true`나 원문 URL은 예외). `check-numbers --results <결과 파일> -o claims.json`이 주장 후보를 제안한다. `source_review`가 붙은 주장은 표시된 원문의 문단·표·페이지를 연구자가 읽는다. [실측 원고 예제](examples/measured_nile/README.md)
- 저널이 graphical abstract를 요구하거나 권장하면 (`graphical_abstract_required` / `graphical_abstract_note`) 이미지 파일을 만들고 `paper_content["graphical_abstract"]`에 **경로**를 넣는다 (존재하는 이미지 파일만 인정; JBE는 최소 531 x 1328 px). PaperBanana `generate_diagram`이 연결되어 있고 저널이 AI artwork를 허용하면 그것을 쓰고 경로를 `ai_generated_figures`에도 기록한다. PaperBanana가 없거나 금지된 저널이면 `utils.graphical_abstract.make_graphical_abstract(figure_paths, text_lines, journal_key, out_path)`로 핵심 결과 Figure(최대 3개)와 짧은 텍스트 패널을 matplotlib로 조합한다 (가로형, 저널 최소 픽셀 크기를 맞추고 `check_paper`와 같은 규칙으로 검사한다; AI 생성 이미지가 아니므로 `ai_generated_figures`에 넣지 않는다). 현재 138개 저널·학술대회 중 Energy and Buildings만 필수다 (JWEIA·Thin-Walled Structures 등은 권장).
- 커버레터(`generate_cover_letter()`)는 초록에서 결과 문장만 골라 쓰고(한계 문장 제외), 체크리스트가 확인한 경우에만 "가이드라인 준수", highlights, graphical abstract, AI 사용 선언을 언급한다. 교신저자 정보는 `corresponding: True` 저자에서, 기여 요약은 `paper_content["cover_letter_novelty"]`에서 채운다 (Python에서는 `corresponding_author=`, `novelty=`).

**품질 게이트의 심각도 모델** (`check_paper`, `submission_checklist`, `review_paper` 공통)
- `critical`: CLAUDE.md 최소 기준(본문 6,000 단어 — 가이드라인에 `min_body_words`가 있으면 그 값, 예: `ksce_kr`·`jkci`·`jkssc`·`jeesk`·`jaik`·`jksmi`·`jcoseik`·`jkibc`·`jkosham`·`kjcem`·`jweik`·`ijhe`·`jktua` 2,500어절 —, 존재하는 Figure 파일 6개, 표 3개, 중복 제외 참고문헌 15편 — 학술대회는 가이드라인의 `min_figures`·`min_tables`·`min_references` 값(`min_figures()`·`min_tables()`·`min_references()`, Step 1-3 게이트도 같다) —, Introduction/Conclusions(학술대회는 가이드라인 `sections`에 있을 때만), 제목·저자·초록, 본문 인용 일치, placeholder 없음, Figure 파일 순서·중복·손상)과 가이드라인 데이터가 필수로 정한 항목(초록·제목·키워드 한도, 필수 highlights 개수·글자 수, graphical abstract, data availability, competing interests·generative AI 선언, AI artwork 금지, EESD novelty statement, ACI Research Significance·word-equivalents, 학회 필수 절 `mandatory_sections`, ISSCC 글자 수, 영어 저널의 한국어 원고 `manuscript_language`, 한국어 저널의 영문 제목·영문 핵심용어·국문 초록 한도). 하나라도 실패하면 `passed=False`, 체크리스트 `ready=False`, 리뷰는 Accept/Minor가 될 수 없다.
- `warning`: 최근 5년 참고문헌 50%, 기존 연구 비교 3건·한계 3개, 숫자 일치(`number_consistency`), 저널 구조 권장 섹션, 참고문헌 스타일·DOI, 길이 추정(EESD 쪽수, KSCE 단어 수), ASCE 제목 규칙 등. 점수를 깎고 체크리스트 권고 항목/리뷰 minor 코멘트가 된다 (비교·한계가 0개면 리뷰 major).
- 점수 = 100 − Σ(실패한 검사의 가중치 × (0.5 + 0.5 × 부족 비율)), 가중치 critical 20 / warning 5 / info 1 (저널과 무관하게 고정). critical 실패가 있으면 최대 59, 없으면 최소 60 — 점수가 PASS/FAIL과 모순되지 않는다. 각 검사의 `penalty`에 기여분이 나온다.

**Failure Handling**
- Word/LaTeX/PDF 생성 에러 시 에러 로그를 확인하고 paper_content 구조를 수정하여 재시도한다.
- 참고문헌 검증 실패 시 해당 항목을 수정하거나 제외한다.
- Reject 후 다른 저널 재투고 시, `reformat_paper()`로 포맷을 변환한다.

---

### After Submission: Revision (심사 결과 대응)

**Major / Minor revision**
1. 리뷰어 코멘트를 `comments.json`으로 정리한다: `[{"reviewer": "Reviewer 1", "comment": "...", "section": "Methods", "type": "major"}, ...]`.
2. `paperfactory revision init -p paper.json -c comments.json --record revision_record.json`으로 추적 기록을 만든다.
3. 코멘트마다 원고를 수정하고 `paperfactory revision address --record revision_record.json --id N --response "<답변>" --changes "<수정 내용과 위치>"`로 기록한다 (긴 글은 `--response-file`, `--changes-file`). 남은 코멘트는 `paperfactory revision status --record revision_record.json`.
   그림·표·번호식 참고문헌을 끼워 넣었으면 `paperfactory renumber -p paper_v2.json -j <journal> --old paper_v1.json -o paper_v3.json`으로 번호를 다시 매긴다.
4. `paperfactory revision check --record revision_record.json --new paper_v2.json --strict`로 답변에 적은 인용문·위치·수치가 수정 원고에 실제로 있는지 확인하고, `paperfactory revision diff --old paper_v1.json --new paper_v2.json`으로 수정 범위(추가/삭제 단어, 변경 섹션)를 요약한다.
5. 수정 원고는 Step 5 검증(`check --strict`, `check-citations --strict`, `verify-refs --strict`)을 다시 통과해야 한다.
6. `paperfactory revision letter --record revision_record.json -o response_to_reviewers.docx --new paper_v2.json -j <journal> --strict`로 point-by-point 답변서를 만든다 (미응답 코멘트가 있으면 exit 1; 함께 쓰는 PDF의 쪽·줄 번호를 인용한다). 변경 표시본은 `paperfactory revision markup --new paper_v2.json -j <journal> -o marked/`(Word 변경 내용 추적; `--format latex`는 latexdiff), 커버레터는 `cover-letter --record revision_record.json`. 답변서와 수정 원고를 사용자에게 보여주고 승인을 받는다.

**Reject**
- `paperfactory venues -p paper.json --from <old> [--q1]`로 저널별로 남는 작업을 비교한다 (주제 적합성은 저자가 판단).
- 다른 저널로 재투고할 때는 `paperfactory reformat -p paper.json --from <old> --to <new> -o new.json` (`reformat_paper()`)으로 변환한 뒤 Step 5 검증을 다시 실행한다.

---

## Response Language Rules (응답 언어)

- 사용자와의 대화: **한국어**
- 논문 내용: **English**
- 코드/로그: **English**

---

## Core Principles (핵심 원칙)

1. **단계별 승인**: 각 단계 완료 후 반드시 결과를 사용자에게 보여주고 승인을 받은 뒤 다음 단계로 진행한다.
2. **실제 참고문헌만**: 논문에 포함되는 참고문헌은 반드시 WebSearch로 찾고 `paperfactory verify-refs`(Crossref)로 존재와 서지 정보가 확인된 실제 논문이어야 한다 -- 절대 지어내지 않는다. 다른 논문의 수치를 인용할 때는 그 논문에서 직접 확인한 값만 쓴다.
3. **디버깅 후 재시도**: 코드 실행 에러 시 직접 디버깅하고 수정하여 성공할 때까지 재시도한다 (최대 5회). 5회 초과 시 사용자에게 보고한다.
4. **저널 가이드라인 준수**: 저널 가이드라인 JSON 파일의 포맷, 구조, 참고문헌 스타일을 충실히 따른다.
5. **일관된 Figure 품질**: 모든 Figure는 `utils/figure_utils.py`를 통해 생성하여 일관된 학술 품질을 보장한다.
6. **PaperBanana 다이어그램**: 논문의 methodology overview diagram이 필요할 때는 PaperBanana MCP 도구(`generate_diagram`)를 사용한다. 단, 저널이 AI 생성 artwork를 금지하면(JBE) 쓰지 않고, 쓴 이미지는 `ai_generated_figures`에 기록한다. PaperBanana가 연결되어 있지 않으면 matplotlib(`figure_utils`)로 그린다.
7. **게이트 통과 후에만 출력 전달**: 최종 원고는 `paperfactory finalize`가 exit 0일 때만 "투고 준비 완료"라고 말한다.
8. **ponytail 코드 원칙**: 코드를 쓰거나 고칠 때는 `.claude/skills/ponytail/SKILL.md`(DietrichGebert/ponytail, MIT, `.claude/skills/PONYTAIL-LICENSE`)를 따른다 — 이미 있는 helper·표준 라이브러리를 먼저 쓰고, 요청받지 않은 옵션·추상화·래퍼를 만들지 않으며, 가장 작은 완전한 변경을 낸다. 저장소 점검은 `/ponytail-audit`, 변경 리뷰는 `/ponytail-review`.
9. **코드 주석 금지**: 모든 코드(Python, 테스트, 예제, 설정)에 `#` 주석을 달지 않는다. ponytail의 "한 줄 why 주석"과 `shortcut:` 주석 규칙보다 이 규칙이 우선한다. 설명이 필요하면 이름과 docstring으로 쓴다. 예외는 도구 지시문(`# noqa`, `# type:`, `# pragma`, `# fmt:`)과 shebang뿐이다.

---

## PaperBanana Integration (학술 다이어그램 생성)

PaperBanana(`pip install "paperbanana[mcp]"`, MCP 실행 파일 `paperbanana-mcp`)가 MCP 서버로 **연결되어 있을 때만** 쓴다. 연결 여부는 도구 목록에 `generate_diagram`이 있는지로 확인하고, 없으면 matplotlib(`figure_utils`)로 그린다. 설정 방법은 `docs/guide.md`의 PaperBanana 절.

### 사용 범위
- **개념 다이어그램만**: methodology overview, framework/pipeline 그림 (Step 2에서 계획, Step 5에서 `generate_diagram`으로 생성).
- **데이터 Figure는 AI로 그리지 않는다**: 결과 값·축·범례가 있는 그림(산점도, 막대, 시계열, parity plot, 통계 플롯)은 모두 Step 3 코드에서 `figure_utils`로 그린다. AI 이미지 생성은 수치·축 눈금·범례를 정확히 재현하지 못하므로 PaperBanana의 `generate_plot`은 원고 Figure에 쓰지 않는다 (Principle 5).
- 저널이 AI artwork를 금지하면(JBE, `figures_tables.ai_artwork_note`) PaperBanana를 쓰지 않는다. 쓴 이미지는 모두 `paper_content["ai_generated_figures"]`에 경로를 기록하고 `ai_declaration`에 밝힌다.

### MCP 도구 (paperbanana 0.3.0 `mcp_server/server.py` 기준)

1. **`generate_diagram`** -- Methodology / framework diagram 생성
   - `source_context` (str): 방법론 설명 텍스트
   - `caption` (str): 그림이 전달할 내용 (Figure 캡션)
   - 선택: `iterations` (기본 3), `aspect_ratio` (예: `"16:9"`), `optimize` (입력 최적화, 기본 false), `auto_refine`, `generate_caption`, `input_images`
   - 결과: PNG 경로와 run id (`continue_diagram`/`continue_run`으로 피드백을 주어 추가 수정)

2. **`evaluate_diagram`** -- 생성된 다이어그램을 사람이 그린 참고 그림과 비교 평가
   - `generated_path`, `reference_path`, `context` (방법론 텍스트), `caption`
   - 4개 기준: Faithfulness, Conciseness, Readability, Aesthetics

### 사용 예시

Step 5에서 methodology diagram 생성:
```
generate_diagram 도구를 사용하여:
- source_context: "The proposed framework consists of three modules: (1) data preprocessing with wavelet decomposition, (2) feature extraction using CNN encoder, (3) prediction via gradient boosting ensemble..."
- caption: "Overview of the proposed hybrid CNN-GBM framework for wind pressure prediction"
- optimize: true
```

생성된 다이어그램은 `outputs/figures/`로 복사해 논문 Figure로 포함하고, 같은 경로를 `ai_generated_figures`에 넣는다.

---

## Utility Code Usage Examples

### Word Generator (`utils/word_generator.py`)

```python
from utils.word_generator import generate_word

paper_content = {
    "title": "Paper Title",
    "authors": "Author Names",
    "affiliations": ["Dept. of Civil Engineering, Univ.", "..."],  # 제목 아래 중앙 정렬 (Word)
    "abstract": "Abstract text",
    "keywords": "keyword1; keyword2; keyword3",
    "sections": [
        {"heading": "INTRODUCTION", "content": "Body text...", "subsections": [
            {"heading": "Background", "content": "Sub-section text..."},
        ]},
        {"heading": "METHODOLOGY", "content": "Body text..."},
        {"heading": "RESULTS AND DISCUSSION", "content": "Body text..."},
        {"heading": "CONCLUSIONS", "content": "Body text..."},
    ],
    "tables": [
        {
            "caption": "Table 1. Description.",
            "headers": ["Col A", "Col B"],
            "rows": [["1", "2"], ["3", "4"]],
            "notes": ["* p < 0.05"],
        }
    ],
    "references": ["[1] Author, Title, Journal...", "[2] ..."],
    "figure_captions": ["Fig. 1. Description.", "Fig. 2. Description."],
    "practical_applications": "For ASCE journals only...",
    "highlights": ["Highlight 1", "Highlight 2"],
    "data_availability": "Data available on request.",
    "acknowledgments": "Acknowledgment text.",
    "notation": [{"symbol": "f_c", "definition": "compressive strength of concrete"}],
    "conflict_of_interest": "The authors declare no competing interests.",
    "credit_statement": "A. Author: Conceptualization, Writing - original draft.",  # MDPI: author_contributions
    "funding": "This research received no external funding.",
    "ai_declaration": "During the preparation of this work, the author(s) used [TOOL] in order to [REASON]. ...",
    "figures": ["outputs/figures/fig_1.png", "outputs/figures/fig_2.png"],  # read by the gates / CLI
    "graphical_abstract": "outputs/figures/graphical_abstract.png",  # an existing image path
    "ai_generated_figures": [],        # paths of AI-generated images (PaperBanana)
    "novelty_statement": "- ...",      # EESD only
    "comparisons": ["..."], "limitations": ["..."],  # optional Step 4 lists (>= 3 each)
}
figures = ["outputs/figures/fig1.png", "outputs/figures/fig2.png"]
output_path = generate_word(paper_content, "journal_key", figures)
# equations="image": display 수식을 그림으로 (수식 편집기가 없는 워드프로세서용), "text": 유니코드 텍스트
```

**Structured authors** (문자열 `"A, B"`도 그대로 지원): 제목 페이지에 소속(위첨자 a, b / 1, 2), 교신저자 각주, ORCID가 출력된다. LaTeX는 elsarticle에서 `\author[..]`/`\affiliation`/`\cortext`/`\ead`, 그 밖의 클래스(article, ascelike)에서는 Word/PDF처럼 이름에 위첨자를 붙이고 소속을 한 번씩만 아래에 적는다.

```python
paper_content["authors"] = [
    {"name": "S.M. Lee", "affiliations": ["Dept. of Civil Eng., Seoul National University, Seoul, Korea"],
     "email": "lee@snu.ac.kr", "orcid": "0000-0002-1825-0097", "corresponding": True},
    {"name": "J.H. Kim", "affiliations": [2]},       # 정수 = 최상위 affiliations 목록의 1-based 번호
]
paper_content["affiliations"] = ["Dept. of Civil Eng., Seoul National University, Seoul, Korea", "KAIST"]
```

**Bilingual front matter** (한국어 본문 원고): `title`/`abstract`/`keywords`는 한국어, 영문은 `title_en`, `authors_en`, `abstract_en`, `keywords_en` (또는 `"english": {"title", "authors", "abstract", "keywords"}`; `title_ko`/`abstract_ko`/`keywords_ko`를 쓰면 한글이 아닌 `title` 등을 영문으로 본다). `language: "ko"|"en"`으로 강제할 수 있다.

**Body text markup** (모든 본문·초록·선언문 텍스트, 캡션, 표 셀; Word/PDF/LaTeX 동일):

| 입력 | 결과 |
|------|------|
| 빈 줄 | 문단 구분 (한 줄 바꿈은 공백) |
| `- item` / `* item` / `• item` 줄 | 글머리표 목록 (2칸 이상 들여쓰면 하위 목록) |
| `1. item` / `1) item` 줄 | 번호 목록 (시작 번호 유지, 목록마다 새로 시작) |
| `$$...$$`, `\[...\]` | 번호 붙은 display 수식 (`\label{eq:peak}` → `\eqref{eq:peak}`는 "(1)", `\ref`는 "1"); `aligned`/`align`/`gathered`/`cases`, 행렬(`bmatrix` 등), `\underbrace`, `\substack` 지원; `\begin{equation}`/`align`/`gather`/`multline`/`eqnarray`도 같은 수식으로 읽는다. 변환하지 못한 수식은 경고한다 |
| `$...$`, `\(...\)` | 인라인 수식 (`$5 and $10`처럼 숫자 앞 `$`는 수식이 아님) |
| `*italic*`, `**bold**` | 기울임, 굵게 |
| `^{2}`, `_{c}` | 위첨자, 아래첨자 (중괄호 필수: `m^2`, `50_000`은 그대로) |
| `\$`, `\*`, `\^`, `\_` | 문자 그대로 |

절 번호는 가이드라인 `heading_format.number_format`(`arabic` 1., `plain` 1, `ieee` I./A./1), `roman_chapters`)을, 표 번호는 캡션 형식의 `{n}`/`{roman}`을 따른다 (IEEE 학회 본문에는 "Table I"로 쓴다). 섹션은 깊이 제한이 없다 (4단계 이상은 Word `Heading 4`, LaTeX `\paragraph`/`\subparagraph`). 캡션의 "Fig. 1."/"Table 2." 라벨은 저널 캡션 스타일(`figure_caption_style`)과 위치 순번으로 다시 만든다 (번호가 다르면 경고). 그림·표 배치는 가이드라인을 따른다: MDPI·Techno-Press 6곳·JKTA와 배치 규정이 없는 학술대회는 처음 인용한 문단 바로 뒤, ASCE/ACI는 한 페이지에 하나씩, ACI는 Figure Captions 목록 페이지 추가. 번호식 참고문헌에 `[n]` 라벨이 없으면 자동으로 붙인다. 출력 파일 이름은 제목이 잘리거나 비라틴 문자(한글 등)가 빠질 때 제목 해시를 붙여(`paper_1a2b3c_ksce_jce.tex`) 다른 논문 파일을 덮어쓰지 않는다. Word/PDF/LaTeX 출력 시 그림 파일이 저널 artwork 규정(형식, 해상도)에 맞지 않으면 `FigureSpecWarning`을 낸다 (`check_figure_file(path, journal)`).

### LaTeX Generator (`utils/latex_generator.py`)

```python
from utils.latex_generator import generate_latex

tex_path, bib_path = generate_latex(paper_content, "journal_key", figures)
```

LaTeX 출력은 독립적으로 컴파일된다 (`utils/latex_classes.py`가 학회 클래스의 앞부분을, `utils/latex_build.py`가 조판과 쪽수 계산을 맡는다). 본문의 "Fig. 3", "Section 3.2"는 `\ref`가 되고 다른 논문·기준("Section 5.2 of ACI 318")은 글자로 남는다: 그림을 `<stem>_figures/`에 복사하고(TIFF/BMP/GIF는 PNG로 변환), 없는 그림은 상자 placeholder, 넓은 표는 줄바꿈 `p{}` 열, display 수식은 `equation` 환경 + `\label`이 된다. `.bib`은 구조화된 참고문헌 모델에서 만든다 (`@article`/`@book`/`@incollection`/`@inproceedings`/`@techreport`/`@phdthesis`, cite key는 `firstauthorYEARword`). `paper_content["reference_records"]` (`import_bib_records()`/`paperfactory import-bib` 결과)가 있으면 원래 cite key와 항목 종류를 그대로 쓴다. article 클래스는 참고문헌을 `paper_content["references"]`에 쓴 그대로 `thebibliography`로 출력하고, elsarticle·ascelike는 .bib을 쓴다. 목록과 일치하는 본문 인용은 출력 글자가 같을 때만 `\cite`/`\citep`가 된다. 25줄이 넘는 표는 `longtable`(머리글 반복), 줄바꿈으로도 넘치는 표는 축소한다. pdfLaTeX가 조판하지 못하는 문자는 경고로 알려 준다.

### Figure Utils (`utils/figure_utils.py`)

```python
from utils.figure_utils import setup_style, save_figure, get_colors, get_figsize, get_styles

setup_style()                  # Call once at the top of the research script
colors = get_colors()          # 8 colors, B&W print safe (회색조 밝기 차: 앞 4색 50/255 이상, 8색 모두 20/255 이상)
colors = get_colors("muted")   # Alternative palette (B&W 안전하지 않음)
styles = get_styles(4)         # [{"color", "linestyle", "marker"}, ...] → ax.plot(x, y, **styles[i])
w, h = get_figsize("single")   # 3.5 x 2.8 inches (single column)
w, h = get_figsize("double")   # 7.0 x 4.5 inches (double column)
w, h = get_figsize("single", journal_key="jweia")  # 90 mm wide (guideline figure_widths)

fig, ax = plt.subplots(figsize=get_figsize("single"))
ax.plot(x, y, color=colors[0])
save_figure(fig, "fig_1_model_comparison")   # saves to outputs/figures/ and closes fig
save_figure(fig, "fig_2", close=False)        # keep the figure open for further edits
save_figure(fig, "fig_3", journal_key="aci_sj")             # journal format/dpi (ACI: EPS line art)
save_figure(fig, "fig_4", journal_key="jweia", kind="halftone")  # photo: 300-dpi raster
issues = check_figure_file("outputs/figures/fig_1.png", "jweia")  # format / dpi problems
spec = get_figure_spec("jweia")   # {"dpi": {"line", "combination", "halftone"}, "formats", "widths_mm"}
```

### Reference Utils (`utils/reference_utils.py`)

```python
from utils.reference_utils import validate_references, check_duplicates

issues = validate_references(references_list, guideline)   # 저널 스타일 기준 검사
# → [{"index": 2, "issue": "Does not follow the ASCE Author-Date format", "severity": "error",
#     "code": "format", "expected": "Kim, S., and J. Lee. 2020. \"Title.\" J. Struct. Eng., ..."}]
duplicates = check_duplicates(references_list)              # 같은 논문의 다른 표기까지 탐지
```

검사 항목(`code`): `missing_doi` (학술지 논문만; 책·표준·보고서·학위논문은 제외), `missing_year`, `too_short`, `unparsed`, 그리고 저널 스타일 검사 `format` (저자 표기·요소 순서·저널명 약어·구두점; `expected`에 올바른 형태), `author_limit` ("6명 후 et al." 규칙), `numbering` (번호 누락·중복·순서, author-date 목록의 번호), `list_order` (author-date는 알파벳순), `mixed_styles`. Elsevier 저널은 투고 시 일관된 어떤 스타일도 허용하므로 `format`이 `warning`, 그 외 저널은 `error`이다. `check_style=False`로 스타일 검사를 끌 수 있다.

### Quality Checker (`utils/quality_checker.py`)

```python
from utils.quality_checker import check_paper

result = check_paper(paper_content, "jweia", figures=figure_paths)
print(result["summary"])    # Quality Score: 100/100, Status: PASS
print(result["passed"])     # True/False (all critical checks pass)
print(result["score"])      # 0-100
print(result["checks"])     # list of individual check results (name, severity, passed, message, penalty)
print(result["critical_failures"])  # names of the failed critical checks
```

Validates (severity in brackets; see "품질 게이트의 심각도 모델" in Step 5): template placeholders / empty tables [critical], abstract word count (journal limit) [critical], body word count (min 6,000) [critical], required sections [critical], unique reference count (min 15) and duplicates [critical], figure count from **existing files** (min 6) and missing files [critical], captions per figure file [critical], filled tables (min 3) [critical], title / authors [critical], journal-mandatory items from the guideline (keywords range, title length, required highlights, graphical abstract file, data availability, competing-interest and generative-AI declarations, AI artwork ban, EESD novelty statement, ACI Research Significance and word-equivalents) [critical], citations vs reference list [critical], AI-written text at venues that ban it (`ai_text_policy`, passes only with `text_authorship: "human"`) [critical], Crossref verification with `verify_references=True` [critical]; recent references, reference style/DOIs, journal structure, prior-study comparisons (≥ 3), limitations (≥ 3), ASCE title rule, number consistency of abstract, text, tables and tests (`number_consistency`), KSCE word limit, EESD page estimate, ACI AI-language-only policy [warning].

`figures=`가 없으면 `paper_content["figures"]`를 쓰고, 둘 다 없으면 캡션 수로 세면서 `figure_files` 경고를 낸다 (export에 이미지가 없다는 뜻). Shared helpers: `journal_requirements(guideline)`, `resolve_figures()`, `find_placeholders()`, `count_prior_comparisons()`, `count_limitations()`, `critical_failures()`.

### Table Utils (`utils/table_utils.py`)

```python
from utils.table_utils import create_table_figure, save_table_csv, format_number

# Render table as publication-quality figure
path = create_table_figure(
    headers=["Model", "R²", "RMSE"],
    rows=[["RF", "0.99", "0.01"], ["GBR", "0.98", "0.02"]],
    caption="Table 1. Model comparison.",
    highlight_best="max", highlight_col=1,  # highlight best R²
    output_dir="outputs/figures/", name="table_1"
)

# Export as CSV
csv_path = save_table_csv(headers, rows, name="results")
```

`create_table_figure()`는 저널 표 규칙(booktabs)을 따른다: 가로선만(위·헤더 아래·맨 아래), 세로선·음영 없음, serif 글꼴, 캡션은 표 위(가이드라인 모두 `caption_position_table: above`; `caption_position="below"`로 바꿀 수 있다). 열 너비는 실제 텍스트 폭으로 정하고 긴 셀은 줄바꿈해 `max_width`(기본 7 in) 안에 맞춘다 — 10행 이상·긴 텍스트 표도 셀 밖으로 넘치지 않는다. `format_mean_std()`는 0이 아닌 표준편차를 0.0000으로 쓰지 않고, `format_number(v, sig_figs=2)`, `format_p_value(p)`(→ `"p < 0.0001"`)를 쓴다. 원고의 표는 편집 가능한 `paper_content["tables"]`로 두고, 이미지는 슬라이드·보충자료용으로만 쓴다.

### AI Reviewer (`utils/ai_reviewer.py`)

Step 5 완료 후 투고 전에 실행하여 사전 리뷰를 수행한다.

```python
from utils.ai_reviewer import review_paper

result = review_paper(paper_content, "jweia", figures=figure_paths)  # study_type="experimental" 등 선택
print(result["decision"])   # "Accept with minor revisions" / "Minor revision required" /
                            # "Major revision required" / "... (significant concerns)" / "Reject and resubmit"
print(result["summary"])    # 전체 리뷰 코멘트 (major/minor 분류)
print(result["study_type"]) # ml / experimental / numerical / review / general (자동 감지)
```

한국어 원고도 같은 기준으로 본다: 연구 공백·교차 검증·표/그림 참조·선행 연구 비교·한계/향후 연구·신규성 단서를 영어와 한국어(공백, 그러나, 교차 검증, 시험 데이터, 표 1, 그림 4, 기준 모델, 선행 연구, 한계, 향후, 시드, 제안 ...)로 찾고, 길이 기준은 어절 수에 맞춰 줄인다.

리뷰 체크 항목: `check_paper()`의 critical 실패는 major, warning은 minor 코멘트가 된다 (그래서 게이트를 통과하지 못한 원고는 Accept/Minor가 될 수 없다). 그 위에 구조적 완성도, Introduction 품질(gap 분석), Methodology 상세도와 연구 유형별 검증 전략(ML: cross-validation/test set, 수치해석: 실험·벤치마크 검증, 리뷰 논문: Methods/Results 불요), Results+Discussion 비교 분석, Novelty 명시를 본다. 같은 범주의 모든 섹션·소절을 함께 읽는다.

### Research Advisor (`utils/research_advisor.py`)

Step 3~4에서 통계 분석과 Figure 유형을 결정할 때 사용한다.

```python
from utils.research_advisor import recommend_statistical_tests, recommend_figure_type

# 데이터 특성에 맞는 통계 검정 추천 (첫 항목은 그룹별 정규성 검사)
recs = recommend_statistical_tests(data, groups=labels)
# → [{"test": "Shapiro-Wilk", "purpose": "Normality check (each group)", ...},
#    {"test": "One-way ANOVA", "stats_utils": "stats_utils.compare_groups(*groups, test='anova', labels=names)",
#     "effect_size": {"name": "Eta-squared", ...}, ...},
#    {"test": "Eta-squared", ...}]   # 마지막 항목: 선택된 검정에 맞는 effect size

# CV fold 점수 (모델 라벨이 groups): 보정된 검정만 추천된다
recs = recommend_statistical_tests(fold_scores, groups=model_names, cv_folds=10, n_repeats=10)
# → "Corrected resampled t-test" (3개 이상이면 쌍별 + Holm); design="5x2cv"도 지원
recs = recommend_statistical_tests(x, y=y)    # 상관 검정은 y를 줄 때만

# 최적 시각화 유형 추천
figs = recommend_figure_type(data, data_type="continuous", comparison="groups")
# → [{"type": "Box plot", "code": "ax.boxplot(data)"}]
figs = recommend_figure_type(data, comparison="prediction")   # parity, residual, Q-Q plot
```

스니펫은 scipy와 `utils.stats_utils`만 쓴다 (statsmodels·scikit-posthocs 없음). 이름 없는 group 라벨(None/NaN)은 제외하고 `note`에 개수를 적는다. 정규성을 검사할 수 없는 작은 표본(n < 8)은 "정규"라고 쓰지 않고 비모수 대안(`alternative`)을 함께 준다. 잘못된 `data_type`/`comparison`은 `ValueError` (`"time series"`, `"group"` 같은 표기는 허용).

### Stats Utils (`utils/stats_utils.py`)

Step 4에서 추천된 검정을 실제로 실행한다. numpy/scipy만 쓰며, 모든 결과는 `analysis.json`에 그대로 넣을 수 있는 dict (`test`, `method`, `statistic`, `statistic_name`, `df`, `p_value`, `estimate`, `ci`, `confidence`, `effect_size={"name","symbol","value","ci"}`, `n`, `notes`)이다.

```python
from utils import stats_utils as su

# 같은 (반복) k-fold 분할에서 평가한 두 모델 — 일반 paired t-test 금지
res = su.corrected_resampled_ttest(rmse_a, rmse_b, n_folds=10, n_repeats=10)  # Nadeau & Bengio (2003)
res = su.paired_5x2cv_ttest(scores_a, scores_b)            # (5, 2) 배열, Dietterich (1998); method="f"
res = su.mcnemar_test(y_true, pred_a, pred_b)              # 하나의 분류 test set (b+c<25면 exact)
su.format_apa(res)   # → "t(99) = 1.12, p = .265, 95% CI [-0.01, 0.03]"

# 독립 단위 (데이터셋·풍향·시험체) 위의 비교
res = su.wilcoxon_test(err_a, err_b)                       # effect size: rank-biserial r
res = su.friedman_test(errors, ["RF", "XGB", "MLP"])       # (n_units, k); Kendall's W + Holm Wilcoxon post-hoc

# advisor가 추천한 검정 실행 (stats_utils 필드의 test 키) + 맞는 effect size + post-hoc
res = su.compare_groups(g1, g2, g3, test="welch_anova", labels=["C30", "C40", "C50"])
# test: paired_t(d_z) / wilcoxon(r_rb) / t, welch(Hedges' g) / mannwhitney(Cliff's delta) /
#       anova, welch_anova(eta²) / rm_anova(partial eta², Greenhouse-Geisser) / kruskal(ε²) / friedman(W)

# 신뢰구간과 effect size
ci = su.bootstrap_ci((y_true, y_pred), lambda t, p: np.sqrt(np.mean((t - p) ** 2)))  # BCa, seed=42
ci = su.bootstrap_ci(x, np.median, method="percentile", groups=building_id)      # cluster bootstrap
su.cohens_d(a, b); su.hedges_g(a, b); su.cohens_d(a, b, paired=True)              # d / g / d_z (+ CI)
su.cliffs_delta(a, b); su.rank_biserial(a, b); su.eta_squared(*g); su.epsilon_squared(*g, rank=True)
su.p_adjust([0.01, 0.04, 0.03], "holm")                    # "bh" (FDR), "bonferroni"
```

### Data Sources (`utils/data_sources.py`)

Step 1에서 관련 공개 데이터셋을 찾을 때 사용하고, Step 3에서는 합성 데이터보다 여기서 찾은 공개 데이터를 우선한다. 다운로더가 아니라 정적 카탈로그(메타데이터)이다.

```python
from utils.data_sources import suggest_sources, list_sources, list_fields, general_repositories

# 주제에 맞는 데이터셋 추천 (키워드 구문 관련도 순)
sources = suggest_sources("concrete compressive strength prediction with machine learning")
# → [{"key": "uci_concrete", "name": "UCI Concrete Compressive Strength", "url": "...",
#     "relevance_score": 1, "matched_keywords": [...], "license": "CC BY 4.0",
#     "citation_doi": "10.24432/C5PK67", "access": "open", ...}]
suggest_sources("crack detection", field="building_materials", limit=3)

# 분야별 목록 (5개 분야, 하위 분야 wind_engineering 등, 별칭 materials/reliability 허용)
list_sources("structural_reliability")
list_fields()            # 분야 이름과 데이터셋 수
general_repositories()   # 일치하는 항목이 없을 때 검색할 저장소 (DesignSafe, DataCenterHub, Mendeley Data, Zenodo)
```

각 항목에는 `url`, `description`, `fields`, `keywords`, `data_type`, `access`(`open`/`registration`/`request`), `license`(제공자가 밝힌 라이선스, 없으면 "see provider terms"), `citation_doi`(제공자가 인용을 요청한 DOI), `verified`(확인 날짜)가 있다. 데이터셋을 쓰면 `license`를 확인하고 `citation_doi`를 참고문헌에 넣는다. 주제는 영어로 준다. 키워드는 구문 단위라 "pressure", "roof", "concrete" 같은 일반 단어만으로는 추천되지 않는다. 잘못된 분야 이름은 `ValueError`와 함께 가장 가까운 이름을 제안한다. CLI: `paperfactory sources -t "<주제>" [--field <분야>] [-n N] [--json]`, `--field <분야>`, `--all`, `--list-fields`.

지원 데이터셋 (총 31개):
- **구조공학**: TPU, NIST Aerodynamic, PEER NGA-West2, CESMD, DesignSafe, K-NET/KiK-net, COSMOS, UW-PEER Structural Performance Database(RC 기둥), ACI 369 기둥 DB, FHWA NBI, LTBP InfoBridge, SDNET2018, CODEBRIM, METU 균열 이미지
- **건설관리/자동화**: SHWD(안전모), Pictor-PPE, ACID(건설 장비), SDNET2018, CODEBRIM, METU 균열 이미지
- **건축재료**: UCI Concrete Compressive Strength, UCI Concrete Slump Test, EC3(EPD·내재 탄소), SDNET2018, CODEBRIM
- **구조 신뢰성**: RPrepo, JCSS Probabilistic Model Code, NIST Extreme Winds, USGS Earthquake Hazard Toolbox, FHWA NBI, LTBP InfoBridge
- **건물공학**: Building Data Genome 2(ASHRAE GEPIII), UCI Energy Efficiency, NREL End-Use Load Profiles(ResStock/ComStock), DOE Commercial Reference Buildings, CBECS, RECS, ASHRAE Global Thermal Comfort Database II, EC3

### Submission Utils (`utils/submission_utils.py`)

Step 5 완료 후 투고 준비 시 사용한다.

```python
from utils.submission_utils import submission_checklist, generate_cover_letter, reformat_paper

# 투고 준비 체크리스트
result = submission_checklist(paper_content, "jweia", figures=figure_paths)
print("Checklist passed:", result["checks_passed"])  # 투고용 ready 판정에는 verify_references=True 필요
# 항목의 required == 대응하는 check_paper 검사가 critical; 나머지는 권고(advisory)

# 커버레터 자동 생성 (결과 문장만 인용; 준수/highlights/GA/AI 선언은 체크리스트가 확인할 때만 언급)
letter = generate_cover_letter(paper_content, "jweia", editor_name="Prof. Smith",
                               novelty="...", corresponding_author="Name, affiliation, e-mail")

# Reject 후 다른 저널로 재포맷
new_content = reformat_paper(paper_content, "jweia", "eng_structures")
```

`reformat_paper()`는 모든 참고문헌을 대상 저널 렌더러로 다시 쓰고 (원본은 `_original_references`), author-date 저널은 알파벳순 + `2020a/2020b`, 번호 저널은 본문 첫 인용 순으로 정렬하며, 본문 인용과 표·절 번호("Table III", "Section III-C"), 대문자 제목도 함께 고친다 (`[3]` ↔ `(Kim et al., 2020)`, 번호 재배열). 대응하지 못한 인용 수는 `_warnings`에 나온다. 쪽·그림 표시(`[1, p. 45]`)는 유지하고, CVPR·KDD처럼 알파벳순 번호 학회는 `[n]`, FOCS·STOC은 `[KL20]`, SIGGRAPH는 `[Kim 2020]`으로 쓰며, 등록된 `claims`의 문장도 함께 고친다. `reference_records`도 같은 순서로 재배열된다.

### Citation Converter (`utils/citation_converter.py`)

참고문헌 스타일을 변환할 때 사용한다 (저널 변경 시 필수).

```python
from utils.citation_converter import convert_style, format_references

# 저널 스타일 그대로 (렌더러·저널명 약어·목록 순서·2020a/b)
asce_refs = format_references(references_list, "asce_jse")
refs, order = format_references(references_list, "jweia", return_order=True)  # order[k] = 원래 위치
marked = format_references(references_list, "ksce_jce", markup=True)  # *이탤릭*/**굵게** 표시

# 일반 스타일 (입력 순서 유지, 이전 버전과 동일한 출력)
ad_refs = convert_style(references_list, "author_date")
apa_refs = convert_style(references_list, "apa")      # *Journal*, *Vol* 마크업 포함
num_refs = convert_style(ad_refs, "numbered")         # 왕복 변환 무손실
asce_refs = convert_style(references_list, "asce_jse")  # 저널 키도 허용 (= format_references)
```

모든 참고문헌은 하나의 파서(`utils.reference_model.parse_reference()` → `Reference`: authors(family/given), title, container, volume, issue, pages/article_number, year, doi, type=article/book/chapter/conference/standard/report/thesis/web, publisher, place, edition, editors ...)로 읽고, 저널별 렌더러(`utils/reference_styles.py`)로 쓴다: `elsevier_with_titles` (Autom. Constr., Cem. Concr. Compos., Cem. Concr. Res., CBM, JBE, JCSR, Thin-Walled, Energy Build., Build. Environ., MSSP, Adv. Eng. Inform., Probab. Eng. Mech.), `elsevier_vancouver` (Eng. Struct., Struct. Saf., C&S, Compos. Struct., Structures, Soil Dyn. Earthq. Eng., Compos. B, RESS), `elsevier_harvard` (JWEIA, TUST, J. Fluids Struct.), `apa` (KSCE J. Civ. Eng., IJCSM, IJSS, Sustain. Cities Soc., CACAIE), `ksce_kr` (대한토목학회논문집), `jkci` (한국콘크리트학회 논문집), `jkssc` (한국강구조학회 논문집), `nlm` (한국지진공학회 논문집), `jaik` (대한건축학회논문집), `jksmi` (한국구조물진단유지관리공학회 논문집), `coseik` (한국전산구조공학회 논문집), `jkibc` (한국건축시공학회지), `kosham` (한국방재학회논문집), `kjcem` (한국건설관리학회 논문집), `weik` (한국풍공학회지), `ijhe` (한국도로학회논문집), `jkta` (한국터널지하공간학회 논문집), `technopress` (Steel Compos. Struct., Struct. Eng. Mech., Wind Struct., Comput. Concr., Earthq. Struct., Smart Struct. Syst.), `springer_basic`/`springer_basic_numbered` (Bull. Earthq. Eng., Mater. Struct.), `build_simul` (Building Simulation), `emerald_harvard` (ECAM), `wiley_chicago_numbered` (Struct. Control Health Monit.), `sage_vancouver` (Struct. Health Monit.), `chicago_author_date` (Earthq. Spectra), `asce` (ASCE 저널 5곳), `aci`/`aci_parenthetical`, `wiley` (EESD), `mdpi`, `ieee` (ISSCC, VLSI, IEDM), `ieeetran` (NDSS, S&P, ASE, ICSE, HPCA, MICRO, RTAS, RTSS, INFOCOM, ICDE, ICDM), `cvf` (CVPR, ICCV, NeurIPS, SODA, USENIX Security, OSDI, NSDI, FAST), `iclr`, `icml`, `lncs` (ECCV, MICCAI, CAV, CRYPTO, EUROCRYPT), `aaai`, `acm` (KDD와 그 밖의 ACM 학회 32곳; `references.renderer_options`의 `doi_format`·`month`로 PACMPL 형식), `acmtog` (SIGGRAPH, SIGGRAPH Asia), `acl` (ACL, EMNLP, NAACL), `lipics` (LICS, SoCG), `alpha` (FOCS, STOC), `vgtc` (IEEE VR, ISMAR, IEEE VIS), `oup` (ISMB). 각 렌더러는 가이드라인의 `references.examples`를 글자 그대로 재현한다 (테스트로 고정). 파싱하지 못한 항목은 그대로 둔다 (번호만 교체).

저널명 약어는 `utils.journal_abbrev`가 처리한다 (오프라인 ISO 4 표 + LTWA 단어 규칙): `abbreviate("Engineering Structures")` → `"Eng. Struct."`, `abbreviate(..., dots=False)` → `"Eng Struct"`, `expand("Eng. Struct.")` → 전체 이름. 이탤릭·굵게는 `*...*`/`**...**` 마크업으로 표시하며, Word/PDF 생성기가 실제 서식으로 바꾸고 (마크업이 없어도 저널 스타일이 이탤릭을 요구하면 저널명을 이탤릭 처리), 별표가 원고에 남지 않는다.

### Paper Templates (`utils/template_system.py`)

Step 2에서 연구 설계 시 템플릿을 활용할 수 있다.

```python
from utils.template_system import list_templates, generate_skeleton

# 사용 가능한 템플릿 목록
templates = list_templates()
# → [{"key": "ml_comparison", "name": "ML Model Comparison Study"}, ...]

# 템플릿으로 논문 뼈대 생성
skeleton = generate_skeleton("ml_comparison", topic="Wind pressure ML", journal_key="jweia")
# → paper_content dict with pre-filled section headings and outlines
```

지원 템플릿: `ml_comparison`, `experimental`, `numerical`, `review` (모두 Figure 6개 이상 계획).

`journal_key`를 주면 뼈대가 저널의 `manuscript_structure.sections`와 필수 항목을 따른다: 빠진 본문 섹션을 추가하고(ACI는 Introduction 바로 뒤 `RESEARCH SIGNIFICANCE`, Results/Discussion 구성), highlights(저널의 개수·글자 수), ASCE `practical_applications`, EESD `novelty_statement`·`author_agreement`·`data_driven_policy_statement`, CRediT(`credit_statement`, MDPI는 `author_contributions`), `funding`, `conflict_of_interest`, `ai_declaration` placeholder를 넣는다. 모두 `[FILL ...]`이므로 채우기 전에는 `placeholders` 게이트에서 실패한다.

### Paper Analytics (`utils/paper_analytics.py`)

Step 5 완료 후 논문 품질을 정량적으로 분석한다.

```python
from utils.paper_analytics import analyze_paper

result = analyze_paper(paper_content)
print(result["summary"])
# Total words: 6500
# Flesch-Kincaid Grade: 14.2
# Vocabulary richness (TTR): 0.345
# Section balance: Good

print(result["readability"]["academic_level"])  # "appropriate"
print(result["vocabulary"]["top_words"][:5])     # 가장 많이 쓴 단어 TOP 5
print(result["section_balance"]["section_proportions"])  # 섹션별 비율
```

### Abstract Generator (`utils/abstract_generator.py`)

Step 5에서 초록을 자동 생성하거나 기존 초록을 개선할 때 사용한다.

```python
from utils.abstract_generator import generate_abstract, improve_abstract

# 본문에서 초록 자동 생성 (journal_key → 가이드라인의 abstract_word_limit; max_words가 우선; 둘 다 없으면 250)
abstract = generate_abstract(paper_content, journal_key="aci_sj")
abstract = generate_abstract(paper_content, max_words=250)

# 기존 초록 품질 분석 + 개선 제안
feedback = improve_abstract(existing_abstract, paper_content, journal_key="aci_sj")
print(feedback["score"])        # 0-100
print(feedback["suggestions"])  # 개선 제안 목록 (인용·Figure 참조가 있으면 지적)
```

생성 규칙: 목적 25% / 방법 25% / 결과 35% / 결론 15%의 단어 예산을 두고 **정량적 결과 문장을 먼저** 고른다 (긴 목적·방법 문장이 결과를 밀어내지 않는다). 본문 인용(`[7]`, `(Kim et al., 2020)`)과 "As shown in Fig. 4," 같은 Figure/Table 참조는 지우고, 그래도 인용·참조에 기대는 문장("Table 3 summarizes ...")이나 앞 문단에 기대는 문장("these gaps")은 쓰지 않는다. 섹션은 `check_paper()`와 같은 제목 분류기로 찾으므로 한국어 제목(서론, 연구 방법, 결과 및 고찰, 결론)과 한국어 단서어도 처리하며, 단어 수는 공백 단위(한국어는 어절)로 센다. 쓸 수 있는 섹션이 없으면 `AbstractWarning`과 함께 `""`를 반환하고, CLI(`paperfactory abstract -g`)는 오류(exit 1)로 끝난다.

CLI: `paperfactory abstract -p paper.json -j <journal>`은 저널의 초록 단어 수 제한을 자동 적용한다 (`-m`이 우선; `-j`가 없으면 250). `-g -o paper.json`은 생성한 초록을 paper JSON에 써 넣는다.

### BibTeX Import (`utils/bibtex_import.py`)

외부 .bib 파일을 paper_content 참고문헌으로 변환할 때 사용한다.

```python
from utils.bibtex_import import import_bib, import_bib_records
from utils.citation_converter import format_references

# .bib 파일에서 참고문헌 로드
references = import_bib("references.bib")
# → ["[1] F. Bre, Prediction of wind...", "[2] Y. Weng, ML-based...", ...]

# 구조화된 레코드 (cite key·항목 종류 보존) → 저널 스타일 + LaTeX .bib에 그대로 사용
records = import_bib_records("references.bib")
paper_content["references"], order = format_references(records, "jweia", return_order=True)
paper_content["reference_records"] = [records[i].to_dict() for i in order]
```

Google Scholar 이니셜(`Tse, KT`), Scopus/WoS 논문 번호(`art_number`, `Article-Number`), 대문자 저널명, 편집자(`in: C.D. Editor (Ed.), Book`), 판(`5` → `fifth ed.`), `urldate`/`Accessed` 메모, `howpublished = {\url{...}}`, `note = {In press}`를 처리한다. CLI: `paperfactory import-bib -b refs.bib -j jweia --into paper.json` (references와 reference_records를 함께 기록).

### Reference Verifier (`utils/reference_verifier.py`)

Crossref로 참고문헌이 실제로 존재하는지, 제목·제1저자·연도가 맞는지 확인한다 (Step 1, Step 5 필수). DOI 50개씩 한 번에 조회한다. ACI처럼 Crossref에 저자가 없는 논문은 OpenAlex 저자와 대조하고(일치 없음은 `MISM`, 일부만 다르면 경고), 프리프린트에는 출판본을 알려 준다. 결과는 `~/.cache/paperfactory`에 30일 동안 캐시된다 (`PAPERFACTORY_CACHE_DIR`로 변경; 오래된 기록은 `--offline`에서만 쓴다).

```python
from utils.reference_verifier import verify_references, reference_from_doi

report = verify_references(paper_content["references"])   # online (Crossref)
report["ok"]                         # True only if every reference is "verified"
for r in report["results"]:          # status: verified / mismatch / not_found / no_doi / error / skipped
    print(r["index"], r["status"], r["issues"], r["suggestion"])

ref = reference_from_doi("10.1016/j.enbuild.2017.11.045", style="numbered", index=1)
ref = reference_from_doi("10.1016/j.enbuild.2017.11.045", style="asce_jse")  # 저널 형식 그대로
```

```bash
paperfactory verify-refs -p paper.json --strict      # exit 1 unless every reference is verified
paperfactory ref-from-doi 10.1016/j.enbuild.2017.11.045 -j jweia -n 1   # -j: 그 저널의 정확한 형식
```

### Citation Check (`utils/citation_check.py`)

본문의 인용(`[1]`, `[2-5]`, `Smith et al. (2020)`, `(Kim and Lee, 2021a)`)과 그림/표 참조(`Fig. 3`, `Tables 1–2`)를 참고문헌 목록·그림·표와 대조한다.

```python
from utils.citation_check import check_citations

result = check_citations(paper_content, "jweia", figures=figure_paths)
result["ok"]            # False if any citation has no list entry or a reference is never cited
result["issues"]        # [{"severity": "critical"|"warning", "code": ..., "message": ...}]
result["cited_missing"], result["uncited"], result["out_of_order"], result["figures"], result["tables"]
```

`check_paper()`에는 `citations`(critical)와 `citation_format`(warning) 항목으로 포함되어 있다. 위치가 있는 문제에는 `places`(JSON pointer, 절과 문단, 문장)가 붙고, 순서가 어긋난 번호는 `paperfactory renumber`가 고친다.

### Guideline Registry (`utils/guidelines.py`)

모든 모듈이 저널 가이드라인을 읽는 단일 진입점. 캐시되며, 반환값은 독립 사본이라 수정해도 안전하다.

```python
from utils.guidelines import load_guideline, list_journals, resolve_journal_key, validate_guideline

g = load_guideline("JWEIA")            # 대소문자/별칭/.json 접미사 허용
key = resolve_journal_key("jcsr")      # → "steel_comp_struct"
for j in list_journals():              # key, name, publisher, reference_style,
    print(j["key"], j["abstract_word_limit"])  # abstract_word_limit, highlights_required ...
issues = validate_guideline(g)         # [] if the JSON schema is valid
```

사용자 정의 저널은 `PAPERFACTORY_GUIDELINES_DIR` 폴더에 `<key>.json`으로 둔다. 이 폴더를 먼저 찾고 번들 저널·학술대회 138종도 그대로 쓸 수 있다 (같은 키면 사용자 파일이 우선). 읽을 수 없는 파일은 `GuidelineError`로 파일명을 알려 주고 `list_journals()`/`paperfactory journals`에서는 경고와 함께 건너뛴다. 스키마가 맞지 않는 사용자 파일은 로드 시 `GuidelineWarning`이 난다.

### Equation Utils (`utils/equation_utils.py`)

본문의 LaTeX 수식(`$...$`, `$$...$$`, `\(...\)`, `\[...\]`)을 추출·번호 부여·이미지화한다. `\$`는 수식이 아닌 달러 기호로 취급한다.

```python
from utils.equation_utils import extract_equations, number_equations, equations_to_text, save_equation_image
from utils.math_render import latex_to_omml, latex_to_markup  # Word OMML / PDF markup (used by the exporters)

eqs = extract_equations(section_text)              # [{"latex", "type": "inline"|"display", "position", "original"}]
numbered_text, n = number_equations(section_text)  # display equations → (1), (2) ... (재실행해도 안전)
plain = equations_to_text(section_text)            # Word/PDF용 읽기 쉬운 텍스트 (√, σ, ≤ ...)
path = save_equation_image(r"\sigma = E \varepsilon", "eq_1")  # → outputs/figures/eq_1.png
```

### Pipeline Orchestrator (`pipeline/orchestrator.py`)

파이프라인 상태를 `outputs/papers/<run_id>/pipeline_state.json`에 저장한다 (저장소 checkout에서는 저장소, wheel 설치에서는 현재 폴더 기준; `PAPERFACTORY_RUNS_DIR`로 변경 가능). 생성 즉시 저장되며, run_id는 그 폴더 이름이다 (폴더를 옮겨도 옮긴 곳에서 재개·저장된다). 각 단계 승인 후 `complete_step()`을 호출하고, Step 4에서 Step 3으로 돌아가야 할 때는 `revert_to()`를 사용한다. 셸에서는 위 Pipeline 절의 `paperfactory step ...` 명령을 쓴다.

```python
from pipeline import PaperPipeline, PipelineStep, StepGateError, STEP_OUTPUTS

p = PaperPipeline("ML wind pressure prediction", "jweia")   # 저널 키 검증 + 즉시 저장
run_id = p.state.run_id                                     # 기록해 두고 재개에 쓴다
p.update_outputs(references=partial_refs)                   # 단계 완료 없이 중간 저장
warnings = p.complete_step(references=refs, note="18 papers, 12 within 5 years")  # 품질 게이트 경고 목록
p.complete_step(research_design=design, strict=True)        # 게이트 실패 시 StepGateError, 아무것도 바뀌지 않음
p = PaperPipeline.resume(run_id=run_id)                     # 다음 세션: run_id로 재개 (가장 최근 run에 의존하지 않는다)
p.revert_to(PipelineStep.CODE_EXECUTION, note="R² below target; retune")
```

- `complete_step(**outputs)`는 넘긴 필드만 저장한다 (이전에 저장된 출력은 유지). 현재 단계에 속하지 않는 키워드는 허용 목록과 함께 `ValueError`, 타입이 틀리면 `TypeError`. 단계별 키워드는 `STEP_OUTPUTS`와 위 표 참고.
- `PaperPipeline(topic, journal, persist=False)`는 저장하지 않는 임시 run을 만든다. `PaperPipeline.resume()`은 state 파일 경로, run 폴더, `run_id=`를 받으며, 없는 run이면 `FileNotFoundError`.
- 손상된 state 파일은 `ValueError`로 거부되고 `list_runs()`는 경고와 함께 건너뛴다.

### CLI (`cli.py`, 설치 시 `paperfactory`)

스크립트/CI에서 쓰기 좋게 오류 시 `Error: ...`와 종료 코드 1을 반환하며 (traceback은 `--debug`일 때만), `--json`으로 기계 판독 출력, `--strict`로 품질 게이트를 종료 코드로 만든다. 출력은 Windows 코드 페이지 파이프에서도 UTF-8이고, paper JSON은 UTF-8(BOM 포함), UTF-16, CP949를 읽는다. 원고를 받는 명령은 `-p paper.json` 대신 `-r RUN_ID`로 run에 저장된 원고·Figure·저널을 쓸 수 있다. `-f/--figures`는 여러 경로, 쉼표 목록, 따옴표로 감싼 glob(`"outputs/figures/fig_*.png"`), 폴더를 받는다 (기본: run의 `figure_paths`, 없으면 `paper_content["figures"]`).

```bash
paperfactory new -t "<topic>" -j jweia                  # run 생성 (RUN_ID 출력)
paperfactory status -r RUN_ID                           # 진행 상태 + 현재 단계 품질 게이트
paperfactory step complete -r RUN_ID --references refs.json --note "..."   # 단계 완료 기록
paperfactory step save -r RUN_ID --paper paper.json     # 완료 없이 출력 저장
paperfactory step revert -r RUN_ID --to code_execution --note "..."
paperfactory step note -r RUN_ID "메모"
paperfactory check -r RUN_ID --strict                   # run의 원고·Figure·저널로 검증
paperfactory check -p paper.json -j jweia --strict      # Step 5 품질 검증 (FAIL이면 exit 1)
paperfactory checklist -p paper.json -j jweia           # 투고 준비 체크리스트
paperfactory validate-refs -p paper.json -j jweia       # 저널 스타일·DOI·번호·순서·중복 (오프라인; --strict는 error만)
paperfactory convert-refs -p paper.json -s asce_jse -o new.json   # 저널 스타일로 참고문헌 변환 (저널 키와 -o면 본문 인용도 변환; -j는 원고의 현재 저널)
paperfactory verify-refs -p paper.json --strict         # Crossref로 실존·서지 정보 검증
paperfactory check-citations -p paper.json -j jweia     # 본문 인용 ↔ 참고문헌, 그림/표 번호
paperfactory check-numbers -p paper.json --strict       # 초록·본문·표·통계 숫자 대조 (--results results.json -o claims.json: 주장 제안)
paperfactory find-refs "<topic>" -j jweia -o refs.json   # OpenAlex 검색 + Crossref 확인 (-p/-r/--doi: 빠진 공통 문헌)
paperfactory check -p paper.json -j ase --compile       # 조판한 쪽수로 page_limit 확인
paperfactory export -p paper.json -j jweia --format docx latex pdf -o outputs/papers [--strict] [--blind]
paperfactory finalize -r RUN_ID --online [--blind]      # Step 5 게이트 + 출력 + submission_report (실패 시 exit 1)
paperfactory reformat -p paper.json --from jweia --to eng_structures -o new.json
paperfactory abstract -p paper.json -j aci_sj           # 저널 초록 단어 수 제한 기준 점수/제안
paperfactory revision init -p paper.json -c comments.json   # 리뷰 대응 (아래 Revision Tracker)
paperfactory sources -t "<topic>" [--field building_materials] [--all] [--list-fields]   # 공개 데이터셋 카탈로그
paperfactory journals --json                            # 지원 저널 메타데이터
paperfactory journals --q1 [--index SCI+SCIE|ESCI|KCI]  # SJR Q1 저널 (가이드라인 indexing 블록: SJR 연도·사분위수·카테고리, 출처)
paperfactory journals --kiise S                         # 한국정보과학회 우수학술대회 S등급 학술대회 (indexing.kiise_grade)
```

전체 명령: `new`, `status`, `resume`, `runs`, `step` (`complete`, `save`, `revert`, `note`), `check`, `review`, `checklist`, `cover-letter`, `export`, `finalize`, `reformat`, `venues`, `renumber`, `validate-refs`, `verify-refs`, `find-refs`, `check-citations`, `check-numbers`, `check-evidence`, `assign-claim-ids`, `record-source-review`, `verify-bundle`, `compare-bundles`, `ref-from-doi`, `analytics`, `abstract`, `import-bib`, `convert-refs`, `templates`, `revision` (`init`, `status`, `address`, `check`, `letter`, `markup`, `diff`), `sources`, `journals`.

### Revision Tracker (`utils/revision_tracker.py`)

심사 결과가 major/minor revision일 때 리뷰어 코멘트별 답변을 추적하고 point-by-point 답변서를 만든다 (절차는 위 "After Submission: Revision").

```python
from utils.revision_tracker import create_revision, address_comment, generate_response_letter, track_changes

rev = create_revision(paper_content, comments, output_dir="outputs/papers/<run>")  # revision_r1.json, revision_r2.json ... (덮어쓰지 않음) + revision_record.json(최신)
address_comment(rev, 1, "We added five references ...", "Section 1, paragraph 2 revised")  # output_dir로 만든 기록은 즉시 저장 (save_to=로 경로 지정)
save_revision(rev, "revision_record.json"); rev = load_revision("revision_record.json")   # 원자적 저장 / 검증하며 읽기
letter = generate_response_letter(rev)                    # 미응답이 있으면 DRAFT 문구 + [PENDING], "모두 반영" 문장을 쓰지 않음
letter = generate_response_letter(rev, strict=True)       # 미응답이 있으면 ValueError
diff = track_changes(original_paper, revised_paper)       # added_words, removed_words, sections_changed, similarity,
                                                          # fields_changed(title/abstract/keywords/highlights/tables/references/figures/선언문 ...),
                                                          # tables_changed(셀 단위), references_added / references_removed
```

```bash
paperfactory revision init -p paper.json -c comments.json --record revision_record.json
paperfactory revision address --record revision_record.json --id 1 --response "..." --changes "..."
paperfactory revision status --record revision_record.json
paperfactory revision check --record revision_record.json --new paper_v2.json --strict
paperfactory revision letter --record revision_record.json --new paper_v2.json -j jweia -o response_to_reviewers.docx --strict
paperfactory revision markup --new paper_v2.json -j jweia -o marked/
paperfactory revision diff --old paper_v1.json --new paper_v2.json
```
