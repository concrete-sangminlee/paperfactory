"""Korean-language manuscript for 대한토목학회논문집 (``ksce_kr``).

This example writes the seismic damage-state benchmark of ``examples/demo_seismic_dl``
as a Korean paper: Korean title, abstract, keywords and body; English title, abstract,
keywords, tables, figure captions and references, as the journal requires. It reuses the
results, tables and figures of that demo (run ``generate_paper.py`` there first if its
``figures/`` folder is missing) and rebuilds nothing numerical, so every number below is
read from ``analysis_results.json`` / ``paper_content.json`` or quoted from that paper.

The 22 references were produced with ``paperfactory ref-from-doi <DOI> -j ksce_kr`` from
their Crossref records and are listed alphabetically by ``format_references``.

Run from the repository root::

    python examples/demo_ksce_kr/build_paper.py
    python cli.py finalize -p examples/demo_ksce_kr/paper/paper_content.json -j ksce_kr --online
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from utils.citation_converter import format_references  # noqa: E402
from utils.pdf_generator import generate_pdf  # noqa: E402
from utils.quality_checker import check_paper  # noqa: E402
from utils.word_generator import generate_word  # noqa: E402

SEISMIC = ROOT / "examples" / "demo_seismic_dl"
PAPER_DIR = HERE / "paper"

results = json.loads((SEISMIC / "paper" / "analysis_results.json").read_text(encoding="utf-8"))
source = json.loads((SEISMIC / "paper" / "paper_content.json").read_text(encoding="utf-8"))

FIGURES = [
    f"examples/demo_seismic_dl/figures/{name}.png"
    for name in (
        "fig_1_ground_motions",
        "fig_2_idr_vs_spectral_drift",
        "fig_3_damage_distribution",
        "fig_4_cv_boxplot",
        "fig_5_confusion_matrices",
        "fig_6_per_class_recall",
        "fig_7_feature_importance",
    )
]
missing = [f for f in FIGURES if not (ROOT / f).exists()]
if missing:
    sys.exit(f"Missing figures {missing}: run examples/demo_seismic_dl/generate_paper.py first.")

N = results["synthetic_cases"]
BEST = results["best_accuracy"] * 100
BASE = results["baseline_accuracy"] * 100
GAIN = BEST - BASE
PI = results["permutation_importance"]

# ``paperfactory ref-from-doi <DOI ...> -j ksce_kr`` (Crossref), sorted by format_references.
REFERENCES = format_references(
    [
        'Mangalathu, S., Sun, H., Nweke, C.C., Yi, Z., and Burton, H.V. (2020). "Classifying earthquake damage to buildings using machine learning." Earthquake Spectra, Vol. 36, No. 1, pp. 183-208, https://doi.org/10.1177/8755293019878137',
        'Xie, Y., Sichani, M.E., Padgett, J.E., and DesRoches, R. (2020). "The promise of implementing machine learning in earthquake engineering: A state-of-the-art review." Earthquake Spectra, Vol. 36, No. 4, pp. 1769-1801, https://doi.org/10.1177/8755293020919419',
        'Sun, H., Burton, H.V., and Huang, H. (2021). "Machine learning applications for building structural design and performance assessment: State-of-the-art review." Journal of Building Engineering, Vol. 33, Article No. 101816, https://doi.org/10.1016/j.jobe.2020.101816',
        'Zhang, Y., Burton, H.V., Sun, H., and Shokrabadi, M. (2018). "A machine learning framework for assessing post-earthquake structural safety." Structural Safety, Vol. 72, pp. 1-16, https://doi.org/10.1016/j.strusafe.2017.12.001',
        'Morfidis, K., and Kostinakis, K. (2018). "Approaches to the rapid seismic damage prediction of r/c buildings using artificial neural networks." Engineering Structures, Vol. 165, pp. 120-141, https://doi.org/10.1016/j.engstruct.2018.03.028',
        'Xu, Y., Lu, X., Tian, Y., and Huang, Y. (2022). "Real-Time Seismic Damage Prediction and Comparison of Various Ground Motion Intensity Measures Based on Machine Learning." Journal of Earthquake Engineering, Vol. 26, No. 8, pp. 4259-4279, https://doi.org/10.1080/13632469.2020.1826371',
        'Hwang, S.-H., Mangalathu, S., Shin, J., and Jeon, J.-S. (2021). "Machine learning-based approaches for seismic demand and collapse of ductile reinforced concrete building frames." Journal of Building Engineering, Vol. 34, Article No. 101905, https://doi.org/10.1016/j.jobe.2020.101905',
        'Kazemi, F., Asgarkhani, N., and Jankowski, R. (2023). "Machine learning-based seismic response and performance assessment of reinforced concrete buildings." Archives of Civil and Mechanical Engineering, Vol. 23, No. 2, Article No. 94, https://doi.org/10.1007/s43452-023-00631-9',
        'Kazemi, F., Asgarkhani, N., and Jankowski, R. (2023). "Machine learning-based seismic fragility and seismic vulnerability assessment of reinforced concrete structures." Soil Dynamics and Earthquake Engineering, Vol. 166, Article No. 107761, https://doi.org/10.1016/j.soildyn.2023.107761',
        'Demertzis, K., Kostinakis, K., Morfidis, K., and Iliadis, L. (2023). "An interpretable machine learning method for the prediction of R/C buildings\' seismic response." Journal of Building Engineering, Vol. 63, Article No. 105493, https://doi.org/10.1016/j.jobe.2022.105493',
        'Bhatta, S., and Dang, J. (2023). "Seismic damage prediction of RC buildings using machine learning." Earthquake Engineering & Structural Dynamics, Vol. 52, No. 11, pp. 3504-3527, https://doi.org/10.1002/eqe.3907',
        'Bhatta, S., and Dang, J. (2024). "Machine Learning-Based Classification for Rapid Seismic Damage Assessment of Buildings at a Regional Scale." Journal of Earthquake Engineering, Vol. 28, No. 7, pp. 1861-1891, https://doi.org/10.1080/13632469.2023.2252521',
        'Zhang, H., Yu, D., Li, G., and Dong, Z. (2024). "A real-time seismic damage prediction framework based on machine learning for earthquake early warning." Earthquake Engineering & Structural Dynamics, Vol. 53, No. 2, pp. 593-621, https://doi.org/10.1002/eqe.4029',
        'Luk, S.H. (2025). "Machine Learning-Based Methods for the Seismic Damage Classification of RC Buildings." Buildings, Vol. 15, No. 14, Article No. 2395, https://doi.org/10.3390/buildings15142395',
        'Song, X., Cheng, X., Li, Y., Guo, R., Liang, Z., Wang, S., and Zhang, H. (2025). "Comparative study on filter and wrapper methods for selecting ground motion intensity measures in machine learning-based seismic damage assessment of urban reinforced concrete frame structures." Journal of Building Engineering, Vol. 106, Article No. 112515, https://doi.org/10.1016/j.jobe.2025.112515',
        'Kaya, Y.E., and Binici, B. (2025). "Data-driven estimation of maximum interstory drift ratio of reinforced concrete frame buildings with deep learning models." Journal of Building Engineering, Vol. 112, Article No. 113670, https://doi.org/10.1016/j.jobe.2025.113670',
        'Vamvatsikos, D., and Cornell, C.A. (2002). "Incremental dynamic analysis." Earthquake Engineering & Structural Dynamics, Vol. 31, No. 3, pp. 491-514, https://doi.org/10.1002/eqe.141',
        'Rezaeian, S., and Der Kiureghian, A. (2010). "Simulation of synthetic ground motions for specified earthquake and site characteristics." Earthquake Engineering & Structural Dynamics, Vol. 39, No. 10, pp. 1155-1180, https://doi.org/10.1002/eqe.997',
        'Newmark, N.M. (1959). "A Method of Computation for Structural Dynamics." Journal of the Engineering Mechanics Division, Vol. 85, No. 3, pp. 67-94, https://doi.org/10.1061/jmcea3.0000098',
        'Luco, N., and Cornell, C.A. (2007). "Structure-Specific Scalar Intensity Measures for Near-Source and Ordinary Earthquake Ground Motions." Earthquake Spectra, Vol. 23, No. 2, pp. 357-392, https://doi.org/10.1193/1.2723158',
        'Nadeau, C., and Bengio, Y. (2003). "Inference for the Generalization Error." Machine Learning, Vol. 52, No. 3, pp. 239-281, https://doi.org/10.1023/a:1024068626366',
        'Dietterich, T.G. (1998). "Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms." Neural Computation, Vol. 10, No. 7, pp. 1895-1923, https://doi.org/10.1162/089976698300017197',
    ],
    "ksce_kr",
)

ABSTRACT_EN = (
    "Rapid estimates of earthquake damage to buildings are needed before detailed inspection "
    "is possible. This study builds a reproducible benchmark for predicting the damage state "
    "of reinforced concrete frame buildings from information available immediately after an "
    f"event: ground-motion intensity measures and basic building attributes. A dataset of "
    f"{N:,} synthetic cases was generated by pairing nonlinear shear-building models with "
    "stochastic ground motions. The peak inter-story drift ratio was computed by explicit "
    "Newmark integration and mapped to four damage states with assumed drift thresholds of "
    "0.5%, 1% and 2%; the drift itself is never used as an input. Random forest, gradient "
    "boosting and a deep neural network were compared with a logistic baseline that uses only "
    "the elastic spectral drift, using stratified 5-fold cross-validation. The deep neural "
    f"network achieved the highest out-of-fold accuracy ({BEST:.1f}%), followed by random "
    f"forest (83.4%) and gradient boosting (83.2%), against {BASE:.1f}% for the baseline. "
    "McNemar's test did not distinguish the two best models (p = 0.735), whereas the gain "
    "over the baseline was significant (p < 0.001). Almost all errors fall in an adjacent "
    "damage state, and permutation importance identified the elastic spectral drift as the "
    "most informative input. Because data and labels are synthetic, the accuracies "
    "characterise the learning problem defined here and are not field-validated predictions."
)

INTRO = f"""지진 발생 직후 수 시간에서 수일 동안 이루어지는 의사결정, 예를 들어 구조대를 어느 지역에 먼저 보낼지, 어떤 건물의 거주자를 대피시킬지, 어떤 건물을 우선 점검할지는 개별 건물이 얼마나 손상되었는지에 대한 추정에 의존한다. 상세한 공학적 점검은 가장 신뢰할 수 있는 추정을 제공하지만 시간이 오래 걸리고 인력이 제한되어 있어, 도시 규모의 피해가 발생하면 모든 건물을 신속하게 점검하기 어렵다. 이 때문에 지진 직후 즉시 얻을 수 있는 정보, 즉 관측소에서 계측된 지진동 강도 지표(intensity measure, IM)와 건물 목록에 기록된 기본 속성으로부터 손상 상태를 추정하는 방법이 오래전부터 연구되어 왔다.

최근에는 이러한 추정에 기계학습(machine learning, ML)을 적용한 연구가 빠르게 늘고 있다. Xie et al. (2020)은 지진공학 분야의 기계학습 적용 사례를 지진 위험도, 구조 손상 평가, 구조 제어 등으로 나누어 정리하였고, Sun et al. (2021)은 건물의 구조 설계와 성능 평가에 적용된 기계학습 연구를 종합하였다. Mangalathu et al. (2020)은 2014년 South Napa 지진에서 관측된 건물 손상 자료를 이용하여 ATC-20 판정을 분류하였고, 시험 자료에서 약 66%의 건물을 정확히 분류하였다고 보고하였다. Zhang et al. (2018)은 지진 후 구조 안전성을 평가하는 기계학습 체계를 제안하였으며, Morfidis and Kostinakis (2018)는 인공신경망을 이용한 철근콘크리트(reinforced concrete, RC) 건물의 신속한 손상 예측 방법을 비교하였다.

어떤 지진동 강도 지표를 입력으로 쓸지도 중요한 문제이다. Xu et al. (2022)은 여러 지진동 강도 지표를 비교하여 실시간 손상 예측에 유리한 지표 조합을 반복 최적화로 선정하였다. 해석 결과를 학습 자료로 사용하는 연구로는 연성 RC 골조의 지진 요구도와 붕괴를 예측한 Hwang et al. (2021), 최대 층간변위비와 증분동적해석(incremental dynamic analysis, IDA) 곡선의 중앙값을 예측한 Kazemi et al. (2023b), 그리고 같은 연구진이 취약도와 취약성 평가로 확장한 Kazemi et al. (2023a)이 있다. 증분동적해석의 개념은 Vamvatsikos and Cornell (2002)에 의해 정립되었으며, 위의 연구들은 대부분 이 방법으로 생성한 해석 자료를 학습에 사용하였다. Demertzis et al. (2023)은 해석 가능한 기계학습 모델로 RC 건물의 지진 응답을 예측하였다.

실제 지진 피해 자료나 대규모 해석 자료를 이용한 최근 연구도 활발하다. Bhatta and Dang (2023)은 여러 기계학습 모델을 실제 RC 건물의 지진 피해 자료로 학습하여 비교하였고, 후속 연구인 Bhatta and Dang (2024)에서는 세 단계의 판정 분류가 다섯 단계의 손상 등급 분류보다 높은 성능을 보인다고 보고하였다. Zhang et al. (2024)은 지진조기경보를 위해 P파 정보로부터 손상을 실시간 예측하는 체계를 제안하였다. Luk (2025)은 층간변위비로 정의한 손상 등급의 분류에서 XGBoost가 다른 알고리즘보다 대체로 우수함을 보였고, Song et al. (2025)은 도시 RC 골조의 손상 평가에 사용할 지진동 강도 지표를 필터 방식과 래퍼 방식으로 선정하여 비교하였다. Kaya and Binici (2025)는 딥러닝 모델로 RC 골조 건물의 최대 층간변위비를 추정하였다.

그러나 기존 연구들은 손상 등급의 정의, 입력 변수, 학습 자료의 출처, 검증 방법이 서로 달라서 어떤 요인이 예측 성능을 좌우하는지 비교하기 어렵다. 특히 다음 세 가지 공백이 있다. 첫째, 학습 자료와 코드를 공개하여 다른 연구자가 같은 결과를 재현할 수 있는 기준 문제(benchmark)가 드물다. 둘째, 응답으로부터 정의되는 손상 등급을 예측하면서 응답 자체나 응답과 거의 같은 정보를 입력에 포함하는 표적 누설(target leakage)의 위험이 충분히 논의되지 않았다. 셋째, 교차 검증의 폴드 점수에 일반적인 대응표본 t검정을 적용하면 폴드 간 학습 자료의 중복 때문에 유의성이 과대평가되는데(Nadeau and Bengio, 2003), 모델 간 차이의 통계적 유의성을 적절한 검정으로 확인한 연구는 많지 않다.

본 연구는 이러한 공백을 다루기 위해 완전히 재현 가능한 모의 기반 기준 문제를 구축한다. 비선형 전단 건물 모델과 확률론적 지진동을 조합하여 {N:,}개의 사례를 생성하고, 최대 층간변위비로부터 네 단계의 손상 상태를 정의한 뒤, 층간변위비는 입력에서 제외한다. 랜덤 포레스트(random forest, RF), 그래디언트 부스팅(gradient boosting, GB), 심층신경망(deep neural network, DNN)을 탄성 스펙트럼 변위만 사용하는 로지스틱 기준 모델과 비교하고, 계층화 5겹 교차 검증과 McNemar 검정, 보정된 재표본 t검정으로 성능 차이를 평가한다. 본 연구의 기여는 다음과 같다. 첫째, 자료 생성부터 통계 검정까지 하나의 고정된 난수 시드로 재현되는 공개 기준 문제를 제시한다. 둘째, 공학적으로 유도한 특징이 알고리즘 선택보다 예측 성능에 더 큰 영향을 준다는 것을 정량적으로 보인다. 셋째, 모델 비교에 적합한 통계 검정을 적용하여 상위 모델 간의 차이가 유의하지 않음을 확인한다."""

METHOD_GM = """지진동은 시간에 따라 진폭이 변하는 포락 함수로 변조하고 Kanai-Tajimi 필터와 고역 통과 필터를 거친 백색잡음으로 생성하였다. 이 방식은 실제 지진동의 시간적, 주파수적 비정상성을 단순화한 것으로, 관측 기록에 맞추어 모델 변수를 추정하는 방법은 Rezaeian and Der Kiureghian (2010)에 제시되어 있다. 본 연구에서는 지진 시나리오로부터 변수를 추정하지 않고 Table 1의 분포에서 각 변수를 독립적으로 표본 추출하였다. 지반의 탁월 진동수와 감쇠비, 고역 통과 필터의 모서리 진동수, 포락 함수의 상승 시간과 강진 지속 시간, 감쇠율을 균등 분포에서 추출하였고, 최대 지반 가속도(peak ground acceleration, PGA)는 중앙값 0.35 g의 대수정규 분포에서 추출한 목표값에 맞추어 기록의 진폭을 조정하였다. 시간 간격은 0.005초, 지속 시간은 30초이다. Fig. 1은 PGA의 10, 50, 90 백분위수에 해당하는 지진동의 가속도 시간 이력과 5% 감쇠 응답 스펙트럼을 보여 준다."""

METHOD_BLDG = """구조물은 층수 3층에서 12층까지의 비선형 전단 건물로 이상화하였다(Table 2). 각 층은 이선형 이력 거동을 하는 층 스프링으로 표현하였고, 층 높이는 3.2 m로 일정하게 두었다. 1차 고유주기는 층수에 비례하는 값에 대수정규 분포의 변동을 곱하여 정하였으며, 밑면 전단력 강도 계수와 항복 후 강성비는 균등 분포에서 추출하였다. 층 강성과 층 강도는 역삼각형 하중 분포에 의한 층 전단력에 비례하도록 분배하여, 일반적인 설계 관행을 단순하게 반영하였다. 감쇠는 1차와 3차 모드에 5%를 부여한 Rayleigh 감쇠로 모델링하였다. 운동 방정식은 Newmark (1959)의 방법 가운데 명시적 형태(β = 0, γ = 1/2)로 적분하였고, 시간 간격은 지진동과 같은 0.005초이다. 1층의 항복 층간변위비가 0.25%에서 1.5% 사이에 있는 모델만 채택하여 물리적으로 비현실적인 조합을 제외하였다."""

METHOD_DS = """각 사례의 최대 층간변위비(inter-story drift ratio, IDR)는 모든 층과 모든 시간 단계에서의 층간변위비 절댓값의 최댓값으로 계산하였다. 손상 상태는 최대 층간변위비가 0.5% 미만이면 None, 0.5% 이상 1.0% 미만이면 Slight, 1.0% 이상 2.0% 미만이면 Moderate, 2.0% 이상이면 Severe로 정의하였다. 이 경계값은 설계 기준이나 실험에서 유도한 값이 아니라 본 연구의 기준 문제를 정의하기 위해 가정한 값이다. Table 3에 각 손상 상태의 사례 수를 정리하였다. 가장 적은 Severe 상태도 633개 사례(15.8%)를 포함하므로 극단적인 계급 불균형은 없다."""

METHOD_FEAT = r"""입력 변수는 지진 직후 얻을 수 있는 정보로 한정하였다(Table 4). 지진동 강도 지표로는 PGA, 최대 지반 속도(PGV), 주기 0.2초와 1.0초 및 건물 1차 주기에서의 5% 감쇠 스펙트럼 가속도, Arias 강도, 누적 절대 속도(CAV), 유효 지속 시간을 사용하였고, 건물 속성으로는 층수, 1차 주기, 밑면 전단력 강도 계수, 항복 후 강성비를 사용하였다. 여기에 공학적으로 유도한 두 특징, 즉 강도비 $S_a(T_1)/C_y$와 탄성 스펙트럼 변위를 건물 높이로 나눈 값 $S_d(T_1)/H$를 추가하였다. 탄성 스펙트럼 변위는 다음과 같이 계산한다.

$$\frac{S_d(T_1)}{H} = \frac{1}{H}\left(\frac{T_1}{2\pi}\right)^{2} S_a(T_1)\,g \label{eq:sd}$$

여기서 $T_1$은 1차 고유주기, $S_a(T_1)$은 중력가속도 $g$로 정규화한 스펙트럼 가속도, $H$는 건물 높이이다. 구조물별 스칼라 강도 지표가 특정 구조물의 응답을 더 잘 설명한다는 점은 Luco and Cornell (2007)에서 확인되었으며, 식 \eqref{eq:sd}는 서로 다른 주기와 높이를 가진 건물 집단에 대해 이 생각을 확장한 것이다. 손상 상태가 최대 층간변위비로 정의되므로 층간변위비와 그로부터 계산되는 어떤 응답량도 입력에 포함하지 않았다. 이렇게 하여 표적 누설을 원천적으로 차단하였다. 양의 값만 가지며 분포가 치우친 지표는 로그 변환하였다."""

METHOD_MODEL = """세 가지 기계학습 모델과 하나의 기준 모델을 비교하였다. RF는 300개의 결정 트리로 구성하였고, GB는 깊이 3인 트리 200개와 학습률 0.1을 사용하였다. DNN은 두 개의 은닉층을 가진 다층 퍼셉트론으로, 입력은 표준화하였다. 기준 모델은 탄성 스펙트럼 변위의 로그 값 하나만을 입력으로 하는 다항 로지스틱 회귀(LR-Sd)이다. 이 기준 모델은 단일 요구도 지표만으로 얼마나 정확하게 손상 상태를 분류할 수 있는지를 보여 주며, 기계학습 모델이 추가 정보로부터 얻는 이득을 측정하는 기준이 된다. 하이퍼파라미터는 별도로 조정하지 않고 일반적으로 사용하는 값을 그대로 사용하였다."""

METHOD_VAL = """모든 모델은 같은 계층화 5겹 교차 검증 분할에서 평가하였다. 각 사례는 그 사례를 학습에 사용하지 않은 모델에 의해 정확히 한 번 예측되므로, 다섯 폴드의 예측을 합친 폴드 외(out-of-fold) 예측으로 정확도, 가중 F1 점수, 매크로 F1 점수, 그리고 한 단계 이내 정확도를 계산하였다. 폴드 외 정확도의 95% 신뢰구간은 이항 분포의 정규 근사로 구하였다. 두 모델의 차이는 사례별로 짝지은 예측에 McNemar 검정을 적용하여 평가하였는데, 이 검정은 학습 알고리즘을 적은 횟수만 실행할 수 있을 때 제1종 오류를 낮게 유지한다(Dietterich, 1998). 폴드 정확도에 대해서는 폴드 간 학습 자료의 중복을 반영하여 분산을 보정한 재표본 t검정(Nadeau and Bengio, 2003)을 보조적으로 적용하였다. 입력 변수의 중요도는 RF의 불순도 기반 중요도와 검증 폴드에서 계산한 순열 중요도로 평가하였다. 자료 생성, 분할, 학습의 모든 난수는 하나의 시드로 고정하였다."""

R_IM = f"""분류 모델을 학습하기 전에 개별 지표가 응답과 얼마나 관련되는지 살펴보았다. 최대 층간변위비의 로그 값과 각 지표의 로그 값 사이의 Pearson 상관계수는 탄성 스펙트럼 변위 $S_d(T_1)/H$에서 0.959로 가장 크고, 1.0초 스펙트럼 가속도(0.895)와 PGV(0.890)가 그 뒤를 이었으며, 0.2초 스펙트럼 가속도에서 0.717로 가장 작았다. 1차 주기의 스펙트럼 가속도 $S_a(T_1)$ 하나만의 상관계수는 0.819로, 탄성 스펙트럼 변위보다 상당히 낮았다. 이는 건물 집단의 주기 범위가 넓기 때문이다. 같은 스펙트럼 가속도에서 탄성 변위는 주기의 제곱에 비례하여 커지지만 건물 높이는 층수에 선형으로만 증가하므로, 같은 $S_a(T_1)$이라도 저층 건물과 고층 건물에서는 매우 다른 층간변위비를 의미한다. Fig. 2는 전체 {N:,}개 사례의 최대 층간변위비를 탄성 스펙트럼 변위에 대해 나타낸 것이다. 두 값은 강한 상관을 보이지만, 같은 탄성 스펙트럼 변위에서 여러 손상 상태가 겹치는 구간이 넓다. Fig. 3은 건물 높이 그룹별 손상 상태의 분포를 보여 준다. 따라서 여러 지표와 건물 속성을 함께 사용하는 분류 모델이 단일 지표 모델보다 개선될 여지가 있다."""

R_PERF = f"""Table 5는 합친 폴드 외 예측의 성능을, Table 6은 다섯 폴드의 평균과 표준편차를 정리한 것이며, Fig. 4는 폴드별 정확도와 매크로 F1 점수의 분포를 보여 준다. DNN이 정확도 {BEST:.1f}%와 매크로 F1 점수 0.829로 가장 높았고, RF(83.4%)와 GB(83.2%)가 뒤를 이었다. 탄성 스펙트럼 변위만 사용하는 로지스틱 기준 모델의 정확도는 {BASE:.1f}%로, 가장 좋은 기계학습 모델은 건물 속성과 다른 지표를 활용하여 정확도를 {GAIN:.1f}%p 높였다. 한 단계 이내 정확도는 DNN에서 100.0%, 기준 모델에서 99.8%로, 거의 모든 예측이 모의 결과의 손상 상태와 최대 한 단계 차이에 있었다.

폴드 간 정확도의 표준편차는 GB 0.0100, RF 0.0119, DNN 0.0132로, GB가 가장 안정적이었다. 한 폴드가 약 800개의 사례를 포함하므로 가장 큰 표준편차도 약 11개 사례에 해당하며, 모든 모델이 폴드에 관계없이 일관되게 일반화되었다. 세 기계학습 모델의 정확도 차이는 0.4%p에 불과하였다. 탄성 스펙트럼 변위와 강도비가 입력으로 주어지면 손상 상태로의 나머지 사상이 충분히 단순해져서, 세 학습기 모두 수천 개의 사례로부터 이를 학습할 수 있는 것으로 해석된다."""

R_STAT = """합친 폴드 외 정확도의 95% 신뢰구간은 DNN 83.6% ± 1.1%, RF 83.4% ± 1.2%, GB 83.2% ± 1.2%, LR-Sd 80.5% ± 1.2%이다. DNN과 RF를 McNemar 검정으로 비교하면 DNN만 맞힌 사례가 161개, RF만 맞힌 사례가 154개로 χ² = 0.11 (p = 0.735)이었다. 따라서 두 상위 모델의 차이는 5% 유의수준에서 유의하지 않으며, 이 자료에서 두 모델은 동등한 성능을 보인다고 보아야 한다. 다섯 폴드 정확도에 보정된 재표본 t검정을 적용한 결과도 t(4) = 0.23 (p = 0.832)으로 같은 결론을 주었다. 다만 폴드가 다섯 개뿐이므로 이 검정의 검정력은 낮으며, McNemar 검정 결과를 확인하는 보조 자료로만 해석하였다. 반면 DNN과 기준 모델을 비교하면 DNN만 맞힌 사례가 361개, 기준 모델만 맞힌 사례가 238개로 χ² = 24.8 (p < 0.001)이었다. 실무적으로는 기준 모델과의 비교가 더 중요한 정보를 준다. 단일 탄성 요구도 지표만으로도 손상 상태가 상당 부분 구분되며, 추가 입력은 주로 비슷한 탄성 요구도를 받지만 강도, 항복 후 강성, 주기가 다른 건물을 구분하는 데 기여한다."""

R_CONF = """Fig. 5의 혼동 행렬을 보면 오분류는 대각선 바로 옆에 집중되어 있다. 기계학습 모델의 오분류 가운데 인접한 손상 상태로의 오분류가 RF 100.0%, GB 99.7%, DNN 100.0%를 차지하였고, 두 단계 이상 벗어난 예측은 전체 사례의 0.1% 이하였다. Fig. 6은 손상 상태별 재현율을 비교한 것이다. 모든 모델에서 중간 상태인 Slight와 Moderate의 재현율이 양 끝 상태인 None과 Severe보다 낮았다. 세 기계학습 모델의 평균 재현율은 None 93.0%, Slight 81.3%, Moderate 74.9%, Severe 81.0%였다. 연속적인 응답량을 경계값으로 나누어 정의한 순서형 목표 변수에서는 이러한 경향이 자연스럽다. 경계값 근처의 사례는 층간변위비 자체를 관측하지 않는 예측 모델에게 사실상 표지 잡음이 되며, 중간 상태는 양쪽에 모두 경계값을 가지기 때문이다. 재난 대응에서 가장 위험한 오류는 Severe 사례를 None이나 Slight로 예측하는 것인데, DNN에서는 633개의 Severe 사례 가운데 이러한 오류가 하나도 없었다."""

R_FEAT = f"""Fig. 7은 RF 입력 변수의 불순도 기반 중요도와 순열 중요도를 보여 준다. 두 척도 모두 탄성 스펙트럼 변위 $S_d(T_1)/H$를 가장 중요한 변수로 선정하였다. 검증 폴드에서 이 변수를 무작위로 섞으면 RF의 정확도가 평균 {PI["Sd(T1)/H"]:.3f} 낮아졌으며, 두 번째인 강도비 $S_a(T_1)/C_y$는 {PI["Sa(T1)/Cy"]:.3f}, PGV는 {PI["PGV"]:.3f}였다. 요구도와 건물 속성을 결합한 공학적 특징이 가장 중요하다는 결과는 모의 과정과 물리적으로 일치한다. 이선형 시스템의 비탄성 층간변위는 건물 높이에 대한 탄성 변위 요구도와 요구도 대 강도의 비에 의해 지배되며, 어느 하나의 지진동 진폭에 의해 결정되지 않는다. 불순도 기반 중요도는 상관된 변수들, 예를 들어 여러 주기의 스펙트럼 가속도와 PGA 사이에 기여도를 나누어 주는 반면, 순열 중요도는 상관된 변수가 남아 있는 상태에서 한 변수를 제거했을 때의 정확도 손실을 측정하므로 정보가 중복된 변수에서는 작게 나타난다. 유효 지속 시간의 중요도가 낮은 것은 강성 및 강도 저하가 없는 이선형 모델에서는 최대 응답이 반복 횟수에 따라 누적되지 않기 때문으로 해석된다. 저하를 고려하는 모델에서는 지속 시간 관련 지표의 중요도가 커질 것으로 예상된다."""

R_COMP = """기존 연구의 정확도와 수치를 직접 비교하는 것은 의미가 없으며, 본 연구도 그러한 비교를 주장하지 않는다. 서론에서 언급한 연구들은 손상 표지의 출처, 등급의 정의와 개수, 입력 변수, 검증 방법이 본 기준 문제와 다르다. Mangalathu et al. (2020)은 실제 지진 피해 자료의 세 단계 ATC-20 판정에서 시험 자료 정확도 약 66%를 보고하였다. 이러한 관측 표지에는 점검자 간 판정 차이, 알려지지 않은 부지별 지진동, 건물 목록에 없는 구조적 특성이 포함되어 달성 가능한 정확도가 낮아진다. 반면 본 연구의 표지는 모의 응답의 결정론적 함수이고 입력은 가진 지진동을 정확히 기술하므로, 본 연구에서 얻은 83.6%를 관측 자료의 정확도와 같은 척도로 볼 수 없다. Bhatta and Dang (2024)이 세 단계 판정이 다섯 단계 등급보다 분류가 쉽다고 보고한 것은, 본 연구에서 중간 상태의 재현율이 낮게 나타난 결과와 같은 방향이다. 등급 수가 늘어날수록 경계값 근처의 사례가 많아지기 때문이다. Luk (2025)는 IDA로 정의한 손상 등급에서 XGBoost가 대체로 우수하다고 보고하였으나, 본 연구에서는 GB와 RF, DNN의 차이가 통계적으로 유의하지 않았다. 이는 공학적 특징이 입력에 포함되면 알고리즘 간 차이가 줄어든다는 본 연구의 해석과 일치한다. Song et al. (2025)이 강도 지표 선정 방법에 따라 성능이 달라짐을 보인 것처럼, 본 연구에서도 입력 정보의 내용이 알고리즘 선택보다 큰 영향을 주었다. Kaya and Binici (2025)와 Zhang et al. (2024)처럼 층간변위비를 직접 회귀하는 접근은 본 연구의 분류 접근과 상호 보완적이며, 회귀 결과를 손상 상태로 변환할 때에도 경계값 근처의 불확실성은 동일하게 남는다."""

R_PRAC = """정확도 자체는 실제 건물로 옮길 수 없지만, 이 기준 문제의 결과는 신속 손상 평가 도구를 설계하는 데 몇 가지 시사점을 준다. 첫째, 적절히 설정된 분류기 사이의 선택보다 입력 정보의 내용이 더 중요하다. 세 기계학습 모델 사이의 정확도 차이는 0.4%p인 반면, 단일 지표 기준 모델에서 가장 좋은 모델로의 개선은 3.1%p였다. 따라서 더 정교한 학습 알고리즘보다 주기, 강도, 높이와 같은 건물 목록 정보와 부지별 지진동 지표의 품질을 높이는 데 노력을 기울이는 것이 효과적이다. 둘째, 간단한 역학을 입력 특징에 반영하는 것은 비용이 들지 않는다. 탄성 스펙트럼 변위를 입력으로 받은 모델은 변위가 주기의 제곱에 비례한다는 사실을 자료로부터 다시 학습할 필요가 없다. 셋째, 학습과 예측의 계산 비용은 매우 작아서, 지진동 지표가 주어지면 도시 규모의 건물 목록도 수 초 안에 처리할 수 있다. 실제 운용에서는 지진동 지표가 관측소 기록의 보간이나 지진동 예측식으로부터 추정되며, 그 불확실성이 손상 상태 예측으로 전파된다. 따라서 단일 등급보다 확률을 제시하고, 입력의 불확실성을 반영한 자료로 학습하며, 관측된 피해 자료로 검증하는 것이 바람직하다."""

LIMITATIONS = """본 연구의 결과는 다음과 같은 한계를 고려하여 해석해야 한다.

1. 모의 자료: 지진동과 구조 응답이 모두 모의 결과이다. 지진동 변수는 지진 시나리오가 아니라 독립적으로 추출되어 진폭, 주파수 성분, 지속 시간의 결합 분포가 관측 기록과 다르며, 수평 한 성분만 고려하였다.
2. 구조 모델의 이상화: 전단 건물 모델에는 강성 및 강도 저하, 핀칭, P-delta 효과, 비구조 벽체, 비틀림, 붕괴가 포함되지 않았고, 강성과 강도의 분포는 하나의 설계 형태를 따른다.
3. 손상 경계값: 층간변위비 경계값은 기준이나 실험에 근거한 값이 아닌 가정값이며, 기둥이나 접합부의 전단 파괴와 같은 국부 파괴 모드는 반영되지 않는다.
4. 정확한 입력: 지진동 지표는 모델을 가진한 지진동에서 직접 계산되었으나, 실제 지진 후에는 인근 관측소나 예측식으로부터 상당한 불확실성을 가지고 추정되며 건물 속성 역시 불확실하다.
5. 모델 설정: 하이퍼파라미터를 조정하지 않았고 DNN 구조가 작으며, 순서형 분류나 비용 민감 학습은 검토하지 않았다.

한계 1에서 4 때문에 본 연구의 정확도는 실제 건물에서 기대할 수 있는 정확도의 상한으로 보아야 한다."""

CONCL = f"""본 연구는 지진 직후 얻을 수 있는 지진동 강도 지표와 건물 속성으로 RC 골조 건물의 손상 상태를 분류하는 재현 가능한 모의 기반 기준 문제를 구축하고, 세 가지 기계학습 모델을 단일 지표 기준 모델과 비교하였다. 주요 결론은 다음과 같다.

1. 비선형 전단 건물 모델과 확률론적 지진동으로 {N:,}개의 사례를 생성하고, 손상 상태를 정의하는 층간변위비를 입력에서 제외하여 표적 누설이 없는 분류 문제를 구성하였다.
2. DNN이 폴드 외 정확도 {BEST:.1f}%로 가장 높았고 RF(83.4%)와 GB(83.2%)가 뒤를 이었으며, 탄성 스펙트럼 변위만 사용하는 기준 모델은 {BASE:.1f}%였다.
3. McNemar 검정에서 두 상위 모델의 차이는 유의하지 않았으나(p = 0.735), 기준 모델 대비 개선은 유의하였다(p < 0.001). 알고리즘 선택보다 입력 정보가 성능에 더 큰 영향을 주었다.
4. 오분류의 대부분은 인접 손상 상태로 발생하였으며, 중간 상태의 재현율이 양 끝 상태보다 낮았다.
5. 순열 중요도에서 탄성 스펙트럼 변위가 가장 중요한 입력이었으며, 이는 비탄성 층간변위가 탄성 변위 요구도와 강도비에 의해 지배된다는 역학적 해석과 일치한다.

모의 자료와 가정한 경계값을 사용하였으므로 본 연구의 정확도는 현장에서 검증된 예측 성능이 아니다. 향후 연구에서는 관측 지진동과 강성 및 강도 저하를 고려한 골조 모델, 그리고 실제 피해 자료를 이용하여 이 기준 문제를 확장할 계획이다."""

sections = [
    {"heading": "1. 서 론", "content": INTRO},
    {
        "heading": "2. 연구 방법",
        "content": "본 장에서는 지진동과 구조 모델의 생성, 손상 상태의 정의, 입력 변수, 분류 모델, 검증 방법을 차례로 설명한다.",
        "subsections": [
            {"heading": "2.1 확률론적 지진동", "content": METHOD_GM},
            {"heading": "2.2 비선형 전단 건물 모델", "content": METHOD_BLDG},
            {"heading": "2.3 손상 상태의 정의", "content": METHOD_DS},
            {"heading": "2.4 입력 변수와 표적 누설 방지", "content": METHOD_FEAT},
            {"heading": "2.5 분류 모델", "content": METHOD_MODEL},
            {"heading": "2.6 검증 및 통계 분석", "content": METHOD_VAL},
        ],
    },
    {
        "heading": "3. 결과 및 고찰",
        "content": "본 장에서는 지진동 지표와 응답의 관계, 분류 성능과 통계 검정, 오분류 구조, 입력 변수의 중요도를 차례로 살펴보고 기존 연구와 비교한다.",
        "subsections": [
            {"heading": "3.1 지진동 강도 지표와 층간변위비의 관계", "content": R_IM},
            {"heading": "3.2 분류 성능", "content": R_PERF},
            {"heading": "3.3 모델 비교의 통계적 유의성", "content": R_STAT},
            {"heading": "3.4 오분류 구조와 손상 상태별 재현율", "content": R_CONF},
            {"heading": "3.5 입력 변수의 중요도", "content": R_FEAT},
            {"heading": "3.6 기존 연구와의 비교", "content": R_COMP},
            {"heading": "3.7 실무적 시사점", "content": R_PRAC},
            {"heading": "3.8 한계", "content": LIMITATIONS},
        ],
    },
    {"heading": "4. 결 론", "content": CONCL},
]

paper = {
    "language": "ko",
    "title": "지진동 강도 지표를 이용한 RC 골조 건물의 지진 손상 상태 기계학습 분류: 재현 가능한 모의 기반 기준 문제",
    "title_en": (
        "Machine Learning Classification of Seismic Damage States of RC Frame Buildings from "
        "Ground-Motion Intensity Measures: A Reproducible Simulation-Based Benchmark"
    ),
    "authors": "PaperFactory 예제",
    "authors_en": "PaperFactory Demo",
    "abstract": (
        "지진 직후 건물별 손상 추정은 상세 점검 이전의 의사결정에 필요하다. 본 연구는 지진동 "
        "강도 지표와 기본 건물 속성으로 철근콘크리트 골조 건물의 손상 상태를 예측하는 재현 가능한 "
        f"모의 기반 기준 문제를 구축하였다. 비선형 전단 건물 모델과 확률론적 지진동으로 {N:,}개의 "
        "사례를 생성하고, 최대 층간변위비로 네 단계의 손상 상태를 정의하였으며, 층간변위비는 입력에서 "
        "제외하였다. 계층화 5겹 교차 검증에서 심층신경망이 정확도 "
        f"{BEST:.1f}%로 가장 높았고, 탄성 스펙트럼 변위만 사용한 기준 모델은 {BASE:.1f}%였다. 두 상위 "
        "모델의 차이는 McNemar 검정에서 유의하지 않았으나 기준 모델 대비 개선은 유의하였다. 오분류는 "
        "대부분 인접 손상 상태에서 발생하였고, 탄성 스펙트럼 변위가 가장 중요한 입력이었다. 자료와 "
        "표지가 모의 결과이므로 정확도는 현장에서 검증된 예측 성능이 아니다."
    ),
    "abstract_en": ABSTRACT_EN,
    "keywords": "지진 손상 평가; 기계학습; 철근콘크리트 골조; 지진동 강도 지표; 확률론적 지진동",
    "keywords_en": (
        "Seismic damage assessment; Machine learning; Reinforced concrete frame; "
        "Intensity measure; Stochastic ground motion"
    ),
    "sections": sections,
    "tables": source["tables"],
    "figure_captions": source["figure_captions"],
    "figures": FIGURES,
    "references": REFERENCES,
    "comparisons": [
        "Mangalathu et al. (2020): about 66% on three observed ATC-20 tags; labels differ, no common scale",
        "Bhatta and Dang (2024): fewer classes are easier, consistent with the low recall of the intermediate states",
        "Luk (2025): XGBoost generally best; here the three ML models are statistically equivalent",
        "Song et al. (2025): the choice of intensity measures changes performance; here inputs matter more than the algorithm",
    ],
    "limitations": [
        "synthetic ground motions and responses",
        "idealised shear-building model without degradation or collapse",
        "assumed drift thresholds and no local failure modes",
        "exact intensity measures and building attributes as inputs",
        "untuned hyperparameters and a small DNN",
    ],
    "conflict_of_interest": "저자는 이 논문과 관련된 이해상충이 없음을 밝힌다.",
    "acknowledgments": (
        "이 논문은 PaperFactory의 기능을 보여 주기 위한 예제로, 별도의 연구비 지원을 받지 않았다."
    ),
    "data_availability": (
        "자료 생성, 모델 학습, 그림 작성에 사용한 코드는 PaperFactory 저장소의 "
        "examples/demo_seismic_dl/generate_paper.py에 있으며, 고정된 난수 시드로 모든 결과를 재현할 수 있다."
    ),
    "ai_declaration": (
        "이 원고는 PaperFactory 예제로서 생성형 AI 도구를 이용하여 작성되었다. 수치 결과는 공개된 "
        "코드의 실행 결과에서 가져왔으며, 참고문헌은 Crossref에서 서지 정보를 확인하였다."
    ),
}

PAPER_DIR.mkdir(parents=True, exist_ok=True)
(PAPER_DIR / "paper_content.json").write_text(
    json.dumps(paper, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)

figures = [str(ROOT / f) for f in FIGURES]
report = check_paper(paper, "ksce_kr", figures=figures)
(HERE / "quality_report.json").write_text(
    json.dumps(
        {k: report[k] for k in ("score", "passed", "critical_failures", "summary", "checks")},
        ensure_ascii=False,
        indent=2,
    )
    + "\n",
    encoding="utf-8",
)
print(report["summary"])
# The exporters name files after the (Korean) title; ASCII names unzip cleanly everywhere.
for path, name in (
    (
        generate_word(paper, "ksce_kr", figures, output_dir=str(PAPER_DIR)),
        "seismic_damage_ksce_kr.docx",
    ),
    (
        generate_pdf(paper, "ksce_kr", figures, output_dir=str(PAPER_DIR)),
        "seismic_damage_ksce_kr.pdf",
    ),
):
    target = PAPER_DIR / name
    Path(path).replace(target)
    print("Wrote", target.relative_to(ROOT))
for check in report["checks"]:
    if not check["passed"]:
        print(f"  [{check['severity']}] {check['name']}: {check['message']}")
