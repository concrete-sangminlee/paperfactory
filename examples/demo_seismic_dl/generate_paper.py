"""
Demo: Machine-learning classification of seismic damage states of RC frame buildings
Target journal: Engineering Structures (Elsevier Vancouver, numbered references)

Everything in the manuscript is computed by this script:

1. Synthetic data (numpy/scipy only, fixed seed): 4,000 pairs of a nonlinear shear-building
   model (3-12 stories, bilinear hysteretic story springs) and a stochastic ground motion
   (modulated, Kanai-Tajimi filtered white noise with a high-pass filter). The peak
   inter-story drift ratio (IDR) is obtained by explicit Newmark (central-difference) time
   integration and mapped to four damage states with assumed drift thresholds.
2. Classifiers (RF, GB, DNN and a one-feature logistic baseline) predict the damage state from
   ground-motion intensity measures and building attributes only - never from the response
   (the drift defines the label, so using it as an input would be target leakage).
3. Stratified 5-fold cross-validation, confidence intervals, McNemar tests and the corrected resampled t-test,
   permutation importance; the narrative branches on the computed results.

References are real papers verified on Crossref (``paperfactory verify-refs``); the in-text
``[@key]`` markers are numbered in order of first appearance (Elsevier Vancouver).
"""

import json
import os
import re
import sys
import time

import matplotlib
import numpy as np
from scipy import stats
from scipy.linalg import eigh
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from utils.claim_evidence import write_result_claims
from utils.figure_utils import get_colors, get_figsize, save_figure, setup_style
from utils.pdf_generator import generate_pdf
from utils.quality_checker import check_paper
from utils.stats_utils import corrected_resampled_ttest
from utils.word_generator import generate_word

setup_style()
colors = get_colors()
SEED = 42
np.random.seed(SEED)
rng = np.random.default_rng(SEED)

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)
t_start = time.time()

print("=" * 60)
print("PaperFactory Demo: ML seismic damage-state classification")
print("=" * 60)

# ── Simulation parameters ────────────────────────────────────────────────────
G = 9.81  # m/s^2
N_REC = 4000  # building / ground-motion pairs
DT = 0.005  # s, time step of the ground motions and of the integration
DURATION = 30.0  # s
NT = int(round(DURATION / DT))
H_STORY = 3.2  # m
ZETA = 0.05  # Rayleigh damping ratio (modes 1 and 3)
STORIES = (3, 12)
T1_PER_STORY = 0.15  # s per story (median period T1 = 0.15 N)
T1_LOG_STD = 0.2
CY_RANGE = (0.10, 0.30)  # base shear strength coefficient Vy/W
ALPHA_RANGE = (0.01, 0.05)  # post-yield stiffness ratio
FG_RANGE = (1.5, 6.0)  # Hz, Kanai-Tajimi predominant frequency
ZG_RANGE = (0.3, 0.7)  # Kanai-Tajimi damping ratio
FC_RANGE = (0.1, 0.3)  # Hz, high-pass corner frequency
ZC = 0.7  # high-pass filter damping ratio
RISE_RANGE = (1.0, 3.0)  # s, build-up time of the envelope
STRONG_RANGE = (4.0, 16.0)  # s, strong-motion plateau
DECAY_RANGE = (0.15, 0.5)  # 1/s, exponential decay rate
PGA_MEDIAN, PGA_LOG_STD, PGA_BOUNDS = 0.35, 0.6, (0.05, 1.5)  # g
STIFF_EXP, STRENGTH_EXP = 0.5, 0.75  # k_i ~ S_i^0.5, V_y,i ~ S_i^0.75 (S_i: design shear)
THETA_Y_BOUNDS = (0.0025, 0.015)  # plausibility filter on the story yield drift ratio
DS_THRESHOLDS = (0.005, 0.010, 0.020)  # peak IDR thresholds (assumed, see Section 3.3)
damage_names = ["None", "Slight", "Moderate", "Severe"]


# ── 1. Stochastic ground motions ─────────────────────────────────────────────
def simulate_ground_motions(n):
    """Modulated, Kanai-Tajimi filtered white noise with a Clough-Penzien-type high-pass filter."""
    p = {
        "f_g": rng.uniform(*FG_RANGE, n),
        "z_g": rng.uniform(*ZG_RANGE, n),
        "f_c": rng.uniform(*FC_RANGE, n),
        "t_rise": rng.uniform(*RISE_RANGE, n),
        "t_strong": rng.uniform(*STRONG_RANGE, n),
        "decay": rng.uniform(*DECAY_RANGE, n),
        "pga": np.clip(np.exp(rng.normal(np.log(PGA_MEDIAN), PGA_LOG_STD, n)), *PGA_BOUNDS),
    }
    t = np.arange(NT) * DT
    white = rng.standard_normal((n, NT))
    om = 2 * np.pi * np.fft.rfftfreq(NT, DT)[None, :]
    wg, zg = 2 * np.pi * p["f_g"][:, None], p["z_g"][:, None]
    wc = 2 * np.pi * p["f_c"][:, None]
    h_kt = (wg**2 + 2j * zg * wg * om) / (wg**2 - om**2 + 2j * zg * wg * om)
    h_hp = om**2 / (wc**2 - om**2 + 2j * ZC * wc * om)
    acc = np.fft.irfft(np.fft.rfft(white, axis=1) * h_kt * h_hp, n=NT, axis=1)
    t1 = p["t_rise"][:, None]
    t2 = t1 + p["t_strong"][:, None]
    tt = t[None, :]
    env = np.where(
        tt < t1, (tt / t1) ** 2, np.where(tt < t2, 1.0, np.exp(-p["decay"][:, None] * (tt - t2)))
    )
    acc *= env
    acc *= (p["pga"] * G / np.abs(acc).max(axis=1))[:, None]
    return t, acc, p


def response_spectra(acc, periods, zeta=ZETA):
    """Pseudo-spectral acceleration (g) of linear SDOF oscillators, Newmark average acceleration.

    acc: (n, NT) ground acceleration (m/s^2); periods: (n, m) periods (s), one row per record.
    """
    w = 2 * np.pi / periods
    c, k = 2 * zeta * w, w**2
    beta, gam = 0.25, 0.5
    keff = k + gam / (beta * DT) * c + 1 / (beta * DT**2)
    a1 = 1 / (beta * DT) + gam / beta * c
    a2 = 1 / (2 * beta) + DT * (gam / (2 * beta) - 1) * c
    u, v = np.zeros_like(w), np.zeros_like(w)
    a = -acc[:, :1] * np.ones_like(w)
    umax = np.zeros_like(w)
    for i in range(1, acc.shape[1]):
        du = (-(acc[:, i : i + 1] - acc[:, i - 1 : i]) + a1 * v + a2 * a) / keff
        dv = gam / (beta * DT) * du - gam / beta * v + DT * (1 - gam / (2 * beta)) * a
        da = du / (beta * DT**2) - v / (beta * DT) - a / (2 * beta)
        u += du
        v += dv
        a += da
        np.maximum(umax, np.abs(u), out=umax)
    return umax * w**2 / G


# ── 2. Nonlinear shear-building models ───────────────────────────────────────
def shear_profile(n_stories):
    """Story shear distribution of a triangular (first-mode-like) lateral load, S_1 = 1."""
    j = np.arange(1, n_stories + 1, dtype=float)
    return np.cumsum(j[::-1])[::-1] / j.sum()


def unit_stiffness_matrix(s):
    n = len(s)
    k = np.zeros((n, n))
    for i in range(n):
        k[i, i] += s[i]
        if i + 1 < n:
            k[i, i] += s[i + 1]
            k[i, i + 1] -= s[i + 1]
            k[i + 1, i] -= s[i + 1]
    return k


def frame_properties(n_stories, t1):
    """Stiffness/strength profiles, eigenvalues, base stiffness k0 and Rayleigh coefficients.

    Unit floor masses; story stiffness k_i = k0 S_i^STIFF_EXP, yield shear Vy_i = Cy W S_i^STRENGTH_EXP.
    """
    shear = shear_profile(n_stories)
    s, sv = shear**STIFF_EXP, shear**STRENGTH_EXP
    lam = eigh(unit_stiffness_matrix(s), eigvals_only=True)
    w1 = 2 * np.pi / t1
    k0 = w1**2 / lam[0]
    wj = np.sqrt(lam[min(2, n_stories - 1)] * k0)
    a0 = 2 * ZETA * w1 * wj / (w1 + wj)
    a1 = 2 * ZETA / (w1 + wj)
    w_max = np.sqrt(lam[-1] * k0)
    return s, sv, lam, k0, a0, a1, w_max


def simulate_frames(ag, n_stories, t1, cy, alpha, elastic=False):
    """Peak story drift ratios (n, N) by explicit Newmark (beta=0, gamma=1/2) integration.

    Story springs: an elastic-perfectly-plastic spring (stiffness (1-alpha)k, strength
    (1-alpha)Vy) in parallel with a linear spring alpha*k, i.e. bilinear kinematic hardening.
    Damping forces use the half-step (lagged) velocity of the central-difference scheme.
    """
    n = len(t1)
    s, sv, lam, k0, a0, a1, _ = frame_properties(n_stories, t1)
    k = k0[:, None] * s[None, :]
    vy = cy[:, None] * n_stories * G * sv[None, :]
    al = alpha[:, None]
    fy_p = np.full_like(k, np.inf) if elastic else (1 - al) * vy
    u = np.zeros((n, n_stories))
    vh = np.zeros_like(u)
    fp = np.zeros_like(u)
    d_prev = np.zeros_like(u)
    d_max = np.zeros_like(u)
    zero_col = np.zeros((n, 1))
    for i in range(NT):
        d = np.diff(u, axis=1, prepend=0.0)
        fp = np.clip(fp + (1 - al) * k * (d - d_prev), -fy_p, fy_p)
        d_prev = d
        shear = fp + al * k * d + a1[:, None] * k * np.diff(vh, axis=1, prepend=0.0)
        f_int = shear - np.concatenate([shear[:, 1:], zero_col], axis=1)
        vh += DT * (-f_int - a0[:, None] * vh - ag[:, i : i + 1])
        u += DT * vh
        np.maximum(d_max, np.abs(d), out=d_max)
    return d_max / H_STORY


def linear_newmark_reference(ag, n_stories, t1):
    """Implicit Newmark (average acceleration) solution of the elastic MDOF model (one record)."""
    s, _, lam, k0, a0, a1, _ = frame_properties(n_stories, np.array([t1]))
    kmat = k0[0] * unit_stiffness_matrix(s)
    cmat = a0[0] * np.eye(n_stories) + a1[0] * kmat
    beta, gam = 0.25, 0.5
    keff = kmat + gam / (beta * DT) * cmat + np.eye(n_stories) / (beta * DT**2)
    keff_inv = np.linalg.inv(keff)
    am = np.eye(n_stories) / (beta * DT) + gam / beta * cmat
    bm = np.eye(n_stories) / (2 * beta) + DT * (gam / (2 * beta) - 1) * cmat
    u, v = np.zeros(n_stories), np.zeros(n_stories)
    a = -ag[0] * np.ones(n_stories)
    d_max = np.zeros(n_stories)
    for i in range(1, len(ag)):
        du = keff_inv @ (-(ag[i] - ag[i - 1]) * np.ones(n_stories) + am @ v + bm @ a)
        dv = gam / (beta * DT) * du - gam / beta * v + DT * (1 - gam / (2 * beta)) * a
        da = du / (beta * DT**2) - v / (beta * DT) - a / (2 * beta)
        u, v, a = u + du, v + dv, a + da
        np.maximum(d_max, np.abs(np.diff(u, prepend=0.0)), out=d_max)
    return d_max / H_STORY


print("\n[Step 3] Simulating synthetic ground motions and nonlinear shear buildings...")
t_axis, acc, gm = simulate_ground_motions(N_REC)


def yield_drift(n_stories, t1, cy):
    """Yield drift ratio Vy_1 / (k_1 h) of the first story (S_1 = 1)."""
    out = np.zeros(len(t1))
    for n_s in np.unique(n_stories):
        m = n_stories == n_s
        k0 = frame_properties(int(n_s), t1[m])[3]
        out[m] = cy[m] * n_s * G / (k0 * H_STORY)
    return out


def sample_buildings(n):
    """Sample N, T1, Cy, alpha; resample cases whose yield drift ratio is implausible."""
    n_st = rng.integers(STORIES[0], STORIES[1] + 1, n)
    t1 = T1_PER_STORY * n_st * np.exp(rng.normal(0.0, T1_LOG_STD, n))
    cy = rng.uniform(*CY_RANGE, n)
    n_draws = n
    while True:
        bad = np.where(
            (yield_drift(n_st, t1, cy) < THETA_Y_BOUNDS[0])
            | (yield_drift(n_st, t1, cy) > THETA_Y_BOUNDS[1])
        )[0]
        if not len(bad):
            break
        n_draws += len(bad)
        n_st[bad] = rng.integers(STORIES[0], STORIES[1] + 1, len(bad))
        t1[bad] = T1_PER_STORY * n_st[bad] * np.exp(rng.normal(0.0, T1_LOG_STD, len(bad)))
        cy[bad] = rng.uniform(*CY_RANGE, len(bad))
    return n_st, t1, cy, rng.uniform(*ALPHA_RANGE, n), n_draws


n_st, T1, Cy, alpha, n_building_draws = sample_buildings(N_REC)

# Intensity measures
vel = np.cumsum(acc, axis=1) * DT
pga = np.abs(acc).max(axis=1) / G
pgv = np.abs(vel).max(axis=1)
arias_cum = np.cumsum(acc**2, axis=1) * DT * np.pi / (2 * G)
arias = arias_cum[:, -1]
cav = np.abs(acc).sum(axis=1) * DT
i05 = (arias_cum >= 0.05 * arias[:, None]).argmax(axis=1)
i95 = (arias_cum >= 0.95 * arias[:, None]).argmax(axis=1)
d595 = (i95 - i05) * DT
sa = response_spectra(acc, np.stack([np.full(N_REC, 0.2), np.full(N_REC, 1.0), T1], axis=1))
sa02, sa10, sa_t1 = sa[:, 0], sa[:, 1], sa[:, 2]

# Nonlinear response (grouped by number of stories)
idr_story = {}
idr = np.zeros(N_REC)
story_of_max = np.zeros(N_REC, dtype=int)
theta_y = np.zeros(N_REC)
dt_ratio = 0.0
for n_s in range(STORIES[0], STORIES[1] + 1):
    idx = np.where(n_st == n_s)[0]
    drifts = simulate_frames(acc[idx], n_s, T1[idx], Cy[idx], alpha[idx])
    idr[idx] = drifts.max(axis=1)
    story_of_max[idx] = drifts.argmax(axis=1) + 1
    s_, sv_, lam_, k0_, a0_, a1_, wmax_ = frame_properties(n_s, T1[idx])
    theta_y[idx] = Cy[idx] * n_s * G / (k0_ * H_STORY)  # first-story yield drift ratio
    xi_max = 0.5 * (a0_ / wmax_ + a1_ * wmax_)
    dt_crit = 2.0 / wmax_ * (np.sqrt(1 + xi_max**2) - xi_max)
    dt_ratio = max(dt_ratio, float(np.max(DT / dt_crit)))
mu = idr / theta_y
y = np.digitize(idr, DS_THRESHOLDS)
counts = np.bincount(y, minlength=4)

# Verification of the explicit integrator against implicit Newmark (elastic models)
ver_idx = [int(np.where(n_st == n_s)[0][0]) for n_s in (3, 6, 9, 12)]
ver_err = []
for i in ver_idx:
    explicit = simulate_frames(
        acc[[i]], int(n_st[i]), T1[[i]], Cy[[i]], alpha[[i]], elastic=True
    ).ravel()
    implicit = linear_newmark_reference(acc[i], int(n_st[i]), float(T1[i]))
    ver_err.append(float(np.max(np.abs(explicit - implicit) / implicit.max())))
ver_err_max = max(ver_err)
sim_time = time.time() - t_start

print(f"  {N_REC} records simulated in {sim_time:.0f} s")
print(f"  Damage-state counts: {dict(zip(damage_names, counts.tolist(), strict=True))}")
print(f"  Peak IDR quantiles (5/50/95%): {np.percentile(idr * 100, [5, 50, 95]).round(3)} %")
print(f"  Yield drift ratio range: {theta_y.min() * 100:.2f}-{theta_y.max() * 100:.2f} %")
print(f"  max dt/dt_crit = {dt_ratio:.3f}; explicit vs implicit elastic error = {ver_err_max:.2%}")

# ── Feature matrix (no response quantities: the drift defines the label) ─────
feature_names = [
    "PGA",
    "PGV",
    "Sa(0.2s)",
    "Sa(1.0s)",
    "Sa(T1)",
    "Ia",
    "CAV",
    "D5-95",
    "N",
    "T1",
    "Cy",
    "alpha",
    "Sa(T1)/Cy",
    "Sd(T1)/H",
]
sd_h = sa_t1 * G * (T1 / (2 * np.pi)) ** 2 / (n_st * H_STORY)  # elastic spectral drift
X_raw = np.column_stack(
    [pga, pgv, sa02, sa10, sa_t1, arias, cav, d595, n_st, T1, Cy, alpha, sa_t1 / Cy, sd_h]
)
X = X_raw.copy()
LOG_COLS = [0, 1, 2, 3, 4, 5, 6, 12, 13]  # log-transform positive, skewed intensity measures
X[:, LOG_COLS] = np.log(X[:, LOG_COLS])
n_features = len(feature_names)
IDX_BASE = feature_names.index("Sd(T1)/H")

# Dataset statistics used in the text
corr = {
    name: float(stats.pearsonr(np.log(col), np.log(idr))[0])
    for name, col in [
        ("PGA", pga),
        ("PGV", pgv),
        ("Sa(0.2s)", sa02),
        ("Sa(1.0s)", sa10),
        ("Sa(T1)", sa_t1),
        ("Ia", arias),
        ("CAV", cav),
        ("Sa(T1)/Cy", sa_t1 / Cy),
        ("Sd(T1)/H", sd_h),
    ]
}
corr_order = sorted(corr, key=lambda k_: -corr[k_])
yielded_share = float(np.mean(mu > 1.0))
rel_height = (story_of_max - 0.5) / n_st
third_share = [
    float(np.mean((rel_height >= lo) & (rel_height < lo + 1 / 3))) for lo in (0, 1 / 3, 2 / 3)
]

# ── 3. Machine learning with stratified 5-fold CV ────────────────────────────
print("\n  Training classifiers with stratified 5-fold CV...")
models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=300, min_samples_leaf=2, random_state=SEED, n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.1, random_state=SEED
    ),
    "Deep Neural Network": make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(64, 32, 16),
            alpha=1e-3,
            early_stopping=True,
            max_iter=2000,
            random_state=SEED,
        ),
    ),
    "Baseline (logistic, ln Sd(T1)/H)": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000)
    ),
}
BASELINE = "Baseline (logistic, ln Sd(T1)/H)"
ML_MODELS = [m for m in models if m != BASELINE]
ABBR = {
    "Random Forest": "RF",
    "Gradient Boosting": "GB",
    "Deep Neural Network": "DNN",
    BASELINE: "LR-Sd",
}
TREE_MODELS = {"Random Forest", "Gradient Boosting"}

cv_results = {m: {"acc": [], "f1w": [], "f1m": []} for m in models}
fit_time = {m: [] for m in models}
predict_time = {m: [] for m in models}
y_pred_all = {m: np.zeros_like(y) for m in models}
perm_folds = []
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
for train_idx, test_idx in skf.split(X, y):
    for name, model in models.items():
        cols = [IDX_BASE] if name == BASELINE else list(range(n_features))
        t0 = time.perf_counter()
        fitted = clone(model).fit(X[train_idx][:, cols], y[train_idx])
        fit_time[name].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        pred = fitted.predict(X[test_idx][:, cols])
        predict_time[name].append((time.perf_counter() - t0) / len(test_idx) * 1000)
        y_pred_all[name][test_idx] = pred
        cv_results[name]["acc"].append(accuracy_score(y[test_idx], pred))
        cv_results[name]["f1w"].append(f1_score(y[test_idx], pred, average="weighted"))
        cv_results[name]["f1m"].append(f1_score(y[test_idx], pred, average="macro"))
        if name == "Random Forest":
            pi = permutation_importance(
                fitted, X[test_idx], y[test_idx], n_repeats=5, random_state=SEED, n_jobs=-1
            )
            perm_folds.append(pi.importances_mean)

overall = {}
for name in models:
    pred = y_pred_all[name]
    overall[name] = {
        "acc": accuracy_score(y, pred),
        "f1w": f1_score(y, pred, average="weighted"),
        "f1m": f1_score(y, pred, average="macro"),
        "within1": float(np.mean(np.abs(pred - y) <= 1)),
    }
    print(
        f"  {name}: Acc={overall[name]['acc']:.4f}, F1w={overall[name]['f1w']:.4f}, "
        f"F1m={overall[name]['f1m']:.4f}"
    )

rf_full = RandomForestClassifier(
    n_estimators=300, min_samples_leaf=2, random_state=SEED, n_jobs=-1
).fit(X, y)
imp = rf_full.feature_importances_
perm = np.mean(perm_folds, axis=0)

# ── Data-driven findings ─────────────────────────────────────────────────────
# Every comparative statement in the manuscript is derived from these values.
FEATURE_GROUPS = {
    "spectral": ["Sa(0.2s)", "Sa(1.0s)", "Sa(T1)"],
    "peak": ["PGA", "PGV"],
    "energy and duration": ["Ia", "CAV", "D5-95"],
    "building": ["N", "T1", "Cy", "alpha"],
    "engineered": ["Sa(T1)/Cy", "Sd(T1)/H"],
}
FEATURE_LABELS = {
    "PGA": "peak ground acceleration (PGA)",
    "PGV": "peak ground velocity (PGV)",
    "Sa(0.2s)": "Sa(0.2 s)",
    "Sa(1.0s)": "Sa(1.0 s)",
    "Sa(T1)": "Sa(T1)",
    "Ia": "Arias intensity (Ia)",
    "CAV": "cumulative absolute velocity (CAV)",
    "D5-95": "significant duration (D5-95)",
    "N": "number of stories (N)",
    "T1": "fundamental period (T1)",
    "Cy": "base shear strength coefficient (Cy)",
    "alpha": "post-yield stiffness ratio (alpha)",
    "Sa(T1)/Cy": "strength ratio Sa(T1)/Cy",
    "Sd(T1)/H": "elastic spectral drift Sd(T1)/H",
}


def fmt_list(items):
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def label(feature):
    return FEATURE_LABELS.get(feature, feature)


ranking = sorted(ML_MODELS, key=lambda n: overall[n]["acc"], reverse=True)
best, second, third = ranking
best_ab = ABBR[best]
acc_min = min(overall[n]["acc"] for n in ML_MODELS)
gap_pp = (overall[best]["acc"] - overall[second]["acc"]) * 100
gain_vs_base_pp = (overall[best]["acc"] - overall[BASELINE]["acc"]) * 100
best_tree = max(TREE_MODELS, key=lambda n: overall[n]["acc"])
cv_std = {n: float(np.std(cv_results[n]["acc"])) for n in models}
by_stability = sorted(ML_MODELS, key=lambda n: cv_std[n])

n_total = len(y)
acc_ci = {
    n: 1.96 * float(np.sqrt(overall[n]["acc"] * (1 - overall[n]["acc"]) / n_total)) for n in models
}


def mcnemar(a, b):
    ca, cb = y_pred_all[a] == y, y_pred_all[b] == y
    b_cnt, c_cnt = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    chi2 = (abs(b_cnt - c_cnt) - 1) ** 2 / (b_cnt + c_cnt) if b_cnt + c_cnt else 0.0
    return b_cnt, c_cnt, chi2, float(stats.chi2.sf(chi2, 1))


b_count, c_count, mcnemar_chi2, mcnemar_p = mcnemar(best, second)
bb_count, bc_count, base_chi2, base_p = mcnemar(best, BASELINE)
# Fold accuracies share most of their training data: use the corrected resampled t-test
# (Nadeau and Bengio, 2003), never a plain paired t-test on fold scores.
fold_test = corrected_resampled_ttest(
    cv_results[best]["acc"], cv_results[second]["acc"], n_folds=skf.get_n_splits(), n_repeats=1
)
paired_t_p = float(fold_test["p_value"])
significant = mcnemar_p < 0.05
ci_items = [f"{ABBR[n]} {overall[n]['acc']:.1%} ± {acc_ci[n]:.1%}" for n in ranking + [BASELINE]]


def p_text(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3g}"


significance_paragraph = (
    "Ninety-five per cent confidence intervals for the pooled out-of-fold accuracy, computed with the "
    f"normal approximation to the binomial distribution (n = {n_total:,}), are {fmt_list(ci_items)}. "
    "Because every record is predicted exactly once by a model that did not see it during training, "
    "the pooled predictions of two classifiers can be compared record by record with McNemar's test, "
    "which keeps a low type I error when each learning algorithm can only be run a small number of "
    "times [@dietterich1998]. "
    f"For {best_ab} against {ABBR[second]}, {b_count} records are classified correctly only by "
    f"{best_ab} and {c_count} only by {ABBR[second]}, giving chi-squared = {mcnemar_chi2:.2f} "
    f"({p_text(mcnemar_p)}); "
    + (
        f"the advantage of {best_ab} is therefore statistically significant at the 5% level, although "
        f"its size ({gap_pp:.1f} percentage points) is modest in engineering terms. "
        if significant
        else "the difference between the two best models is therefore not statistically significant at "
        "the 5% level, and both should be regarded as performing equivalently on this dataset. "
    )
    + "On the five fold accuracies, the corrected resampled t-test, which inflates the variance to "
    "account for the training data shared between folds [@nadeau2003], gives "
    f"t({fold_test['df']}) = {fold_test['statistic']:.2f} ({p_text(paired_t_p)}); with only five "
    "folds it has little power and is reported as a check on the McNemar result. "
    f"Against the one-feature baseline, {best_ab} is correct on {bb_count} records that the baseline "
    f"misclassifies and wrong on {bc_count} records that the baseline classifies correctly "
    f"(chi-squared = {base_chi2:.1f}, {p_text(base_p)}). "
)

per_class_acc, adjacent_share, gross_rate = {}, {}, {}
for name in models:
    cm = confusion_matrix(y, y_pred_all[name], labels=range(4))
    per_class_acc[name] = cm.diagonal() / cm.sum(axis=1)
    errors = cm.sum() - np.trace(cm)
    adjacent = sum(cm[i, j] for i in range(4) for j in range(4) if abs(i - j) == 1)
    adjacent_share[name] = adjacent / errors if errors else 1.0
    gross_rate[name] = (
        sum(cm[i, j] for i in range(4) for j in range(4) if abs(i - j) >= 2) / cm.sum()
    )
mean_class_acc = np.mean([per_class_acc[n] for n in ML_MODELS], axis=0)
class_order = [int(i) for i in np.argsort(-mean_class_acc)]
easiest, hardest = class_order[0], class_order[-1]
intermediate_harder_all = all(
    np.mean(per_class_acc[n][[1, 2]]) < np.mean(per_class_acc[n][[0, 3]]) for n in ML_MODELS
)
adjacent_min = min(adjacent_share[n] for n in ML_MODELS)
adjacent_txt = f"{np.floor(adjacent_min * 1000) / 10:.1f}%"  # rounded down: 'at least'
ml_spread_pp = (overall[best]["acc"] - overall[third]["acc"]) * 100
gross_max = max(gross_rate[n] for n in ML_MODELS)

fi_order = [int(i) for i in np.argsort(-imp)]
perm_order = [int(i) for i in np.argsort(-perm)]
top5_imp = [feature_names[i] for i in fi_order[:5]]
top5_perm = [feature_names[i] for i in perm_order[:5]]
group_share = {
    g: float(sum(imp[feature_names.index(f)] for f in fs)) / float(imp.sum())
    for g, fs in FEATURE_GROUPS.items()
}
top_group = max(group_share, key=group_share.get)
perm_top = feature_names[perm_order[0]]
perm_top_drop = float(perm[perm_order[0]])
perm_second_drop = float(perm[perm_order[1]])
duration_rank_perm = perm_order.index(feature_names.index("D5-95")) + 1
alpha_rank_perm = perm_order.index(feature_names.index("alpha")) + 1

print("\n  Data-driven findings:")
print(f"    ranking: {[ABBR[n] for n in ranking]}, baseline acc {overall[BASELINE]['acc']:.3f}")
print(f"    McNemar best vs second p={mcnemar_p:.3g}; class order {class_order}")
print(f"    top-5 impurity {top5_imp}; top-5 permutation {top5_perm}")
print(f"    ln IDR correlation order: {[(k_, round(corr[k_], 3)) for k_ in corr_order]}")

# ── Figures ──────────────────────────────────────────────────────────────────
print("\n  Generating figures...")
figure_paths = []

# Fig 1: example ground motions and their response spectra
pick = [int(np.argmin(np.abs(pga - q))) for q in np.percentile(pga, [10, 50, 90])]
periods = np.logspace(np.log10(0.05), np.log10(4.0), 60)
spec = response_spectra(acc[pick], np.tile(periods, (len(pick), 1)))
fig, axes = plt.subplots(1, 2, figsize=get_figsize("double"))
for c_i, i in enumerate(pick):
    axes[0].plot(
        t_axis,
        acc[i] / G + 1.2 * c_i * np.percentile(pga, 90),
        lw=0.5,
        color=colors[c_i],
        label=f"PGA = {pga[i]:.2f} g",
    )
    axes[1].loglog(periods, spec[c_i], color=colors[c_i], label=f"PGA = {pga[i]:.2f} g")
axes[0].set_xlabel("Time (s)")
axes[0].set_ylabel("Acceleration (g), offset")
axes[0].set_title("(a) Synthetic accelerograms")
axes[0].legend(fontsize=7, loc="upper right")
axes[1].set_xlabel("Period (s)")
axes[1].set_ylabel("Sa (g), 5% damping")
axes[1].set_title("(b) Response spectra")
p = save_figure(fig, "fig_1_ground_motions", output_dir=FIG_DIR)
figure_paths.append(p)

# Fig 2: peak IDR vs elastic spectral drift, coloured by damage state
fig, ax = plt.subplots(figsize=get_figsize("single"))
for d in range(4):
    m = y == d
    ax.scatter(sd_h[m] * 100, idr[m] * 100, s=3, alpha=0.5, color=colors[d], label=damage_names[d])
for thr in DS_THRESHOLDS:
    ax.axhline(thr * 100, color="black", lw=0.7, ls="--")
lims = [min(sd_h.min(), idr.min()) * 100, max(sd_h.max(), idr.max()) * 100]
ax.plot(lims, lims, color="grey", lw=0.8, label="1:1")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Elastic spectral drift Sd(T1)/H (%)")
ax.set_ylabel("Peak inter-story drift ratio (%)")
ax.legend(fontsize=7, markerscale=3)
p = save_figure(fig, "fig_2_idr_vs_spectral_drift", output_dir=FIG_DIR)
figure_paths.append(p)

# Fig 3: damage-state distribution by building height group
height_groups = [(3, 5), (6, 8), (9, 12)]
fig, ax = plt.subplots(figsize=get_figsize("single"))
bottom = np.zeros(4)
for g_i, (lo, hi) in enumerate(height_groups):
    cnt = np.bincount(y[(n_st >= lo) & (n_st <= hi)], minlength=4)
    ax.bar(damage_names, cnt, bottom=bottom, color=colors[g_i], label=f"{lo}-{hi} stories")
    bottom += cnt
for i, c_ in enumerate(counts):
    ax.text(i, c_ + 15, str(c_), ha="center", fontsize=8)
ax.set_ylabel("Number of records")
ax.legend(fontsize=7)
p = save_figure(fig, "fig_3_damage_distribution", output_dir=FIG_DIR)
figure_paths.append(p)

# Fig 4: CV box plots
fig, axes = plt.subplots(1, 2, figsize=get_figsize("double"))
for ax_i, (metric, lab) in enumerate([("acc", "Accuracy"), ("f1m", "Macro F1 score")]):
    data = [cv_results[n][metric] for n in models]
    bp = axes[ax_i].boxplot(data, patch_artist=True, widths=0.6)
    for patch, c_ in zip(bp["boxes"], colors[:4], strict=True):
        patch.set_facecolor(c_)
        patch.set_alpha(0.7)
    for med in bp["medians"]:
        med.set_color("black")
    axes[ax_i].set_xticks(range(1, len(models) + 1))
    axes[ax_i].set_xticklabels([ABBR[n] for n in models], fontsize=8)
    axes[ax_i].set_ylabel(lab)
    axes[ax_i].set_title(f"5-fold CV: {lab}")
p = save_figure(fig, "fig_4_cv_boxplot", output_dir=FIG_DIR)
figure_paths.append(p)

# Fig 5: confusion matrices of the three ML models
fig, axes = plt.subplots(1, 3, figsize=get_figsize("double"))
for ax, name in zip(axes, ML_MODELS, strict=True):
    cm = confusion_matrix(y, y_pred_all[name], labels=range(4))
    ax.imshow(cm, cmap="Blues", interpolation="nearest")
    ax.set_title(ABBR[name], fontsize=10)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Simulated")
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(damage_names, fontsize=7, rotation=45)
    ax.set_yticklabels(damage_names, fontsize=7)
    for i in range(4):
        for j in range(4):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=7,
                color="white" if cm[i, j] > cm.max() / 2 else "black",
            )
p = save_figure(fig, "fig_5_confusion_matrices", output_dir=FIG_DIR)
figure_paths.append(p)

# Fig 6: per-class recall
fig, ax = plt.subplots(figsize=get_figsize("single"))
width = 0.2
for i, name in enumerate(models):
    ax.bar(np.arange(4) + i * width, per_class_acc[name], width, label=ABBR[name], color=colors[i])
ax.set_xticks(np.arange(4) + 1.5 * width)
ax.set_xticklabels(damage_names)
ax.set_ylabel("Recall (per-class accuracy)")
ax.set_ylim(0, 1.1)
ax.legend(fontsize=7, ncol=2)
p = save_figure(fig, "fig_6_per_class_recall", output_dir=FIG_DIR)
figure_paths.append(p)

# Fig 7: feature importance (impurity and permutation)
fig, axes = plt.subplots(1, 2, figsize=get_figsize("double"))
for ax, vals, ttl in [
    (axes[0], imp, "(a) RF impurity-based importance"),
    (axes[1], perm, "(b) RF permutation importance (held-out folds)"),
]:
    order = np.argsort(vals)
    ax.barh(range(n_features), vals[order], color=colors[0])
    ax.set_yticks(range(n_features))
    ax.set_yticklabels([feature_names[i] for i in order], fontsize=7)
    ax.set_title(ttl, fontsize=9)
axes[0].set_xlabel("Mean decrease in impurity")
axes[1].set_xlabel("Mean decrease in accuracy")
p = save_figure(fig, "fig_7_feature_importance", output_dir=FIG_DIR)
figure_paths.append(p)
print(f"  Total figures: {len(figure_paths)}")

# ── Narrative blocks that depend on the results ──────────────────────────────
if not significant:
    model_discussion = (
        f"The accuracies of the three ML models differ by only {ml_spread_pp:.1f} percentage points, "
        "and the paired tests in Section 4.3 do not distinguish the two best models. Neither the "
        "frequent advantage of tree ensembles on tabular data [@shwartz2022] nor an advantage of the "
        "DNN is therefore visible here. A plausible explanation is that, once the elastic spectral "
        "drift and the strength ratio are supplied as inputs, the remaining mapping to the damage "
        "state is simple enough for any of the three learners to capture it from a few thousand "
        "examples. "
    )
elif best in TREE_MODELS:
    model_discussion = (
        f"The ranking, with {best_ab} ahead of the DNN, agrees with the broader observation that "
        "tree-based ensembles remain strong learners for tabular data of moderate size and that deep "
        "networks are not automatically superior on such problems [@shwartz2022]. Recursive "
        "partitioning represents the threshold-like dependence of the damage state on the inputs "
        "directly, whereas the DNN has to approximate it with smooth activations from a few thousand "
        "examples. The DNN was trained with a fixed architecture and early stopping only; a "
        "systematic hyperparameter search, larger datasets or ordinal loss functions could narrow "
        "the gap. "
    )
else:
    model_discussion = (
        f"The DNN outperforms the best tree ensemble ({ABBR[best_tree]}) by "
        f"{(overall[best]['acc'] - overall[best_tree]['acc']) * 100:.1f} percentage points. Tree-based "
        "ensembles are frequently competitive with or better than deep networks on tabular data "
        "[@shwartz2022], so this result should not be generalised without further testing. A "
        "plausible reason is that the simulated damage state depends smoothly and largely "
        f"monotonically on the logarithm of the {label(perm_top)} and of the other demand measures, "
        "which a network with continuous activations represents with fewer parameters than a set of "
        "axis-aligned splits. "
    )

if intermediate_harder_all:
    class_sentence = (
        "For every model the two intermediate states (Slight and Moderate) are recognised less "
        "reliably than the two extreme states. This is expected for an ordinal target obtained by "
        "cutting a continuous response quantity: records close to a threshold are, in effect, "
        "label-noise for any predictor that does not observe the drift itself, and the intermediate "
        "classes have a threshold on both sides. "
    )
else:
    class_sentence = (
        f"The ordering of the per-class recall is not the same for all models; on average the "
        f"{damage_names[easiest]} state is recognised best and the {damage_names[hardest]} state worst. "
        "Records close to a drift threshold are inherently ambiguous for a predictor that does not "
        "observe the drift itself. "
    )

ENGINEERED = {"Sa(T1)/Cy", "Sd(T1)/H"}
importance_sentence = (
    f"Permutation importance ranks {label(perm_top)} first: permuting it on the held-out folds "
    f"lowers the RF accuracy by {perm_top_drop:.3f} on average, against {perm_second_drop:.3f} for "
    f"{label(feature_names[perm_order[1]])}. "
    + (
        "The impurity-based measure agrees on the first place. "
        if feature_names[fi_order[0]] == perm_top
        else f"The impurity-based measure puts {label(feature_names[fi_order[0]])} first. "
    )
    + (
        "That an engineered feature combining demand and building properties ranks first is "
        "physically consistent with the simulation: the inelastic drift of a bilinear system is "
        "governed by its elastic displacement demand relative to the building height and by its "
        "demand-to-strength ratio, not by any single ground-motion amplitude. "
        if perm_top in ENGINEERED
        else "The engineered features rank "
        f"{perm_order.index(feature_names.index('Sd(T1)/H')) + 1} (Sd(T1)/H) and "
        f"{perm_order.index(feature_names.index('Sa(T1)/Cy')) + 1} (Sa(T1)/Cy) of {n_features}, "
        "which suggests that the classifier recovers much of the same information from the "
        "separate demand and building inputs. "
    )
)

highlights = [
    f"Damage states labelled by nonlinear time-history analysis of {len(y):,} synthetic cases",
    "Inputs: ground-motion intensity measures and building data, never the response",
    f"{best_ab} reaches {overall[best]['acc']:.1%} accuracy vs {overall[BASELINE]['acc']:.1%} for a one-feature baseline",
    f"At least {adjacent_txt} of misclassifications fall in an adjacent damage state",
    f"{perm_top} is the most informative input by permutation importance",
]
assert all(len(h) <= 85 for h in highlights), [len(h) for h in highlights]

# ── References (verified on Crossref with `paperfactory verify-refs`) ────────
REFS = {
    "mangalathu2020": "Mangalathu S, Sun H, Nweke CC, Yi Z, Burton HV. Classifying earthquake damage to buildings using machine learning. Earthq Spectra 2020;36:183–208. https://doi.org/10.1177/8755293019878137.",
    "xie2020": "Xie Y, Sichani ME, Padgett JE, DesRoches R. The promise of implementing machine learning in earthquake engineering: A state-of-the-art review. Earthq Spectra 2020;36:1769–801. https://doi.org/10.1177/8755293020919419.",
    "sun2021": "Sun H, Burton HV, Huang H. Machine learning applications for building structural design and performance assessment: State-of-the-art review. J Build Eng 2021;33:101816. https://doi.org/10.1016/j.jobe.2020.101816.",
    "zhang2018": "Zhang Y, Burton HV, Sun H, Shokrabadi M. A machine learning framework for assessing post-earthquake structural safety. Struct Saf 2018;72:1–16. https://doi.org/10.1016/j.strusafe.2017.12.001.",
    "morfidis2018": "Morfidis K, Kostinakis K. Approaches to the rapid seismic damage prediction of r/c buildings using artificial neural networks. Eng Struct 2018;165:120–41. https://doi.org/10.1016/j.engstruct.2018.03.028.",
    "xu2022": "Xu Y, Lu X, Tian Y, Huang Y. Real-time seismic damage prediction and comparison of various ground motion intensity measures based on machine learning. J Earthq Eng 2022;26:4259–79. https://doi.org/10.1080/13632469.2020.1826371.",
    "lu2021": "Lu X, Xu Y, Tian Y, Cetiner B, Taciroglu E. A deep learning approach to rapid regional post-event seismic damage assessment using time-frequency distributions of ground motions. Earthq Eng Struct Dyn 2021;50:1612–27. https://doi.org/10.1002/eqe.3415.",
    "xu2021": "Xu Y, Lu X, Cetiner B, Taciroglu E. Real-time regional seismic damage assessment framework based on long short-term memory neural network. Comput-Aided Civ Infrastruct Eng 2021;36:504–21. https://doi.org/10.1111/mice.12628.",
    "hwang2021": "Hwang S-H, Mangalathu S, Shin J, Jeon J-S. Machine learning-based approaches for seismic demand and collapse of ductile reinforced concrete building frames. J Build Eng 2021;34:101905. https://doi.org/10.1016/j.jobe.2020.101905.",
    "kazemi2023a": "Kazemi F, Asgarkhani N, Jankowski R. Machine learning-based seismic response and performance assessment of reinforced concrete buildings. Arch Civ Mech Eng 2023;23:94. https://doi.org/10.1007/s43452-023-00631-9.",
    "kazemi2023b": "Kazemi F, Asgarkhani N, Jankowski R. Machine learning-based seismic fragility and seismic vulnerability assessment of reinforced concrete structures. Soil Dyn Earthq Eng 2023;166:107761. https://doi.org/10.1016/j.soildyn.2023.107761.",
    "latif2024": "Latif I, Surana M, Banerjee A. Effects of material properties uncertainty on seismic fragility of reinforced-concrete frames using machine learning approach. J Build Eng 2024;86:108871. https://doi.org/10.1016/j.jobe.2024.108871.",
    "demertzis2023": "Demertzis K, Kostinakis K, Morfidis K, Iliadis L. An interpretable machine learning method for the prediction of R/C buildings' seismic response. J Build Eng 2023;63:105493. https://doi.org/10.1016/j.jobe.2022.105493.",
    "lazaridis2022": "Lazaridis PC, Kavvadias IE, Demertzis K, Iliadis L, Vasiliadis LK. Structural damage prediction of a reinforced concrete frame under single and multiple seismic events using machine learning algorithms. Appl Sci 2022;12:3845. https://doi.org/10.3390/app12083845.",
    "bhatta2023": "Bhatta S, Dang J. Seismic damage prediction of RC buildings using machine learning. Earthq Eng Struct Dyn 2023;52:3504–27. https://doi.org/10.1002/eqe.3907.",
    "bhatta2024": "Bhatta S, Dang J. Machine learning-based classification for rapid seismic damage assessment of buildings at a regional scale. J Earthq Eng 2024;28:1861–91. https://doi.org/10.1080/13632469.2023.2252521.",
    "zhang2024": "Zhang H, Yu D, Li G, Dong Z. A real-time seismic damage prediction framework based on machine learning for earthquake early warning. Earthq Eng Struct Dyn 2024;53:593–621. https://doi.org/10.1002/eqe.4029.",
    "alcantara2023": "Alcantara EAM, Saito T. Machine learning-based rapid post-earthquake damage detection of RC resisting-moment frame buildings. Sensors 2023;23:4694. https://doi.org/10.3390/s23104694.",
    "luk2025": "Luk SH. Machine learning-based methods for the seismic damage classification of RC buildings. Buildings 2025;15:2395. https://doi.org/10.3390/buildings15142395.",
    "song2025": "Song X, Cheng X, Li Y, Guo R, Liang Z, Wang S, et al. Comparative study on filter and wrapper methods for selecting ground motion intensity measures in machine learning-based seismic damage assessment of urban reinforced concrete frame structures. J Build Eng 2025;106:112515. https://doi.org/10.1016/j.jobe.2025.112515.",
    "kaya2025": "Kaya YE, Binici B. Data-driven estimation of maximum interstory drift ratio of reinforced concrete frame buildings with deep learning models. J Build Eng 2025;112:113670. https://doi.org/10.1016/j.jobe.2025.113670.",
    "vamvatsikos2002": "Vamvatsikos D, Cornell CA. Incremental dynamic analysis. Earthq Eng Struct Dyn 2002;31:491–514. https://doi.org/10.1002/eqe.141.",
    "rezaeian2008": "Rezaeian S, Der Kiureghian A. A stochastic ground motion model with separable temporal and spectral nonstationarities. Earthq Eng Struct Dyn 2008;37:1565–84. https://doi.org/10.1002/eqe.831.",
    "rezaeian2010": "Rezaeian S, Der Kiureghian A. Simulation of synthetic ground motions for specified earthquake and site characteristics. Earthq Eng Struct Dyn 2010;39:1155–80. https://doi.org/10.1002/eqe.997.",
    "newmark1959": "Newmark NM. A method of computation for structural dynamics. J Eng Mech Div 1959;85:67–94. https://doi.org/10.1061/jmcea3.0000098.",
    "luco2007": "Luco N, Cornell CA. Structure-specific scalar intensity measures for near-source and ordinary earthquake ground motions. Earthq Spectra 2007;23:357–92. https://doi.org/10.1193/1.2723158.",
    "travasarou2003": "Travasarou T, Bray JD, Abrahamson NA. Empirical attenuation relationship for Arias intensity. Earthq Eng Struct Dyn 2003;32:1133–55. https://doi.org/10.1002/eqe.270.",
    "kramer2006": "Kramer SL, Mitchell RA. Ground motion intensity measures for liquefaction hazard evaluation. Earthq Spectra 2006;22:413–38. https://doi.org/10.1193/1.2194970.",
    "breiman2001": "Breiman L. Random forests. Mach Learn 2001;45:5–32. https://doi.org/10.1023/a:1010933404324.",
    "friedman2001": "Friedman JH. Greedy function approximation: A gradient boosting machine. Ann Stat 2001;29:1189–232. https://doi.org/10.1214/aos/1013203451.",
    "shwartz2022": "Shwartz-Ziv R, Armon A. Tabular data: Deep learning is not all you need. Inf Fusion 2022;81:84–90. https://doi.org/10.1016/j.inffus.2021.11.011.",
    "nadeau2003": "Nadeau C, Bengio Y. Inference for the generalization error. Mach Learn 2003;52:239–81. https://doi.org/10.1023/A:1024068626366.",
    "dietterich1998": "Dietterich TG. Approximate statistical tests for comparing supervised classification learning algorithms. Neural Comput 1998;10:1895–923. https://doi.org/10.1162/089976698300017197.",
}

print("\n[Step 5] Assembling paper...")
pct = np.percentile(idr * 100, [5, 50, 95])
share = counts / counts.sum()
gm_table_rows = [
    ["Kanai-Tajimi predominant frequency f_g", f"U({FG_RANGE[0]}, {FG_RANGE[1]}) Hz"],
    ["Kanai-Tajimi damping ratio zeta_g", f"U({ZG_RANGE[0]}, {ZG_RANGE[1]})"],
    ["High-pass corner frequency f_c (damping 0.7)", f"U({FC_RANGE[0]}, {FC_RANGE[1]}) Hz"],
    ["Envelope build-up time (quadratic)", f"U({RISE_RANGE[0]}, {RISE_RANGE[1]}) s"],
    ["Strong-motion plateau", f"U({STRONG_RANGE[0]}, {STRONG_RANGE[1]}) s"],
    ["Exponential decay rate", f"U({DECAY_RANGE[0]}, {DECAY_RANGE[1]}) 1/s"],
    [
        "Target PGA",
        f"lognormal, median {PGA_MEDIAN} g, log-std {PGA_LOG_STD}, truncated to "
        f"[{PGA_BOUNDS[0]}, {PGA_BOUNDS[1]}] g",
    ],
    ["Time step / duration", f"{DT} s / {DURATION:.0f} s"],
]

paper_content = {
    "title": (
        "Machine learning classification of seismic damage states of RC frame buildings from "
        "ground-motion intensity measures: a reproducible simulation-based benchmark"
    ),
    "authors": "PaperFactory Demo",
    "abstract": (
        "Rapid estimates of earthquake damage to buildings are needed before detailed inspection is "
        "possible. This study builds a fully reproducible benchmark for predicting the damage state "
        "of reinforced concrete (RC) frame buildings from information that is available immediately "
        "after an event, namely ground-motion intensity measures and basic building attributes. "
        f"A dataset of {N_REC:,} synthetic cases was generated by pairing nonlinear shear-building "
        f"models ({STORIES[0]}-{STORIES[1]} stories, bilinear hysteretic story springs, sampled "
        "period, strength and post-yield stiffness) with stochastic ground motions obtained from "
        "modulated, filtered white noise. The peak inter-story drift ratio was computed by explicit "
        "Newmark time integration and mapped to four damage states (None, Slight, Moderate, Severe) "
        "with assumed drift thresholds of 0.5%, 1% and 2%. The drift itself is never used as an "
        "input. Random forest (RF), gradient boosting (GB) and a deep neural network (DNN) were "
        "compared with a logistic baseline that uses only the elastic spectral drift Sd(T1)/H, "
        f"using stratified 5-fold cross-validation. {best_ab} achieved the highest out-of-fold "
        f"accuracy ({overall[best]['acc']:.1%}, macro F1 {overall[best]['f1m']:.3f}), followed by "
        f"{ABBR[second]} ({overall[second]['acc']:.1%}) and {ABBR[third]} "
        f"({overall[third]['acc']:.1%}), against {overall[BASELINE]['acc']:.1%} for the baseline. "
        f"At least {adjacent_txt} of the errors of every model fall in an adjacent damage state. "
        + f"Permutation importance identified {label(perm_top)} as the most informative input. "
        + "Because data and labels are synthetic, the accuracies characterise the learning problem "
        "defined here and are not field-validated predictions."
    ),
    "keywords": (
        "seismic damage assessment; machine learning; RC frame; intensity measure; "
        "inter-story drift; stochastic ground motion; random forest"
    ),
    "highlights": highlights,
    "sections": [
        {
            "heading": "INTRODUCTION",
            "content": (
                "Decisions taken in the first hours and days after a damaging earthquake, such as "
                "where to send search-and-rescue teams, which buildings to evacuate and which "
                "inspections to prioritise, depend on an estimate of how badly each building has been "
                "damaged. Detailed engineering inspection provides that estimate but is slow: "
                "visually identifying and classifying the damage of individual buildings requires "
                "significant time and personnel, and the process can last for months after the "
                "event [@mangalathu2020]. Methods that convert information available immediately "
                "after the shaking, such as recorded or estimated ground-motion intensities and an "
                "inventory of building attributes, into a provisional damage state are therefore of "
                "considerable practical interest, provided that their accuracy and their limitations "
                "are reported transparently."
                "\n\n"
                "Machine learning (ML) has become a common tool for this purpose. A state-of-the-art "
                "review of ML in earthquake engineering organised the literature by ML method, topic "
                "area, data resource and scale of analysis, and identified applications in seismic "
                "hazard analysis, system identification and damage detection, seismic fragility "
                "assessment and structural control [@xie2020]. A second review focused on ML "
                "applications for building structural design and performance assessment [@sun2021]. "
                "Within this body of work, two broad families of damage-prediction studies can be "
                "distinguished according to the source of their damage labels: studies that learn from "
                "observed damage after real earthquakes, and studies that learn from the results of "
                "numerical simulations."
                "\n\n"
                "Observational studies use damage data collected in the field. Mangalathu et al. used "
                "data from the 2014 South Napa earthquake, with damage classified by the assigned "
                "ATC-20 safety tag (red, yellow and green), and used spectral acceleration at 0.3 s, "
                "fault distance and building characteristics such as age, floor area and plan "
                "irregularity as features; the random forest algorithm predicted the assigned tags "
                "correctly for 66% of the buildings in the test dataset [@mangalathu2020]. Zhang et "
                "al. proposed an ML framework for assessing post-earthquake structural safety "
                "[@zhang2018], and Morfidis and Kostinakis investigated approaches to the rapid "
                "seismic damage prediction of RC buildings using artificial neural networks "
                "[@morfidis2018]. Observational labels are the most relevant ones for practice, but "
                "they are scarce, noisy, specific to the building stock and the event, and rarely "
                "accompanied by the ground motion actually experienced by each building."
                "\n\n"
                "Simulation-based studies replace observations with the results of nonlinear "
                "time-history analyses (NLTHA). Xu et al. proposed a real-time damage prediction "
                "method that uses 48 intensity measures (IMs) to represent the ground-motion "
                "characteristics and shifts the workload of NLTHA to a model-training stage before "
                "the event; key IMs were identified by iterative optimisation [@xu2022]. Lu et al. "
                "trained convolutional neural networks on time-frequency distribution graphs of the "
                "ground motions for rapid regional damage assessment, using a scenario bank that "
                "combines a building inventory, anticipated ground motions and the corresponding "
                "damage levels [@lu2021], and Xu et al. developed a long short-term memory (LSTM) "
                "framework for real-time regional damage assessment, with a case study on the "
                "buildings of the Tsinghua University campus [@xu2021]. Further studies developed ML "
                "models for the seismic demand and collapse of ductile RC frames [@hwang2021]; "
                "Kazemi et al. prepared 92,400 training data points from incremental dynamic "
                "analyses of 165 RC moment-resisting frames with two to twelve stories to predict "
                "the maximum inter-story drift ratio and the median IDA curve [@kazemi2023a], an "
                "approach that builds on the incremental dynamic analysis framework "
                "[@vamvatsikos2002], and extended ML to seismic fragility and vulnerability "
                "assessment [@kazemi2023b]. ML has also been used to study the effect of "
                "material-property uncertainty on the seismic fragility of RC frames [@latif2024] "
                "and, with an emphasis on interpretability, to predict the seismic response of RC "
                "buildings [@demertzis2023]. Lazaridis et al. examined ten ML algorithms that predict "
                "the damage of an 8-storey RC frame under single and successive ground motions from "
                "16 IMs and the initial damage state [@lazaridis2022]."
                "\n\n"
                "Several recent studies combine both families or focus on the choice of inputs. "
                "Bhatta and Dang trained K-nearest neighbour, random forest, decision tree, support "
                "vector machine and artificial neural network models on simulation results that "
                "consider both structural properties and ground-motion characteristics and evaluated "
                "them on real earthquake damage data of RC buildings [@bhatta2023]; in a companion "
                "study on real damage data, classification into three damage tags performed better "
                "than classification into five damage categories [@bhatta2024]. Zhang et al. predicted "
                "the maximum inter-story drift ratio from P-wave parameters for earthquake early "
                "warning, using NLTHA of 32 typical building types under real records [@zhang2024]. "
                "Alcantara and Saito designed 600 RC moment-frame buildings, ran 60,000 time-history "
                "analyses with ten spectrum-matched records and ten scaling factors, and used 27 IMs "
                "computed from ground and roof sensor responses together with the number of stories "
                "and spans to predict the maximum inter-story drift ratio [@alcantara2023]. Luk "
                "developed damage classifiers trained on incremental dynamic analyses with damage "
                "levels defined by the maximum inter-story drift ratio and found that XGBoost "
                "generally outperformed the other algorithms considered [@luk2025]. The selection of "
                "IMs for such models has been studied by comparing filter and wrapper methods "
                "[@song2025], and deep learning models have been proposed for estimating the maximum "
                "inter-story drift ratio of RC frame buildings [@kaya2025]."
                "\n\n"
                "Three methodological issues recur when such studies are reproduced or compared. "
                "First, the NLTHA datasets are expensive to generate and usually not distributed with "
                "the papers, so the effect of modelling and validation choices cannot easily be "
                "examined by others. Second, when the damage state is defined by a response "
                "quantity, any input that contains that quantity, or is computed from the structural "
                "response, makes part of the prediction problem trivial; this is target leakage and "
                "produces optimistic accuracies that do not transfer to a setting in which only the "
                "ground motion and the building inventory are known. Third, differences of a few "
                "percentage points between classifiers are often within the sampling uncertainty of "
                "the test set, so a ranking needs to be accompanied by confidence intervals and "
                "paired significance tests before it supports a recommendation."
                "\n\n"
                "This paper addresses these issues with a deliberately simple and fully "
                "reproducible benchmark. Its contributions are: (1) a self-contained generator of "
                f"{N_REC:,} building and ground-motion cases (nonlinear shear-building models of "
                f"{STORIES[0]}- to {STORIES[1]}-story RC frames and stochastic ground motions) whose "
                "damage labels are computed by time integration, released as a single script with a "
                "fixed random seed; (2) a leakage-free feature set restricted to ground-motion IMs "
                "and building attributes; (3) a comparison of random forest, gradient boosting and a "
                "deep neural network with a one-feature baseline under stratified cross-validation, "
                "with confidence intervals, McNemar tests and permutation importance; and (4) a "
                "candid discussion of what the results of a synthetic benchmark can and cannot say "
                "about field performance. Section 2 summarises the background on demand "
                "parameters, inelastic response and classification; Section 3 describes the "
                "simulation, labelling, features, models and statistics; Section 4 presents and "
                "discusses the results, including a comparison with published studies; Section 5 "
                "summarises the conclusions."
            ),
        },
        {
            "heading": "BACKGROUND",
            "content": (
                "This section summarises the concepts on which the benchmark is built: the chain from "
                "ground-motion intensity to damage, the mechanics that make some combinations of "
                "intensity and building properties more informative than others, and the specific "
                "difficulties of damage prediction as a supervised classification problem."
            ),
            "subsections": [
                {
                    "heading": "Intensity measures, demand parameters and damage states",
                    "content": (
                        "Performance-based seismic assessment commonly decomposes the relation "
                        "between an earthquake and its consequences into a chain of conditional "
                        "relations: a ground-motion intensity measure (IM) characterises the "
                        "excitation, an engineering demand parameter (EDP) characterises the "
                        "response of the structure, and damage states discretise the EDP into "
                        "ranges associated with qualitatively different physical damage and repair "
                        "needs. For moment-resisting frames, the peak inter-story drift ratio is the "
                        "most widely used EDP because it is directly related to the deformation "
                        "imposed on columns, beams, joints and drift-sensitive non-structural "
                        "components. The relation between IM and EDP for a given structure can be "
                        "characterised by incremental dynamic analysis, in which a structural model "
                        "is subjected to one or more ground-motion records, each scaled to multiple "
                        "intensity levels, producing curves of response versus intensity "
                        "[@vamvatsikos2002]."
                        "\n\n"
                        "Fragility functions condense this chain into the probability that a damage "
                        "state is reached or exceeded as a function of a single IM, and ML methods "
                        "have been used both to derive such functions and to replace them "
                        "[@kazemi2023b; @latif2024]. A classifier that predicts the damage state "
                        "from several IMs and building attributes can be viewed as a generalisation "
                        "of a set of fragility functions: it conditions on more information, but it "
                        "must learn the conditional relation from data rather than from a "
                        "parametric (typically lognormal) assumption. Whether the additional inputs "
                        "pay off depends on how much of the record-to-record and building-to-building "
                        "variability of the EDP they explain, which is exactly what the comparison "
                        "with a single-predictor baseline in this study measures."
                    ),
                },
                {
                    "heading": "Inelastic displacement demand",
                    "content": (
                        "For a linear single-degree-of-freedom (SDOF) oscillator with period T and "
                        "viscous damping, the peak relative displacement is the spectral "
                        "displacement Sd(T) = Sa(T) (T/2 pi)^2, where Sa(T) is the pseudo-spectral "
                        "acceleration. Dividing by the height of the building gives a "
                        "dimensionless elastic drift demand. Two features of this expression matter "
                        "for a population of buildings. First, at a fixed spectral acceleration the "
                        "displacement grows with the square of the period, whereas the height of a "
                        "frame grows roughly linearly with the number of stories and hence with the "
                        "period; Sa(T1) alone is therefore not a consistent drift proxy across "
                        "buildings of different heights. Second, when the structure yields, its peak "
                        "displacement depends on the ratio between the elastic strength demand and "
                        "the yield strength, often expressed as a strength-reduction factor, and on "
                        "the hysteretic behaviour; the relation between IDA results and the yield "
                        "reduction factor is one of the topics treated in the IDA framework "
                        "[@vamvatsikos2002]. For long-period systems the inelastic displacement is, "
                        "on average, of the same order as the elastic one, whereas short-period "
                        "systems with a low strength develop inelastic displacements that can be "
                        "several times larger than the elastic estimate."
                        "\n\n"
                        "In a multi-degree-of-freedom frame, the drift is not uniform over the "
                        "height: higher modes, the distribution of story strength and the "
                        "concentration of inelastic deformation in the weakest stories make the "
                        "peak inter-story drift differ from the roof drift ratio. A predictor of the "
                        "peak drift therefore needs information on the elastic demand at the "
                        "fundamental period, on the strength relative to that demand, on the "
                        "frequency content away from the fundamental period, and on the building "
                        "geometry. These considerations motivate the two engineered features used "
                        "in this study, the elastic spectral drift and the strength ratio, as well "
                        "as the inclusion of spectral accelerations at fixed periods and of the "
                        "building attributes; they do not require any response analysis and can be "
                        "evaluated as soon as the IMs and the inventory data are known."
                    ),
                },
                {
                    "heading": "Damage prediction as supervised classification",
                    "content": (
                        "Predicting a damage state from inputs is a supervised classification "
                        "problem with three characteristics that influence the choice of methods "
                        "and metrics. The target is ordinal: confusing None with Slight is a smaller "
                        "error than confusing None with Severe, so the overall accuracy should be "
                        "complemented by measures that account for the distance between classes, "
                        "such as the share of predictions that are off by at most one state. The "
                        "classes are usually imbalanced, because severe damage is rarer than slight "
                        "or no damage; macro-averaged scores, which weight every class equally, "
                        "reveal whether a model neglects the rare but most consequential classes. "
                        "And because the label is a deterministic function of a response quantity "
                        "in simulation-based studies, any input that carries information about "
                        "that response beyond what is known before the analysis leaks the target."
                        "\n\n"
                        "Model comparisons also require care. Cross-validation provides a nearly "
                        "unbiased estimate of the generalisation error for data of the same "
                        "distribution, but the estimates of different models on the same folds are "
                        "correlated, and simple tests that ignore this, such as a test for the "
                        "difference of two proportions, can have a high probability of type I "
                        "error; McNemar's test on paired predictions keeps a low type I error "
                        "[@dietterich1998]. Finally, deep networks are not automatically the best "
                        "choice for tabular inputs of moderate size, for which tree ensembles "
                        "remain strong baselines [@shwartz2022]. The benchmark therefore includes "
                        "two tree ensembles, a neural network and a simple parametric baseline, and "
                        "reports paired tests together with the point estimates."
                    ),
                },
            ],
        },
        {
            "heading": "METHODOLOGY",
            "content": (
                "The workflow has five stages, all implemented in a single Python script that uses "
                "NumPy, SciPy and scikit-learn and runs in a few minutes on a laptop: (i) simulation "
                "of stochastic ground motions; (ii) sampling of nonlinear shear-building models; "
                "(iii) time integration of each building under its ground motion and assignment of a "
                "damage state from the peak inter-story drift ratio; (iv) computation of IMs and "
                "building attributes as model inputs; and (v) training and evaluation of the "
                "classifiers with cross-validation. Each case consists of one building and one "
                "ground motion drawn independently, so the dataset contains no repeated buildings or "
                "records and no grouping structure that would require grouped cross-validation. All "
                "random numbers are drawn from a single generator seeded with 42."
            ),
            "subsections": [
                {
                    "heading": "Stochastic ground motions",
                    "content": (
                        "Ground-motion accelerations are generated as modulated, filtered white "
                        "noise, the class of stochastic models in which a white-noise process is "
                        "passed through a linear filter and multiplied by a time-modulating function "
                        "[@rezaeian2008]. In fully nonstationary versions of such models the filter "
                        "properties also vary in time and a second filter ensures zero residual "
                        "velocity and displacement [@rezaeian2008], and the model parameters can be "
                        "linked to earthquake and site characteristics through predictive equations "
                        "fitted to recorded motions [@rezaeian2010]. The present benchmark uses a "
                        "simpler, time-invariant filter. A Gaussian white-noise sequence of "
                        f"{NT:,} samples (time step {DT} s, duration {DURATION:.0f} s) is filtered "
                        "in the frequency domain by the product of a Kanai-Tajimi transfer function, "
                        "with predominant frequency f_g and damping ratio zeta_g, and a second-order "
                        f"high-pass filter with corner frequency f_c and damping ratio {ZC} "
                        "(Clough-Penzien form), which suppresses the low-frequency content that "
                        "would otherwise produce unrealistic ground velocities and displacements. "
                        "The filtered stationary signal is multiplied by a deterministic envelope "
                        "with a quadratic build-up, a constant strong-motion plateau and an "
                        "exponential decay, and finally scaled to a target peak ground acceleration "
                        "(PGA). The sampled parameters are listed in Table 1. Fig. 1 shows three "
                        "accelerograms, at the 10th, 50th and 90th percentiles of the PGA "
                        "distribution, and their 5%-damped response spectra."
                        "\n\n"
                        "The parameter ranges were chosen to produce a broad and plausible variety "
                        "of frequency content, duration and amplitude, not to represent a particular "
                        "seismic source, distance or site. In particular, the parameters are sampled "
                        "independently, whereas in real ground motions frequency content, duration "
                        "and amplitude are correlated through magnitude, distance and site "
                        "conditions [@rezaeian2010]. The marginal distribution of PGA was selected so "
                        "that all four damage states are well represented (the smallest class "
                        f"contains {share.min():.1%} of the cases, Section 3.3). The resulting dataset is therefore a designed benchmark "
                        "and not a hazard-consistent sample, which is one of the reasons why the "
                        "accuracies reported below cannot be transferred directly to a real region."
                    ),
                },
                {
                    "heading": "Nonlinear shear-building models",
                    "content": (
                        "Each RC frame building is idealised as a planar shear building with one "
                        "lumped mass per floor (unit floor mass, so that forces are expressed per "
                        f"unit floor mass) and a story height of {H_STORY} m. The number of stories "
                        f"N is drawn uniformly from {STORIES[0]} to {STORIES[1]}. The fundamental "
                        f"period is T1 = {T1_PER_STORY} N epsilon s, with epsilon lognormal with a "
                        f"median of one and a logarithmic standard deviation of {T1_LOG_STD}. The "
                        "story stiffness and the story yield shear decrease with height according "
                        "to the story shear S_i of a triangular lateral load (S_1 = 1 at the base): "
                        f"k_i is proportional to S_i^{STIFF_EXP} and V_y,i to S_i^{STRENGTH_EXP}. The "
                        "exponents below one represent, in a simple way, that member sizes and "
                        "reinforcement are not reduced as fast as the design shear in the upper "
                        "stories; with both quantities proportional to S_i, a trial run showed the "
                        "peak drift concentrating in the flexible and weak top stories, which is "
                        "untypical of RC frames. The stiffness is scaled so that the first "
                        "eigenperiod of the model equals the sampled T1. The base shear strength coefficient Cy, the yield base shear "
                        f"divided by the weight, is uniform in [{CY_RANGE[0]}, {CY_RANGE[1]}], and "
                        "the ratio alpha of post-yield to elastic stiffness is uniform in "
                        f"[{ALPHA_RANGE[0]}, {ALPHA_RANGE[1]}] (Table 2). Because period and "
                        "strength are sampled independently, some combinations imply an "
                        "implausible first-story yield drift ratio (a very stiff and weak or a very "
                        "flexible and strong frame); combinations whose yield drift ratio lies "
                        f"outside [{THETA_Y_BOUNDS[0]:.2%}, {THETA_Y_BOUNDS[1]:.1%}] are therefore "
                        f"rejected and redrawn ({n_building_draws - N_REC:,} of "
                        f"{n_building_draws:,} draws were rejected). The accepted buildings have "
                        f"fundamental periods from {T1.min():.2f} s to {T1.max():.2f} s (median "
                        f"{np.median(T1):.2f} s) and first-story yield drift ratios from "
                        f"{theta_y.min() * 100:.2f}% to {theta_y.max() * 100:.2f}% (median "
                        f"{np.median(theta_y) * 100:.2f}%)."
                        "\n\n"
                        "Every story spring is bilinear with kinematic hardening, implemented as an "
                        "elastic-perfectly-plastic spring with stiffness (1 - alpha) k_i and "
                        "strength (1 - alpha) V_y,i in parallel with a linear spring of stiffness "
                        "alpha k_i. Rayleigh damping with a ratio of 5% in the first and third "
                        "modes is assigned through the initial stiffness. The model deliberately "
                        "omits stiffness and strength degradation, pinching, P-delta effects, "
                        "infill walls, torsion and collapse; it represents the first-order "
                        "mechanics of inelastic drift demand, not the behaviour of a specific "
                        "building."
                        "\n\n"
                        "The equations of motion are integrated with the explicit member of the "
                        "Newmark family (beta = 0, gamma = 1/2), i.e. the central-difference method "
                        f"[@newmark1959], with the time step of the ground motion ({DT} s). Damping "
                        "forces are evaluated with the half-step velocity, which keeps the scheme "
                        "explicit and allows all buildings with the same number of stories to be "
                        "integrated simultaneously as arrays. The largest ratio of the time step to "
                        "the critical time step of the damped central-difference scheme over all "
                        f"{N_REC:,} models is {dt_ratio:.2f}, so the integration is stable for "
                        "every case. As a verification, four models (3, 6, 9 and 12 stories) were "
                        "integrated with unlimited strength and compared with an implicit Newmark "
                        "solution (average acceleration, beta = 1/4, gamma = 1/2) of the same elastic "
                        "system; the largest difference in peak story drift, relative to the peak "
                        f"drift of the building, is {ver_err_max:.2%}. The simulation of all "
                        f"{N_REC:,} cases, including the response spectra, took {sim_time:.0f} s."
                    ),
                },
                {
                    "heading": "Damage states",
                    "content": (
                        "The engineering demand parameter is the peak inter-story drift ratio (IDR), "
                        "the maximum over time and over all stories of the absolute story drift "
                        "divided by the story height. Damage states defined by the maximum "
                        "inter-story drift ratio are common in simulation-based damage "
                        "classification [@luk2025], and the same quantity is the prediction target "
                        "of several of the studies discussed above [@alcantara2023; @zhang2024]. "
                        "Four damage states are distinguished with thresholds on the peak IDR of "
                        f"{DS_THRESHOLDS[0]:.1%}, {DS_THRESHOLDS[1]:.1%} and {DS_THRESHOLDS[2]:.1%} "
                        "(Table 3). These round values were chosen for this benchmark; they are of "
                        "the order of drift limits used for RC frames but are not taken from, and "
                        "should not be attributed to, a particular code or damage scale. Any other "
                        "set of thresholds can be used by changing one line of the script."
                        "\n\n"
                        f"Across the dataset the peak IDR has a median of {pct[1]:.2f}%, and 90% of "
                        f"the values lie between {pct[0]:.2f}% and {pct[2]:.2f}%. The four damage "
                        f"states contain {counts[0]} (None), {counts[1]} (Slight), {counts[2]} "
                        f"(Moderate) and {counts[3]} (Severe) cases, i.e. {share[0]:.1%}, "
                        f"{share[1]:.1%}, {share[2]:.1%} and {share[3]:.1%} of the total. "
                        f"{yielded_share:.1%} of the buildings exceed their first-story yield "
                        "drift"
                        + (
                            ", so most labels are determined by inelastic response. "
                            if yielded_share > 0.5
                            else ". "
                        )
                        + "Fig. 2 plots the peak IDR "
                        "against the elastic spectral drift Sd(T1)/H defined in Section 3.4, "
                        "together with the damage-state thresholds and the 1:1 line, and Fig. 3 "
                        "shows the class distribution split by building height. The scatter in "
                        "Fig. 2 at a given elastic spectral drift reflects the variability of "
                        "building strength, post-yield stiffness, higher-mode response and "
                        "ground-motion characteristics, and it is this scatter that makes the "
                        "classification problem non-trivial."
                    ),
                },
                {
                    "heading": "Input features and target leakage",
                    "content": (
                        "The classifiers receive fourteen inputs (Table 4) that would be available "
                        "shortly after an earthquake from a ground-motion record or estimate at the "
                        "building site and from a building inventory. The ground-motion IMs are the "
                        "PGA, the peak ground velocity (PGV, from trapezoidal integration of the "
                        "acceleration), the 5%-damped pseudo-spectral accelerations Sa(0.2 s) and "
                        "Sa(1.0 s) at fixed periods, the spectral acceleration at the fundamental "
                        "period of the building, Sa(T1), the Arias intensity Ia, the cumulative "
                        "absolute velocity CAV and the significant duration D5-95, defined as the "
                        "time between 5% and 95% of the final Arias intensity. Spectral "
                        "accelerations are computed with the linear Newmark average-acceleration "
                        "method at the same time step. Sa(T1) is a structure-specific IM, and the "
                        "efficiency and sufficiency of such IMs for predicting drift demands have "
                        "been examined with nonlinear dynamic analyses [@luco2007]. The Arias "
                        "intensity is the integral of the squared acceleration history, which "
                        "correlates well with several commonly used demand measures of structural "
                        "performance [@travasarou2003]. CAV is used here in its basic form, the "
                        "integral of the absolute acceleration; a thresholded variant (CAV5) was "
                        "introduced for liquefaction hazard evaluation [@kramer2006]."
                        "\n\n"
                        "The building attributes are the number of stories N, the fundamental period "
                        "T1, the base shear strength coefficient Cy and the post-yield stiffness "
                        "ratio alpha. Two engineered features combine demand and building "
                        "properties and can be computed before any response analysis: the strength "
                        "ratio Sa(T1)/Cy, the elastic spectral demand relative to the yield "
                        "strength, and the elastic spectral drift Sd(T1)/H = Sa(T1) g (T1/2 pi)^2 / "
                        "(N h), the spectral displacement at T1 divided by the building height, "
                        "which is a crude estimate of the roof drift ratio of an equivalent elastic "
                        "single-degree-of-freedom system (no participation factor or mode-shape "
                        "correction is applied). Positive, skewed IMs and the two engineered "
                        "features are log-transformed. No "
                        "quantity computed from the structural response, such as the drift, floor "
                        "accelerations or the ductility demand, is used as an input, because the "
                        "damage state is a function of the drift and including it would turn the "
                        "classification into a look-up of the thresholds. This is the main "
                        "difference between the benchmark and a structural-health-monitoring "
                        "setting in which response measurements are available."
                    ),
                },
                {
                    "heading": "Classification models",
                    "content": (
                        "Three ML classifiers and one baseline are compared. The random forest (RF) "
                        "is an ensemble of randomised decision trees grown on bootstrap samples, "
                        "whose class votes are averaged [@breiman2001]; 300 trees with a minimum of "
                        "two samples per leaf are used. Gradient boosting (GB) fits a stagewise "
                        "additive expansion of regression trees by gradient descent in function "
                        "space, with a multiclass logistic likelihood for classification "
                        "[@friedman2001]; 200 trees of depth 3 and a learning rate of 0.1 are used. "
                        "The deep neural network (DNN) is a fully connected multilayer perceptron "
                        "with three hidden layers of 64, 32 and 16 ReLU units, L2 penalty 0.001 and "
                        "the Adam optimiser, trained with early stopping on 10% of the training "
                        "fold; its inputs are standardised with statistics computed on the training "
                        "fold only. The baseline is a multinomial logistic regression on the "
                        "logarithm of the elastic spectral drift alone (LR-Sd). It plays the role of "
                        "a set of fragility functions conditioned on a single, structure-specific "
                        "demand measure and indicates how much of the predictive information is "
                        "already contained in a quantity that an engineer would compute by hand. "
                        "The hyperparameters are typical default-range values and were not tuned, so "
                        "that no information from the test folds enters model selection; the "
                        "comparison therefore concerns reasonably configured models rather than "
                        "optimally tuned ones."
                    ),
                },
                {
                    "heading": "Validation and statistical analysis",
                    "content": (
                        "Performance is estimated with stratified 5-fold cross-validation (shuffled, "
                        "seed 42), which preserves the class proportions of Table 3 in every fold. "
                        "Each model is refitted from scratch in each fold, and the predictions for "
                        "the held-out fold are pooled so that every case receives exactly one "
                        "out-of-fold prediction from each model. The reported metrics are the "
                        "overall accuracy, the weighted and macro-averaged F1 scores (the macro "
                        "average gives every class the same weight regardless of its size) "
                        "and the within-one-state accuracy, the share of predictions that are "
                        "correct or off by one damage state, which reflects the ordinal nature of "
                        "the target. Confidence intervals of the accuracy use the normal "
                        "approximation to the binomial distribution. Pairs of models are compared "
                        "with McNemar's test on the pooled out-of-fold predictions, which has a low "
                        "type I error among approximate tests for comparing classifiers "
                        "[@dietterich1998]; the fold accuracies are compared with the corrected "
                        "resampled t-test, which accounts for the overlap of training sets between "
                        "folds [@nadeau2003]. Feature importance is assessed for RF with two measures: the "
                        "impurity-based importance of a forest fitted to all cases, and the "
                        "permutation importance, i.e. the mean decrease in accuracy when one feature "
                        "is randomly permuted in a held-out fold (five repetitions per fold, "
                        "averaged over the five folds)."
                    ),
                },
            ],
        },
        {
            "heading": "RESULTS AND DISCUSSION",
            "content": "",
            "subsections": [
                {
                    "heading": "Relation between intensity measures and drift demand",
                    "content": (
                        "Before training classifiers, the information content of the individual IMs "
                        "can be gauged by their correlation with the response. The Pearson "
                        "correlation between ln IDR and the logarithm of each candidate predictor is "
                        "highest for "
                        f"{fmt_list([f'{k_} (r = {corr[k_]:.3f})' for k_ in corr_order[:3]])}, and "
                        f"lowest for {corr_order[-1]} (r = {corr[corr_order[-1]]:.3f}). "
                        f"Sa(T1) alone reaches r = {corr['Sa(T1)']:.3f}, "
                        + ("well below" if corr["Sd(T1)/H"] - corr["Sa(T1)"] > 0.05 else "below")
                        + f" the elastic spectral drift (r = {corr['Sd(T1)/H']:.3f}). "
                        "The reason is the wide range of periods in the population: for a given "
                        "spectral acceleration, the elastic displacement grows with the square of "
                        "the period, while the height grows only linearly with the number of "
                        "stories, so the same Sa(T1) implies very different drifts for a low-rise "
                        "and a high-rise building. Structure-specific IMs were proposed precisely to "
                        "make the IM informative for a given structure [@luco2007]; across a "
                        "heterogeneous population, the period and the height have to be included "
                        "explicitly, which the elastic spectral drift does. "
                        "The story in which the peak drift occurs lies in the lower, middle and "
                        f"upper third of the height for {third_share[0]:.0%}, {third_share[1]:.0%} "
                        f"and {third_share[2]:.0%} of the buildings, respectively. Once a story "
                        "yields, its tangent stiffness drops and further deformation tends to "
                        "concentrate in it, so the location of the peak drift is governed by the "
                        "ratio of the dynamic story shear, including higher-mode contributions, to "
                        "the story strength; the strength profile assumed here makes the lower "
                        "stories critical in most cases. Fig. 2 nevertheless shows "
                        "substantial overlap of the damage states at a given elastic spectral "
                        "drift, so a classifier that combines several IMs and the building "
                        "attributes may be expected to improve on a single-predictor model."
                    ),
                },
                {
                    "heading": "Overall classification performance",
                    "content": (
                        "Table 5 lists the pooled out-of-fold metrics and Table 6 the mean and "
                        "standard deviation over the five folds; Fig. 4 shows the fold-to-fold "
                        f"distributions. {best} ({best_ab}) achieves the highest accuracy "
                        f"({overall[best]['acc']:.1%}) and macro F1 score "
                        f"({overall[best]['f1m']:.3f}), followed by {second} ({ABBR[second]}, "
                        f"{overall[second]['acc']:.1%}) and {third} ({ABBR[third]}, "
                        f"{overall[third]['acc']:.1%}). The logistic baseline that uses the elastic "
                        f"spectral drift alone reaches {overall[BASELINE]['acc']:.1%}, so the best ML model "
                        f"improves the accuracy by {gain_vs_base_pp:.1f} percentage points by "
                        "exploiting the building attributes and the other IMs. The within-one-state "
                        f"accuracy is {overall[best]['within1']:.1%} for {best_ab} and "
                        f"{overall[BASELINE]['within1']:.1%} for the baseline"
                        + (
                            ", i.e. almost all predictions are at most one damage state away "
                            "from the simulated label."
                            if overall[best]["within1"] > 0.95
                            else "."
                        )
                        + "\n\n"
                        f"The fold-to-fold standard deviation of the accuracy is "
                        f"{fmt_list([f'{cv_std[n]:.4f} ({ABBR[n]})' for n in by_stability])}; "
                        f"{ABBR[by_stability[0]]} is the most stable and {ABBR[by_stability[-1]]} "
                        "the least stable of the ML models. With about "
                        f"{n_total // 5} cases per fold, the largest of these standard deviations "
                        f"corresponds to about {max(cv_std[m] for m in ML_MODELS) * n_total / 5:.0f} "
                        "cases, so all models generalise consistently across the folds. "
                        + model_discussion
                    ),
                },
                {
                    "heading": "Statistical significance of the model comparison",
                    "content": significance_paragraph
                    + (
                        "The comparison with the baseline is the more informative one for "
                        "practice: a single elastic demand measure already separates the damage "
                        "states to a considerable degree, and the additional inputs mainly resolve "
                        "the cases in which buildings of different strength, post-yield stiffness "
                        "or period experience similar elastic demand. "
                    ),
                },
                {
                    "heading": "Confusion structure and per-class accuracy",
                    "content": (
                        "The confusion matrices in Fig. 5 show that misclassifications concentrate "
                        "next to the diagonal. For the ML models, "
                        f"{fmt_list([f'{adjacent_share[n]:.1%} ({ABBR[n]})' for n in ML_MODELS])} "
                        "of the errors fall in an adjacent damage state, and the rate of gross "
                        "errors, i.e. predictions two or more states away from the simulated label, "
                        f"is at most {gross_max:.1%} of all cases. Fig. 6 compares the recall of "
                        "each class. " + class_sentence + "Averaged over the three ML models, the "
                        f"recall is {mean_class_acc[0]:.1%} (None), {mean_class_acc[1]:.1%} "
                        f"(Slight), {mean_class_acc[2]:.1%} (Moderate) and {mean_class_acc[3]:.1%} "
                        "(Severe). For emergency management the most consequential error is to "
                        "label a Severe case as None or Slight; such errors occur in "
                        f"{int(confusion_matrix(y, y_pred_all[best], labels=range(4))[3, :2].sum())} "
                        f"of the {counts[3]} Severe cases for {best_ab}. Asymmetric costs could be "
                        "introduced through class weights or decision thresholds if a deployment "
                        "required a lower rate of such under-predictions."
                    ),
                },
                {
                    "heading": "Feature importance",
                    "content": (
                        "Fig. 7 shows the impurity-based and the permutation importance of the RF "
                        f"inputs. The five most important features are {fmt_list(top5_imp)} by "
                        f"the impurity measure and {fmt_list(top5_perm)} by the permutation "
                        "measure. " + importance_sentence + "Grouped by type, the impurity-based "
                        "importance is distributed as follows: "
                        f"{fmt_list([f'{g} {group_share[g]:.0%}' for g in sorted(group_share, key=lambda g_: -group_share[g_])])}; "
                        f"the {top_group} group therefore carries the largest share. The two "
                        "measures answer different questions. Impurity-based importance spreads "
                        "credit among correlated features, such as the different spectral "
                        "accelerations and PGA, whereas permutation importance measures the loss of "
                        "accuracy when one feature is destroyed while its correlated partners remain "
                        "available, and is therefore small for features whose information is "
                        f"duplicated. The significant duration is ranked {duration_rank_perm} and the "
                        f"post-yield stiffness ratio {alpha_rank_perm} of {n_features} by "
                        "permutation importance. A small importance of duration is plausible for a "
                        "bilinear model without cyclic degradation, whose peak response does not "
                        "accumulate damage over the number of cycles; in models with degradation, "
                        "duration-related IMs would be expected to matter more. These rankings "
                        "describe the simulation model and should not be read as general statements "
                        "about the relative importance of IMs for real buildings, a question that "
                        "has been addressed with dedicated IM-selection methods [@song2025; @xu2022]."
                    ),
                },
                {
                    "heading": "Comparison with existing studies",
                    "content": (
                        "A direct numerical comparison with published accuracies is not meaningful, "
                        "and none is claimed here. The studies discussed in the Introduction differ "
                        "from this benchmark in the source of the labels, the definition and number "
                        "of classes, the inputs and the validation protocol. The following figures, "
                        "all taken from the abstracts of the cited papers, illustrate the range. "
                        "Mangalathu et al. reported that a random forest predicted the ATC-20 tags "
                        "(three classes) of 66% of the buildings in the test dataset correctly, "
                        "using observed damage from the 2014 South Napa earthquake with Sa(0.3 s), "
                        "fault distance and building characteristics as inputs [@mangalathu2020]. "
                        "Zhang et al. reported an average accuracy above 96.4% for a risk-consistent "
                        "early-warning trigger classification derived from predicted maximum "
                        "inter-story drift ratios, with P-wave parameters as inputs [@zhang2024]. "
                        "Bhatta and Dang found, on real damage data, that a three-tag classification "
                        "performed better than a five-category one [@bhatta2024], and Luk found that "
                        "XGBoost generally outperformed the other algorithms for drift-based damage "
                        "levels derived from incremental dynamic analyses [@luk2025]."
                        "\n\n"
                        f"The out-of-fold accuracy of {overall[best]['acc']:.1%} obtained here for "
                        "four simulated damage states "
                        + (
                            "lies between these values, but the position is not evidence of "
                            "better or worse performance. "
                            if 0.66 < overall[best]["acc"] < 0.964
                            else "cannot be ranked against these values. "
                        )
                        + "Observational labels such as "
                        "the ATC-20 tags contain inspection variability, unknown site-specific "
                        "ground motions and building features that are not in the inventory, all of "
                        "which lower the attainable accuracy; the labels of this benchmark are "
                        "deterministic functions of the simulated response and the inputs describe "
                        "the excitation exactly. Conversely, the tasks differ in the number and "
                        "definition of the classes and in the inputs, so the accuracies are not on a "
                        "common scale. The comparison that the benchmark does support is "
                        "internal: under identical data and validation, the best ML model improves "
                        f"on a single-predictor baseline by {gain_vs_base_pp:.1f} percentage points, "
                        "and the differences among the ML models are "
                        + (
                            "small relative to that improvement. "
                            if (overall[best]["acc"] - overall[third]["acc"]) * 100
                            < gain_vs_base_pp / 2
                            else "comparable to that improvement. "
                        )
                        + "The value of combining structural properties with ground-motion "
                        "characteristics, rather than using either alone, was also emphasised by "
                        "Bhatta and Dang [@bhatta2023]; the benchmark shows the same effect under "
                        "controlled conditions but cannot establish its size for real buildings."
                    ),
                },
                {
                    "heading": "Practical implications",
                    "content": (
                        "Although the accuracies cannot be transferred to real buildings, several "
                        "observations from the benchmark are relevant for the design of rapid "
                        "damage-assessment tools. First, "
                        + (
                            "the information content of the inputs matters more than the choice "
                            "among well-configured classifiers: the spread of the out-of-fold "
                            f"accuracy among the three ML models is {ml_spread_pp:.1f} percentage "
                            "points, whereas the step from the single-predictor baseline to the "
                            f"best ML model is {gain_vs_base_pp:.1f} points. At least in this "
                            "setting, effort is better spent on inventory data (period, strength, "
                            "height) and on the quality of the site-specific IMs than on more "
                            "elaborate learning algorithms. "
                            if ml_spread_pp < gain_vs_base_pp / 2
                            else "the choice of classifier matters: the spread of the out-of-fold "
                            f"accuracy among the three ML models ({ml_spread_pp:.1f} percentage "
                            "points) is comparable to the step from the single-predictor baseline "
                            f"to the best ML model ({gain_vs_base_pp:.1f} points). "
                        )
                        + "Second, the engineered features show that simple "
                        "mechanics can be built into the inputs at no cost; a learning algorithm "
                        "that is given the elastic spectral drift does not have to rediscover the "
                        "dependence of displacement on the square of the period from data. Third, "
                        "the computational cost is negligible for deployment: training on about "
                        f"{int(0.8 * n_total):,} cases took on average "
                        f"{fmt_list([f'{np.mean(fit_time[n]):.2f} s ({ABBR[n]})' for n in ML_MODELS])} "
                        "per fold on the machine used to generate this paper, and the prediction "
                        "time was below "
                        f"{max(np.mean(predict_time[n]) for n in ML_MODELS):.2f} ms per building "
                        "for every model, so a city-scale inventory could be processed within "
                        "seconds once the IMs are available."
                        "\n\n"
                        "In an operational setting, the IMs would come from ground-motion "
                        "recordings interpolated to the building sites or from ground-motion "
                        "models, and their uncertainty would propagate to the predicted damage "
                        "state. Inventory attributes such as the fundamental period and the "
                        "strength would themselves be estimates, for example from code formulas and "
                        "the design era. A responsible deployment would therefore report "
                        "probabilities rather than single classes, train on data that reflect the "
                        "uncertainty of the inputs, and be validated against observed damage. The "
                        "error structure found here, with most errors in adjacent states, suggests "
                        "that such probabilistic outputs would be well calibrated in the ordinal "
                        "sense, but this must be verified for each application."
                    ),
                },
                {
                    "heading": "Limitations",
                    "content": (
                        "The results must be interpreted in the light of the following limitations. "
                        "(1) Synthetic data: both the ground motions and the structural responses "
                        "are simulated. The ground-motion parameters are sampled independently and "
                        "not from earthquake scenarios, so the joint distribution of amplitude, "
                        "frequency content and duration differs from that of recorded motions "
                        "[@rezaeian2010], and only one horizontal component is considered. "
                        "(2) Structural idealisation: the shear-building model has no stiffness or "
                        "strength degradation, pinching, P-delta effects, infills, torsion or "
                        "collapse, and its stiffness and strength profiles follow a single design "
                        "pattern. Real RC frames, and models with fibre or plastic-hinge elements, "
                        "show larger record-to-record variability and a stronger influence of "
                        "duration. (3) Damage thresholds: the drift thresholds are assumed round "
                        "values rather than code- or test-based limits, and damage is represented "
                        "by a single global quantity; local failure modes such as shear failure of "
                        "columns or joints are not captured. (4) Exact inputs: the IMs are computed "
                        "from the very ground motion that drives the model, whereas after a real "
                        "event they would be estimated from nearby stations or ground-motion models "
                        "with considerable uncertainty, and the building attributes would be "
                        "uncertain inventory data. (5) Model configuration: the hyperparameters were "
                        "not tuned, the DNN architecture is small, and ordinal or cost-sensitive "
                        "formulations were not explored. (6) Sample: the dataset contains "
                        f"{N_REC:,} cases and the smallest class ({damage_names[int(np.argmin(counts))]}) "
                        f"{counts.min()}, so per-class recalls have a wider uncertainty than the "
                        "overall accuracy, and the class proportions reflect the assumed PGA "
                        "distribution rather than a regional hazard."
                        "\n\n"
                        "Because of limitations (1)-(4), the accuracies reported here are upper "
                        "bounds for what the same feature set could achieve in practice, and they "
                        "should not be used to support operational decisions. The value of the "
                        "benchmark lies elsewhere: it makes every modelling and validation choice "
                        "explicit and executable, it can be extended by replacing the "
                        "shear-building model with a higher-fidelity one or the stochastic motions "
                        "with recorded ones, and it provides a leakage-free reference against which "
                        "such extensions can be compared."
                    ),
                },
            ],
        },
        {
            "heading": "CONCLUSIONS",
            "content": (
                "A reproducible, simulation-based benchmark for the classification of seismic "
                "damage states of RC frame buildings from ground-motion intensity measures and "
                f"building attributes was developed. {N_REC:,} cases were generated by integrating "
                "nonlinear shear-building models under stochastic ground motions, and the peak "
                "inter-story drift ratio was mapped to four damage states. The main findings are as "
                "follows."
                "\n\n"
                f"(1) {best} achieved the highest out-of-fold accuracy "
                f"({overall[best]['acc']:.1%} ± {acc_ci[best]:.1%}, macro F1 "
                f"{overall[best]['f1m']:.3f}), followed by {ABBR[second]} "
                f"({overall[second]['acc']:.1%}) and {ABBR[third]} ({overall[third]['acc']:.1%}). "
                + (
                    f"The difference between {best_ab} and {ABBR[second]} is statistically "
                    f"significant (McNemar {p_text(mcnemar_p)}) but small. "
                    if significant
                    else f"The difference between {best_ab} and {ABBR[second]} is not "
                    f"statistically significant (McNemar {p_text(mcnemar_p)}). "
                )
                + "\n\n"
                f"(2) All ML models improve on a logistic baseline that uses the elastic "
                f"spectral drift alone ({overall[BASELINE]['acc']:.1%}); the gain of "
                f"{gain_vs_base_pp:.1f} percentage points comes from combining the spectral demand "
                "with the building strength and the other IMs."
                "\n\n"
                f"(3) At least {adjacent_txt} of the misclassifications of every ML model fall in "
                "an adjacent damage state, and gross errors of two or more states affect at most "
                f"{gross_max:.1%} of the cases. "
                + (
                    "The intermediate states are the hardest to recognise. "
                    if intermediate_harder_all
                    else ""
                )
                + "\n\n"
                + f"(4) {label(perm_top)[0].upper() + label(perm_top)[1:]} is the most "
                "informative input by permutation importance. " + "\n\n"
                "(5) Because the labels are deterministic functions of simulated responses and the "
                "inputs are exact, the reported accuracies characterise this synthetic learning "
                "problem and are upper bounds for field applications; they are not comparable "
                "with accuracies obtained from observed damage. "
                "\n\n"
                "Future work should replace the stochastic motions by recorded or scenario-based "
                "ground motions, the shear-building model by degrading frame models, and exact IMs "
                "by estimated ones, and should test the classifiers on observed damage data. The "
                "benchmark script provides a starting point for each of these extensions."
            ),
        },
    ],
    "tables": [
        {
            "caption": "Table 1. Parameters of the stochastic ground-motion model (U = uniform).",
            "headers": ["Parameter", "Distribution / value"],
            "rows": gm_table_rows,
        },
        {
            "caption": "Table 2. Parameters of the nonlinear shear-building models.",
            "headers": ["Parameter", "Distribution / value"],
            "rows": [
                ["Number of stories N", f"uniform integer, {STORIES[0]}-{STORIES[1]}"],
                ["Story height", f"{H_STORY} m"],
                [
                    "Fundamental period T1",
                    f"{T1_PER_STORY} N x lognormal(median 1, log-std {T1_LOG_STD})",
                ],
                ["Base shear strength coefficient Cy", f"U({CY_RANGE[0]}, {CY_RANGE[1]})"],
                ["Post-yield stiffness ratio alpha", f"U({ALPHA_RANGE[0]}, {ALPHA_RANGE[1]})"],
                [
                    "Stiffness / strength profile",
                    f"k_i ~ S_i^{STIFF_EXP}, V_y,i ~ S_i^{STRENGTH_EXP} (S_i: triangular-load shear)",
                ],
                ["Damping", "Rayleigh, 5% in modes 1 and 3"],
                [
                    f"First-story yield drift ratio (accepted range [{THETA_Y_BOUNDS[0]:.2%}, "
                    f"{THETA_Y_BOUNDS[1]:.1%}])",
                    f"{theta_y.min() * 100:.2f}-{theta_y.max() * 100:.2f}%",
                ],
                ["Integration", f"explicit Newmark (beta = 0, gamma = 1/2), dt = {DT} s"],
            ],
        },
        {
            "caption": "Table 3. Damage states (assumed peak IDR thresholds) and their frequency.",
            "headers": ["Damage state", "Peak IDR range", "Cases", "Share"],
            "rows": [
                ["None", f"< {DS_THRESHOLDS[0]:.1%}", str(counts[0]), f"{share[0]:.1%}"],
                [
                    "Slight",
                    f"{DS_THRESHOLDS[0]:.1%} - {DS_THRESHOLDS[1]:.1%}",
                    str(counts[1]),
                    f"{share[1]:.1%}",
                ],
                [
                    "Moderate",
                    f"{DS_THRESHOLDS[1]:.1%} - {DS_THRESHOLDS[2]:.1%}",
                    str(counts[2]),
                    f"{share[2]:.1%}",
                ],
                ["Severe", f">= {DS_THRESHOLDS[2]:.1%}", str(counts[3]), f"{share[3]:.1%}"],
            ],
        },
        {
            "caption": "Table 4. Input features (log-transformed where marked).",
            "headers": ["Feature", "Definition", "Group"],
            "rows": [
                ["PGA (log)", "peak ground acceleration (g)", "peak"],
                ["PGV (log)", "peak ground velocity (m/s)", "peak"],
                ["Sa(0.2s), Sa(1.0s) (log)", "5%-damped spectral acceleration (g)", "spectral"],
                ["Sa(T1) (log)", "spectral acceleration at T1 (g)", "spectral"],
                ["Ia (log)", "Arias intensity (m/s)", "energy and duration"],
                ["CAV (log)", "cumulative absolute velocity (m/s)", "energy and duration"],
                ["D5-95", "significant duration (s)", "energy and duration"],
                ["N, T1, Cy, alpha", "building attributes", "building"],
                ["Sa(T1)/Cy (log)", "strength ratio", "engineered"],
                ["Sd(T1)/H (log)", "elastic spectral drift", "engineered"],
            ],
        },
        {
            "caption": "Table 5. Pooled out-of-fold performance (stratified 5-fold CV, n = "
            f"{n_total:,}; 95% CI of accuracy).",
            "headers": ["Model", "Accuracy", "F1 (weighted)", "F1 (macro)", "Within one state"],
            "rows": [
                [
                    f"{n} ({ABBR[n]})",
                    f"{overall[n]['acc']:.3f} ± {acc_ci[n]:.3f}",
                    f"{overall[n]['f1w']:.3f}",
                    f"{overall[n]['f1m']:.3f}",
                    f"{overall[n]['within1']:.3f}",
                ]
                for n in models
            ],
        },
        {
            "caption": "Table 6. Fold statistics of the 5-fold cross-validation (mean ± std).",
            "headers": ["Model", "Accuracy", "F1 (macro)"],
            "rows": [
                [
                    ABBR[n],
                    f"{np.mean(cv_results[n]['acc']):.4f} ± {np.std(cv_results[n]['acc']):.4f}",
                    f"{np.mean(cv_results[n]['f1m']):.4f} ± {np.std(cv_results[n]['f1m']):.4f}",
                ]
                for n in models
            ],
        },
    ],
    "references": [],
    "figure_captions": [
        "Fig. 1. Synthetic ground motions at the 10th, 50th and 90th PGA percentiles: (a) "
        "accelerograms (offset vertically); (b) 5%-damped response spectra.",
        "Fig. 2. Peak inter-story drift ratio versus elastic spectral drift Sd(T1)/H for all cases, "
        "coloured by damage state (dashed lines: assumed thresholds; grey: 1:1 line).",
        "Fig. 3. Distribution of the simulated damage states by building height group.",
        "Fig. 4. Box plots of the 5-fold cross-validation accuracy and macro F1 score.",
        "Fig. 5. Confusion matrices of the pooled out-of-fold predictions of the three ML models.",
        "Fig. 6. Per-class recall of the four models.",
        "Fig. 7. RF feature importance: (a) impurity-based; (b) permutation importance on the "
        "held-out folds.",
    ],
    "conflict_of_interest": (
        "The authors declare that they have no known competing financial interests or personal "
        "relationships that could have appeared to influence the work reported in this paper."
    ),
    "data_availability": (
        "All data are synthetic. They are generated, together with every figure and number in this "
        "paper, by the script examples/demo_seismic_dl/generate_paper.py of the PaperFactory "
        "repository (NumPy, SciPy and scikit-learn; fixed random seed 42)."
    ),
    "ai_declaration": (
        "This manuscript is a demonstration produced with the PaperFactory AI research-paper "
        "agent. The text, code and figures were generated with AI assistance; all numerical "
        "results are computed by the accompanying script, and every reference was verified "
        "against its Crossref record. It is not a peer-reviewed study."
    ),
}


# ── Resolve [@key] citations into Vancouver numbers (order of first appearance) ─
CITE_RE = re.compile(r"\[(@[\w-]+(?:;\s*@[\w-]+)*)\]")


def walk_texts(sections):
    for sec in sections:
        yield sec, "content"
        yield from walk_texts(sec.get("subsections", []))


order = []
for sec, key in walk_texts(paper_content["sections"]):
    for m in CITE_RE.finditer(sec.get(key, "")):
        for k_ in re.findall(r"@([\w-]+)", m.group(1)):
            if k_ not in order:
                order.append(k_)
missing = set(order) - set(REFS)
unused = set(REFS) - set(order)
assert not missing and not unused, (missing, unused)
number = {k_: i + 1 for i, k_ in enumerate(order)}


def compress(nums):
    nums = sorted(set(nums))
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(
            str(nums[i])
            if j == i
            else (f"{nums[i]},{nums[j]}" if j == i + 1 else f"{nums[i]}–{nums[j]}")
        )
        i = j + 1
    return "[" + ",".join(out) + "]"


for sec, key in walk_texts(paper_content["sections"]):
    sec[key] = CITE_RE.sub(
        lambda m: compress([number[k_] for k_ in re.findall(r"@([\w-]+)", m.group(1))]),
        sec.get(key, ""),
    )
paper_content["references"] = [f"[{number[k_]}] {REFS[k_]}" for k_ in order]

# ── Outputs ──────────────────────────────────────────────────────────────────
papers_dir = os.path.join(OUTPUT_DIR, "paper")
os.makedirs(papers_dir, exist_ok=True)
paper_content["claims"] = write_result_claims(
    paper_content,
    papers_dir,
    {
        "synthetic_cases": len(y),
        "best_model": best_ab,
        "best_accuracy": overall[best]["acc"],
        "baseline_accuracy": overall[BASELINE]["acc"],
        "most_informative_input": perm_top,
        "permutation_importance": dict(zip(feature_names, perm.tolist(), strict=True)),
    },
    {
        "/highlights/0": ["/synthetic_cases"],
        "/highlights/2": ["/best_model", "/best_accuracy", "/baseline_accuracy"],
        "/highlights/4": ["/most_informative_input", "/permutation_importance"],
    },
)
with open(os.path.join(papers_dir, "paper_content.json"), "w", encoding="utf-8") as f:
    json.dump(paper_content, f, indent=2, ensure_ascii=False)
word_path = generate_word(
    paper_content, "eng_structures", figures=figure_paths, output_dir=papers_dir
)
pdf_path = generate_pdf(
    paper_content, "eng_structures", figures=figure_paths, output_dir=papers_dir
)
print(f"  Word: {word_path}")
print(f"  PDF:  {pdf_path}")

result = check_paper(paper_content, "eng_structures", figures=figure_paths)
print(f"\n[Quality Check]\n{result['summary']}")
with open(os.path.join(OUTPUT_DIR, "quality_report.json"), "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2, ensure_ascii=False, default=str)

print(f"\nTotal run time: {time.time() - t_start:.0f} s")
print("=" * 60)
print("PIPELINE COMPLETE")
print("=" * 60)
