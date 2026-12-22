"""Compare specimen-level and mixture-level cross-validation on measured concrete strengths."""

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, PredefinedSplit, cross_val_predict

try:
    from utils.figure_utils import get_colors, save_figure, setup_style
    from utils.stats_utils import bootstrap_ci
except ModuleNotFoundError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from utils.figure_utils import get_colors, save_figure, setup_style
    from utils.stats_utils import bootstrap_ci

HERE = Path(__file__).resolve().parent
DATA_HASH = "55259a138311d23404a5f98c7269f119d1e23122653f33799c0397d554733ec1"
DATA_DOI = "https://doi.org/10.24432/C5PK67"
SEED = 42
N_FOLDS = 10
SPLITS = {"specimen": "Specimen-level folds", "mixture": "Mixture-level folds"}
MODELS = {"linear": "linear regression", "forest": "random forest"}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def rmse(observed, predicted):
    return float(np.sqrt(np.mean((observed - predicted) ** 2)))


def load():
    source = HERE / "concrete.csv"
    if hashlib.sha256(source.read_bytes()).hexdigest() != DATA_HASH:
        raise ValueError("concrete.csv differs from the documented UCI snapshot")
    data = np.loadtxt(source, delimiter=",", skiprows=1)
    mixture = np.unique(data[:, :7], axis=0, return_inverse=True)[1].ravel()
    return data[:, :7], data[:, 7], data[:, 8], mixture


def predict(mix, age, strength, mixture):
    features = np.column_stack([mix, np.log(age)])
    models = {
        "linear": LinearRegression(),
        "forest": RandomForestRegressor(n_estimators=300, random_state=SEED),
    }
    mixture_fold = np.random.default_rng(SEED).permutation(mixture.max() + 1) % N_FOLDS
    folds = {
        "specimen": KFold(N_FOLDS, shuffle=True, random_state=SEED),
        "mixture": PredefinedSplit(mixture_fold[mixture]),
    }
    predictions = {
        split: {
            name: cross_val_predict(model, features, strength, cv=cv)
            for name, model in models.items()
        }
        for split, cv in folds.items()
    }
    shared = {
        split: sum(
            int(np.isin(mixture[test], mixture[train]).sum()) for train, test in cv.split(features)
        )
        for split, cv in folds.items()
    }
    return predictions, shared


def score(strength, mixture, predictions):
    def interval(statistic, *arrays):
        ci = bootstrap_ci(arrays, statistic, method="percentile", groups=mixture, seed=SEED)
        return [float(v) for v in ci["ci"]]

    scores = {
        split: {
            name: {
                "rmse": rmse(strength, p),
                "rmse_ci95": interval(rmse, strength, p),
                "r2": float(
                    1 - np.sum((strength - p) ** 2) / np.sum((strength - strength.mean()) ** 2)
                ),
            }
            for name, p in by_model.items()
        }
        for split, by_model in predictions.items()
    }
    increase = {}
    for name in MODELS:
        arrays = strength, predictions["mixture"][name], predictions["specimen"][name]
        increase[name] = {
            "rmse": rmse(*arrays[:2]) - rmse(arrays[0], arrays[2]),
            "ci95": interval(lambda y, m, s: rmse(y, m) - rmse(y, s), *arrays),
        }
    return scores, increase


def draw(out, strength, predictions, scores):
    setup_style()
    colors = get_colors()
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.7), sharex=True, sharey=True)
    for ax, (split, title), color in zip(axes, SPLITS.items(), colors, strict=False):
        ax.scatter(strength, predictions[split]["forest"], s=7, alpha=0.45, color=color, lw=0)
        ax.plot([0, 85], [0, 85], color="black", lw=0.9, ls="--")
        ax.set(xlabel="Measured strength (MPa)", xlim=(0, 85), ylim=(0, 85), title=title)
        ax.text(4, 77, f"RMSE {scores[split]['forest']['rmse']:.2f} MPa")
    axes[0].set_ylabel("Predicted strength (MPa)")
    save_figure(fig, "figure_1", output_dir=str(out))


def claim(claim_id, text, passage, pointers, results):
    evidence = []
    for pointer in pointers:
        value = results
        for key in pointer.strip("/").split("/"):
            value = value[key]
        evidence.append({"artifact": "results.json", "pointer": pointer, "value": value})
    return {"claim_id": claim_id, "text": text, "passage": passage, "evidence": evidence}


def reproduce(out):
    mix, age, strength, mixture = load()
    predictions, shared = predict(mix, age, strength, mixture)
    scores, increase = score(strength, mixture, predictions)
    out.mkdir(parents=True, exist_ok=True)

    counts = np.bincount(mixture)
    results = {
        "data_sha256": DATA_HASH,
        "data_doi": DATA_DOI,
        "unit": "MPa",
        "seed": SEED,
        "folds": N_FOLDS,
        "specimens": len(strength),
        "mixtures": len(counts),
        "specimens_in_repeated_mixtures": int(counts[counts > 1].sum()),
        "test_specimens_with_mixture_in_training": shared,
        "scores": scores,
        "rmse_increase": increase,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
        },
    }
    write_json(out / "results.json", results)
    with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        table = csv.writer(stream, lineterminator="\n")
        table.writerow(
            ["specimen", "mixture", "measured_mpa"]
            + [f"{s}_{m}_mpa" for s in SPLITS for m in MODELS]
        )
        columns = [predictions[s][m] for s in SPLITS for m in MODELS]
        for i, y in enumerate(strength):
            table.writerow([i + 1, mixture[i] + 1, f"{y:.4f}"] + [f"{c[i]:.4f}" for c in columns])
    draw(out, strength, predictions, scores)

    specimen, grouped = scores["specimen"]["forest"], scores["mixture"]["forest"]
    gap, linear_gap = increase["forest"], increase["linear"]
    claims = [
        claim(
            "concrete-repeated-mixtures",
            f"The {len(strength):,} specimens come from {len(counts)} distinct mixtures, and "
            f"{results['specimens_in_repeated_mixtures']} share a mixture with another specimen.",
            "/sections/0/content",
            ["/specimens", "/mixtures", "/specimens_in_repeated_mixtures"],
            results,
        ),
        claim(
            "concrete-forest-rmse",
            f"The random forest had an RMSE of {specimen['rmse']:.2f} MPa with specimen-level "
            f"folds and {grouped['rmse']:.2f} MPa with mixture-level folds.",
            "/sections/1/content",
            ["/scores/specimen/forest/rmse", "/scores/mixture/forest/rmse"],
            results,
        ),
        claim(
            "concrete-forest-increase",
            f"The increase was {gap['rmse']:.2f} MPa (95% CI {gap['ci95'][0]:.2f} to "
            f"{gap['ci95'][1]:.2f} MPa).",
            "/sections/1/content",
            ["/rmse_increase/forest"],
            results,
        ),
        claim(
            "concrete-linear-increase",
            f"For linear regression the change was {linear_gap['rmse']:.2f} MPa (95% CI "
            f"{linear_gap['ci95'][0]:.2f} to {linear_gap['ci95'][1]:.2f} MPa).",
            "/sections/1/content",
            ["/rmse_increase/linear"],
            results,
        ),
    ]
    write_json(
        out / "paper_content.json",
        {
            "title": "Mixture-level validation of concrete strength predictions",
            "sections": [
                {
                    "heading": "Methods",
                    "content": claims[0]["text"]
                    + " Linear regression and a random forest predicted "
                    "compressive strength from the seven components and the logarithm of age. "
                    f"Each model was scored twice with {N_FOLDS}-fold cross-validation: with "
                    "specimens assigned to folds at random, and with all specimens of a "
                    "mixture kept in one fold. Confidence intervals resample whole mixtures.",
                },
                {"heading": "Results", "content": " ".join(c["text"] for c in claims[1:])},
                {
                    "heading": "Discussion",
                    "content": "Specimen-level folds place other ages or replicates of a tested "
                    "mixture in the training data, so they measure interpolation within known "
                    "mixtures. Mixture-level folds measure error on a mixture the model has not seen. The "
                    "comparison covers one database, one fold assignment and default models.",
                },
            ],
            "tables": [
                {
                    "caption": f"Table 1. {N_FOLDS}-fold cross-validated error (MPa).",
                    "headers": ["Folds", "Model", "RMSE", "95% CI", "R²"],
                    "rows": [
                        [
                            SPLITS[s],
                            MODELS[m],
                            f"{v['rmse']:.2f}",
                            "{:.2f} to {:.2f}".format(*v["rmse_ci95"]),
                            f"{v['r2']:.3f}",
                        ]
                        for s, by_model in scores.items()
                        for m, v in by_model.items()
                    ],
                }
            ],
            "figures": ["figure_1.png"],
            "figure_captions": [
                "Fig. 1. Random-forest predictions against measured strength for both fold types."
            ],
            "data_availability": "Concrete Compressive Strength (I-Cheng Yeh), UCI Machine "
            f"Learning Repository, CC BY 4.0, {DATA_DOI}. This example includes the records in "
            "concrete.csv and every out-of-fold prediction in results/predictions.csv.",
            "claims": claims,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    reproduce(parser.parse_args().out)
