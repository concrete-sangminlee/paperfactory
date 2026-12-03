"""Compare two one-year-ahead baselines on measured annual Nile flow at Aswan."""

import argparse
import csv
import hashlib
import json
import math
import platform
import statistics
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

from utils.figure_utils import save_figure, setup_style

HERE = Path(__file__).resolve().parent
DATA_HASH = "88e97bea7249e5832a85e41aec6ce4b8f7b1b14aae930c8363da7f193286b598"
SOURCE_DOC = (
    "https://github.com/statsmodels/statsmodels/blob/v0.14.5/statsmodels/datasets/nile/data.py"
)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def reproduce(out):
    source = HERE / "nile.csv"
    if hashlib.sha256(source.read_bytes()).hexdigest() != DATA_HASH:
        raise ValueError("nile.csv differs from the documented statsmodels v0.14.5 snapshot")
    with source.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    years = [int(r["year"]) for r in rows]
    flow = [int(r["volume"]) / 10 for r in rows]  # 10^8 m³ to km³
    if years != list(range(1871, 1971)):
        raise ValueError("Expected one observation per year from 1871 through 1970")
    first_test = years.index(1951)
    test = flow[first_test:]
    train_mean = statistics.mean(flow[:first_test])
    split = years.index(1898)  # Date reported in the dataset documentation.
    period_means = {
        "1871-1897": statistics.mean(flow[:split]),
        "1898-1970": statistics.mean(flow[split:]),
    }
    forecasts = {
        "training_mean": [train_mean] * len(test),
        "persistence": flow[first_test - 1 : -1],
    }
    scores = {}
    for model, predictions in forecasts.items():
        errors = [p - y for p, y in zip(predictions, test, strict=True)]
        scores[model] = {
            "mae": statistics.mean(abs(e) for e in errors),
            "rmse": math.sqrt(statistics.mean(e**2 for e in errors)),
        }
    out.mkdir(parents=True, exist_ok=True)
    write_json(
        out / "results.json",
        {
            "data_sha256": DATA_HASH,
            "unit": "km³",
            "test_years": years[first_test:],
            "observations": test,
            "forecasts": forecasts,
            "scores": scores,
            "period_means": period_means,
            "environment": {
                "python": platform.python_version(),
                "matplotlib": matplotlib.__version__,
            },
        },
    )
    with (out / "table_1.csv").open("w", newline="", encoding="utf-8") as stream:
        table = csv.writer(stream, lineterminator="\n")
        table.writerow(["baseline", "test_years", "MAE_km3", "RMSE_km3"])
        for model, score in scores.items():
            table.writerow([model, len(test), f"{score['mae']:.6f}", f"{score['rmse']:.6f}"])

    setup_style()
    fig, ax = plt.subplots(figsize=(8.2, 3.9))
    ax.plot(years, flow, color="#184c69", label="Measured flow", linewidth=1.3)
    ax.axvspan(1950.5, 1970.5, color="#e5eff3", label="Held-out years", zorder=0)
    ax.plot(
        years[first_test:],
        forecasts["training_mean"],
        color="#9b4f14",
        linestyle="--",
        label="1871–1950 mean",
    )
    ax.set(xlabel="Year", ylabel="Annual volume (km³)", xlim=(1870, 1971))
    ax.legend(loc="upper right", frameon=False)
    save_figure(fig, "figure_1", output_dir=str(out))

    claims = []
    for model, label in [
        ("training_mean", "training mean"),
        ("persistence", "persistence forecast"),
    ]:
        value = scores[model]["mae"]
        claims.append(
            {
                "text": f"The {label} had a mean absolute error of {value:.2f} km³.",
                "passage": "/sections/1/content",
                "evidence": [
                    {"artifact": "results.json", "pointer": f"/scores/{model}/mae", "value": value}
                ],
            }
        )
    claims.append(
        {
            "text": "The dataset documentation reports an apparent change near 1898. "
            f"Mean annual volume in this series was {period_means['1871-1897']:.2f} km³ "
            f"in 1871–1897 and {period_means['1898-1970']:.2f} km³ in 1898–1970.",
            "passage": "/sections/2/content",
            "evidence": [
                {"artifact": "results.json", "pointer": f"/period_means/{period}", "value": mean}
                for period, mean in period_means.items()
            ]
            + [
                {
                    "url": SOURCE_DOC,
                    "locator": "DESCRLONG, sentence 2",
                    "quote": "There is an apparent changepoint near 1898.",
                },
                {
                    "url": "https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/Nile.html",
                    "locator": "Description, citing Cobb (1978), Table 1, p. 249",
                    "quote": "with apparent changepoint near 1898",
                },
            ],
        }
    )
    write_json(
        out / "paper_content.json",
        {
            "title": "One-year-ahead baseline forecasts of annual Nile flow at Aswan",
            "sections": [
                {
                    "heading": "Methods",
                    "content": "Annual volumes were converted to cubic kilometres. "
                    "The mean fitted to 1871–1950 was fixed for the 1951–1970 evaluation. Persistence "
                    "used the previous year's measured volume for each one-year-ahead forecast.",
                },
                {"heading": "Results", "content": " ".join(c["text"] for c in claims[:2])},
                {
                    "heading": "Discussion",
                    "content": claims[2]["text"] + " The held-out comparison "
                    "covers one station and one period. It cannot establish the cause of that change.",
                },
            ],
            "tables": [
                {
                    "caption": "Table 1. Forecast errors over 1951–1970.",
                    "headers": ["Baseline", "MAE (km³)", "RMSE (km³)"],
                    "rows": [[m, f"{v['mae']:.6f}", f"{v['rmse']:.6f}"] for m, v in scores.items()],
                }
            ],
            "figures": ["figure_1.png"],
            "figure_captions": ["Fig. 1. Annual Nile flow at Aswan."],
            "claims": claims,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    reproduce(parser.parse_args().out)
