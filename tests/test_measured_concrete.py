"""The measured concrete example: bundled records, stored scores and registered claims agree."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from utils.claim_evidence import review_claims

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "measured_concrete"
RESULTS = json.loads((EXAMPLE / "results/results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def predictions():
    with (EXAMPLE / "results/predictions.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return {name: np.array([float(r[name]) for r in rows]) for name in rows[0]}


def test_records_match_the_stored_hash_and_mixtures(predictions):
    source = EXAMPLE / "concrete.csv"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == RESULTS["data_sha256"]
    data = np.loadtxt(source, delimiter=",", skiprows=1)
    _, mixture, counts = np.unique(data[:, :7], axis=0, return_inverse=True, return_counts=True)
    assert len(data) == RESULTS["specimens"] and len(counts) == RESULTS["mixtures"]
    assert counts[counts > 1].sum() == RESULTS["specimens_in_repeated_mixtures"]
    np.testing.assert_array_equal(mixture.ravel() + 1, predictions["mixture"])
    np.testing.assert_allclose(data[:, 8], predictions["measured_mpa"], atol=5.1e-5)
    assert RESULTS["test_specimens_with_mixture_in_training"]["mixture"] == 0


@pytest.mark.parametrize("split", ["specimen", "mixture"])
@pytest.mark.parametrize("model", ["linear", "forest"])
def test_scores_follow_from_the_stored_predictions(split, model, predictions):
    errors = predictions[f"{split}_{model}_mpa"] - predictions["measured_mpa"]
    stored = RESULTS["scores"][split][model]
    assert np.sqrt(np.mean(errors**2)) == pytest.approx(stored["rmse"], abs=1e-4)
    assert stored["rmse_ci95"][0] < stored["rmse"] < stored["rmse_ci95"][1]


def test_every_registered_claim_matches_its_evidence():
    paper = json.loads((EXAMPLE / "results/paper_content.json").read_text(encoding="utf-8"))
    report = review_claims(paper, EXAMPLE / "results")
    assert [c["status"] for c in report["claims"]] == ["matched"] * 4
