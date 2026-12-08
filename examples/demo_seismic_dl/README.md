# Demo: Seismic Damage-State Classification of RC Frames (Engineering Structures)

This example runs the PaperFactory pipeline for a paper on **machine-learning
classification of the seismic damage state of reinforced concrete frame buildings**
from ground-motion intensity measures and basic building attributes, the information
available right after an earthquake.

**Target journal:** Engineering Structures (Elsevier, numbered Vancouver references)

## Run

```bash
cd examples/demo_seismic_dl
python generate_paper.py      # ~2 min
```

## What it generates

| Output | Path |
|--------|------|
| Word and PDF manuscript (Engineering Structures format, ~6,600-word body, 6 tables) | `paper/*.docx`, `paper/*.pdf` |
| Manuscript content as JSON, including registered result claims | `paper/paper_content.json` |
| Analysis results (metrics, tests, importances) | `paper/analysis_results.json` |
| 7 publication figures | `figures/*.png` |
| Quality report (`check_paper`) | `quality_report.json` |

## Study design

1. **Data**: 4,000 synthetic cases (fixed seed) pairing nonlinear shear-building models
   (3-12 stories, bilinear hysteretic story springs) with stochastic ground motions
   (modulated, Kanai-Tajimi filtered white noise). The peak inter-story drift ratio is
   computed by explicit time integration and mapped to four damage states with assumed
   drift thresholds.
2. **No target leakage**: the drift defines the label, so it is never an input. Models
   see only intensity measures (PGA, PGV, spectral accelerations, Arias intensity, CAV,
   duration) and building attributes.
3. **Models**: random forest, gradient boosting and a neural network against a logistic
   baseline that uses only the elastic spectral drift.
4. **Validation and statistics**: stratified 5-fold cross-validation; binomial confidence
   intervals for pooled out-of-fold accuracy; McNemar's test on paired predictions
   (Dietterich, 1998); the corrected resampled t-test on fold accuracies (Nadeau and
   Bengio, 2003, via `utils.stats_utils`), because fold scores share training data and a
   plain paired t-test would overstate significance; permutation importance on held-out
   folds.

The narrative branches on the computed results (for example, whether the best model is
significantly better than the second), so the text cannot contradict the numbers.

## References

The 33 references were formatted from their Crossref records and are checked with

```bash
paperfactory verify-refs -p examples/demo_seismic_dl/paper/paper_content.json --strict
paperfactory check-citations -p examples/demo_seismic_dl/paper/paper_content.json -j eng_structures --strict
```

The result claims registered in `paper_content.json` can be checked against the result
files with `paperfactory check-evidence` (see [the measured-data example](../measured_nile/README.md)).

## Note

The data and damage labels are **synthetic**, so the accuracies describe the learning
problem defined here, not the performance on real buildings. For a real study, use
recorded ground motions (for example PEER NGA-West2 or K-NET/KiK-net; see
`paperfactory sources -t "seismic damage"`) and observed or analysed damage data.
