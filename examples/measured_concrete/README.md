# Measured concrete compressive strength

How much does the validation split change a reported concrete-strength error? A random forest scored with specimens assigned to folds at random had an RMSE of 4.83 MPa. With all specimens of a mixture kept in one fold, the same model had 6.04 MPa. The records, the script and every out-of-fold prediction are included. [Predictions](results/predictions.csv)

![Random-forest predictions against measured strength for specimen-level and mixture-level folds](results/figure_1.png)

## Data

`concrete.csv` holds the 1,030 laboratory specimens of the Concrete Compressive Strength dataset by I-Cheng Yeh: seven mixture components in kg/m³, age in days and measured strength in MPa. The values were converted from the repository's `Concrete_Data.xls` without rounding, and only the column names were shortened. The script verifies the SHA-256 of the CSV. The data are licensed under CC BY 4.0, and the donor asks users to cite Yeh (1998). [Dataset](https://doi.org/10.24432/C5PK67) · [Yeh (1998)](https://doi.org/10.1016/S0008-8846(98)00165-3)

Many specimens are the same mixture tested at several ages. The 1,030 specimens come from 428 distinct mixtures, and 784 of them share a mixture with another specimen. With random folds, 774 test specimens had their own mixture in the training data. With mixture-level folds, none did.

## Results

Linear regression and a random forest (300 trees, scikit-learn defaults otherwise) use the seven components and the logarithm of age, with 10 folds and seed 42. The confidence intervals resample whole mixtures.

| Folds | Model | RMSE (MPa) | 95% CI | R² |
| --- | --- | ---: | ---: | ---: |
| Specimen | Linear regression | 7.21 | 6.70 to 7.73 | 0.814 |
| Specimen | Random forest | 4.83 | 4.39 to 5.31 | 0.916 |
| Mixture | Linear regression | 7.32 | 6.78 to 7.88 | 0.808 |
| Mixture | Random forest | 6.04 | 5.44 to 6.65 | 0.869 |

The random forest's error rose by 1.21 MPa (95% CI 0.82 to 1.56 MPa) and the linear model's by 0.11 MPa (0.04 to 0.19 MPa). Which figure to report depends on the question. Specimen-level folds describe interpolation within mixtures already tested. Mixture-level folds describe a mixture the model has not seen, which is the usual case in mix design.

The intervals describe sampling of mixtures for one fold assignment, and do not include the variation from drawing other folds. The comparison covers one database and untuned models.

## Reproduce

From the repository root with PaperFactory installed:

```bash
python examples/measured_concrete/reproduce.py --out /tmp/concrete-reproduction
```

```bash
paperfactory check-evidence -p /tmp/concrete-reproduction/paper_content.json --strict
```

The run takes about 20 seconds and needs no network access. Random-forest values can differ slightly in other scikit-learn or NumPy versions; `results.json` records the versions used. [Results](results/results.json) · [Manuscript and registered claims](results/paper_content.json) · [Analysis script](reproduce.py)
