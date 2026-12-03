# Measured annual Nile flow at Aswan

How well did two simple one-year-ahead forecasts predict annual flow at Aswan from 1951 to 1970? The 1871–1950 mean had a mean absolute error of 10.80 km³. Using the previous year's observation gave 13.00 km³. This example includes the observations, forecasts, figure and manuscript passages needed to check those numbers.

The fixed mean was closer in 12 years, and the previous year's observation was closer in the other 8. Each row of the annual table gives the measured flow, both forecasts, their absolute errors in km³ and the closer forecast. [Annual comparison](results/annual_forecasts.csv)

## Data and methods

The bundled CSV contains 100 annual observations from 1871 through 1970. It is a byte-for-byte copy of the statsmodels v0.14.5 dataset. The distributor identifies the data as public domain. Its SHA-256 is `88e97bea7249e5832a85e41aec6ce4b8f7b1b14aae930c8363da7f193286b598`. The script verifies the checksum and requires one observation per year in chronological order. [Original CSV](https://github.com/statsmodels/statsmodels/blob/v0.14.5/statsmodels/datasets/nile/nile.csv) · [Units, source and public-domain notice](https://github.com/statsmodels/statsmodels/blob/v0.14.5/statsmodels/datasets/nile/data.py)

`year` is the calendar year. `volume` is annual flow in units of 10⁸ m³. Dividing by ten yields km³. The first 80 observations determine the training mean, which stays fixed throughout the 20-year evaluation. The persistence forecast for each year uses the observation from the previous year, starting with 1950. Both forecasts therefore use only information available before the year being predicted.

| Forecast | Mean absolute error (km³) | Root mean squared error (km³) |
| --- | ---: | ---: |
| 1871–1950 mean | 10.801250 | 13.331321 |
| Previous year's observation | 13.000000 | 15.308560 |

![Measured annual flow, fixed training mean and shaded evaluation years](results/figure_1.png)

## Reproduce

Run the following from the repository root with PaperFactory installed. The recorded run used Linux, Python 3.12.14 and Matplotlib 3.11.2. An installed PaperFactory wheel, the script and its sibling CSV also suffice in a directory outside the checkout. The analysis reads the bundled CSV offline.

```bash
python examples/measured_nile/reproduce.py --out /tmp/nile-reproduction
paperfactory check-evidence -p /tmp/nile-reproduction/paper_content.json --strict
```

Compare the two rows of the regenerated CSV with the four values above using an absolute tolerance of 0.000001 km³. The PNG shows the full measured series, the held-out years and the fixed mean used for forecasting. Font and Matplotlib versions can affect rendering. [Reference table](results/table_1.csv) · [Year-by-year observations, forecasts, scores and environment](results/results.json) · [Analysis script](reproduce.py)

<a id="trace-the-three-claims"></a>

## Trace the manuscript claims

The paper JSON records the manuscript passage and the evidence links for each claim. In `results.json`, array position zero corresponds to 1951 in the test series. [Manuscript and registered claims](results/paper_content.json)

| Manuscript claim | Where to check it |
| --- | --- |
| Training-mean MAE of 10.80 km³ | Open `results.json` at `/scores/training_mean/mae`. Recalculate from `observations` and `forecasts.training_mean` by averaging the 20 absolute differences. |
| Persistence MAE of 13.00 km³ | Use `/scores/persistence/mae` and the corresponding `forecasts.persistence` series. |
| The documentation reports an apparent change near 1898. Period means were 109.77 and 85.34 km³. | Both means appear under `/period_means`. The statsmodels long description and the R manual describe the apparent change. The R manual cites Cobb (1978), Table 1, p. 249. [statsmodels description](https://github.com/statsmodels/statsmodels/blob/v0.14.5/statsmodels/datasets/nile/data.py) · [R dataset manual](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/Nile.html) |
| The fixed mean was closer in 12 years and persistence in 8, with no ties. | Count each value in the annual CSV’s `closer_forecast` column and compare it with `/closer_years` in `results.json`. Use the two absolute-error columns to check the outcome in any year. |

The 1898 split comes from the dataset documentation and is used only for the descriptive comparison. The same historical series underlies both period means, and the comparison cannot identify the cause of the change. Forecast errors describe one station and one evaluation period.

The external sources were read on 2026-12-03. The statsmodels long description says “There is an apparent changepoint near 1898.” The R dataset description says “with apparent changepoint near 1898” and cites Table 1 on page 249 of Cobb (1978). These excerpts support the wording “reports an apparent change.” The manuscript records both excerpts for reviewers. Its two period means were independently recalculated from the CSV. The cited page number comes from the R documentation. [statsmodels description](https://github.com/statsmodels/statsmodels/blob/v0.14.5/statsmodels/datasets/nile/data.py) · [R manual source](https://github.com/wch/r-source/blob/trunk/src/library/datasets/man/Nile.Rd)
