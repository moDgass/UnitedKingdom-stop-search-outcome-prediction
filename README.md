# Stop and search in England and Wales

**How well can recorded search context explain later outcomes, and how accurately can we forecast monthly rates?** This project compares models on later police releases, measures the effect of target leakage and shows how reporting gaps influence the answer.

[Live dashboard](https://modgass.github.io/UnitedKingdom-stop-search-outcome-prediction/) · [Explore the notebook](UK%20Stop%20and%20Search%20Data%2C%202023-02%20-2026-01.ipynb) · [Offline dashboard](reports/index.html) · [Rolling classification](docs/rolling.md) · [Machine-readable results](reports/metrics.json) · [Methods](docs/methods.md)

Open `reports/index.html` locally in a browser for the interactive map, force trends, CSV exports, missing-data matrix, calibration results and monthly forecasts. The HTML embeds the aggregate results and simplified force boundaries. It works offline. GitHub's code view displays the HTML source.

![Force trends and selected reporting month](docs/force-trends.png)

## Could missing outcomes change the comparison?

Choose a force and month. The comparison below its trend pools known searches from every other force with at least 100 known outcomes in that month. The selected force never contributes to its benchmark. The gap is the selected force's rate minus the pooled rate.

The lower endpoint assigns no actions to the selected force's missing outcomes and actions to every missing outcome in the comparison pool. The upper endpoint reverses those assignments. A range crossing zero means the observed order could reverse. These are sensitivity bounds, separate from the sampling interval. Absent files stay absent. The CSV exports rates and gaps as fractions. The comparison uses observed outcomes for reporting only and never feeds the forecast.

## Findings

### Rolling classification on historical releases

**The original blend remains the accuracy benchmark.** The rolling study selected a candidate on July–November 2025, then replayed February–October 2026 on 296,209 known outcomes. Those nine months were already examined in prior work. Models could use only training archives available before each scoring month.

| Model | Accuracy | Precision | Recall | ROC-AUC | Brier score ↓ |
|---|---:|---:|---:|---:|---:|
| Always predict no further action | 69.504% | — | 0% | 0.5000 | — |
| Original calibrated blend | 69.676% | 57.03% | 2.30% | 0.6209 | 0.20353 |
| Rolling context | 69.660% | 55.68% | 2.52% | 0.6209 | 0.20355 |
| Rolling blend, selected before replay | 69.602% | 52.80% | 3.04% | 0.6304 | 0.20243 |
| Hierarchical model, exploratory | 69.718% | 54.73% | 4.08% | 0.6228 | 0.20343 |

The selected model made 221 fewer correct decisions than the original blend. It improved probability estimates and identified 665 more recorded actions, while adding 886 false positives. The highest individual accuracy came from a hierarchical model with six-month decay. It made 124 more correct decisions than the original blend. Identifying it after examining these results makes that gain exploratory. The [next-month check](docs/rolling.md#first-unused-month) retains both candidates for independent evaluation.

[Methods and uncertainty](docs/rolling.md) · [Frozen selection](reports/rolling/development.json) · [All replay comparisons](reports/rolling/replay.json)

### Earlier experiments

The [earlier external data study](docs/optimization.md) tested district and census information, Bayesian optimisation and model blends. Its candidate raised recall from 2.47% to 4.39% on a repeat evaluation. Accuracy moved from 69.67% to 69.63%, so that candidate remains experimental.

I used 1,764 monthly files from February 2023 through October 2026. Of 1,776,593 records, 72,615 had blank outcomes. That leaves **1,703,978 known outcomes**. The target distinguishes no further action from six other known disposals. This is a retrospective analysis of records for searches that already happened. It cannot determine guilt, establish whether a search was justified, or generalise to people who were never searched.

### 1. A field that reveals the result

In October 2025 through January 2026, the same boosted context model scored **0.6136 ROC-AUC** without the outcome-linked field and **0.7926** with it. The field is excluded from every candidate. In a separate sensitivity run, removing exact repeat rows brought the context model to 0.6126. Earlier notebook and README results, including conflicting 82.53% and 92.53% accuracy claims, are superseded. Those experiments used different samples, labels and information.

### 2. Testing a model on nine newer months

The calibrated blend improved both average precision and Brier score over context in all three development windows. I selected it before comparing models on the 296,209 known outcomes from February through October 2026. Higher average precision and ROC-AUC are better. Lower Brier means smaller probability errors.

| Method | ROC-AUC | Average precision | Brier |
|---|---:|---:|---:|
| Constant training rate | 0.5000 | 0.3050 | 0.21259 |
| Smoothed force and object rate | 0.6038 | 0.3817 | 0.20614 |
| Context model | 0.6191 | 0.4039 | 0.20445 |
| **Selected calibrated blend** | **0.6209** | **0.4049** | **0.20353** |
| Calibrated CatBoost comparator | 0.6246 | 0.4068 | 0.20311 |

The blend improved Brier in nine of nine new months and 27 of 37 reporting forces. The improvement in ranking was small. CatBoost scored better on the new release but had weaker development ranking. Changing the winner after looking at these results would require another independent release for confirmation.

At 0.50 the selected model achieved 69.68% accuracy and just 2.30% recall. A constant no-action classifier achieved 69.50% accuracy. Choosing a threshold on earlier data for F1 raised recall to 82.60% with 34.64% precision. These results support aggregate research and reporting-quality checks. Do not use the model to select people for police action.

### 3. Forecasting a force's monthly rate

The selected monthly forecast combines an earlier six-month rate, the latest available rate and the same month a year earlier. It achieved **3.37 percentage points of mean absolute error** across 239 eligible force-months, compared with 3.79 for the latest rate, 3.55 for the trailing rate and 4.77 for last year. That is an **11.2% reduction** versus the latest available rate. The dashboard also includes unscored November 2026 projections for 26 forces, using history through August.

## Reproduce locally

The checked-in results open without downloading data. To recompute, use the project directory and a Python environment with the packages in [requirements.txt](requirements.txt). The recorded run used Python 3.14.3 on Windows. The optional notebook needs a Jupyter kernel. Its default path reads the report, and setting `REBUILD = True` reruns training.

```powershell
python -m pip install -r requirements.txt
python -m pytest -q
python fetch_update.py --all
python -m search_audit.run
```

- The downloader reads the two pinned ZIP directories and requests only the search CSV members. It verifies each CRC and refuses to overwrite a different local file. Running without `--all` fetches the 305 new files only.
- If both source folders are already present, skip the download. Run `python -m search_audit.run --refresh` to refit cached development folds. The original command `python uk_stop_search_accuracy_improvements.py` runs the same pipeline.
- Use `python -m search_audit.run --original-only` for the original 36 months. Results go to `reports-original/`. Use `--raw`, `--extension` and `--out` to override directories. Extraction, validation and fitting run locally without AWS. Keep the generated event cache and sources outside version control.
- The pipeline writes aggregate JSON, a standalone HTML report and a local CSV of source checksums. [The test suite](tests/test_audit.py) covers data contracts, chronological gaps, forbidden inputs, suppression, forecast availability and the optional legacy artifact verifier.
- The [rolling study](docs/rolling.md#reproduce) uses separate historical archives and a frozen development choice. The [leakage tests](tests/test_rolling.py) change later labels, append new records, test unknown forces and verify the published comparisons. After rebuilding the study, `python -m search_audit.forward` checks for the first unused month without retuning.

## Sources and limits

Contains public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). Source and definitions are provided by the [Single Online Home National Digital Team](https://data.police.uk/about/). This dataset covers a subset of police forces in England and Wales, including records labelled British Transport Police. A count of 42 force identifiers over the entire period does not mean each month covers 42 forces. The final month has 28 files.

The original files matched the [January 2026 archive](https://policeuk-data.s3.amazonaws.com/archive/2026-01.zip) by filename and CRC. The nine additional months come from the [October 2026 archive](https://policeuk-data.s3.amazonaws.com/archive/2026-10.zip). These links are large archives. Use the downloader for selective retrieval. The map uses [police.uk force boundaries](https://data.police.uk/data/boundaries/), simplified locally for display. It shows reporting coverage only. British Transport Police has no single regional polygon here.

See [Methods and limitations](docs/methods.md) for the release-delay assumption, evaluation dates, data quality, selection criteria and uncertainty.
