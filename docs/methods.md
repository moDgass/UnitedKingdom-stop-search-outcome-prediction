# Measurement, validation and limitations

## Data contract

The input unit is a published row in a monthly force CSV. The [ingestion module](../search_audit/data.py) checks the file path, schema, row width, timestamp and outcome vocabulary. It fails on unrecognised labels, unreadable files, duplicate file names and unexpected schema changes. A force missing a file is distinguished from a zero count. There is no complete national sampling frame.

The outcome vocabulary maps `A no further action disposal` to zero. Arrest, community resolution, summons or charge by post, penalty notice, caution and khat or cannabis warning map to one. Blanks contribute to coverage diagnostics and never to targets. Exact repeats are counted across all fields within each file. All 79,798 repeat rows are retained in the main accounting because identical published records can refer to distinct searches. The sensitivity run excludes repeats before fitting and scoring.

Timestamps require a UTC offset. Convert to Europe/London for hour and weekday. The published file month is the split and reporting unit. There are 334 rows whose local date crossed the recorded month boundary. These are retained only if the timestamp as supplied belongs to the file month. The earlier review used the timestamp month, so minor differences are expected.

The local event cache is keyed by file names, content hashes and the parser source. Nominal text values receive stable IDs in file order, without learning ranking, frequencies or target means. One-hot vocabularies and tree category bins are fitted only within each training fold. New one-hot categories are ignored, and unknown tree categories follow the estimator's missing-value handling. No saved classifier or individual probability is exposed.

## Feature and timing rules

The context features are force, type, legislation, object sought, weekday, local hour and file month of year. They are recorded context. Real-time availability is unverified. The model excludes coordinates, ethnicity, gender, age, clothing removal, operational indicators and the outcome link. Officer-defined ethnicity appears only in aggregate error audits. Excluding these variables cannot remove all proxies or establish fairness.

The calendar variant adds shifted and cyclic hour, evening weekday and a Friday/Saturday evening indicator. The history variant adds smoothed long-term and recent force and force-object rates, plus object and force-type histories. Recent means three available months. Smoothing uses a pooled earlier rate, with 80–150 prior observations depending on grouping. At target month t, the latest eligible outcome is t−3. For example, October can use July. This is a conservative modelling assumption, not an observed release calendar. Historical files may include revisions.

The historical rates are recomputed as new months become eligible. This is a rolling evaluation with fixed model weights. In later extension months the algorithm may use outcomes from earlier extension months after the lag. No target-month observation feeds its own forecast. Only a separate historical diagnostic intentionally adds the linked field.

## Model protocol

| Evaluation months | Fit through | Probability calibration and threshold selection | Excluded before evaluation |
|---|---|---|---|
| Oct 2024 – Jan 2025 | Apr 2024 | May – Jul 2024 | Aug – Sep 2024 |
| Apr – Jul 2025 | Oct 2024 | Nov 2024 – Jan 2025 | Feb – Mar 2025 |
| Oct 2025 – Jan 2026 | Apr 2025 | May – Jul 2025 | Aug – Sep 2025 |
| Feb – Oct 2026 | Aug 2025 | Sep – Nov 2025 | Dec 2025 – Jan 2026 |

Training always starts in February 2023. The new-period fit, calibration and evaluation counts are 1,219,653, 109,937 and 296,209. The two omitted months account for the difference from the total known outcomes.

Compare constant prevalence, a smoothed force-object lookup, histogram gradient boosting, the calendar and history variants, regularised logistic regression and CatBoost. CatBoost uses one-hot categoricals. The blend averages the raw probabilities of the three histogram variants. Calibration fits a logistic transformation of clipped logits on the calibration partition. A nonpositive fitted slope stops the run. Probability direction is never reversed to make a result look better.

The selection rule averages folds equally. Eligible variants reduce mean Brier, maintain or improve mean average precision and meet both conditions jointly in at least two folds. The smallest eligible mean Brier wins. Otherwise the context model remains. F1-based thresholds are secondary diagnostics. The selected model and comparator outputs are preserved in [metrics.json](../reports/metrics.json).

For transfer testing, exclude Metropolitan, Kent, Cambridgeshire and South Wales from both fitting and calibration, then evaluate only those four in the last development window. The context model's ROC-AUC was 0.5779. This separate experiment compares the constant, context and no-force variants without target-history inputs. It does not establish that the full ensemble transfers to new forces.

## Uncertainty and visibility

For the selected model versus context, the paired, row-weighted Brier change is −0.000918. Resampling whole forces 2,000 times gives a 95% percentile interval of −0.001638 to −0.000443. Resampling months separately gives −0.001021 to −0.000826. These are descriptive sensitivity checks. Nine months are a small sample, and neither resampling unit covers every dependency. Full per-period and per-force differences are in `extension.month` and `extension.force`.

The report suppresses monthly rates and model breakdowns with fewer than 100 known outcomes. Monthly file totals are shown only at 100 or more rows. It flags missingness and exact repeats at 10% or above, small samples and reportable single-class cells. Wilson intervals describe the observed share conditional on known outcomes. Missing data, selection and dependent observations limit their interpretation. Aggregate error differences between groups are descriptive. The source files provide no comparison population of unsearched individuals.

## Monthly forecast

Forecast each force separately when the same month last year and the latest available month both have reportable rates and at least four of the six latest available monthly rates exist. Compare only target months with at least 100 known outcomes for scoring. The six-month rate pools known records. The blend weights that rate at 65%, the most recent eligible rate at 25% and the seasonal reference at 10%. The lowest mean absolute error across 875 development force-months selected the blend. The extension evaluates all four on the same 239 force-months. November projections are illustrative and remain unevaluated.

## Reproduction and legacy cloud work

The source manifest records SHA-256 checksums. The selective downloader validates each ZIP member against the archive directory. The small boundary asset can be regenerated with `python build_boundaries.py` from the public KML archive. The stored boundary source checksum identifies the snapshot. Force geometries are simplified approximations.

The historical notebook searched for the latest SageMaker job. The replacement runs locally. [The optional cloud verifier](../search_audit/cloud.py) accepts a trusted training-time manifest, an explicitly configured client, the feature order, label mapping and local artifact path. It requires exact job name, ARN, completed status, S3 URI and artifact checksum. The old model lacks a verified manifest, so it has not been reused. No cloud training, upload, endpoint or credential is part of this workflow.
