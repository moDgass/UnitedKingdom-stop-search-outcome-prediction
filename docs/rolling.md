# Rolling classification study

## Question and prediction time

How often can the recorded context of a search distinguish a later recorded action from no further action? This is a retrospective study of searches that happened. It does not predict guilt, assess whether a search was justified or support choosing whom to search. The binary target and missing-label rule are unchanged from the [main analysis](methods.md).

Treat the search type, stated statutory power, object sought, broad area and start time as context. The public CSV is published after the event. It does not contain field-by-field entry times, so availability at the instant of a search cannot be guaranteed. The [public schema](https://data.police.uk/docs/method/stops-street/) gives no separate standardised description of the initial grounds. The study does not infer one from text written after the event.

A search contributes its own context when scored. Other searches can inform the fitted model only through a historical archive available **before the start of the scoring month**. The archive object's last-modified date is a conservative upper bound on its publication date. A later re-upload makes the rule more restrictive. Some published records may have been revised. No features are calculated from other searches in the scoring batch.

## Development and replay

| Purpose | Scoring months | Archive months used for training and calibration, in order |
|---|---|---|
| Selection | Jul–Nov 2025 | Apr, May, Jun, Jul, Aug 2025 |
| Replay | Feb, Mar–Apr, May–Jun 2026 | Nov 2025, Jan 2026, Mar 2026 |
| Replay | Jul, Aug, Sep, Oct 2026 | Apr, May, Jun, Aug 2026 |

For example, the March 2026 archive was available by 29 April. It can inform May and June. The April archive was available by 3 June and cannot inform any part of June in this protocol. The last three months in each available snapshot are reserved for calibration. Earlier known outcomes form the fit partition. Newer archives can drop older months as their coverage rolls forward. When some earlier evaluation labels become publicly available, they may enter subsequent fits. No current or future evaluation label enters its own prediction.

Development labels come from the November 2025 archive, available by 5 January 2026. The weights and decision threshold are fixed using these five development months. The [selection file](../reports/rolling/development.json) records the scoring rule, candidates, data identities and selected settings. The replay command recomputes the choice from development predictions and checks source fingerprints before running.

The February–October 2026 records from the October archive have been examined in earlier studies. This is a repeated chronological comparison. It is **not an independent test** of the research decisions that motivated these experiments. Use a later, untouched release for independent confirmation.

## What the earlier months selected

The five development months contained 203,003 searches. Of these, 177,627 had a recorded outcome. The experiment compared 27 individual models and 1,053 blends at 21 thresholds. Of 22,680 configurations, 7,366 met the guardrails. The selected blend improved on rolling context in all five months, with 194 more correct classifications across the development period.

| Development model | Threshold | Accuracy | Recall | Brier score |
|---|---:|---:|---:|---:|
| Rolling context | 0.500 | 68.963% | 1.69% | 0.20704 |
| Omit hour | 0.500 | 68.943% | 1.28% | 0.20749 |
| Mask unreliable midnight times | 0.500 | 68.978% | 1.75% | 0.20700 |
| Hierarchical rates with six-month decay and strength 240 | 0.500 | 69.013% | 2.26% | 0.20664 |
| Rolling area model, global calibration | 0.500 | 69.013% | 3.35% | 0.20651 |
| Rolling area model, force calibration | 0.500 | 68.997% | 4.46% | 0.20638 |
| Rolling area model, six-month decay and force calibration | 0.500 | 68.995% | 4.33% | 0.20629 |
| **Selected blend** | **0.525** | **69.072%** | **2.33%** | **0.20624** |

The blend gives equal weight to the two force-calibrated area models in the table. Both use penalty 150. Selection favoured accuracy. The two components individually have higher recall at a lower cutoff. These are development scores. The corresponding replay metrics below use different dates and a different outcome mix.

## What happened on the nine later months

Out of 306,197 searches, 296,209 had a recorded outcome. The selected model achieved 69.602% accuracy and 3.04% recall. The [original blend](../reports/metrics.json) achieved 69.676% accuracy and 2.30% recall. The original remains the primary accuracy benchmark.

| Comparison with original blend | Change in correct decisions | Accuracy change in percentage points | 95% interval by month | 95% interval by force |
|---|---:|---:|---:|---:|
| Selected blend | −221 | −0.075 | −0.261 to +0.073 | −0.233 to +0.011 |
| Hierarchical with six-month decay, exploratory | +124 | +0.042 | −0.109 to +0.213 | −0.095 to +0.156 |

The selected blend improved ROC-AUC from 0.6209 to 0.6304, average precision from 0.4049 to 0.4115 and Brier score from 0.20353 to 0.20243. The number of forces with no predicted actions fell from 20 to 11 out of 37. The number with an absolute gap of over five percentage points between predicted and observed rates fell from 11 to 3. Better probability estimates did not translate into higher classification accuracy.

The strongest observed individual accuracy was 69.718% for `decay240` at 0.50. Its rate estimates put more weight on recent searches, using 240 observations' worth of smoothing towards each parent rate. It identified 3,683 of 90,333 actions, with 3,047 false positives and 4.08% recall. It beat the original blend in four of nine months. It was identified by inspecting 27 component results on the replay. Neither interval accounts for that selection, and both include zero. The next-month check therefore records it separately as a challenger.

| Scoring subset | Known outcomes | Always no further action | Selected | Exploratory |
|---|---:|---:|---:|---:|
| All | 296,209 | 69.504% | 69.602% | 69.718% |
| Excluding exact repeats | 281,122 | 68.913% | 69.006% | 69.132% |
| Force-months with under 10% missing outcomes | 286,572 | 69.878% | 69.876% | 70.000% |

Each row changes the sample and its outcome mix. Compare models within a row. The selected model made six fewer correct decisions than the majority rule on the lower-missingness subset. Even the strongest exploratory accuracy corresponds to missing over 95% of recorded actions.

## What changed

- **Global and force calibration.** Fit a global logistic calibration curve on held-back months. Compare a global curve alone with a separate intercept per force, shrinking those intercepts towards zero with penalties of 20 and 150. Fewer than 100 calibration observations or a previously unseen force trigger the global fallback. One candidate uses just the last month with a penalty of 75.
- **Fixed and rolling models.** Compare the same area model frozen at the first release of each period with one refitted as each eligible release becomes available. Compare uniform fit weights with weights that halve every six months. No future release is used to establish a recording pattern.
- **Clock quality.** Some forces supply dates without reliable times. Flag a force when at least 5% of at least 100 fitting rows are at midnight in source or local time. Compare using the reported hour, dropping the hour entirely, and masking hour-dependent fields at suspicious midnight times. The mask is a diagnostic heuristic. Genuine midnight searches can be affected.
- **Hierarchical estimates.** Start with the pooled training action rate. Update at force, force × object, force × object × legislation × type, and finally the same combination within district. At each step use (positive weight + strength × parent rate) / (total weight + strength). Unseen combinations inherit their parent. Compare strengths 15, 60 and 240 with and without six-month decay and force calibration. These are separate models scored on later rows. No training observation is supplied its own target as an input.
- **Pre-existing context.** Add weekday and time cycles, weekend nights, holiday and eve indicators, and a daylight proxy using solar declination, civil time corrected to UTC and district-centre coordinates. Unmatched locations use a common reference point for daylight. No street coordinates are retained. Use district, population density, household deprivation and the share of households in flats, maisonettes or apartments. This last measure uses categories 4–7 in [ONS Census 2021 TS044 v2](https://www.ons.gov.uk/datasets/TS044/editions/2021/versions/2), released in January 2023. The existing [public inputs](optimization.md) and TS044 predate the first training month of April 2023. Census characteristics describe areas and cannot establish characteristics of an individual. Geography can still act as a proxy.
- **Temporal selection.** Compare each model alone and all two-model blends at 25%, 50% and 75% weight. Test 21 cutoffs from 0.45 to 0.55. Require at least the rolling context model's pooled recall, mean squared probability error no more than 0.0001 worse, and accuracy at least as high in a majority of development months. Maximise mean monthly accuracy, then pooled accuracy, then prefer lower probability error, a threshold closer to 0.50 and fewer components. The scores on the selection period are optimistic because they were used for tuning.

## Leakage checks and uncertainty

Each tree uses an explicit feature list and learns category vocabularies only on fit rows. No result, outcome link, clothing-removal field, operation flag, demographic characteristic, repeat flag, missing-outcome indicator, file position or future count is an input. Blanks are excluded from fit and calibration. Score every later row before filtering out unknown outcomes for evaluation. Tests change labels and append later rows to verify invariance. Exact repeats and high missingness are evaluated as sensitivity subsets after scoring, never used to tune the predictor.

The [replay evidence](../reports/rolling/replay.json) includes publication dates, source hashes, coverage, component scores, per-month and per-force results and comparisons on identical rows. The historical benchmark is the original selected blend. Its existing delayed-history assumptions differ from this study's release checks, so the rolling context model is also shown as a matched control. Bootstrap whole months and whole forces separately, 4,000 times each. The difference between counts of correct decisions within each cluster gives a paired comparison without storing old individual predictions. Nine months are few clusters. An interval spanning zero leaves the direction uncertain.

## Reproduce

From the repository root, install the [requirements](../requirements.txt) and run the following. If the original files and public context cache are verified locally, the first two download steps can be skipped.

```shell
python fetch_update.py --all
python -m search_audit.context_sources
python -m search_audit.vintages --rolling
python -m search_audit.rolling_data
python -m search_audit.rolling_fit
python -m search_audit.rolling
python -m search_audit.rolling_fit --replay
python -m search_audit.rolling --evaluate
python -m pytest -q
```

The downloader checks archive member length and CRC, recovers changed files, and verifies local SHA-256 hashes. Intermediate event data and temporary prediction arrays stay in the ignored `.cache` directory. The final command for evaluation checks the main analysis fingerprint and renders the updated aggregate dashboard. Rerunning the experiment on a new archive requires registering its dates and building a separate evaluation sample.

### First unused month

`python -m search_audit.forward` checks for the November 2026 police archive. It returns without a score when the new archive is unavailable. Once available, it downloads only that month's search CSVs, checks the development choice and keeps the decision thresholds fixed. It compares the selected blend at 0.525, the hierarchical challenger at 0.50, rolling context at 0.50 and the majority rule. It uses the August archive available by 30 September for training. The September archive was published on 5 November, after the scoring month began. The new outcomes are withheld from the prediction function. The command writes aggregate results to `.cache/rolling/confirmation-2026-11.json` and leaves both previous reports intact. This one-month test should be interpreted alongside coverage and uncertainty.

Contains public sector information licensed under the [Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). Contains National Statistics and Ordnance Survey data © Crown copyright and database right 2021. See [data.police.uk](https://data.police.uk/about/) and the [source register](optimization.md).
