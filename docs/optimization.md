# Can external data improve accuracy?

**The new blend did not improve accuracy.** On 296,209 known outcomes, it made 118 fewer correct classifications than the matched LightGBM baseline. Both paired intervals include zero. The original calibrated ensemble remains the main benchmark. This separate study measures how external information changes ranking, recall and probability error.

| Method | Accuracy | Recall | ROC-AUC | Average precision | Brier |
|---|---:|---:|---:|---:|---:|
| Always no further action | 69.50% | 0% | 0.5000 | 0.3050 | 0.21251 |
| Matched context model | 69.67% | 2.47% | 0.6167 | 0.4023 | 0.20422 |
| Calendar | 69.66% | 2.52% | 0.6174 | 0.4030 | 0.20415 |
| District + calendar | 69.66% | 4.07% | 0.6189 | 0.4047 | 0.20386 |
| District + census + calendar | 69.64% | 3.96% | 0.6186 | 0.4045 | 0.20389 |
| Bayesian search candidate | 69.64% | 4.07% | 0.6194 | 0.4053 | 0.20381 |
| Development choice, cutoff 0.495 | 69.63% | 4.39% | 0.6187 | 0.4046 | 0.20387 |

The estimated accuracy change is −0.040 percentage points. Paired 95% bootstrap intervals are −0.083 to +0.007 points by month and −0.111 to +0.006 by force. The sample overlaps the previous benchmark's evaluated period. Treat these as repeated comparisons. A later, untouched police release is needed for independent confirmation.

## Public sources and integrity

* [ONS Census 2021 population density, TS006 v4](https://www.ons.gov.uk/datasets/TS006/editions/2021/versions/4) and [household deprivation, TS011 v4](https://www.ons.gov.uk/datasets/TS011/editions/2021/versions/4) were released by 28 March 2023. Use records from April 2023 onwards. The district measure is the share of households deprived in two or more dimensions. It cannot establish anything about a specific household.
* [ONS December 2021 district boundaries](https://services1.arcgis.com/ESMARspQHYMw9BZ9/arcgis/rest/services/Local_Authority_Districts_December_2021_UK_BGC_2022/FeatureServer/0) map anonymised coordinates to 331 broad areas. A unique within-polygon match was possible for 250,309 of 296,209 evaluation rows. Ambiguous and missing matches stay unknown. Precise coordinates are discarded. This is a retrospective audit of published context, whose operational availability has not been established. Reporting quality, missingness and geographic proxies can affect comparisons. No person-level outputs are provided.
* [GOV.UK bank holidays](https://www.gov.uk/bank-holidays) supply holiday and eve indicators for England and Wales. The date features include a seasonal daylight approximation, not recorded weather.
* [Police archive](https://data.police.uk/data/archive/) releases are checked for publication before each validation window. Existing files are reused only after comparing uncompressed size and CRC with the matching vintage. Changed files are recovered from the earlier archive and local content hashes checked. The publication check uses the archive object's last-modified timestamp as an upper bound. See [comparison details](../reports/optimization/comparison.json) for dates and source fingerprints.

Contains public sector information licensed under the Open Government Licence v3.0. Contains National Statistics and Ordnance Survey data © Crown copyright and database right 2021.

## How selection works

1. Use the January 2025 archive for fitting and calibration before July–August 2025 and the June 2025 archive before September–November 2025. Outcomes for those development periods come from the November archive. The three most recent months of each fitting snapshot are reserved for Platt calibration and threshold choice.
2. Compare 12 LightGBM configurations on a fixed training subsample and the first development window using five Sobol designs and seven Gaussian-process expected-improvement steps. Optimise accuracy minus 0.25 times Brier plus 0.05 times average precision. Evaluate the tuned candidate and four fixed models at full scale. Compare individual models, pairwise blends at three weights, and a uniform blend. Compare the 0.5 threshold and a calibration-only grid. Select by mean development accuracy with probability error, ranking and recall guardrails. These windows are for tuning.
3. Freeze 75% census model and 25% district model. Refit on the November 2025 archive published 5 January 2026. Freeze all weights, thresholds and calibration before scoring February through October 2026. No outcome histories, contemporaneous outcome-linked fields, personal characteristics or target encodings enter this study. It uses a different training snapshot from the original rolling benchmark.
4. As a separate aggregate target, compare previously recorded arrest shares at force-month level. The frozen six-month rate reduced MAE from 3.12 to 2.80 percentage points versus the seasonal rate on 245 force-months with common coverage. No individual arrest prediction is made.

## Rebuild

Run after the [main data setup](../README.md). The public input fetches need internet access. Caches remain local. Preserve the selection file before confirmation.

```powershell
python -m search_audit.vintages
python -m search_audit.context_sources
python -m search_audit.context_data
python -m search_audit.optimize
python -m search_audit.confirm
```

[Full development search](../reports/optimization/selection.json) · [Fixed comparison](../reports/optimization/comparison.json)
