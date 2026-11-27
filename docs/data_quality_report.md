# Data Quality Report

**Owner:** M1 — Data & Baselines · **Version:** v0.4 (01/11/2026)
**Scripts:** `scripts/build_source_catalog.py`, `scripts/qa_quick_checks.py`, `scripts/qa_weather_checks.py`, `src/data/merge_data.py`
**Inputs:** Raw files listed in `data/README.md` (hashes verified)

Each finding follows **Observation → Evidence → Explanation → Decision / Impact**.

## Summary

| ID | Issue | Severity | Affects |
|---|---|---|---|
| QA-01 | `train.csv` lacks four December 25 dates | High | M1 (joins, lags, Seasonal Naive), M3 |
| QA-02 | Eight stores opened late; `transactions.csv` lacks 7,448 store-days | High | M2, M3, M4 |
| QA-03 | `oil.csv` has no weekends and has 43 missing values | Low | M2 (if used as a control) |
| QA-04 | `test.csv` has no labels | Low | Entire team |
| QA-05 | January 1 has rows but sales are almost entirely zero | Medium | M1 (baseline), M2, M3 |
| QA-06 | All 22 cities match between `stores.csv` and the coordinate file | Pass | Entire team |
| QA-07 | Salinas and Libertad share an ERA5 grid cell | Medium | M2 (inference), M3 |
| QA-08 | Some coastal cities receive a grid cell other than the nearest one | Low | Limitations note |
| QA-09 | `wind_speed_10m_max` has implausible values (up to 783 km/h) | **High** | M3 (M5), M2 |
| QA-10 | Other weather variables fall within plausible ranges | Pass | M2, M3, M4 |
| QA-11 | Long mid-series store closures; stores 18 and 25 affect F1 and F2 | **High** | M1, M3, M4 (scoring) |

## Initial findings (27 October)

### QA-01. `train.csv` lacks four calendar dates

- **Observation:** The period 2013-01-01 through 2017-08-15 contains 1,688 calendar dates, but `train.csv` contains only 1,684.
- **Evidence:** The missing dates are 2013-12-25, 2014-12-25, 2015-12-25, and 2016-12-25. Every recorded date has all 1,782 rows (54 stores × 33 families), with no duplicate `(date, store_nbr, family)` keys. The product 1,684 × 1,782 = 3,000,888 matches the file's row count.
- **Explanation:** The entire chain was closed on Christmas Day, so the source data contain no rows for those dates.
- **Decision / Impact:**
  - Do not insert `sales = 0` rows for these dates. A closure is not zero demand.
  - Use the sales table as the left side when joining weather, which covers all 1,688 dates. December 25 will therefore not appear in the curated table.
  - Compute Seasonal Naive (t−7) and lags 7/14/28 by **calendar date** (for example, `date − 7 days`), not by the seventh preceding row. Row shifts would displace every value after December 25 by one day.
  - When t−7 falls on December 25, no forecast value is available; the fallback rule will be finalized with M3.

### QA-02. Late-opening stores and missing transactions

- **Observation:** Some stores have continuous zero sales at the start of the series because they had not opened. `transactions.csv` has fewer rows than the full store × date grid.
- **Evidence:** The initial script reported 53 stores whose first sale occurred after 2013-01-01. However, 45 began on 2013-01-02 solely because January 1 was a closure day (see QA-05). Only **eight stores genuinely opened late**:

  | Store | First sale date |
  |---|---|
  | 36 | 2013-05-09 |
  | 53 | 2014-05-29 |
  | 20 | 2015-02-13 |
  | 29 | 2015-03-20 |
  | 21 | 2015-07-24 |
  | 42 | 2015-08-21 |
  | 22 | 2015-10-09 |
  | 52 | 2017-04-20 |

  `transactions.csv` has 83,488 rows, compared with 54 stores × 1,684 dates = 90,936 in the full grid: 7,448 store-days are absent.
- **Explanation:** `train.csv` includes every store × family × date combination, including periods before a store opened, and fills sales with zero. In contrast, `transactions.csv` records only dates with transactions. Most missing store-days precede the opening of the eight stores above; the remainder may include temporary closures and had not yet been checked at this stage.
- **Decision / Impact:**
  - Set `store_active = 0` for every date before a store's first sale. Those rows are not observations of zero demand.
  - M2 excludes `store_active = 0` rows from panel regressions; M3 and M4 exclude them from training and testing to avoid distorting MAE.
  - Store 52 has only about four months of data, leaving little history for lag 28 and rolling features. M3 should account for this when defining folds.
  - The automatically printed count of 53 requires contextual review before interpretation.

### QA-03. `oil.csv` has no weekends and contains missing values

- **Observation:** Oil prices are available only on market trading days.
- **Evidence:** There are 1,218 rows over 2013-01-01 through 2017-08-31; none fall on Saturday or Sunday, and 43 `dcoilwtico` values are missing.
- **Explanation:** WTI prices are quoted only on market business days; market holidays have no price.
- **Decision / Impact:** This is an optional control variable. If used, fill only from the most recent **earlier** price (forward fill), never from a later date, to avoid future-information leakage. It is excluded from curated v1 by default.

### QA-04. `test.csv` has no labels

- **Observation:** `test.csv` contains 28,512 rows (1,782 store-family combinations × 16 dates, 2017-08-16 through 2017-08-31) but no `sales` column.
- **Evidence:** Its columns are `id, date, store_nbr, family, onpromotion`; `sample_submission.csv` also has 28,512 rows.
- **Explanation:** This is the Kaggle submission set; true labels are withheld.
- **Decision / Impact:** Do not use it as the evaluation set. All out-of-sample evaluation uses time-based folds inside `train.csv` (M3 to finalize the folds before 04/11).

### QA-05. January 1 has rows but almost no sales

- **Observation:** Unlike December 25, which has no rows, 2013-01-01 has all 1,782 rows, but nearly all sales are zero.
- **Evidence:** At the store-total level, only store 25 has positive sales on 2013-01-01; 45 stores have their first sale on 2013-01-02.
- **Explanation:** Nearly the entire chain was closed for New Year's Day.
- **Decision / Impact:**
  - Flag the chain-wide holiday; do not interpret its zero sales as actual zero demand.
  - Seasonal Naive for January 8 will take the January 1 value of zero and produce a large error. Report this effect separately when comparing baselines.
  - January 1 in 2014–2017 had not yet been checked at this stage (see the later curated-v1 findings).

## Weather data findings (27 October)

**Shared structure:** The 22 files have the same 16 columns: `city, state, date, precipitation_sum, temperature_2m_max, temperature_2m_mean, relative_humidity_2m_mean, sunshine_duration, wind_speed_10m_max, cloud_cover_mean, source_model, requested_latitude, requested_longitude, grid_latitude, grid_longitude, sunshine_hours`. Each file covers 1,688 dates, for a total of 37,136 rows = 22 × 1,688. `source_model = ERA5`. Each file stores both requested coordinates and returned grid-cell coordinates, so the grid metadata required by the Proposal are available.

### QA-06. City mapping matches completely

- **Observation:** All 22 cities in `stores.csv` have exactly one coordinate row, and province names match.
- **Evidence:** An outer join on `city` yields 22/22 `both` rows, no city present in only one file, and no province mismatch. Quito has the most stores (18), followed by Guayaquil (8).
- **Explanation:** The coordinate file was generated from the `stores.csv` city list.
- **Decision / Impact:**
  - Joining weather on `(city, date)` is a safe many-to-one join.
  - `stores.csv` assigns Libertad to **Guayas**, while coordinates (-2.233, -80.910) place La Libertad in today's Santa Elena province (separated from Guayas in 2007). This is Favorita's province label, not a join error. If M2 groups by region or province, note that Libertad is geographically adjacent to Salinas.
  - The five `EXTERNAL_COORDINATE` cities (Ambato, Playas, Puyo, Quevedo, Riobamba) each receive a grid cell near the requested coordinates, and province names match. Their external coordinate sources still need to be recorded in `data/README.md`.

### QA-07. Salinas and Libertad share an ERA5 grid cell

- **Observation:** The cities are approximately 0.045° apart (about 5 km) and receive the same grid cell (-2.25, -80.75).
- **Evidence:** This is the only pair less than 0.25° apart. City-level wind summaries match (median 15.2 and maximum 42.0 km/h in both). Their `temperature_2m_max` series are not completely identical, however.
- **Explanation:** Both cities lie within one ERA5 cell (~0.25° ≈ 28 km). The small temperature differences may result from Open-Meteo's elevation adjustment at the requested coordinates; this has not been verified.
- **Decision / Impact:** Treat weather for Salinas and Libertad as **non-independent**. M2 should not count them as separate weather clusters when computing clustered standard errors; M3 should note this in city-level reporting. The effective number of weather clusters is 21, not 22.

### QA-08. Returned grid cells are not always the nearest cells

- **Observation:** Some coastal cities receive grid cells farther away than simple coordinate rounding would imply.
- **Evidence:** Esmeraldas requests longitude -79.654 but receives -79.50 (simple rounding suggests -79.75). Libertad requests -80.910 but receives -80.75 (nearest by rounding: -81.00). Playas requests latitude -2.638 but receives -2.50 (nearest by rounding: -2.75).
- **Explanation:** Open-Meteo may select a land grid cell instead of an offshore cell for coastal coordinates; this needs confirmation against the API documentation.
- **Decision / Impact:** Do not change the data. State as a limitation that city weather represents an approximately 28 km grid cell, not an in-store measurement.

### QA-09. `wind_speed_10m_max` has implausible values

- **Observation:** Some wind speeds exceed physically plausible values for the region.
- **Evidence:**
  - The 99th percentile is only 20.9 km/h, but the maximum is **783.1 km/h**. Eleven rows exceed 100 km/h.
  - On **2014-04-26**, extreme values occur simultaneously in five neighboring cities: Babahoyo 783.1, Daule 460.6, Guaranda 402.5, Quevedo 310.7, and Guayaquil 222.4 km/h.
  - Babahoyo and Daule also have values of 110–154 km/h on 2013-01-14 and 2014-02-25. Ambato (104.4) and Riobamba (101.2) exceed the threshold as well.
- **Explanation:** 783 km/h exceeds even the strongest storms. Simultaneous extremes in neighboring cities indicate a spatially correlated source/API data error rather than a genuine weather event.
- **Decision / Impact:**
  - As anticipated in the Proposal, wind is **not used** in M0–M4. The M5 wind/cloud configuration remains "QA not passed" and outside the primary scope by default.
  - Do not silently delete or winsorize values. If M5 is later run, flag rows above 100 km/h, cross-check against another source, and conduct sensitivity analyses with and without those rows.
  - M2 does not include wind in its primary regressions.

### QA-10. Other weather variables are within plausible ranges

- **Observation and evidence:**

  | Variable | Min | Median | Max | Assessment |
  |---|---:|---:|---:|---|
  | `precipitation_sum` (mm/day) | 0.0 | 2.5 | 202.8 | Nonnegative. The maximum is high but possible in coastal areas; inspect its city and date. |
  | `temperature_2m_max` (°C) | 13.0 | 26.4 | 36.8 | Plausible across mountain and coastal regions. |
  | `temperature_2m_mean` (°C) | 10.5 | 23.2 | 29.6 | Plausible. |
  | `relative_humidity_2m_mean` (%) | 35 | — | 99 | Within 0–100. |
  | `sunshine_duration` (seconds) | 0 | 36,191 | 43,597 | Maximum ≈ 12.1 hours, consistent with day length near the equator. |
  | `sunshine_hours` (hours) | 0 | 10.05 | 12.11 | Exactly `sunshine_duration / 3600`. |
  | `cloud_cover_mean` (%) | 3 | 87 | 100 | Within 0–100. |

- **Decision / Impact:** Rainfall and temperature (core M1–M3 ablation variables) pass QA. Humidity and sunshine (M4) pass range checks. Use **only one of** `sunshine_duration` and `sunshine_hours`, since they represent the same variable in different units; `sunshine_hours` is proposed.

## Findings after building curated v1 (27 October)

`curated_sales_weather.parquet` (3,000,888 rows × 35 columns) was built with `python scripts/run_pipeline.py --test`; all 12 checks in `tests/test_data_integrity.py` passed. The pipeline resolved two previously open questions:

- **January 1 closures recur across years (QA-05 update):** The share of stores with zero total store sales on January 1 is 98.1% in 2013, 2015, 2016, and 2017, and 96.3% in 2014. This recurring annual closure pattern is flagged by `store_zero_day`.
- **Missing transactions are fully accounted for (QA-02 update):** The 7,448 missing store-days comprise **6,729** before store opening and **719** when an active store has no transaction record.
- **Mid-series closures:** There are 601 store-days with zero total store sales while the store is active; 196 occur on January 1 and 405 are scattered temporary closures. All receive `store_zero_day = 1`.
- **Earthquake period:** Taken from "Terremoto Manabi" events in `holidays_events`, 2016-04-16 through 2016-05-16, and flagged as `is_earthquake_period`.
- **Wind:** 627 store-family-date rows have `wind_qa_flag = 1`, corresponding to the 11 city-dates in QA-09.

### QA-11. Long mid-series store closures (identified when folds were finalized, 01 November)

- **Observation:** Some stores that had opened (`store_active = 1`) have zero total store sales for many consecutive dates, so `store_active` alone does not exclude them.
- **Evidence:** The 405 closure store-days outside January 1 (see "Findings after building curated v1") include these episodes:

  | Store | Closure dates | Days | Fold overlap |
  |---|---|---:|---|
  | 30 | 2013-07-08 – 2013-07-30 | 23 | Training only |
  | 24 | 2014-04-14 – 2014-07-23 | 101 | Training only |
  | 14 | 2014-08-04 – 2014-09-10 | 38 | Training only |
  | 12 | 2015-03-30 – 2015-05-28 | 60 | Training only |
  | **18** | **2016-08-15 – 2016-12-02** | **110** | **F1 and F2 validation and test** |
  | **25** | **2016-08-22 – 2016-10-26** | **66** | **F1 and F2 validation and test** |
  | 43 | 2016-11-14 – 2016-11-17 | 4 | F2 validation and test |
  | 1, 17 | Isolated 1–2-day episodes (2015, 2016) | 3 | Training only |

- **Explanation:** These are temporary closures; the source data do not record the reason. Zero sales during closure do not imply zero demand.
- **Decision / Impact (agreed with M3; `configs/ablation_M0_M5.yaml` → `scoring_exclusions`):**
  - Exclude `store_zero_day = 1` rows from every model's training set (19,833 rows for F4 training, including January 1 dates), but retain them in the table to compute calendar-based lags.
  - Do not score `store_zero_day = 1` rows. Following a closure lasting at least seven days, also do not score the first 28 days after reopening, because the longest lag (28 days) still points into the closure period. Store 43's four-day closure excludes only the closure dates.
  - Rows excluded from scoring (validation / test): F1 891 / 1,848; F2 1,254 + 627 / 693 + 627; F3 and F4: 0. The rule is implemented through `score_mask` in `model_features.parquet` and checked in `tests/test_lag_features.py`.
  - Remaining limitation: Training still includes rows immediately after reopening even if their lags point into a closure; the 28-day rule applies only to scoring. A sensitivity check could be run if time permits.

## Open items

- [ ] Identify the city and date of the 202.8 mm rainfall maximum, and check whether extreme rainfall dates cluster in the 2016 El Niño season.
- [ ] Check whether `precipitation_sum` is identical for Salinas and Libertad (to confirm QA-07).
- [ ] Record external coordinate sources for the five `EXTERNAL_COORDINATE` cities in `data/README.md`.
- [ ] Finalize with M3 the Seasonal Naive fallback when t−7 falls on December 25 or a `store_zero_day`.
