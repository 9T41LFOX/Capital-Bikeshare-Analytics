# Data Dictionary and Data Classification

Primary reference: the supplied `Readme.txt` (Fanaee-T & Gama, 2013). Where this project deviates from or
clarifies the Readme, the deviation is stated explicitly.

## 1. Data classification

| Dimension | Classification | Reason |
|---|---|---|
| Structure | Structured, tabular | Fixed columns, one row per day (`day.csv`) or per hour (`hour.csv`) |
| Origin | Secondary, publicly available, external to the (hypothetical) operator | Compiled from the public Capital Bikeshare system data; weather attached from an external weather source (freemeteo.com, per the Readme) |
| Variable types | Numerical (counts, normalised weather), categorical (season, weather situation, holiday, working day), temporal (date, hour, weekday) | See dictionary below |
| Level of aggregation | Aggregated rental counts | Counts of rentals per hour/day; no trip, station, bike or customer records |
| Time characteristics | Historical time series, daily and hourly | 2011-01-01 to 2012-12-31 |

## 2. The two files

| | `day.csv` | `hour.csv` |
|---|---|---|
| Granularity | One row per calendar day | One row per hour **that has a record** |
| Rows x columns | 731 x 16 | 17,379 x 17 |
| Extra column | - | `hr` (0-23) |
| Completeness | Complete calendar | **Not complete**: 165 of 17,544 possible slots are absent (see `DATA_QUALITY_REPORT.md`) |
| Used for | Daily time-series forecasting, daily KPIs, daily statistical tests | Hourly regression, hourly demand patterns, peak-hour KPI |

## 3. Original variables

| Variable | Definition (Readme) | Type | Role in this project |
|---|---|---|---|
| `instant` | Record index | Integer | Identifier only; never a model feature |
| `dteday` | Date | Date | Time index, calendar features |
| `season` | 1-4 | Categorical | Predictor. **Readme labels (1 springer, 2 summer, 3 fall, 4 winter) contradict the dates**: code 1 = Dec 21-Mar 20, 2 = Mar 21-Jun 20, 3 = Jun 21-Sep 22, 4 = Sep 23-Dec 20 (validated on every row). Codes are unchanged; this project labels them Winter, Spring, Summer, Fall |
| `yr` | 0 = 2011, 1 = 2012 | Categorical | Predictor (proxy for system growth; see limitations) |
| `mnth` | 1-12 | Categorical | Predictor |
| `hr` | 0-23 (hourly file only) | Categorical/cyclic | Predictor |
| `holiday` | Public holiday flag (DC government schedule) | Binary | Predictor |
| `weekday` | Day of week; **0 = Sunday ... 6 = Saturday** (validated on every row; the Readme does not state the origin) | Categorical | Predictor |
| `workingday` | 1 if neither weekend nor holiday | Binary | Predictor |
| `weathersit` | 1 clear/few clouds; 2 mist/cloudy; 3 light snow or light rain/thunderstorm; 4 heavy rain/ice/snow/fog | Ordinal | Predictor. Code 4 occurs in only 3 hourly rows and no daily rows |
| `temp` | Temperature, **normalised** (divided by 41); Celsius | Float | Predictor. Physical value = `temp` x 41 |
| `atemp` | "Feels-like" temperature, normalised (divided by 50) | Float | Highly collinear with `temp` (r about 0.99); candidate to drop from models |
| `hum` | Humidity, normalised (divided by 100) | Float | Predictor. Physical value = `hum` x 100 (%) |
| `windspeed` | Wind speed, normalised (divided by 67) | Float | Predictor. The Readme gives no unit, so converted values are labelled `windspeed_x67` without a unit |
| `casual` | Count of casual-user rentals | Integer | Descriptive analysis only. **Excluded as a predictor of `cnt`** (leakage) |
| `registered` | Count of registered-user rentals | Integer | Same |
| `cnt` | Total rentals = `casual` + `registered` | Integer | **Target variable** (regression and forecasting) |

Counts are rental *transactions*, not unique customers.

## 4. Derived variables (added in `data/processed/*_clean.csv`; originals are untouched)

| Variable | Definition |
|---|---|
| `year` | 2011 + `yr` |
| `season_label`, `weekday_label`, `weather_label` | Text labels for the codes above |
| `is_weekend` | 1 if `weekday` is Sunday or Saturday |
| `daytype` | Holiday, Working day or Weekend |
| `temp_c`, `atemp_c`, `hum_pct`, `windspeed_x67` | Normalised values multiplied by the Readme divisors |
| `registered_share` | `registered` / `cnt` |
| `hum_zero_flag`, `windspeed_zero_flag`, `atemp_extreme_flag` | 1 where the value is 0 (hum, windspeed) or 0/1 (atemp); flagged, never altered |
| `n_absent_hours`, `has_absent_hours` (daily) | Absent hourly slots on that date |
| `datetime`, `n_observed_hours_in_day`, `day_has_absent_hours` (hourly) | Timestamp and gap markers |

## 5. Reference

Fanaee-T, H., & Gama, J. (2013). Event labeling combining ensemble detectors and background knowledge.
*Progress in Artificial Intelligence*, 2, 113-127. https://doi.org/10.1007/s13748-013-0040-3
(cited as the dataset's associated research reference, not as the source of any result in this project).
