# Verification Report

*Generated 2026-11-26 06:59 by `python main.py verify`. Every check recomputes a result independently (raw CSV files, plain Python, NumPy, pandas, SciPy) and compares it with what the pipeline saved.*

**Result: 171 passed, 0 failed, 0 skipped** (171 checks)

## Summary by category

| Category | Passed | Failed | Skipped |
|---|---|---|---|
| Raw data | 11 | 0 | 0 |
| KPIs | 16 | 0 | 0 |
| Statistics | 34 | 0 | 0 |
| Regression | 20 | 0 | 0 |
| Forecasting | 33 | 0 | 0 |
| Sensitivity | 23 | 0 | 0 |
| Business scenarios | 19 | 0 | 0 |
| Dashboard | 15 | 0 | 0 |

## Environment

| Item | Version |
|---|---|
| python | 3.14.6 |
| platform | Windows AMD64 |
| numpy | 2.5.4 |
| pandas | 3.1.0 |
| scipy | 1.18.1 |
| scikit-learn | 1.9.1 |
| statsmodels | 0.15.0 |
| streamlit | 1.66.1 |
| plotly | 7.1.0 |
| matplotlib | 3.11.2 |
| pytest | 9.2.0 |

## Raw data fingerprints (SHA-256)

| File | SHA-256 |
|---|---|
| day.csv | `a6bcf826782d3c0fbfdcbeead17cd0884185a0dafe8ff10cd48a874ee7ba18be` |
| hour.csv | `e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f` |
| Readme.txt | `b92c8628622948bf0828c43a1b315d1517c3d7fd63654730d0dea379b8e88175` |

## All checks

| Status | Category | Check | Independent value | Saved value | Note |
|---|---|---|---|---|---|
| PASS | Raw data | day.csv has 731 rows | 731 | 731 |  |
| PASS | Raw data | hour.csv has 17,379 rows | 17379 | 17379 |  |
| PASS | Raw data | cnt = casual + registered in every daily row | True | True |  |
| PASS | Raw data | cnt = casual + registered in every hourly row | True | True |  |
| PASS | Raw data | Daily calendar is complete and consecutive | 2011-01-01..2012-12-31 consecutive | 2011-01-01..2012-12-31 |  |
| PASS | Raw data | Absent hourly slots: independent count vs saved file | 165 | 165 |  |
| PASS | Raw data | Absent slots = 165 (Phase 0 audit) | 165 | 165 |  |
| PASS | Raw data | Dates with absent slots = 76 | 76 | 76 |  |
| PASS | Raw data | Dates with absent slots vs saved data-quality metrics | 76 | 76 |  |
| PASS | Raw data | Raw files match their recorded SHA-256 checksums | all match | all match |  |
| PASS | Raw data | No date has more than 24 hourly records | <= 24 | 24 |  |
| PASS | KPIs | KPI 1: average daily rentals = total / days | 4504.35 | 4504.35 |  |
| PASS | KPIs | KPI 2: registered share (%) = registered / total x 100 | 81.1698 | 81.1698 |  |
| PASS | KPIs | KPI 3: peak hour | 17 | 17 |  |
| PASS | KPIs | KPI 3: peak-hour average demand | 461.452 | 461.452 |  |
| PASS | KPIs | KPI 3: observed records at the peak hour | 730 | 730 |  |
| PASS | KPIs | Supporting metric: total_rentals | 3.29268e+06 | 3.29268e+06 |  |
| PASS | KPIs | Supporting metric: total_casual | 620017 | 620017 |  |
| PASS | KPIs | Supporting metric: total_registered | 2.67266e+06 | 2.67266e+06 |  |
| PASS | KPIs | Supporting metric: avg_hourly_observed | 189.463 | 189.463 |  |
| PASS | KPIs | Supporting metric: avg_hourly_all_slots | 187.681 | 187.681 |  |
| PASS | KPIs | Supporting metric: avg_weekend_daily | 4389.69 | 4389.69 |  |
| PASS | KPIs | Supporting metric: avg_working_daily | 4584.82 | 4584.82 |  |
| PASS | KPIs | Supporting metric: avg_nonworking_daily | 4330.17 | 4330.17 |  |
| PASS | KPIs | Supporting metric: peak_daily | 8714 | 8714 |  |
| PASS | KPIs | Supporting metric: lowest_daily | 22 | 22 |  |
| PASS | KPIs | Peak and lowest day dates are labelled correctly | 2012-09-15, 2012-10-29 | Peak daily rental demand (2012-09-15) | Lowest daily rental demand (2012-10-29) |  |
| PASS | Statistics | Descriptive: daily rentals mean | 4504.35 | 4504.35 |  |
| PASS | Statistics | Descriptive: daily rentals standard deviation (n-1) | 1937.21 | 1937.21 |  |
| PASS | Statistics | Descriptive: daily rentals median | 4548 | 4548 |  |
| PASS | Statistics | Descriptive: daily rentals Q1 | 3152 | 3152 |  |
| PASS | Statistics | Descriptive: daily rentals Q3 | 5956 | 5956 |  |
| PASS | Statistics | Descriptive: daily rentals minimum | 22 | 22 |  |
| PASS | Statistics | Descriptive: daily rentals maximum | 8714 | 8714 |  |
| PASS | Statistics | Descriptive: daily rentals skewness | -0.0473528 | -0.0473528 |  |
| PASS | Statistics | Descriptive: daily rentals excess kurtosis | -0.811922 | -0.811922 |  |
| PASS | Statistics | T1 Welch t-test p-value (working vs non-working days) | 0.110057 | 0.110057 |  |
| PASS | Statistics | T1 Cohen's d | 0.131609 | 0.131609 |  |
| PASS | Statistics | T1 difference of means | 254.651 | 254.651 |  |
| PASS | Statistics | T2 Kruskal-Wallis H (weather situation) | 67.1752 | 67.1752 |  |
| PASS | Statistics | T2 Kruskal-Wallis p-value | 2.58875e-15 | 2.58875e-15 |  |
| PASS | Statistics | T2 epsilon-squared = H(N+1)/(N^2-1) | 0.0920208 | 0.0920208 |  |
| PASS | Statistics | T3 classical ANOVA F (season) | 128.77 | 128.77 |  |
| PASS | Statistics | T3 classical ANOVA p-value | 6.72039e-67 | 6.72039e-67 |  |
| PASS | Statistics | T3 eta-squared | 0.346992 | 0.346992 |  |
| PASS | Statistics | T3 Kruskal-Wallis H cross-check | 250.934 | 250.934 |  |
| PASS | Statistics | T4a Pearson r (temperature vs daily rentals) | 0.627494 | 0.627494 |  |
| PASS | Statistics | T4a Fisher-z 95% CI lower bound | 0.581437 | 0.581437 |  |
| PASS | Statistics | T4a Spearman rho | 0.622034 | 0.622034 |  |
| PASS | Statistics | T4b Pearson r (temperature vs daily rentals) | 0.771214 | 0.771214 |  |
| PASS | Statistics | T4b Fisher-z 95% CI lower bound | 0.726041 | 0.726041 |  |
| PASS | Statistics | T4b Spearman rho | 0.762291 | 0.762291 |  |
| PASS | Statistics | T4c Pearson r (temperature vs daily rentals) | 0.713793 | 0.713793 |  |
| PASS | Statistics | T4c Fisher-z 95% CI lower bound | 0.659543 | 0.659543 |  |
| PASS | Statistics | T4c Spearman rho | 0.700104 | 0.700104 |  |
| PASS | Statistics | T5 growth 2012 vs 2011 (%) | 64.4253 | 64.4253 |  |
| PASS | Statistics | T5 Welch p-value (2012 vs 2011) | 1.04844e-62 | 1.04844e-62 |  |
| PASS | Statistics | T6 difference in registered share (percentage points) | 16.799 | 16.799 |  |
| PASS | Statistics | T6 Welch p-value | 9.55455e-68 | 9.55455e-68 |  |
| PASS | Statistics | Holm-adjusted p-values across all tests | Holm-adjusted p-values | match |  |
| PASS | Statistics | Every decision uses the 0.05 significance level | True | True |  |
| PASS | Regression | No leakage: features exclude cnt, casual, registered, instant, dteday and atemp | no forbidden feature | none |  |
| PASS | Regression | The target variable is cnt | cnt | cnt |  |
| PASS | Regression | Training rows: independent count vs saved | 14491 | 14491 |  |
| PASS | Regression | Hold-out rows: independent count vs saved | 2888 | 2888 |  |
| PASS | Regression | Chronological split: training ends before the hold-out starts | < 2012-09-01 | 2012-08-31 |  |
| PASS | Regression | Hold-out predictions span exactly 2012-09-01 to 2012-12-31 | 2012-09-01..2012-12-31, in time order | 2012-09-01..2012-12-31 |  |
| PASS | Regression | Hold-out MAE recomputed from saved predictions | 43.3021 | 43.3021 |  |
| PASS | Regression | Hold-out RMSE recomputed from saved predictions | 67.0546 | 67.0546 |  |
| PASS | Regression | Hold-out R2 recomputed from saved predictions | 0.905103 | 0.905103 |  |
| PASS | Regression | Hold-out WAPE recomputed from saved predictions | 0.180251 | 0.180251 |  |
| PASS | Regression | Hold-out BIAS recomputed from saved predictions | -22.8325 | -22.8325 |  |
| PASS | Regression | Hold-out MEDIAN_AE recomputed from saved predictions | 24.7367 | 24.7367 |  |
| PASS | Regression | Hold-out RMSE excluding the event window | 66.7196 | 66.7196 |  |
| PASS | Regression | Rows excluded for the event window | 12 | 12 |  |
| PASS | Regression | Reloaded model reproduces every saved hold-out prediction | saved predictions | max difference 0.00e+00 | model reloaded from disk and applied to raw hold-out rows |
| PASS | Regression | Selected model beats the best baseline on the hold-out (RMSE) | < 138.5 | 67.1 |  |
| PASS | Regression | Model-selection rule re-applied to the saved cross-validation results | HistGradientBoosting (Poisson loss) | HistGradientBoosting (Poisson loss) | simplest model within 5% of the best cross-validation RMSE |
| PASS | Regression | Selection used cross-validation windows that all end inside the training period | True | True |  |
| PASS | Regression | Feature importance covers every model input | ['holiday', 'hr', 'hum', 'mnth', 'season', 'temp', 'weathersit', 'weekday', 'windspeed', 'workingday', 'yr'] | ['holiday', 'hr', 'hum', 'mnth', 'season', 'temp', 'weathersit', 'weekday', 'windspeed', 'workingday', 'yr'] |  |
| PASS | Regression | Deployed model was refit on data through 2012-12-31 | 2012-12-31 | 2012-12-31 |  |
| PASS | Forecasting | Daily series has 731 consecutive days | 731 | 731 |  |
| PASS | Forecasting | Every validation 'actual' equals the observed demand on that date | True | True | 14,850 validation rows |
| PASS | Forecasting | No leakage: every forecast is made from data that ends before the forecast date | True | True |  |
| PASS | Forecasting | Days ahead (h) equals the gap between forecast date and training end | True | True |  |
| PASS | Forecasting | Training end matches the origin index in the observed series | True | True |  |
| PASS | Forecasting | Walk-forward origins are exactly one week apart | {7} | {np.int64(7)} |  |
| PASS | Forecasting | Validation never overlaps the projection period | <= 2012-12-31 | 2012-12-30 |  |
| PASS | Forecasting | MAE recomputed (ETS(A,N,N), 7-day) | 889.619 | 889.619 |  |
| PASS | Forecasting | RMSE recomputed (ETS(A,N,N), 7-day) | 1245 | 1245 |  |
| PASS | Forecasting | MASE recomputed (ETS(A,N,N), 7-day) | 1.06378 | 1.06378 |  |
| PASS | Forecasting | MAE recomputed (ETS(A,N,N), 14-day) | 904.891 | 904.891 |  |
| PASS | Forecasting | RMSE recomputed (ETS(A,N,N), 14-day) | 1260.2 | 1260.2 |  |
| PASS | Forecasting | MASE recomputed (ETS(A,N,N), 14-day) | 1.0814 | 1.0814 |  |
| PASS | Forecasting | MAE recomputed (ETS(A,N,N), 30-day) | 993.253 | 993.253 |  |
| PASS | Forecasting | RMSE recomputed (ETS(A,N,N), 30-day) | 1372.27 | 1372.27 |  |
| PASS | Forecasting | MASE recomputed (ETS(A,N,N), 30-day) | 1.18911 | 1.18911 |  |
| PASS | Forecasting | MAE recomputed (Seasonal naive (same weekday, 7-day) | 1110.76 | 1110.76 |  |
| PASS | Forecasting | RMSE recomputed (Seasonal naive (same weekday, 7-day) | 1566.63 | 1566.63 |  |
| PASS | Forecasting | MASE recomputed (Seasonal naive (same weekday, 7-day) | 1.32261 | 1.32261 |  |
| PASS | Forecasting | MAE recomputed (Seasonal naive (same weekday, 14-day) | 1095.74 | 1095.74 |  |
| PASS | Forecasting | RMSE recomputed (Seasonal naive (same weekday, 14-day) | 1564.17 | 1564.17 |  |
| PASS | Forecasting | MASE recomputed (Seasonal naive (same weekday, 14-day) | 1.30627 | 1.30627 |  |
| PASS | Forecasting | MAE recomputed (Seasonal naive (same weekday, 30-day) | 1189.24 | 1189.24 |  |
| PASS | Forecasting | RMSE recomputed (Seasonal naive (same weekday, 30-day) | 1659.78 | 1659.78 |  |
| PASS | Forecasting | MASE recomputed (Seasonal naive (same weekday, 30-day) | 1.42041 | 1.42041 |  |
| PASS | Forecasting | Model-selection rule re-applied to the saved comparison table | ETS(A,N,N) | ETS(A,N,N) | simplest model within 5% of the best average MASE |
| PASS | Forecasting | 95% interval coverage recomputed for the selected model | 0.896296 | 0.896296 | share of actual days inside the nominal 95% interval |
| PASS | Forecasting | Calibrated 80% band (days 1-7) recomputed from backtest errors | [-0.2861, 0.1911] | [-0.2861, 0.1911] | log(actual / forecast) quantiles, days 1-7 |
| PASS | Forecasting | Projection has 30 consecutive days starting the day after the last observation | 2013-01-01 + 30 days | 2013-01-01 + 30 days |  |
| PASS | Forecasting | Projection values are positive and calibrated bands bracket the forecast | True | True |  |
| PASS | Forecasting | The 95% band contains the 80% band on every projected day | True | True |  |
| PASS | Forecasting | Projection is labelled as model-generated, not real-time demand | True | True |  |
| PASS | Forecasting | Projection uses the selected model | ETS(A,N,N) | ETS(A,N,N) |  |
| PASS | Sensitivity | Season 1: baseline daily demand recomputed with the saved model | 4078.18 | 4078.18 |  |
| PASS | Sensitivity | Season 1, Temperature -5 C: % change recomputed independently | -21.848 | -21.848 |  |
| PASS | Sensitivity | Season 1, Temperature +5 C: % change recomputed independently | 22.8034 | 22.8034 |  |
| PASS | Sensitivity | Season 1, Humidity -20 pp: % change recomputed independently | -1.98683 | -1.98683 |  |
| PASS | Sensitivity | Season 1, Humidity +20 pp: % change recomputed independently | -0.23918 | -0.23918 |  |
| PASS | Sensitivity | Season 1, Weather: mist/cloudy (code 2): % change recomputed independently | -3.18792 | -3.18792 |  |
| PASS | Sensitivity | Season 1, Weather: light snow/rain (code 3): % change recomputed independently | -27.7959 | -27.7959 |  |
| PASS | Sensitivity | Season 1, Adverse (-5 C, +20 pp, code 3): % change recomputed independently | -40.8745 | -40.8745 |  |
| PASS | Sensitivity | Season 3: baseline daily demand recomputed with the saved model | 7388.8 | 7388.8 |  |
| PASS | Sensitivity | Season 3, Temperature -5 C: % change recomputed independently | 1.68991 | 1.68991 |  |
| PASS | Sensitivity | Season 3, Temperature +5 C: % change recomputed independently | -13.4301 | -13.4301 |  |
| PASS | Sensitivity | Season 3, Humidity -20 pp: % change recomputed independently | 3.64894 | 3.64894 |  |
| PASS | Sensitivity | Season 3, Humidity +20 pp: % change recomputed independently | -6.93141 | -6.93141 |  |
| PASS | Sensitivity | Season 3, Weather: mist/cloudy (code 2): % change recomputed independently | -2.63803 | -2.63803 |  |
| PASS | Sensitivity | Season 3, Weather: light snow/rain (code 3): % change recomputed independently | -17.6947 | -17.6947 |  |
| PASS | Sensitivity | Season 3, Adverse (-5 C, +20 pp, code 3): % change recomputed independently | -29.1108 | -29.1108 |  |
| PASS | Sensitivity | Baseline scenario changes nothing in every season | True | True |  |
| PASS | Sensitivity | Table arithmetic: absolute and percentage change match the daily totals | True | True |  |
| PASS | Sensitivity | Weather code 3 lowers modelled demand in every season | True | True |  |
| PASS | Sensitivity | Two-parameter grid (grid_temp_weather): the unchanged cell is 0% | 0 | 0 |  |
| PASS | Sensitivity | Two-parameter grid (grid_temp_humidity): the unchanged cell is 0% | 0 | 0 |  |
| PASS | Sensitivity | The saved 'clipped' flag matches an independent range check (all 48 scenarios) | saved 'clipped' flags match | all match | 48 season-scenario combinations; a flag marks inputs pushed outside the training range |
| PASS | Sensitivity | All 12 scenarios exist for each of the 4 seasons | 48 | 48 |  |
| PASS | Business scenarios | Plans use only data available at each origin (training end before the planned day) | True | True |  |
| PASS | Business scenarios | Backtest rows: independent count vs saved | 1350 | 1350 |  |
| PASS | Business scenarios | Default buffer = quantile of (actual / forecast - 1) at the coverage target | 0.160173 | 0.160173 |  |
| PASS | Business scenarios | A1 coverage recomputed (buffer 0%) | 0.0918519 | 0.0918519 |  |
| PASS | Business scenarios | A1 peak_day_coverage recomputed (buffer 0%) | 0 | 0 |  |
| PASS | Business scenarios | A1 mean_shortfall recomputed (buffer 0%) | 2148.02 | 2148.02 |  |
| PASS | Business scenarios | A1 mean_excess recomputed (buffer 0%) | 115.786 | 115.786 |  |
| PASS | Business scenarios | A1 mean_plan recomputed (buffer 0%) | 3956.12 | 3956.12 |  |
| PASS | Business scenarios | A2 coverage recomputed (buffer 0%) | 0.0488889 | 0.0488889 |  |
| PASS | Business scenarios | A2 peak_day_coverage recomputed (buffer 0%) | 0 | 0 |  |
| PASS | Business scenarios | A2 mean_shortfall recomputed (buffer 0%) | 2371.07 | 2371.07 |  |
| PASS | Business scenarios | A2 mean_excess recomputed (buffer 0%) | 58.5494 | 58.5494 |  |
| PASS | Business scenarios | A2 mean_plan recomputed (buffer 0%) | 3675.83 | 3675.83 |  |
| PASS | Business scenarios | B  coverage recomputed (buffer 16%) | 0.8 | 0.8 |  |
| PASS | Business scenarios | B  peak_day_coverage recomputed (buffer 16%) | 0.630996 | 0.630996 |  |
| PASS | Business scenarios | B  mean_shortfall recomputed (buffer 16%) | 141.85 | 141.85 |  |
| PASS | Business scenarios | B  mean_excess recomputed (buffer 16%) | 1142.35 | 1142.35 |  |
| PASS | Business scenarios | B  mean_plan recomputed (buffer 16%) | 6988.85 | 6988.85 |  |
| PASS | Business scenarios | Required buffers reach their coverage target and are the smallest that do | every buffer reaches its target and is the smallest on the 5% grid | all consistent | 8 strategy-target pairs |
| PASS | Dashboard | All saved results the dashboard reads are present | all saved results present | all present |  |
| PASS | Dashboard | Every chart is built from saved results and passes the structural check | 34 charts with valid structure | 34 valid |  |
| PASS | Dashboard | Plotly itself accepts every chart specification | 34 charts accepted by Plotly | 34 accepted |  |
| PASS | Dashboard | Page 'overview' renders without errors | page renders without error | no error | 1 charts, 3 metrics |
| PASS | Dashboard | Page 'demand' renders without errors | page renders without error | no error | 8 charts, 0 metrics |
| PASS | Dashboard | Page 'statistics' renders without errors | page renders without error | no error | 2 charts, 3 metrics |
| PASS | Dashboard | Page 'regression' renders without errors | page renders without error | no error | 9 charts, 11 metrics |
| PASS | Dashboard | Page 'forecasting' renders without errors | page renders without error | no error | 4 charts, 6 metrics |
| PASS | Dashboard | Page 'sensitivity' renders without errors | page renders without error | no error | 4 charts, 4 metrics |
| PASS | Dashboard | Page 'scenarios' renders without errors | page renders without error | no error | 4 charts, 0 metrics |
| PASS | Dashboard | Page 'quality' renders without errors | page renders without error | no error | 2 charts, 4 metrics |
| PASS | Dashboard | Overview KPI cards equal the independently computed KPIs | Average daily rentals=4,504; Registered rental share=81.2%; Peak-hour average demand=461 per hour | Average daily rentals=4,504; Registered rental share=81.2%; Peak-hour average demand=461 per hour |  |
| PASS | Dashboard | Forecast page: horizon selector changes the summary to the correct values | 7, 14 and 30-day summaries match the saved projection | all match |  |
| PASS | Dashboard | Regression predictor shows the saved model's own prediction | 195 | 195 | prediction recomputed by loading the saved model directly |
| PASS | Dashboard | Sensitivity what-if matches the saved scenario table (summer, +5 C) | Baseline daily demand=7,389; Percentage change=-13.4% | Baseline daily demand=7,389; Percentage change=-13.4% |  |
