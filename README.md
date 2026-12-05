# Capital Bikeshare Demand Analysis & Forecasting Decision Support System

University project for *Data Analysis and Business Modelling (DABM)*.
Data: Capital Bikeshare, Washington D.C., 2011-2012 (Fanaee-T & Gama, 2013).
Forecasts are model-generated projections from 2011-2012 data, not real current demand.

## Setup (Windows PowerShell, from this folder)
    Set-ExecutionPolicy -Scope Process Bypass
    .\scripts\setup_env.ps1 -PythonVersion 3.14      # or 3.15 if installed
Then in VS Code select the `.venv` interpreter and the kernel "Python (Bikeshare)".
Prefix commands with `.\.venv\Scripts\python.exe` if the environment is not active.

## Run order (each command creates results that later commands and the dashboard read)
    python main.py check             # environment, pre-release and raw-data verification
    python main.py process-data      # validate, investigate missing hours, write data/processed
    python main.py eda               # exploratory tables and figures
    python main.py kpis              # three KPIs + supporting metrics
    python main.py stats             # descriptive + inferential statistics
    python main.py train-regression  # regression: CV, selection, hold-out evaluation, saved models
    python main.py forecast-check    # 1-minute check that every forecasting model fits
    python main.py forecast          # walk-forward validation, selection, 30-day projection
    python main.py sensitivity       # what-if analysis on the saved regression model
    python main.py scenarios         # business strategy comparison on the saved forecasts
    python main.py solve-lp          # solve the planning decision as a linear program and compare with the grid search
    python main.py dashboard-check   # builds every chart, validates with Plotly, runs each page
    python main.py dashboard         # launches the Streamlit dashboard in your browser
    python main.py verify            # independent recomputation of calculations, model outputs and dashboard values
    python main.py verify-all        # environment check + verify + dashboard-check + full test suite
    python main.py run-all           # the whole pipeline in order (--dry-run lists the steps; --keep-going continues after a failure)
    pytest                           # run all tests

Alternative launch (from the project root, which matters because the dark theme is read from `.streamlit/config.toml` there):
    python -m streamlit run app/dashboard.py

## Dashboard
Eight pages: Executive Overview, Demand Analysis, Statistical Analysis, Regression Analysis (with an interactive predictor),
Time-Series Forecasting (7/14/30-day horizons, intervals, model comparison, CSV download), Sensitivity Analysis (interactive what-if),
Business Scenarios (strategy comparison with adjustable buffers) and Data Quality and Limitations.
A sun and a moon button at the top right switch the whole app and its charts between light and dark mode.
Every chart reads saved results; if a result has not been created the page names the command that creates it.

## Status
Phases 0-8 complete (audit, environment, cleaning/EDA, KPIs and statistics, regression, forecasting, sensitivity and scenarios, dashboard, verification).
Verification evidence: `python main.py verify` writes reports/verification_report.md.

## AI use disclosure
This project was developed with assistance from Claude (Anthropic; [Claude Sonnet 5.5, confirm the model]).
The AI was used for planning, writing the Python code (data processing, statistics, regression, forecasting,
sensitivity analysis, planning model, dashboard and tests) and drafting answer text. The outputs were run,
tested and reviewed by the author. Full details are in Annex A of the submitted BI334 assignment (student ID 241-16-027).

Dataset: Fanaee-T, H., & Gama, J. (2014). Event labeling combining ensemble detectors and background knowledge.
Progress in Artificial Intelligence, 2(2-3), 113-127. https://doi.org/10.1007/s13748-013-0040-3