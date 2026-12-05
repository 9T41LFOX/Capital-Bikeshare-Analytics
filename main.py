"""Project command-line entry point.

Usage (from the project root, with the virtual environment active):
    python main.py check          # verify Python, packages and data integrity
    python main.py verify-data    # verify raw CSVs against data/raw/checksums.json
    python main.py write-manifest # (re)create the checksum manifest - first-time only
    python main.py process-data   # validate, investigate gaps, write data/processed + reports
    python main.py eda            # EDA tables (reports/tables) and figures (reports/figures)
    python main.py kpis           # three KPIs + supporting metrics -> reports/metrics/kpis.json, docs/KPI_DEFINITIONS.md
    python main.py stats          # descriptive + inferential statistics -> tables, figures, docs/STATISTICAL_METHODS.md
    python main.py train-regression  # train/validate/select regression models, save model + results (takes a few minutes)
    python main.py forecast-check    # 1-minute check that every forecasting model fits (run this first)
    python main.py forecast          # walk-forward validation, selection, 30-day projection (several minutes)
    python main.py sensitivity       # what-if analysis on the saved regression model (run train-regression first)
    python main.py scenarios         # business strategy comparison on the saved forecasts (run forecast first)
    python main.py solve-lp          # solve the planning decision as a linear program (HiGHS) and compare with the grid search
    python main.py dashboard-check   # verify the dashboard: builds every chart, validates with Plotly, runs each page (run before the first launch)
    python main.py dashboard         # launch the Streamlit dashboard in your browser
    python main.py verify            # independent recomputation of calculations, model outputs and dashboard values -> reports/verification_report.md
    python main.py verify-all        # environment check + verify + dashboard-check + the full test suite
    python main.py run-all           # the whole pipeline in order (add --dry-run to list the steps, --keep-going to continue after a failure)
"""
from __future__ import annotations

import argparse
import sys

from src.logging_config import get_logger

log = get_logger("main")


def cmd_check() -> int:
    from src import environment as env

    print(f"Interpreter : {env.describe_python()}")
    failures = 0
    if not env.python_ok():
        print(f"[FAIL] Python >= {env.MIN_PYTHON[0]}.{env.MIN_PYTHON[1]} required")
        failures += 1

    print("\nPackages:")
    for status in env.check_all():
        flag = "OK  " if status.ok else "FAIL"
        version = status.version or "-"
        print(f"  [{flag}] {status.dist_name:<14} {version:<12} {status.detail}")
        failures += 0 if status.ok else 1

    print("\nPre-release builds (policy: none allowed, including transitive dependencies):")
    prereleases = env.find_prereleases()
    if prereleases:
        for name, version in prereleases:
            print(f"  [FAIL] {name}=={version}")
        failures += len(prereleases)
    else:
        print("  [OK  ] none found")

    failures += _check_data()
    print("\nRESULT:", "ALL CHECKS PASSED" if failures == 0 else f"{failures} problem(s) found")
    return 0 if failures == 0 else 1


def _check_data() -> int:
    from src.data_processing.integrity import verify_manifest

    print("\nRaw data:")
    problems = verify_manifest()
    if problems:
        for p in problems:
            print(f"  [FAIL] {p}")
        return len(problems)
    print("  [OK  ] raw files match data/raw/checksums.json")

    try:
        import pandas as pd  # imported lazily so a missing pandas is reported above

        from src import config

        day = pd.read_csv(config.DAY_CSV)
        hour = pd.read_csv(config.HOUR_CSV)
    except Exception as exc:  # noqa: BLE001
        print(f"  [FAIL] could not load CSVs: {type(exc).__name__}: {exc}")
        return 1
    ok = day.shape == config.DAY_SHAPE and hour.shape == config.HOUR_SHAPE
    print(f"  [{'OK  ' if ok else 'FAIL'}] day{day.shape} hour{hour.shape}")
    return 0 if ok else 1


def cmd_verify_data() -> int:
    from src.data_processing.integrity import verify_manifest

    problems = verify_manifest()
    for p in problems:
        print(f"[FAIL] {p}")
    if not problems:
        print("[OK] raw data intact")
    return 1 if problems else 0


def cmd_write_manifest() -> int:
    from src.data_processing.integrity import write_manifest

    manifest = write_manifest()
    for name, info in manifest.items():
        print(f"{name}: {info['sha256']}")
    return 0


def cmd_process_data() -> int:
    from src.data_processing.cleaning import run_pipeline

    metrics = run_pipeline()
    failed = [f"{k}:{c['name']}" for k, cs in metrics["validation"].items() for c in cs if not c["passed"]]
    g = metrics["gaps"]
    print(f"Absent hourly slots: {g['absent_slots']} on {g['dates_with_absent_slots']} dates ({g['n_runs']} runs)")
    print("Validation:", "all checks passed" if not failed else f"FAILED: {failed}")
    print("Wrote data/processed/*, reports/tables/*, reports/metrics/data_quality.json, docs/DATA_QUALITY_REPORT.md")
    return 1 if failed else 0


def cmd_eda() -> int:
    import os

    os.environ.setdefault("MPLBACKEND", "Agg")  # no GUI windows when running from the command line
    from src.analysis.eda_runner import run_eda

    summary = run_eda()
    o = summary["daily_outliers"]
    print(f"Daily outliers (robust): {o['robust_flagged_days']} flagged, 0 removed; Tukey fences flag {o['tukey_flagged_days']}")
    print(f"Figures written: {len(summary['figures'])} -> reports/figures/")
    return 0


def cmd_kpis() -> int:
    from src.analysis.stats_runner import run_kpi_pipeline

    result = run_kpi_pipeline()
    for k in result["primary"]:
        print(f"{k['name']}: {k['value']:,.2f} {k['unit']}")
    print("Wrote reports/metrics/kpis.json, reports/tables/kpis.csv, docs/KPI_DEFINITIONS.md")
    return 0


def cmd_stats() -> int:
    import os

    os.environ.setdefault("MPLBACKEND", "Agg")
    from src.analysis.stats_runner import run_stats

    out = run_stats()
    for r in out["results"]:
        print(f"{r.test_id}: {r.primary_method}, p = {r.p_value:.3g}, {r.effect_size_name} = {r.effect_size:.3f} ({r.effect_magnitude})")
    print("Wrote tables, figures and docs/STATISTICAL_METHODS.md")
    return 0


def cmd_train_regression() -> int:
    import os

    os.environ.setdefault("MPLBACKEND", "Agg")
    from src.analysis import eda
    from src.models.regression_runner import train_and_evaluate

    print("Training regression models with expanding-window cross-validation; this takes a few minutes ...")
    _, hour = eda.load_processed()
    out = train_and_evaluate(hour)
    m = out["metrics"]
    h = m["holdout_selected"]["all hold-out days"]
    print(f"Selected model : {m['selected_model']} {m['selected_params']}")
    print(f"Training       : {m['training_period'][0]} to {m['training_period'][1]} ({m['n_train']:,} hours)")
    print(f"Hold-out       : {m['test_period'][0]} to {m['test_period'][1]} ({m['n_test']:,} hours)")
    print(f"Hold-out scores: MAE {h['mae']:.1f} | RMSE {h['rmse']:.1f} | R2 {h['r2']:.3f} | WAPE {h['wape']:.1%} | bias {h['bias']:+.1f}")
    print("Saved: models/*.joblib, reports/model_results/*, reports/figures/regression_*.png, docs/MODEL_JUSTIFICATION.md")
    return 0


def cmd_forecast_check() -> int:
    from src.data_processing.loaders import load_day
    from src.forecasting.data import daily_series
    from src.forecasting.models import default_forecasters
    from src.forecasting.runner import preflight

    print("Fitting every forecasting model once on 400 days of data ...")
    table = preflight(daily_series(load_day()), default_forecasters())
    for r in table.itertuples():
        print(f"  [{r.status:<10}] {r.model:<46} {r.seconds:>5}s  first forecasts: {r.first_forecasts}  intervals: {r.intervals}  nested: {r.ordered}  converged: {r.converged}")
        if r.error:
            print(f"               error: {r.error}")
    bad = table[table["status"] != "OK"]
    print("RESULT:", "all models OK" if bad.empty else f"{len(bad)} model(s) did not work - send me these lines")
    return 0 if bad.empty else 1


def cmd_forecast() -> int:
    import os

    os.environ.setdefault("MPLBACKEND", "Agg")
    from src.data_processing.loaders import load_day
    from src.forecasting.data import daily_series
    from src.forecasting.runner import run_forecasting

    print("Walk-forward validation of all forecasting models; this can take 5-10 minutes ...")
    out = run_forecasting(daily_series(load_day()))
    i = out["info"]
    print(f"Origins        : {i['n_origins']} (one per {i['origin_step_days']} days), horizon {i['horizon']} days; failures: {i['n_failures']}")
    for r in out["summary"].itertuples():
        mark = " <- selected" if r.model == i["selected_model"] else ""
        print(f"  avg MASE {r.avg_mase:6.3f} | avg MAE {r.avg_mae:7.1f} | completeness {r.completeness:4.0%} | {r.model}{mark}")
    from src.forecasting.models import default_forecasters

    missing = [m.name for m in default_forecasters() if m.name not in set(out["summary"]["model"])]
    incomplete = out["summary"].loc[out["summary"]["completeness"] < 1.0, "model"].tolist()
    if missing or incomplete or i["n_failures"]:
        print("\n*** WARNING: some model fits failed, so this comparison is NOT complete. ***")
        if missing:
            print("    No forecasts at all from:", "; ".join(missing))
        if incomplete:
            print("    Forecasts at only some origins:", "; ".join(incomplete))
        print("    Run `python main.py forecast-check` and send me its output. Details: reports/model_results/forecast_failures.csv\n")
    if i["reliability"]["flag"]:
        print("\n*** RELIABILITY WARNING:", i["reliability"]["note"], "***\n")
    f = out["future"]
    print(f"Projection     : {i['future_period'][0]} to {i['future_period'][1]} ({i['selected_model']}); mean {f['forecast'].mean():,.0f} rentals/day")
    print("Saved: reports/model_results/forecast_*.csv, reports/figures/forecast_*.png, docs/MODEL_JUSTIFICATION.md")
    return 0


def cmd_sensitivity() -> int:
    import os

    os.environ.setdefault("MPLBACKEND", "Agg")
    from src.analysis import eda
    from src.sensitivity.runner import run_sensitivity

    _, hour = eda.load_processed()
    out = run_sensitivity(hour)
    s, summ = out["scenarios"], out["summary"]
    print(f"Model          : {summ['model']} (deployed, refit on all data)")
    print(f"Scenarios      : {summ['n_scenarios_per_season']} per season x {summ['n_seasons']} seasons; clipped: {summ['n_scenarios_clipped']}")
    print(f"Robustness     : all 3 model families agree on direction in {summ['share_scenarios_all_models_agree_on_direction']:.0%} of scenarios")
    sm = s[(s["season_name"] == "Summer") & (s["group"] != "baseline")]
    print("Summer working day, % change in daily demand:")
    for r in sm.itertuples():
        print(f"  {r.scenario:<40} {r.pct_change:+6.1f}%   (range across models {r.pct_min_across_models:+.1f}% to {r.pct_max_across_models:+.1f}%)")
    print("Saved: reports/tables/sensitivity_*.csv, reports/figures/sensitivity_*.png, docs/SENSITIVITY_AND_SCENARIOS.md")
    return 0


def cmd_scenarios() -> int:
    import os

    os.environ.setdefault("MPLBACKEND", "Agg")
    from src.data_processing.loaders import load_day
    from src.evaluation.strategy_runner import run_scenarios_analysis
    from src.forecasting.data import daily_series

    out = run_scenarios_analysis(daily_series(load_day()))
    s = out["summary"]
    print(f"Strategy B uses: {s['model']} | default buffer +{s['default_buffer']:.1%} (covers {s['target_coverage']:.0%} of backtest days) | {s['n_origins']} origins")
    print("As practised:")
    for r in out["practised"].itertuples():
        print(f"  {r.strategy:<32} buffer {r.buffer:5.1%} | coverage {r.coverage:4.0%} | peak days {r.peak_day_coverage:4.0%} | shortfall {r.mean_shortfall:6.0f} | excess {r.mean_excess:6.0f}")
    print(f"At equal {s['target_coverage']:.0%} coverage (buffer needed / mean excess):")
    q = out["required"][out["required"]["target_coverage"] == s["target_coverage"]]
    for r in q.itertuples():
        print(f"  {r.strategy:<32} buffer {r.buffer_needed:5.1%} | mean excess {r.mean_excess:7.0f} rentals/day")
    print("Saved: reports/model_results/scenario_*.csv, reports/figures/scenario_*.png, docs/SENSITIVITY_AND_SCENARIOS.md")
    return 0


def cmd_solve_lp() -> int:
    from src import config
    from src.dashboard.data import Store
    from src.evaluation import lp
    from src.evaluation import strategies as ST
    from src.forecasting.data import daily_series

    store = Store()
    chosen = store.metric("forecast_metrics")["selected_model"]
    frame = ST.build_backtest_frame(store.forecast_validation(), daily_series(store.day()), chosen)
    out = lp.solve_all(frame)
    out_path = config.PROJECT_ROOT / "reports" / "model_results" / "lp_solution.csv"
    out.to_csv(out_path, index=False)
    print(f"Linear program: minimise mean( rho*shortfall + excess ) over a buffer b >= 0 | {len(frame):,} planned days | strategy B uses {chosen}")
    show = out.assign(lp_buffer=lambda d: (d.lp_buffer * 100).round(1), grid_buffer=lambda d: (d.grid_buffer * 100).round(0), lp_coverage=lambda d: (d.lp_coverage * 100).round(1),
                      ideal_coverage=lambda d: (d.ideal_coverage * 100).round(0)).round({"lp_mean_shortfall": 0, "lp_mean_excess": 0, "lp_loss": 1, "grid_loss": 1, "loss_gap_pct": 3})
    print(show[["strategy", "rho", "ideal_coverage", "lp_buffer", "lp_coverage", "lp_mean_shortfall", "lp_mean_excess", "lp_loss", "grid_buffer", "grid_loss", "loss_gap_pct"]].to_string(index=False))
    print("\nbuffer and coverage in %; loss = rho x mean shortfall + mean excess (rentals per day); loss_gap_pct = grid-search loss above the exact LP optimum")
    print(f"Saved: {out_path.relative_to(config.PROJECT_ROOT)}")
    return 0


def cmd_dashboard_check() -> int:
    from src import config
    from src.dashboard import checks
    from src.dashboard.data import MissingArtifact, Store

    store = Store()
    status = store.status()
    missing = status[~status["available"]]
    print("Saved results:", "all present" if missing.empty else f"{len(missing)} missing")
    for r in missing.itertuples():
        print(f"  MISSING {r.result:<26} create with: {r._3}")
    if not missing.empty:
        return 1
    bad = 0
    try:
        specs = checks.build_all_specs(store)
    except MissingArtifact as exc:
        print("  cannot build charts:", exc)
        return 1
    print(f"\nCharts ({len(specs)}):")
    for r in checks.check_specs(specs):
        ok = r["structure"] == "OK" and (r["plotly"] == "OK" or r["plotly"].startswith("skipped"))
        bad += not ok
        print(f"  [{'OK' if ok else 'FAIL':<4}] {r['chart']:<24} traces {r['traces']:>2}  structure: {r['structure']}  plotly: {r['plotly']}")
    try:
        print("\nPages (Streamlit AppTest):")
        for r in checks.check_pages(config.PROJECT_ROOT):
            bad += r["result"] != "OK"
            print(f"  [{r['result'][:4]:<4}] {r['page']:<12} charts {r['charts']:>2}  metrics {r['metrics']:>2}  {r['detail']}")
    except ImportError:
        print("  streamlit is not installed; pages not checked")
        bad += 1
    print("\nRESULT:", "dashboard checks passed" if not bad else f"{bad} problem(s) - send me these lines")
    return 0 if not bad else 1


def cmd_dashboard() -> int:
    import subprocess

    from src import config
    from src.dashboard.data import Store

    missing = Store().status()
    missing = missing[~missing["available"]]
    if not missing.empty:
        print(f"Note: {len(missing)} saved result(s) are missing; those pages will explain which command creates them.")
    print("Starting the dashboard. Your browser should open; press Ctrl+C in this window to stop it.")
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(config.PROJECT_ROOT / "app" / "dashboard.py"), "--theme.base", "dark"], cwd=str(config.PROJECT_ROOT))


def cmd_verify() -> int:
    from src import config
    from src.verification.runner import run_and_report

    print("Recomputing results independently from the raw data and comparing them with the saved results ...")
    v, report = run_and_report(config.PROJECT_ROOT)
    for cat, c in v.by_category().items():
        print(f"  {cat:<20} passed {c['PASS']:>3} | failed {c['FAIL']:>3} | skipped {c['SKIP']:>3}")
    for r in v.results:
        if r.status == "FAIL":
            print(f"  [FAIL] {r.category}: {r.name}\n         independent: {r.expected} | saved: {r.actual} | {r.detail}")
        elif r.status == "SKIP":
            print(f"  [SKIP] {r.category}: {r.name} ({r.detail})")
    print(f"\nRESULT: {v.passed} passed, {v.failed} failed, {v.skipped} skipped of {len(v.results)} checks")
    print(f"Report written to {report.relative_to(config.PROJECT_ROOT)}")
    return 0 if v.failed == 0 else 1


PIPELINE = ["check", "process-data", "eda", "kpis", "stats", "train-regression", "forecast-check", "forecast", "sensitivity", "scenarios", "solve-lp", "verify", "dashboard-check"]
VERIFY_ALL = ["check", "verify", "dashboard-check", "pytest"]


def _run_steps(steps: list[str], keep_going: bool, dry_run: bool) -> int:
    import subprocess
    import time

    from src import config

    if dry_run:
        for i, s in enumerate(steps, 1):
            print(f"  {i:>2}. {'python -m pytest -q' if s == 'pytest' else 'python main.py ' + s}")
        return 0
    results = []
    for s in steps:
        cmd = [sys.executable, "-m", "pytest", "-q"] if s == "pytest" else [sys.executable, str(config.PROJECT_ROOT / "main.py"), s]
        print(f"\n=== {s} ===", flush=True)
        t0 = time.time()
        code = subprocess.call(cmd, cwd=str(config.PROJECT_ROOT))
        results.append((s, code, time.time() - t0))
        if code != 0 and not keep_going:
            print(f"\nStopped: '{s}' failed (exit code {code}). Fix it, or rerun with --keep-going to continue past failures.")
            break
    print("\nSUMMARY")
    for s, code, secs in results:
        print(f"  [{'OK' if code == 0 else 'FAIL':<4}] {s:<18} {secs:6.1f}s")
    failed = [s for s, code, _ in results if code != 0]
    print("\nALL STEPS PASSED" if not failed and len(results) == len(steps) else f"PROBLEMS: {failed or 'run stopped early'}")
    return 0 if not failed and len(results) == len(steps) else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Capital Bikeshare Analytics")
    parser.add_argument("--keep-going", action="store_true", help="run-all / verify-all: continue after a failed step")
    parser.add_argument("--dry-run", action="store_true", help="run-all / verify-all: list the steps without running them")
    parser.add_argument("command", choices=["check", "verify-data", "write-manifest", "process-data", "eda", "kpis", "stats", "train-regression", "forecast-check", "forecast", "sensitivity", "scenarios", "dashboard-check", "dashboard", "verify", "verify-all", "run-all", "solve-lp"])
    args = parser.parse_args(argv)
    if args.command == "run-all":
        return _run_steps(PIPELINE, args.keep_going, args.dry_run)
    if args.command == "verify-all":
        return _run_steps(VERIFY_ALL, args.keep_going, args.dry_run)
    return {"check": cmd_check, "verify-data": cmd_verify_data,
            "write-manifest": cmd_write_manifest, "process-data": cmd_process_data,
            "eda": cmd_eda, "kpis": cmd_kpis, "stats": cmd_stats,
            "train-regression": cmd_train_regression, "forecast-check": cmd_forecast_check,
            "forecast": cmd_forecast, "sensitivity": cmd_sensitivity, "scenarios": cmd_scenarios, "dashboard-check": cmd_dashboard_check,
            "dashboard": cmd_dashboard, "verify": cmd_verify, "solve-lp": cmd_solve_lp}[args.command]()


if __name__ == "__main__":
    sys.exit(main())
