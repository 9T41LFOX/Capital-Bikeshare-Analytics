"""Business Scenarios: historical-average planning versus forecast-informed planning, backtested on the walk-forward forecasts."""
import pandas as pd
import streamlit as st

from app import ui
from src.dashboard import charts as CH
from src.dashboard import logic as L
from src.evaluation import strategies as ST

SHOW = ["strategy", "buffer %", "coverage", "peak_day_coverage", "mean_shortfall", "mean_excess", "shortfall_pct_of_total_demand", "excess_pct_of_total_demand", "mean_plan", "mean_actual"]


def _pct(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["buffer %"] = (out["buffer"] * 100).round(1) if "buffer" in out else out["buffer_needed"] * 100
    return out


@ui.guarded
def render():
    ui.header("Business Scenarios", "Planning levels are in rentals per day. The data contain no fleet, station, cost or revenue information, so nothing here is measured in bikes or money.")
    summ = ui.load("metric", "scenario_summary")
    models = sorted(ui.load("result", "scenario_required_buffer_all_models")["model"].unique())
    c = st.columns(4)
    model = c[0].selectbox("Forecast model for strategy B", models, index=models.index(summ["model"]), key="sc_model")
    target = c[1].slider("Coverage target (share of days fully covered)", 0.50, 0.99, float(summ["target_coverage"]), 0.01, key="sc_target")
    mode = c[2].radio("Buffers", ["Calibrate to the target", "Set manually"], key="sc_mode")
    ratio = c[3].slider("Weight of an unmet rental vs an idle unit (assumption)", 0.5, 10.0, 2.0, 0.5, key="sc_ratio")
    manual = None
    if mode == "Set manually":
        m = st.columns(3)
        manual = {"A1 historical weekday average": m[0].slider("Buffer on A1 (%)", 0, 150, 0, 5, key="sc_b1") / 100,
                  "A2 same month last year": m[1].slider("Buffer on A2 (%)", 0, 150, 0, 5, key="sc_b2") / 100,
                  "B forecast-informed": m[2].slider("Buffer on B (%)", 0, 150, 16, 1, key="sc_b3") / 100}
    frame = ui.backtest_frame(model, ui.store.stamp())
    view = L.strategy_view(frame, target, manual)
    st.caption(f"Backtest: {frame['origin_index'].nunique()} planning origins x up to 30 days = {len(frame):,} planned days ({frame['date'].min():%d %b %Y} to {frame['date'].max():%d %b %Y}); "
               f"actual demand averaged {frame['actual'].mean():,.0f} per day (SD {frame['actual'].std():,.0f}). Every plan uses only information available at its origin.")

    st.subheader("Results at the selected settings")
    res = _pct(view["at_buffers"])
    ui.table(res[SHOW].round(2))
    a = view["required"].set_index("strategy")
    best_a = a.loc[[s for s in a.index if s.startswith("A")], "mean_excess"].min()
    b_ex = a.loc["B forecast-informed", "mean_excess"]
    if pd.notna(best_a) and pd.notna(b_ex):
        rel = (b_ex - best_a) / best_a
        verdict = "about the same" if abs(rel) <= 0.05 else ("less" if rel < 0 else "more")
        st.markdown(f"At {target:.0%} coverage, strategy B needs **{verdict}** over-preparation than the best historical-average plan "
                    f"({b_ex:,.0f} vs {best_a:,.0f} rentals/day, {rel:+.0%}).")
    st.markdown("**Over-preparation needed at common coverage targets**")
    targets = tuple(sorted({0.80, 0.90, 0.95, round(target, 2)}))
    req = _pct(ST.required_buffer(view["curve"], targets))
    ui.table(req[["strategy", "target_coverage", "buffer %", "coverage_achieved", "mean_excess", "mean_shortfall", "excess_pct_of_total_demand", "peak_day_coverage"]].round(3))

    t1, t2, t3, t4 = st.tabs(["Trade-off curves", "One backtest window", "Choosing a buffer (cost weight)", "Planning levels for the projection"])
    with t1:
        ui.plot(CH.tradeoff(view["curve"], "mean_excess"), "sc_excess")
        ui.plot(CH.tradeoff(view["curve"], "mean_shortfall"), "sc_short")
        ui.plot(CH.required_buffer_bars(ST.required_buffer(view["curve"], (0.80, 0.90, 0.95))), "sc_req")
        st.caption("Each curve is one strategy with buffers from 0% to +150%. At the same coverage, the lower curve needs less over-preparation. Coverage on peak-demand days (top 20%) is shown in the tables.")
    with t2:
        origins = frame.groupby("origin_index")["train_end"].first().sort_index()
        labels = {int(i): f"planned after {t:%d %b %Y}" for i, t in origins.items()}
        origin = st.selectbox("Planning origin", list(labels), index=len(labels) // 2, format_func=lambda i: labels[i], key="sc_origin")
        ui.plot(CH.backtest_window(frame, int(origin), view["buffers"].to_dict()), "sc_window")
    with t3:
        st.markdown(f"If an unmet rental is judged **{ratio:g}x** as costly as one idle unit of readiness, the best buffer covers about {ratio / (1 + ratio):.0%} of days. "
                    "The weight is an assumption for the operator to set; it is not measured from data.")
        rows = []
        for name, col in ST.STRATEGIES.items():
            o = ST.optimal_buffer(frame, col, ratio)
            rows.append({"strategy": name, "best buffer %": o["buffer"] * 100, "coverage": o["coverage"], "mean_shortfall": o["mean_shortfall"], "mean_excess": o["mean_excess"], "weighted loss": o["loss"]})
        ui.table(pd.DataFrame(rows).round(2))
    with t4:
        try:
            fl = ui.load("result", "scenario_future_planning_levels", ("date",))
            st.markdown(f"Mean planning levels over {fl['date'].min():%d %b %Y} to {fl['date'].max():%d %b %Y}: "
                        f"A1 **{fl['plan_A1'].mean():,.0f}**, A2 **{fl['plan_A2'].mean():,.0f}**, B **{fl['plan_B'].mean():,.0f}** rentals/day (B uses the default buffer).")
            ui.table(fl.assign(date=fl["date"].dt.strftime("%Y-%m-%d")).drop(columns=["reliability_flag"]).round(0))
            if bool(fl["reliability_flag"].iloc[0]):
                st.warning("The forecast origin follows a holiday slump, so strategy B's level is probably too low here even with the buffer. " + ui.PROJECTION_NOTE)
        except ui.D.MissingArtifact:
            st.info("Planning levels for the projection are not available yet (python main.py scenarios).")
