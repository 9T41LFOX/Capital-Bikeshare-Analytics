import json

import numpy as np
import pandas as pd

from src.analysis import descriptive as desc
from src.dashboard import charts as CH
from src.dashboard import checks
from src.dashboard import data as D
from src.dashboard import logic as L


def _traces(spec, prefix):
    return [t for t in spec["data"] if str(t.get("name", "")).startswith(prefix)]


def test_forecast_chart_shows_the_selected_horizon_and_interval_options(quick_forecast_run, day_clean):
    store = D.Store(quick_forecast_run[0])
    fut, fa = store.forecast_future_selected(), store.forecast_future_all()
    chosen = fut["model"].iloc[0]
    for h in (7, 14, 30):
        s = CH.forecast_chart(day_clean, fut, h, "calibrated", None, chosen, 60)
        proj = _traces(s, "Projection")[0]
        assert len(proj["x"]) == h and proj["x"][0] == "2013-01-01" and not CH.validate_spec(s)
        assert s["layout"]["shapes"][0]["x0"] == "2012-12-31"                    # boundary between history and projection
        assert len(_traces(s, "Historical")[0]["x"]) == 60
    both = CH.forecast_chart(day_clean, fut, 30, "both", fa, chosen)
    none = CH.forecast_chart(day_clean, fut, 30, "none", None, chosen)
    assert _traces(both, "Calibrated 95%") and _traces(both, "Calibrated 80%") and not _traces(none, "Calibrated") and not _traces(none, "Model-based")
    n_other = len(fa.columns) - 2 - 1
    assert len([t for t in both["data"] if t.get("legendgroup") == "others"]) == n_other and _traces(both, "Other models (spread)")
    assert len(_traces(CH.forecast_chart(day_clean, fut, 30, "calibrated", None, chosen, None), "Historical")[0]["x"]) == len(day_clean)


def test_calibrated_band_traces_are_ordered_lower_below_upper(quick_forecast_run, day_clean):
    fut = D.Store(quick_forecast_run[0]).forecast_future_selected()
    s = CH.forecast_chart(day_clean, fut, 30, "calibrated", None, "m")
    up, lo = [t for t in s["data"] if t.get("legendgroup") == "cal95"]
    assert lo["fill"] == "tonexty" and all(a <= b for a, b in zip(lo["y"], up["y"]))


def test_validate_spec_catches_problems():
    good = CH.spec([{"type": "scatter", "x": [1, 2], "y": [1.0, 2.0], "name": "a"}], CH._layout("t", "x", "y"))
    assert CH.validate_spec(good) == []
    assert any("different lengths" in p for p in CH.validate_spec(CH.spec([{"type": "scatter", "x": [1, 2, 3], "y": [1.0, 2.0]}], CH._layout("t", "x", "y"))))
    assert any("NaN" in p for p in CH.validate_spec(CH.spec([{"type": "scatter", "x": [1, 2], "y": [1.0, float("nan")]}], CH._layout("t", "x", "y"))))
    assert any("title" in p for p in CH.validate_spec(CH.spec([{"type": "scatter", "x": [1], "y": [1.0]}], {"template": "plotly_dark"})))
    assert any("heatmap" in p for p in CH.validate_spec(CH.spec([{"type": "heatmap", "z": [[1, 2]], "x": ["a"], "y": ["b"]}], CH._layout("t", "x", "y"))))
    assert any("unsupported" in p for p in CH.validate_spec(CH.spec([{"type": "sankey"}], CH._layout("t", "x", "y"))))


def test_nan_values_become_null_so_specs_are_valid_json():
    t = CH._line(["a", "b"], [1.0, float("nan")], "n", "#fff")
    assert t["y"] == [1.0, None]
    json.dumps(CH.spec([t], CH._layout("t", "x", "y")), allow_nan=False)


def test_group_means_error_bars_and_heatmap_options(day_clean):
    g = desc.group_descriptives(day_clean, "season_label", "cnt")
    s = CH.group_means(g, "season_label", "t", "Season")
    assert np.allclose(s["data"][0]["error_y"]["array"], (g["ci_high"] - g["mean"]).to_numpy()) and s["data"][0]["x"][0].endswith(f"(n={int(g['n'].iloc[0])})")
    m = pd.DataFrame([[1.234, -2.0], [3.0, 4.5]], index=["r1", "r2"], columns=["c1", "c2"])
    h = CH.heatmap(m, "t", "x", "y", "z", annotate=True, fmt="{:+.1f}", reverse_y=True, zmid=0)
    assert h["data"][0]["text"][0] == ["+1.2", "-2.0"] and h["layout"]["yaxis"]["autorange"] == "reversed" and h["data"][0]["zmid"] == 0 and not CH.validate_spec(h)


def test_scenario_whiskers_span_the_model_range():
    scen = pd.DataFrame({"season_name": "Summer", "scenario": ["a", "b"], "group": "single", "pct_change": [-10.0, 5.0], "pct_min_across_models": [-20.0, 2.0], "pct_max_across_models": [-8.0, 9.0]})
    t = CH.scenario_bars(scen, "Summer")["data"][0]
    x = np.array(t["x"])
    assert np.allclose(x + np.array(t["error_x"]["array"]), [9.0, -8.0]) and np.allclose(x - np.array(t["error_x"]["arrayminus"]), [2.0, -20.0])   # rows are reversed for display


def test_required_buffer_chart_marks_unreachable_targets():
    req = pd.DataFrame({"strategy": ["A1 historical weekday average"] * 2, "target_coverage": [0.8, 0.95], "buffer_needed": [0.85, np.nan], "mean_excess": [1415.0, np.nan]})
    t = CH.required_buffer_bars(req)["data"][0]
    assert t["text"] == ["+85%", "not reachable"] and t["y"][1] is None


def test_every_chart_builds_and_validates_from_saved_results():
    store = D.Store()
    status = store.status()
    if not status["available"].all():
        import pytest
        pytest.skip("saved results missing; run the pipeline commands first")
    specs = checks.build_all_specs(store)
    assert len(specs) >= 30
    rows = checks.check_specs(specs)
    bad = [r for r in rows if r["structure"] != "OK" or not (r["plotly"] == "OK" or r["plotly"].startswith("skipped"))]
    assert not bad, bad
