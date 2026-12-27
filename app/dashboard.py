"""Streamlit dashboard.   Run: streamlit run app/dashboard.py
Set API_URL (e.g. http://localhost:8000) to call the FastAPI service instead of loading the models locally."""
import json
import os
import sys
from datetime import datetime, time, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.config import (CI_COL, CI_HIGH_FROM, CI_MODERATE_FROM, CONDITION_COLORS, CONDITION_ORDER,
                        DATA_CLEAN, LOC_COL, MIN_HISTORY, OCC_COL, REPORTS, SPEED_COL, TIME_COL, VOL_COL)

st.set_page_config(page_title="Ludhiana Traffic Prediction", page_icon="🚦", layout="wide")
API_URL = os.getenv("API_URL", "").rstrip("/")
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


@st.cache_data
def load_data() -> pd.DataFrame:
    d = pd.read_csv(DATA_CLEAN, parse_dates=[TIME_COL])
    d["condition"] = pd.cut(d[CI_COL], bins=[-1, CI_MODERATE_FROM, CI_HIGH_FROM, 2],
                            labels=CONDITION_ORDER, right=False)
    return d


@st.cache_resource
def local_predictor():
    from src.predict import Predictor      # imported lazily: only needed without API_URL
    return Predictor()


def get_prediction(segment: str, ts: pd.Timestamp) -> dict:
    if API_URL:
        import requests
        r = requests.post(f"{API_URL}/predict",
                          json={"location": segment, "timestamp": ts.isoformat()}, timeout=60)
        if r.status_code != 200:
            raise ValueError(r.json().get("detail", r.text))
        return r.json()
    return local_predictor().predict_at(segment, ts)


def badge(label: str) -> str:
    return (f"<span style='background:{CONDITION_COLORS[label]};color:white;padding:4px 14px;"
            f"border-radius:12px;font-weight:600'>{label} congestion</span>")


def read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


if not DATA_CLEAN.exists():
    st.error("No processed data found. Run `python run_pipeline.py` first.")
    st.stop()

df = load_data()
segments = sorted(df[LOC_COL].unique())

st.title("🚦 Ludhiana Traffic Condition Prediction")
st.caption("15-minute-ahead speed & congestion forecasting · Data Science & Machine Learning project · "
           + ("API mode" if API_URL else "local model mode") + " · times in IST")

clean_rep = read_json(REPORTS / "cleaning_report.json") or {}
if any("SIMULATED" in s.upper() for s in clean_rep.get("data_source", [])):
    st.warning("**Simulated data.** The dataset behind this app is synthetic (see its Read_Me sheet): it is for "
               "development and demonstration, not measured Ludhiana traffic. Don't report these results as real observations.")

# ---------------- sidebar ----------------
st.sidebar.header("Select a moment")
seg = st.sidebar.selectbox("Road segment", segments)
seg_df = df[df[LOC_COL] == seg].dropna(subset=[SPEED_COL]).copy()
dmin, dmax = seg_df[TIME_COL].dt.date.min(), seg_df[TIME_COL].dt.date.max()
day = st.sidebar.date_input("Date", value=dmax, min_value=dmin, max_value=dmax)
tod = st.sidebar.slider("Time of day", min_value=time(0, 0), max_value=time(23, 55),
                        value=time(8, 30), step=timedelta(minutes=5))
ts = pd.Timestamp(datetime.combine(day, tod))
st.sidebar.caption(f"Forecast needs the previous {MIN_HISTORY} minutes of readings, so the first hour of the "
                   "dataset and the last 15 minutes can't be forecast / checked.")

tab1, tab2, tab3 = st.tabs(["🔮 Forecast", "📊 Traffic insights (EDA)", "🧪 Model performance"])


# ---------------- tab 1: forecast ----------------
def render_forecast():
    try:
        res = get_prediction(seg, ts)
    except Exception as e:
        st.warning(f"Cannot forecast for this moment: {e}")
        return

    fts = pd.Timestamp(res["forecast_for"])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Speed now", f"{res['current_speed']} km/h")
    c1.markdown(badge(res["condition_current"]), unsafe_allow_html=True)
    c2.metric(f"Predicted speed @ {fts:%H:%M}", f"{res['predicted_speed']} km/h",
              f"{res['predicted_speed'] - res['current_speed']:+.1f} km/h")
    c2.markdown(badge(res["condition_predicted"]), unsafe_allow_html=True)
    c3.metric("Congestion index now", f"{res['current_congestion_index']:.2f}")
    c3.metric(f"Predicted index @ {fts:%H:%M}", f"{res['predicted_congestion_index']:.2f}",
              f"{res['predicted_congestion_index'] - res['current_congestion_index']:+.2f}", delta_color="inverse")
    if res.get("actual_next_speed") is not None:
        c4.metric("Actual speed (replay)", f"{res['actual_next_speed']} km/h",
                  f"forecast error {res['predicted_speed'] - res['actual_next_speed']:+.1f}", delta_color="off")
        c4.metric("Actual index (replay)", f"{res['actual_next_congestion_index']:.2f}",
                  f"forecast error {res['predicted_congestion_index'] - res['actual_next_congestion_index']:+.2f}",
                  delta_color="off")

    win = seg_df[(seg_df[TIME_COL] > ts - pd.Timedelta("2h")) & (seg_df[TIME_COL] <= ts)]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("Speed (km/h)", "Congestion index"))
    fig.add_trace(go.Scatter(x=win[TIME_COL], y=win[SPEED_COL], name="Actual", mode="lines",
                             line=dict(width=2.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=[fts], y=[res["predicted_speed"]], name="Predicted (t+15 min)", mode="markers",
                             marker=dict(size=16, symbol="star", color=CONDITION_COLORS[res["condition_predicted"]],
                                         line=dict(width=1, color="black"))), row=1, col=1)
    fig.add_trace(go.Scatter(x=win[TIME_COL], y=win[CI_COL], name="Actual index", mode="lines",
                             line=dict(width=2.5), showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=[fts], y=[res["predicted_congestion_index"]], name="Predicted index", mode="markers",
                             marker=dict(size=16, symbol="star", color=CONDITION_COLORS[res["condition_predicted"]],
                                         line=dict(width=1, color="black")), showlegend=False), row=2, col=1)
    if res.get("actual_next_speed") is not None:
        fig.add_trace(go.Scatter(x=[fts], y=[res["actual_next_speed"]], name="Actual (t+15 min)", mode="markers",
                                 marker=dict(size=11, symbol="circle-open", line=dict(width=3))), row=1, col=1)
        fig.add_trace(go.Scatter(x=[fts], y=[res["actual_next_congestion_index"]], mode="markers",
                                 marker=dict(size=11, symbol="circle-open", line=dict(width=3)),
                                 showlegend=False), row=2, col=1)
    for y, c in ((CI_MODERATE_FROM, CONDITION_COLORS["Moderate"]), (CI_HIGH_FROM, CONDITION_COLORS["High"])):
        fig.add_hline(y=y, line_dash="dot", line_color=c, row=2, col=1)
    fig.update_layout(height=560, margin=dict(t=40, b=10), legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, use_container_width=True)
    m = res["models"]
    st.caption(f"Models: speed → **{m['speed']}**, congestion → **{m['congestion']}** · Low < {CI_MODERATE_FROM} ≤ "
               f"Moderate < {CI_HIGH_FROM} ≤ High (same rule as the dataset).")


with tab1:
    render_forecast()

# ---------------- tab 2: EDA ----------------
with tab2:
    e = seg_df.assign(hour=seg_df[TIME_COL].dt.hour, dow=seg_df[TIME_COL].dt.dayofweek)
    e["weekend"] = e["dow"] >= 5

    left, right = st.columns(2)
    heat = e.pivot_table(index="dow", columns="hour", values=SPEED_COL, aggfunc="mean")
    heat.index = [DAYS[i] for i in heat.index]
    left.plotly_chart(px.imshow(heat, color_continuous_scale="RdYlGn", aspect="auto",
                                labels=dict(x="Hour", y="Day", color="km/h"),
                                title=f"Average speed by day & hour — {seg}"), use_container_width=True)
    wk = e.groupby(["weekend", "hour"])[SPEED_COL].mean().reset_index()
    wk["Type"] = wk["weekend"].map({False: "Weekday", True: "Weekend"})
    right.plotly_chart(px.line(wk, x="hour", y=SPEED_COL, color="Type", markers=True,
                               title=f"Weekday vs weekend — {seg}",
                               labels={SPEED_COL: "Avg speed (km/h)", "hour": "Hour"}), use_container_width=True)

    a, b = st.columns(2)
    segstats = df.dropna(subset=[SPEED_COL]).groupby(LOC_COL).agg(
        avg_speed=(SPEED_COL, "mean"), avg_volume=(VOL_COL, "mean"),
        avg_occupancy=(OCC_COL, "mean"), avg_ci=(CI_COL, "mean")).reset_index()
    a.plotly_chart(px.bar(segstats.sort_values("avg_speed"), x=LOC_COL, y="avg_speed", color="avg_speed",
                          color_continuous_scale="RdYlGn", title="Average speed by road segment (km/h)"),
                   use_container_width=True)
    share = df.groupby([LOC_COL, "condition"], observed=True).size().reset_index(name="n")
    share["share"] = share["n"] / share.groupby(LOC_COL)["n"].transform("sum")
    b.plotly_chart(px.bar(share, x=LOC_COL, y="share", color="condition", barmode="stack",
                          category_orders={"condition": CONDITION_ORDER}, color_discrete_map=CONDITION_COLORS,
                          title="Share of time in each congestion level"), use_container_width=True)

    wd = e[~e["weekend"]].groupby("hour")[SPEED_COL].mean()
    we = e[e["weekend"]].groupby("hour")[SPEED_COL].mean()
    st.subheader("Key insights")
    st.info(f"**{seg}** — slowest weekday hour: **{wd.idxmin():02d}:00** ({wd.min():.1f} km/h) · "
            f"slowest weekend hour: **{we.idxmin():02d}:00** ({we.min():.1f} km/h) · "
            f"weekends average **{we.mean() - wd.mean():+.1f} km/h** vs weekdays.")
    slow = segstats.sort_values("avg_speed").iloc[0]
    st.info(f"Slowest segment overall: **{slow[LOC_COL]}** ({slow['avg_speed']:.1f} km/h average).")

# ---------------- tab 3: model performance ----------------
with tab3:
    m = read_json(REPORTS / "metrics.json")
    if not m:
        st.warning("Run `python run_pipeline.py` to generate model metrics.")
    else:
        sp = m["split"]
        st.success(f"Trained on {sp['train_period'][0][:10]} → {sp['train_period'][1][:16]} · "
                   f"tested on {sp['test_period'][0][:16]} → {sp['test_period'][1][:16]} (time-based split, no shuffling)")
        names = {"speed": "Speed (km/h)", "congestion": "Congestion index (0–1)"}
        cols = st.columns(2)
        for col, key in zip(cols, ["speed", "congestion"]):
            t = m["targets"][key]
            tab = pd.DataFrame(t["results"]).set_index("model")
            col.subheader(names[key])
            col.dataframe(tab[["MAE", "RMSE", "R2", "fit_seconds"]].round(3), use_container_width=True)
            col.plotly_chart(px.bar(tab.reset_index(), x="model", y="RMSE", color="model",
                                    title=f"RMSE — {names[key]} (lower is better)"), use_container_width=True)
        c = m["condition"]
        st.markdown(f"**Low / Moderate / High from the forecast index** — model accuracy **{c['model_accuracy']:.1%}** "
                    f"(macro-F1 {c['model_macro_f1']:.3f}) vs persistence baseline {c['baseline_accuracy']:.1%} "
                    f"(macro-F1 {c['baseline_macro_f1']:.3f}).")

        target = st.radio("Show details for", ["speed", "congestion"], horizontal=True, format_func=names.get)
        i1, i2 = st.columns(2)
        ipath = REPORTS / f"feature_importance_{target}.csv"
        if ipath.exists():
            top = pd.read_csv(ipath).head(15).iloc[::-1]
            i1.plotly_chart(px.bar(top, x="importance", y="feature", orientation="h",
                                   title=f"Top features ({m['targets'][target]['importance_model']})"),
                            use_container_width=True)
        ppath = REPORTS / "test_predictions.csv"
        if ppath.exists():
            tp = pd.read_csv(ppath, parse_dates=[TIME_COL])
            tp = tp[tp[LOC_COL] == seg]
            tp = tp[tp[TIME_COL] >= tp[TIME_COL].max() - pd.Timedelta("1D")]
            f2 = go.Figure()
            f2.add_trace(go.Scatter(x=tp[TIME_COL], y=tp[f"actual_{target}"], name="Actual", mode="lines"))
            f2.add_trace(go.Scatter(x=tp[TIME_COL], y=tp[f"pred_{target}"], name="Predicted (t+15)",
                                    mode="lines", line=dict(dash="dot")))
            f2.update_layout(title=f"Actual vs predicted — {seg}, last 24 h of test set", height=420)
            i2.plotly_chart(f2, use_container_width=True)
