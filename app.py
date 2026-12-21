"""Dashboard: streamlit run app.py   (reads the small files in ./artifacts)"""
from pathlib import Path
import pandas as pd
import streamlit as st

A = Path(__file__).parent / "artifacts"
st.set_page_config(page_title="Delhi Air Quality Early Warning", layout="wide")
st.title("Delhi Air Quality Early Warning")
st.caption("Will tomorrow's daily AQI be Very Poor or worse (above 300)? CPCB stations: DTU, IHBAS, ITO, Sirifort.")

daily = pd.read_csv(A / "daily_aqi.csv", parse_dates=["date"])
pred = pd.read_csv(A / "predictions_h1.csv", parse_dates=["target_date"])
tab1, tab2, tab3 = st.tabs(["Air quality history", "Alert trade-off", "Model results"])

with tab1:
    c1, c2 = st.columns(2)
    stations = c1.multiselect("Stations", sorted(daily.station.unique()), default=["ito"])
    years = c2.slider("Years", int(daily.date.dt.year.min()), int(daily.date.dt.year.max()), (2023, 2025))
    d = daily[daily.station.isin(stations) & daily.date.dt.year.between(*years)]
    st.line_chart(d.pivot(index="date", columns="station", values="aqi"))
    share = (d.aqi > 300).groupby(d.date.dt.month).mean().rename("Share of Very Poor+ days")
    st.bar_chart(share)

with tab2:
    st.write("Move the threshold to see how many bad days are caught versus how many false alarms you accept. "
             "Test period 2024-25, 1-day horizon.")
    t = st.slider("Warn when model probability is at least", 0.05, 0.95, 0.50, 0.01)
    warn = pred.prob >= t
    bad = pred.target == 1
    caught, missed, false_alarms = int((warn & bad).sum()), int((~warn & bad).sum()), int((warn & ~bad).sum())
    m = st.columns(4)
    m[0].metric("Bad days caught", f"{caught / max(bad.sum(), 1):.1%}")
    m[1].metric("Warnings that were right", f"{caught / max(warn.sum(), 1):.1%}")
    m[2].metric("Missed bad days", missed)
    m[3].metric("False alarms", false_alarms)
    st.caption("Counts are station-days. The test period is the same data used to draw these curves, "
               "so use it to understand the trade-off, not to pick a final threshold.")

with tab3:
    for h in (1, 2, 3):
        st.subheader(f"{h} day{'s' if h > 1 else ''} ahead")
        st.dataframe(pd.read_csv(A / f"test_h{h}.csv", index_col=0).round(3))
