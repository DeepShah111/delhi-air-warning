"""Read both file formats into one daily AQI table, and fetch weather.
Name files <station>_<anything>.csv, e.g. ito_2017-2023.csv and ito_2024-25.csv."""
import csv
import re
from datetime import date
import numpy as np
import pandas as pd
import requests
from . import config as C

def read_grid(path):
    """2017-2023 files: one block per month, rows = day, columns = hour, values = AQI."""
    rows, month = [], None
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.reader(f):
            head = r[0].strip() if r else ""
            if re.fullmatch(r"[A-Za-z]+-\d{4}", head):
                month = pd.to_datetime(head, format="%B-%Y")
            elif head.isdigit() and month is not None:
                try:
                    day = date(month.year, month.month, int(head))
                except ValueError:      # e.g. 30 February
                    continue
                v = pd.to_numeric(pd.Series(r[1:25]), errors="coerce")
                v = v[v.between(1, 500)]
                rows.append((pd.Timestamp(day), v.mean() if len(v) >= C.MIN_HOURS else np.nan, len(v)))
    return pd.DataFrame(rows, columns=["date", "aqi", "hours"])

def read_15min(path):
    """2024-25 files: pollutant concentrations. Convert daily PM averages to AQI."""
    cols = {"Timestamp": "time", "PM2.5 (µg/m³)": "pm25", "PM10 (µg/m³)": "pm10"}
    df = pd.read_csv(path, usecols=list(cols)).rename(columns=cols)
    df["time"] = pd.to_datetime(df.time.str[:19])   # keep the clock time as written
    df = df.set_index("time")[["pm25", "pm10"]]
    hourly = df.where((df > 0) & (df < 1000)).resample("h").mean()
    count = hourly.resample("D").count()
    day = hourly.resample("D").mean().where(count >= C.MIN_HOURS)
    index = [0, 50, 100, 200, 300, 400, 500]        # CPCB breakpoints
    sub = pd.DataFrame({
        "pm25": np.interp(day.pm25, [0, 30, 60, 90, 120, 250, 380], index),
        "pm10": np.interp(day.pm10, [0, 50, 100, 250, 350, 430, 510], index)}, index=day.index)
    return pd.DataFrame({"date": day.index, "aqi": sub.max(axis=1).to_numpy(),
                         "hours": count.max(axis=1).to_numpy()})

def load_daily(raw_dir):
    files = sorted(raw_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files in {raw_dir}")
    parts = []
    for p in files:
        with open(p, encoding="utf-8-sig") as f:
            reader = read_grid if f.readline().startswith("Year") else read_15min
        parts.append(reader(p).assign(station=p.stem.split("_")[0].lower()))
    frames = []
    for name, g in pd.concat(parts).groupby("station"):
        g = g.drop_duplicates("date").set_index("date").sort_index().asfreq("D")
        frames.append(g.assign(station=name, hours=g.hours.fillna(0)))
    return pd.concat(frames).reset_index()

def load_weather(start, end):
    """Observed daily weather from the free Open-Meteo archive."""
    names = ["temperature_2m_mean", "relative_humidity_2m_mean", "precipitation_sum",
             "wind_speed_10m_max", "wind_direction_10m_dominant"]
    r = requests.get("https://archive-api.open-meteo.com/v1/archive", timeout=60, params={
        "latitude": C.LAT, "longitude": C.LON, "start_date": str(start.date()),
        "end_date": str(end.date()), "daily": ",".join(names), "timezone": "Asia/Kolkata"})
    r.raise_for_status()
    w = pd.DataFrame(r.json()["daily"]).rename(columns={"time": "date"})
    w["date"] = pd.to_datetime(w["date"])
    return w
