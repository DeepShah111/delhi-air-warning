"""Features use only information known by the end of day t; target is day t+1."""
import numpy as np
import pandas as pd
from . import config as C

def build(daily, weather, horizon=1):
    df = daily.merge(weather, on="date", how="left").sort_values(["station", "date"])
    g = df.groupby("station")["aqi"]
    for k in (1, 2, 3, 7):
        df[f"lag_{k}"] = g.shift(k)
    for w in (3, 7):
        df[f"roll_{w}"] = g.transform(lambda s: s.rolling(w, min_periods=2).mean())
    df["change_1d"] = df.aqi - df.lag_1
    city = df.groupby("date").aqi.mean()
    df["city_aqi"] = df.date.map(city)
    angle = 2 * np.pi * df.date.dt.dayofyear / 365.25
    df["season_sin"], df["season_cos"] = np.sin(angle), np.cos(angle)
    wd = np.radians(df.pop("wind_direction_10m_dominant"))
    df["wind_sin"], df["wind_cos"] = np.sin(wd), np.cos(wd)
    nxt = g.shift(-horizon)
    df["target"] = (nxt > C.VERY_POOR).astype(float).where(nxt.notna())
    df["next_aqi"] = nxt
    df["target_date"] = df.date + pd.Timedelta(days=horizon)
    return df.dropna(subset=["aqi", "target"])

FEATURE_DROP = ["date", "station", "target", "next_aqi", "target_date"]
