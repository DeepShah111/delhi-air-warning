import numpy as np
import pandas as pd
from src import config as C, data, features

def toy(n=40):
    d = pd.date_range("2024-01-01", periods=n)
    aqi = np.where(np.arange(n) % 5 == 0, 350.0, 100.0)
    return pd.DataFrame({"date": d, "aqi": aqi, "hours": 24, "station": "a"})

def weather(d):
    w = pd.DataFrame({"date": d.date})
    for c in ["temperature_2m_mean", "relative_humidity_2m_mean", "precipitation_sum",
              "wind_speed_10m_max", "wind_direction_10m_dominant"]:
        w[c] = 1.0
    return w

def test_target_is_next_day_and_lags_are_past():
    d = toy(); df = features.build(d, weather(d)).set_index("date")
    t = pd.Timestamp("2024-01-10")
    assert df.loc[t, "target"] == float(d.set_index("date").aqi[t + pd.Timedelta(days=1)] > C.VERY_POOR)
    assert df.loc[t, "lag_1"] == d.set_index("date").aqi[t - pd.Timedelta(days=1)]

def test_horizon_moves_target_date():
    d = toy(); df = features.build(d, weather(d), horizon=3)
    assert ((df.target_date - df.date).dt.days == 3).all()

def test_grid_reader(tmp_path):
    rows = ["Year,2017"] + ["January-2017," + ",".join(f"H{i}" for i in range(24))]
    rows += ["1," + ",".join(["350"] * 24), "31," + ",".join(["100"] * 24)]
    p = tmp_path / "x_old.csv"; p.write_text("\n".join(rows))
    out = data.read_grid(p)
    assert out.aqi.tolist() == [350.0, 100.0]

def test_pm25_converted_to_aqi(tmp_path):
    t = pd.date_range("2024-01-01", periods=96, freq="15min")
    pd.DataFrame({"Timestamp": t.strftime("%Y-%m-%dT%H:%M:%S+0000"),
                  "PM2.5 (µg/m³)": 130.0, "PM10 (µg/m³)": 100.0}).to_csv(tmp_path / "x_new.csv", index=False)
    out = data.read_15min(tmp_path / "x_new.csv")
    assert abs(out.aqi.iloc[0] - (300 + 10 / 130 * 100)) < 1
