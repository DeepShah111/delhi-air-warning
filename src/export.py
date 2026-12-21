"""Run once in Colab: copies the small result files the dashboard needs into one folder."""
import shutil

def export(raw_dir, out, dest=None):
    from . import data
    dest = dest or out / "artifacts"
    dest.mkdir(exist_ok=True)
    data.load_daily(raw_dir)[["date", "station", "aqi"]].dropna().to_csv(dest / "daily_aqi.csv", index=False)
    for name in ["predictions_h1.csv", "test_h1.csv", "test_h2.csv", "test_h3.csv"]:
        shutil.copy(out / name, dest / name)
    return dest
