"""All settings in one place."""
from pathlib import Path

VERY_POOR = 300   # daily AQI above this = Very Poor or worse
SEVERE = 400
MIN_HOURS = 18    # a day needs 75% of its hours to count
TRAIN_END, VAL_END = "2022-12-31", "2023-12-31"   # test = everything after
LAT, LON = 28.61, 77.21

def paths(root):
    root = Path(root)
    out = root / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    return root / "data" / "raw", out
