import numpy as np
from src import evaluate

def test_gain_is_positive_when_model_is_better():
    rng = np.random.default_rng(0)
    n = 400; dates = np.repeat(np.arange(100), 4)
    y = rng.integers(0, 2, n)
    model = y.astype(bool)                      # perfect
    base = rng.integers(0, 2, n).astype(bool)   # coin flip
    out = evaluate.bootstrap_gain(dates, y, model, base, n=300)
    assert out.loc["f1_gain", "ci_low"] > 0

def test_calibration_of_calibrated_probabilities_is_small():
    rng = np.random.default_rng(1)
    p = rng.random(20000); y = rng.random(20000) < p
    _, brier, ece = evaluate.calibration(y, p)
    assert ece < 0.03 and brier < 0.2
