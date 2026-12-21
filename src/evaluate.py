"""How sure are we? Bootstrap confidence intervals and calibration."""
import numpy as np
import pandas as pd

def _counts(y, pred):
    y, pred = np.asarray(y) == 1, np.asarray(pred)
    return (y & pred), (~y & pred), (y & ~pred)   # tp, fp, fn

def bootstrap_gain(dates, y, model_pred, base_pred, n=2000, seed=42):
    """Model minus baseline recall/F1, resampling whole DAYS (stations on one day are correlated)."""
    d = pd.DataFrame({"date": np.asarray(dates)})
    for k, pred in (("m", model_pred), ("b", base_pred)):
        for name, arr in zip(("tp", "fp", "fn"), _counts(y, pred)):
            d[f"{k}_{name}"] = arr
    per_day = d.groupby("date").sum().to_numpy()                # one row per day
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per_day), size=(n, len(per_day)))
    s = per_day[idx].sum(axis=1)                                # n x 6 totals
    mtp, mfp, mfn, btp, bfp, bfn = s.T
    recall = mtp / (mtp + mfn) - btp / (btp + bfn)
    f1 = 2 * mtp / (2 * mtp + mfp + mfn) - 2 * btp / (2 * btp + bfp + bfn)
    ci = lambda x: (float(np.mean(x)), *np.percentile(x, [2.5, 97.5]))
    return pd.DataFrame({"recall_gain": ci(recall), "f1_gain": ci(f1)},
                        index=["mean", "ci_low", "ci_high"]).T

def calibration(y, prob, bins=10):
    """Predicted risk vs how often the day really was bad, plus Brier score and ECE."""
    y, prob = np.asarray(y, float), np.asarray(prob, float)
    b = np.minimum((prob * bins).astype(int), bins - 1)
    t = pd.DataFrame({"bin": b, "pred": prob, "obs": y}).groupby("bin").agg(
        predicted=("pred", "mean"), observed=("obs", "mean"), days=("obs", "size"))
    ece = float((t.days * (t.predicted - t.observed).abs()).sum() / t.days.sum())
    return t, float(np.mean((prob - y) ** 2)), ece
