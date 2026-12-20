"""Compare models on validation, then score the winner once on the test period."""
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_score, recall_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from . import config as C
from .features import FEATURE_DROP

def split(df):
    d = df.target_date
    return (df[d <= C.TRAIN_END], df[(d > C.TRAIN_END) & (d <= C.VAL_END)], df[d > C.VAL_END])

def scores(part, pred, prob=None):
    severe = part.next_aqi > C.SEVERE
    return {"recall": recall_score(part.target, pred), "precision": precision_score(part.target, pred, zero_division=0),
            "f1": f1_score(part.target, pred), "pr_auc": None if prob is None else average_precision_score(part.target, prob),
            "missed": int(((np.asarray(part.target) == 1) & ~np.asarray(pred)).sum()),
            "false_alarms": int(((np.asarray(part.target) == 0) & np.asarray(pred)).sum()),
            "severe_recall": pred[severe].mean() if severe.any() else None, "severe_rows": int(severe.sum())}

def pick_cut(y, p, miss_cost=None):
    """Threshold maximising F1, or minimising miss_cost*missed + false_alarms."""
    def value(t):
        pred = p >= t
        if miss_cost is None:
            return f1_score(y, pred)
        y_ = np.asarray(y)
        return -(miss_cost * ((y_ == 1) & ~pred).sum() + ((y_ == 0) & pred).sum())
    return max(np.arange(0.05, 0.96, 0.01), key=value)

def run(df, out, miss_cost=None, tag=""):
    train, val, test = split(df)
    cols = [c for c in df.columns if c not in FEATURE_DROP]
    models = {
        "logistic": make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=2000)),
        "random_forest": make_pipeline(SimpleImputer(), RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, random_state=42, n_jobs=-1)),
        "catboost": CatBoostClassifier(iterations=500, depth=5, learning_rate=0.03, random_seed=42, verbose=0),
    }
    table = {"baseline (tomorrow = today)": scores(val, (val.aqi > C.VERY_POOR).to_numpy())}
    cuts = {}
    for name, m in models.items():
        m.fit(train[cols], train.target)
        p = m.predict_proba(val[cols])[:, 1]
        cuts[name] = pick_cut(val.target, p, miss_cost)
        table[name] = scores(val, p >= cuts[name], p)
    val_table = pd.DataFrame(table).T
    best = val_table.drop(index="baseline (tomorrow = today)").pr_auc.astype(float).idxmax()
    p = models[best].predict_proba(test[cols])[:, 1]
    test_table = pd.DataFrame({
        "baseline": scores(test, (test.aqi > C.VERY_POOR).to_numpy()),
        best: scores(test, p >= cuts[best], p)}).T
    val_table.to_csv(out / f"validation{tag}.csv")
    test_table.to_csv(out / f"test{tag}.csv")
    test[["date", "target_date", "station", "target", "next_aqi"]].assign(prob=p).to_csv(out / f"predictions{tag}.csv", index=False)
    joblib.dump({"model": models[best], "features": cols, "threshold": float(cuts[best]), "catboost": models["catboost"], "best": best}, out / f"model{tag}.joblib")
    return val_table, test_table
