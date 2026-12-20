"""Why did the model warn? CatBoost's built-in SHAP values, no extra install."""
import pandas as pd
from catboost import Pool

def shap_table(model, X):
    sv = model.get_feature_importance(Pool(X), type="ShapValues")
    return pd.DataFrame(sv[:, :-1], columns=X.columns, index=X.index)

def global_importance(model, X):
    return shap_table(model, X).abs().mean().sort_values(ascending=False)

def top_reasons(model, X_row, k=3):
    """Top k features pushing this one row toward a warning (positive) or away (negative)."""
    s = shap_table(model, X_row).iloc[0]
    return s.reindex(s.abs().sort_values(ascending=False).index)[:k]
