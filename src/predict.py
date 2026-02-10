import joblib
import pandas as pd

from .settings import MODEL_PATH, FINAL_THRESHOLD
from .preprocess import build_features

def load_bundle() -> dict:
    return joblib.load(MODEL_PATH)

def predict(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Predict probability + class for a raw dataframe that already contains the same
    raw columns (age, education, weeks_worked_in_year, etc.).
    """
    bundle = load_bundle()
    model = bundle["model"]
    edu_map = bundle["edu_map"]

    df_fe = build_features(df_raw, edu_map)
    proba = model.predict_proba(df_fe)[:, 1]
    pred = (proba >= FINAL_THRESHOLD).astype(int)

    out = df_raw.copy()
    out["p_income_gt_50k"] = proba
    out["pred_income_gt_50k"] = pred
    return out
