import json
import joblib

from .settings import (
    TEST_FILE, MODEL_PATH, FINAL_THRESHOLD,
    TABLES_DIR, TEST_METRICS_PATH
)
from .io import load_census_csv, basic_clean
from .preprocess import build_features
from .evaluate import evaluate_binary

def main():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    edu_map = bundle["edu_map"]

    df_test = basic_clean(load_census_csv(TEST_FILE))
    df_test = build_features(df_test, edu_map)

    X_test = df_test.drop(columns=["income"])
    y_test = df_test["income"]

    y_proba = model.predict_proba(X_test)[:, 1]
    results = evaluate_binary(y_test, y_proba, FINAL_THRESHOLD)

    with open(TEST_METRICS_PATH, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Saved: {TEST_METRICS_PATH}")
    print(f"ROC-AUC: {results['roc_auc']:.3f}")
    print(f"PR-AUC:  {results['pr_auc']:.3f}")

if __name__ == "__main__":
    main()
