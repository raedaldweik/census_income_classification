import joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import HistGradientBoostingClassifier

from .settings import TRAIN_FILE, MODEL_DIR, MODEL_PATH, RANDOM_STATE
from .io import load_census_csv, basic_clean
from .preprocess import build_features, get_edu_map

def train() -> dict:
    """Train final pipeline on full training data and save a bundle."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    df = basic_clean(load_census_csv(TRAIN_FILE))
    edu_map = get_edu_map()
    df = build_features(df, edu_map)

    X = df.drop(columns=["income"])
    y = df["income"]

    categorical_features = X.select_dtypes(include=["object", "category"]).columns

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features)
        ],
        remainder="passthrough"
    )

    pipeline = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", HistGradientBoostingClassifier(
            max_depth=6,
            learning_rate=0.05,
            max_iter=300,
            random_state=RANDOM_STATE
        ))
    ])

    pipeline.fit(X, y)

    bundle = {"model": pipeline, "edu_map": edu_map}
    joblib.dump(bundle, MODEL_PATH)

    return bundle

if __name__ == "__main__":
    train()
    print(f"Saved model bundle to: {MODEL_PATH}")
