import pandas as pd
from .settings import PERM_IMPORTANCE_PATH

def load_feature_importance() -> pd.DataFrame:
    return pd.read_csv(PERM_IMPORTANCE_PATH)

if __name__ == "__main__":
    df = load_feature_importance()
    print(df.head(10))
