from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

MODEL_DIR = OUTPUT_DIR / "model"
TABLES_DIR = OUTPUT_DIR / "tables"
FIGURES_DIR = OUTPUT_DIR / "figures"

# Data files
TRAIN_FILE = DATA_DIR / "census_income_learn.csv"
TEST_FILE = DATA_DIR / "census_income_test.csv"

# Artifacts
MODEL_PATH = MODEL_DIR / "final_model.joblib"
PERM_IMPORTANCE_PATH = TABLES_DIR / "permutation_importance.csv"
TEST_METRICS_PATH = TABLES_DIR / "test_metrics.json"

# Reproducibility / inference
FINAL_THRESHOLD = 0.328241994661277
RANDOM_STATE = 42
