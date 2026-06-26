from pathlib import Path

RANDOM_SEED = 42
TEST_SIZE = 0.20
TARGET_COLUMN = "churn"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"

MODEL_FILE = ARTIFACT_DIR / "best_churn_model.joblib"
META_FILE = ARTIFACT_DIR / "churn_model_metadata.joblib"
RESULT_FILE = ARTIFACT_DIR / "model_comparison.csv"

DATA_CANDIDATES = [
    DATA_DIR / "Sales - Marketing customer dataset.csv",
    DATA_DIR / "sales_marketing_customer_dataset.csv",
    DATA_DIR / "sales_and_marketing_customer.csv",
    PROJECT_ROOT / "Sales - Marketing customer dataset.csv",
    PROJECT_ROOT / "sales_marketing_customer_dataset.csv",
]