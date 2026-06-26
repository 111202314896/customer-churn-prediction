import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


def normalize_headers(frame: pd.DataFrame) -> pd.DataFrame:
    """Merapikan nama kolom agar konsisten lower_snake_case."""
    output = frame.copy()
    output.columns = [
        re.sub(r"_+", "_", re.sub(r"[^0-9a-zA-Z]+", "_", str(col).strip())).strip("_").lower()
        for col in output.columns
    ]
    return output


def find_csv_file(candidates):
    """Mengambil file dataset dari daftar kandidat path."""
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Dataset belum ditemukan. Letakkan file CSV pada folder data/ "
        "dengan nama 'Sales - Marketing customer dataset.csv'."
    )


def split_columns_by_type(frame: pd.DataFrame):
    """Memisahkan kolom numerik dan kategorikal."""
    numeric_cols = frame.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [col for col in frame.columns if col not in numeric_cols]
    return numeric_cols, categorical_cols


def _safe_ratio(numerator, denominator):
    denominator = denominator.replace(0, np.nan) if isinstance(denominator, pd.Series) else denominator
    result = numerator / denominator
    return result.replace([np.inf, -np.inf], np.nan)


def build_customer_features(frame: pd.DataFrame, reference_date=None) -> pd.DataFrame:
    """Membersihkan kolom teknis dan menambah fitur perilaku pelanggan."""
    data = frame.copy()

    if "signup_date" in data.columns:
        data["signup_date"] = pd.to_datetime(data["signup_date"], errors="coerce")
    if "last_purchase_date" in data.columns:
        data["last_purchase_date"] = pd.to_datetime(data["last_purchase_date"], errors="coerce")

    if reference_date is None:
        date_sources = []
        if "last_purchase_date" in data.columns:
            date_sources.append(data["last_purchase_date"])
        if "signup_date" in data.columns:
            date_sources.append(data["signup_date"])
        reference_date = pd.concat(date_sources).max() if date_sources else pd.Timestamp.today()

    if "signup_date" in data.columns:
        data["customer_tenure_days"] = (reference_date - data["signup_date"]).dt.days
        data["signup_month"] = data["signup_date"].dt.month
        data["signup_year"] = data["signup_date"].dt.year

    if "last_purchase_date" in data.columns:
        data["days_after_last_purchase"] = (reference_date - data["last_purchase_date"]).dt.days
        data["last_purchase_month"] = data["last_purchase_date"].dt.month

    if {"last_purchase_date", "signup_date"}.issubset(data.columns):
        data["first_to_last_purchase_days"] = (data["last_purchase_date"] - data["signup_date"]).dt.days

    if {"total_spent", "total_visits"}.issubset(data.columns):
        data["spent_per_visit"] = _safe_ratio(data["total_spent"], data["total_visits"])

    if {"total_spent", "last_3_month_purchase_freq"}.issubset(data.columns):
        data["spent_per_recent_purchase"] = _safe_ratio(data["total_spent"], data["last_3_month_purchase_freq"])

    if {"avg_session_time", "pages_per_session"}.issubset(data.columns):
        data["session_depth_score"] = data["avg_session_time"] * data["pages_per_session"]

    if {"email_open_rate", "email_click_rate"}.issubset(data.columns):
        data["email_response_score"] = data["email_open_rate"] * data["email_click_rate"]

    if {"support_tickets", "total_visits"}.issubset(data.columns):
        data["support_ticket_rate"] = _safe_ratio(data["support_tickets"], data["total_visits"])

    if "coupon_code" in data.columns:
        data["has_coupon_code"] = data["coupon_code"].notna().astype(int)

    removable_cols = [
        "customer_id",
        "signup_date",
        "last_purchase_date",
        "coupon_code",
    ]
    data = data.drop(columns=[col for col in removable_cols if col in data.columns], errors="ignore")
    return data


class IQRClipper(BaseEstimator, TransformerMixin):
    """Winsorizing ringan memakai batas IQR dari data latih."""
    def __init__(self, factor=1.5):
        self.factor = factor

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(arr, 25, axis=0)
        q3 = np.nanpercentile(arr, 75, axis=0)
        iqr = q3 - q1
        self.lower_ = q1 - self.factor * iqr
        self.upper_ = q3 + self.factor * iqr
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float)
        return np.clip(arr, self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            return np.array([f"x{idx}" for idx in range(len(self.lower_))], dtype=object)
        return np.asarray(input_features, dtype=object)


def make_direct_adapter(features: pd.DataFrame) -> ColumnTransformer:
    """Adapter teknis untuk baseline: imputasi sederhana + ordinal encoding, tanpa scaling."""
    numeric_cols, categorical_cols = split_columns_by_type(features)

    numeric_pipe = Pipeline(
        steps=[
            ("fill_num", SimpleImputer(strategy="median")),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("fill_cat", SimpleImputer(strategy="most_frequent")),
            ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )



def _dense_onehot_encoder():
    """Membuat OneHotEncoder dense yang kompatibel dengan beberapa versi scikit-learn."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)

def make_clean_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    """Preprocessing penuh: imputasi, outlier clipping, scaling, dan one-hot encoding."""
    numeric_cols, categorical_cols = split_columns_by_type(features)

    numeric_pipe = Pipeline(
        steps=[
            ("fill_num", SimpleImputer(strategy="median")),
            ("iqr_clip", IQRClipper(factor=1.5)),
            ("scale", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("fill_cat", SimpleImputer(strategy="most_frequent")),
            ("onehot", _dense_onehot_encoder()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def summarize_outliers_iqr(features: pd.DataFrame) -> pd.DataFrame:
    """Membuat ringkasan outlier per kolom numerik."""
    numeric_cols, _ = split_columns_by_type(features)
    rows = []
    for col in numeric_cols:
        series = pd.to_numeric(features[col], errors="coerce")
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        count = ((series < lower) | (series > upper)).sum()
        rows.append(
            {
                "feature": col,
                "lower_limit": lower,
                "upper_limit": upper,
                "outlier_count": int(count),
                "outlier_percent": round(count / len(features) * 100, 2),
            }
        )
    return pd.DataFrame(rows).sort_values("outlier_count", ascending=False).reset_index(drop=True)


def pick_top_original_features(importance_table: pd.DataFrame, min_features=8, top_n=18) -> list:
    """Memilih fitur asli berdasarkan akumulasi feature importance."""
    if importance_table.empty:
        return []

    selected = (
        importance_table.groupby("source_feature", as_index=False)["importance"]
        .sum()
        .sort_values("importance", ascending=False)
        .head(top_n)["source_feature"]
        .tolist()
    )

    if len(selected) < min_features:
        selected = (
            importance_table.groupby("source_feature", as_index=False)["importance"]
            .sum()
            .sort_values("importance", ascending=False)
            .head(min_features)["source_feature"]
            .tolist()
        )

    return selected