import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier


def assemble_models(preprocessor, class_weight="balanced", seed=42) -> dict:
    """Menyediakan 3 model sesuai kategori soal: konvensional, bagging, dan voting."""
    logistic = LogisticRegression(
        max_iter=1500,
        class_weight=class_weight,
        solver="liblinear",
        random_state=seed,
    )

    forest = RandomForestClassifier(
        n_estimators=150,
        class_weight=class_weight,
        random_state=seed,
        n_jobs=-1,
    )

    voter = VotingClassifier(
        estimators=[
            ("lr", LogisticRegression(max_iter=1500, class_weight=class_weight, solver="liblinear", random_state=seed)),
            ("knn", KNeighborsClassifier(n_neighbors=7)),
            ("dt", DecisionTreeClassifier(max_depth=8, class_weight=class_weight, random_state=seed)),
        ],
        voting="soft",
        n_jobs=-1,
    )

    return {
        "Conventional_LogisticRegression": Pipeline([("prep", clone(preprocessor)), ("clf", logistic)]),
        "Bagging_RandomForest": Pipeline([("prep", clone(preprocessor)), ("clf", forest)]),
        "Voting_LR_KNN_DT": Pipeline([("prep", clone(preprocessor)), ("clf", voter)]),
    }


def get_parameter_grid() -> dict:
    """Grid ringkas agar tuning tetap realistis untuk dataset 15.000 baris."""
    return {
        "Conventional_LogisticRegression": {
            "clf__C": [0.1, 1, 10],
            "clf__penalty": ["l1", "l2"],
            "clf__solver": ["liblinear"],
        },
        "Bagging_RandomForest": {
            "clf__n_estimators": [120, 200],
            "clf__max_depth": [None, 10, 18],
            "clf__min_samples_split": [2, 6],
            "clf__min_samples_leaf": [1, 3],
            "clf__max_features": ["sqrt", "log2"],
        },
        "Voting_LR_KNN_DT": {
            "clf__voting": ["soft"],
            "clf__weights": [None, [2, 1, 1], [1, 2, 1], [1, 1, 2]],
            "clf__lr__C": [0.5, 1.0],
            "clf__knn__n_neighbors": [5, 9],
            "clf__dt__max_depth": [6, 10],
        },
    }


def _map_transformed_name(transformed_name: str, original_features: list) -> str:
    """Mengembalikan nama fitur asli dari nama fitur hasil ColumnTransformer."""
    if "__" in transformed_name:
        short_name = transformed_name.split("__", 1)[1]
    else:
        short_name = transformed_name

    for candidate in sorted(original_features, key=len, reverse=True):
        if short_name == candidate or short_name.startswith(candidate + "_"):
            return candidate
    return short_name


def extract_forest_importance(fitted_pipeline, original_features: list) -> pd.DataFrame:
    """Mengambil feature importance dari pipeline Random Forest."""
    preprocessor = fitted_pipeline.named_steps["prep"]
    forest = fitted_pipeline.named_steps["clf"]

    try:
        transformed_names = preprocessor.get_feature_names_out()
    except Exception:
        transformed_names = [f"feature_{idx}" for idx in range(len(forest.feature_importances_))]

    table = pd.DataFrame(
        {
            "transformed_feature": transformed_names,
            "importance": forest.feature_importances_,
        }
    )
    table["source_feature"] = table["transformed_feature"].apply(
        lambda value: _map_transformed_name(str(value), original_features)
    )
    table = table.sort_values("importance", ascending=False).reset_index(drop=True)
    return table