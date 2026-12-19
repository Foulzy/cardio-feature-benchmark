from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


@dataclass
class TrainingResult:
    """Результат обучения пайплайна Random Forest и оценки на отложенной выборке."""

    pipeline: Pipeline
    x_train: pd.DataFrame
    y_train: pd.Series
    x_test: pd.DataFrame
    y_test: pd.Series
    roc_auc: float
    original_features: list[str]
    transformed_to_original: list[str]
    test_size_ratio: float
    class_counts_train: dict[Any, int]
    class_counts_test: dict[Any, int]


def _resolve_feature_names_out(
    preprocessor: ColumnTransformer,
    numeric_features: list[str],
    categorical_features: list[str],
) -> list[str]:
    """Сопоставляет каждый выход ColumnTransformer с исходным столбцом в точном порядке входов леса."""
    mapped = list(numeric_features)
    if categorical_features:
        encoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
        infrequent = getattr(encoder, "infrequent_categories_", [None] * len(categorical_features))
        for column, levels, rare in zip(categorical_features, encoder.categories_, infrequent, strict=True):
            count = len(levels) if rare is None else len(levels) - len(rare) + 1
            mapped.extend([column] * count)
    return mapped


def train_random_forest(
    x: pd.DataFrame,
    y: pd.Series | np.ndarray,
    numeric_features: list[str] | tuple[str, ...] | None = None,
    categorical_features: list[str] | tuple[str, ...] | None = None,
    test_size: float = 0.2,
    seed: int = 42,
    n_estimators: int = 100,
    *, min_frequency: int | None = None,
) -> TrainingResult:
    """Обучает пайплайн предобработки + RandomForestClassifier и считает ROC-AUC на тесте."""
    if not isinstance(x, pd.DataFrame):
        raise TypeError("X должен быть pandas.DataFrame")

    y_series = (
        pd.Series(y, index=x.index).copy()
        if not isinstance(y, pd.Series)
        else y.loc[x.index].copy()
    )

    if numeric_features is None and categorical_features is None:
        num_cols = x.select_dtypes(include=["number", "bool"]).columns.tolist()
        cat_cols = [col for col in x.columns if col not in num_cols]
    else:
        num_cols = list(numeric_features) if numeric_features is not None else []
        cat_cols = list(categorical_features) if categorical_features is not None else []

    overlap = set(num_cols) & set(cat_cols)
    if overlap:
        raise ValueError(f"Признаки не могут быть одновременно числовыми и категориальными: {sorted(overlap)}")

    selected_set = set(num_cols) | set(cat_cols)
    original_features = [col for col in x.columns if col in selected_set]
    if not original_features:
        raise ValueError("Не указано ни одного исходного признака для обучения.")

    num_cols = [col for col in original_features if col in set(num_cols)]
    cat_cols = [col for col in original_features if col in set(cat_cols)]

    x_filtered = x[original_features].copy()

    x_train, x_test, y_train, y_test = train_test_split(
        x_filtered,
        y_series,
        test_size=test_size,
        stratify=y_series,
        random_state=seed,
    )

    return fit_forest_split(x_train, y_train, x_test, y_test, num_cols, cat_cols,
                            seed, n_estimators, min_frequency)


def forest_pipeline(num_cols, cat_cols, seed=42, n_estimators=100, min_frequency=None):
    """Build the same unfitted pipeline for the benchmark and comparison screens."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(keep_empty_features=True, strategy="median")),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(keep_empty_features=True, strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=min_frequency)),
        ]
    )

    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        transformers.append(("num", numeric_transformer, num_cols))
    if cat_cols:
        transformers.append(("cat", categorical_transformer, cat_cols))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )

    classifier = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=seed,
    )

    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("rf", classifier),
        ]
    )


def fit_forest_split(x_train, y_train, x_test, y_test, num_cols, cat_cols,
                     seed=42, n_estimators=100, min_frequency=None):
    original_features = list(x_train)
    pipeline = forest_pipeline(num_cols, cat_cols, seed, n_estimators, min_frequency)
    pipeline.fit(x_train, y_train)

    rf_step: RandomForestClassifier = pipeline.named_steps["rf"]
    class_one_indices = np.where(rf_step.classes_ == 1)[0]
    if len(class_one_indices) == 0:
        raise ValueError("В обученном классификаторе отсутствует положительный класс 1.")
    pos_class_idx = int(class_one_indices[0])

    probabilities = pipeline.predict_proba(x_test)[:, pos_class_idx]
    roc_auc = float(roc_auc_score(y_test, probabilities))

    fitted_preprocessor: ColumnTransformer = pipeline.named_steps["preprocess"]
    transformed_to_original = _resolve_feature_names_out(
        preprocessor=fitted_preprocessor,
        numeric_features=num_cols,
        categorical_features=cat_cols,
    )

    if len(transformed_to_original) != len(rf_step.feature_importances_):
        raise AssertionError(
            "Длина transformed_to_original не совпадает с длиной feature_importances_."
        )

    actual_test_ratio = float(len(x_test) / (len(x_train) + len(x_test)))
    class_counts_train = y_train.value_counts().sort_index().to_dict()
    class_counts_test = y_test.value_counts().sort_index().to_dict()

    return TrainingResult(
        pipeline=pipeline,
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
        roc_auc=roc_auc,
        original_features=original_features,
        transformed_to_original=transformed_to_original,
        test_size_ratio=actual_test_ratio,
        class_counts_train=class_counts_train,
        class_counts_test=class_counts_test,
    )