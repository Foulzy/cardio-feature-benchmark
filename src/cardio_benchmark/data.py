"""Load the processed Cleveland subset of the UCI Heart Disease dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

CLEVELAND_SHA = "a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8"
CLEVELAND_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/"
    "processed.cleveland.data"
)
DEFAULT_DATA_PATH = Path("data") / "processed.cleveland.data"
FEATURES = (
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
    "exang", "oldpeak", "slope", "ca", "thal",
)
NUMERIC_FEATURES = ("age", "trestbps", "chol", "thalach", "oldpeak", "ca")
CATEGORICAL_FEATURES = ("sex", "cp", "fbs", "restecg", "exang", "slope", "thal")
TARGET = "num"
EXPECTED_ROWS = 303


def load_cleveland(
    path: str | Path = DEFAULT_DATA_PATH,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return the original features and binary target, retaining feature NaNs."""
    path = Path(path)
    try:
        data = pd.read_csv(path, header=None, na_values="?", dtype=float)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Не найден файл Cleveland: {path}. Скачайте его с {CLEVELAND_URL} "
            "и сохраните по указанному пути."
        ) from error
    except (pd.errors.EmptyDataError, pd.errors.ParserError, ValueError) as error:
        raise ValueError(f"Не удалось прочитать исходный CSV Cleveland: {path}") from error

    columns = (*FEATURES, TARGET)
    expected_shape = (EXPECTED_ROWS, len(columns))
    if data.shape != expected_shape:
        raise ValueError(
            f"Ожидался файл Cleveland размером {expected_shape}, получен {data.shape}: {path}"
        )

    data.columns = columns
    diagnosis = data.pop(TARGET)
    if not diagnosis.isin(range(5)).all():
        raise ValueError("Цель num должна содержать только значения 0–4 без пропусков.")
    target = diagnosis.gt(0).astype(int)
    return data, target


def main() -> None:
    """Print dataset counts for the dataset acceptance check in the README."""
    import argparse

    parser = argparse.ArgumentParser(description="Проверить структуру датасета Cleveland.")
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT_DATA_PATH)
    args = parser.parse_args()
    try:
        features, target = load_cleveland(args.path)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")

    print(f"Строк: {len(features)}. Признаков: {features.shape[1]}.")
    print(f"Число строк по классам: {target.value_counts().sort_index().to_dict()}")
    print(f"Пропуски по признакам: {features.isna().sum().to_dict()}")


if __name__ == "__main__":
    main()
