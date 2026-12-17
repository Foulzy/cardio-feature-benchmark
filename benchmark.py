"""Run all feature-importance methods on the same Cleveland model."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pandas.api.types import is_float_dtype, is_integer_dtype
from scipy.stats import spearmanr

from cardio_benchmark.data import (
    CATEGORICAL_FEATURES,
    DEFAULT_DATA_PATH,
    NUMERIC_FEATURES,
    load_cleveland,
)
from cardio_benchmark.methods.boruta import build_boruta_tables
from cardio_benchmark.methods.mdi import build_mdi_table_from_training_result
from cardio_benchmark.methods.mdi_oob import build_mdi_oob_table_from_training_result
from cardio_benchmark.methods.permutation import compute_permutation_importance
from cardio_benchmark.methods.shap import build_shap_table
from cardio_benchmark.model import train_random_forest

RANKING_COLUMNS = ("method", "feature", "importance", "rank")


@dataclass(frozen=True)
class BenchmarkConfig:
    data_path: str | Path = DEFAULT_DATA_PATH
    seed: int = 42
    test_size: float = 0.2
    n_repeats: int = 10
    metric: Literal["roc_auc"] = field(default="roc_auc", init=False)
    include_shap: bool = False
    include_boruta: bool = False


@dataclass(frozen=True)
class BenchmarkResult:
    rankings: pd.DataFrame
    roc_auc: float
    spearman: float | None
    config: BenchmarkConfig
    boruta_selection: pd.DataFrame | None = None


def _validated_ranks(rankings: pd.DataFrame, method: str) -> pd.DataFrame:
    if not rankings.columns.is_unique or set(rankings.columns) != set(RANKING_COLUMNS):
        raise ValueError(f"{method}: ожидаются колонки {', '.join(RANKING_COLUMNS)}.")
    if rankings.empty or rankings["feature"].isna().any():
        raise ValueError(f"{method}: нужны строки с именами признаков.")
    if rankings["feature"].duplicated().any():
        raise ValueError(f"{method}: в рейтинге есть дубли признаков.")
    if not rankings["method"].eq(method).fillna(False).all():
        raise ValueError(f"{method}: неверный идентификатор метода в рейтинге.")

    ranks = rankings["rank"]
    if not (is_float_dtype(ranks) or is_integer_dtype(ranks)):
        raise ValueError(f"{method}: ранги должны быть числовыми.")
    if not np.isfinite(ranks.to_numpy(dtype=float, na_value=np.nan)).all():
        raise ValueError(f"{method}: ранги должны быть конечными числами.")

    return rankings[["feature", "rank"]]


def compare_rankings(mdi: pd.DataFrame, permutation: pd.DataFrame) -> float | None:
    """Compare ranks by original feature name; constant ranks give None."""
    mdi_ranks = _validated_ranks(mdi, "mdi")
    permutation_ranks = _validated_ranks(permutation, "permutation")
    aligned = mdi_ranks.merge(
        permutation_ranks,
        on="feature",
        how="outer",
        suffixes=("_mdi", "_permutation"),
        indicator=True,
    )
    unmatched = aligned.loc[aligned["_merge"] != "both", "feature"]
    if not unmatched.empty:
        raise ValueError(f"Наборы признаков различаются: {', '.join(map(str, unmatched))}.")

    left = aligned["rank_mdi"]
    right = aligned["rank_permutation"]
    if left.nunique() == 1 or right.nunique() == 1:
        return None
    return float(spearmanr(left, right).statistic)


def run_benchmark(config: BenchmarkConfig = BenchmarkConfig()) -> BenchmarkResult:
    """Train once and return the requested rankings and test ROC-AUC."""
    x, y = load_cleveland(config.data_path)
    trained = train_random_forest(
        x,
        y,
        numeric_features=list(NUMERIC_FEATURES),
        categorical_features=list(CATEGORICAL_FEATURES),
        test_size=config.test_size,
        seed=config.seed,
    )
    mdi = build_mdi_table_from_training_result(trained)
    mdi_oob = build_mdi_oob_table_from_training_result(trained)
    permutation = compute_permutation_importance(
        trained.pipeline,
        trained.x_test,
        trained.y_test,
        seed=config.seed,
        n_repeats=config.n_repeats,
    )
    spearman = compare_rankings(mdi, permutation)
    tables = [mdi, permutation, mdi_oob]
    if config.include_shap:
        tables.append(build_shap_table(trained))
    boruta_selection = None
    if config.include_boruta:
        boruta, boruta_selection = build_boruta_tables(trained, seed=config.seed)
        tables.append(boruta)
    rankings = pd.concat(tables, ignore_index=True).loc[:, list(RANKING_COLUMNS)]
    return BenchmarkResult(rankings, trained.roc_auc, spearman, config, boruta_selection)
