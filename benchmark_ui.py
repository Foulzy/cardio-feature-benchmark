"""UI-facing result normalization for the cardio feature benchmark."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import isfinite
from typing import Any


METHODS = ("mdi", "permutation", "mdi_oob")
OPTIONAL_METHODS = ("shap", "boruta")


@dataclass(frozen=True)
class RankingRow:
    method: str
    feature: str
    importance: float
    rank: float


@dataclass(frozen=True)
class BenchmarkView:
    roc_auc: float
    spearman: float | None
    rankings: tuple[RankingRow, ...]
    config: Mapping[str, Any]
    mode: str = "real"


def normalize_result(result: Mapping[str, Any]) -> BenchmarkView:
    """Validate the shared benchmark contract and return immutable UI data."""
    if not isinstance(result, Mapping):
        raise TypeError("run_benchmark(config) должен вернуть словарь")

    roc_auc = _as_float(result.get("roc_auc"), "roc_auc")
    if not 0 <= roc_auc <= 1:
        raise ValueError("roc_auc должен находиться между 0 и 1")

    raw_spearman = result.get("spearman")
    spearman = None if raw_spearman is None else _as_float(raw_spearman, "spearman")
    if spearman is not None and not -1 <= spearman <= 1:
        raise ValueError("spearman должен находиться между -1 и 1")

    raw_rankings = result.get("rankings")
    if not isinstance(raw_rankings, Iterable) or isinstance(raw_rankings, (str, bytes, Mapping)):
        raise ValueError("rankings должен быть списком строк рейтинга")

    rows: list[RankingRow] = []
    seen: set[tuple[str, str]] = set()
    for index, raw in enumerate(raw_rankings, start=1):
        if not isinstance(raw, Mapping):
            raise ValueError(f"rankings[{index}] должен быть словарём")
        method = str(raw.get("method", "")).strip().lower()
        feature = str(raw.get("feature", "")).strip()
        if method not in METHODS + OPTIONAL_METHODS:
            raise ValueError(f"Неизвестный метод в rankings[{index}]: {method!r}")
        if not feature:
            raise ValueError(f"Пустое имя признака в rankings[{index}]")
        key = (method, feature)
        if key in seen:
            raise ValueError(f"Повтор признака {feature!r} для метода {method}")
        seen.add(key)
        rows.append(
            RankingRow(
                method=method,
                feature=feature,
                importance=_as_float(raw.get("importance"), f"importance[{index}]"),
                rank=_as_float(raw.get("rank"), f"rank[{index}]"),
            )
        )

    if not rows:
        raise ValueError("rankings не должен быть пустым")

    feature_sets = {
        method: {row.feature for row in rows if row.method == method} for method in METHODS + OPTIONAL_METHODS
        if method in METHODS or any(row.method == method for row in rows)
    }
    if any(not feature_sets[method] for method in METHODS):
        raise ValueError("rankings должен содержать mdi, permutation и mdi_oob")
    if any(features != feature_sets["mdi"] for features in feature_sets.values()):
        raise ValueError("Все методы должны использовать одинаковый набор признаков")

    raw_config = result.get("config", {})
    if not isinstance(raw_config, Mapping):
        raise ValueError("config должен быть словарём")
    mode = str(result.get("mode", "real")).strip().lower()
    return BenchmarkView(
        roc_auc=roc_auc,
        spearman=spearman,
        rankings=tuple(rows),
        config=dict(raw_config),
        mode=mode,
    )


def demo_result() -> dict[str, Any]:
    """Small deterministic example used until the team API is available."""
    return {
        "mode": "demo",
        "roc_auc": 0.864,
        "spearman": 0.5,
        "rankings": [
            {"method": "mdi", "feature": "thalach", "importance": 0.42, "rank": 1.0},
            {"method": "mdi", "feature": "cp", "importance": 0.33, "rank": 2.0},
            {"method": "mdi", "feature": "oldpeak", "importance": 0.25, "rank": 3.0},
            {"method": "permutation", "feature": "cp", "importance": 0.18, "rank": 1.0},
            {"method": "permutation", "feature": "thalach", "importance": 0.14, "rank": 2.0},
            {"method": "permutation", "feature": "oldpeak", "importance": 0.08, "rank": 3.0},
            {"method": "mdi_oob", "feature": "thalach", "importance": 0.31, "rank": 1.0},
            {"method": "mdi_oob", "feature": "cp", "importance": 0.22, "rank": 2.0},
            {"method": "mdi_oob", "feature": "oldpeak", "importance": -0.04, "rank": 3.0},
        ],
    }


def _as_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} должен быть числом")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} должен быть числом") from error
    if not isfinite(number):
        raise ValueError(f"{name} должен быть конечным числом")
    return number
