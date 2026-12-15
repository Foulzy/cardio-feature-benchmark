from io import StringIO
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from cardio_benchmark import benchmark
from cardio_benchmark.data import EXPECTED_ROWS, FEATURES, TARGET


def _ranking(method, ranks):
    return pd.DataFrame(
        {
            "method": method,
            "feature": ["age", "ca", "cp"],
            "importance": [0.2, 0.1, -0.1],
            "rank": ranks,
        }
    )


@pytest.mark.parametrize(
    ("ranks", "expected"),
    [([1.0, 2.0, 3.0], 1.0), ([3.0, 2.0, 1.0], -1.0), ([2.0, 2.0, 2.0], None)],
)
def test_compare_aligns_by_feature_name(ranks, expected):
    mdi = _ranking("mdi", [1.0, 2.0, 3.0])
    permutation = _ranking("permutation", ranks).iloc[[2, 0, 1]]

    actual = benchmark.compare_rankings(mdi, permutation)

    if expected is None:
        assert actual is None
    else:
        assert actual == pytest.approx(expected)


def test_compare_preserves_fractional_ranks():
    mdi = _ranking("mdi", [1.0, 2.5, 2.5])
    permutation = _ranking("permutation", [1.5, 1.5, 3.0])

    assert benchmark.compare_rankings(mdi, permutation) == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"feature": ["age", "ca", "ca"]}, "дубли"),
        ({"feature": ["age", "ca", "thal"]}, "cp, thal"),
        ({"rank": ["1", "2", "3"]}, "числовыми"),
        ({"rank": [1.0, np.nan, 3.0]}, "конечными"),
        ({"method": ["permutation", None, "permutation"]}, "идентификатор"),
    ],
)
def test_compare_rejects_invalid_rankings(update, message):
    mdi = _ranking("mdi", [1, 2, 3])
    permutation = _ranking("permutation", [1, 2, 3]).assign(**update)

    with pytest.raises(ValueError, match=message):
        benchmark.compare_rankings(mdi, permutation)


def test_compare_rejects_missing_column():
    mdi = _ranking("mdi", [1, 2, 3]).drop(columns="importance")
    permutation = _ranking("permutation", [1, 2, 3])

    with pytest.raises(ValueError, match="колонки"):
        benchmark.compare_rankings(mdi, permutation)


def test_run_benchmark_trains_once_and_returns_one_export(tmp_path, monkeypatch):
    rows = np.arange(EXPECTED_ROWS)
    sample = pd.DataFrame(
        {name: (rows // index) % (index + 2) for index, name in enumerate(FEATURES, 1)}
    )
    sample[TARGET] = (rows % 4 >= 2).astype(int)
    data_path = tmp_path / "cleveland.data"
    sample.to_csv(data_path, header=False, index=False)
    train = Mock(wraps=benchmark.train_random_forest)
    permute = Mock(wraps=benchmark.compute_permutation_importance)
    monkeypatch.setattr(benchmark, "train_random_forest", train)
    monkeypatch.setattr(benchmark, "compute_permutation_importance", permute)
    config = benchmark.BenchmarkConfig(data_path=data_path, seed=7, test_size=0.25, n_repeats=3)

    result = benchmark.run_benchmark(config)

    train.assert_called_once()
    permute.assert_called_once()
    assert train.call_args.kwargs["seed"] == 7
    assert permute.call_args.kwargs["n_repeats"] == 3
    assert result.config == config
    assert 0.0 <= result.roc_auc <= 1.0
    assert result.rankings.columns.tolist() == ["method", "feature", "importance", "rank"]
    assert result.rankings.groupby("method").size().to_dict() == {"mdi": 13, "permutation": 13, "mdi_oob": 13}
    for _, group in result.rankings.groupby("method"):
        assert set(group["feature"]) == set(FEATURES)

    reloaded = pd.read_csv(StringIO(result.rankings.to_csv(index=False)))
    pd.testing.assert_frame_equal(reloaded, result.rankings, check_dtype=False)
