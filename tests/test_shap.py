from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from cardio_benchmark import benchmark
from cardio_benchmark.data import EXPECTED_ROWS, FEATURES, TARGET
from cardio_benchmark.methods.shap import build_shap_table
from cardio_benchmark.model import train_random_forest


def test_shap_sums_signed_one_hot_contributions_before_absolute_value(monkeypatch):
    shap = pytest.importorskip("shap")
    labels = pd.Series([0, 1] * 40)
    features = pd.DataFrame({"age": np.arange(len(labels)), "category": ["A", "B"] * 40})
    trained = train_random_forest(features, labels, ["age"], ["category"], n_estimators=8)
    original_test = trained.x_test.copy(deep=True)
    mapping = trained.transformed_to_original
    assert mapping == ["age", "category", "category"]

    values = np.zeros((len(original_test), len(mapping), 2))
    values[:, :, 0] = [0.0, 0.7, 0.7]
    values[:, :, 1] = [0.2, 0.3, -0.3]
    explainer = Mock()
    explainer.shap_values.return_value = values
    constructor = Mock(return_value=explainer)
    monkeypatch.setattr(shap, "TreeExplainer", constructor)

    ranking = build_shap_table(trained)

    constructor.assert_called_once_with(
        trained.pipeline.named_steps["rf"], feature_perturbation="tree_path_dependent"
    )
    assert ranking["method"].tolist() == ["shap", "shap"]
    assert ranking["feature"].tolist() == ["age", "category"]
    assert ranking["importance"].tolist() == pytest.approx([0.2, 0.0])
    assert ranking["rank"].tolist() == [1.0, 2.0]
    pd.testing.assert_frame_equal(trained.x_test, original_test)


def test_common_benchmark_adds_shap_without_retraining(tmp_path, monkeypatch):
    pytest.importorskip("shap")
    rows = np.arange(EXPECTED_ROWS)
    data = pd.DataFrame(
        {feature: (rows // i) % (i + 2) for i, feature in enumerate(FEATURES, start=1)}
    )
    data[TARGET] = (rows % 4 >= 2).astype(int)
    path = tmp_path / "cleveland.data"
    data.to_csv(path, header=False, index=False)
    original = benchmark.run_benchmark(benchmark.BenchmarkConfig(data_path=path))
    train = Mock(wraps=benchmark.train_random_forest)
    monkeypatch.setattr(benchmark, "train_random_forest", train)

    result = benchmark.run_benchmark(benchmark.BenchmarkConfig(data_path=path, include_shap=True))

    train.assert_called_once()
    shap_ranking = result.rankings.query("method == 'shap'")
    assert len(shap_ranking) == len(FEATURES)
    assert set(shap_ranking["feature"]) == set(FEATURES)
    assert (shap_ranking["importance"] >= 0).all()
    pd.testing.assert_frame_equal(result.rankings.query("method != 'shap'"), original.rankings)
    assert result.roc_auc == original.roc_auc
    assert result.spearman == original.spearman
