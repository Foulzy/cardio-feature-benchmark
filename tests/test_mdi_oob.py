import numpy as np
import pandas as pd

from cardio_benchmark.model import train_random_forest
from cardio_benchmark.methods.mdi_oob import (
    build_mdi_oob_table_from_training_result,
)


def make_training_result():
    x = pd.DataFrame({
        "signal": np.arange(80, dtype=float),
        "noise": np.sin(np.arange(80, dtype=float)),
    })
    y = pd.Series((np.arange(80) % 80 >= 40).astype(int))

    return train_random_forest(
        x=x,
        y=y,
        numeric_features=["signal", "noise"],
        categorical_features=[],
        test_size=0.2,
        seed=42,
        n_estimators=20,
    )


def test_mdi_oob_returns_original_feature_table():
    result = make_training_result()
    table = build_mdi_oob_table_from_training_result(result)

    assert list(table.columns) == [
        "method",
        "feature",
        "importance",
        "rank",
    ]
    assert set(table["method"]) == {"mdi_oob"}
    assert set(table["feature"]) == {"signal", "noise"}
    assert table["feature"].nunique() == 2
    assert np.isfinite(table["importance"]).all()
    assert table["rank"].notna().all()


def test_mdi_oob_is_reproducible():
    result1 = make_training_result()
    result2 = make_training_result()

    table1 = build_mdi_oob_table_from_training_result(result1)
    table2 = build_mdi_oob_table_from_training_result(result2)

    pd.testing.assert_frame_equal(table1, table2)
