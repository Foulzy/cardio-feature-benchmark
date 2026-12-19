import hashlib
from cardio_benchmark import data as source_data
from copy import deepcopy
from pathlib import Path
from io import BytesIO

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest
from unittest.mock import Mock

from benchmark_ui import demo_result, normalize_result


def test_normalizer_accepts_optional_shap_and_checks_feature_coverage():
    result = deepcopy(demo_result())
    shap_rows = [dict(row, method="shap") for row in result["rankings"] if row["method"] == "mdi"]
    result["rankings"].extend(shap_rows)
    assert len(normalize_result(result).rankings) == 12
    result["rankings"].pop()
    with pytest.raises(ValueError, match="одинаковый набор"):
        normalize_result(result)


def test_live_ui_preserves_four_methods_on_export(tmp_path, monkeypatch):
    import numpy as np
    from cardio_benchmark.data import FEATURES, TARGET

    pytest.importorskip("shap")
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    Path("data").mkdir()
    rows = np.arange(303)
    frame = pd.DataFrame({name: (rows // i) % (i + 2) for i, name in enumerate(FEATURES, 1)})
    frame[TARGET] = (rows % 4 >= 2).astype(int)
    frame.to_csv("data/processed.cleveland.data", header=False, index=False)
    digest = hashlib.sha256(source_data.DEFAULT_DATA_PATH.read_bytes()).hexdigest()
    monkeypatch.setattr(source_data, "CLEVELAND_SHA", digest)
    download = Mock(wraps=st.download_button)
    monkeypatch.setattr(st, "download_button", download)
    app = AppTest.from_file(str(root / "app.py"), default_timeout=60).run()
    app.checkbox(key="run_shap").check()
    app.button(key="start_run").click().run()
    assert not app.exception
    assert not app.error
    saved_csv = download.call_args.args[1]
    csv = pd.read_csv(BytesIO(saved_csv))
    assert csv.groupby("method").size().to_dict() == {"mdi": 13, "mdi_oob": 13, "permutation": 13, "shap": 13}
    assert "SHAP" in app.dataframe[0].value.columns
    app.run()
    assert download.call_args.args[1] == saved_csv
