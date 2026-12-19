import hashlib
from cardio_benchmark import data as source_data
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

from cardio_benchmark import benchmark
from cardio_benchmark.data import DEFAULT_DATA_PATH, EXPECTED_ROWS, FEATURES, TARGET

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_streamlit_live_run_exports_the_saved_rankings(tmp_path, monkeypatch):
    rows = np.arange(EXPECTED_ROWS)
    sample = pd.DataFrame(
        {name: (rows // index) % (index + 2) for index, name in enumerate(FEATURES, 1)}
    )
    sample[TARGET] = (rows % 4 >= 2).astype(int)
    monkeypatch.chdir(tmp_path)
    DEFAULT_DATA_PATH.parent.mkdir()
    sample.to_csv(DEFAULT_DATA_PATH, index=False, header=False)
    digest = hashlib.sha256(source_data.DEFAULT_DATA_PATH.read_bytes()).hexdigest()
    monkeypatch.setattr(source_data, "CLEVELAND_SHA", digest)
    runs = []
    real_runner = benchmark.run_benchmark

    def record_run(config):
        result = real_runner(config)
        runs.append(result)
        return result

    download = Mock(wraps=st.download_button)
    monkeypatch.setattr(benchmark, "run_benchmark", record_run)
    monkeypatch.setattr(st, "download_button", download)

    app = AppTest.from_file(str(APP), default_timeout=60).run()
    app.number_input[0].set_value(7)
    next(widget for widget in app.slider if widget.label == "Отложенная доля").set_value(0.25)
    next(widget for widget in app.slider if widget.label == "Число перестановок").set_value(15)
    next(widget for widget in app.button if widget.label == "Запустить сравнение").click().run()

    assert not app.exception
    assert not app.error
    assert len(runs) == 1
    result = runs[0]
    assert (result.config.seed, result.config.test_size, result.config.n_repeats) == (7, 0.25, 15)
    assert [metric.value for metric in app.metric] == [
        f"{result.roc_auc:.3f}", f"{result.spearman:.3f}", "13",
    ]
    assert len(app.dataframe[0].value) == 13
    assert len(app.get("plotly_chart")) == 1
    assert all(heading.value != "Срез по выбранному признаку" for heading in app.subheader)
    app.button(key="open_feature_details").click().run()
    assert not app.exception
    assert any(heading.value == "Срез по выбранному признаку" for heading in app.subheader)
    assert len(app.get("plotly_chart")) == 4
    assert len(runs) == 1
    csv = download.call_args.args[1]
    actual = pd.read_csv(BytesIO(csv))
    pd.testing.assert_frame_equal(actual, result.rankings, check_dtype=False)
    assert download.call_args.kwargs["on_click"] == "ignore"

    app.run()
    assert not app.exception
    assert len(runs) == 1
    assert download.call_args.args[1] == csv


def test_streamlit_explains_missing_cleveland(tmp_path, monkeypatch):
    from urllib.error import URLError
    import urllib.request

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(urllib.request, "urlopen", lambda *args, **kwargs: (_ for _ in ()).throw(URLError("нет доступа к UCI")))
    app = AppTest.from_file(str(APP)).run()
    next(widget for widget in app.button if widget.label == "Запустить сравнение").click().run()

    assert not app.exception
    assert len(app.error) == 1
    assert "Проверьте Cleveland" in app.error[0].value
    assert "нет доступа к UCI" not in app.error[0].value
    assert not app.metric
