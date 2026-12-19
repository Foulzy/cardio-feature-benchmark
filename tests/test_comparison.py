from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from cardio_benchmark.comparison import (
    MODELS, PRIOR, RF, compare, development, example, final_score, split_rows,
)
from cardio_benchmark.local_csv import MAX_BYTES, prepare, read_minimized
from comparison_view import sample_csv
from network import network_data

ROOT = Path(__file__).resolve().parents[1]


def test_private_csv_and_comparison():
    table = pd.read_csv(StringIO(sample_csv()))
    table["ФИО"] = "Example"
    table["contact_me"] = "sample@example.org"
    table["extra"] = "8 900 000 00 00"
    table["user_id"] = range(len(table))
    table.loc[0, "line"] = "Rare"
    table.loc[1, "speed"] = np.nan
    frame, count = read_minimized(table.to_csv(index=False).encode())
    assert count == 5
    x, y = prepare(frame, "defect", 1, ["temperature", "speed", "line"])
    cats = [col for col in x if x[col].dtype == object]
    assert cats == ["F03"]
    scores, ranks = compare(x, y, cats, private=True, repeats=2)
    assert list(scores["Модель"]) == list(MODELS)
    assert set(ranks.feature) == {"F01", "F02", "F03"}
    assert len(ranks) == 15
    assert ranks.loc[ranks.model == PRIOR, "importance"].eq(0).all()
    assert "temperature" not in ranks.to_csv() and "sample@" not in ranks.to_csv()
    assert final_score(x, y, cats, RF, private=True)["ROC_AUC"] >= 0.5


@pytest.mark.parametrize("data", [b"", b"x"*(MAX_BYTES+1), b"X,x\n1,2", b"X,=cmd\n1,2",
                                   b"x,y\n1,2,3", b"\x00", b"\xff", b"X,Y\n1,2"])
def test_malformed(data):
    with pytest.raises(ValueError):
        read_minimized(data)


def test_drop_dates_and_check_label_leak():
    payload = "score;target;date;duplicate\n" + "".join(
        f"{i},5;{i % 2};19.12.2026;{1-i%2}\n" for i in range(80)
    )
    frame, _ = read_minimized(payload.encode())
    assert "date" not in frame
    with pytest.raises(ValueError):
        prepare(frame, "target", 1, ["score", "duplicate"])
    with pytest.raises(ValueError):
        prepare(frame, "target", 1, ["target"])
    assert len(prepare(frame, "target", 1, ["score"])[0]) == 80


def test_holdout_has_no_effect_on_validation():
    x, y, cats = example("Wine")
    split = split_rows(x, y)
    assert len(set(split.train) | set(split.valid) | set(split.test)) == len(x)
    before = development(x, y, cats)[1]
    x.loc[split.test] = 9000
    after = development(x, y, cats)[1]
    assert before.roc_auc == after.roc_auc
    assert before.x_train.equals(after.x_train)


def test_network():
    data = network_data(ROOT / "results/ml1-final")
    assert len(data) == 6
    for series in data.values():
        assert len(series["names"]) == len(series["ranks"]) == 13
        assert all(i > j and -1 <= v <= 1 for i, j, v in series["edges"])


def test_csv_is_opt_in(monkeypatch):
    monkeypatch.delenv("CARDIO_LOCAL_LAB", raising=False)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    assert "Загрузить CSV" not in app.radio(key="section").options
    assert not app.get("file_uploader")


def test_csv_ui(monkeypatch):
    monkeypatch.setenv("CARDIO_LOCAL_LAB", "1")
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    app.button(key="goto_csv").click().run()
    assert not app.exception
    with patch("streamlit.file_uploader") as file:
        file.return_value.getvalue.return_value = sample_csv().encode()
        app.run()
        assert not app.exception and not app.warning
        app.checkbox[0].check().run()
        app.button(key="fit_csv").click().run()
        assert not app.exception and not app.error
        assert len(app.session_state["comparison_report"]["ranks"]) == 15
        app.button(key="test_csv").click().run()
        assert app.session_state["comparison_report"]["final"]["Модель"] == RF
        file.return_value = None
        app.run()
        assert "comparison_report" not in app.session_state


def test_network_and_protocol_screen():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    for page in ("Сеть признаков", "Выборки и обучение", "Сравнить модели"):
        app.radio(key="section").set_value(page).run()
        assert not app.exception and not app.error
def test_train_only_cleaning():
    from cardio_benchmark.local_csv import clean_training, deduplicate

    raw = pd.DataFrame({"a": np.arange(100, dtype=float), "flag": [0, 1] * 50})
    duplicated = pd.concat([raw, raw.iloc[:1], raw.iloc[:1].assign(flag=np.nan)])
    unique, missing, duplicates = deduplicate(duplicated, "flag", ["a"])
    assert (len(unique), missing, duplicates) == (100, 1, 1)
    x = unique[["a"]].copy()
    y = unique["flag"].astype(int)
    parts = split_rows(x, y)
    x.loc[parts.train[0], "a"] = 10000
    kept, _ = clean_training(x, y, parts.train, [])
    assert len(kept) == len(parts.train) - 1
    x.loc[parts.test, "a"] = -100000
    x.loc[parts.valid, "a"] = 200000
    after = development(x, y, [], private=True)[1]
    assert after.x_train.index.equals(kept)
    assert after.x_test.index.equals(parts.valid)
    assert clean_training(x, y, parts.train, [], None)[0].equals(parts.train)
