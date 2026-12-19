"""Data minimisation for small teaching CSV files. No persistent storage."""
import csv
from io import StringIO
import re
import unicodedata

import numpy as np
import pandas as pd

class TableError(ValueError):
    """A safe message for the local CSV interface."""


MAX_BYTES = 1024 * 1024
MAX_ROWS = 5000
MAX_COLUMNS = 32
# Deliberately conservative. Headers alone cannot prove de-identification.
PRIVATE = re.compile(
    r"(^|[\W_])(id|uid|uuid|ip|ssn|dob|fio|pid|inn|snils|инн|фио|др|имя|полис|тел|дата|e.?mail)([\W_]|$)"
    r"|address|адрес|улиц|почт|phone|телеф|contact|fax|фамил|отчеств|паспорт|passport|снилс"
    r"|номер|^name|name$|email|документ|рожд|birth|patient|пациент|комментар|comment|notes?"
    r"|дата|date|token|secret|парол|login|user|card|карт[аы]|identifier|индекс|postal|zip.?code"
    r"|координат|latitude|longitude|location|город|организац|работодател|соцсет|никнейм",
    re.I,
)
PRIVATE_VALUE = re.compile(
    r"@|https?://|www\.|(?:^|[^\d.])(?:\+?\d[\s()\-]*){9,}(?:$|[^\d.])"
    r"|^\d{1,4}[-./]\d{1,2}[-./]\d{1,4}(?:$|\s)|^[=+@]|[\r\n\t]"
)
HEADER = re.compile(r"[^\W\d][\w .%()/\-]{0,62}", re.UNICODE)
CATEGORY = re.compile(r"[\w \-./]{1,32}")


def read_minimized(payload: bytes) -> tuple[pd.DataFrame, int]:
    if not payload or len(payload) > MAX_BYTES or b"\0" in payload:
        raise TableError("Нужен непустой текстовый CSV размером до 1 МиБ.")
    try:
        text = payload.decode("utf-8-sig")
        delimiter = ";" if text.splitlines()[0].count(";") > text.splitlines()[0].count(",") else ","
        parser = csv.reader(StringIO(text), delimiter=delimiter, strict=True)
        headers = [unicodedata.normalize("NFKC", key).strip() for key in next(parser)]
        if not 2 <= len(headers) <= MAX_COLUMNS or len(set(h.casefold() for h in headers)) != len(headers):
            raise TableError("Нужны 2–32 столбца с уникальными заголовками.")
        if not all(HEADER.fullmatch(h) for h in headers):
            raise TableError("Используйте обычные названия столбцов, начинающиеся с буквы.")
        rows = []
        for row in parser:
            if len(row) != len(headers) or len(rows) >= MAX_ROWS:
                raise TableError("Проверьте число столбцов и лимит 5000 строк.")
            rows.append([s.strip() for s in row])
    except (UnicodeError, StopIteration, IndexError, csv.Error):
        raise TableError("Нужен CSV в UTF-8 с разделителем запятая или точка с запятой.") from None
    if len(rows) < 50:
        raise TableError("Для трёх выборок требуется минимум 50 строк.")
    frame = pd.DataFrame(rows, columns=headers).replace(["", "?", "NA", "NaN", "null"], np.nan)
    keep = {}
    for key in headers:
        series = frame[key]
        present = series.dropna()
        if (PRIVATE.search(key) or re.search(r"(?:[a-z]Id|ID)$", key) or present.nunique() < 2
                or present.map(lambda item: len(item) > 80).any()):
            continue
        if present.map(lambda v: bool(PRIVATE_VALUE.search(v))).any():
            continue
        values = series.str.replace(",", ".", regex=False) if delimiter == ";" else series
        numeric = pd.to_numeric(values, errors="coerce")
        if numeric.count() == len(present):
            if not np.isfinite(numeric.dropna()).all() or numeric.abs().max() > 1e12:
                continue
            if numeric.nunique() >= .95 * len(present) and (numeric.dropna() % 1 == 0).all():
                continue
            keep[key] = numeric.astype(float)
        elif (present.nunique() <= 20 and present.str.fullmatch(CATEGORY).all()
              and not present.str.contains(r"^[^\W\d_]+\s+[^\W\d_]+", regex=True).any()):
            keep[key] = series.astype(object)
    if len(keep) < 2:
        raise TableError("После исключения идентификаторов, текста и констант недостаточно столбцов.")
    return pd.DataFrame(keep), len(headers) - len(keep)


def deduplicate(frame, target, selected):
    if target in selected or not selected:
        raise TableError("Цель не должна входить в признаки.")
    complete = frame.loc[frame[target].notna(), [*selected, target]]
    unique = complete.drop_duplicates().reset_index(drop=True)
    if len(unique) < 50:
        raise TableError("После исключения строк без цели и дублей требуется минимум 50 строк.")
    return unique, len(frame) - len(complete), len(complete) - len(unique)


def prepare(frame, target, positive, selected):
    if target not in frame or target in selected or not selected or len(set(selected)) != len(selected):
        raise TableError("Выберите отдельную цель и хотя бы один признак.")
    raw = frame[target]
    if raw.isna().any() or raw.nunique() != 2 or positive not in raw.unique():
        raise TableError("Цель должна иметь два класса без пропусков.")
    if raw.value_counts().min() < 10:
        raise TableError("Нужно минимум 10 наблюдений каждого класса.")
    y = raw.eq(positive).astype(int).rename("target")
    x = frame.loc[:, selected].copy()
    if x.duplicated().any():
        raise TableError("Совпадают признаки при разных метках. Проверьте независимость объектов и состав столбцов.")
    if any(x[col].nunique(dropna=False) == 2 and
           y.groupby(x[col], dropna=False).nunique().max() == 1 for col in x):
        raise TableError("Есть столбец, полностью повторяющий разбиение по цели. Исключите его.")
    x.columns = [f"F{i:02d}" for i in range(1, x.shape[1] + 1)]
    return x, y
def clean_training(x, y, train, categorical, factor=1.5):
    """Derive IQR limits on the fit rows only. Never remove validation or test rows."""
    if factor not in (None, 1.5, 3.0):
        raise TableError("Недопустимый параметр очистки.")
    part = x.loc[train]
    excluded = pd.Series(False, index=part.index)
    report = []
    for col in part:
        values = part[col]
        count = 0
        if col not in categorical and values.nunique() >= 10:
            q1, q3 = values.quantile([.25, .75])
            width = q3 - q1
            if width > 0:
                k = factor or 1.5
                flag = values.notna() & ~values.between(q1 - k * width, q3 + k * width)
                count = int(flag.sum())
                if factor is not None:
                    excluded |= flag
        report.append({"Признак": col, "Пропуски": int(values.isna().sum()),
                       "Выбросы": count, "Уникальных": int(values.nunique())})
    kept = part.index[~excluded]
    if excluded.mean() > .2:
        raise TableError("Правило исключает более 20% обучающих строк. Смягчите порог или оставьте строки.")
    if y.loc[kept].nunique() < 2 or y.loc[kept].value_counts().min() < 3:
        raise TableError("Для обучения осталось слишком мало примеров одного класса. Измените очистку.")
    if not any(part.loc[kept, key].nunique() > 1 for key in part):
        raise TableError("После очистки не осталось изменяющихся признаков.")
    return kept, pd.DataFrame(report)
