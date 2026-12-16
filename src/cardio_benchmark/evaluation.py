"""Run ML1 development, final evaluation and optional external checks."""
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from .data import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, load_cleveland
from .model import train_random_forest

CENTERS = {"hungarian": 294, "switzerland": 123, "va": 200}


def fit_development(x, y, seed=42):
    pool, test = train_test_split(x.index, test_size=0.2, stratify=y, random_state=seed)
    dev = train_random_forest(
        x.loc[pool], y.loc[pool], NUMERIC_FEATURES, CATEGORICAL_FEATURES,
        test_size=0.25, seed=seed,
    )
    train = pool.difference(dev.x_test.index, sort=False)
    return dev, train, test


def external_sets(path):
    with ZipFile(path) as archive:
        for center, size in CENTERS.items():
            with archive.open(f"processed.{center}.data") as source:
                frame = pd.read_csv(source, header=None, na_values="?", dtype=float)
            if frame.shape != (size, len(FEATURES) + 1):
                raise ValueError(f"{center}: unexpected shape {frame.shape}")
            frame.columns = [*FEATURES, "num"]
            target = frame.pop("num")
            if not target.isin(range(5)).all():
                raise ValueError(f"{center}: invalid num")
            for column in ("chol", "trestbps"):
                frame[column] = frame[column].replace(0, float("nan"))
            yield center, frame, target.gt(0).astype(int)


def report(name, y, score=None):
    counts = y.value_counts().sort_index().to_dict()
    metric = "" if score is None else f" ROC-AUC={score:.6f}"
    print(f"{name}: n={len(y)} {counts}{metric}")


def main():
    x, y = load_cleveland()
    dev, train, test = fit_development(x, y)
    pool = train.append(dev.x_test.index)
    report("train", y.loc[train])
    report("validation", dev.y_test, dev.roc_auc)
    final = train_random_forest(x, y, NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    assert final.x_test.index.equals(test)
    report("refit", y.loc[pool])
    report("test", final.y_test, final.roc_auc)
    archive = Path("data/heart.zip")
    if archive.exists():
        model = final.pipeline
        positive = list(model.classes_).index(1)
        for center, features, target in external_sets(archive):
            probabilities = model.predict_proba(features)[:, positive]
            report(center, target, roc_auc_score(target, probabilities))
            print(features.isna().sum().to_dict())
    else:
        print("External checks skipped: data/heart.zip missing")


if __name__ == "__main__":
    main()
