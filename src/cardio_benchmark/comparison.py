"""Separate model comparison. Test labels are reserved for the selected refit."""
from dataclasses import dataclass
from hashlib import sha256

import pandas as pd
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .data import CATEGORICAL_FEATURES, CLEVELAND_SHA, DEFAULT_DATA_PATH, load_cleveland
from .methods.permutation import compute_permutation_importance
from .model import fit_forest_split, forest_pipeline
from .local_csv import clean_training

RF = "Random Forest"
LOGIT = "Логистическая регрессия"
TREE = "Дерево решений"
BOOST = "Градиентный бустинг"
PRIOR = "Частота класса"
MODELS = (RF, LOGIT, TREE, BOOST, PRIOR)
SOURCES = ("Cleveland", "Wine", "Wisconsin")


def example(source):
    if source == "Cleveland":
        if DEFAULT_DATA_PATH.stat().st_size > 100_000 or sha256(DEFAULT_DATA_PATH.read_bytes()).hexdigest() != CLEVELAND_SHA:
            raise ValueError("Cleveland checksum mismatch")
        x, y = load_cleveland()
        return x, y, list(CATEGORICAL_FEATURES)
    if source not in SOURCES:
        raise ValueError("Неизвестный источник.")
    data = (load_wine if source == "Wine" else load_breast_cancer)(as_frame=True)
    return data.data, data.target.eq(0).astype(int), []


@dataclass
class Split:
    train: pd.Index
    valid: pd.Index
    test: pd.Index
    pool: pd.Index

    def summary(self, y):
        rows = []
        for name, ids in (("Обучение", self.train), ("Валидация", self.valid), ("Тест", self.test)):
            counts = y.loc[ids].value_counts()
            rows.append([name, len(ids), counts[0], counts[1]])
        return pd.DataFrame(rows, columns=["Выборка", "Строк", "Класс 0", "Класс 1"])


def split_rows(x, y, seed=42):
    if not x.index.equals(y.index) or not x.index.is_unique or set(y.unique()) != {0, 1}:
        raise ValueError("Проверьте индексы и два класса цели.")
    pool, test = train_test_split(x.index, test_size=.2, stratify=y, random_state=seed)
    train, valid = train_test_split(pool, test_size=.25, stratify=y.loc[pool], random_state=seed)
    if any(y.loc[idx].nunique() != 2 for idx in (train, valid, test)):
        raise ValueError("Для такого разбиения нужно больше объектов каждого класса.")
    return Split(train, valid, test, pool)


def measures(model, x, y):
    p = model.predict_proba(x)[:, list(model.classes_).index(1)]
    return dict(ROC_AUC=roc_auc_score(y, p), AP=average_precision_score(y, p),
                Brier=brier_score_loss(y, p))


def development(x, y, categorical, seed=42, private=False, factor=1.5):
    split = split_rows(x, y, seed)
    train = split.train
    if private:
        train, _ = clean_training(x, y, train, categorical, factor)
    numeric = [col for col in x if col not in categorical]
    result = fit_forest_split(
        x.loc[train], y.loc[train], x.loc[split.valid], y.loc[split.valid],
        numeric, categorical, seed=seed, min_frequency=5 if private else None,
    )
    return split, result


def classifier(pipeline, name, seed):
    if name == RF:
        return clone(pipeline)
    estimators = {
        LOGIT: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500)),
        TREE: DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, random_state=seed),
        BOOST: HistGradientBoostingClassifier(max_leaf_nodes=7, max_iter=100, random_state=seed),
        PRIOR: DummyClassifier(strategy="prior"),
    }
    return make_pipeline(clone(pipeline["preprocess"]), estimators[name])


def compare(x, y, categorical, names=MODELS, seed=42, private=False, repeats=10, factor=1.5):
    if RF not in names or not set(names).issubset(MODELS):
        raise ValueError("Основная модель — Random Forest.")
    _, result = development(x, y, categorical, seed, private, factor)
    scores, tables = [], []
    for name in names:
        model = result.pipeline if name == RF else classifier(result.pipeline, name, seed).fit(
            result.x_train, result.y_train
        )
        scores.append({"Модель": name, **measures(model, result.x_test, result.y_test)})
        if name == PRIOR:
            # Constant probabilities imply exactly zero loss for every permutation.
            table = pd.DataFrame({"feature": list(x), "importance": 0., "rank": (x.shape[1]+1)/2})
        else:
            table = compute_permutation_importance(model, result.x_test, result.y_test,
                                                   seed=seed, n_repeats=repeats)
        tables.append(table.assign(method="permutation", model=name))
    return pd.DataFrame(scores), pd.concat(tables, ignore_index=True)


def final_score(x, y, categorical, name, seed=42, private=False, factor=1.5):
    split = split_rows(x, y, seed)
    fit = split.pool
    if private:
        fit, _ = clean_training(x, y, fit, categorical, factor)
    numeric = [col for col in x if col not in categorical]
    pipeline = forest_pipeline(numeric, categorical, seed=seed, min_frequency=5 if private else None)
    candidate = classifier(pipeline, name, seed)
    candidate.fit(x.loc[fit], y.loc[fit])
    return {"Модель": name, "Обучение": len(fit), **measures(candidate, x.loc[split.test], y.loc[split.test])}
