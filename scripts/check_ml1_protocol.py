"""Audit the Cleveland ML1/ML4 export without changing it or choosing a seed."""

import argparse
import json
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from cardio_benchmark.data import (
    CATEGORICAL_FEATURES, DEFAULT_DATA_PATH, FEATURES, NUMERIC_FEATURES, load_cleveland,
)
from cardio_benchmark.evaluation import external_sets, fit_development
from cardio_benchmark.model import train_random_forest

SEEDS = list(range(42, 52))
METHODS = ["boruta", "mdi", "mdi_oob", "permutation", "shap"]
CLEVELAND = "a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8"
ARCHIVE = "b17cd273da9ce1caa4710fce80227ea454d4dbf9fcbc8e6a9121672751563adc"


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def check_fit(result, train, test):
    """Compare fitted transforms and actual membership with the expected train only."""
    require(result.x_train.index.equals(train), "Unexpected train rows")
    require(result.x_test.index.equals(test), "Unexpected held-out rows")
    require(train.intersection(test).empty, "Split overlap")
    branches = result.pipeline["preprocess"].named_transformers_
    num = result.x_train[list(NUMERIC_FEATURES)]
    cat = result.x_train[list(CATEGORICAL_FEATURES)]
    np.testing.assert_allclose(branches["num"]["imputer"].statistics_, num.median())
    np.testing.assert_array_equal(branches["cat"]["imputer"].statistics_, cat.mode().iloc[0])
    for name, levels in zip(cat, branches["cat"]["onehot"].categories_, strict=True):
        np.testing.assert_array_equal(levels, np.unique(cat[name].dropna()))


def check_tables(read, seed):
    data = read(f"rankings_seed_{seed}.csv")
    wide = data.pivot(index="feature", columns="method", values="rank")
    require(list(wide) == METHODS and set(wide.index) == set(FEATURES), f"Coverage {seed}")
    require(len(data) == 65 and np.isfinite(data[["rank", "importance"]]).all().all(),
            f"Incomplete scores {seed}")
    expected = data.groupby("method").importance.rank(method="average", ascending=False)
    np.testing.assert_array_equal(data["rank"], expected)
    return wide, data.loc[data.method == "boruta"].set_index("feature").importance


def check_correlations(table, keys, expected):
    indexed = table.set_index(keys).spearman.sort_index()
    reference = pd.Series(expected).sort_index()
    require(indexed.index.equals(reference.index), f"Missing or duplicate comparisons {keys}")
    np.testing.assert_allclose(indexed, reference, rtol=0, atol=1e-12, equal_nan=True)


def audit(folder):
    def read(name):
        return pd.read_csv(folder / name, float_precision="round_trip")

    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    settings = dict(seeds=SEEDS, permutations=10, trees=100, test_size=0.2, methods=METHODS,
                    train_rows=242, test_rows=61, data_sha256=CLEVELAND, metric="roc_auc",
                    include_shap=True, boruta={"max_iter": 50, "alpha": 0.05})
    for key, expected in settings.items():
        require(manifest[key] == expected, f"Unexpected protocol value for {key}")
    require(sha256(DEFAULT_DATA_PATH.read_bytes()).hexdigest() == CLEVELAND, "Cleveland digest")
    x, y = load_cleveland()
    scores = read("model_scores.csv").set_index("seed").roc_auc
    require(scores.index.tolist() == SEEDS, "Incomplete model scores")
    selection = read("boruta_selection.csv").set_index(["seed", "feature"])
    expected = pd.MultiIndex.from_product([SEEDS, sorted(FEATURES)])
    require(selection.sort_index().index.equals(expected), "Boruta coverage")
    require(selection.status.isin(["confirmed", "tentative", "rejected"]).all(), "Boruta status")
    require((selection.trials.between(1, 50) & selection.hits.between(0, selection.trials)).all(),
            "Invalid Boruta counts")

    ranks = {}
    agreement = {}
    stability = {}
    for seed in SEEDS:
        train, test = train_test_split(x.index, stratify=y, test_size=0.2, random_state=seed)
        result = train_random_forest(x, y, NUMERIC_FEATURES, CATEGORICAL_FEATURES, seed=seed)
        check_fit(result, train, test)
        require(result.class_counts_train == {0: 131, 1: 111}, f"Train classes {seed}")
        require(result.class_counts_test == {0: 33, 1: 28}, f"Test classes {seed}")
        np.testing.assert_allclose(result.roc_auc, scores.loc[seed], rtol=0, atol=1e-12)
        wide, importance = check_tables(read, seed)
        selected = selection.loc[seed].reindex(importance.index)
        np.testing.assert_allclose(importance, selected.hits / selected.trials, rtol=0, atol=1e-12)
        ranks[seed] = wide
        corr = wide.corr(method="spearman")
        for a, b in combinations(METHODS, 2):
            agreement[seed, a, b] = corr.loc[a, b]
        if seed == 42:
            development, _, held_out = fit_development(x, y)
            inner, valid = train_test_split(train, stratify=y.loc[train], test_size=.25, random_state=42)
            check_fit(development, inner, valid)
            require(held_out.equals(test), "Seed 42: different outer test")
            require(development.class_counts_train == {0: 98, 1: 83}, "Development train classes")
            require(development.class_counts_test == {0: 33, 1: 28}, "Validation classes")
            print(f"Seed 42: validation {development.roc_auc:.6f}, test {result.roc_auc:.6f}")
            final = result.pipeline
    for method in METHODS:
        corr = pd.DataFrame({s: ranks[s][method] for s in SEEDS}).corr(method="spearman")
        for a, b in combinations(SEEDS, 2):
            stability[method, a, b] = corr.loc[a, b]
    check_correlations(read("method_agreement.csv"), ["seed", "method_a", "method_b"], agreement)
    check_correlations(read("rank_stability.csv"), ["method", "seed_a", "seed_b"], stability)
    print(f"10 seeds, 650 ranks, 130 decisions, {len(agreement)} agreements, {len(stability)} stability pairs")
    print(f"ROC-AUC mean {scores.mean():.6f}, sample SD {scores.std():.6f}, median {scores.median():.6f}")
    return final


def sensitivity(model, path):
    """Compare the ML1 preprocessing assumption with retaining original zeros."""
    require(sha256(path.read_bytes()).hexdigest() == ARCHIVE, "Unexpected UCI ZIP")
    pos = list(model.classes_).index(1)
    with ZipFile(path) as archive:
        for center, adjusted, y in external_sets(path):
            with archive.open(f"processed.{center}.data") as source:
                raw = pd.read_csv(source, header=None, na_values="?", dtype=float).iloc[:, :-1]
            raw.columns = FEATURES
            counts = raw[["chol", "trestbps"]].eq(0).sum().tolist()
            auc = [roc_auc_score(y, model.predict_proba(frame)[:, pos]) for frame in (adjusted, raw)]
            print(f"{center}: zeros chol/trestbps {counts}, imputed {auc[0]:.6f}, retained {auc[1]:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Output of verify_final.py")
    parser.add_argument("--archive", type=Path, help="Optional original UCI heart.zip")
    args = parser.parse_args()
    model = audit(args.folder)
    if args.archive:
        sensitivity(model, args.archive)
