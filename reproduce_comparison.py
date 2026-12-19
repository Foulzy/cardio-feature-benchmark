"""Report validation across seeds, plus the single RF transfer experiment."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from cardio_benchmark.comparison import SOURCES, compare, example, split_rows
from cardio_benchmark.data import NUMERIC_FEATURES
from cardio_benchmark.evaluation import external_sets
from cardio_benchmark.model import train_random_forest


def run(folder):
    folder.mkdir(exist_ok=False, parents=True)
    scores, ranks = [], []
    for name in SOURCES:
        x, y, cat = example(name)
        for seed in range(42, 52):
            stats, table = compare(x, y, cat, seed=seed, repeats=10)
            scores.append(stats.assign(source=name, seed=seed))
            ranks.append(table.assign(source=name, seed=seed))
            print(name, seed, flush=True)
    pd.concat(scores).to_csv(folder / "validation.csv", index=False)
    pd.concat(ranks).to_csv(folder / "importance.csv", index=False)
    x, y, cat = example("Cleveland")
    split = split_rows(x, y)
    ids = pd.Series(index=x.index, dtype="object", name="split")
    for group in ("train", "valid", "test"):
        ids.loc[getattr(split, group)] = group
    ids.index = ids.index + 1
    ids.to_csv(folder / "cleveland_rows.csv", index_label="row")
    rf = train_random_forest(x, y, NUMERIC_FEATURES, cat)
    groups = [("Cleveland", rf.x_test, rf.y_test)]
    if Path("data/heart.zip").exists():
        groups.extend(external_sets("data/heart.zip"))
    rows = []
    for center, x, y in groups:
        score = rf.pipeline.predict_proba(x)[:, list(rf.pipeline.classes_).index(1)]
        neg = score[y.to_numpy()==0]
        pos = score[y.to_numpy()==1]
        rng = np.random.default_rng(42)
        # Stratified bootstrap conditional on this fitted model, half-credit for ties.
        draws = []
        for _ in range(2000):
            a = rng.choice(pos, len(pos))[:, None]
            b = rng.choice(neg, len(neg))[None, :]
            draws.append((a > b).mean() + .5 * (a == b).mean())
        low, high = np.quantile(draws, [.025, .975])
        rows.append([center, len(neg), len(pos), roc_auc_score(y, score), low, high])
    pd.DataFrame(rows, columns=["source", "n0", "n1", "auc", "p025", "p975"]).to_csv(
        folder / "transfer.csv", index=False
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
