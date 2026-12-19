"""Boruta with one shadow group per original feature."""

import numpy as np
import pandas as pd
from scipy.stats import binom
from sklearn.base import clone

from cardio_benchmark.model import TrainingResult


BORUTA_MAX_ITER = 50
BORUTA_ALPHA = 0.05


def build_boruta_tables(
    trained: TrainingResult, *, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return a benchmark ranking and a separate table of selection decisions."""
    preprocessor = trained.pipeline.named_steps["preprocess"]
    forest = clone(trained.pipeline.named_steps["rf"])
    x = preprocessor.transform(trained.x_train)
    names = np.asarray(trained.original_features)
    mapping = np.asarray(trained.transformed_to_original)
    groups = [np.flatnonzero(mapping == name) for name in names]
    rng = np.random.default_rng(seed)
    hits = np.zeros(len(names), dtype=int)
    trials = np.zeros_like(hits)
    status = np.full(len(names), "tentative", dtype="<U9")
    threshold = BORUTA_ALPHA / (2 * len(names) * BORUTA_MAX_ITER)

    for _ in range(BORUTA_MAX_ITER):
        undecided = np.flatnonzero(status == "tentative")
        if not len(undecided):
            break
        active = np.flatnonzero(status != "rejected")
        blocks = [x[:, groups[index]] for index in active]
        # Move all one-hot columns of an original feature together.
        shadow_blocks = [
            block[rng.permutation(len(x))] for block in blocks
        ]
        while len(shadow_blocks) < 5:
            block = blocks[len(shadow_blocks) % len(blocks)]
            shadow_blocks.append(block[rng.permutation(len(x))])
        all_blocks = blocks + shadow_blocks
        forest.set_params(random_state=int(rng.integers(2**31)))
        forest.fit(np.concatenate(all_blocks, axis=1), trained.y_train)

        offsets = np.cumsum([0] + [block.shape[1] for block in all_blocks[:-1]])
        importance = np.add.reduceat(forest.feature_importances_, offsets)
        hits[active] += importance[: len(active)] > importance[len(active) :].max()
        trials[active] += 1
        k, n = hits[undecided], trials[undecided]
        status[undecided[binom.sf(k - 1, n, 0.5) <= threshold]] = "confirmed"
        status[undecided[binom.cdf(k, n, 0.5) <= threshold]] = "rejected"

    ranking = pd.DataFrame({
        "method": "boruta",
        "feature": names,
        "importance": hits / trials,
    })
    ranking["rank"] = ranking["importance"].rank(method="average", ascending=False)
    ranking = ranking.sort_values(["rank", "feature"]).reset_index(drop=True)
    selection = pd.DataFrame({
        "feature": names,
        "status": status,
        "hits": hits,
        "trials": trials,
    })
    return ranking, selection
