"""Repeat the accepted methods and export aggregate evidence for the defense."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
from itertools import combinations
from math import ceil
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

from cardio_benchmark.benchmark import BenchmarkConfig, run_benchmark
from cardio_benchmark.data import EXPECTED_ROWS, FEATURES
from cardio_benchmark.methods.boruta import BORUTA_ALPHA, BORUTA_MAX_ITER


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed.cleveland.data"))
    parser.add_argument("--output", type=Path, default=Path("results/final-check"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--shap", action="store_true")
    parser.add_argument("--boruta", action="store_true")
    parser.add_argument("--n-repeats", type=int, default=10)
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique")
    if args.n_repeats < 1 or not 0 < args.test_size < 1:
        parser.error("Require positive repetitions and test size between zero and one")
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("Choose an empty output directory to preserve previous runs")
    digest = hashlib.sha256(args.data.read_bytes()).hexdigest()
    if digest != "a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8":
        parser.error("Expected the original UCI Cleveland file")
    expected = {"mdi", "permutation", "mdi_oob"}
    if args.shap:
        expected.add("shap")
    if args.boruta:
        expected.add("boruta")
    scores, agreement, rankings, selections = [], [], [], []
    for seed in args.seeds:
        result = run_benchmark(BenchmarkConfig(
            data_path=args.data,
            seed=seed,
            test_size=args.test_size,
            n_repeats=args.n_repeats,
            include_shap=args.shap,
            include_boruta=args.boruta,
        ))
        table = result.rankings
        if set(table.method) != expected or any(
            set(group.feature) != set(FEATURES) for _, group in table.groupby("method")
        ):
            raise ValueError("Incomplete methods or feature coverage")
        if table.duplicated(["method", "feature"]).any():
            raise ValueError("Duplicate method-feature pair")
        table.to_csv(args.output / f"rankings_seed_{seed}.csv", index=False)
        rankings.append(table.assign(seed=seed))
        if args.boruta:
            selections.append(result.boruta_selection.assign(seed=seed))
        scores.append({"seed": seed, "roc_auc": result.roc_auc})
        pivot = table.pivot(index="feature", columns="method", values="rank")
        for a, b in combinations(sorted(expected), 2):
            rho = None if min(pivot[a].nunique(), pivot[b].nunique()) < 2 else float(spearmanr(pivot[a], pivot[b]).statistic)
            agreement.append({"seed": seed, "method_a": a, "method_b": b, "spearman": rho})
    pd.DataFrame(scores).to_csv(args.output / "model_scores.csv", index=False)
    pd.DataFrame(agreement, columns=["seed", "method_a", "method_b", "spearman"]).to_csv(
        args.output / "method_agreement.csv", index=False
    )
    if selections:
        pd.concat(selections, ignore_index=True).to_csv(
            args.output / "boruta_selection.csv", index=False
        )
    all_ranks = pd.concat(rankings)
    stability = []
    for method, group in all_ranks.groupby("method"):
        pivot = group.pivot(index="feature", columns="seed", values="rank")
        for a, b in combinations(args.seeds, 2):
            rho = None if min(pivot[a].nunique(), pivot[b].nunique()) < 2 else float(spearmanr(pivot[a], pivot[b]).statistic)
            stability.append({"method": method, "seed_a": a, "seed_b": b, "spearman": rho})
    pd.DataFrame(stability, columns=["method", "seed_a", "seed_b", "spearman"]).to_csv(args.output / "rank_stability.csv", index=False)
    try:
        git = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
            capture_output=True, text=True, check=True,
        )
        commit = git.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    test_rows = ceil(EXPECTED_ROWS * args.test_size)
    packages = ["numpy", "pandas", "scikit-learn", "scipy"]
    if args.shap:
        packages.append("shap")
    manifest = {
        "commit": commit,
        "python": platform.python_version(),
        "data_sha256": digest,
        "seeds": args.seeds,
        "test_size": args.test_size,
        "train_rows": EXPECTED_ROWS - int(test_rows),
        "test_rows": int(test_rows),
        "split": "stratified train/test; seed also controls model and methods",
        "metric": "roc_auc",
        "permutations": args.n_repeats,
        "trees": 100,
        "methods": sorted(expected),
        "include_shap": args.shap,
        "boruta": {"max_iter": BORUTA_MAX_ITER, "alpha": BORUTA_ALPHA} if args.boruta else None,
        "packages": {name: importlib.metadata.version(name) for name in packages},
        "limitations": "Splits overlap. Agreement and stability are descriptive. No clinical validation.",
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "scores": scores}))


if __name__ == "__main__":
    main()
