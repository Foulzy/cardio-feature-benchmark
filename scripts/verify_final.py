"""Repeat the accepted methods and export aggregate evidence for the defense."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
from itertools import combinations
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

from cardio_benchmark.benchmark import BenchmarkConfig, run_benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed.cleveland.data"))
    parser.add_argument("--output", type=Path, default=Path("results/final-check"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--shap", action="store_true")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique")
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("Choose an empty output directory to preserve previous runs")
    digest = hashlib.sha256(args.data.read_bytes()).hexdigest()
    if digest != "a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8":
        parser.error("Expected the original UCI Cleveland file")
    scores, agreement, rankings = [], [], []
    for seed in args.seeds:
        result = run_benchmark(BenchmarkConfig(data_path=args.data, seed=seed, include_shap=args.shap))
        table = result.rankings
        expected = {"mdi", "permutation", "mdi_oob"} | ({"shap"} if args.shap else set())
        if set(table.method) != expected or not table.groupby("method").size().eq(13).all():
            raise ValueError("Incomplete methods or feature coverage")
        if table.duplicated(["method", "feature"]).any():
            raise ValueError("Duplicate method-feature pair")
        table.to_csv(args.output / f"rankings_seed_{seed}.csv", index=False)
        rankings.append(table.assign(seed=seed))
        scores.append({"seed": seed, "roc_auc": result.roc_auc})
        pivot = table.pivot(index="feature", columns="method", values="rank")
        for a, b in combinations(sorted(expected), 2):
            rho = None if min(pivot[a].nunique(), pivot[b].nunique()) < 2 else float(spearmanr(pivot[a], pivot[b]).statistic)
            agreement.append({"seed": seed, "method_a": a, "method_b": b, "spearman": rho})
    pd.DataFrame(scores).to_csv(args.output / "model_scores.csv", index=False)
    pd.DataFrame(agreement).to_csv(args.output / "method_agreement.csv", index=False)
    all_ranks = pd.concat(rankings)
    stability = []
    for method, group in all_ranks.groupby("method"):
        pivot = group.pivot(index="feature", columns="seed", values="rank")
        for a, b in combinations(args.seeds, 2):
            rho = None if min(pivot[a].nunique(), pivot[b].nunique()) < 2 else float(spearmanr(pivot[a], pivot[b]).statistic)
            stability.append({"method": method, "seed_a": a, "seed_b": b, "spearman": rho})
    pd.DataFrame(stability, columns=["method", "seed_a", "seed_b", "spearman"]).to_csv(args.output / "rank_stability.csv", index=False)
    manifest = {"python": platform.python_version(), "data_sha256": digest, "seeds": args.seeds,
                "test_size": 0.2, "permutations": 10, "trees": 100, "include_shap": args.shap,
                "packages": {name: importlib.metadata.version(name) for name in ["numpy", "pandas", "scikit-learn", "scipy", "streamlit"] + (["shap"] if args.shap else [])},
                "limitations": "Three seeds are a smoke check. Agreement across methods and stability across splits are different measures. Boruta is not implemented. No clinical validation."}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "scores": scores}))


if __name__ == "__main__":
    main()
