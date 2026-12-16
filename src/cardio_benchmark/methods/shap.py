"""TreeSHAP ranking for the original Cleveland features."""

import numpy as np
import pandas as pd

from cardio_benchmark.model import TrainingResult


def build_shap_table(trained: TrainingResult) -> pd.DataFrame:
    """Rank features by mean absolute contribution to the class 1 probability."""
    try:
        from shap import TreeExplainer
    except ModuleNotFoundError as error:
        if error.name == "shap":
            raise RuntimeError('Установите SHAP командой python -m pip install -e ".[shap]".') from error
        raise

    forest = trained.pipeline.named_steps["rf"]
    positive = np.flatnonzero(forest.classes_ == 1)
    if len(positive) != 1:
        raise ValueError("SHAP: положительный класс 1 не найден.")

    preprocessor = trained.pipeline.named_steps["preprocess"]
    x_test = np.asarray(preprocessor.transform(trained.x_test), dtype=float)
    mapping = trained.transformed_to_original
    if len(mapping) != x_test.shape[1] or set(mapping) != set(trained.original_features):
        raise ValueError("SHAP: сопоставление преобразованных и исходных признаков не совпадает.")

    explainer = TreeExplainer(forest, feature_perturbation="tree_path_dependent")
    values = np.asarray(explainer.shap_values(x_test))
    if values.shape != (*x_test.shape, len(forest.classes_)):
        raise ValueError(f"SHAP: неожиданный размер массива оценок {values.shape}.")

    contributions = values[:, :, positive[0]]
    original = trained.original_features
    positions = {feature: i for i, feature in enumerate(original)}
    grouped = np.zeros((len(x_test), len(original)))
    # Contributions from a feature's one-hot columns can cancel within each row.
    for column, feature in enumerate(mapping):
        grouped[:, positions[feature]] += contributions[:, column]
    importance = np.abs(grouped).mean(axis=0)
    if not np.isfinite(importance).all():
        raise ValueError("SHAP: получены неконечные оценки.")

    rankings = pd.DataFrame({"method": "shap", "feature": original, "importance": importance})
    rankings["rank"] = rankings["importance"].rank(method="average", ascending=False)
    return rankings
