import numpy as np
import pandas as pd


def build_mdi_oob_table_from_training_result(training_result):
    """Строит MDI-OOB таблицу по OOB-наблюдениям каждого дерева леса."""

    pipeline = training_result.pipeline

    if "rf" not in pipeline.named_steps:
        raise ValueError("Pipeline must contain a Random Forest step named 'rf'")

    if "preprocess" not in pipeline.named_steps:
        raise ValueError("Pipeline must contain a preprocessing step named 'preprocess'")

    forest = pipeline.named_steps["rf"]

    if not hasattr(forest, "estimators_"):
        raise ValueError("Random Forest must be fitted")

    if not forest.bootstrap:
        raise ValueError("MDI-OOB requires bootstrap=True")

    x_train = training_result.x_train
    y_train = training_result.y_train

    if len(x_train) != len(y_train):
        raise ValueError("x_train and y_train must have the same length")

    original_features = list(training_result.original_features)
    transformed_to_original = list(training_result.transformed_to_original)

    if not original_features or len(original_features) != len(set(original_features)):
        raise ValueError("Original features must be non-empty and unique")

    if len(transformed_to_original) != forest.n_features_in_:
        raise ValueError("Transformed feature mapping does not match the fitted forest")

    if set(transformed_to_original) != set(original_features):
        raise ValueError("Transformed features do not cover the original feature set")

    bootstrap_samples = forest.estimators_samples_

    if len(bootstrap_samples) != len(forest.estimators_):
        raise ValueError("Bootstrap samples do not match the number of trees")

    preprocessor = pipeline.named_steps["preprocess"]
    classes = list(forest.classes_)
    class_to_index = {value: index for index, value in enumerate(classes)}

    forest_importance = np.zeros(len(transformed_to_original), dtype=float)
    valid_trees = 0
    n_train = len(x_train)

    for estimator, bootstrap_indices in zip(forest.estimators_, bootstrap_samples):
        bootstrap_indices = np.asarray(bootstrap_indices, dtype=int)

        if np.any(bootstrap_indices < 0) or np.any(bootstrap_indices >= n_train):
            raise ValueError("Bootstrap index is outside the training data")

        in_bag = np.zeros(n_train, dtype=bool)
        in_bag[np.unique(bootstrap_indices)] = True
        oob_indices = np.flatnonzero(~in_bag)

        if len(oob_indices) == 0:
            continue

        x_oob = preprocessor.transform(x_train.iloc[oob_indices])
        y_oob = y_train.iloc[oob_indices].to_numpy()

        try:
            class_indices = np.asarray(
                [class_to_index[value] for value in y_oob],
                dtype=int,
            )
        except KeyError as error:
            raise ValueError("OOB target contains a class unknown to the forest") from error

        tree = estimator.tree_

        # В разных версиях sklearn tree.value может хранить
        # количества или доли классов. Нормализация покрывает оба случая.
        node_values = np.asarray(tree.value[:, 0, :], dtype=float)
        row_sums = node_values.sum(axis=1, keepdims=True)
        node_means = np.divide(
            node_values,
            row_sums,
            out=np.zeros_like(node_values),
            where=row_sums > 0,
        )

        paths = estimator.decision_path(x_oob)
        tree_importance = np.zeros(len(transformed_to_original), dtype=float)

        for row_index in range(len(oob_indices)):
            start = paths.indptr[row_index]
            end = paths.indptr[row_index + 1]
            path_nodes = paths.indices[start:end]
            path_set = set(path_nodes.tolist())
            true_class = class_indices[row_index]

            for node in path_nodes:
                feature_index = tree.feature[node]

                # Листья не имеют признака разделения.
                if feature_index < 0:
                    continue

                left = tree.children_left[node]
                right = tree.children_right[node]

                if left in path_set:
                    child = left
                elif right in path_set:
                    child = right
                else:
                    raise ValueError("Could not identify the OOB observation's tree branch")

                contribution = (
                    node_means[child, true_class]
                    - node_means[node, true_class]
                )
                tree_importance[feature_index] += contribution

        tree_importance /= len(oob_indices)
        forest_importance += tree_importance
        valid_trees += 1

    if valid_trees == 0:
        raise ValueError("No trees have out-of-bag observations")

    forest_importance /= valid_trees

    aggregated = {feature: 0.0 for feature in original_features}

    for feature, importance in zip(transformed_to_original, forest_importance):
        aggregated[feature] += float(importance)

    values = np.asarray(list(aggregated.values()), dtype=float)

    if not np.all(np.isfinite(values)):
        raise ValueError("MDI-OOB importance contains non-finite values")

    table = pd.DataFrame({
        "method": "mdi_oob",
        "feature": original_features,
        "importance": values,
    })

    table["rank"] = table["importance"].rank(
        method="average",
        ascending=False,
    )

    return table[
        ["method", "feature", "importance", "rank"]
    ].sort_values(
        "rank",
        ascending=True,
    ).reset_index(drop=True)
