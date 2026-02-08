"""
Random Forest model training on GPU using cuML.

Supports both classification (RandomForestClassifier) and regression
(RandomForestRegressor) with configurable hyperparameters.
"""

import logging
from typing import Any, Dict, Optional, Union

logger = logging.getLogger(__name__)


def train_random_forest(
    X_train: Any,
    y_train: Any,
    task: str = "classification",
    n_estimators: int = 100,
    max_depth: int = 16,
    max_features: Union[str, int, float] = "sqrt",
    n_bins: int = 128,
    split_criterion: Optional[str] = None,
    bootstrap: bool = True,
    max_samples: float = 1.0,
    min_samples_leaf: int = 1,
    min_samples_split: int = 2,
    random_state: Optional[int] = 42,
) -> Any:
    """Train a GPU-accelerated Random Forest model.

    Args:
        X_train: Training features as a CuPy array or cuDF DataFrame.
        y_train: Training targets.
        task: Either "classification" or "regression".
        n_estimators: Number of trees in the forest.
        max_depth: Maximum depth of each tree.
        max_features: Number of features considered per split.
        n_bins: Number of histogram bins for split finding.
        split_criterion: Split quality metric. Defaults to "gini" for
            classification, "mse" for regression.
        bootstrap: Whether to use bootstrap sampling.
        max_samples: Fraction of samples per tree when bootstrap is True.
        min_samples_leaf: Minimum samples required at a leaf node.
        min_samples_split: Minimum samples required to split a node.
        random_state: Seed for reproducibility.

    Returns:
        Fitted cuML RandomForestClassifier or RandomForestRegressor.
    """
    if split_criterion is None:
        split_criterion = "gini" if task == "classification" else "mse"

    common_params = dict(
        n_estimators=n_estimators,
        max_depth=max_depth,
        max_features=max_features,
        n_bins=n_bins,
        split_criterion=split_criterion,
        bootstrap=bootstrap,
        max_samples=max_samples,
        min_samples_leaf=min_samples_leaf,
        min_samples_split=min_samples_split,
        random_state=random_state,
    )

    if task == "classification":
        from cuml.ensemble import RandomForestClassifier
        model = RandomForestClassifier(**common_params)
        logger.info(
            "Training RandomForestClassifier: %d trees, max_depth=%d, n_bins=%d",
            n_estimators, max_depth, n_bins,
        )
    elif task == "regression":
        from cuml.ensemble import RandomForestRegressor
        model = RandomForestRegressor(**common_params)
        logger.info(
            "Training RandomForestRegressor: %d trees, max_depth=%d, n_bins=%d",
            n_estimators, max_depth, n_bins,
        )
    else:
        raise ValueError(f"Unknown task: {task!r}. Expected 'classification' or 'regression'.")

    model.fit(X_train, y_train)
    logger.info("Training complete.")
    return model
