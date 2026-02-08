"""
Dataset loading, preprocessing, and train/test splitting.

Supports both built-in synthetic datasets for quick experimentation
and custom data via CSV files or NumPy/CuPy arrays.
"""

import logging
from typing import Any, Dict, Optional, Tuple, Union

import cupy as cp
import numpy as np

logger = logging.getLogger(__name__)


def load_builtin_dataset(
    task: str = "classification",
    n_samples: int = 10000,
    n_features: int = 20,
    n_classes: int = 2,
    random_state: int = 42,
) -> Tuple[cp.ndarray, cp.ndarray]:
    """Generate a synthetic dataset on GPU for testing.

    Args:
        task: Either "classification" or "regression".
        n_samples: Number of samples to generate.
        n_features: Number of features per sample.
        n_classes: Number of classes (classification only).
        random_state: Seed for reproducibility.

    Returns:
        Tuple of (X, y) as CuPy arrays on GPU.
    """
    rng = cp.random.RandomState(random_state)
    X = rng.randn(n_samples, n_features, dtype=cp.float32)

    if task == "classification":
        # Create linearly separable clusters with some noise
        weights = rng.randn(n_features, dtype=cp.float32)
        logits = X @ weights
        if n_classes == 2:
            y = (logits > 0).astype(cp.int32)
        else:
            thresholds = cp.percentile(logits, cp.linspace(0, 100, n_classes + 1)[1:-1])
            y = cp.digitize(logits, thresholds).astype(cp.int32)
        logger.info(
            "Generated classification dataset: %d samples, %d features, %d classes",
            n_samples, n_features, n_classes,
        )
    elif task == "regression":
        weights = rng.randn(n_features, dtype=cp.float32)
        y = X @ weights + rng.randn(n_samples, dtype=cp.float32) * 0.1
        logger.info(
            "Generated regression dataset: %d samples, %d features",
            n_samples, n_features,
        )
    else:
        raise ValueError(f"Unknown task: {task!r}. Expected 'classification' or 'regression'.")

    return X, y


def load_csv_dataset(
    path: str,
    target_column: str,
    feature_columns: Optional[list] = None,
) -> Tuple[cp.ndarray, cp.ndarray]:
    """Load a dataset from a CSV file into GPU memory.

    Args:
        path: Path to the CSV file.
        target_column: Name of the target column.
        feature_columns: List of feature column names. If None, uses all
            columns except the target.

    Returns:
        Tuple of (X, y) as CuPy arrays on GPU.
    """
    import cudf

    df = cudf.read_csv(path)
    logger.info("Loaded CSV with %d rows and %d columns from %s", len(df), len(df.columns), path)

    y = df[target_column].values
    if feature_columns is not None:
        X = df[feature_columns].values
    else:
        X = df.drop(columns=[target_column]).values

    return cp.asarray(X, dtype=cp.float32), cp.asarray(y)


def prepare_data(
    X: Any,
    y: Any,
    test_size: float = 0.2,
    random_state: Optional[int] = 42,
) -> Tuple[Any, Any, Any, Any]:
    """Split data into train and test sets using cuML's GPU-native splitter.

    Args:
        X: Feature matrix (CuPy array, NumPy array, or cuDF DataFrame).
        y: Target vector.
        test_size: Fraction of data reserved for testing.
        random_state: Seed for reproducible splits.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).
    """
    from cuml.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state,
    )
    logger.info(
        "Train/test split: %d train samples, %d test samples (test_size=%.2f)",
        X_train.shape[0], X_test.shape[0], test_size,
    )
    return X_train, X_test, y_train, y_test
