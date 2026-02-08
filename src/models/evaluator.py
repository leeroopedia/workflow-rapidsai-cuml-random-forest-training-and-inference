"""
Model evaluation for trained Random Forest models.

Reports accuracy or R² depending on the task, along with optional
per-class probabilities for classifiers.
"""

import logging
from typing import Any, Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)


def evaluate_model(
    model: Any,
    X_test: Any,
    y_test: Any,
    task: str = "classification",
) -> Dict[str, Any]:
    """Evaluate a fitted Random Forest model on test data.

    Args:
        model: A fitted cuML RandomForestClassifier or RandomForestRegressor.
        X_test: Test features.
        y_test: True labels/targets for the test set.
        task: Either "classification" or "regression".

    Returns:
        Dictionary containing evaluation metrics:
            - "score": accuracy (classification) or R² (regression)
            - "predictions": predicted values
            - "probabilities": class probabilities (classification only)
    """
    predictions = model.predict(X_test)
    score = model.score(X_test, y_test)

    results: Dict[str, Any] = {
        "score": float(score),
        "predictions": predictions,
    }

    if task == "classification":
        logger.info("Test accuracy: %.4f", score)
        try:
            probabilities = model.predict_proba(X_test)
            results["probabilities"] = probabilities
        except Exception as e:
            logger.warning("Could not compute predict_proba: %s", e)
    else:
        logger.info("Test R² score: %.4f", score)

    # Feature importances
    try:
        importances = model.feature_importances_
        top_k = min(10, len(importances))
        top_indices = np.argsort(np.asarray(importances))[::-1][:top_k]
        logger.info("Top %d feature importances:", top_k)
        for rank, idx in enumerate(top_indices, 1):
            logger.info("  %d. feature_%d = %.4f", rank, idx, float(importances[idx]))
        results["feature_importances"] = importances
    except Exception as e:
        logger.debug("Could not retrieve feature importances: %s", e)

    return results
