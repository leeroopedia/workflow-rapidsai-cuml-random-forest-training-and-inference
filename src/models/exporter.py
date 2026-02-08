"""
Model export and loading utilities.

Supports pickle serialization and Treelite model conversion for
cross-framework compatibility with XGBoost, LightGBM, and FIL.
"""

import logging
import os
import pickle
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


def export_model(
    model: Any,
    output_dir: str = "models",
    model_name: str = "random_forest_model",
    format: str = "pickle",
) -> str:
    """Export a trained Random Forest model to disk.

    Args:
        model: A fitted cuML RandomForest model.
        output_dir: Directory to save the model in.
        model_name: Base name for the saved file.
        format: Serialization format - "pickle" or "treelite".

    Returns:
        Path to the saved model file.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    if format == "pickle":
        path = os.path.join(output_dir, f"{model_name}.pkl")
        with open(path, "wb") as f:
            pickle.dump(model, f)
        logger.info("Model saved via pickle: %s", path)

    elif format == "treelite":
        tl_model = model.as_treelite()
        path = os.path.join(output_dir, f"{model_name}.treelite")
        tl_model.serialize_bytes()
        # Save the treelite bytes
        model_bytes = tl_model.serialize_bytes()
        with open(path, "wb") as f:
            f.write(model_bytes)
        logger.info("Model saved via Treelite: %s", path)

    else:
        raise ValueError(f"Unknown format: {format!r}. Expected 'pickle' or 'treelite'.")

    return path


def load_model(path: str) -> Any:
    """Load a pickled cuML Random Forest model from disk.

    Args:
        path: Path to the pickle file.

    Returns:
        The deserialized model.
    """
    with open(path, "rb") as f:
        model = pickle.load(f)
    logger.info("Model loaded from %s", path)
    return model
