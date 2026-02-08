"""
Forest Inference Library (FIL) predictor for optimized inference.

FIL provides 10-100x speedups over scikit-learn inference by leveraging
GPU parallelism for tree traversal. It supports models from cuML,
scikit-learn, XGBoost, and LightGBM via the Treelite interchange format.
"""

import logging
from typing import Any, Optional, Union

logger = logging.getLogger(__name__)


class FILPredictor:
    """High-throughput predictor backed by cuML's Forest Inference Library.

    FIL loads a trained tree ensemble model and provides optimized GPU or CPU
    inference with configurable memory layouts and chunk sizes.

    Args:
        is_classifier: Whether the loaded model performs classification.
        precision: Floating-point precision - "single" or "double".
        layout: Tree memory layout - "depth_first", "breadth_first", or "layered".
        device: Inference device - "gpu" or "cpu".
    """

    def __init__(
        self,
        is_classifier: bool = True,
        precision: str = "single",
        layout: str = "depth_first",
        device: str = "gpu",
    ) -> None:
        self.is_classifier = is_classifier
        self.precision = precision
        self.layout = layout
        self.device = device
        self._fil_model = None

    def load_from_cuml_model(self, cuml_model: Any) -> "FILPredictor":
        """Load a trained cuML Random Forest model into FIL.

        This converts the cuML model to a Treelite representation and
        loads it into the FIL engine for optimized inference.

        Args:
            cuml_model: A fitted cuML RandomForestClassifier or
                RandomForestRegressor.

        Returns:
            Self, for method chaining.
        """
        self._fil_model = cuml_model.as_fil(layout=self.layout)
        self._fil_model.is_classifier = self.is_classifier
        logger.info(
            "Loaded cuML model into FIL (trees=%d, layout=%s, precision=%s)",
            self._fil_model.num_trees(), self.layout, self.precision,
        )
        return self

    def load_from_sklearn(self, sklearn_model: Any) -> "FILPredictor":
        """Load a scikit-learn Random Forest model into FIL.

        Args:
            sklearn_model: A fitted sklearn RandomForestClassifier or
                RandomForestRegressor.

        Returns:
            Self, for method chaining.
        """
        from cuml.fil import ForestInference

        self._fil_model = ForestInference.load_from_sklearn(
            sklearn_model,
            is_classifier=self.is_classifier,
            precision=self.precision,
            layout=self.layout,
        )
        logger.info(
            "Loaded sklearn model into FIL (trees=%d, layout=%s)",
            self._fil_model.num_trees(), self.layout,
        )
        return self

    def load_from_treelite(self, treelite_model: Any) -> "FILPredictor":
        """Load a Treelite model object into FIL.

        Args:
            treelite_model: A ``treelite.Model`` instance.

        Returns:
            Self, for method chaining.
        """
        from cuml.fil import ForestInference

        self._fil_model = ForestInference.load_from_treelite_model(
            treelite_model,
            is_classifier=self.is_classifier,
            precision=self.precision,
            layout=self.layout,
        )
        logger.info(
            "Loaded Treelite model into FIL (trees=%d, layout=%s)",
            self._fil_model.num_trees(), self.layout,
        )
        return self

    def load_from_file(self, path: str) -> "FILPredictor":
        """Load a model from a serialized file (XGBoost, LightGBM, Treelite).

        FIL auto-detects the file format based on the file extension.

        Args:
            path: Path to the serialized model file.

        Returns:
            Self, for method chaining.
        """
        from cuml.fil import ForestInference

        self._fil_model = ForestInference.load(
            path,
            is_classifier=self.is_classifier,
            precision=self.precision,
            layout=self.layout,
        )
        logger.info(
            "Loaded model from %s into FIL (trees=%d, layout=%s)",
            path, self._fil_model.num_trees(), self.layout,
        )
        return self

    def optimize(
        self,
        batch_size: int = 1024,
        timeout: float = 0.2,
    ) -> "FILPredictor":
        """Run FIL's automatic optimizer to find the best layout and chunk size.

        The optimizer benchmarks different configurations on synthetic data
        and selects the one with highest throughput for the given batch size.

        Args:
            batch_size: Expected inference batch size to optimize for.
            timeout: Time budget in seconds for benchmarking each configuration.

        Returns:
            Self, for method chaining.
        """
        self._check_loaded()
        logger.info("Optimizing FIL for batch_size=%d ...", batch_size)
        self._fil_model.optimize(batch_size=batch_size, timeout=timeout)
        logger.info(
            "Optimization complete: layout=%s, chunk_size=%s",
            self._fil_model.layout,
            getattr(self._fil_model, "default_chunk_size", "auto"),
        )
        return self

    def predict(self, X: Any, threshold: Optional[float] = 0.5) -> Any:
        """Predict class labels (classification) or values (regression).

        Args:
            X: Input features as a CuPy array, NumPy array, or cuDF DataFrame.
            threshold: Decision threshold for binary classification.

        Returns:
            Predicted labels or values.
        """
        self._check_loaded()
        return self._fil_model.predict(X, threshold=threshold)

    def predict_proba(self, X: Any) -> Any:
        """Predict class probabilities (classification only).

        Args:
            X: Input features.

        Returns:
            Array of shape (n_samples, n_classes) with class probabilities.
        """
        self._check_loaded()
        return self._fil_model.predict_proba(X)

    def predict_per_tree(self, X: Any) -> Any:
        """Get predictions from each individual tree.

        Useful for custom ensembling strategies or model analysis.

        Args:
            X: Input features.

        Returns:
            Array of shape (n_samples, n_trees) with per-tree outputs.
        """
        self._check_loaded()
        return self._fil_model.predict_per_tree(X)

    def apply(self, X: Any) -> Any:
        """Get leaf node IDs for each sample and tree.

        Useful for similarity analysis (samples reaching the same leaf
        nodes are considered similar by the model).

        Args:
            X: Input features.

        Returns:
            Array of shape (n_samples, n_trees) with leaf node IDs.
        """
        self._check_loaded()
        return self._fil_model.apply(X)

    @property
    def num_trees(self) -> int:
        """Number of trees in the loaded model."""
        self._check_loaded()
        return self._fil_model.num_trees()

    def _check_loaded(self) -> None:
        """Verify that a model has been loaded before inference."""
        if self._fil_model is None:
            raise RuntimeError(
                "No model loaded. Call one of the load_from_* methods first."
            )
