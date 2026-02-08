#!/usr/bin/env python3
"""
Run optimized inference using the Forest Inference Library (FIL).

Loads a trained model (from cuML, scikit-learn, or a file), optionally
runs the FIL optimizer, and executes predictions on input data.

Usage:
    python scripts/infer.py
    python scripts/infer.py --model-path models/random_forest_model.pkl
    python scripts/infer.py --config config/default.yaml --optimize --batch-size 2048
    python scripts/infer.py --help
"""

import argparse
import logging
import sys
import time
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config
from src.inference.fil_predictor import FILPredictor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to a YAML config file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--model-path", type=str, default=None,
        help="Path to a saved model file (pickle or model format)",
    )
    parser.add_argument(
        "--task", choices=["classification", "regression"], default=None,
        help="Override the task type",
    )
    parser.add_argument(
        "--precision", choices=["single", "double"], default=None,
        help="FIL floating-point precision",
    )
    parser.add_argument(
        "--layout", choices=["depth_first", "breadth_first", "layered"], default=None,
        help="FIL tree memory layout",
    )
    parser.add_argument(
        "--optimize", action="store_true", default=None,
        help="Run FIL optimizer before inference",
    )
    parser.add_argument(
        "--batch-size", type=int, default=None,
        help="Batch size for FIL optimization",
    )
    parser.add_argument(
        "--n-samples", type=int, default=1000,
        help="Number of synthetic samples for benchmarking",
    )
    parser.add_argument(
        "--n-features", type=int, default=20,
        help="Number of features (must match trained model)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Load config
    cfg = load_config(args.config)
    train_cfg = cfg["training"]
    infer_cfg = cfg["inference"]
    export_cfg = cfg["export"]

    task = args.task or train_cfg["task"]
    is_classifier = task == "classification"
    precision = args.precision or infer_cfg["precision"]
    layout = args.layout or infer_cfg["layout"]
    do_optimize = args.optimize if args.optimize is not None else infer_cfg.get("optimize", True)
    batch_size = args.batch_size or infer_cfg.get("optimize_batch_size", 1024)

    # --- Step 5: FIL Model Loading ---
    logger.info("=" * 60)
    logger.info("Step 5: FIL Model Loading")
    logger.info("=" * 60)

    predictor = FILPredictor(
        is_classifier=is_classifier,
        precision=precision,
        layout=layout,
    )

    model_path = args.model_path
    if model_path is None:
        model_path = str(
            Path(export_cfg["output_dir"]) / f"{export_cfg['model_name']}.pkl"
        )

    if model_path.endswith(".pkl"):
        # Load cuML model from pickle, then convert to FIL
        from src.models.exporter import load_model
        cuml_model = load_model(model_path)
        predictor.load_from_cuml_model(cuml_model)
    else:
        # Load directly from file (XGBoost, LightGBM, Treelite)
        predictor.load_from_file(model_path)

    logger.info("Loaded model with %d trees", predictor.num_trees)

    # --- Step 6: Inference Optimization ---
    if do_optimize:
        logger.info("=" * 60)
        logger.info("Step 6: Inference Optimization")
        logger.info("=" * 60)
        predictor.optimize(batch_size=batch_size)

    # --- Step 7: Production Inference ---
    logger.info("=" * 60)
    logger.info("Step 7: Production Inference (benchmark)")
    logger.info("=" * 60)

    import cupy as cp
    n_samples = args.n_samples
    n_features = args.n_features
    X_test = cp.random.randn(n_samples, n_features, dtype=cp.float32)

    # Warm-up run
    _ = predictor.predict(X_test)

    # Timed run
    start = time.perf_counter()
    predictions = predictor.predict(X_test)
    elapsed = time.perf_counter() - start

    logger.info("Predicted %d samples in %.4f seconds (%.0f samples/sec)",
                n_samples, elapsed, n_samples / elapsed)

    if is_classifier:
        logger.info("Running predict_proba ...")
        proba_start = time.perf_counter()
        probabilities = predictor.predict_proba(X_test)
        proba_elapsed = time.perf_counter() - proba_start
        logger.info("predict_proba: %.4f seconds (%.0f samples/sec)",
                     proba_elapsed, n_samples / proba_elapsed)

    # Per-tree predictions
    logger.info("Running predict_per_tree ...")
    per_tree_start = time.perf_counter()
    per_tree = predictor.predict_per_tree(X_test)
    per_tree_elapsed = time.perf_counter() - per_tree_start
    logger.info("predict_per_tree: %.4f seconds", per_tree_elapsed)

    # Leaf node IDs
    logger.info("Running apply (leaf node IDs) ...")
    apply_start = time.perf_counter()
    leaf_ids = predictor.apply(X_test)
    apply_elapsed = time.perf_counter() - apply_start
    logger.info("apply: %.4f seconds", apply_elapsed)

    logger.info("=" * 60)
    logger.info("Inference pipeline complete.")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
