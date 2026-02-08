#!/usr/bin/env python3
"""
Run the complete Random Forest Training and Inference workflow end-to-end.

This script executes all seven steps in sequence:
  1. Data Preparation
  2. Random Forest Training
  3. Model Evaluation
  4. Model Export
  5. FIL Model Loading
  6. Inference Optimization
  7. Production Inference

Usage:
    python scripts/run_workflow.py
    python scripts/run_workflow.py --config config/default.yaml
    python scripts/run_workflow.py --task regression --n-estimators 200
    python scripts/run_workflow.py --help
"""

import argparse
import logging
import sys
import time
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cupy as cp

from src.utils.config import load_config
from src.data.dataset import load_builtin_dataset, prepare_data
from src.models.trainer import train_random_forest
from src.models.evaluator import evaluate_model
from src.models.exporter import export_model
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
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--task", choices=["classification", "regression"], default=None)
    parser.add_argument("--n-estimators", type=int, default=None)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--n-samples", type=int, default=None)
    parser.add_argument("--n-features", type=int, default=None)
    parser.add_argument("--optimize-batch-size", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    export_cfg = cfg["export"]
    infer_cfg = cfg["inference"]

    task = args.task or train_cfg["task"]
    n_samples = args.n_samples or data_cfg["n_samples"]
    n_features = args.n_features or data_cfg["n_features"]
    random_state = train_cfg.get("random_state", 42)

    total_start = time.perf_counter()

    # ── Step 1: Data Preparation ─────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 1 / 7 : Data Preparation")
    logger.info("=" * 60)
    X, y = load_builtin_dataset(
        task=task,
        n_samples=n_samples,
        n_features=n_features,
        n_classes=data_cfg.get("n_classes", 2),
        random_state=random_state,
    )
    X_train, X_test, y_train, y_test = prepare_data(
        X, y,
        test_size=data_cfg["test_size"],
        random_state=random_state,
    )

    # ── Step 2: Random Forest Training ───────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 2 / 7 : Random Forest Training")
    logger.info("=" * 60)
    n_estimators = args.n_estimators or train_cfg["n_estimators"]
    max_depth = args.max_depth or train_cfg["max_depth"]

    model = train_random_forest(
        X_train, y_train,
        task=task,
        n_estimators=n_estimators,
        max_depth=max_depth,
        max_features=train_cfg["max_features"],
        n_bins=train_cfg["n_bins"],
        bootstrap=train_cfg["bootstrap"],
        random_state=random_state,
    )

    # ── Step 3: Model Evaluation ─────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 3 / 7 : Model Evaluation")
    logger.info("=" * 60)
    results = evaluate_model(model, X_test, y_test, task=task)

    # ── Step 4: Model Export ─────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 4 / 7 : Model Export")
    logger.info("=" * 60)
    model_path = export_model(
        model,
        output_dir=export_cfg["output_dir"],
        model_name=export_cfg["model_name"],
        format=export_cfg["format"],
    )

    # ── Step 5: FIL Model Loading ────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 5 / 7 : FIL Model Loading")
    logger.info("=" * 60)
    predictor = FILPredictor(
        is_classifier=(task == "classification"),
        precision=infer_cfg["precision"],
        layout=infer_cfg["layout"],
    )
    predictor.load_from_cuml_model(model)

    # ── Step 6: Inference Optimization ───────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 6 / 7 : Inference Optimization")
    logger.info("=" * 60)
    opt_batch = args.optimize_batch_size or infer_cfg.get("optimize_batch_size", 1024)
    if infer_cfg.get("optimize", True):
        predictor.optimize(batch_size=opt_batch)
    else:
        logger.info("Optimization disabled in config; skipping.")

    # ── Step 7: Production Inference ─────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 7 / 7 : Production Inference")
    logger.info("=" * 60)

    # Warm-up
    _ = predictor.predict(X_test)

    start = time.perf_counter()
    predictions = predictor.predict(X_test)
    elapsed = time.perf_counter() - start
    test_samples = X_test.shape[0]
    logger.info(
        "FIL predict: %d samples in %.4f s (%.0f samples/sec)",
        test_samples, elapsed, test_samples / elapsed,
    )

    if task == "classification":
        proba = predictor.predict_proba(X_test)
        logger.info("predict_proba shape: %s", proba.shape)

    per_tree = predictor.predict_per_tree(X_test)
    logger.info("predict_per_tree shape: %s", per_tree.shape)

    leaf_ids = predictor.apply(X_test)
    logger.info("apply (leaf IDs) shape: %s", leaf_ids.shape)

    total_elapsed = time.perf_counter() - total_start
    logger.info("=" * 60)
    logger.info("Workflow complete. Total elapsed: %.2f s | Score: %.4f",
                total_elapsed, results["score"])
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
