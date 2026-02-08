#!/usr/bin/env python3
"""
Train a GPU-accelerated Random Forest model using cuML.

Generates (or loads) data, trains a RandomForestClassifier or
RandomForestRegressor, evaluates on a held-out test set, and optionally
exports the model to disk.

Usage:
    python scripts/train.py
    python scripts/train.py --config config/default.yaml
    python scripts/train.py --task regression --n-estimators 200 --max-depth 12
    python scripts/train.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config
from src.data.dataset import load_builtin_dataset, prepare_data
from src.models.trainer import train_random_forest
from src.models.evaluator import evaluate_model
from src.models.exporter import export_model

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

    # Data overrides
    data_group = parser.add_argument_group("data")
    data_group.add_argument("--task", choices=["classification", "regression"], default=None)
    data_group.add_argument("--n-samples", type=int, default=None)
    data_group.add_argument("--n-features", type=int, default=None)
    data_group.add_argument("--n-classes", type=int, default=None)
    data_group.add_argument("--test-size", type=float, default=None)
    data_group.add_argument("--csv-path", type=str, default=None, help="Path to a CSV dataset")
    data_group.add_argument("--target-column", type=str, default=None, help="Target column in CSV")

    # Training overrides
    train_group = parser.add_argument_group("training")
    train_group.add_argument("--n-estimators", type=int, default=None)
    train_group.add_argument("--max-depth", type=int, default=None)
    train_group.add_argument("--max-features", type=str, default=None)
    train_group.add_argument("--n-bins", type=int, default=None)
    train_group.add_argument("--split-criterion", type=str, default=None)
    train_group.add_argument("--random-state", type=int, default=None)

    # Export overrides
    export_group = parser.add_argument_group("export")
    export_group.add_argument("--export-format", choices=["pickle", "treelite"], default=None)
    export_group.add_argument("--output-dir", type=str, default=None)
    export_group.add_argument("--no-export", action="store_true", help="Skip model export")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Load config
    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    export_cfg = cfg["export"]

    # Apply CLI overrides
    task = args.task or train_cfg["task"]
    n_samples = args.n_samples or data_cfg["n_samples"]
    n_features = args.n_features or data_cfg["n_features"]
    n_classes = args.n_classes or data_cfg.get("n_classes", 2)
    test_size = args.test_size or data_cfg["test_size"]
    random_state = args.random_state if args.random_state is not None else train_cfg.get("random_state", 42)

    # --- Step 1: Data Preparation ---
    logger.info("=" * 60)
    logger.info("Step 1: Data Preparation")
    logger.info("=" * 60)

    if args.csv_path:
        from src.data.dataset import load_csv_dataset
        X, y = load_csv_dataset(args.csv_path, args.target_column)
    else:
        X, y = load_builtin_dataset(
            task=task,
            n_samples=n_samples,
            n_features=n_features,
            n_classes=n_classes,
            random_state=random_state,
        )

    X_train, X_test, y_train, y_test = prepare_data(
        X, y, test_size=test_size, random_state=random_state,
    )

    # --- Step 2: Random Forest Training ---
    logger.info("=" * 60)
    logger.info("Step 2: Random Forest Training")
    logger.info("=" * 60)

    # Parse max_features override
    max_features = train_cfg["max_features"]
    if args.max_features is not None:
        try:
            max_features = float(args.max_features)
        except ValueError:
            max_features = args.max_features

    model = train_random_forest(
        X_train, y_train,
        task=task,
        n_estimators=args.n_estimators or train_cfg["n_estimators"],
        max_depth=args.max_depth or train_cfg["max_depth"],
        max_features=max_features,
        n_bins=args.n_bins or train_cfg["n_bins"],
        split_criterion=args.split_criterion or train_cfg.get("split_criterion"),
        bootstrap=train_cfg["bootstrap"],
        max_samples=train_cfg["max_samples"],
        min_samples_leaf=train_cfg["min_samples_leaf"],
        min_samples_split=train_cfg["min_samples_split"],
        random_state=random_state,
    )

    # --- Step 3: Model Evaluation ---
    logger.info("=" * 60)
    logger.info("Step 3: Model Evaluation")
    logger.info("=" * 60)

    results = evaluate_model(model, X_test, y_test, task=task)

    # --- Step 4: Model Export ---
    if not args.no_export:
        logger.info("=" * 60)
        logger.info("Step 4: Model Export")
        logger.info("=" * 60)

        model_path = export_model(
            model,
            output_dir=args.output_dir or export_cfg["output_dir"],
            model_name=export_cfg["model_name"],
            format=args.export_format or export_cfg["format"],
        )
        logger.info("Model exported to: %s", model_path)

    logger.info("=" * 60)
    logger.info("Training pipeline complete. Score: %.4f", results["score"])
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
