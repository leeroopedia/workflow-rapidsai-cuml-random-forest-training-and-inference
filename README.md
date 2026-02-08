# cuML Random Forest Training and FIL Inference

> Train GPU-accelerated Random Forest models with RAPIDS cuML and deploy them for high-throughput inference using the Forest Inference Library (FIL).

## Overview

### What is this?

This workflow covers the complete lifecycle of a Random Forest model on GPU — from generating or loading data, training a classifier or regressor with cuML, evaluating performance, and then deploying the trained model through cuML's Forest Inference Library (FIL) for production-speed predictions.

### Why use this?

Training tree-based ensemble models on CPU can be slow for large datasets. cuML's Random Forest implementation leverages GPU parallelism to speed up both training and inference. FIL takes this further by providing a specialized inference engine that is 10–100x faster than scikit-learn for serving predictions, and it accepts models from cuML, scikit-learn, XGBoost, and LightGBM without retraining.

### When to use this?

Use this workflow when you have a tabular classification or regression problem and access to an NVIDIA GPU. It is a good fit when:

- You need fast training on large datasets (millions of rows).
- You want high-throughput inference for serving or batch scoring.
- You already have a scikit-learn, XGBoost, or LightGBM model and want to accelerate inference without retraining.

**Example use cases:**

- Fraud detection on streaming transaction data with low-latency requirements.
- Large-scale customer churn prediction using a Random Forest classifier.
- Batch scoring of regression models (e.g., price estimation) where throughput matters.

---

## Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA 12.x drivers
- RAPIDS cuML (see [rapids.ai/start](https://rapids.ai/start.html) for installation)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-rapidsai-cuml-random-forest-training-and-inference.git
cd workflow-rapidsai-cuml-random-forest-training-and-inference
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run the full 7-step workflow with default settings
python scripts/run_workflow.py

# Train only (classification, 200 trees, depth 12)
python scripts/train.py --task classification --n-estimators 200 --max-depth 12

# Run FIL inference on a saved model
python scripts/infer.py --model-path models/random_forest_model.pkl --optimize
```

---

## Project Structure

```
workflow-rapidsai-cuml-random-forest-training-and-inference/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml            # Default hyperparameters and settings
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset.py          # Data generation, CSV loading, train/test split
│   ├── models/
│   │   ├── __init__.py
│   │   ├── trainer.py          # Random Forest training (classifier + regressor)
│   │   ├── evaluator.py        # Accuracy / R² evaluation and feature importances
│   │   └── exporter.py         # Pickle and Treelite model export / load
│   ├── inference/
│   │   ├── __init__.py
│   │   └── fil_predictor.py    # FIL-based predictor: load, optimize, predict
│   └── utils/
│       ├── __init__.py
│       └── config.py           # YAML config loading and CLI override merging
├── scripts/
│   ├── train.py                # Training entry point (Steps 1–4)
│   ├── infer.py                # Inference entry point (Steps 5–7)
│   └── run_workflow.py         # Full end-to-end pipeline (Steps 1–7)
└── tests/
    ├── __init__.py
    └── test_config.py          # Config loading tests
```

**Why this structure?** The workflow has two distinct phases — training and inference — that are often run independently in production. Separating `src/models/` (training, evaluation, export) from `src/inference/` (FIL loading and prediction) reflects this operational boundary. The `scripts/` directory provides thin entry points that wire the pieces together, while `config/` keeps hyperparameters out of code.

---

## Configuration

All settings live in `config/default.yaml` and can be overridden via CLI flags.

### Key Parameters

| Section | Parameter | Description | Default |
|---------|-----------|-------------|---------|
| `data` | `n_samples` | Number of synthetic samples | `10000` |
| `data` | `test_size` | Fraction held out for testing | `0.2` |
| `training` | `task` | `"classification"` or `"regression"` | `"classification"` |
| `training` | `n_estimators` | Number of trees | `100` |
| `training` | `max_depth` | Maximum tree depth | `16` |
| `training` | `max_features` | Features per split (`"sqrt"`, `"log2"`, float) | `"sqrt"` |
| `training` | `n_bins` | Histogram bins for split finding | `128` |
| `training` | `split_criterion` | `"gini"` / `"entropy"` (clf) or `"mse"` / `"poisson"` (reg) | `"gini"` |
| `inference` | `precision` | `"single"` or `"double"` | `"single"` |
| `inference` | `layout` | `"depth_first"`, `"breadth_first"`, or `"layered"` | `"depth_first"` |
| `inference` | `optimize` | Run FIL optimizer before inference | `true` |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows seven steps, matching the cuML Random Forest + FIL lifecycle:

1. **Data Preparation** — Load data into GPU memory and split into train/test sets using `cuml.model_selection.train_test_split`.
2. **Random Forest Training** — Fit a `RandomForestClassifier` or `RandomForestRegressor` on the training data.
3. **Model Evaluation** — Compute accuracy (classification) or R² (regression), inspect feature importances.
4. **Model Export** — Save the model as a pickle file or convert to Treelite format for cross-framework use.
5. **FIL Model Loading** — Load the model into the Forest Inference Library. Accepts cuML, scikit-learn, XGBoost, LightGBM, and Treelite models.
6. **Inference Optimization** — Run `optimize()` to benchmark tree memory layouts and chunk sizes for the target batch size.
7. **Production Inference** — Call `predict()`, `predict_proba()`, `predict_per_tree()`, or `apply()` through FIL.

### Training Only

```bash
python scripts/train.py --task classification --n-estimators 200 --max-depth 12

# Regression with custom data
python scripts/train.py --task regression --csv-path data/my_data.csv --target-column price
```

### Inference Only

```bash
# Load a saved model and benchmark inference
python scripts/infer.py --model-path models/random_forest_model.pkl --optimize --batch-size 2048

# Use double precision
python scripts/infer.py --model-path models/random_forest_model.pkl --precision double
```

### Full Pipeline

```bash
python scripts/run_workflow.py --task classification --n-estimators 300 --n-samples 50000
```

### Advanced: Loading scikit-learn or XGBoost Models

FIL can accelerate existing models without retraining:

```python
from src.inference.fil_predictor import FILPredictor

# From a scikit-learn model
from sklearn.ensemble import RandomForestClassifier as SklearnRF
skl_model = SklearnRF(n_estimators=100).fit(X_train_np, y_train_np)

predictor = FILPredictor(is_classifier=True)
predictor.load_from_sklearn(skl_model)
predictor.optimize(batch_size=1024)
predictions = predictor.predict(X_test_gpu)

# From an XGBoost model file
predictor = FILPredictor(is_classifier=True)
predictor.load_from_file("model.xgb")
predictions = predictor.predict(X_test_gpu)
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

This project uses standard Python conventions with type hints. Format with:

```bash
pip install black
black src/ scripts/ tests/
```

---

## References

- [RAPIDS cuML documentation](https://docs.rapids.ai/api/cuml/stable/)
- [cuML Random Forest API](https://docs.rapids.ai/api/cuml/stable/api/ensemble/)
- [Forest Inference Library (FIL)](https://docs.rapids.ai/api/cuml/stable/api/forest/)
- [RAPIDS installation guide](https://rapids.ai/start.html)
- [cuML source repository](https://github.com/rapidsai/cuml)

---

## License

Apache License 2.0 — see the [cuML license](https://github.com/rapidsai/cuml/blob/branch-25.02/LICENSE) for details.
