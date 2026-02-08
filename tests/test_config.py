"""Tests for configuration loading."""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config, merge_cli_overrides


def test_load_default_config():
    """Default config loads without errors and has expected sections."""
    cfg = load_config()
    assert "data" in cfg
    assert "training" in cfg
    assert "export" in cfg
    assert "inference" in cfg


def test_default_config_values():
    """Default config has sane defaults for training."""
    cfg = load_config()
    assert cfg["training"]["n_estimators"] == 100
    assert cfg["training"]["max_depth"] == 16
    assert cfg["data"]["test_size"] == 0.2


def test_merge_cli_overrides():
    """CLI overrides update nested config keys."""
    cfg = {"training": {"n_estimators": 100, "max_depth": 16}}
    overrides = {"training.n_estimators": 200}
    merged = merge_cli_overrides(cfg, overrides)
    assert merged["training"]["n_estimators"] == 200
    assert merged["training"]["max_depth"] == 16


def test_load_missing_config():
    """Loading a non-existent config raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_config("/nonexistent/path/config.yaml")
