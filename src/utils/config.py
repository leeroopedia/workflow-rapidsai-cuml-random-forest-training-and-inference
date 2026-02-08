"""
Configuration loading and merging utilities.

Loads YAML config files and supports overriding individual values
via command-line arguments.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config" / "default.yaml"


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load a YAML configuration file.

    If no path is given, loads the built-in ``config/default.yaml``.

    Args:
        config_path: Path to a YAML config file, or None for defaults.

    Returns:
        Parsed configuration dictionary.
    """
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path) as f:
        config = yaml.safe_load(f)

    logger.info("Loaded config from %s", path)
    return config


def merge_cli_overrides(config: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Merge command-line overrides into the config dictionary.

    Supports dot-notation keys like ``training.n_estimators=200``.

    Args:
        config: Base configuration dictionary.
        overrides: Flat dictionary of key-value overrides. Keys can use
            dot notation to reference nested values.

    Returns:
        Updated config dictionary.
    """
    for key, value in overrides.items():
        parts = key.split(".")
        target = config
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        target[parts[-1]] = value
        logger.debug("Override: %s = %r", key, value)

    return config
