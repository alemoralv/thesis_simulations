"""I/O helpers for typed experiment configurations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from src.config.schemas import ExperimentConfig


def validate_config(config: ExperimentConfig | Mapping[str, Any]) -> ExperimentConfig:
    """Validate and normalize a configuration object.

    Args:
        config: Either an `ExperimentConfig` instance or a mapping with compatible keys.

    Returns:
        ExperimentConfig: A validated configuration instance.
    """
    if isinstance(config, ExperimentConfig):
        return ExperimentConfig.model_validate(config.model_dump())
    return ExperimentConfig.model_validate(dict(config))


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate a configuration from a JSON file.

    Args:
        path: Path to a JSON configuration file.

    Returns:
        ExperimentConfig: The validated configuration.
    """
    file_path = Path(path)
    raw_json = file_path.read_text(encoding="utf-8")
    return ExperimentConfig.model_validate_json(raw_json)


def save_config(config: ExperimentConfig, path: str | Path) -> None:
    """Serialize a configuration to a JSON file.

    Args:
        config: Typed experiment configuration to persist.
        path: Destination path for the serialized JSON.
    """
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    json_payload = config.model_dump_json(indent=2)
    file_path.write_text(json_payload, encoding="utf-8")


__all__ = ["load_config", "save_config", "validate_config"]
