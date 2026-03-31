"""Unit tests for typed configuration schemas and I/O."""

from pathlib import Path

import pytest

from src.config.defaults import get_default_config
from src.config.io import load_config, save_config, validate_config
from src.config.schemas import ExperimentConfig


def test_validate_default_config_expected_case() -> None:
    """Default baseline configuration validates successfully."""
    config = get_default_config()
    validated = validate_config(config)
    assert isinstance(validated, ExperimentConfig)
    assert validated == config


def test_diagnostic_time_on_boundary_is_valid_edge_case() -> None:
    """Boundary diagnostic times at t=0 and t=T are accepted."""
    payload = get_default_config().model_dump()
    payload["diagnostics"]["fixed_diagnostic_times"] = [0.0, payload["time_grid"]["T"]]
    validated = validate_config(payload)
    assert validated.diagnostics.fixed_diagnostic_times == [0.0, validated.time_grid.T]


def test_incompatible_time_grid_raises_failure_case() -> None:
    """Incompatible T, dt, and num_steps must fail validation."""
    payload = get_default_config().model_dump()
    payload["time_grid"]["num_steps"] = 99
    with pytest.raises(ValueError):
        validate_config(payload)


def test_config_round_trip_serialization(tmp_path: Path) -> None:
    """Save and load preserves the exact configuration payload."""
    config = get_default_config()
    config_path = tmp_path / "experiment_config.json"
    save_config(config, config_path)
    loaded = load_config(config_path)
    assert loaded == config
