"""Tests for end-to-end visualization artifact generation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.config.defaults import get_default_config
from src.config.schemas import ExperimentConfig
from src.experiments.visualization_pipeline import generate_visualization_artifacts


def _tiny_config(*, output_dir: Path) -> ExperimentConfig:
    """Build a tiny config for fast artifact-generation tests."""
    base = get_default_config()
    return base.model_copy(
        update={
            "basis": base.basis.model_copy(update={"K": 4}),
            "time_grid": base.time_grid.model_copy(update={"T": 0.2, "dt": 0.1, "num_steps": 2}),
            "graph_discretization": base.graph_discretization.model_copy(update={"label_grid_size_M": 6}),
            "particle_system": base.particle_system.model_copy(
                update={
                    "N_list": [4, 8],
                    "number_of_replicas_R": 2,
                    "number_of_outer_trials_S": 1,
                }
            ),
            "independent_process": base.independent_process.model_copy(
                update={"picard_max_iterations": 4, "picard_tolerance": 1e-3}
            ),
            "diagnostics": base.diagnostics.model_copy(
                update={
                    "fixed_diagnostic_times": [0.1, 0.2],
                    "output_directory": str(output_dir),
                    "artifacts_directory": str(output_dir / "artifacts"),
                }
            ),
        }
    )


def test_generate_visualization_artifacts_creates_dashboard_inputs(tmp_path: Path) -> None:
    """Expected case: generator creates manifest, study, and per-N payloads."""
    cfg = _tiny_config(output_dir=tmp_path / "viz")
    result = generate_visualization_artifacts(
        cfg=cfg,
        output_dir=tmp_path / "viz",
        epsilons=[0.2],
        generate_static_figures=False,
    )

    assert result.config_path.exists()
    assert result.study_path.exists()
    assert result.manifest_path.exists()
    assert set(result.particle_paths_by_n.keys()) == {4, 8}
    assert set(result.limit_paths_by_n.keys()) == {4, 8}

    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert sorted(int(key) for key in manifest["particle_by_n"].keys()) == [4, 8]
    assert sorted(int(key) for key in manifest["limit_by_n"].keys()) == [4, 8]


def test_generate_visualization_artifacts_allows_single_n_override(tmp_path: Path) -> None:
    """Edge case: use one N value with no static rendering."""
    cfg = _tiny_config(output_dir=tmp_path / "viz")
    result = generate_visualization_artifacts(
        cfg=cfg,
        output_dir=tmp_path / "viz",
        n_list=[8],
        epsilons=[0.1, 0.3],
        generate_static_figures=False,
    )

    assert list(result.particle_paths_by_n.keys()) == [8]
    assert list(result.limit_paths_by_n.keys()) == [8]
    assert result.static_figure_paths == []


def test_generate_visualization_artifacts_rejects_negative_epsilon(tmp_path: Path) -> None:
    """Failure case: negative epsilon values are rejected."""
    cfg = _tiny_config(output_dir=tmp_path / "viz")
    with pytest.raises(ValueError, match="epsilons must be non-negative"):
        generate_visualization_artifacts(
            cfg=cfg,
            output_dir=tmp_path / "viz",
            epsilons=[-0.1],
            generate_static_figures=False,
        )

