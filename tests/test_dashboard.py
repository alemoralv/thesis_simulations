"""Unit tests for serialized-artifact dashboard utilities."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("plotly")

from src.config.defaults import get_default_config
from src.visuals.dashboard import (
    _build_dgm_figure,
    _build_discrepancy_curve_figure,
    _build_fixed_time_law_figure,
    _build_path_embedding_figure,
    _build_probability_curve_figure,
    load_dashboard_bundle,
)


def test_dashboard_bundle_loads_and_builds_core_figures(tmp_path: Path) -> None:
    """Expected case: load a valid manifest and build all dashboard figure families."""
    manifest_path = _write_dashboard_fixture(tmp_path, particle_n_values=[8, 16], limit_n_values=[8, 16])
    bundle = load_dashboard_bundle(manifest_path)

    fig_kernels = _build_dgm_figure(bundle, n_particles=8)
    fig_path = _build_path_embedding_figure(bundle, n_particles=8, view_kind="particle")
    fig_law = _build_fixed_time_law_figure(bundle, n_particles=8, t_index=2)
    fig_disc = _build_discrepancy_curve_figure(bundle, fixed_time=0.5)
    fig_prob = _build_probability_curve_figure(bundle, epsilon=0.2, fixed_time=0.5)

    assert len(fig_kernels.data) == 4
    assert len(fig_path.data) == 1
    assert len(fig_law.data) == 2
    assert len(fig_disc.data) == 2
    assert len(fig_prob.data) == 2


def test_dashboard_bundle_raises_when_n_sets_do_not_intersect(tmp_path: Path) -> None:
    """Edge case: manifest without shared N keys fails fast with a clear error."""
    manifest_path = _write_dashboard_fixture(tmp_path, particle_n_values=[8], limit_n_values=[16])
    with pytest.raises(ValueError, match="shared N"):
        load_dashboard_bundle(manifest_path)


def test_dashboard_bundle_raises_for_invalid_manifest_mapping(tmp_path: Path) -> None:
    """Failure case: malformed manifest keys trigger explicit mapping validation."""
    config_path = tmp_path / "config.json"
    config_path.write_text(get_default_config().model_dump_json(indent=2), encoding="utf-8")
    study_path = tmp_path / "study.json"
    study_path.write_text(json.dumps(_study_payload(), indent=2), encoding="utf-8")
    manifest_path = tmp_path / "dashboard_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "config_path": str(config_path),
                "study_path": str(study_path),
                "particle_by_n": [],
                "limit_by_n": {"8": "limit_n8.json"},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Expected mapping"):
        load_dashboard_bundle(manifest_path)


def _write_dashboard_fixture(
    tmp_path: Path,
    *,
    particle_n_values: list[int],
    limit_n_values: list[int],
) -> Path:
    """Write synthetic serialized payloads and return dashboard manifest path."""
    config_path = tmp_path / "config.json"
    config_path.write_text(get_default_config().model_dump_json(indent=2), encoding="utf-8")
    study_path = tmp_path / "study.json"
    study_path.write_text(json.dumps(_study_payload(), indent=2), encoding="utf-8")

    particle_by_n: dict[str, str] = {}
    for n_value in particle_n_values:
        file_name = f"particle_n{n_value}.json"
        payload_path = tmp_path / file_name
        payload_path.write_text(
            json.dumps(_particle_payload(num_particles=n_value), indent=2),
            encoding="utf-8",
        )
        particle_by_n[str(n_value)] = file_name

    limit_by_n: dict[str, str] = {}
    for n_value in limit_n_values:
        file_name = f"limit_n{n_value}.json"
        payload_path = tmp_path / file_name
        payload_path.write_text(
            json.dumps(_limit_payload(num_samples=12), indent=2),
            encoding="utf-8",
        )
        limit_by_n[str(n_value)] = file_name

    manifest_path = tmp_path / "dashboard_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "config_path": str(config_path),
                "study_path": str(study_path),
                "particle_by_n": particle_by_n,
                "limit_by_n": limit_by_n,
                "theorem_reference": "Theorem Test Ref",
                "corollary_reference": "Corollary Test Ref",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return manifest_path


def _particle_payload(*, num_particles: int) -> dict[str, object]:
    """Create serialized particle payload with shape (T, N, K)."""
    time_grid = np.linspace(0.0, 1.0, num=5, dtype=float)
    modal_paths = np.zeros((5, num_particles, 2), dtype=float)
    for t_idx in range(5):
        modal_paths[t_idx, :, 0] = np.linspace(0.0, 1.0, num_particles) + 0.05 * t_idx
        modal_paths[t_idx, :, 1] = np.linspace(-0.2, 0.2, num_particles) - 0.03 * t_idx
    return {
        "time_grid": time_grid.tolist(),
        "modal_paths": modal_paths.tolist(),
        "metadata": {
            "num_particles": num_particles,
            "num_modes": 2,
            "num_steps": 4,
            "dt": 0.25,
            "seed": 7,
            "drift_scale": 1.0 / float(num_particles),
            "diffusion_scale": 1.0 / float(num_particles),
        },
    }


def _limit_payload(*, num_samples: int) -> dict[str, object]:
    """Create serialized averaged-limit payload with shape (S, T, K)."""
    time_grid = np.linspace(0.0, 1.0, num=5, dtype=float)
    modal_paths = np.zeros((num_samples, 5, 2), dtype=float)
    for sample_idx in range(num_samples):
        modal_paths[sample_idx, :, 0] = 0.1 * sample_idx + 0.03 * np.arange(5)
        modal_paths[sample_idx, :, 1] = -0.05 * sample_idx + 0.02 * np.arange(5)
    return {
        "time_grid": time_grid.tolist(),
        "modal_paths": modal_paths.tolist(),
        "source_num_labels": 32,
    }


def _study_payload() -> dict[str, object]:
    """Create convergence-study payload compatible with static-figure prep APIs."""
    return {
        "n_values": [8, 16],
        "outer_trials": 3,
        "epsilons": [0.1, 0.2],
        "by_n": [
            {
                "n_particles": 8,
                "pathspace_samples": [0.28, 0.24, 0.2],
                "fixed_time_samples": {"0.5": [0.21, 0.19, 0.17]},
                "pathspace_probability_curve": [
                    {"epsilon": 0.1, "estimate": 1.0},
                    {"epsilon": 0.2, "estimate": 2.0 / 3.0},
                ],
                "fixed_time_probability_curves": [
                    {
                        "time": 0.5,
                        "estimates": [
                            {"epsilon": 0.1, "estimate": 1.0},
                            {"epsilon": 0.2, "estimate": 1.0 / 3.0},
                        ],
                    }
                ],
            },
            {
                "n_particles": 16,
                "pathspace_samples": [0.16, 0.14, 0.12],
                "fixed_time_samples": {"0.5": [0.13, 0.12, 0.1]},
                "pathspace_probability_curve": [
                    {"epsilon": 0.1, "estimate": 1.0},
                    {"epsilon": 0.2, "estimate": 0.0},
                ],
                "fixed_time_probability_curves": [
                    {
                        "time": 0.5,
                        "estimates": [
                            {"epsilon": 0.1, "estimate": 1.0},
                            {"epsilon": 0.2, "estimate": 0.0},
                        ],
                    }
                ],
            },
        ],
    }
