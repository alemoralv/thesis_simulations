"""Unit tests for publication-quality static figure generation."""

from __future__ import annotations

import matplotlib
import numpy as np
import pytest

from src.visuals.figures_static import (
    FigureExportOptions,
    export_figure,
    plot_dgm_kernel_and_adjacency,
    plot_discrepancy_vs_n_curve,
    plot_fixed_time_state_cloud_comparison,
    plot_modal_trajectories_and_fields,
    plot_path_cloud_embedding_comparison,
    plot_probability_vs_n_curve,
    prepare_dgm_kernel_figure_data,
    prepare_discrepancy_vs_n_data,
    prepare_fixed_time_state_cloud_comparison_data,
    prepare_modal_field_figure_data,
    prepare_path_cloud_embedding_comparison_data,
    prepare_probability_vs_n_data,
)

matplotlib.use("Agg")


def test_static_figure_generation_runs_on_small_synthetic_data(tmp_path: pytest.TempPathFactory) -> None:
    """All required figure categories render and export on synthetic inputs."""
    kernel_data = prepare_dgm_kernel_figure_data(
        w_kernel=lambda alpha, beta: np.cos(2.0 * np.pi * (alpha - beta)),
        what_kernel=lambda alpha, beta: 0.5 + 0.2 * np.sin(2.0 * np.pi * (alpha + beta)),
        selected_n=[4, 8],
        kernel_grid_size=24,
    )
    fig_kernel = plot_dgm_kernel_and_adjacency(kernel_data)

    modal_source = _synthetic_particle_payload()
    modal_data = prepare_modal_field_figure_data(
        modal_source,
        particle_indices=[0, 1],
        mode_indices=[0, 1],
    )
    fig_modal = plot_modal_trajectories_and_fields(modal_data)

    fixed_cloud_a = {"feature_names": ["x0", "x1"], "values": [[0.1, -0.2], [0.3, 0.1], [0.5, -0.1]]}
    fixed_cloud_b = {"feature_names": ["x0", "x1"], "values": [[-0.2, 0.2], [0.0, 0.4], [0.2, 0.1]]}
    fixed_cloud_data = prepare_fixed_time_state_cloud_comparison_data(
        fixed_cloud_a,
        fixed_cloud_b,
        label_a="particle",
        label_b="limit",
    )
    fig_fixed_cloud = plot_fixed_time_state_cloud_comparison(fixed_cloud_data)

    embedding_a = {"projected_values": [[0.1, 0.0], [0.2, 0.15], [0.3, -0.1]]}
    embedding_b = {"projected_values": [[-0.2, 0.1], [-0.1, 0.3], [0.0, 0.25]]}
    path_cloud_data = prepare_path_cloud_embedding_comparison_data(
        embedding_a,
        embedding_b,
        label_a="particle",
        label_b="limit",
    )
    fig_path_cloud = plot_path_cloud_embedding_comparison(path_cloud_data)

    study_payload = _synthetic_convergence_study_payload()
    discrepancy_data = prepare_discrepancy_vs_n_data(study_payload, metric="pathspace")
    fig_discrepancy = plot_discrepancy_vs_n_curve(discrepancy_data)

    probability_data = prepare_probability_vs_n_data(study_payload, epsilon=0.2, source="pathspace")
    fig_probability = plot_probability_vs_n_curve(probability_data)

    created = export_figure(
        fig_kernel,
        FigureExportOptions(output_dir=tmp_path, file_stem="kernel_heatmaps", formats=("png", "pdf")),
    )
    assert len(created) == 2
    assert created[0].exists()
    assert created[1].exists()

    for fig in [
        fig_modal,
        fig_fixed_cloud,
        fig_path_cloud,
        fig_discrepancy,
        fig_probability,
    ]:
        assert hasattr(fig, "savefig")


def test_probability_curve_raises_for_missing_epsilon() -> None:
    """Missing epsilon entries in serialized curves fail with clear error."""
    with pytest.raises(ValueError, match="epsilon=0.3"):
        prepare_probability_vs_n_data(_synthetic_convergence_study_payload(), epsilon=0.3)


def test_modal_field_preparation_raises_without_field_data_or_reconstructor() -> None:
    """Field plot preparation fails fast when reconstruction inputs are absent."""
    payload = _synthetic_particle_payload(include_field_paths=False)
    with pytest.raises(ValueError, match="field_reconstructor"):
        prepare_modal_field_figure_data(payload, particle_indices=[0], mode_indices=[0])


def _synthetic_particle_payload(*, include_field_paths: bool = True) -> dict[str, object]:
    """Create tiny serialized-like particle output for visualization tests."""
    time_grid = np.array([0.0, 0.5, 1.0], dtype=float)
    modal_paths = np.array(
        [
            [[0.0, 0.1], [0.2, 0.3], [0.4, 0.5]],
            [[0.1, 0.2], [0.3, 0.35], [0.45, 0.55]],
            [[0.2, 0.3], [0.35, 0.45], [0.5, 0.6]],
        ],
        dtype=float,
    )
    payload: dict[str, object] = {
        "time_grid": time_grid.tolist(),
        "modal_paths": modal_paths.tolist(),
    }
    if include_field_paths:
        field_paths = np.array(
            [
                [[0.0, 0.1, 0.0], [0.0, 0.2, 0.0], [0.0, 0.3, 0.0]],
                [[0.1, 0.2, 0.1], [0.2, 0.3, 0.2], [0.3, 0.4, 0.3]],
                [[0.2, 0.3, 0.2], [0.3, 0.4, 0.3], [0.4, 0.5, 0.4]],
            ],
            dtype=float,
        )
        payload["field_paths"] = field_paths.tolist()
        payload["field_time_indices"] = [0, 1, 2]
    return payload


def _synthetic_convergence_study_payload() -> dict[str, object]:
    """Create serialized-like convergence-study output for curve tests."""
    return {
        "n_values": [4, 8],
        "outer_trials": 3,
        "epsilons": [0.1, 0.2],
        "by_n": [
            {
                "n_particles": 4,
                "pathspace_samples": [0.30, 0.24, 0.20],
                "fixed_time_samples": {"0.5": [0.28, 0.21, 0.16]},
                "pathspace_probability_curve": [
                    {"epsilon": 0.1, "estimate": 1.0},
                    {"epsilon": 0.2, "estimate": 2.0 / 3.0},
                ],
                "fixed_time_probability_curves": [
                    {
                        "time": 0.5,
                        "estimates": [
                            {"epsilon": 0.1, "estimate": 1.0},
                            {"epsilon": 0.2, "estimate": 2.0 / 3.0},
                        ],
                    }
                ],
            },
            {
                "n_particles": 8,
                "pathspace_samples": [0.17, 0.14, 0.12],
                "fixed_time_samples": {"0.5": [0.16, 0.13, 0.1]},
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
