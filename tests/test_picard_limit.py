"""Unit tests for independent-process Picard limit solver."""

from __future__ import annotations

import numpy as np
import pytest

from src.solvers.picard_limit import (
    EmpiricalPathLawSummary,
    run_picard_limit,
    simulate_picard_iteration,
)
from src.solvers.exponential_euler import ExponentialEulerStepper
from src.solvers.time_grid import build_time_grid


def test_picard_zero_interaction_reduces_to_linear_semigroup() -> None:
    """With zero kernels, trajectories follow only the linear semigroup."""
    num_replicas = 2
    num_labels = 3
    num_modes = 2
    time_grid = build_time_grid(T=0.3, dt=0.1)
    num_steps = time_grid.shape[0] - 1

    initial = np.array(
        [
            [[0.2, -0.1], [0.4, 0.3], [-0.6, 0.5]],
            [[-0.3, 0.7], [0.1, -0.4], [0.9, 0.2]],
        ],
        dtype=float,
    )
    linear_eigs = np.array([-0.5, -0.25], dtype=float)
    zero_kernel = np.zeros((num_labels, num_labels), dtype=float)
    rng = np.random.default_rng(123)
    increments = np.sqrt(0.1) * rng.standard_normal(
        size=(num_steps, num_replicas, num_labels, num_modes)
    )

    result = run_picard_limit(
        initial_modal_states=initial,
        time_grid=time_grid,
        linear_eigs=linear_eigs,
        drift_kernel_matrix=zero_kernel,
        diffusion_kernel_matrix=zero_kernel,
        drift_interaction_map=lambda x, y: x + y,
        diffusion_interaction_map=lambda x, y: x - y,
        brownian_increments=increments,
        max_iterations=2,
        tolerance=1e-14,
    )

    expected = np.empty_like(result.label_ensemble.modal_paths)
    expected[:, :, 0, :] = initial
    for time_idx in range(1, time_grid.shape[0]):
        expected[:, :, time_idx, :] = initial * np.exp(linear_eigs * time_grid[time_idx])
    assert np.allclose(result.label_ensemble.modal_paths, expected, atol=1e-12, rtol=0.0)


def test_one_picard_step_matches_single_iteration_simulation() -> None:
    """One outer Picard iteration equals one frozen-summary simulation step."""
    num_replicas = 1
    num_labels = 2
    num_modes = 1
    time_grid = build_time_grid(T=0.2, dt=0.1)
    num_steps = time_grid.shape[0] - 1

    initial = np.array([[[1.0], [2.0]]], dtype=float)
    drift_kernel = np.array([[1.0, 0.5], [0.25, 0.75]], dtype=float)
    diffusion_kernel = np.zeros((num_labels, num_labels), dtype=float)
    increments = np.zeros((num_steps, num_replicas, num_labels, num_modes), dtype=float)

    initial_guess_paths = np.repeat(initial[:, :, None, :], repeats=time_grid.shape[0], axis=2)
    summary = EmpiricalPathLawSummary(initial_guess_paths)

    expected_paths = simulate_picard_iteration(
        initial_modal_states=initial,
        time_grid=time_grid,
        stepper=ExponentialEulerStepper(linear_eigs=np.array([0.0], dtype=float), dt=0.1),
        drift_kernel_matrix=drift_kernel,
        diffusion_kernel_matrix=diffusion_kernel,
        quadrature_weights=np.array([0.5, 0.5], dtype=float),
        brownian_increments=increments,
        summary=summary,
        drift_interaction_map=lambda x, y: y - x,
        diffusion_interaction_map=lambda x, y: np.zeros_like(x),
    )

    result = run_picard_limit(
        initial_modal_states=initial,
        time_grid=time_grid,
        linear_eigs=np.array([0.0], dtype=float),
        drift_kernel_matrix=drift_kernel,
        diffusion_kernel_matrix=diffusion_kernel,
        drift_interaction_map=lambda x, y: y - x,
        diffusion_interaction_map=lambda x, y: np.zeros_like(x),
        brownian_increments=increments,
        max_iterations=1,
        tolerance=1e-14,
    )

    assert np.allclose(result.label_ensemble.modal_paths, expected_paths, atol=1e-12, rtol=0.0)
    assert result.convergence_history.shape == (1,)


def test_picard_converges_in_trivial_linear_uncoupled_case() -> None:
    """When the Picard map is summary-independent, convergence occurs in two iterations."""
    num_replicas = 2
    num_labels = 2
    num_modes = 1
    time_grid = build_time_grid(T=0.3, dt=0.1)
    num_steps = time_grid.shape[0] - 1

    initial = np.array([[[1.0], [2.0]], [[-1.0], [0.5]]], dtype=float)
    zero_kernel = np.zeros((num_labels, num_labels), dtype=float)
    increments = np.zeros((num_steps, num_replicas, num_labels, num_modes), dtype=float)
    zero_guess = np.zeros((num_replicas, num_labels, time_grid.shape[0], num_modes), dtype=float)

    result = run_picard_limit(
        initial_modal_states=initial,
        time_grid=time_grid,
        linear_eigs=np.array([-0.4], dtype=float),
        drift_kernel_matrix=zero_kernel,
        diffusion_kernel_matrix=zero_kernel,
        drift_interaction_map=lambda x, y: x + y,
        diffusion_interaction_map=lambda x, y: np.zeros_like(x),
        brownian_increments=increments,
        initial_law_paths=zero_guess,
        max_iterations=5,
        tolerance=1e-12,
    )

    assert result.diagnostics.converged is True
    assert result.diagnostics.iterations_completed == 2
    assert result.convergence_history.shape == (2,)
    assert result.convergence_history[0] > 0.0
    assert np.isclose(result.convergence_history[1], 0.0, atol=1e-14)


def test_picard_raises_on_invalid_brownian_increment_shape() -> None:
    """Invalid Brownian shape fails fast with a clear message."""
    time_grid = build_time_grid(T=0.2, dt=0.1)
    with pytest.raises(ValueError, match="brownian_increments must have shape"):
        run_picard_limit(
            initial_modal_states=np.array([[[1.0], [0.0]]], dtype=float),
            time_grid=time_grid,
            linear_eigs=np.array([0.0], dtype=float),
            drift_kernel_matrix=np.zeros((2, 2), dtype=float),
            diffusion_kernel_matrix=np.zeros((2, 2), dtype=float),
            drift_interaction_map=lambda x, y: y,
            diffusion_interaction_map=lambda x, y: y,
            brownian_increments=np.zeros((1, 2, 2, 1), dtype=float),
        )
