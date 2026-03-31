"""Unit tests for semigroup-aware exponential Euler stepping."""

from __future__ import annotations

import numpy as np
import pytest

from src.solvers.exponential_euler import ExponentialEulerStepper, simulate_modal_system
from src.solvers.time_grid import build_time_grid
from src.utils.randomness import make_rng


def test_scalar_linear_plus_constant_drift_expected_case() -> None:
    """Constant drift under diagonal linear flow matches closed-form values on-grid."""
    lambda_value = -0.7
    drift_constant = 1.25
    initial = np.array([0.6], dtype=float)

    def drift_callback(state: np.ndarray, time: float) -> np.ndarray:
        _ = state, time
        return np.array([drift_constant], dtype=float)

    def diffusion_callback(state: np.ndarray, time: float) -> np.ndarray:
        _ = state, time
        return np.zeros(1, dtype=float)

    time_grid = build_time_grid(T=1.0, dt=0.05)
    brownian_increments = np.zeros((time_grid.shape[0] - 1, 1), dtype=float)

    trajectory = simulate_modal_system(
        initial_state=initial,
        time_grid=time_grid,
        linear_eigs=np.array([lambda_value], dtype=float),
        drift_callback=drift_callback,
        diffusion_callback=diffusion_callback,
        brownian_increments=brownian_increments,
    )

    exact = np.exp(lambda_value * time_grid) * initial[0]
    exact += ((np.exp(lambda_value * time_grid) - 1.0) / lambda_value) * drift_constant
    assert np.allclose(trajectory[:, 0], exact, atol=1e-12, rtol=0.0)


def test_vectorized_semigroup_action_edge_case() -> None:
    """Vectorized states with no nonlinear terms follow exact semigroup scaling."""
    linear_eigs = np.array([-0.3, -1.1, 0.0], dtype=float)
    initial = np.array(
        [
            [1.0, -2.0, 0.4],
            [-0.5, 0.25, -1.0],
        ],
        dtype=float,
    )
    time_grid = build_time_grid(T=0.4, dt=0.1)
    num_steps = time_grid.shape[0] - 1

    def zero_callback(state: np.ndarray, time: float) -> np.ndarray:
        _ = time
        return np.zeros_like(state)

    trajectory = simulate_modal_system(
        initial_state=initial,
        time_grid=time_grid,
        linear_eigs=linear_eigs,
        drift_callback=zero_callback,
        diffusion_callback=zero_callback,
        brownian_increments=np.zeros((num_steps, *initial.shape), dtype=float),
    )

    expected = np.empty_like(trajectory)
    expected[0] = initial
    for idx in range(1, num_steps + 1):
        expected[idx] = initial * np.exp(linear_eigs * time_grid[idx])
    assert np.allclose(trajectory, expected, atol=1e-12, rtol=0.0)


def test_stochastic_zero_linear_moments_expected_case() -> None:
    """With zero linear term, sample moments match scaled Brownian increments."""
    num_replicas = 30000
    dt = 0.01
    sigma = 1.8
    time_grid = build_time_grid(T=0.01, dt=dt)
    rng = make_rng(1234)
    increments = np.sqrt(dt) * rng.standard_normal(size=(1, num_replicas, 1))

    def drift_callback(state: np.ndarray, time: float) -> np.ndarray:
        _ = state, time
        return np.zeros((num_replicas, 1), dtype=float)

    def diffusion_callback(state: np.ndarray, time: float) -> np.ndarray:
        _ = state, time
        return np.full((num_replicas, 1), sigma, dtype=float)

    trajectory = simulate_modal_system(
        initial_state=np.zeros((num_replicas, 1), dtype=float),
        time_grid=time_grid,
        linear_eigs=np.array([0.0], dtype=float),
        drift_callback=drift_callback,
        diffusion_callback=diffusion_callback,
        brownian_increments=increments,
    )
    terminal = trajectory[-1, :, 0]

    expected_mean = 0.0
    expected_var = sigma**2 * dt
    assert abs(float(np.mean(terminal)) - expected_mean) < 0.01
    assert abs(float(np.var(terminal)) - expected_var) < 0.01


def test_step_rejects_brownian_shape_mismatch_failure_case() -> None:
    """Brownian increments must match the state shape on each step."""
    stepper = ExponentialEulerStepper(linear_eigs=np.array([-0.5, -1.0]), dt=0.1)

    def zero_callback(state: np.ndarray, time: float) -> np.ndarray:
        _ = time
        return np.zeros_like(state)

    with pytest.raises(ValueError, match="modal axis size|same shape as state"):
        _ = stepper.step(
            state=np.zeros((3, 2), dtype=float),
            time=0.0,
            drift_callback=zero_callback,
            diffusion_callback=zero_callback,
            brownian_increment=np.zeros((3, 1), dtype=float),
        )
