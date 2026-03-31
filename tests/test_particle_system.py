"""Unit tests for finite-N particle-system simulation in modal coordinates."""

from __future__ import annotations

import numpy as np

from src.config.schemas import InteractionConfig
from src.dynamics.interactions import g_modal, h_modal
from src.dynamics.particle_system import simulate_particle_system_single_n
from src.solvers.exponential_euler import ExponentialEulerStepper
from src.solvers.time_grid import build_time_grid
from src.utils.randomness import make_rng


def test_particle_system_shape_consistency_with_field_subsampling() -> None:
    """Simulator returns consistent modal and reconstructed-field tensor shapes."""
    num_particles = 3
    num_modes = 2
    dt = 0.1
    time_grid = build_time_grid(T=0.4, dt=dt)
    num_steps = time_grid.shape[0] - 1

    initial = np.array(
        [
            [0.1, -0.2],
            [0.0, 0.3],
            [-0.4, 0.2],
        ],
        dtype=float,
    )
    adjacency = np.ones((num_particles, num_particles), dtype=float)
    adjacency_hat = np.zeros((num_particles, num_particles), dtype=float)
    increments = np.zeros((num_steps, num_particles, num_modes), dtype=float)

    params = InteractionConfig(diffusion_floor=0.0, diffusion_amplitude=0.0)
    stepper = ExponentialEulerStepper(linear_eigs=np.array([-0.5, -0.2], dtype=float), dt=dt)
    x_grid = np.linspace(0.0, 1.0, 5, dtype=float)

    def reconstruct_field(modal_coeffs: np.ndarray, grid: np.ndarray) -> np.ndarray:
        """Simple deterministic two-mode field reconstruction."""
        return modal_coeffs[0] + modal_coeffs[1] * grid

    result = simulate_particle_system_single_n(
        initial_modal_states=initial,
        time_grid=time_grid,
        stepper=stepper,
        adjacency=adjacency,
        adjacency_hat=adjacency_hat,
        drift_interaction_map=lambda x, y: g_modal(x, y, params),
        diffusion_interaction_map=lambda x, y: h_modal(x, y, params),
        brownian_increments=increments,
        field_grid=x_grid,
        field_reconstructor=reconstruct_field,
        field_subsample_stride=2,
        seed=77,
    )

    assert result.modal_paths.shape == (num_steps + 1, num_particles, num_modes)
    assert result.field_paths is not None
    assert result.field_time_indices is not None
    assert result.field_time_indices.tolist() == [0, 2, 4]
    assert result.field_paths.shape == (3, num_particles, x_grid.shape[0])
    assert result.metadata.seed == 77
    assert result.metadata.num_particles == num_particles


def test_particle_system_deterministic_when_diffusion_is_zero() -> None:
    """With zero diffusion interaction, paths do not depend on Brownian increments."""
    num_particles = 4
    num_modes = 3
    dt = 0.05
    time_grid = build_time_grid(T=0.2, dt=dt)
    num_steps = time_grid.shape[0] - 1

    initial = np.linspace(-0.3, 0.4, num_particles * num_modes, dtype=float).reshape(
        num_particles, num_modes
    )
    adjacency = np.ones((num_particles, num_particles), dtype=float)
    adjacency_hat = np.ones((num_particles, num_particles), dtype=float)
    stepper = ExponentialEulerStepper(
        linear_eigs=np.array([-0.6, -0.2, -0.1], dtype=float),
        dt=dt,
    )
    params = InteractionConfig(diffusion_floor=0.0, diffusion_amplitude=0.0)

    rng_a = make_rng(101)
    rng_b = make_rng(202)
    increments_a = np.sqrt(dt) * rng_a.standard_normal(size=(num_steps, num_particles, num_modes))
    increments_b = np.sqrt(dt) * rng_b.standard_normal(size=(num_steps, num_particles, num_modes))

    result_a = simulate_particle_system_single_n(
        initial_modal_states=initial,
        time_grid=time_grid,
        stepper=stepper,
        adjacency=adjacency,
        adjacency_hat=adjacency_hat,
        drift_interaction_map=lambda x, y: g_modal(x, y, params),
        diffusion_interaction_map=lambda x, y: h_modal(x, y, params),
        brownian_increments=increments_a,
    )
    result_b = simulate_particle_system_single_n(
        initial_modal_states=initial,
        time_grid=time_grid,
        stepper=stepper,
        adjacency=adjacency,
        adjacency_hat=adjacency_hat,
        drift_interaction_map=lambda x, y: g_modal(x, y, params),
        diffusion_interaction_map=lambda x, y: h_modal(x, y, params),
        brownian_increments=increments_b,
    )

    assert np.allclose(result_a.modal_paths, result_b.modal_paths, atol=1e-12, rtol=0.0)


def test_particle_system_uncoupled_reduces_to_linear_semigroup() -> None:
    """When A^N and Ahat^N are zero, simulation is pure linear semigroup flow."""
    num_particles = 3
    linear_eigs = np.array([-0.4, -1.2], dtype=float)
    dt = 0.1
    time_grid = build_time_grid(T=0.4, dt=dt)
    num_steps = time_grid.shape[0] - 1

    initial = np.array(
        [
            [0.3, -0.1],
            [-0.2, 0.4],
            [0.5, 0.7],
        ],
        dtype=float,
    )
    zeros_graph = np.zeros((num_particles, num_particles), dtype=float)
    zeros_noise = np.zeros((num_steps, num_particles, linear_eigs.shape[0]), dtype=float)
    params = InteractionConfig()

    result = simulate_particle_system_single_n(
        initial_modal_states=initial,
        time_grid=time_grid,
        stepper=ExponentialEulerStepper(linear_eigs=linear_eigs, dt=dt),
        adjacency=zeros_graph,
        adjacency_hat=zeros_graph,
        drift_interaction_map=lambda x, y: g_modal(x, y, params),
        diffusion_interaction_map=lambda x, y: h_modal(x, y, params),
        brownian_increments=zeros_noise,
    )

    expected = np.empty_like(result.modal_paths)
    expected[0] = initial
    for idx in range(1, num_steps + 1):
        expected[idx] = initial * np.exp(linear_eigs * time_grid[idx])
    assert np.allclose(result.modal_paths, expected, atol=1e-12, rtol=0.0)


def test_particle_system_symmetry_identical_data_sanity() -> None:
    """Identical particles with symmetric data remain identical over time."""
    num_particles = 5
    num_modes = 2
    dt = 0.1
    time_grid = build_time_grid(T=0.3, dt=dt)
    num_steps = time_grid.shape[0] - 1

    initial_single = np.array([0.25, -0.35], dtype=float)
    initial = np.tile(initial_single, (num_particles, 1))
    adjacency = np.ones((num_particles, num_particles), dtype=float)
    adjacency_hat = np.ones((num_particles, num_particles), dtype=float)
    params = InteractionConfig()
    rng = make_rng(404)

    shared_noise = np.sqrt(dt) * rng.standard_normal(size=(num_steps, 1, num_modes))
    increments = np.repeat(shared_noise, repeats=num_particles, axis=1)

    result = simulate_particle_system_single_n(
        initial_modal_states=initial,
        time_grid=time_grid,
        stepper=ExponentialEulerStepper(linear_eigs=np.array([-0.2, -0.5], dtype=float), dt=dt),
        adjacency=adjacency,
        adjacency_hat=adjacency_hat,
        drift_interaction_map=lambda x, y: g_modal(x, y, params),
        diffusion_interaction_map=lambda x, y: h_modal(x, y, params),
        brownian_increments=increments,
    )

    anchor = result.modal_paths[:, 0, :]
    for particle_idx in range(1, num_particles):
        assert np.allclose(result.modal_paths[:, particle_idx, :], anchor, atol=1e-12, rtol=0.0)
