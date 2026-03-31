"""Finite particle-system simulator in modal coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from src.solvers.exponential_euler import ExponentialEulerStepper
from src.solvers.time_grid import infer_dt

PairwiseInteractionMap = Callable[[np.ndarray, np.ndarray], np.ndarray]
FieldReconstructor = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class ParticleSystemMetadata:
    """Reproducibility metadata for one finite-N simulation run.

    Args:
        num_particles: Number of particles in the run.
        num_modes: Number of retained modal coordinates.
        num_steps: Number of time increments.
        dt: Uniform time step inferred from the time grid.
        seed: Optional seed used for Brownian increments generation upstream.
        drift_scale: Interaction-sum scaling (fixed to ``1/N`` here).
        diffusion_scale: Interaction-sum scaling (fixed to ``1/N`` here).
    """

    num_particles: int
    num_modes: int
    num_steps: int
    dt: float
    seed: int | None
    drift_scale: float
    diffusion_scale: float


@dataclass(frozen=True)
class ParticleSystemSimulationResult:
    """Structured result for a single finite-N particle-system simulation.

    Args:
        time_grid: Uniform time grid with shape ``(num_steps + 1,)``.
        modal_paths: Modal trajectories with shape ``(num_steps + 1, N, K)``.
        field_paths: Optional reconstructed field trajectories with shape
            ``(num_saved_times, N, X)``.
        field_time_indices: Optional integer indices into ``time_grid`` used for
            ``field_paths`` snapshots.
        metadata: Reproducibility and scaling metadata.
    """

    time_grid: np.ndarray
    modal_paths: np.ndarray
    field_paths: np.ndarray | None
    field_time_indices: np.ndarray | None
    metadata: ParticleSystemMetadata


def simulate_particle_system_single_n(
    *,
    initial_modal_states: np.ndarray,
    time_grid: np.ndarray,
    stepper: ExponentialEulerStepper,
    adjacency: np.ndarray,
    adjacency_hat: np.ndarray,
    drift_interaction_map: PairwiseInteractionMap,
    diffusion_interaction_map: PairwiseInteractionMap,
    brownian_increments: np.ndarray,
    field_grid: np.ndarray | None = None,
    field_reconstructor: FieldReconstructor | None = None,
    field_subsample_stride: int = 1,
    seed: int | None = None,
) -> ParticleSystemSimulationResult:
    """Simulate the finite particle system for one particle count ``N``.

    Dynamics follow the modal exponential-Euler update with graph-weighted
    empirical interaction sums:

    - Drift interaction: ``(1 / N) * sum_j A_ij * b(x_i, x_j)``.
    - Diffusion interaction: ``(1 / N) * sum_j Ahat_ij * sigma(x_i, x_j)``.

    Args:
        initial_modal_states: Initial modal states with shape ``(N, K)``.
        time_grid: Uniform simulation grid with shape ``(num_steps + 1,)``.
        stepper: Preconfigured exponential-Euler stepper.
        adjacency: Drift interaction matrix ``A^N`` with shape ``(N, N)``.
        adjacency_hat: Diffusion interaction matrix ``Ahat^N`` with shape ``(N, N)``.
        drift_interaction_map: Pairwise modal drift map ``b(x, y) -> (K,)``.
        diffusion_interaction_map: Pairwise modal diffusion map
            ``sigma(x, y) -> (K,)``.
        brownian_increments: Brownian increments with shape ``(num_steps, N, K)``.
        field_grid: Optional spatial grid used for field reconstruction.
        field_reconstructor: Optional callable reconstructing one modal state on
            ``field_grid``. Required when ``field_grid`` is provided.
        field_subsample_stride: Positive stride for field snapshots along
            ``time_grid`` indices.
        seed: Optional random seed to carry into metadata.

    Returns:
        ParticleSystemSimulationResult: Modal paths and optional field snapshots.

    Raises:
        ValueError: If shape contracts or reconstruction arguments are invalid.
    """
    states0 = np.asarray(initial_modal_states, dtype=float)
    if states0.ndim != 2:
        raise ValueError("initial_modal_states must have shape (N, K).")
    num_particles, num_modes = states0.shape
    if num_particles <= 0 or num_modes <= 0:
        raise ValueError("initial_modal_states must be non-empty in both dimensions.")

    dt = infer_dt(time_grid)
    if abs(stepper.dt - dt) > max(1e-12, 1e-10 * dt):
        raise ValueError("stepper.dt must match the inferred dt from time_grid.")

    adjacency_arr = np.asarray(adjacency, dtype=float)
    adjacency_hat_arr = np.asarray(adjacency_hat, dtype=float)
    expected_graph_shape = (num_particles, num_particles)
    if adjacency_arr.shape != expected_graph_shape:
        raise ValueError(
            f"adjacency must have shape {expected_graph_shape}, got {adjacency_arr.shape}."
        )
    if adjacency_hat_arr.shape != expected_graph_shape:
        raise ValueError(
            f"adjacency_hat must have shape {expected_graph_shape}, got {adjacency_hat_arr.shape}."
        )

    increments = np.asarray(brownian_increments, dtype=float)
    num_steps = time_grid.shape[0] - 1
    expected_increment_shape = (num_steps, num_particles, num_modes)
    if increments.shape != expected_increment_shape:
        raise ValueError(
            f"brownian_increments must have shape {expected_increment_shape}, got {increments.shape}."
        )

    if field_grid is None:
        if field_reconstructor is not None:
            raise ValueError("field_reconstructor requires field_grid to be provided.")
    else:
        if field_reconstructor is None:
            raise ValueError("field_reconstructor must be provided when field_grid is set.")
        if field_subsample_stride <= 0:
            raise ValueError("field_subsample_stride must be positive.")

    modal_paths = np.empty((num_steps + 1, num_particles, num_modes), dtype=float)
    modal_paths[0] = states0

    interaction_scale = 1.0 / float(num_particles)
    linear_factor = stepper.factors.linear_factor
    drift_factor = stepper.factors.drift_factor

    for step_idx in range(num_steps):
        current_state = modal_paths[step_idx]
        drift_terms = _compute_weighted_empirical_sum(
            states=current_state,
            adjacency_matrix=adjacency_arr,
            interaction_map=drift_interaction_map,
            scale=interaction_scale,
        )
        diffusion_terms = _compute_weighted_empirical_sum(
            states=current_state,
            adjacency_matrix=adjacency_hat_arr,
            interaction_map=diffusion_interaction_map,
            scale=interaction_scale,
        )
        modal_paths[step_idx + 1] = (
            linear_factor * current_state
            + drift_factor * drift_terms
            + linear_factor * diffusion_terms * increments[step_idx]
        )

    field_paths: np.ndarray | None = None
    field_time_indices: np.ndarray | None = None
    if field_grid is not None and field_reconstructor is not None:
        grid = np.asarray(field_grid, dtype=float)
        if grid.ndim != 1 or grid.shape[0] == 0:
            raise ValueError("field_grid must be a non-empty one-dimensional array.")
        field_time_indices = np.arange(0, num_steps + 1, field_subsample_stride, dtype=int)
        if field_time_indices[-1] != num_steps:
            field_time_indices = np.append(field_time_indices, num_steps)
        field_paths = _reconstruct_fields(
            modal_paths=modal_paths,
            field_time_indices=field_time_indices,
            field_grid=grid,
            field_reconstructor=field_reconstructor,
        )

    metadata = ParticleSystemMetadata(
        num_particles=num_particles,
        num_modes=num_modes,
        num_steps=num_steps,
        dt=dt,
        seed=seed,
        drift_scale=interaction_scale,
        diffusion_scale=interaction_scale,
    )
    return ParticleSystemSimulationResult(
        time_grid=np.asarray(time_grid, dtype=float),
        modal_paths=modal_paths,
        field_paths=field_paths,
        field_time_indices=field_time_indices,
        metadata=metadata,
    )


def _compute_weighted_empirical_sum(
    *,
    states: np.ndarray,
    adjacency_matrix: np.ndarray,
    interaction_map: PairwiseInteractionMap,
    scale: float,
) -> np.ndarray:
    """Compute graph-weighted empirical interaction sums for all particles."""
    num_particles, num_modes = states.shape
    interaction_sum = np.zeros((num_particles, num_modes), dtype=float)
    for idx_i in range(num_particles):
        x_i = states[idx_i]
        for idx_j in range(num_particles):
            value = np.asarray(interaction_map(x_i, states[idx_j]), dtype=float)
            if value.shape != (num_modes,):
                raise ValueError(
                    "interaction_map must return shape (K,), "
                    f"got {value.shape} for K={num_modes}."
                )
            interaction_sum[idx_i] += adjacency_matrix[idx_i, idx_j] * value
    return scale * interaction_sum


def _reconstruct_fields(
    *,
    modal_paths: np.ndarray,
    field_time_indices: np.ndarray,
    field_grid: np.ndarray,
    field_reconstructor: FieldReconstructor,
) -> np.ndarray:
    """Reconstruct field snapshots from modal trajectories at selected times."""
    num_saved = field_time_indices.shape[0]
    num_particles = modal_paths.shape[1]
    first_field = np.asarray(field_reconstructor(modal_paths[0, 0], field_grid), dtype=float)
    if first_field.ndim != 1 or first_field.shape[0] == 0:
        raise ValueError("field_reconstructor must return a non-empty one-dimensional array.")
    num_grid_points = first_field.shape[0]

    snapshots = np.empty((num_saved, num_particles, num_grid_points), dtype=float)
    for save_idx, time_idx in enumerate(field_time_indices):
        for particle_idx in range(num_particles):
            field_value = np.asarray(
                field_reconstructor(modal_paths[time_idx, particle_idx], field_grid),
                dtype=float,
            )
            if field_value.shape != (num_grid_points,):
                raise ValueError(
                    "field_reconstructor must return consistent one-dimensional shape "
                    f"(expected {(num_grid_points,)}, got {field_value.shape})."
                )
            snapshots[save_idx, particle_idx] = field_value
    return snapshots


__all__ = [
    "FieldReconstructor",
    "PairwiseInteractionMap",
    "ParticleSystemMetadata",
    "ParticleSystemSimulationResult",
    "simulate_particle_system_single_n",
]
