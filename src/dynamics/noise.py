"""Finite-dimensional Brownian drivers for modal dynamics.

In the truncated Galerkin approximation, the Hilbert-space Q-Wiener process is
represented by a finite-dimensional Gaussian increment in modal coordinates.
If `Q_K` denotes the covariance on the retained `K` modes, each step uses:

    Delta W_n ~ Normal(0, dt * Q_K).

This module only provides noise realizations (driver layer). It does not apply
state updates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from src.utils.randomness import assert_shape

CovarianceKind = Literal["identity", "diagonal", "low_rank"]


@dataclass(frozen=True)
class ModalCovariance:
    """Finite-dimensional covariance specification in modal coordinates.

    Args:
        kind: Covariance structure identifier.
        n_modes: Number of retained spectral modes.
        diagonal: Diagonal entries for `kind="diagonal"`.
        low_rank_factor: Factor matrix `F` for `kind="low_rank"` so that
            covariance is `Q_K = F F^T`.
    """

    kind: CovarianceKind
    n_modes: int
    diagonal: np.ndarray | None = None
    low_rank_factor: np.ndarray | None = None

    def __post_init__(self) -> None:
        """Validate and normalize covariance inputs."""
        if self.n_modes <= 0:
            raise ValueError("n_modes must be positive.")

        if self.kind == "identity":
            if self.diagonal is not None or self.low_rank_factor is not None:
                raise ValueError("identity covariance does not accept diagonal or low_rank_factor.")
            return

        if self.kind == "diagonal":
            if self.diagonal is None:
                raise ValueError("diagonal covariance requires a diagonal vector.")
            diagonal = np.asarray(self.diagonal, dtype=float)
            if diagonal.ndim != 1 or diagonal.shape[0] != self.n_modes:
                raise ValueError("diagonal must have shape (n_modes,).")
            if np.any(diagonal < 0.0):
                raise ValueError("diagonal covariance entries must be non-negative.")
            object.__setattr__(self, "diagonal", diagonal)
            if self.low_rank_factor is not None:
                raise ValueError("diagonal covariance does not accept low_rank_factor.")
            return

        if self.kind == "low_rank":
            if self.low_rank_factor is None:
                raise ValueError("low_rank covariance requires a factor matrix.")
            factor = np.asarray(self.low_rank_factor, dtype=float)
            if factor.ndim != 2:
                raise ValueError("low_rank_factor must have shape (n_modes, rank).")
            if factor.shape[0] != self.n_modes:
                raise ValueError("low_rank_factor first dimension must equal n_modes.")
            if factor.shape[1] <= 0:
                raise ValueError("low_rank_factor rank must be positive.")
            object.__setattr__(self, "low_rank_factor", factor)
            if self.diagonal is not None:
                raise ValueError("low_rank covariance does not accept diagonal.")
            return

        raise ValueError(f"Unsupported covariance kind: {self.kind}")


def identity_modal_covariance(n_modes: int) -> ModalCovariance:
    """Build identity covariance in modal coordinates.

    Args:
        n_modes: Number of retained modes.

    Returns:
        ModalCovariance: Identity covariance specification.
    """
    return ModalCovariance(kind="identity", n_modes=n_modes)


def diagonal_modal_covariance(diagonal: np.ndarray) -> ModalCovariance:
    """Build diagonal covariance in modal coordinates.

    Args:
        diagonal: Non-negative diagonal entries with shape `(K,)`.

    Returns:
        ModalCovariance: Diagonal covariance specification.
    """
    diagonal_array = np.asarray(diagonal, dtype=float)
    return ModalCovariance(kind="diagonal", n_modes=diagonal_array.shape[0], diagonal=diagonal_array)


def low_rank_modal_covariance(low_rank_factor: np.ndarray) -> ModalCovariance:
    """Build low-rank covariance placeholder in modal coordinates.

    Args:
        low_rank_factor: Factor matrix `F` with shape `(K, r)` so `Q_K = F F^T`.

    Returns:
        ModalCovariance: Low-rank covariance specification.
    """
    factor = np.asarray(low_rank_factor, dtype=float)
    if factor.ndim != 2:
        raise ValueError("low_rank_factor must have shape (n_modes, rank).")
    return ModalCovariance(kind="low_rank", n_modes=factor.shape[0], low_rank_factor=factor)


def generate_particle_brownian_increments(
    *,
    num_steps: int,
    num_particles: int,
    dt: float,
    covariance: ModalCovariance,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate Brownian increments for particle-system simulations.

    Shape convention:
        Output has shape `(num_steps, num_particles, K)`, where `K=n_modes`.

    Args:
        num_steps: Number of time steps.
        num_particles: Number of particles.
        dt: Positive time step.
        covariance: Modal covariance for each particle driver.
        rng: Random generator.

    Returns:
        np.ndarray: Brownian increments with covariance `dt * Q_K`.
    """
    _validate_noise_request(num_steps=num_steps, dt=dt)
    if num_particles <= 0:
        raise ValueError("num_particles must be positive.")

    increments = _draw_modal_increments(
        index_shape=(num_steps, num_particles),
        dt=dt,
        covariance=covariance,
        rng=rng,
    )
    assert_shape(
        "particle_brownian_increments",
        increments,
        (num_steps, num_particles, covariance.n_modes),
    )
    return increments


def generate_independent_replica_brownian_increments(
    *,
    num_steps: int,
    num_replicas: int,
    num_labels: int,
    dt: float,
    covariance: ModalCovariance,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate Brownian increments for independent-process replicas.

    Shape convention:
        Output has shape `(num_steps, num_replicas, num_labels, K)`.

    This corresponds to labelwise independent SDE solves under the decoupled
    law-summary approximation, with each `(replica, label)` pair receiving its
    own Brownian driver by default.

    Args:
        num_steps: Number of time steps.
        num_replicas: Number of Monte Carlo replicas.
        num_labels: Number of discretized label points.
        dt: Positive time step.
        covariance: Modal covariance for each driver.
        rng: Random generator.

    Returns:
        np.ndarray: Brownian increments with covariance `dt * Q_K`.
    """
    _validate_noise_request(num_steps=num_steps, dt=dt)
    if num_replicas <= 0:
        raise ValueError("num_replicas must be positive.")
    if num_labels <= 0:
        raise ValueError("num_labels must be positive.")

    increments = _draw_modal_increments(
        index_shape=(num_steps, num_replicas, num_labels),
        dt=dt,
        covariance=covariance,
        rng=rng,
    )
    assert_shape(
        "independent_replica_brownian_increments",
        increments,
        (num_steps, num_replicas, num_labels, covariance.n_modes),
    )
    return increments


def _draw_modal_increments(
    *,
    index_shape: tuple[int, ...],
    dt: float,
    covariance: ModalCovariance,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw finite-dimensional Gaussian increments in modal coordinates.

    Args:
        index_shape: Batch index shape before the modal axis.
        dt: Positive time step.
        covariance: Modal covariance specification.
        rng: Random generator.

    Returns:
        np.ndarray: Samples with shape `(*index_shape, K)`.
    """
    sqrt_dt = float(np.sqrt(dt))
    k_modes = covariance.n_modes

    if covariance.kind == "identity":
        normals = rng.standard_normal(size=(*index_shape, k_modes))
        return sqrt_dt * normals

    if covariance.kind == "diagonal":
        if covariance.diagonal is None:
            raise ValueError("diagonal covariance data is missing.")
        normals = rng.standard_normal(size=(*index_shape, k_modes))
        modal_scale = np.sqrt(covariance.diagonal)
        return sqrt_dt * normals * modal_scale

    if covariance.kind == "low_rank":
        if covariance.low_rank_factor is None:
            raise ValueError("low_rank covariance factor is missing.")
        rank = covariance.low_rank_factor.shape[1]
        base_normals = rng.standard_normal(size=(*index_shape, rank))
        return sqrt_dt * np.einsum("...r,kr->...k", base_normals, covariance.low_rank_factor)

    raise ValueError(f"Unsupported covariance kind: {covariance.kind}")


def _validate_noise_request(*, num_steps: int, dt: float) -> None:
    """Validate common Brownian increment request parameters.

    Args:
        num_steps: Number of requested time steps.
        dt: Time-step size.

    Raises:
        ValueError: If parameters are invalid.
    """
    if num_steps <= 0:
        raise ValueError("num_steps must be positive.")
    if dt <= 0.0:
        raise ValueError("dt must be strictly positive.")


__all__ = [
    "CovarianceKind",
    "ModalCovariance",
    "diagonal_modal_covariance",
    "generate_independent_replica_brownian_increments",
    "generate_particle_brownian_increments",
    "identity_modal_covariance",
    "low_rank_modal_covariance",
]
