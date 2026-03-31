"""Unit tests for finite-dimensional Brownian driver generation."""

from __future__ import annotations

import numpy as np
import pytest

from src.dynamics.noise import (
    diagonal_modal_covariance,
    generate_independent_replica_brownian_increments,
    generate_particle_brownian_increments,
    identity_modal_covariance,
)
from src.utils.randomness import make_rng


def test_particle_noise_reproducibility_expected_case() -> None:
    """Same seed should reproduce the same particle Brownian increments."""
    covariance = identity_modal_covariance(n_modes=4)
    seed = 12345
    kwargs = {
        "num_steps": 32,
        "num_particles": 8,
        "dt": 0.01,
        "covariance": covariance,
    }

    increments_a = generate_particle_brownian_increments(rng=make_rng(seed), **kwargs)
    increments_b = generate_particle_brownian_increments(rng=make_rng(seed), **kwargs)

    assert increments_a.shape == (32, 8, 4)
    assert np.array_equal(increments_a, increments_b)


def test_independent_replica_noise_reproducibility_expected_case() -> None:
    """Same seed should reproduce the same independent-replica increments."""
    covariance = diagonal_modal_covariance(np.array([0.3, 1.2, 2.0]))
    seed = 7
    kwargs = {
        "num_steps": 20,
        "num_replicas": 5,
        "num_labels": 6,
        "dt": 0.02,
        "covariance": covariance,
    }

    increments_a = generate_independent_replica_brownian_increments(rng=make_rng(seed), **kwargs)
    increments_b = generate_independent_replica_brownian_increments(rng=make_rng(seed), **kwargs)

    assert increments_a.shape == (20, 5, 6, 3)
    assert np.array_equal(increments_a, increments_b)


def test_covariance_sanity_identity_and_diagonal_edge_case() -> None:
    """Empirical covariance should match simple modal covariance choices."""
    dt = 0.05
    identity_cov = identity_modal_covariance(n_modes=3)
    identity_increments = generate_particle_brownian_increments(
        num_steps=4000,
        num_particles=16,
        dt=dt,
        covariance=identity_cov,
        rng=make_rng(101),
    )
    identity_flat = identity_increments.reshape(-1, 3)
    identity_cov_empirical = np.cov(identity_flat, rowvar=False, bias=True)
    identity_diag = np.diag(identity_cov_empirical)
    identity_off_diag = identity_cov_empirical - np.diag(identity_diag)
    assert np.allclose(identity_diag, dt * np.ones(3), rtol=0.12, atol=0.003)
    assert np.max(np.abs(identity_off_diag)) < 0.004

    diagonal = np.array([0.4, 1.0, 1.8])
    diagonal_cov = diagonal_modal_covariance(diagonal)
    diagonal_increments = generate_particle_brownian_increments(
        num_steps=4000,
        num_particles=16,
        dt=dt,
        covariance=diagonal_cov,
        rng=make_rng(202),
    )
    diagonal_flat = diagonal_increments.reshape(-1, 3)
    diagonal_cov_empirical = np.cov(diagonal_flat, rowvar=False, bias=True)
    assert np.allclose(
        np.diag(diagonal_cov_empirical),
        dt * diagonal,
        rtol=0.12,
        atol=0.003,
    )


def test_indexwise_independence_particle_and_replica_modes() -> None:
    """Different particle and replica indices should be nearly uncorrelated."""
    particle_increments = generate_particle_brownian_increments(
        num_steps=12000,
        num_particles=2,
        dt=0.01,
        covariance=identity_modal_covariance(n_modes=1),
        rng=make_rng(303),
    )
    particle_corr = float(
        np.corrcoef(
            particle_increments[:, 0, 0],
            particle_increments[:, 1, 0],
        )[0, 1]
    )
    assert abs(particle_corr) < 0.04

    replica_increments = generate_independent_replica_brownian_increments(
        num_steps=6000,
        num_replicas=2,
        num_labels=3,
        dt=0.01,
        covariance=identity_modal_covariance(n_modes=1),
        rng=make_rng(404),
    )
    replica_corr = float(
        np.corrcoef(
            replica_increments[:, 0, 0, 0],
            replica_increments[:, 1, 2, 0],
        )[0, 1]
    )
    assert abs(replica_corr) < 0.05


def test_noise_input_validation_failure_case() -> None:
    """Invalid parameters should raise clear errors."""
    with pytest.raises(ValueError, match="dt must be strictly positive"):
        generate_particle_brownian_increments(
            num_steps=2,
            num_particles=3,
            dt=0.0,
            covariance=identity_modal_covariance(n_modes=2),
            rng=make_rng(1),
        )

    with pytest.raises(ValueError, match="must be non-negative"):
        diagonal_modal_covariance(np.array([0.1, -0.2]))
