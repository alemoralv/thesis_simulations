"""Unit tests for deterministic DGM kernel discretization and metrics."""

from __future__ import annotations

import numpy as np
import pytest

from src.dgm.discretization import build_adjacency_matrix, build_dgm_matrices, build_label_cells
from src.dgm.kernels import constant_kernel, cosine_kernel, make_kernel, mixed_smooth_localized_kernel
from src.dgm.metrics import discretization_sup_error_proxy


def test_symmetry_and_nonsymmetry_handling_expected_case() -> None:
    """Symmetric kernels stay symmetric; asymmetric kernels can be symmetrized."""
    n = 24
    symmetric = cosine_kernel(amplitude=0.8, frequency=2.0, phase=0.0, offset=0.1)
    symmetric_matrix = build_adjacency_matrix(symmetric, n=n)
    assert np.allclose(symmetric_matrix, symmetric_matrix.T, atol=1e-12)

    def asymmetric(alpha: float, beta: float) -> float:
        return alpha + 2.0 * beta

    asymmetric_matrix = build_adjacency_matrix(asymmetric, n=n)
    assert not np.allclose(asymmetric_matrix, asymmetric_matrix.T, atol=1e-12)

    symmetrized_matrix = build_adjacency_matrix(asymmetric, n=n, enforce_symmetry=True)
    assert np.allclose(symmetrized_matrix, symmetrized_matrix.T, atol=1e-12)


def test_kernel_boundedness_on_grid_edge_case() -> None:
    """Built-in kernels remain finite and within expected practical bounds."""
    n = 64
    kernels = [
        constant_kernel(0.7),
        cosine_kernel(amplitude=0.9, frequency=3.0, offset=-0.2),
        mixed_smooth_localized_kernel(
            smooth_amplitude=0.4,
            local_amplitude=0.6,
            local_bandwidth=0.08,
            offset=0.1,
        ),
        make_kernel("mixed_smooth_localized", {"smooth_amplitude": 0.25, "local_amplitude": 0.15}),
    ]

    # Reason: this bound is implied by |cos| <= 1 and exp(.) in (0, 1].
    practical_bound = 2.0
    for kernel in kernels:
        matrix = build_adjacency_matrix(kernel, n=n)
        assert matrix.shape == (n, n)
        assert np.isfinite(matrix).all()
        assert float(np.max(np.abs(matrix))) <= practical_bound


def test_refinement_reduces_discretization_error_sanity_case() -> None:
    """Refining N should improve the piecewise-constant approximation for smooth kernels."""
    kernel = cosine_kernel(amplitude=1.0, frequency=1.0, phase=0.4, offset=0.0)
    matrix_coarse = build_adjacency_matrix(kernel, n=16, convention="midpoint")
    matrix_fine = build_adjacency_matrix(kernel, n=64, convention="midpoint")

    coarse_error = discretization_sup_error_proxy(kernel, matrix_coarse, sample_count=512)
    fine_error = discretization_sup_error_proxy(kernel, matrix_fine, sample_count=512)
    assert fine_error < coarse_error


def test_shapes_and_uniform_weight_scaling_failure_case() -> None:
    """DGM matrices have correct shapes, cell coverage, and optional 1/N scaling."""
    n = 20
    w_kernel = cosine_kernel(amplitude=0.5, frequency=2.0, offset=0.1)
    what_kernel = constant_kernel(0.3)

    adjacency, adjacency_hat = build_dgm_matrices(
        w_kernel=w_kernel,
        what_kernel=what_kernel,
        n=n,
        convention="midpoint",
        apply_uniform_weight=False,
    )
    weighted_adjacency, weighted_adjacency_hat = build_dgm_matrices(
        w_kernel=w_kernel,
        what_kernel=what_kernel,
        n=n,
        convention="midpoint",
        apply_uniform_weight=True,
    )

    assert adjacency.shape == (n, n)
    assert adjacency_hat.shape == (n, n)
    assert np.allclose(weighted_adjacency, adjacency / n, atol=1e-12)
    assert np.allclose(weighted_adjacency_hat, adjacency_hat / n, atol=1e-12)

    cells = build_label_cells(n=n, convention="midpoint")
    assert len(cells) == n
    assert cells[0].left == pytest.approx(0.0)
    assert cells[-1].right == pytest.approx(1.0)
    assert all(cells[i].right == pytest.approx(cells[i + 1].left) for i in range(n - 1))

