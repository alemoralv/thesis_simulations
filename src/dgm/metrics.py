"""Finite-dimensional DGM metrics and discretization error proxies."""

from __future__ import annotations

import numpy as np

from src.dgm.discretization import SamplingConvention, build_label_grid, discretize_kernel
from src.dgm.kernels import Kernel


def d_infinity_proxy_from_kernels(
    kernel_a: Kernel,
    kernel_b: Kernel,
    *,
    n: int,
    convention: SamplingConvention = "midpoint",
) -> float:
    """Compute a grid-based sup-norm proxy between two kernels.

    This practical proxy is:
        max_{i,j} |K_a(alpha_i, beta_j) - K_b(alpha_i, beta_j)|.

    Args:
        kernel_a: First kernel.
        kernel_b: Second kernel.
        n: Label grid size.
        convention: Grid sampling convention.

    Returns:
        float: Sup-norm proxy over the finite grid.
    """

    grid = build_label_grid(n=n, convention=convention)
    matrix_a = discretize_kernel(kernel_a, alpha_grid=grid, beta_grid=grid)
    matrix_b = discretize_kernel(kernel_b, alpha_grid=grid, beta_grid=grid)
    return float(np.max(np.abs(matrix_a - matrix_b)))


def d_infinity_proxy_from_matrices(matrix_a: np.ndarray, matrix_b: np.ndarray) -> float:
    """Compute sup-norm distance between two matrices.

    Args:
        matrix_a: First matrix with shape (n, m).
        matrix_b: Second matrix with shape (n, m).

    Returns:
        float: max absolute entry-wise difference.

    Raises:
        ValueError: If matrix shapes differ.
    """

    if matrix_a.shape != matrix_b.shape:
        raise ValueError(
            f"Matrix shapes must match for comparison (got {matrix_a.shape} and {matrix_b.shape})."
        )
    return float(np.max(np.abs(matrix_a - matrix_b)))


def discretization_sup_error_proxy(
    kernel: Kernel,
    matrix: np.ndarray,
    *,
    sample_count: int = 256,
) -> float:
    """Approximate the sup error between a kernel and a piecewise-constant matrix lift.

    The matrix is interpreted as constant on each label cell:
        C_i^N x C_j^N, where C_i^N = ((i-1)/N, i/N].
    Error is sampled on a midpoint fine grid of size ``sample_count``.

    Args:
        kernel: Reference kernel W(alpha, beta).
        matrix: Discrete matrix A^N with shape (N, N).
        sample_count: Number of fine-grid points per axis.

    Returns:
        float: Finite-grid proxy for ||W - W_N||_infinity.

    Raises:
        ValueError: If matrix is not square or sample_count <= 0.
    """

    if sample_count <= 0:
        raise ValueError("sample_count must be positive.")
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must be square with shape (N, N).")

    n = matrix.shape[0]
    fine_grid = build_label_grid(sample_count, convention="midpoint")
    max_error = 0.0
    for alpha in fine_grid:
        # Reason: clipping protects against floating-point edge effects near alpha=1.
        alpha_index = min(int(alpha * n), n - 1)
        for beta in fine_grid:
            beta_index = min(int(beta * n), n - 1)
            lifted_value = matrix[alpha_index, beta_index]
            point_error = abs(kernel(float(alpha), float(beta)) - float(lifted_value))
            if point_error > max_error:
                max_error = point_error
    return float(max_error)


def pairwise_dgm_distance_proxy(
    matrix_w_a: np.ndarray,
    matrix_what_a: np.ndarray,
    matrix_w_b: np.ndarray,
    matrix_what_b: np.ndarray,
    *,
    what_weight: float = 1.0,
) -> float:
    """Compare two DGM pairs by max of drift and weighted diffusion sup distances.

    Args:
        matrix_w_a: First drift matrix.
        matrix_what_a: First diffusion matrix.
        matrix_w_b: Second drift matrix.
        matrix_what_b: Second diffusion matrix.
        what_weight: Relative diffusion weight in the proxy.

    Returns:
        float: Combined practical DGM distance proxy.
    """

    drift_term = d_infinity_proxy_from_matrices(matrix_w_a, matrix_w_b)
    diffusion_term = d_infinity_proxy_from_matrices(matrix_what_a, matrix_what_b)
    return float(max(drift_term, abs(float(what_weight)) * diffusion_term))


__all__ = [
    "d_infinity_proxy_from_kernels",
    "d_infinity_proxy_from_matrices",
    "discretization_sup_error_proxy",
    "pairwise_dgm_distance_proxy",
]
