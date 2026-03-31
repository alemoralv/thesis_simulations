"""Deterministic DGM kernel discretization on a label grid."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from src.dgm.kernels import Kernel

SamplingConvention = Literal["left", "midpoint"]


@dataclass(frozen=True)
class LabelCell:
    """Closed-open label cell used by deterministic discretization.

    Args:
        index: One-based cell index.
        left: Left endpoint in [0, 1].
        right: Right endpoint in [0, 1].
        sample_point: Representative point used to evaluate kernels.
    """

    index: int
    left: float
    right: float
    sample_point: float


def build_label_cells(n: int, convention: SamplingConvention = "midpoint") -> list[LabelCell]:
    """Build the label partition and representative points.

    Cells are:
        C_i^N = ((i - 1)/N, i/N] for i = 1, ..., N.

    Sample points are chosen by the requested convention.

    Args:
        n: Number of label cells.
        convention: Sampling convention ("left" or "midpoint").

    Returns:
        list[LabelCell]: Ordered list of cell metadata.

    Raises:
        ValueError: If n <= 0 or convention is unsupported.
    """

    if n <= 0:
        raise ValueError("n must be positive.")
    if convention not in {"left", "midpoint"}:
        raise ValueError(f"Unsupported sampling convention: {convention}")

    cells: list[LabelCell] = []
    for idx in range(1, n + 1):
        left = (idx - 1) / n
        right = idx / n
        if convention == "left":
            sample = left
        else:
            sample = 0.5 * (left + right)
        cells.append(LabelCell(index=idx, left=left, right=right, sample_point=sample))
    return cells


def build_label_grid(n: int, convention: SamplingConvention = "midpoint") -> np.ndarray:
    """Build representative grid points in [0, 1] for N labels.

    Args:
        n: Number of labels.
        convention: Sampling convention ("left" or "midpoint").

    Returns:
        np.ndarray: Shape (n,) representative points.
    """

    cells = build_label_cells(n=n, convention=convention)
    return np.array([cell.sample_point for cell in cells], dtype=float)


def discretize_kernel(
    kernel: Kernel,
    alpha_grid: np.ndarray,
    beta_grid: np.ndarray,
) -> np.ndarray:
    """Evaluate a deterministic kernel on a tensor grid.

    Args:
        kernel: Kernel W(alpha, beta).
        alpha_grid: Alpha points with shape (n_alpha,).
        beta_grid: Beta points with shape (n_beta,).

    Returns:
        np.ndarray: Matrix with shape (n_alpha, n_beta).
    """

    return np.array(
        [[kernel(float(alpha), float(beta)) for beta in beta_grid] for alpha in alpha_grid],
        dtype=float,
    )


def build_adjacency_matrix(
    kernel: Kernel,
    n: int,
    *,
    convention: SamplingConvention = "midpoint",
    apply_uniform_weight: bool = False,
    enforce_symmetry: bool = False,
) -> np.ndarray:
    """Build a deterministic adjacency matrix from a kernel.

    For midpoint convention:
        A_ij^N = W((i - 0.5)/N, (j - 0.5)/N).

    For left convention:
        A_ij^N = W((i - 1)/N, (j - 1)/N).

    If ``apply_uniform_weight`` is True, each entry is additionally scaled by 1/N.

    Args:
        kernel: Deterministic interaction kernel.
        n: Matrix dimension.
        convention: Label sampling convention.
        apply_uniform_weight: Whether to include uniform quadrature weight 1/N in entries.
        enforce_symmetry: Whether to symmetrize output by (A + A.T) / 2.

    Returns:
        np.ndarray: Matrix A^N with shape (n, n).
    """

    grid = build_label_grid(n=n, convention=convention)
    adjacency = discretize_kernel(kernel=kernel, alpha_grid=grid, beta_grid=grid)
    if apply_uniform_weight:
        adjacency = adjacency / n
    if enforce_symmetry:
        adjacency = 0.5 * (adjacency + adjacency.T)
    return adjacency


def build_dgm_matrices(
    w_kernel: Kernel,
    what_kernel: Kernel,
    n: int,
    *,
    convention: SamplingConvention = "midpoint",
    apply_uniform_weight: bool = False,
    enforce_symmetry: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic drift and diffusion adjacency matrices.

    Args:
        w_kernel: Drift kernel W(alpha, beta).
        what_kernel: Diffusion kernel What(alpha, beta).
        n: Number of label points.
        convention: Label sampling convention.
        apply_uniform_weight: Whether to include 1/N entry-wise scaling.
        enforce_symmetry: Whether to symmetrize both matrices.

    Returns:
        tuple[np.ndarray, np.ndarray]:
            - Drift matrix A^N.
            - Diffusion matrix Ahat^N.
    """

    adjacency = build_adjacency_matrix(
        kernel=w_kernel,
        n=n,
        convention=convention,
        apply_uniform_weight=apply_uniform_weight,
        enforce_symmetry=enforce_symmetry,
    )
    adjacency_hat = build_adjacency_matrix(
        kernel=what_kernel,
        n=n,
        convention=convention,
        apply_uniform_weight=apply_uniform_weight,
        enforce_symmetry=enforce_symmetry,
    )
    return adjacency, adjacency_hat


__all__ = [
    "LabelCell",
    "SamplingConvention",
    "build_adjacency_matrix",
    "build_dgm_matrices",
    "build_label_cells",
    "build_label_grid",
    "discretize_kernel",
]
