"""DGM kernel, discretization, and metric utilities."""

from src.dgm.discretization import (
    LabelCell,
    SamplingConvention,
    build_adjacency_matrix,
    build_dgm_matrices,
    build_label_cells,
    build_label_grid,
    discretize_kernel,
)
from src.dgm.kernels import (
    Kernel,
    KernelFamily,
    constant_kernel,
    cosine_kernel,
    make_kernel,
    mixed_smooth_localized_kernel,
)
from src.dgm.metrics import (
    d_infinity_proxy_from_kernels,
    d_infinity_proxy_from_matrices,
    discretization_sup_error_proxy,
    pairwise_dgm_distance_proxy,
)

__all__ = [
    "Kernel",
    "KernelFamily",
    "LabelCell",
    "SamplingConvention",
    "build_adjacency_matrix",
    "build_dgm_matrices",
    "build_label_cells",
    "build_label_grid",
    "constant_kernel",
    "cosine_kernel",
    "d_infinity_proxy_from_kernels",
    "d_infinity_proxy_from_matrices",
    "discretization_sup_error_proxy",
    "discretize_kernel",
    "make_kernel",
    "mixed_smooth_localized_kernel",
    "pairwise_dgm_distance_proxy",
]
