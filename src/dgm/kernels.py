"""Configurable deterministic DGM kernel families.

This module is intentionally independent from dynamics and solvers.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Literal

import numpy as np

Kernel = Callable[[float, float], float]
KernelFamily = Literal["constant", "cosine", "mixed_smooth_localized"]


def constant_kernel(value: float) -> Kernel:
    """Build a constant kernel.

    Args:
        value: Constant interaction value.

    Returns:
        Kernel: Kernel function W(alpha, beta) = value.
    """

    constant_value = float(value)

    def _kernel(alpha: float, beta: float) -> float:
        _ = alpha, beta
        return constant_value

    return _kernel


def cosine_kernel(
    *,
    amplitude: float = 1.0,
    frequency: float = 1.0,
    phase: float = 0.0,
    offset: float = 0.0,
) -> Kernel:
    """Build a smooth cosine-type kernel based on label differences.

    The kernel is
    W(alpha, beta) = offset + amplitude * cos(2 * pi * frequency * (alpha - beta) + phase).

    Args:
        amplitude: Cosine amplitude.
        frequency: Cosine frequency multiplier.
        phase: Global phase shift.
        offset: Constant offset term.

    Returns:
        Kernel: Smooth periodic kernel.
    """

    amp = float(amplitude)
    freq = float(frequency)
    phi = float(phase)
    baseline = float(offset)

    def _kernel(alpha: float, beta: float) -> float:
        return baseline + amp * np.cos(2.0 * np.pi * freq * (alpha - beta) + phi)

    return _kernel


def mixed_smooth_localized_kernel(
    *,
    smooth_amplitude: float = 0.5,
    smooth_frequency: float = 1.0,
    smooth_phase: float = 0.0,
    local_amplitude: float = 0.5,
    local_center_alpha: float = 0.5,
    local_center_beta: float = 0.5,
    local_bandwidth: float = 0.12,
    offset: float = 0.0,
) -> Kernel:
    """Build a mixed smooth-plus-localized kernel.

    The kernel combines:
    - a smooth periodic cosine component in alpha-beta,
    - a localized Gaussian bump centered at (local_center_alpha, local_center_beta).

    Args:
        smooth_amplitude: Cosine component amplitude.
        smooth_frequency: Cosine component frequency multiplier.
        smooth_phase: Cosine component phase.
        local_amplitude: Localized Gaussian bump amplitude.
        local_center_alpha: Gaussian center in alpha.
        local_center_beta: Gaussian center in beta.
        local_bandwidth: Positive Gaussian bandwidth.
        offset: Constant offset.

    Returns:
        Kernel: Mixed deterministic kernel.

    Raises:
        ValueError: If local_bandwidth is non-positive.
    """

    if local_bandwidth <= 0:
        raise ValueError("local_bandwidth must be positive.")

    smooth_amp = float(smooth_amplitude)
    smooth_freq = float(smooth_frequency)
    smooth_phi = float(smooth_phase)
    bump_amp = float(local_amplitude)
    center_alpha = float(local_center_alpha)
    center_beta = float(local_center_beta)
    bandwidth = float(local_bandwidth)
    baseline = float(offset)
    inv_two_bw_sq = 1.0 / (2.0 * bandwidth * bandwidth)

    def _kernel(alpha: float, beta: float) -> float:
        smooth_term = smooth_amp * np.cos(2.0 * np.pi * smooth_freq * (alpha - beta) + smooth_phi)
        delta_alpha = alpha - center_alpha
        delta_beta = beta - center_beta
        gaussian_bump = bump_amp * np.exp(-(delta_alpha * delta_alpha + delta_beta * delta_beta) * inv_two_bw_sq)
        return baseline + smooth_term + gaussian_bump

    return _kernel


def make_kernel(family: KernelFamily, parameters: Mapping[str, float] | None = None) -> Kernel:
    """Build a kernel from a family name and numeric parameter mapping.

    Args:
        family: Kernel family identifier.
        parameters: Optional family-specific parameters.

    Returns:
        Kernel: Deterministic kernel callable.

    Raises:
        ValueError: If family is unsupported.
    """

    params = dict(parameters or {})
    if family == "constant":
        return constant_kernel(value=float(params.get("value", 0.0)))

    if family == "cosine":
        return cosine_kernel(
            amplitude=float(params.get("amplitude", 1.0)),
            frequency=float(params.get("frequency", 1.0)),
            phase=float(params.get("phase", 0.0)),
            offset=float(params.get("offset", 0.0)),
        )

    if family == "mixed_smooth_localized":
        return mixed_smooth_localized_kernel(
            smooth_amplitude=float(params.get("smooth_amplitude", 0.5)),
            smooth_frequency=float(params.get("smooth_frequency", 1.0)),
            smooth_phase=float(params.get("smooth_phase", 0.0)),
            local_amplitude=float(params.get("local_amplitude", 0.5)),
            local_center_alpha=float(params.get("local_center_alpha", 0.5)),
            local_center_beta=float(params.get("local_center_beta", 0.5)),
            local_bandwidth=float(params.get("local_bandwidth", 0.12)),
            offset=float(params.get("offset", 0.0)),
        )

    raise ValueError(f"Unsupported kernel family: {family}")


__all__ = [
    "Kernel",
    "KernelFamily",
    "constant_kernel",
    "cosine_kernel",
    "make_kernel",
    "mixed_smooth_localized_kernel",
]
