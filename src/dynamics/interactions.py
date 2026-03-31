"""Bounded Lipschitz modal interaction maps for the flagship model.

This module defines pairwise interactions in modal coordinates:

- ``g_modal(x, y, params)`` for drift interactions.
- ``h_modal(x, y, params)`` for diffusion interactions.

The implemented flagship family is ``saturated_tanh`` for both maps.
Both interactions are bounded and globally Lipschitz on ``R^K``.

Important:
    ``h_modal`` returns **diagonal modal noise coefficients** with shape ``(K,)``.
    It does not return a full ``(K, K)`` diffusion matrix.
"""

from __future__ import annotations

import numpy as np

from src.config.schemas import InteractionConfig


def mode_weights(num_modes: int, params: InteractionConfig) -> np.ndarray:
    """Build deterministic modal attenuation weights.

    Args:
        num_modes: Number of retained modes ``K``.
        params: Interaction parameter object.

    Returns:
        np.ndarray: Positive weights with shape ``(K,)``.
    """
    if num_modes <= 0:
        raise ValueError("num_modes must be positive.")
    mode_index = np.arange(num_modes, dtype=float)
    return np.exp(-params.mode_decay_rate * mode_index)


def g_modal(x: np.ndarray, y: np.ndarray, params: InteractionConfig) -> np.ndarray:
    """Evaluate pairwise modal drift interaction ``g(x, y)``.

    The flagship interaction family is:

    ``g_k(x, y) = a_g * w_k * tanh(c_g * (y_k - x_k) / s_g)``

    where ``a_g`` is ``drift_amplitude``, ``s_g`` is ``drift_scale``,
    ``c_g`` is ``drift_pair_scale``, and ``w_k`` are modal weights.

    Args:
        x: First modal state vector with shape ``(K,)``.
        y: Second modal state vector with shape ``(K,)``.
        params: Interaction configuration.

    Returns:
        np.ndarray: Pairwise drift interaction in modal coordinates with shape ``(K,)``.
    """
    x_arr, y_arr = _validate_modal_pair(x, y)
    _validate_supported_families(params)

    weights = mode_weights(x_arr.shape[0], params)
    argument = params.drift_pair_scale * (y_arr - x_arr) / params.drift_scale
    return params.drift_amplitude * weights * np.tanh(argument)


def h_modal(x: np.ndarray, y: np.ndarray, params: InteractionConfig) -> np.ndarray:
    """Evaluate pairwise modal diffusion interaction ``h(x, y)``.

    The flagship interaction family is:

    ``h_k(x, y) = w_k * (b_h + a_h * 0.5 * (1 + tanh(c_h * (x_k + y_k) / s_h)))``

    where ``b_h`` is ``diffusion_floor``, ``a_h`` is ``diffusion_amplitude``,
    ``s_h`` is ``diffusion_scale``, ``c_h`` is ``diffusion_pair_scale``, and
    ``w_k`` are modal weights.

    Returns diagonal modal diffusion coefficients, i.e. one coefficient per mode.

    Args:
        x: First modal state vector with shape ``(K,)``.
        y: Second modal state vector with shape ``(K,)``.
        params: Interaction configuration.

    Returns:
        np.ndarray: Diagonal diffusion coefficients with shape ``(K,)``.
    """
    x_arr, y_arr = _validate_modal_pair(x, y)
    _validate_supported_families(params)

    weights = mode_weights(x_arr.shape[0], params)
    argument = params.diffusion_pair_scale * (x_arr + y_arr) / params.diffusion_scale
    saturation = 0.5 * (1.0 + np.tanh(argument))
    return weights * (params.diffusion_floor + params.diffusion_amplitude * saturation)


def drift_bound(params: InteractionConfig, num_modes: int) -> np.ndarray:
    """Return a per-mode absolute bound for ``g_modal``."""
    return params.drift_amplitude * mode_weights(num_modes, params)


def diffusion_bounds(params: InteractionConfig, num_modes: int) -> tuple[np.ndarray, np.ndarray]:
    """Return per-mode lower/upper bounds for ``h_modal``."""
    weights = mode_weights(num_modes, params)
    lower = weights * params.diffusion_floor
    upper = weights * (params.diffusion_floor + params.diffusion_amplitude)
    return lower, upper


def drift_global_lipschitz_upper_bound(params: InteractionConfig, num_modes: int) -> float:
    """Return a global Euclidean Lipschitz upper bound for ``g_modal``."""
    weights = mode_weights(num_modes, params)
    slope = params.drift_amplitude * weights * params.drift_pair_scale / params.drift_scale
    return float(np.sqrt(2.0) * np.max(np.abs(slope)))


def diffusion_global_lipschitz_upper_bound(params: InteractionConfig, num_modes: int) -> float:
    """Return a global Euclidean Lipschitz upper bound for ``h_modal``."""
    weights = mode_weights(num_modes, params)
    slope = (
        weights
        * params.diffusion_amplitude
        * params.diffusion_pair_scale
        / (2.0 * params.diffusion_scale)
    )
    return float(np.sqrt(2.0) * np.max(np.abs(slope)))


def _validate_modal_pair(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate a pair of 1D modal vectors with matching shape."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if x_arr.ndim != 1 or y_arr.ndim != 1:
        raise ValueError("x and y must both be one-dimensional modal vectors.")
    if x_arr.shape != y_arr.shape:
        raise ValueError(f"x and y must share shape (got {x_arr.shape} and {y_arr.shape}).")
    if x_arr.shape[0] == 0:
        raise ValueError("x and y must be non-empty modal vectors.")
    return x_arr, y_arr


def _validate_supported_families(params: InteractionConfig) -> None:
    """Validate that currently implemented interaction families are selected."""
    if params.drift_family != "saturated_tanh":
        raise ValueError("Only drift_family='saturated_tanh' is currently supported.")
    if params.diffusion_family != "saturated_tanh":
        raise ValueError("Only diffusion_family='saturated_tanh' is currently supported.")
    if params.diffusion_output != "diagonal":
        raise ValueError("Only diffusion_output='diagonal' is currently supported.")


__all__ = [
    "diffusion_bounds",
    "diffusion_global_lipschitz_upper_bound",
    "drift_bound",
    "drift_global_lipschitz_upper_bound",
    "g_modal",
    "h_modal",
    "mode_weights",
]
