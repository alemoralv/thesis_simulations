"""Theorem-facing bounded test functions on path and fixed-time state spaces."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

PathFeatureMap = Callable[[np.ndarray, np.ndarray], np.ndarray]
FixedTimeFeatureMap = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class PathTestFunction:
    """Bounded path-space test function Phi_j built from a trajectory feature map.

    Args:
        name: Human-readable identifier for reporting.
        feature_map: Map from ``(path[T, K], time_grid[T])`` to a feature vector.
        weights: Linear weights in feature space with shape ``(F,)``.
        bias: Scalar affine offset in feature space.
        scale: Positive pre-activation scaling before ``tanh`` saturation.
    """

    name: str
    feature_map: PathFeatureMap
    weights: np.ndarray
    bias: float = 0.0
    scale: float = 1.0

    def __post_init__(self) -> None:
        """Validate static parameter constraints."""
        if not self.name.strip():
            raise ValueError("name must be non-empty.")
        weights = np.asarray(self.weights, dtype=float)
        if weights.ndim != 1 or weights.shape[0] == 0:
            raise ValueError("weights must be a non-empty one-dimensional array.")
        if self.scale <= 0.0:
            raise ValueError("scale must be strictly positive.")
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "bias", float(self.bias))
        object.__setattr__(self, "scale", float(self.scale))

    def __call__(self, path: np.ndarray, time_grid: np.ndarray) -> float:
        """Evaluate bounded surrogate on one trajectory sample."""
        features = np.asarray(self.feature_map(path, time_grid), dtype=float).reshape(-1)
        if features.shape != self.weights.shape:
            raise ValueError(
                f"feature dimension mismatch: features={features.shape}, weights={self.weights.shape}."
            )
        pre_activation = self.scale * (float(np.dot(self.weights, features)) + self.bias)
        return float(np.tanh(pre_activation))


@dataclass(frozen=True)
class FixedTimeTestFunction:
    """Bounded fixed-time test function varphi_j built from modal feature maps.

    Args:
        name: Human-readable identifier for reporting.
        feature_map: Map from one modal state sample ``x[K]`` to a feature vector.
        weights: Linear weights in feature space with shape ``(F,)``.
        bias: Scalar affine offset in feature space.
        scale: Positive pre-activation scaling before ``tanh`` saturation.
    """

    name: str
    feature_map: FixedTimeFeatureMap
    weights: np.ndarray
    bias: float = 0.0
    scale: float = 1.0

    def __post_init__(self) -> None:
        """Validate static parameter constraints."""
        if not self.name.strip():
            raise ValueError("name must be non-empty.")
        weights = np.asarray(self.weights, dtype=float)
        if weights.ndim != 1 or weights.shape[0] == 0:
            raise ValueError("weights must be a non-empty one-dimensional array.")
        if self.scale <= 0.0:
            raise ValueError("scale must be strictly positive.")
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "bias", float(self.bias))
        object.__setattr__(self, "scale", float(self.scale))

    def __call__(self, sample: np.ndarray) -> float:
        """Evaluate bounded surrogate on one fixed-time modal sample."""
        features = np.asarray(self.feature_map(sample), dtype=float).reshape(-1)
        if features.shape != self.weights.shape:
            raise ValueError(
                f"feature dimension mismatch: features={features.shape}, weights={self.weights.shape}."
            )
        pre_activation = self.scale * (float(np.dot(self.weights, features)) + self.bias)
        return float(np.tanh(pre_activation))


def terminal_modal_feature_map(mode_indices: Sequence[int]) -> PathFeatureMap:
    """Create feature map selecting terminal modal coordinates."""
    checked_modes = _validate_mode_indices(mode_indices)

    def _feature_map(path: np.ndarray, time_grid: np.ndarray) -> np.ndarray:
        _ = _validate_path_and_time_grid(path, time_grid)
        return np.asarray(path[-1, list(checked_modes)], dtype=float)

    return _feature_map


def time_integral_modal_feature_map(mode_indices: Sequence[int]) -> PathFeatureMap:
    """Create feature map of time-integrated modal coordinates."""
    checked_modes = _validate_mode_indices(mode_indices)

    def _feature_map(path: np.ndarray, time_grid: np.ndarray) -> np.ndarray:
        checked_path = _validate_path_and_time_grid(path, time_grid)
        selected = checked_path[:, list(checked_modes)]
        return np.trapezoid(selected, x=time_grid, axis=0)

    return _feature_map


def sup_norm_modal_feature_map(mode_indices: Sequence[int]) -> PathFeatureMap:
    """Create feature map of modal sup norms over the trajectory."""
    checked_modes = _validate_mode_indices(mode_indices)

    def _feature_map(path: np.ndarray, time_grid: np.ndarray) -> np.ndarray:
        checked_path = _validate_path_and_time_grid(path, time_grid)
        selected = checked_path[:, list(checked_modes)]
        return np.max(np.abs(selected), axis=0)

    return _feature_map


def time_integrated_energy_feature_map(mode_indices: Sequence[int] | None = None) -> PathFeatureMap:
    """Create single-feature map for time-integrated modal energy."""
    checked_modes = None if mode_indices is None else _validate_mode_indices(mode_indices)

    def _feature_map(path: np.ndarray, time_grid: np.ndarray) -> np.ndarray:
        checked_path = _validate_path_and_time_grid(path, time_grid)
        selected = (
            checked_path if checked_modes is None else checked_path[:, list(checked_modes)]
        )
        energy_density = np.sum(selected**2, axis=1)
        value = float(np.trapezoid(energy_density, x=time_grid))
        return np.array([value], dtype=float)

    return _feature_map


def modal_identity_feature_map(mode_indices: Sequence[int]) -> FixedTimeFeatureMap:
    """Create fixed-time feature map selecting modal coordinates."""
    checked_modes = _validate_mode_indices(mode_indices)

    def _feature_map(sample: np.ndarray) -> np.ndarray:
        checked_sample = _validate_fixed_time_sample(sample)
        return np.asarray(checked_sample[list(checked_modes)], dtype=float)

    return _feature_map


def modal_abs_feature_map(mode_indices: Sequence[int]) -> FixedTimeFeatureMap:
    """Create fixed-time feature map selecting absolute modal coordinates."""
    checked_modes = _validate_mode_indices(mode_indices)

    def _feature_map(sample: np.ndarray) -> np.ndarray:
        checked_sample = _validate_fixed_time_sample(sample)
        return np.abs(checked_sample[list(checked_modes)])

    return _feature_map


def modal_energy_feature_map(mode_indices: Sequence[int] | None = None) -> FixedTimeFeatureMap:
    """Create fixed-time scalar modal-energy feature map."""
    checked_modes = None if mode_indices is None else _validate_mode_indices(mode_indices)

    def _feature_map(sample: np.ndarray) -> np.ndarray:
        checked_sample = _validate_fixed_time_sample(sample)
        selected = checked_sample if checked_modes is None else checked_sample[list(checked_modes)]
        return np.array([float(np.sum(selected**2))], dtype=float)

    return _feature_map


def build_default_path_test_bank(num_modes: int) -> tuple[PathTestFunction, ...]:
    """Build a compact default bank of bounded path-space tests Phi_j."""
    checked_modes = _default_mode_subset(num_modes)
    return (
        PathTestFunction(
            name="phi_terminal_mean",
            feature_map=terminal_modal_feature_map(checked_modes),
            weights=np.full((len(checked_modes),), 1.0 / len(checked_modes), dtype=float),
            scale=0.75,
        ),
        PathTestFunction(
            name="phi_time_integral_mean",
            feature_map=time_integral_modal_feature_map(checked_modes),
            weights=np.full((len(checked_modes),), 1.0 / len(checked_modes), dtype=float),
            scale=0.5,
        ),
        PathTestFunction(
            name="phi_sup_norm_mean",
            feature_map=sup_norm_modal_feature_map(checked_modes),
            weights=np.full((len(checked_modes),), 1.0 / len(checked_modes), dtype=float),
            scale=0.5,
        ),
        PathTestFunction(
            name="phi_int_energy",
            feature_map=time_integrated_energy_feature_map(checked_modes),
            weights=np.array([1.0], dtype=float),
            scale=0.25,
        ),
    )


def build_default_fixed_time_test_bank(num_modes: int) -> tuple[FixedTimeTestFunction, ...]:
    """Build a compact default bank of bounded fixed-time tests varphi_j."""
    checked_modes = _default_mode_subset(num_modes)
    return (
        FixedTimeTestFunction(
            name="varphi_modal_mean",
            feature_map=modal_identity_feature_map(checked_modes),
            weights=np.full((len(checked_modes),), 1.0 / len(checked_modes), dtype=float),
            scale=1.0,
        ),
        FixedTimeTestFunction(
            name="varphi_abs_modal_mean",
            feature_map=modal_abs_feature_map(checked_modes),
            weights=np.full((len(checked_modes),), 1.0 / len(checked_modes), dtype=float),
            scale=0.75,
        ),
        FixedTimeTestFunction(
            name="varphi_energy",
            feature_map=modal_energy_feature_map(checked_modes),
            weights=np.array([1.0], dtype=float),
            scale=0.5,
        ),
    )


def evaluate_path_test_bank(
    *,
    paths: np.ndarray,
    time_grid: np.ndarray,
    tests: Sequence[PathTestFunction],
) -> np.ndarray:
    """Evaluate a path-space test bank on pooled path samples.

    Args:
        paths: Path samples with shape ``(S, T, K)``.
        time_grid: Time grid with shape ``(T,)``.
        tests: Collection of path-space test functions.

    Returns:
        np.ndarray: Evaluation matrix with shape ``(len(tests), S)``.
    """
    samples = np.asarray(paths, dtype=float)
    if samples.ndim != 3:
        raise ValueError("paths must have shape (S, T, K).")
    if samples.shape[0] <= 0:
        raise ValueError("paths must include at least one sample.")
    checked_grid = np.asarray(time_grid, dtype=float)
    if checked_grid.ndim != 1 or checked_grid.shape[0] != samples.shape[1]:
        raise ValueError("time_grid must be one-dimensional and match the path time axis.")
    if len(tests) == 0:
        raise ValueError("tests must be a non-empty collection.")

    values = np.empty((len(tests), samples.shape[0]), dtype=float)
    for test_idx, test_fn in enumerate(tests):
        for sample_idx in range(samples.shape[0]):
            values[test_idx, sample_idx] = test_fn(samples[sample_idx], checked_grid)
    return values


def evaluate_fixed_time_test_bank(
    *,
    samples: np.ndarray,
    tests: Sequence[FixedTimeTestFunction],
) -> np.ndarray:
    """Evaluate a fixed-time test bank on pooled modal samples.

    Args:
        samples: Fixed-time modal samples with shape ``(S, K)``.
        tests: Collection of fixed-time test functions.

    Returns:
        np.ndarray: Evaluation matrix with shape ``(len(tests), S)``.
    """
    checked_samples = np.asarray(samples, dtype=float)
    if checked_samples.ndim != 2:
        raise ValueError("samples must have shape (S, K).")
    if checked_samples.shape[0] <= 0:
        raise ValueError("samples must include at least one sample.")
    if len(tests) == 0:
        raise ValueError("tests must be a non-empty collection.")

    values = np.empty((len(tests), checked_samples.shape[0]), dtype=float)
    for test_idx, test_fn in enumerate(tests):
        for sample_idx in range(checked_samples.shape[0]):
            values[test_idx, sample_idx] = test_fn(checked_samples[sample_idx])
    return values


def _validate_mode_indices(mode_indices: Sequence[int]) -> tuple[int, ...]:
    """Normalize and validate a non-empty sequence of mode indices."""
    normalized = tuple(int(mode) for mode in mode_indices)
    if len(normalized) == 0:
        raise ValueError("mode_indices must be non-empty.")
    if any(mode < 0 for mode in normalized):
        raise ValueError("mode indices must be non-negative.")
    return normalized


def _default_mode_subset(num_modes: int) -> tuple[int, ...]:
    """Select a default low-mode subset for stable bounded test banks."""
    if num_modes <= 0:
        raise ValueError("num_modes must be positive.")
    return tuple(range(min(3, num_modes)))


def _validate_path_and_time_grid(path: np.ndarray, time_grid: np.ndarray) -> np.ndarray:
    """Validate one path sample and matching time grid."""
    checked_path = np.asarray(path, dtype=float)
    checked_grid = np.asarray(time_grid, dtype=float)
    if checked_path.ndim != 2:
        raise ValueError("path must have shape (T, K).")
    if checked_grid.ndim != 1 or checked_grid.shape[0] != checked_path.shape[0]:
        raise ValueError("time_grid must be one-dimensional and match path length.")
    if checked_path.shape[0] <= 0 or checked_path.shape[1] <= 0:
        raise ValueError("path must have positive time and mode dimensions.")
    return checked_path


def _validate_fixed_time_sample(sample: np.ndarray) -> np.ndarray:
    """Validate one fixed-time modal sample."""
    checked_sample = np.asarray(sample, dtype=float)
    if checked_sample.ndim != 1 or checked_sample.shape[0] <= 0:
        raise ValueError("sample must be a non-empty one-dimensional modal vector.")
    return checked_sample


__all__ = [
    "FixedTimeFeatureMap",
    "FixedTimeTestFunction",
    "PathFeatureMap",
    "PathTestFunction",
    "build_default_fixed_time_test_bank",
    "build_default_path_test_bank",
    "evaluate_fixed_time_test_bank",
    "evaluate_path_test_bank",
    "modal_abs_feature_map",
    "modal_energy_feature_map",
    "modal_identity_feature_map",
    "sup_norm_modal_feature_map",
    "terminal_modal_feature_map",
    "time_integral_modal_feature_map",
    "time_integrated_energy_feature_map",
]
