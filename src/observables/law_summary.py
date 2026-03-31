"""Empirical law-summary structures for label-indexed trajectory families."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

PathFunctional = Callable[[np.ndarray, np.ndarray], float]
MarginalFunctional = Callable[[np.ndarray], float]
FeatureFunctional = Callable[[np.ndarray], float]


@dataclass(frozen=True)
class LabelIndexedPathEnsemble:
    """Empirical path-family surrogate indexed by fixed labels.

    This object represents empirical replicas of path laws at each fixed label
    ``alpha_m``. It should be interpreted label-by-label, not as a label-averaged
    law.

    Args:
        labels: Label grid values with shape ``(M,)``.
        time_grid: Simulation grid with shape ``(T,)``.
        modal_paths: Replica trajectories with shape ``(R, M, T, K)``.
    """

    labels: np.ndarray
    time_grid: np.ndarray
    modal_paths: np.ndarray

    def __post_init__(self) -> None:
        """Validate shape contracts and normalize numeric arrays."""
        labels = _as_1d_float_array("labels", self.labels)
        time_grid = _as_1d_float_array("time_grid", self.time_grid)
        _validate_time_grid(time_grid)

        modal_paths = np.asarray(self.modal_paths, dtype=float)
        if modal_paths.ndim != 4:
            raise ValueError("modal_paths must have shape (R, M, T, K).")
        if modal_paths.shape[1] != labels.shape[0]:
            raise ValueError("modal_paths label axis must match labels length.")
        if modal_paths.shape[2] != time_grid.shape[0]:
            raise ValueError("modal_paths time axis must match time_grid length.")
        if modal_paths.shape[0] <= 0 or modal_paths.shape[3] <= 0:
            raise ValueError("modal_paths must have positive replica and mode dimensions.")

        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "time_grid", time_grid)
        object.__setattr__(self, "modal_paths", modal_paths)


@dataclass(frozen=True)
class FixedTimeMarginalEnsemble:
    """Empirical fixed-time marginal family indexed by labels.

    Args:
        labels: Label grid values with shape ``(M,)``.
        time: Fixed time corresponding to this marginal slice.
        modal_samples: Samples with shape ``(R, M, K)``.
    """

    labels: np.ndarray
    time: float
    modal_samples: np.ndarray

    def __post_init__(self) -> None:
        """Validate shape contracts and normalize numeric arrays."""
        labels = _as_1d_float_array("labels", self.labels)
        modal_samples = np.asarray(self.modal_samples, dtype=float)
        if modal_samples.ndim != 3:
            raise ValueError("modal_samples must have shape (R, M, K).")
        if modal_samples.shape[1] != labels.shape[0]:
            raise ValueError("modal_samples label axis must match labels length.")
        if modal_samples.shape[0] <= 0 or modal_samples.shape[2] <= 0:
            raise ValueError("modal_samples must have positive replica and mode dimensions.")

        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "time", float(self.time))
        object.__setattr__(self, "modal_samples", modal_samples)


@dataclass(frozen=True)
class PathFeatureEmbedding:
    """Label-indexed path-feature embedding for bounded-Lipschitz test proxies.

    Args:
        labels: Label grid values with shape ``(M,)``.
        feature_names: Ordered feature names of length ``F``.
        feature_values: Feature tensor with shape ``(R, M, F)``.
    """

    labels: np.ndarray
    feature_names: tuple[str, ...]
    feature_values: np.ndarray

    def __post_init__(self) -> None:
        """Validate embedding consistency."""
        labels = _as_1d_float_array("labels", self.labels)
        feature_values = np.asarray(self.feature_values, dtype=float)
        if feature_values.ndim != 3:
            raise ValueError("feature_values must have shape (R, M, F).")
        if feature_values.shape[1] != labels.shape[0]:
            raise ValueError("feature_values label axis must match labels length.")
        feature_names = tuple(self.feature_names)
        if feature_values.shape[2] != len(feature_names):
            raise ValueError("feature axis length must match feature_names.")
        if feature_values.shape[0] <= 0:
            raise ValueError("feature_values must include at least one replica.")

        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "feature_names", feature_names)
        object.__setattr__(self, "feature_values", feature_values)


@dataclass(frozen=True)
class AveragedPathLawSurrogate:
    """Label-averaged path-law surrogate obtained from a label-indexed family.

    Args:
        time_grid: Simulation grid with shape ``(T,)``.
        modal_paths: Pooled trajectory samples with shape ``(S, T, K)``.
        source_num_labels: Number of labels aggregated into this surrogate.
    """

    time_grid: np.ndarray
    modal_paths: np.ndarray
    source_num_labels: int

    def __post_init__(self) -> None:
        """Validate pooled path-law shape contracts."""
        time_grid = _as_1d_float_array("time_grid", self.time_grid)
        _validate_time_grid(time_grid)
        modal_paths = np.asarray(self.modal_paths, dtype=float)
        if modal_paths.ndim != 3:
            raise ValueError("modal_paths must have shape (S, T, K).")
        if modal_paths.shape[1] != time_grid.shape[0]:
            raise ValueError("modal_paths time axis must match time_grid length.")
        if modal_paths.shape[0] <= 0 or modal_paths.shape[2] <= 0:
            raise ValueError("modal_paths must have positive sample and mode dimensions.")
        if self.source_num_labels <= 0:
            raise ValueError("source_num_labels must be positive.")

        object.__setattr__(self, "time_grid", time_grid)
        object.__setattr__(self, "modal_paths", modal_paths)
        object.__setattr__(self, "source_num_labels", int(self.source_num_labels))


@dataclass(frozen=True)
class AveragedMarginalLawSurrogate:
    """Label-averaged fixed-time marginal-law surrogate.

    Args:
        time: Fixed time represented by the pooled samples.
        modal_samples: Pooled fixed-time samples with shape ``(S, K)``.
        source_num_labels: Number of labels aggregated into this surrogate.
    """

    time: float
    modal_samples: np.ndarray
    source_num_labels: int

    def __post_init__(self) -> None:
        """Validate pooled marginal-law shape contracts."""
        modal_samples = np.asarray(self.modal_samples, dtype=float)
        if modal_samples.ndim != 2:
            raise ValueError("modal_samples must have shape (S, K).")
        if modal_samples.shape[0] <= 0 or modal_samples.shape[1] <= 0:
            raise ValueError("modal_samples must have positive sample and mode dimensions.")
        if self.source_num_labels <= 0:
            raise ValueError("source_num_labels must be positive.")

        object.__setattr__(self, "time", float(self.time))
        object.__setattr__(self, "modal_samples", modal_samples)
        object.__setattr__(self, "source_num_labels", int(self.source_num_labels))


@dataclass(frozen=True)
class AveragedFeatureLawSurrogate:
    """Label-averaged path-feature-law surrogate.

    Args:
        feature_names: Ordered feature names of length ``F``.
        feature_values: Pooled feature samples with shape ``(S, F)``.
        source_num_labels: Number of labels aggregated into this surrogate.
    """

    feature_names: tuple[str, ...]
    feature_values: np.ndarray
    source_num_labels: int

    def __post_init__(self) -> None:
        """Validate pooled feature-law shape contracts."""
        feature_values = np.asarray(self.feature_values, dtype=float)
        if feature_values.ndim != 2:
            raise ValueError("feature_values must have shape (S, F).")
        feature_names = tuple(self.feature_names)
        if feature_values.shape[1] != len(feature_names):
            raise ValueError("feature axis length must match feature_names.")
        if feature_values.shape[0] <= 0:
            raise ValueError("feature_values must include at least one sample.")
        if self.source_num_labels <= 0:
            raise ValueError("source_num_labels must be positive.")

        object.__setattr__(self, "feature_names", feature_names)
        object.__setattr__(self, "feature_values", feature_values)
        object.__setattr__(self, "source_num_labels", int(self.source_num_labels))


def extract_time_marginal(
    ensemble: LabelIndexedPathEnsemble,
    *,
    time: float | None = None,
    time_index: int | None = None,
    atol: float = 1e-10,
) -> FixedTimeMarginalEnsemble:
    """Extract a fixed-time marginal family from label-indexed path trajectories.

    Exactly one of ``time`` or ``time_index`` must be provided.

    Args:
        ensemble: Label-indexed path ensemble.
        time: Time value on the simulation grid.
        time_index: Integer index into ``ensemble.time_grid``.
        atol: Absolute tolerance for matching ``time`` against the time grid.

    Returns:
        FixedTimeMarginalEnsemble: Label-indexed fixed-time marginal surrogate.

    Raises:
        ValueError: If input selection arguments are invalid.
    """
    if (time is None) == (time_index is None):
        raise ValueError("Exactly one of time or time_index must be provided.")

    if time_index is not None:
        idx = int(time_index)
        if idx < 0 or idx >= ensemble.time_grid.shape[0]:
            raise ValueError("time_index is out of bounds for the time grid.")
    else:
        idx = _resolve_time_index(ensemble.time_grid, float(time), atol=atol)

    return FixedTimeMarginalEnsemble(
        labels=ensemble.labels,
        time=float(ensemble.time_grid[idx]),
        modal_samples=ensemble.modal_paths[:, :, idx, :],
    )


def empirical_path_functional_mean_by_label(
    ensemble: LabelIndexedPathEnsemble,
    functional: PathFunctional,
) -> np.ndarray:
    """Compute empirical mean of a path functional at each fixed label.

    Args:
        ensemble: Label-indexed path ensemble.
        functional: Functional ``phi(path, time_grid) -> scalar``.

    Returns:
        np.ndarray: Per-label empirical means with shape ``(M,)``.
    """
    values = np.empty((ensemble.modal_paths.shape[0], ensemble.labels.shape[0]), dtype=float)
    for rep_idx in range(ensemble.modal_paths.shape[0]):
        for label_idx in range(ensemble.labels.shape[0]):
            values[rep_idx, label_idx] = float(
                functional(ensemble.modal_paths[rep_idx, label_idx], ensemble.time_grid)
            )
    return values.mean(axis=0)


def empirical_path_functional_mean_averaged(
    ensemble: LabelIndexedPathEnsemble,
    functional: PathFunctional,
) -> float:
    """Compute empirical mean of a path functional for the label-averaged law.

    Args:
        ensemble: Label-indexed path ensemble.
        functional: Functional ``phi(path, time_grid) -> scalar``.

    Returns:
        float: Mean over all replica-label pooled samples.
    """
    means_by_label = empirical_path_functional_mean_by_label(ensemble, functional)
    return float(np.mean(means_by_label))


def empirical_marginal_functional_mean_by_label(
    marginal: FixedTimeMarginalEnsemble,
    functional: MarginalFunctional,
) -> np.ndarray:
    """Compute empirical mean of a fixed-time functional at each fixed label.

    Args:
        marginal: Label-indexed fixed-time marginal ensemble.
        functional: Functional ``psi(sample) -> scalar`` on modal vectors.

    Returns:
        np.ndarray: Per-label empirical means with shape ``(M,)``.
    """
    values = np.empty((marginal.modal_samples.shape[0], marginal.labels.shape[0]), dtype=float)
    for rep_idx in range(marginal.modal_samples.shape[0]):
        for label_idx in range(marginal.labels.shape[0]):
            values[rep_idx, label_idx] = float(functional(marginal.modal_samples[rep_idx, label_idx]))
    return values.mean(axis=0)


def empirical_marginal_functional_mean_averaged(
    marginal: FixedTimeMarginalEnsemble,
    functional: MarginalFunctional,
) -> float:
    """Compute empirical mean of a fixed-time functional for the label-averaged law.

    Args:
        marginal: Label-indexed fixed-time marginal ensemble.
        functional: Functional ``psi(sample) -> scalar`` on modal vectors.

    Returns:
        float: Mean over all replica-label pooled samples.
    """
    means_by_label = empirical_marginal_functional_mean_by_label(marginal, functional)
    return float(np.mean(means_by_label))


def average_path_ensemble_over_labels(ensemble: LabelIndexedPathEnsemble) -> AveragedPathLawSurrogate:
    """Pool label-indexed path samples into a label-averaged path-law surrogate.

    Args:
        ensemble: Label-indexed path ensemble.

    Returns:
        AveragedPathLawSurrogate: Pooled path samples with shape ``(R * M, T, K)``.
    """
    pooled_paths = ensemble.modal_paths.reshape(
        ensemble.modal_paths.shape[0] * ensemble.modal_paths.shape[1],
        ensemble.modal_paths.shape[2],
        ensemble.modal_paths.shape[3],
    )
    return AveragedPathLawSurrogate(
        time_grid=ensemble.time_grid,
        modal_paths=pooled_paths,
        source_num_labels=ensemble.labels.shape[0],
    )


def average_marginal_ensemble_over_labels(
    marginal: FixedTimeMarginalEnsemble,
) -> AveragedMarginalLawSurrogate:
    """Pool label-indexed fixed-time samples into a label-averaged surrogate.

    Args:
        marginal: Label-indexed fixed-time marginal ensemble.

    Returns:
        AveragedMarginalLawSurrogate: Pooled samples with shape ``(R * M, K)``.
    """
    pooled_samples = marginal.modal_samples.reshape(
        marginal.modal_samples.shape[0] * marginal.modal_samples.shape[1],
        marginal.modal_samples.shape[2],
    )
    return AveragedMarginalLawSurrogate(
        time=marginal.time,
        modal_samples=pooled_samples,
        source_num_labels=marginal.labels.shape[0],
    )


def average_feature_embedding_over_labels(
    embedding: PathFeatureEmbedding,
) -> AveragedFeatureLawSurrogate:
    """Pool label-indexed feature samples into a label-averaged feature surrogate.

    Args:
        embedding: Label-indexed path-feature embedding.

    Returns:
        AveragedFeatureLawSurrogate: Pooled feature samples with shape ``(R * M, F)``.
    """
    pooled_values = embedding.feature_values.reshape(
        embedding.feature_values.shape[0] * embedding.feature_values.shape[1],
        embedding.feature_values.shape[2],
    )
    return AveragedFeatureLawSurrogate(
        feature_names=embedding.feature_names,
        feature_values=pooled_values,
        source_num_labels=embedding.labels.shape[0],
    )


def _resolve_time_index(time_grid: np.ndarray, time: float, *, atol: float) -> int:
    """Resolve a physical time to a unique time-grid index.

    Args:
        time_grid: Strictly increasing time grid.
        time: Requested physical time.
        atol: Absolute tolerance for matching.

    Returns:
        int: Matching time-grid index.

    Raises:
        ValueError: If no grid point matches within tolerance.
    """
    delta = np.abs(time_grid - time)
    idx = int(np.argmin(delta))
    if delta[idx] > atol:
        raise ValueError(f"time={time} is not on the time grid within atol={atol}.")
    return idx


def _as_1d_float_array(name: str, value: np.ndarray) -> np.ndarray:
    """Convert input to a one-dimensional float array.

    Args:
        name: Human-readable array name for errors.
        value: Input array-like value.

    Returns:
        np.ndarray: Converted one-dimensional float array.
    """
    array = np.asarray(value, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")
    if array.shape[0] <= 0:
        raise ValueError(f"{name} must be non-empty.")
    return array


def _validate_time_grid(time_grid: np.ndarray) -> None:
    """Validate strict monotonicity of a one-dimensional time grid.

    Args:
        time_grid: Time-grid array to validate.
    """
    if np.any(np.diff(time_grid) <= 0.0):
        raise ValueError("time_grid must be strictly increasing.")


__all__ = [
    "AveragedFeatureLawSurrogate",
    "AveragedMarginalLawSurrogate",
    "AveragedPathLawSurrogate",
    "FeatureFunctional",
    "FixedTimeMarginalEnsemble",
    "LabelIndexedPathEnsemble",
    "MarginalFunctional",
    "PathFeatureEmbedding",
    "PathFunctional",
    "average_feature_embedding_over_labels",
    "average_marginal_ensemble_over_labels",
    "average_path_ensemble_over_labels",
    "empirical_marginal_functional_mean_averaged",
    "empirical_marginal_functional_mean_by_label",
    "empirical_path_functional_mean_averaged",
    "empirical_path_functional_mean_by_label",
    "extract_time_marginal",
]
