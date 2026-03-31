"""Low-dimensional embeddings and preprocessing utilities for visual clouds."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class UmapReadyFeatures:
    """Standardized feature matrix suitable as input to UMAP-like methods.

    Args:
        feature_names: Ordered names for each input feature column.
        standardized_values: Preprocessed matrix with shape ``(S, F)``.
        center: Per-feature centering offsets with shape ``(F,)``.
        scale: Per-feature scaling factors with shape ``(F,)``.
    """

    feature_names: tuple[str, ...]
    standardized_values: np.ndarray
    center: np.ndarray
    scale: np.ndarray

    def __post_init__(self) -> None:
        """Validate standardized feature shape contracts."""
        values = np.asarray(self.standardized_values, dtype=float)
        if values.ndim != 2:
            raise ValueError("standardized_values must have shape (S, F).")
        if values.shape[0] <= 0 or values.shape[1] <= 0:
            raise ValueError("standardized_values must have positive sample and feature dimensions.")

        feature_names = tuple(self.feature_names)
        if values.shape[1] != len(feature_names):
            raise ValueError("feature_names length must match standardized_values feature axis.")

        center = np.asarray(self.center, dtype=float)
        scale = np.asarray(self.scale, dtype=float)
        if center.shape != (values.shape[1],):
            raise ValueError("center must have shape (F,).")
        if scale.shape != (values.shape[1],):
            raise ValueError("scale must have shape (F,).")
        if np.any(scale <= 0.0):
            raise ValueError("scale entries must be strictly positive.")

        object.__setattr__(self, "feature_names", feature_names)
        object.__setattr__(self, "standardized_values", values)
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "scale", scale)

    def to_dict(self) -> dict[str, object]:
        """Convert to JSON-serializable payload."""
        return {
            "feature_names": list(self.feature_names),
            "standardized_values": self.standardized_values.tolist(),
            "center": self.center.tolist(),
            "scale": self.scale.tolist(),
        }


@dataclass(frozen=True)
class PCAEmbeddingResult:
    """PCA embedding output with enough metadata for reproducible plotting.

    Args:
        feature_names: Ordered names for each input feature column.
        projected_values: PCA coordinates with shape ``(S, D)``.
        components: Principal axes in feature space with shape ``(D, F)``.
        explained_variance: Variances explained by components, shape ``(D,)``.
        explained_variance_ratio: Normalized explained variances, shape ``(D,)``.
        center: Mean used before PCA, shape ``(F,)``.
        scale: Feature scaling applied before PCA, shape ``(F,)``.
        singular_values: Singular values associated with retained components.
    """

    feature_names: tuple[str, ...]
    projected_values: np.ndarray
    components: np.ndarray
    explained_variance: np.ndarray
    explained_variance_ratio: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    singular_values: np.ndarray

    def __post_init__(self) -> None:
        """Validate PCA output shape contracts."""
        projected = np.asarray(self.projected_values, dtype=float)
        components = np.asarray(self.components, dtype=float)
        explained_variance = np.asarray(self.explained_variance, dtype=float)
        explained_variance_ratio = np.asarray(self.explained_variance_ratio, dtype=float)
        center = np.asarray(self.center, dtype=float)
        scale = np.asarray(self.scale, dtype=float)
        singular_values = np.asarray(self.singular_values, dtype=float)

        if projected.ndim != 2:
            raise ValueError("projected_values must have shape (S, D).")
        if components.ndim != 2:
            raise ValueError("components must have shape (D, F).")
        if projected.shape[1] != components.shape[0]:
            raise ValueError("projected_values second axis must match components first axis.")

        n_components, n_features = components.shape
        if n_components <= 0 or n_features <= 0:
            raise ValueError("components must have positive dimensions.")
        if explained_variance.shape != (n_components,):
            raise ValueError("explained_variance must have shape (D,).")
        if explained_variance_ratio.shape != (n_components,):
            raise ValueError("explained_variance_ratio must have shape (D,).")
        if singular_values.shape != (n_components,):
            raise ValueError("singular_values must have shape (D,).")
        if center.shape != (n_features,):
            raise ValueError("center must have shape (F,).")
        if scale.shape != (n_features,):
            raise ValueError("scale must have shape (F,).")

        feature_names = tuple(self.feature_names)
        if len(feature_names) != n_features:
            raise ValueError("feature_names length must match feature count F.")

        object.__setattr__(self, "feature_names", feature_names)
        object.__setattr__(self, "projected_values", projected)
        object.__setattr__(self, "components", components)
        object.__setattr__(self, "explained_variance", explained_variance)
        object.__setattr__(self, "explained_variance_ratio", explained_variance_ratio)
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "singular_values", singular_values)

    def to_dict(self) -> dict[str, object]:
        """Convert to JSON-serializable payload."""
        return {
            "feature_names": list(self.feature_names),
            "projected_values": self.projected_values.tolist(),
            "components": self.components.tolist(),
            "explained_variance": self.explained_variance.tolist(),
            "explained_variance_ratio": self.explained_variance_ratio.tolist(),
            "center": self.center.tolist(),
            "scale": self.scale.tolist(),
            "singular_values": self.singular_values.tolist(),
        }


def make_umap_ready_features(
    *,
    values: np.ndarray,
    feature_names: tuple[str, ...],
    center: bool = True,
    scale: bool = True,
    eps: float = 1e-12,
) -> UmapReadyFeatures:
    """Standardize features for downstream manifold embedding algorithms.

    Args:
        values: Feature matrix with shape ``(S, F)``.
        feature_names: Ordered feature names with length ``F``.
        center: Whether to subtract per-feature means.
        scale: Whether to divide by per-feature standard deviations.
        eps: Lower bound used to avoid division by tiny scales.

    Returns:
        UmapReadyFeatures: Standardized matrix and its normalization metadata.
    """
    samples = _as_2d_features(values)
    checked_names = _validate_feature_names(feature_names, num_features=samples.shape[1])

    center_vector = samples.mean(axis=0) if center else np.zeros(samples.shape[1], dtype=float)
    centered = samples - center_vector

    if scale:
        std = centered.std(axis=0, ddof=0)
        scale_vector = np.where(std < eps, 1.0, std)
    else:
        scale_vector = np.ones(samples.shape[1], dtype=float)
    standardized = centered / scale_vector

    return UmapReadyFeatures(
        feature_names=checked_names,
        standardized_values=standardized,
        center=center_vector,
        scale=scale_vector,
    )


def compute_pca_embedding(
    *,
    values: np.ndarray,
    feature_names: tuple[str, ...],
    n_components: int = 2,
    center: bool = True,
    scale: bool = False,
    eps: float = 1e-12,
) -> PCAEmbeddingResult:
    """Compute deterministic PCA coordinates using a full SVD decomposition.

    This routine intentionally does not use randomized solvers so repeated calls
    on the same numeric input are deterministic, and component signs are fixed
    by a canonical orientation rule.

    Args:
        values: Feature matrix with shape ``(S, F)``.
        feature_names: Ordered feature names with length ``F``.
        n_components: Number of principal components to retain.
        center: Whether to subtract per-feature means.
        scale: Whether to divide by per-feature standard deviations before PCA.
        eps: Lower bound used to avoid division by tiny scales.

    Returns:
        PCAEmbeddingResult: Deterministic PCA coordinates and metadata.
    """
    if n_components <= 0:
        raise ValueError("n_components must be positive.")

    standardized = make_umap_ready_features(
        values=values,
        feature_names=feature_names,
        center=center,
        scale=scale,
        eps=eps,
    )
    matrix = standardized.standardized_values
    sample_count, feature_count = matrix.shape
    effective_components = min(n_components, sample_count, feature_count)
    if effective_components <= 0:
        raise ValueError("Unable to compute PCA with empty sample or feature dimensions.")

    _, singular_values, vt = np.linalg.svd(matrix, full_matrices=False)
    components = vt[:effective_components]
    oriented_components = _orient_components(components)
    projected = matrix @ oriented_components.T

    denom = max(sample_count - 1, 1)
    explained = (singular_values[:effective_components] ** 2) / float(denom)
    total = np.sum(singular_values**2) / float(denom)
    if total <= 0.0:
        ratios = np.zeros_like(explained)
    else:
        ratios = explained / total

    return PCAEmbeddingResult(
        feature_names=standardized.feature_names,
        projected_values=projected,
        components=oriented_components,
        explained_variance=explained,
        explained_variance_ratio=ratios,
        center=standardized.center,
        scale=standardized.scale,
        singular_values=singular_values[:effective_components],
    )


def _as_2d_features(values: np.ndarray) -> np.ndarray:
    """Convert candidate features to a validated two-dimensional array."""
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("values must have shape (S, F).")
    if matrix.shape[0] <= 0 or matrix.shape[1] <= 0:
        raise ValueError("values must have positive sample and feature dimensions.")
    return matrix


def _validate_feature_names(feature_names: tuple[str, ...], *, num_features: int) -> tuple[str, ...]:
    """Validate feature-name metadata against feature-matrix shape."""
    checked = tuple(feature_names)
    if len(checked) != num_features:
        raise ValueError("feature_names length must match values feature axis.")
    return checked


def _orient_components(components: np.ndarray) -> np.ndarray:
    """Apply a deterministic sign convention to principal axes.

    # Reason: SVD vectors are sign-indeterminate, which can make repeated runs
    # appear different despite representing the same subspace.
    """
    oriented = np.array(components, dtype=float, copy=True)
    for idx in range(oriented.shape[0]):
        row = oriented[idx]
        pivot = int(np.argmax(np.abs(row)))
        if row[pivot] < 0.0:
            oriented[idx] *= -1.0
    return oriented


__all__ = [
    "PCAEmbeddingResult",
    "UmapReadyFeatures",
    "compute_pca_embedding",
    "make_umap_ready_features",
]
