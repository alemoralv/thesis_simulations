"""Path-feature maps used as bounded-Lipschitz test-function proxies."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from src.observables.law_summary import LabelIndexedPathEnsemble, PathFeatureEmbedding


def selected_modal_coordinates_at_times(
    ensemble: LabelIndexedPathEnsemble,
    *,
    mode_indices: Sequence[int],
    sample_times: Sequence[float],
    atol: float = 1e-10,
) -> PathFeatureEmbedding:
    """Embed paths by selected modal coordinates at chosen times.

    Args:
        ensemble: Label-indexed path ensemble.
        mode_indices: Modal coordinates to extract.
        sample_times: Times to sample from the time grid.
        atol: Absolute tolerance for matching times to grid nodes.

    Returns:
        PathFeatureEmbedding: Feature tensor with shape
            ``(R, M, len(sample_times) * len(mode_indices))``.
    """
    checked_modes = _validate_mode_indices(mode_indices, ensemble.modal_paths.shape[3])
    time_indices = _resolve_time_indices(
        time_grid=ensemble.time_grid,
        sample_times=sample_times,
        atol=atol,
    )
    block = ensemble.modal_paths[:, :, time_indices, :][:, :, :, checked_modes]
    values = block.reshape(block.shape[0], block.shape[1], block.shape[2] * block.shape[3])
    feature_names = tuple(
        f"x_mode_{mode}_t_{ensemble.time_grid[time_idx]:.6g}"
        for time_idx in time_indices
        for mode in checked_modes
    )
    return PathFeatureEmbedding(
        labels=ensemble.labels,
        feature_names=feature_names,
        feature_values=values,
    )


def time_integrals_of_modal_coordinates(
    ensemble: LabelIndexedPathEnsemble,
    *,
    mode_indices: Sequence[int],
) -> PathFeatureEmbedding:
    """Embed paths by time integrals of selected modal coordinates.

    Args:
        ensemble: Label-indexed path ensemble.
        mode_indices: Modal coordinates to integrate over time.

    Returns:
        PathFeatureEmbedding: Feature tensor with shape ``(R, M, len(mode_indices))``.
    """
    checked_modes = _validate_mode_indices(mode_indices, ensemble.modal_paths.shape[3])
    selected = ensemble.modal_paths[:, :, :, checked_modes]
    integrated = np.trapezoid(selected, x=ensemble.time_grid, axis=2)
    return PathFeatureEmbedding(
        labels=ensemble.labels,
        feature_names=tuple(f"int_x_mode_{mode}" for mode in checked_modes),
        feature_values=integrated,
    )


def time_integrated_energy(
    ensemble: LabelIndexedPathEnsemble,
    *,
    mode_indices: Sequence[int] | None = None,
) -> PathFeatureEmbedding:
    """Embed paths by time-integrated modal energy.

    Args:
        ensemble: Label-indexed path ensemble.
        mode_indices: Optional modal subset for partial energy. If omitted, all
            retained modes are used.

    Returns:
        PathFeatureEmbedding: Single-feature embedding with shape ``(R, M, 1)``.
    """
    if mode_indices is None:
        checked_modes = tuple(range(ensemble.modal_paths.shape[3]))
    else:
        checked_modes = _validate_mode_indices(mode_indices, ensemble.modal_paths.shape[3])
    selected = ensemble.modal_paths[:, :, :, checked_modes]
    density = np.sum(selected**2, axis=3)
    integrated = np.trapezoid(density, x=ensemble.time_grid, axis=2)
    mode_suffix = "all" if mode_indices is None else "_".join(str(mode) for mode in checked_modes)
    return PathFeatureEmbedding(
        labels=ensemble.labels,
        feature_names=(f"int_energy_modes_{mode_suffix}",),
        feature_values=integrated[:, :, None],
    )


def sup_norms_of_selected_projections(
    ensemble: LabelIndexedPathEnsemble,
    *,
    projection_vectors: np.ndarray,
) -> PathFeatureEmbedding:
    """Embed paths by sup-norms over time of selected linear projections.

    Args:
        ensemble: Label-indexed path ensemble.
        projection_vectors: Projection vectors with shape ``(P, K)``.

    Returns:
        PathFeatureEmbedding: Feature tensor with shape ``(R, M, P)``.
    """
    projections = np.asarray(projection_vectors, dtype=float)
    if projections.ndim != 2:
        raise ValueError("projection_vectors must have shape (P, K).")
    if projections.shape[1] != ensemble.modal_paths.shape[3]:
        raise ValueError("projection_vectors second axis must equal the number of modes K.")
    if projections.shape[0] <= 0:
        raise ValueError("projection_vectors must include at least one projection.")

    projected_paths = np.einsum("pk,rmtk->rmtp", projections, ensemble.modal_paths)
    sup_values = np.max(np.abs(projected_paths), axis=2)
    return PathFeatureEmbedding(
        labels=ensemble.labels,
        feature_names=tuple(f"sup_abs_projection_{idx}" for idx in range(projections.shape[0])),
        feature_values=sup_values,
    )


def sup_norms_of_selected_modes(
    ensemble: LabelIndexedPathEnsemble,
    *,
    mode_indices: Sequence[int],
) -> PathFeatureEmbedding:
    """Embed paths by sup norms over time of selected modal coordinates.

    Args:
        ensemble: Label-indexed path ensemble.
        mode_indices: Modal coordinates for sup-norm features.

    Returns:
        PathFeatureEmbedding: Feature tensor with shape ``(R, M, len(mode_indices))``.
    """
    checked_modes = _validate_mode_indices(mode_indices, ensemble.modal_paths.shape[3])
    identity = np.eye(ensemble.modal_paths.shape[3], dtype=float)[list(checked_modes)]
    embedding = sup_norms_of_selected_projections(
        ensemble,
        projection_vectors=identity,
    )
    return PathFeatureEmbedding(
        labels=embedding.labels,
        feature_names=tuple(f"sup_abs_mode_{mode}" for mode in checked_modes),
        feature_values=embedding.feature_values,
    )


def concatenate_feature_embeddings(
    embeddings: Sequence[PathFeatureEmbedding],
) -> PathFeatureEmbedding:
    """Concatenate feature blocks from multiple embedding maps.

    Args:
        embeddings: Non-empty sequence of compatible feature embeddings.

    Returns:
        PathFeatureEmbedding: Concatenated feature embedding.
    """
    if len(embeddings) == 0:
        raise ValueError("embeddings must be a non-empty sequence.")

    first = embeddings[0]
    all_names: list[str] = []
    all_values: list[np.ndarray] = []
    for embedding in embeddings:
        if not np.array_equal(embedding.labels, first.labels):
            raise ValueError("All embeddings must share the exact same labels.")
        if embedding.feature_values.shape[:2] != first.feature_values.shape[:2]:
            raise ValueError("All embeddings must share the same (R, M) shape.")
        all_names.extend(embedding.feature_names)
        all_values.append(embedding.feature_values)
    concatenated_values = np.concatenate(all_values, axis=2)
    return PathFeatureEmbedding(
        labels=first.labels,
        feature_names=tuple(all_names),
        feature_values=concatenated_values,
    )


def _validate_mode_indices(mode_indices: Sequence[int], num_modes: int) -> tuple[int, ...]:
    """Validate and normalize mode-index selections.

    Args:
        mode_indices: Candidate modal indices.
        num_modes: Total number of available modes.

    Returns:
        tuple[int, ...]: Validated index tuple.
    """
    normalized = tuple(int(mode) for mode in mode_indices)
    if len(normalized) == 0:
        raise ValueError("mode_indices must be non-empty.")
    for mode in normalized:
        if mode < 0 or mode >= num_modes:
            raise ValueError(f"mode index {mode} is out of bounds for K={num_modes}.")
    return normalized


def _resolve_time_indices(
    *,
    time_grid: np.ndarray,
    sample_times: Sequence[float],
    atol: float,
) -> tuple[int, ...]:
    """Resolve sample times to time-grid indices.

    Args:
        time_grid: Strictly increasing simulation grid.
        sample_times: Physical times to map to indices.
        atol: Matching tolerance.

    Returns:
        tuple[int, ...]: Resolved index tuple.
    """
    if len(sample_times) == 0:
        raise ValueError("sample_times must be non-empty.")
    indices: list[int] = []
    for time in sample_times:
        delta = np.abs(time_grid - float(time))
        idx = int(np.argmin(delta))
        if delta[idx] > atol:
            raise ValueError(f"time={time} is not on the time grid within atol={atol}.")
        indices.append(idx)
    return tuple(indices)


__all__ = [
    "concatenate_feature_embeddings",
    "selected_modal_coordinates_at_times",
    "sup_norms_of_selected_modes",
    "sup_norms_of_selected_projections",
    "time_integrals_of_modal_coordinates",
    "time_integrated_energy",
]
