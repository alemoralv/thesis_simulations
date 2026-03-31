"""Visualization-agnostic cloud preparation utilities for path-law comparisons."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.dynamics.particle_system import ParticleSystemSimulationResult
from src.observables.law_summary import (
    AveragedMarginalLawSurrogate,
    AveragedPathLawSurrogate,
    FixedTimeMarginalEnsemble,
    LabelIndexedPathEnsemble,
    extract_time_marginal,
)
from src.observables.path_features import (
    concatenate_feature_embeddings,
    selected_modal_coordinates_at_times,
    sup_norms_of_selected_modes,
    time_integrals_of_modal_coordinates,
    time_integrated_energy,
)
from src.visuals.embeddings import PCAEmbeddingResult, compute_pca_embedding


@dataclass(frozen=True)
class CloudFeatureData:
    """Serializable, visualization-agnostic feature cloud representation.

    Args:
        cloud_kind: Semantic cloud label (for example, particle or averaged limit).
        feature_names: Ordered feature names with length ``F``.
        values: Feature matrix with shape ``(S, F)``.
        sample_metadata: Per-sample metadata arrays, each with shape ``(S,)``.
    """

    cloud_kind: str
    feature_names: tuple[str, ...]
    values: np.ndarray
    sample_metadata: dict[str, np.ndarray]

    def __post_init__(self) -> None:
        """Validate cloud-feature shape and metadata consistency."""
        values = np.asarray(self.values, dtype=float)
        if values.ndim != 2:
            raise ValueError("values must have shape (S, F).")
        if values.shape[0] <= 0 or values.shape[1] <= 0:
            raise ValueError("values must have positive sample and feature dimensions.")

        feature_names = tuple(self.feature_names)
        if len(feature_names) != values.shape[1]:
            raise ValueError("feature_names length must match values feature axis.")

        metadata: dict[str, np.ndarray] = {}
        for key, array in self.sample_metadata.items():
            checked = np.asarray(array)
            if checked.shape != (values.shape[0],):
                raise ValueError(
                    f"sample_metadata[{key!r}] must have shape ({values.shape[0]},), "
                    f"got {checked.shape}."
                )
            metadata[key] = checked

        object.__setattr__(self, "cloud_kind", str(self.cloud_kind))
        object.__setattr__(self, "feature_names", feature_names)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "sample_metadata", metadata)

    def to_dict(self) -> dict[str, object]:
        """Convert to JSON-serializable payload."""
        return {
            "cloud_kind": self.cloud_kind,
            "feature_names": list(self.feature_names),
            "values": self.values.tolist(),
            "sample_metadata": {key: value.tolist() for key, value in self.sample_metadata.items()},
        }


def prepare_particle_path_cloud_features(
    result: ParticleSystemSimulationResult,
    *,
    mode_indices: Sequence[int] | None = None,
    sample_times: Sequence[float] | None = None,
    include_time_integrals: bool = True,
    include_energy: bool = True,
    include_sup_norms: bool = True,
) -> CloudFeatureData:
    """Prepare path-feature cloud for particle-system trajectories.

    Args:
        result: One finite-``N`` particle-system simulation result.
        mode_indices: Optional modal subset for feature extraction.
        sample_times: Optional times used for coordinate snapshots.
        include_time_integrals: Include time-integral coordinate features.
        include_energy: Include time-integrated energy feature.
        include_sup_norms: Include sup-norm mode features.

    Returns:
        CloudFeatureData: Flattened per-particle feature cloud.
    """
    ensemble = _particle_result_to_ensemble(result)
    return _prepare_path_cloud_features(
        ensemble=ensemble,
        cloud_kind="particle_path_cloud",
        mode_indices=mode_indices,
        sample_times=sample_times,
        include_time_integrals=include_time_integrals,
        include_energy=include_energy,
        include_sup_norms=include_sup_norms,
    )


def prepare_averaged_limit_path_cloud_features(
    surrogate: AveragedPathLawSurrogate,
    *,
    mode_indices: Sequence[int] | None = None,
    sample_times: Sequence[float] | None = None,
    include_time_integrals: bool = True,
    include_energy: bool = True,
    include_sup_norms: bool = True,
) -> CloudFeatureData:
    """Prepare path-feature cloud for averaged independent-process surrogates.

    Args:
        surrogate: Label-averaged path-law surrogate with shape ``(S, T, K)``.
        mode_indices: Optional modal subset for feature extraction.
        sample_times: Optional times used for coordinate snapshots.
        include_time_integrals: Include time-integral coordinate features.
        include_energy: Include time-integrated energy feature.
        include_sup_norms: Include sup-norm mode features.

    Returns:
        CloudFeatureData: Flattened per-sample feature cloud.
    """
    if surrogate.modal_paths.ndim != 3:
        raise ValueError("surrogate.modal_paths must have shape (S, T, K).")
    labels = np.array([0.5], dtype=float)
    modal_paths = surrogate.modal_paths[:, None, :, :]
    ensemble = LabelIndexedPathEnsemble(
        labels=labels,
        time_grid=surrogate.time_grid,
        modal_paths=modal_paths,
    )
    return _prepare_path_cloud_features(
        ensemble=ensemble,
        cloud_kind="averaged_limit_path_cloud",
        mode_indices=mode_indices,
        sample_times=sample_times,
        include_time_integrals=include_time_integrals,
        include_energy=include_energy,
        include_sup_norms=include_sup_norms,
    )


def prepare_fixed_time_state_cloud_features(
    source: LabelIndexedPathEnsemble | FixedTimeMarginalEnsemble | AveragedMarginalLawSurrogate,
    *,
    time: float | None = None,
    time_index: int | None = None,
    mode_indices: Sequence[int] | None = None,
    include_absolute_values: bool = True,
    include_energy: bool = True,
) -> CloudFeatureData:
    """Prepare fixed-time state cloud features for cross-law comparisons.

    Args:
        source: One fixed-time source, or a path ensemble plus a time selector.
        time: Optional physical time for `LabelIndexedPathEnsemble` input.
        time_index: Optional time index for `LabelIndexedPathEnsemble` input.
        mode_indices: Optional modal subset for coordinate feature blocks.
        include_absolute_values: Include ``|x_k|`` feature block.
        include_energy: Include total selected-mode energy feature.

    Returns:
        CloudFeatureData: Flattened fixed-time state feature cloud.
    """
    marginal = _resolve_fixed_time_source(source=source, time=time, time_index=time_index)
    num_modes = marginal.modal_samples.shape[2]
    checked_modes = _resolve_mode_indices(mode_indices=mode_indices, num_modes=num_modes)
    samples = marginal.modal_samples[:, :, list(checked_modes)]

    blocks: list[np.ndarray] = [samples]
    names: list[str] = [f"x_mode_{mode}" for mode in checked_modes]

    if include_absolute_values:
        blocks.append(np.abs(samples))
        names.extend(f"abs_x_mode_{mode}" for mode in checked_modes)
    if include_energy:
        energy = np.sum(samples**2, axis=2, keepdims=True)
        blocks.append(energy)
        names.append("energy_selected_modes")

    stacked = np.concatenate(blocks, axis=2)
    feature_matrix = stacked.reshape(stacked.shape[0] * stacked.shape[1], stacked.shape[2])
    replica_index, label_index = _replica_label_indices(stacked.shape[0], stacked.shape[1])

    return CloudFeatureData(
        cloud_kind="fixed_time_state_cloud",
        feature_names=tuple(names),
        values=feature_matrix,
        sample_metadata={
            "replica_index": replica_index,
            "label_index": label_index,
            "time": np.full(feature_matrix.shape[0], fill_value=marginal.time, dtype=float),
        },
    )


def prepare_particle_path_cloud_embedding(
    result: ParticleSystemSimulationResult,
    *,
    n_components: int = 2,
    mode_indices: Sequence[int] | None = None,
    sample_times: Sequence[float] | None = None,
) -> tuple[CloudFeatureData, PCAEmbeddingResult]:
    """Prepare particle path cloud features and a PCA embedding."""
    cloud = prepare_particle_path_cloud_features(
        result,
        mode_indices=mode_indices,
        sample_times=sample_times,
    )
    embedding = compute_pca_embedding(
        values=cloud.values,
        feature_names=cloud.feature_names,
        n_components=n_components,
        center=True,
        scale=True,
    )
    return cloud, embedding


def prepare_averaged_limit_path_cloud_embedding(
    surrogate: AveragedPathLawSurrogate,
    *,
    n_components: int = 2,
    mode_indices: Sequence[int] | None = None,
    sample_times: Sequence[float] | None = None,
) -> tuple[CloudFeatureData, PCAEmbeddingResult]:
    """Prepare averaged-limit path cloud features and a PCA embedding."""
    cloud = prepare_averaged_limit_path_cloud_features(
        surrogate,
        mode_indices=mode_indices,
        sample_times=sample_times,
    )
    embedding = compute_pca_embedding(
        values=cloud.values,
        feature_names=cloud.feature_names,
        n_components=n_components,
        center=True,
        scale=True,
    )
    return cloud, embedding


def prepare_fixed_time_state_cloud_embedding(
    source: LabelIndexedPathEnsemble | FixedTimeMarginalEnsemble | AveragedMarginalLawSurrogate,
    *,
    n_components: int = 2,
    time: float | None = None,
    time_index: int | None = None,
    mode_indices: Sequence[int] | None = None,
) -> tuple[CloudFeatureData, PCAEmbeddingResult]:
    """Prepare fixed-time state cloud features and a PCA embedding."""
    cloud = prepare_fixed_time_state_cloud_features(
        source,
        time=time,
        time_index=time_index,
        mode_indices=mode_indices,
    )
    embedding = compute_pca_embedding(
        values=cloud.values,
        feature_names=cloud.feature_names,
        n_components=n_components,
        center=True,
        scale=True,
    )
    return cloud, embedding


def _prepare_path_cloud_features(
    *,
    ensemble: LabelIndexedPathEnsemble,
    cloud_kind: str,
    mode_indices: Sequence[int] | None,
    sample_times: Sequence[float] | None,
    include_time_integrals: bool,
    include_energy: bool,
    include_sup_norms: bool,
) -> CloudFeatureData:
    """Build and flatten path-feature blocks from a label-indexed ensemble."""
    num_modes = ensemble.modal_paths.shape[3]
    checked_modes = _resolve_mode_indices(mode_indices=mode_indices, num_modes=num_modes)

    embeddings = []
    if sample_times is not None and len(sample_times) > 0:
        embeddings.append(
            selected_modal_coordinates_at_times(
                ensemble,
                mode_indices=checked_modes,
                sample_times=sample_times,
            )
        )
    if include_time_integrals:
        embeddings.append(time_integrals_of_modal_coordinates(ensemble, mode_indices=checked_modes))
    if include_energy:
        embeddings.append(time_integrated_energy(ensemble, mode_indices=checked_modes))
    if include_sup_norms:
        embeddings.append(sup_norms_of_selected_modes(ensemble, mode_indices=checked_modes))
    if len(embeddings) == 0:
        raise ValueError("At least one path feature block must be requested.")

    merged = concatenate_feature_embeddings(embeddings)
    matrix = merged.feature_values.reshape(
        merged.feature_values.shape[0] * merged.feature_values.shape[1],
        merged.feature_values.shape[2],
    )
    replica_index, label_index = _replica_label_indices(
        merged.feature_values.shape[0], merged.feature_values.shape[1]
    )
    return CloudFeatureData(
        cloud_kind=cloud_kind,
        feature_names=merged.feature_names,
        values=matrix,
        sample_metadata={
            "replica_index": replica_index,
            "label_index": label_index,
        },
    )


def _particle_result_to_ensemble(result: ParticleSystemSimulationResult) -> LabelIndexedPathEnsemble:
    """Convert finite-particle trajectories into a label-indexed path ensemble."""
    modal_paths = np.asarray(result.modal_paths, dtype=float)
    if modal_paths.ndim != 3:
        raise ValueError("result.modal_paths must have shape (T, N, K).")
    if result.time_grid.shape[0] != modal_paths.shape[0]:
        raise ValueError("result.time_grid length must match result.modal_paths time axis.")

    num_particles = modal_paths.shape[1]
    labels = (np.arange(num_particles, dtype=float) + 0.5) / float(num_particles)
    label_paths = np.swapaxes(modal_paths, 0, 1)[None, :, :, :]
    return LabelIndexedPathEnsemble(
        labels=labels,
        time_grid=result.time_grid,
        modal_paths=label_paths,
    )


def _resolve_fixed_time_source(
    *,
    source: LabelIndexedPathEnsemble | FixedTimeMarginalEnsemble | AveragedMarginalLawSurrogate,
    time: float | None,
    time_index: int | None,
) -> FixedTimeMarginalEnsemble:
    """Normalize fixed-time sources into a label-indexed marginal ensemble."""
    if isinstance(source, LabelIndexedPathEnsemble):
        return extract_time_marginal(source, time=time, time_index=time_index)
    if isinstance(source, FixedTimeMarginalEnsemble):
        if time is not None or time_index is not None:
            raise ValueError(
                "time/time_index must be omitted when source is already FixedTimeMarginalEnsemble."
            )
        return source
    if time is not None or time_index is not None:
        raise ValueError(
            "time/time_index must be omitted when source is AveragedMarginalLawSurrogate."
        )
    labels = np.array([0.5], dtype=float)
    modal_samples = source.modal_samples[:, None, :]
    return FixedTimeMarginalEnsemble(labels=labels, time=source.time, modal_samples=modal_samples)


def _resolve_mode_indices(*, mode_indices: Sequence[int] | None, num_modes: int) -> tuple[int, ...]:
    """Validate and normalize modal-index selections."""
    if mode_indices is None:
        return tuple(range(num_modes))
    normalized = tuple(int(mode) for mode in mode_indices)
    if len(normalized) == 0:
        raise ValueError("mode_indices must be non-empty when provided.")
    for mode in normalized:
        if mode < 0 or mode >= num_modes:
            raise ValueError(f"mode index {mode} is out of bounds for K={num_modes}.")
    return normalized


def _replica_label_indices(num_replicas: int, num_labels: int) -> tuple[np.ndarray, np.ndarray]:
    """Build flattened replica/label index arrays aligned with reshaped clouds."""
    replica_idx = np.repeat(np.arange(num_replicas, dtype=int), num_labels)
    label_idx = np.tile(np.arange(num_labels, dtype=int), num_replicas)
    return replica_idx, label_idx


__all__ = [
    "CloudFeatureData",
    "prepare_averaged_limit_path_cloud_embedding",
    "prepare_averaged_limit_path_cloud_features",
    "prepare_fixed_time_state_cloud_embedding",
    "prepare_fixed_time_state_cloud_features",
    "prepare_particle_path_cloud_embedding",
    "prepare_particle_path_cloud_features",
]
