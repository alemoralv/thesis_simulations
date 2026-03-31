"""Unit tests for visualization embedding and cloud data-preparation utilities."""

from __future__ import annotations

import numpy as np
import pytest

from src.dynamics.particle_system import ParticleSystemMetadata, ParticleSystemSimulationResult
from src.observables.law_summary import AveragedPathLawSurrogate, LabelIndexedPathEnsemble
from src.visuals.data_prep import (
    prepare_averaged_limit_path_cloud_features,
    prepare_fixed_time_state_cloud_features,
    prepare_particle_path_cloud_features,
)
from src.visuals.embeddings import compute_pca_embedding, make_umap_ready_features


def test_particle_path_cloud_feature_shape_consistency() -> None:
    """Particle trajectory clouds are flattened into deterministic feature matrices."""
    time_grid = np.array([0.0, 0.5, 1.0], dtype=float)
    modal_paths = np.array(
        [
            [[1.0, 0.0], [2.0, 0.5], [3.0, 1.0], [4.0, 1.5]],
            [[1.5, 0.2], [2.5, 0.7], [3.5, 1.2], [4.5, 1.7]],
            [[2.0, 0.4], [3.0, 0.9], [4.0, 1.4], [5.0, 1.9]],
        ],
        dtype=float,
    )
    metadata = ParticleSystemMetadata(
        num_particles=4,
        num_modes=2,
        num_steps=2,
        dt=0.5,
        seed=11,
        drift_scale=0.25,
        diffusion_scale=0.25,
    )
    result = ParticleSystemSimulationResult(
        time_grid=time_grid,
        modal_paths=modal_paths,
        field_paths=None,
        field_time_indices=None,
        metadata=metadata,
    )

    cloud = prepare_particle_path_cloud_features(
        result,
        mode_indices=[0, 1],
        sample_times=[0.0, 1.0],
    )

    assert cloud.cloud_kind == "particle_path_cloud"
    assert cloud.values.shape == (4, 9)
    assert cloud.feature_names[0] == "x_mode_0_t_0"
    assert cloud.feature_names[-1] == "sup_abs_mode_1"
    assert cloud.sample_metadata["replica_index"].shape == (4,)
    assert np.array_equal(cloud.sample_metadata["label_index"], np.array([0, 1, 2, 3], dtype=int))


def test_averaged_limit_path_cloud_feature_shape_consistency() -> None:
    """Averaged-limit path samples map to comparison-ready flattened clouds."""
    time_grid = np.array([0.0, 0.5, 1.0], dtype=float)
    modal_paths = np.array(
        [
            [[0.0, 0.0], [0.1, 0.2], [0.2, 0.4]],
            [[0.2, 0.1], [0.3, 0.3], [0.4, 0.5]],
            [[0.4, 0.2], [0.5, 0.4], [0.6, 0.6]],
            [[0.6, 0.3], [0.7, 0.5], [0.8, 0.7]],
            [[0.8, 0.4], [0.9, 0.6], [1.0, 0.8]],
        ],
        dtype=float,
    )
    surrogate = AveragedPathLawSurrogate(
        time_grid=time_grid,
        modal_paths=modal_paths,
        source_num_labels=3,
    )

    cloud = prepare_averaged_limit_path_cloud_features(
        surrogate,
        mode_indices=[0],
        sample_times=[0.0, 1.0],
        include_sup_norms=False,
    )

    assert cloud.cloud_kind == "averaged_limit_path_cloud"
    assert cloud.values.shape == (5, 4)
    assert np.array_equal(cloud.sample_metadata["label_index"], np.zeros(5, dtype=int))


def test_fixed_time_state_cloud_shape_consistency() -> None:
    """Fixed-time cloud preparation flattens replica-label state samples consistently."""
    ensemble = LabelIndexedPathEnsemble(
        labels=np.array([0.25, 0.5, 0.75], dtype=float),
        time_grid=np.array([0.0, 1.0], dtype=float),
        modal_paths=np.array(
            [
                [
                    [[1.0, 0.0], [1.5, 0.2]],
                    [[2.0, 0.1], [2.5, 0.3]],
                    [[3.0, 0.2], [3.5, 0.4]],
                ],
                [
                    [[1.1, 0.5], [1.6, 0.7]],
                    [[2.1, 0.6], [2.6, 0.8]],
                    [[3.1, 0.7], [3.6, 0.9]],
                ],
            ],
            dtype=float,
        ),
    )

    cloud = prepare_fixed_time_state_cloud_features(
        ensemble,
        time_index=1,
        mode_indices=[0, 1],
        include_absolute_values=True,
        include_energy=True,
    )

    assert cloud.cloud_kind == "fixed_time_state_cloud"
    assert cloud.values.shape == (6, 5)
    assert cloud.sample_metadata["time"].shape == (6,)
    assert np.allclose(cloud.sample_metadata["time"], 1.0)


def test_pca_embedding_is_deterministic_for_seeded_input() -> None:
    """PCA outputs remain deterministic for fixed-seed generated inputs."""
    rng = np.random.default_rng(20260331)
    values = rng.normal(size=(32, 6))
    feature_names = tuple(f"f_{idx}" for idx in range(values.shape[1]))

    embedding_a = compute_pca_embedding(
        values=values,
        feature_names=feature_names,
        n_components=3,
        center=True,
        scale=True,
    )
    embedding_b = compute_pca_embedding(
        values=values,
        feature_names=feature_names,
        n_components=3,
        center=True,
        scale=True,
    )

    assert np.allclose(embedding_a.projected_values, embedding_b.projected_values)
    assert np.allclose(embedding_a.components, embedding_b.components)
    assert np.allclose(embedding_a.explained_variance_ratio, embedding_b.explained_variance_ratio)


def test_umap_ready_preprocessing_handles_constant_features() -> None:
    """Constant columns remain finite during optional UMAP-ready scaling."""
    values = np.array(
        [
            [1.0, 2.0, 5.0],
            [1.0, 3.0, 5.0],
            [1.0, 4.0, 5.0],
        ],
        dtype=float,
    )
    prepared = make_umap_ready_features(
        values=values,
        feature_names=("a", "b", "c"),
        center=True,
        scale=True,
    )

    assert prepared.standardized_values.shape == (3, 3)
    assert np.all(np.isfinite(prepared.standardized_values))
    assert np.all(prepared.scale > 0.0)


def test_cloud_preparation_raises_for_invalid_mode_indices() -> None:
    """Invalid mode selections trigger explicit failure contracts."""
    time_grid = np.array([0.0, 1.0], dtype=float)
    modal_paths = np.array(
        [
            [[0.0, 0.0], [0.1, 0.2]],
            [[0.1, 0.0], [0.2, 0.2]],
        ],
        dtype=float,
    )
    metadata = ParticleSystemMetadata(
        num_particles=2,
        num_modes=2,
        num_steps=1,
        dt=1.0,
        seed=None,
        drift_scale=0.5,
        diffusion_scale=0.5,
    )
    result = ParticleSystemSimulationResult(
        time_grid=time_grid,
        modal_paths=modal_paths,
        field_paths=None,
        field_time_indices=None,
        metadata=metadata,
    )

    with pytest.raises(ValueError, match="out of bounds"):
        prepare_particle_path_cloud_features(result, mode_indices=[99], sample_times=[1.0])
